"""Validated loading and provenance-aware caching for joystick recordings."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
import threading
from typing import Any

import numpy as np
from scipy.io import loadmat

from .behavior import (
    compute_behavior_features,
    detect_tracking_epochs,
    estimate_target_geometry,
    tracking_mask,
)
from .brain import talairach_to_mni
from .config import (
    BANDS,
    BEHAVIOR_HOLD_SAMPLES,
    DEFAULT_CACHE_DIR,
    DEFAULT_DATA_DIR,
    FS_BEHAVIOR,
    FS_ECOG,
    FS_NEURAL,
    FS_SPECTRAL,
    PROCESSING_VERSION,
    SUBJECT_INFO,
)
from .models import SubjectData
from .preprocessing import (
    band_power_envelopes,
    common_average_and_resample,
    good_channel_mask,
    repair_rail_and_nonfinite,
)


_REQUIRED_FIELDS = (
    "subject",
    "data",
    "electrodes",
    "TargetPosX",
    "TargetPosY",
    "CursorPosX",
    "CursorPosY",
)

# QC expectations for the unmodified public files.  Selection remains
# data-driven; these values make accidental loading/alignment changes fail
# loudly instead of silently changing which electrodes appear in the app.
_EXPECTED_RAW_CHANNELS = {"FP": 60, "GF": 64, "RH": 64, "RR": 48}
_EXPECTED_BAD_CHANNEL_IDS = {
    "FP": np.array([], dtype=np.int32),
    "GF": np.array([58], dtype=np.int32),
    "RH": np.array([], dtype=np.int32),
    "RR": np.array([], dtype=np.int32),
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _as_vector(value: Any, name: str, expected_length: int) -> np.ndarray:
    vector = np.asarray(value).squeeze()
    if vector.ndim != 1 or vector.size != expected_length:
        raise ValueError(
            f"MAT field {name!r} must contain {expected_length} samples; "
            f"received shape {vector.shape}."
        )
    return vector


class SubjectRepository:
    """Load processed participant recordings, reusing validated disk caches.

    Parameters are paths rather than global state, which makes the same loader
    usable in the Dash app, notebooks, and synthetic-data tests.
    """

    def __init__(
        self,
        data_dir: str | Path = DEFAULT_DATA_DIR,
        cache_dir: str | Path = DEFAULT_CACHE_DIR,
    ) -> None:
        self.data_dir = Path(data_dir).expanduser().resolve()
        self.cache_dir = Path(cache_dir).expanduser().resolve()
        self._memory: dict[str, SubjectData] = {}
        self._lock = threading.RLock()

    def available_subjects(self) -> list[str]:
        """Return known IDs whose expected MAT file is present."""
        return [
            subject
            for subject in SUBJECT_INFO
            if (self.data_dir / f"{subject.lower()}_joystick.mat").is_file()
        ]

    def source_path(self, subject: str) -> Path:
        subject = self._normalize_subject(subject)
        path = self.data_dir / f"{subject.lower()}_joystick.mat"
        if not path.is_file():
            available = ", ".join(self.available_subjects()) or "none"
            raise FileNotFoundError(
                f"Could not find participant {subject} at {path}. "
                f"Available participants: {available}."
            )
        return path

    def cache_path(self, subject: str) -> Path:
        subject = self._normalize_subject(subject)
        return self.cache_dir / f"{subject.lower()}_replay.npz"

    def load(self, subject: str, *, rebuild: bool = False) -> SubjectData:
        """Return one fully processed continuous recording."""
        subject = self._normalize_subject(subject)
        with self._lock:
            if not rebuild and subject in self._memory:
                return self._memory[subject]

            source = self.source_path(subject)
            cache = self.cache_path(subject)
            result: SubjectData | None = None
            if not rebuild and cache.is_file():
                try:
                    result = self._read_cache(subject, source, cache)
                except (OSError, ValueError, KeyError, json.JSONDecodeError):
                    # A partial, stale, or older cache is safe to ignore because
                    # the immutable MAT source remains the authority.
                    result = None

            if result is None:
                result, provenance = self._process_source(subject, source)
                self._write_cache(result, provenance, cache)

            self._memory[subject] = result
            return result

    get = load

    def prepare_all(self, *, rebuild: bool = False) -> dict[str, SubjectData]:
        """Build/load caches for every available participant."""
        return {
            subject: self.load(subject, rebuild=rebuild)
            for subject in self.available_subjects()
        }

    def clear_memory(self) -> None:
        """Drop in-process objects without deleting reproducible disk caches."""
        with self._lock:
            self._memory.clear()

    @staticmethod
    def _normalize_subject(subject: str) -> str:
        normalized = str(subject).strip().upper()
        if normalized not in SUBJECT_INFO:
            raise ValueError(
                f"Unknown participant {subject!r}; expected one of "
                f"{', '.join(SUBJECT_INFO)}."
            )
        return normalized

    @staticmethod
    def _source_stat(path: Path) -> dict[str, int]:
        stat = path.stat()
        return {"size_bytes": int(stat.st_size), "mtime_ns": int(stat.st_mtime_ns)}

    def _expected_provenance(self, subject: str, source: Path) -> dict[str, Any]:
        return {
            "processing_version": PROCESSING_VERSION,
            "subject": subject,
            "source_path": str(source),
            "source_stat": self._source_stat(source),
            "sampling_hz": {
                "ecog": FS_ECOG,
                "neural_cache": FS_NEURAL,
                "spectral_working_rate": FS_SPECTRAL,
                "behavior": FS_BEHAVIOR,
            },
            "behavior_hold_samples": BEHAVIOR_HOLD_SAMPLES,
            "bands": {
                key: {
                    "range_hz": list(spec["range"]),
                    "smoothing_s": spec["smoothing_s"],
                    "family": spec["family"],
                }
                for key, spec in BANDS.items()
            },
        }

    def _process_source(
        self, subject: str, source: Path
    ) -> tuple[SubjectData, dict[str, Any]]:
        mat = loadmat(source, variable_names=list(_REQUIRED_FIELDS), squeeze_me=True)
        missing = [field for field in _REQUIRED_FIELDS if field not in mat]
        if missing:
            raise ValueError(f"{source} is missing MAT fields: {', '.join(missing)}")

        embedded_subject = str(np.asarray(mat["subject"]).squeeze()).strip().upper()
        if embedded_subject != subject:
            raise ValueError(
                f"Participant mismatch: requested {subject}, but {source} says "
                f"{embedded_subject!r}."
            )

        raw = np.asarray(mat["data"])
        if raw.ndim != 2:
            raise ValueError(f"MAT field 'data' must be 2-D; received {raw.shape}.")
        n_ecog_samples, n_raw_channels = raw.shape
        expected_channels = _EXPECTED_RAW_CHANNELS[subject]
        if n_raw_channels != expected_channels:
            raise ValueError(
                f"Participant {subject} should have {expected_channels} recorded "
                f"channels, but {source} contains {n_raw_channels}."
            )
        if n_ecog_samples % BEHAVIOR_HOLD_SAMPLES:
            raise ValueError(
                f"ECoG length {n_ecog_samples} is not divisible by the documented "
                f"{BEHAVIOR_HOLD_SAMPLES}-sample behavior hold."
            )

        electrodes = np.asarray(mat["electrodes"], dtype=np.float64)
        if electrodes.shape != (n_raw_channels, 3):
            raise ValueError(
                f"Electrode coordinates must have shape ({n_raw_channels}, 3); "
                f"received {electrodes.shape}."
            )

        full_behavior = {
            field: _as_vector(mat[field], field, n_ecog_samples)
            for field in ("TargetPosX", "TargetPosY", "CursorPosX", "CursorPosY")
        }
        # Coordinates are sample-and-held for 40 ECoG samples; this is the true
        # 25-Hz behavioral stream.  Differentiating at 1 kHz would manufacture
        # zeros and impulses, so all movement variables use these frames.
        target_x = full_behavior["TargetPosX"][::BEHAVIOR_HOLD_SAMPLES].astype(
            np.float32
        )
        target_y = full_behavior["TargetPosY"][::BEHAVIOR_HOLD_SAMPLES].astype(
            np.float32
        )
        cursor_x = full_behavior["CursorPosX"][::BEHAVIOR_HOLD_SAMPLES].astype(
            np.float32
        )
        cursor_y = full_behavior["CursorPosY"][::BEHAVIOR_HOLD_SAMPLES].astype(
            np.float32
        )
        n_behavior_samples = target_x.size

        epochs = detect_tracking_epochs(target_x, target_y)
        active = tracking_mask(n_behavior_samples, epochs)
        if not active.any():
            raise ValueError(f"No long tracking periods were detected in {source}.")
        center, radius = estimate_target_geometry(target_x, target_y, active)
        behavior = compute_behavior_features(
            target_x,
            target_y,
            cursor_x,
            cursor_y,
            epochs,
            center,
            radius,
        )
        edge = (
            (cursor_x == 0)
            | (cursor_x >= 32766)
            | (cursor_y == 0)
            | (cursor_y >= 32766)
        )

        repaired, rail_sample_count = repair_rail_and_nonfinite(raw)
        good, _scale_ratio = good_channel_mask(repaired)
        all_channel_ids = np.arange(1, n_raw_channels + 1, dtype=np.int32)
        channel_ids = all_channel_ids[good]
        bad_channel_ids = all_channel_ids[~good]
        if not np.array_equal(bad_channel_ids, _EXPECTED_BAD_CHANNEL_IDS[subject]):
            raise ValueError(
                f"Participant {subject} QC selected bad electrodes "
                f"{bad_channel_ids.tolist()}, expected "
                f"{_EXPECTED_BAD_CHANNEL_IDS[subject].tolist()} for the public file."
            )

        car_250 = common_average_and_resample(repaired, good, FS_NEURAL)
        expected_neural_samples = n_behavior_samples * (FS_NEURAL // FS_BEHAVIOR)
        if car_250.shape != (expected_neural_samples, channel_ids.size):
            raise ValueError(
                f"Neural/behavior alignment failed: received {car_250.shape}, "
                f"expected ({expected_neural_samples}, {channel_ids.size})."
            )
        # The compact 250-Hz CAR signal remains available for the raw trace.
        # Spectra use 500 Hz so the paper's 140-190 Hz range is below Nyquist.
        car_spectral = common_average_and_resample(repaired, good, FS_SPECTRAL)
        bands = band_power_envelopes(
            car_spectral,
            n_behavior_samples,
            active,
            sampling_hz=FS_SPECTRAL,
        )
        del car_spectral
        for key, values in bands.items():
            if values.shape != (n_behavior_samples, channel_ids.size):
                raise ValueError(f"Band {key!r} has unexpected shape {values.shape}.")

        electrodes_tal = electrodes[good]
        result = SubjectData(
            subject=subject,
            source_path=source,
            target_x=target_x,
            target_y=target_y,
            cursor_x=cursor_x,
            cursor_y=cursor_y,
            tracking_mask=active,
            edge_mask=edge,
            epochs=epochs,
            center=center.astype(np.float64),
            radius=float(radius),
            error=behavior["error"],
            radial_error=behavior["radial_error"],
            tangential_error=behavior["tangential_error"],
            cursor_speed=behavior["cursor_speed"],
            correction_rate=behavior["correction_rate"],
            cursor_heading=behavior["cursor_heading"],
            target_heading=behavior["target_heading"],
            cursor_vx=behavior["cursor_vx"],
            cursor_vy=behavior["cursor_vy"],
            car_250=car_250,
            band_power=bands,
            channel_ids=channel_ids,
            bad_channel_ids=bad_channel_ids,
            electrodes_tal=electrodes_tal,
            electrodes_mni=talairach_to_mni(electrodes_tal),
            rail_sample_count=rail_sample_count,
        )

        provenance = self._expected_provenance(subject, source)
        provenance.update(
            {
                "source_sha256": _sha256(source),
                "raw_shape": [int(n_ecog_samples), int(n_raw_channels)],
                "retained_channel_ids": channel_ids.tolist(),
                "excluded_channel_ids": bad_channel_ids.tolist(),
                "rail_or_nonfinite_samples_repaired": rail_sample_count,
                "tracking_epochs_25hz_half_open": epochs.tolist(),
                "coordinate_space_source": "Talairach",
                "coordinate_space_display": "MNI via NiMARE tal2mni affine",
            }
        )
        return result, provenance

    def _write_cache(
        self, data: SubjectData, provenance: dict[str, Any], cache: Path
    ) -> None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, Any] = {
            "provenance_json": np.asarray(
                json.dumps(provenance, sort_keys=True, separators=(",", ":"))
            ),
            "target_x": data.target_x,
            "target_y": data.target_y,
            "cursor_x": data.cursor_x,
            "cursor_y": data.cursor_y,
            "tracking_mask": data.tracking_mask,
            "edge_mask": data.edge_mask,
            "epochs": data.epochs,
            "center": data.center,
            "radius": np.asarray(data.radius, dtype=np.float64),
            "error": data.error,
            "radial_error": data.radial_error,
            "tangential_error": data.tangential_error,
            "cursor_speed": data.cursor_speed,
            "correction_rate": data.correction_rate,
            "cursor_heading": data.cursor_heading,
            "target_heading": data.target_heading,
            "cursor_vx": data.cursor_vx,
            "cursor_vy": data.cursor_vy,
            "car_250": data.car_250,
            "channel_ids": data.channel_ids,
            "bad_channel_ids": data.bad_channel_ids,
            "electrodes_tal": data.electrodes_tal,
            "electrodes_mni": data.electrodes_mni,
            "rail_sample_count": np.asarray(data.rail_sample_count, dtype=np.int64),
        }
        arrays.update(
            {f"band_{key}": values for key, values in data.band_power.items()}
        )

        temporary: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb", suffix=".npz", prefix=f".{cache.stem}-", dir=cache.parent,
                delete=False,
            ) as stream:
                temporary = Path(stream.name)
                np.savez_compressed(stream, **arrays)
            os.replace(temporary, cache)
        finally:
            if temporary is not None and temporary.exists():
                temporary.unlink()

    def _read_cache(self, subject: str, source: Path, cache: Path) -> SubjectData:
        with np.load(cache, allow_pickle=False) as archive:
            provenance = json.loads(str(archive["provenance_json"].item()))
            expected = self._expected_provenance(subject, source)
            for key, value in expected.items():
                if provenance.get(key) != value:
                    raise ValueError(f"Stale cache provenance key: {key}")

            def array(name: str) -> np.ndarray:
                return np.asarray(archive[name])

            band_power = {key: array(f"band_{key}") for key in BANDS}
            result = SubjectData(
                subject=subject,
                source_path=source,
                target_x=array("target_x"),
                target_y=array("target_y"),
                cursor_x=array("cursor_x"),
                cursor_y=array("cursor_y"),
                tracking_mask=array("tracking_mask").astype(bool, copy=False),
                edge_mask=array("edge_mask").astype(bool, copy=False),
                epochs=array("epochs"),
                center=array("center"),
                radius=float(archive["radius"].item()),
                error=array("error"),
                radial_error=array("radial_error"),
                tangential_error=array("tangential_error"),
                cursor_speed=array("cursor_speed"),
                correction_rate=array("correction_rate"),
                cursor_heading=array("cursor_heading"),
                target_heading=array("target_heading"),
                cursor_vx=array("cursor_vx"),
                cursor_vy=array("cursor_vy"),
                car_250=array("car_250"),
                band_power=band_power,
                channel_ids=array("channel_ids"),
                bad_channel_ids=array("bad_channel_ids"),
                electrodes_tal=array("electrodes_tal"),
                electrodes_mni=array("electrodes_mni"),
                rail_sample_count=int(archive["rail_sample_count"].item()),
            )

        self._validate_cached_shapes(result)
        return result

    @staticmethod
    def _validate_cached_shapes(data: SubjectData) -> None:
        n = data.n_behavior_samples
        channels = data.n_channels
        one_dimensional = (
            data.target_y,
            data.cursor_x,
            data.cursor_y,
            data.tracking_mask,
            data.edge_mask,
            data.error,
            data.radial_error,
            data.tangential_error,
            data.cursor_speed,
            data.correction_rate,
            data.cursor_heading,
            data.target_heading,
            data.cursor_vx,
            data.cursor_vy,
        )
        if any(values.shape != (n,) for values in one_dimensional):
            raise ValueError("Cached behavior arrays are not mutually aligned.")
        if data.epochs.ndim != 2 or data.epochs.shape[1] != 2:
            raise ValueError("Cached tracking epochs must have shape (n, 2).")
        if data.car_250.shape != (n * (FS_NEURAL // FS_BEHAVIOR), channels):
            raise ValueError("Cached neural data are not aligned with behavior.")
        if data.electrodes_tal.shape != (channels, 3):
            raise ValueError("Cached Talairach electrode coordinates are invalid.")
        if data.electrodes_mni.shape != (channels, 3):
            raise ValueError("Cached MNI electrode coordinates are invalid.")
        if any(values.shape != (n, channels) for values in data.band_power.values()):
            raise ValueError("Cached band-power arrays have invalid shapes.")
