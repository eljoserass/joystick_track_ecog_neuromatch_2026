"""Leakage-aware analyses for the joystick replay data.

The replay cache is useful for looking at individual moments, but visual
coincidence is not enough to answer whether neural activity contains
information about tracking error or movement.  This module turns a
``SubjectData`` recording into non-overlapping, edge-free windows and asks two
symmetrical questions:

1. Does an ECoG band improve held-out prediction of cursor--target distance
   after cursor direction/velocity, target phase, and time are included?
2. Does an ECoG band improve held-out prediction of the cursor velocity vector
   after the magnitude and geometry of the current error are included?
3. Does an ECoG band improve held-out prediction of movement direction after
   expected circular direction, speed, and error geometry are included?

All reported model scores leave out a complete tracking epoch.  Ridge strength
is chosen only from the remaining data, using tracking epochs as inner folds
(or contiguous target-revolution-sized chunks when only one training epoch is
available).  Scaling is also fitted on training data only.  No electrode is
selected before cross-validation: every retained electrode enters one
regularized model, which avoids the common error of finding the largest
correlation and testing it on the same samples.

The optional lagged analysis is intentionally univariate and exploratory.  It
cross-fits removal of the kinematic nuisance variables, preserves epoch
boundaries, and can use within-epoch circular shifts for a max statistic over
all requested lags and electrodes.  A positive lag means band power comes
first and behavioral error comes later.  Because the cached envelopes were
computed with zero-phase filters, lag values are descriptive and must not be
read as millisecond-precise neural latencies.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from scipy import stats

from .config import FS_BEHAVIOR


@dataclass(frozen=True)
class AnalysisConfig:
    """Choices that define the analysis table and validation scheme."""

    window_s: float = 0.40
    trim_s: float = 1.0
    inner_chunk_s: float = 6.3
    ridge_alphas: tuple[float, ...] = (0.1, 1.0, 10.0, 100.0, 1000.0)
    lags_s: tuple[float, ...] = (-0.8, -0.4, 0.0, 0.4, 0.8)
    residual_ridge_alpha: float = 1.0
    circular_shift_min_s: float = 2.0
    random_state: int = 2026

    def __post_init__(self) -> None:
        if self.window_s <= 0 or self.trim_s < 0 or self.inner_chunk_s <= 0:
            raise ValueError("Window/chunk durations must be positive.")
        width = self.window_s * FS_BEHAVIOR
        if not np.isclose(width, round(width)):
            raise ValueError("window_s must contain an integer number of 25-Hz frames.")
        if not self.ridge_alphas or any(alpha <= 0 for alpha in self.ridge_alphas):
            raise ValueError("ridge_alphas must contain positive values.")
        for lag in self.lags_s:
            lag_windows = lag / self.window_s
            if not np.isclose(lag_windows, round(lag_windows)):
                raise ValueError("Every lag must be an integer multiple of window_s.")

    @property
    def window_samples(self) -> int:
        return int(round(self.window_s * FS_BEHAVIOR))


@dataclass
class AnalysisTable:
    """One row per non-overlapping, valid behavior/neural window.

    ``kinematic_controls`` are used to explain error and contain cursor x/y
    velocity, speed, sine/cosine of cursor heading, sine/cosine of target
    phase, and within-epoch progress.  ``error_controls`` are used to explain
    velocity and contain distance, radial error, tangential error,
    sine/cosine of target phase, and progress.
    """

    subject: str
    centers: np.ndarray
    epochs: np.ndarray
    chunks: np.ndarray
    error: np.ndarray
    velocity: np.ndarray
    kinematic_controls: np.ndarray
    error_controls: np.ndarray
    band_power: dict[str, np.ndarray]
    channel_ids: np.ndarray
    window_s: float
    control_names: dict[str, tuple[str, ...]] = field(default_factory=dict)
    direction: np.ndarray | None = None
    direction_controls: np.ndarray | None = None
    electrodes_mni: np.ndarray | None = None

    def __post_init__(self) -> None:
        n = int(np.asarray(self.error).size)
        one_d = (self.centers, self.epochs, self.chunks, self.error)
        if any(np.asarray(values).shape != (n,) for values in one_d):
            raise ValueError("Analysis-table row labels and error are misaligned.")
        if np.asarray(self.velocity).shape != (n, 2):
            raise ValueError("velocity must have shape (n_windows, 2).")
        if np.asarray(self.kinematic_controls).shape[0] != n:
            raise ValueError("kinematic_controls are misaligned.")
        if np.asarray(self.error_controls).shape[0] != n:
            raise ValueError("error_controls are misaligned.")
        if self.direction is None:
            velocity = np.asarray(self.velocity, dtype=float)
            norm = np.linalg.norm(velocity, axis=1, keepdims=True)
            self.direction = np.divide(
                velocity,
                norm,
                out=np.zeros_like(velocity),
                where=norm > 1e-8,
            )
        if np.asarray(self.direction).shape != (n, 2):
            raise ValueError("direction must have shape (n_windows, 2).")
        if self.direction_controls is None:
            speed = np.linalg.norm(np.asarray(self.velocity), axis=1, keepdims=True)
            self.direction_controls = np.column_stack((self.error_controls, speed))
        if np.asarray(self.direction_controls).shape[0] != n:
            raise ValueError("direction_controls are misaligned.")
        channels = np.asarray(self.channel_ids).size
        if any(np.asarray(values).shape != (n, channels)
               for values in self.band_power.values()):
            raise ValueError("Band-power matrices must have one row per window/channel.")
        if n and np.unique(self.epochs).size < 2:
            raise ValueError("At least two tracking epochs are required for held-out scores.")
        if self.electrodes_mni is not None:
            coordinates = np.asarray(self.electrodes_mni)
            if coordinates.shape != (channels, 3):
                raise ValueError("electrodes_mni must have shape (n_channels, 3).")

    @property
    def n_windows(self) -> int:
        return int(self.error.size)

    @property
    def n_epochs(self) -> int:
        return int(np.unique(self.epochs).size)


@dataclass
class ModelComparison:
    """Held-out baseline versus baseline-plus-neural prediction."""

    subject: str
    task: str
    band: str
    n_windows: int
    n_epochs: int
    baseline_r2: float
    neural_r2: float
    delta_r2: float
    fold_epoch: np.ndarray
    fold_baseline_r2: np.ndarray
    fold_neural_r2: np.ndarray
    fold_delta_r2: np.ndarray
    baseline_alpha: np.ndarray
    neural_alpha: np.ndarray
    observed: np.ndarray
    baseline_prediction: np.ndarray
    neural_prediction: np.ndarray

    def summary(self) -> dict[str, Any]:
        """Return a compact JSON-safe result, omitting row-level predictions."""
        return {
            "subject": self.subject,
            "task": self.task,
            "band": self.band,
            "n_windows": self.n_windows,
            "n_epochs": self.n_epochs,
            "baseline_r2": _finite_or_none(self.baseline_r2),
            "neural_r2": _finite_or_none(self.neural_r2),
            "delta_r2": _finite_or_none(self.delta_r2),
            "fold_epoch": self.fold_epoch.tolist(),
            "fold_baseline_r2": _array_json(self.fold_baseline_r2),
            "fold_neural_r2": _array_json(self.fold_neural_r2),
            "fold_delta_r2": _array_json(self.fold_delta_r2),
            "baseline_alpha": self.baseline_alpha.tolist(),
            "neural_alpha": self.neural_alpha.tolist(),
        }


@dataclass
class LaggedAssociation:
    """Cross-fitted partial correlations for every requested lag/channel."""

    subject: str
    band: str
    lags_s: np.ndarray
    channel_ids: np.ndarray
    correlations: np.ndarray
    pair_counts: np.ndarray
    peak_channel_id: int | None
    peak_lag_s: float | None
    peak_r: float | None
    max_stat_p: float | None
    null_max_abs: np.ndarray
    n_permutations: int

    def summary(self, *, include_matrix: bool = False) -> dict[str, Any]:
        result: dict[str, Any] = {
            "subject": self.subject,
            "band": self.band,
            "lags_s": self.lags_s.tolist(),
            "channel_ids": self.channel_ids.tolist(),
            "peak_channel_id": self.peak_channel_id,
            "peak_lag_s": self.peak_lag_s,
            "peak_r": _finite_or_none(self.peak_r),
            "max_stat_p": _finite_or_none(self.max_stat_p),
            "n_permutations": self.n_permutations,
        }
        if include_matrix:
            result["correlations"] = [
                [_finite_or_none(value) for value in row]
                for row in self.correlations
            ]
            result["pair_counts"] = self.pair_counts.tolist()
        return result


@dataclass
class SingleElectrodeDirection:
    """Exploratory held-out direction scores for every individual electrode.

    The score for a channel compares the shared controls-only model with a
    controls-plus-one-electrode model.  All channels are returned.  The peak
    channel is provided only as a convenient map annotation; it was selected
    from these same held-out scores and is not a confirmatory localization.

    ``coefficient_vectors`` have shape ``(epochs, channels, 2)``.  Each vector
    is the training-fold ridge coefficient for one standard deviation of band
    power onto ``(cos heading, sin heading)``.  Its angle is summarized as a
    preferred direction, and split consistency is the length of the circular
    mean of fold-wise coefficient angles (0 inconsistent, 1 identical).
    """

    subject: str
    band: str
    channel_ids: np.ndarray
    electrodes_mni: np.ndarray | None
    n_windows: int
    n_epochs: int
    baseline_r2: float
    neural_r2: np.ndarray
    delta_r2: np.ndarray
    fold_epoch: np.ndarray
    fold_delta_r2: np.ndarray
    selected_alpha: np.ndarray
    coefficient_vectors: np.ndarray
    mean_coefficient_vectors: np.ndarray
    preferred_direction_deg: np.ndarray
    preferred_direction_consistency: np.ndarray
    peak_channel_id: int | None

    def summary(self, *, include_folds: bool = False) -> dict[str, Any]:
        channels: list[dict[str, Any]] = []
        for index, channel_id in enumerate(self.channel_ids):
            row: dict[str, Any] = {
                "channel_id": int(channel_id),
                "neural_r2": _finite_or_none(self.neural_r2[index]),
                "delta_r2": _finite_or_none(self.delta_r2[index]),
                "coefficient_cos": _finite_or_none(
                    self.mean_coefficient_vectors[index, 0]
                ),
                "coefficient_sin": _finite_or_none(
                    self.mean_coefficient_vectors[index, 1]
                ),
                "preferred_direction_deg": _finite_or_none(
                    self.preferred_direction_deg[index]
                ),
                "preferred_direction_consistency": _finite_or_none(
                    self.preferred_direction_consistency[index]
                ),
            }
            if self.electrodes_mni is not None:
                row["mni_xyz"] = [
                    _finite_or_none(value) for value in self.electrodes_mni[index]
                ]
            if include_folds:
                row["fold_delta_r2"] = _array_json(
                    self.fold_delta_r2[:, index]
                )
                row["fold_selected_alpha"] = self.selected_alpha[:, index].tolist()
                row["fold_coefficient_vectors"] = self.coefficient_vectors[
                    :, index, :
                ].tolist()
            channels.append(row)
        return {
            "subject": self.subject,
            "band": self.band,
            "analysis_status": "exploratory_all_channels_no_preselection",
            "preferred_direction_interpretation": (
                "angle of the leave-epoch-out decoder coefficient vector; "
                "not a confirmatory neuronal tuning curve"
            ),
            "n_windows": self.n_windows,
            "n_epochs": self.n_epochs,
            "baseline_r2": _finite_or_none(self.baseline_r2),
            "peak_channel_id": self.peak_channel_id,
            "channels": channels,
        }


@dataclass
class SingleElectrodeError:
    """Exploratory held-out error scores for every individual electrode."""

    subject: str
    band: str
    channel_ids: np.ndarray
    electrodes_mni: np.ndarray | None
    n_windows: int
    n_epochs: int
    baseline_r2: float
    neural_r2: np.ndarray
    delta_r2: np.ndarray
    fold_epoch: np.ndarray
    fold_delta_r2: np.ndarray
    selected_alpha: np.ndarray
    coefficients: np.ndarray
    mean_coefficient: np.ndarray
    peak_channel_id: int | None

    def summary(self, *, include_folds: bool = False) -> dict[str, Any]:
        channels: list[dict[str, Any]] = []
        for index, channel_id in enumerate(self.channel_ids):
            row: dict[str, Any] = {
                "channel_id": int(channel_id),
                "neural_r2": _finite_or_none(self.neural_r2[index]),
                "delta_r2": _finite_or_none(self.delta_r2[index]),
                "mean_coefficient": _finite_or_none(self.mean_coefficient[index]),
            }
            if self.electrodes_mni is not None:
                row["mni_xyz"] = [
                    _finite_or_none(value) for value in self.electrodes_mni[index]
                ]
            if include_folds:
                row["fold_delta_r2"] = _array_json(
                    self.fold_delta_r2[:, index]
                )
                row["fold_selected_alpha"] = self.selected_alpha[:, index].tolist()
                row["fold_coefficient"] = self.coefficients[:, index].tolist()
            channels.append(row)
        return {
            "subject": self.subject,
            "band": self.band,
            "analysis_status": "exploratory_all_channels_no_preselection",
            "n_windows": self.n_windows,
            "n_epochs": self.n_epochs,
            "baseline_r2": _finite_or_none(self.baseline_r2),
            "peak_channel_id": self.peak_channel_id,
            "channels": channels,
        }


@dataclass
class ElectrodeScoreOverlap:
    """Exploratory alignment of error and direction ΔR² electrode maps."""

    subject: str
    band: str
    channel_ids: np.ndarray
    error_delta_r2: np.ndarray
    direction_delta_r2: np.ndarray
    pearson_r: float
    pearson_p: float | None
    spearman_r: float
    spearman_p: float | None
    n_permutations: int

    def summary(self) -> dict[str, Any]:
        return {
            "subject": self.subject,
            "band": self.band,
            "analysis_status": "exploratory_electrode_label_permutation",
            "channel_ids": self.channel_ids.tolist(),
            "error_delta_r2": _array_json(self.error_delta_r2),
            "direction_delta_r2": _array_json(self.direction_delta_r2),
            "pearson_r": _finite_or_none(self.pearson_r),
            "pearson_permutation_p": _finite_or_none(self.pearson_p),
            "spearman_r": _finite_or_none(self.spearman_r),
            "spearman_permutation_p": _finite_or_none(self.spearman_p),
            "n_permutations": self.n_permutations,
        }


@dataclass
class SubjectAnalysis:
    """All precomputed comparisons for one participant."""

    subject: str
    config: AnalysisConfig
    error_models: dict[str, ModelComparison]
    kinematic_models: dict[str, ModelComparison]
    lagged_error: dict[str, LaggedAssociation]
    direction_models: dict[str, ModelComparison] = field(default_factory=dict)
    direction_localization: dict[str, SingleElectrodeDirection] = field(
        default_factory=dict
    )
    error_localization: dict[str, SingleElectrodeError] = field(default_factory=dict)
    error_direction_overlap: dict[str, ElectrodeScoreOverlap] = field(
        default_factory=dict
    )

    def summary(self, *, include_lag_matrices: bool = False) -> dict[str, Any]:
        return {
            "subject": self.subject,
            "config": {
                "window_s": self.config.window_s,
                "trim_s": self.config.trim_s,
                "inner_chunk_s": self.config.inner_chunk_s,
                "ridge_alphas": list(self.config.ridge_alphas),
                "lags_s": list(self.config.lags_s),
                "residual_ridge_alpha": self.config.residual_ridge_alpha,
                "circular_shift_min_s": self.config.circular_shift_min_s,
                "random_state": self.config.random_state,
            },
            "error_models": {
                key: value.summary() for key, value in self.error_models.items()
            },
            "kinematic_models": {
                key: value.summary() for key, value in self.kinematic_models.items()
            },
            "direction_models": {
                key: value.summary() for key, value in self.direction_models.items()
            },
            "direction_localization": {
                key: value.summary()
                for key, value in self.direction_localization.items()
            },
            "error_localization": {
                key: value.summary() for key, value in self.error_localization.items()
            },
            "error_direction_overlap": {
                key: value.summary()
                for key, value in self.error_direction_overlap.items()
            },
            "lagged_error": {
                key: value.summary(include_matrix=include_lag_matrices)
                for key, value in self.lagged_error.items()
            },
        }


KINEMATIC_CONTROL_NAMES = (
    "cursor_vx",
    "cursor_vy",
    "cursor_speed",
    "sin_cursor_heading",
    "cos_cursor_heading",
    "sin_target_phase",
    "cos_target_phase",
    "epoch_progress",
)

ERROR_CONTROL_NAMES = (
    "error_distance",
    "radial_error",
    "tangential_error",
    "sin_target_phase",
    "cos_target_phase",
    "epoch_progress",
)

DIRECTION_CONTROL_NAMES = (
    "expected_direction_cos",
    "expected_direction_sin",
    "cursor_speed",
    "error_distance",
    "radial_error",
    "tangential_error",
    "epoch_progress",
)


def build_analysis_table(
    data: Any,
    config: AnalysisConfig | None = None,
    *,
    bands: Iterable[str] | None = None,
) -> AnalysisTable:
    """Aggregate a replay ``SubjectData`` into analysis-ready windows.

    Windows never cross a tracking-epoch boundary.  The first/last ``trim_s``
    of each epoch are excluded, as is any window containing a coordinate-edge
    sample or a non-finite behavior/band value.  Bands are averaged in the
    same windows; they are already robust-z log-power envelopes in the replay
    cache.
    """
    config = config or AnalysisConfig()
    width = config.window_samples
    trim = int(round(config.trim_s * FS_BEHAVIOR))
    chunk_samples = int(round(config.inner_chunk_s * FS_BEHAVIOR))
    selected_bands = tuple(data.band_power) if bands is None else tuple(bands)
    unknown = [band for band in selected_bands if band not in data.band_power]
    if unknown:
        raise KeyError(f"Unknown cached band(s): {', '.join(unknown)}")

    row_centers: list[int] = []
    row_epochs: list[int] = []
    row_chunks: list[int] = []
    errors: list[float] = []
    velocities: list[tuple[float, float]] = []
    directions: list[tuple[float, float]] = []
    kinematic: list[list[float]] = []
    error_state: list[list[float]] = []
    direction_state: list[list[float]] = []
    neural: dict[str, list[np.ndarray]] = {band: [] for band in selected_bands}

    target_phase = np.arctan2(
        np.asarray(data.target_y) - float(data.center[1]),
        np.asarray(data.target_x) - float(data.center[0]),
    )
    heading = np.radians(np.asarray(data.cursor_heading, dtype=float))
    behavior_arrays = (
        np.asarray(data.error),
        np.asarray(data.radial_error),
        np.asarray(data.tangential_error),
        np.asarray(data.cursor_vx),
        np.asarray(data.cursor_vy),
        np.asarray(data.cursor_speed),
        heading,
        target_phase,
    )

    for epoch_number, pair in enumerate(np.asarray(data.epochs, dtype=int)):
        epoch_start, epoch_stop = map(int, pair)
        first = epoch_start + trim
        last_start = epoch_stop - trim - width
        if last_start < first:
            continue
        for start in range(first, last_start + 1, width):
            stop = start + width
            sl = slice(start, stop)
            if np.asarray(data.edge_mask[sl], dtype=bool).any():
                continue
            if not np.asarray(data.tracking_mask[sl], dtype=bool).all():
                continue
            if any(not np.isfinite(values[sl]).all() for values in behavior_arrays):
                continue
            if any(not np.isfinite(np.asarray(data.band_power[band][sl])).all()
                   for band in selected_bands):
                continue

            phase_sin = float(np.mean(np.sin(target_phase[sl])))
            phase_cos = float(np.mean(np.cos(target_phase[sl])))
            heading_sin = float(np.mean(np.sin(heading[sl])))
            heading_cos = float(np.mean(np.cos(heading[sl])))
            progress = ((start + (width - 1) / 2) - epoch_start) / max(
                epoch_stop - epoch_start - 1, 1
            )
            mean_error = float(np.mean(data.error[sl]))
            mean_vx = float(np.mean(data.cursor_vx[sl]))
            mean_vy = float(np.mean(data.cursor_vy[sl]))
            mean_speed = float(np.mean(data.cursor_speed[sl]))
            direction_norm = float(np.hypot(mean_vx, mean_vy))
            # Direction is undefined for a stationary window.  Do not invent a
            # heading or let (0, 0) masquerade as a valid unit-vector target.
            if direction_norm <= 1e-8:
                continue
            direction_cos = mean_vx / direction_norm
            direction_sin = mean_vy / direction_norm

            row_centers.append(start + width // 2)
            row_epochs.append(epoch_number)
            row_chunks.append(
                epoch_number * 10_000 + (start - epoch_start) // chunk_samples
            )
            errors.append(mean_error)
            velocities.append((mean_vx, mean_vy))
            directions.append((direction_cos, direction_sin))
            kinematic.append(
                [
                    mean_vx,
                    mean_vy,
                    mean_speed,
                    heading_sin,
                    heading_cos,
                    phase_sin,
                    phase_cos,
                    float(progress),
                ]
            )
            error_state.append(
                [
                    mean_error,
                    float(np.mean(data.radial_error[sl])),
                    float(np.mean(data.tangential_error[sl])),
                    phase_sin,
                    phase_cos,
                    float(progress),
                ]
            )
            # The counter-clockwise tangent to target phase is
            # (-sin(phase), cos(phase)), i.e. the direction expected from the
            # circular task before observing any neural signal.
            direction_state.append(
                [
                    -phase_sin,
                    phase_cos,
                    mean_speed,
                    mean_error,
                    float(np.mean(data.radial_error[sl])),
                    float(np.mean(data.tangential_error[sl])),
                    float(progress),
                ]
            )
            for band in selected_bands:
                neural[band].append(np.mean(data.band_power[band][sl], axis=0))

    if not errors:
        raise ValueError("No valid edge-free analysis windows were found.")

    return AnalysisTable(
        subject=str(data.subject),
        centers=np.asarray(row_centers, dtype=np.int64),
        epochs=np.asarray(row_epochs, dtype=np.int32),
        chunks=np.asarray(row_chunks, dtype=np.int32),
        error=np.asarray(errors, dtype=np.float64),
        velocity=np.asarray(velocities, dtype=np.float64),
        kinematic_controls=np.asarray(kinematic, dtype=np.float64),
        error_controls=np.asarray(error_state, dtype=np.float64),
        band_power={
            band: np.asarray(rows, dtype=np.float64) for band, rows in neural.items()
        },
        channel_ids=np.asarray(data.channel_ids, dtype=np.int32),
        window_s=config.window_s,
        control_names={
            "kinematic": KINEMATIC_CONTROL_NAMES,
            "error": ERROR_CONTROL_NAMES,
            "direction": DIRECTION_CONTROL_NAMES,
        },
        direction=np.asarray(directions, dtype=np.float64),
        direction_controls=np.asarray(direction_state, dtype=np.float64),
        electrodes_mni=(
            np.asarray(data.electrodes_mni, dtype=np.float64)
            if getattr(data, "electrodes_mni", None) is not None
            else None
        ),
    )


def compare_error_models(
    table: AnalysisTable,
    band: str,
    config: AnalysisConfig | None = None,
) -> ModelComparison:
    """Predict distance from kinematics, then add all channels of one band."""
    config = config or AnalysisConfig(window_s=table.window_s)
    return _compare_models(
        table,
        task="error_from_kinematics",
        band=band,
        baseline=table.kinematic_controls,
        outcome=table.error[:, None],
        config=config,
    )


def compare_kinematic_models(
    table: AnalysisTable,
    band: str,
    config: AnalysisConfig | None = None,
) -> ModelComparison:
    """Predict the x/y velocity vector from error geometry, then add one band."""
    config = config or AnalysisConfig(window_s=table.window_s)
    return _compare_models(
        table,
        task="velocity_from_error",
        band=band,
        baseline=table.error_controls,
        outcome=table.velocity,
        config=config,
    )


def compare_direction_models(
    table: AnalysisTable,
    band: str,
    config: AnalysisConfig | None = None,
) -> ModelComparison:
    """Predict heading unit vector from task/error controls, then add a band.

    The two outcomes are ``(cos(cursor heading), sin(cursor heading))``.  The
    controls are expected counter-clockwise target direction, cursor speed,
    distance, radial error, tangential error, and within-epoch progress.
    Thus ΔR² asks whether the complete electrode pattern generalizes to a new
    tracking epoch beyond the direction already expected from task geometry.
    """
    config = config or AnalysisConfig(window_s=table.window_s)
    return _compare_models(
        table,
        task="direction_from_task_error_geometry",
        band=band,
        baseline=np.asarray(table.direction_controls),
        outcome=np.asarray(table.direction),
        config=config,
    )


def single_electrode_direction_scores(
    table: AnalysisTable,
    band: str,
    config: AnalysisConfig | None = None,
    *,
    baseline_result: ModelComparison | None = None,
) -> SingleElectrodeDirection:
    """Return held-out incremental direction score for every electrode.

    This is intended for an anatomical map, not channel discovery.  The
    controls-only prediction is shared across channels, whereas each neural
    prediction is independently nested and contains exactly one electrode.
    """
    config = config or AnalysisConfig(window_s=table.window_s)
    baseline_result = baseline_result or compare_direction_models(table, band, config)
    _validate_baseline_result(
        baseline_result, table, band, "direction_from_task_error_geometry"
    )
    outcome = np.asarray(table.direction, dtype=float)
    controls = np.asarray(table.direction_controls, dtype=float)
    fold_epoch = np.unique(table.epochs)
    n_folds = fold_epoch.size
    n_channels = table.channel_ids.size
    neural_r2 = np.full(n_channels, np.nan)
    fold_delta = np.full((n_folds, n_channels), np.nan)
    selected_alpha = np.full((n_folds, n_channels), np.nan)
    coefficient_vectors = np.full((n_folds, n_channels, 2), np.nan)

    for channel in range(n_channels):
        design = np.column_stack((controls, table.band_power[band][:, channel]))
        prediction, alpha, coefficients = _nested_group_predictions_with_coefficients(
            design, outcome, table.epochs, table.chunks, config.ridge_alphas
        )
        neural_r2[channel] = _group_pooled_r2(outcome, prediction, table.epochs)
        selected_alpha[:, channel] = alpha
        coefficient_vectors[:, channel] = coefficients[:, -1, :]
        for fold, epoch in enumerate(fold_epoch):
            use = table.epochs == epoch
            fold_delta[fold, channel] = (
                _r2(outcome[use], prediction[use])
                - baseline_result.fold_baseline_r2[fold]
            )

    delta = neural_r2 - baseline_result.baseline_r2
    mean_vectors = np.nanmean(coefficient_vectors, axis=0)
    coefficient_norm = np.linalg.norm(coefficient_vectors, axis=2)
    unit_coefficients = np.divide(
        coefficient_vectors,
        coefficient_norm[:, :, None],
        out=np.full_like(coefficient_vectors, np.nan),
        where=coefficient_norm[:, :, None] > 1e-10,
    )
    mean_unit = np.nanmean(unit_coefficients, axis=0)
    consistency = np.linalg.norm(mean_unit, axis=1)
    preferred = np.mod(
        np.degrees(np.arctan2(mean_unit[:, 1], mean_unit[:, 0])), 360.0
    )
    peak = _peak_channel_id(table.channel_ids, delta)
    return SingleElectrodeDirection(
        subject=table.subject,
        band=band,
        channel_ids=table.channel_ids.copy(),
        electrodes_mni=(
            None if table.electrodes_mni is None else table.electrodes_mni.copy()
        ),
        n_windows=table.n_windows,
        n_epochs=table.n_epochs,
        baseline_r2=baseline_result.baseline_r2,
        neural_r2=neural_r2,
        delta_r2=delta,
        fold_epoch=fold_epoch,
        fold_delta_r2=fold_delta,
        selected_alpha=selected_alpha,
        coefficient_vectors=coefficient_vectors,
        mean_coefficient_vectors=mean_vectors,
        preferred_direction_deg=preferred,
        preferred_direction_consistency=consistency,
        peak_channel_id=peak,
    )


def single_electrode_error_scores(
    table: AnalysisTable,
    band: str,
    config: AnalysisConfig | None = None,
    *,
    baseline_result: ModelComparison | None = None,
) -> SingleElectrodeError:
    """Return held-out incremental distance score for every electrode."""
    config = config or AnalysisConfig(window_s=table.window_s)
    baseline_result = baseline_result or compare_error_models(table, band, config)
    _validate_baseline_result(
        baseline_result, table, band, "error_from_kinematics"
    )
    outcome = table.error[:, None]
    controls = table.kinematic_controls
    fold_epoch = np.unique(table.epochs)
    n_folds = fold_epoch.size
    n_channels = table.channel_ids.size
    neural_r2 = np.full(n_channels, np.nan)
    fold_delta = np.full((n_folds, n_channels), np.nan)
    selected_alpha = np.full((n_folds, n_channels), np.nan)
    coefficients = np.full((n_folds, n_channels), np.nan)

    for channel in range(n_channels):
        design = np.column_stack((controls, table.band_power[band][:, channel]))
        prediction, alpha, fold_coefficients = (
            _nested_group_predictions_with_coefficients(
                design, outcome, table.epochs, table.chunks, config.ridge_alphas
            )
        )
        neural_r2[channel] = _group_pooled_r2(outcome, prediction, table.epochs)
        selected_alpha[:, channel] = alpha
        coefficients[:, channel] = fold_coefficients[:, -1, 0]
        for fold, epoch in enumerate(fold_epoch):
            use = table.epochs == epoch
            fold_delta[fold, channel] = (
                _r2(outcome[use], prediction[use])
                - baseline_result.fold_baseline_r2[fold]
            )

    delta = neural_r2 - baseline_result.baseline_r2
    return SingleElectrodeError(
        subject=table.subject,
        band=band,
        channel_ids=table.channel_ids.copy(),
        electrodes_mni=(
            None if table.electrodes_mni is None else table.electrodes_mni.copy()
        ),
        n_windows=table.n_windows,
        n_epochs=table.n_epochs,
        baseline_r2=baseline_result.baseline_r2,
        neural_r2=neural_r2,
        delta_r2=delta,
        fold_epoch=fold_epoch,
        fold_delta_r2=fold_delta,
        selected_alpha=selected_alpha,
        coefficients=coefficients,
        mean_coefficient=np.nanmean(coefficients, axis=0),
        peak_channel_id=_peak_channel_id(table.channel_ids, delta),
    )


def electrode_score_overlap(
    error_scores: SingleElectrodeError,
    direction_scores: SingleElectrodeDirection,
    *,
    n_permutations: int = 999,
    random_state: int = 2026,
) -> ElectrodeScoreOverlap:
    """Compare aligned error and direction electrode maps exploratorily.

    Electrode labels on the direction map are permuted relative to the error
    map.  This protects against interpreting the largest of many channel
    overlaps, but it does not model spatial autocorrelation and does not
    correct over participants or frequency bands.
    """
    if n_permutations < 0:
        raise ValueError("n_permutations cannot be negative.")
    if error_scores.subject != direction_scores.subject:
        raise ValueError("Error and direction scores must belong to one subject.")
    if error_scores.band != direction_scores.band:
        raise ValueError("Error and direction scores must use the same band.")
    if not np.array_equal(error_scores.channel_ids, direction_scores.channel_ids):
        raise ValueError("Error and direction channel IDs are not aligned.")
    x = np.asarray(error_scores.delta_r2, dtype=float)
    y = np.asarray(direction_scores.delta_r2, dtype=float)
    valid = np.isfinite(x) & np.isfinite(y)
    if valid.sum() < 3:
        pearson = spearman = np.nan
    else:
        pearson = _pearson(x[valid], y[valid])
        spearman = _pearson(stats.rankdata(x[valid]), stats.rankdata(y[valid]))

    if n_permutations and valid.sum() >= 3:
        rng = np.random.default_rng(random_state)
        null_pearson = np.empty(n_permutations)
        null_spearman = np.empty(n_permutations)
        rank_x = stats.rankdata(x[valid])
        rank_y = stats.rankdata(y[valid])
        for permutation in range(n_permutations):
            order = rng.permutation(valid.sum())
            null_pearson[permutation] = _pearson(x[valid], y[valid][order])
            null_spearman[permutation] = _pearson(rank_x, rank_y[order])
        pearson_p = (
            float(
                (1 + np.sum(np.abs(null_pearson) >= abs(pearson)))
                / (n_permutations + 1)
            )
            if np.isfinite(pearson)
            else None
        )
        spearman_p = (
            float(
                (1 + np.sum(np.abs(null_spearman) >= abs(spearman)))
                / (n_permutations + 1)
            )
            if np.isfinite(spearman)
            else None
        )
    else:
        pearson_p = spearman_p = None

    return ElectrodeScoreOverlap(
        subject=error_scores.subject,
        band=error_scores.band,
        channel_ids=error_scores.channel_ids.copy(),
        error_delta_r2=x.copy(),
        direction_delta_r2=y.copy(),
        pearson_r=float(pearson),
        pearson_p=pearson_p,
        spearman_r=float(spearman),
        spearman_p=spearman_p,
        n_permutations=n_permutations,
    )


def analyze_subject(
    data: Any,
    config: AnalysisConfig | None = None,
    *,
    bands: Iterable[str] | None = None,
    lag_permutations: int = 0,
    overlap_permutations: int = 999,
) -> SubjectAnalysis:
    """Run all population/localization comparisons identically for each band."""
    config = config or AnalysisConfig()
    table = build_analysis_table(data, config, bands=bands)
    selected = tuple(table.band_power)
    error_models = {
        band: compare_error_models(table, band, config) for band in selected
    }
    direction_models = {
        band: compare_direction_models(table, band, config) for band in selected
    }
    error_localization = {
        band: single_electrode_error_scores(
            table, band, config, baseline_result=error_models[band]
        )
        for band in selected
    }
    direction_localization = {
        band: single_electrode_direction_scores(
            table, band, config, baseline_result=direction_models[band]
        )
        for band in selected
    }
    return SubjectAnalysis(
        subject=table.subject,
        config=config,
        error_models=error_models,
        kinematic_models={
            band: compare_kinematic_models(table, band, config) for band in selected
        },
        lagged_error={
            band: lagged_partial_correlations(
                table,
                band,
                config,
                n_permutations=lag_permutations,
            )
            for band in selected
        },
        direction_models=direction_models,
        direction_localization=direction_localization,
        error_localization=error_localization,
        error_direction_overlap={
            band: electrode_score_overlap(
                error_localization[band],
                direction_localization[band],
                n_permutations=overlap_permutations,
                random_state=config.random_state,
            )
            for band in selected
        },
    )


def save_summary(
    result: SubjectAnalysis | Mapping[str, SubjectAnalysis],
    path: str | Path,
    *,
    include_lag_matrices: bool = True,
) -> Path:
    """Write small precomputed results for a UI/report; raw signals stay cached."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(result, SubjectAnalysis):
        payload: Any = result.summary(include_lag_matrices=include_lag_matrices)
    else:
        payload = {
            key: value.summary(include_lag_matrices=include_lag_matrices)
            for key, value in result.items()
        }
    destination.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return destination


def lagged_partial_correlations(
    table: AnalysisTable,
    band: str,
    config: AnalysisConfig | None = None,
    *,
    n_permutations: int = 0,
) -> LaggedAssociation:
    """Relate residual band power to residual error at several lags.

    Kinematic nuisance fits are learned on other epochs.  The reported peak is
    a circularly selected descriptive maximum unless ``n_permutations`` is
    positive; then ``max_stat_p`` controls the search over this band's lags and
    electrodes using independent circular shifts within each epoch.
    """
    if band not in table.band_power:
        raise KeyError(f"Band {band!r} is not present in the analysis table.")
    config = config or AnalysisConfig(window_s=table.window_s)
    if n_permutations < 0:
        raise ValueError("n_permutations cannot be negative.")

    residual_error = _crossfit_residuals(
        table.kinematic_controls,
        table.error[:, None],
        table.epochs,
        config.residual_ridge_alpha,
    )[:, 0]
    residual_band = _crossfit_residuals(
        table.kinematic_controls,
        table.band_power[band],
        table.epochs,
        config.residual_ridge_alpha,
    )
    lags = np.asarray(config.lags_s, dtype=float)
    correlations, counts = _lag_correlation_matrix(
        residual_band,
        residual_error,
        table.epochs,
        table.centers,
        lags,
    )

    finite = np.isfinite(correlations)
    if finite.any():
        peak_flat = int(np.nanargmax(np.abs(correlations)))
        lag_index, channel_index = np.unravel_index(peak_flat, correlations.shape)
        peak_channel_id: int | None = int(table.channel_ids[channel_index])
        peak_lag_s: float | None = float(lags[lag_index])
        peak_r: float | None = float(correlations[lag_index, channel_index])
        observed_max = abs(peak_r)
    else:
        peak_channel_id = None
        peak_lag_s = None
        peak_r = None
        observed_max = np.nan

    null = np.empty(n_permutations, dtype=float)
    if n_permutations:
        rng = np.random.default_rng(config.random_state)
        min_shift = max(1, int(np.ceil(config.circular_shift_min_s / table.window_s)))
        for permutation in range(n_permutations):
            shifted = _circular_shift_by_epoch(
                residual_band, table.epochs, min_shift, rng
            )
            null_matrix, _ = _lag_correlation_matrix(
                shifted,
                residual_error,
                table.epochs,
                table.centers,
                lags,
            )
            null[permutation] = (
                float(np.nanmax(np.abs(null_matrix)))
                if np.isfinite(null_matrix).any()
                else np.nan
            )
        valid_null = null[np.isfinite(null)]
        max_stat_p = (
            float((1 + np.sum(valid_null >= observed_max)) / (1 + valid_null.size))
            if valid_null.size and np.isfinite(observed_max)
            else None
        )
    else:
        max_stat_p = None

    return LaggedAssociation(
        subject=table.subject,
        band=band,
        lags_s=lags,
        channel_ids=table.channel_ids.copy(),
        correlations=correlations,
        pair_counts=counts,
        peak_channel_id=peak_channel_id,
        peak_lag_s=peak_lag_s,
        peak_r=peak_r,
        max_stat_p=max_stat_p,
        null_max_abs=null,
        n_permutations=n_permutations,
    )


def _compare_models(
    table: AnalysisTable,
    *,
    task: str,
    band: str,
    baseline: np.ndarray,
    outcome: np.ndarray,
    config: AnalysisConfig,
) -> ModelComparison:
    if band not in table.band_power:
        raise KeyError(f"Band {band!r} is not present in the analysis table.")
    baseline = np.asarray(baseline, dtype=float)
    outcome = _as_2d(outcome)
    full = np.column_stack((baseline, table.band_power[band]))
    if not (np.isfinite(baseline).all() and np.isfinite(full).all()
            and np.isfinite(outcome).all()):
        raise ValueError("Model matrices must be finite.")

    pred_baseline, alpha_baseline = _nested_group_predictions(
        baseline, outcome, table.epochs, table.chunks, config.ridge_alphas
    )
    pred_full, alpha_full = _nested_group_predictions(
        full, outcome, table.epochs, table.chunks, config.ridge_alphas
    )
    fold_epoch = np.unique(table.epochs)
    fold_baseline = np.asarray(
        [_r2(outcome[table.epochs == epoch], pred_baseline[table.epochs == epoch])
         for epoch in fold_epoch]
    )
    fold_full = np.asarray(
        [_r2(outcome[table.epochs == epoch], pred_full[table.epochs == epoch])
         for epoch in fold_epoch]
    )
    baseline_r2 = _group_pooled_r2(outcome, pred_baseline, table.epochs)
    neural_r2 = _group_pooled_r2(outcome, pred_full, table.epochs)

    return ModelComparison(
        subject=table.subject,
        task=task,
        band=band,
        n_windows=table.n_windows,
        n_epochs=table.n_epochs,
        baseline_r2=float(baseline_r2),
        neural_r2=float(neural_r2),
        delta_r2=float(neural_r2 - baseline_r2),
        fold_epoch=fold_epoch,
        fold_baseline_r2=fold_baseline,
        fold_neural_r2=fold_full,
        fold_delta_r2=fold_full - fold_baseline,
        baseline_alpha=alpha_baseline,
        neural_alpha=alpha_full,
        observed=outcome,
        baseline_prediction=pred_baseline,
        neural_prediction=pred_full,
    )


def _nested_group_predictions(
    X: np.ndarray,
    Y: np.ndarray,
    epochs: np.ndarray,
    chunks: np.ndarray,
    alphas: Sequence[float],
) -> tuple[np.ndarray, np.ndarray]:
    predictions, selected, _ = _nested_group_predictions_with_coefficients(
        X, Y, epochs, chunks, alphas
    )
    return predictions, selected


def _nested_group_predictions_with_coefficients(
    X: np.ndarray,
    Y: np.ndarray,
    epochs: np.ndarray,
    chunks: np.ndarray,
    alphas: Sequence[float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Outer-epoch predictions plus coefficients fitted without that epoch."""
    epochs = np.asarray(epochs)
    chunks = np.asarray(chunks)
    X = np.asarray(X, dtype=float)
    Y = _as_2d(Y)
    unique_epochs = np.unique(epochs)
    if unique_epochs.size < 2:
        raise ValueError("At least two outer tracking epochs are required.")
    predictions = np.full_like(_as_2d(Y), np.nan, dtype=float)
    selected = np.full(unique_epochs.size, np.nan, dtype=float)
    coefficients = np.full(
        (unique_epochs.size, X.shape[1], Y.shape[1]), np.nan, dtype=float
    )

    for fold, epoch in enumerate(unique_epochs):
        train = epochs != epoch
        test = ~train
        inner = _inner_groups(epochs[train], chunks[train])
        alpha = _choose_alpha(X[train], Y[train], inner, alphas)
        predictions[test], coefficients[fold] = _ridge_fit_predict_with_coefficients(
            X[train], Y[train], X[test], alpha
        )
        selected[fold] = alpha
    if not np.isfinite(predictions).all():
        raise RuntimeError("Cross-validation did not predict every analysis row.")
    return predictions, selected, coefficients


def _inner_groups(epochs: np.ndarray, chunks: np.ndarray) -> np.ndarray:
    """Prefer epoch folds; split one remaining epoch into contiguous thirds."""
    unique_epochs = np.unique(epochs)
    if unique_epochs.size >= 2:
        return np.searchsorted(unique_epochs, epochs).astype(np.int32)

    ordered_chunks = np.unique(chunks)
    n_groups = min(3, ordered_chunks.size)
    if n_groups < 2:
        # This is only an alpha-tuning fallback; the outer score still holds
        # out a complete epoch.
        return np.zeros(epochs.size, dtype=np.int32)
    labels = np.empty(epochs.size, dtype=np.int32)
    for label, subset in enumerate(np.array_split(ordered_chunks, n_groups)):
        labels[np.isin(chunks, subset)] = label
    return labels


def _choose_alpha(
    X: np.ndarray,
    Y: np.ndarray,
    groups: np.ndarray,
    alphas: Sequence[float],
) -> float:
    unique_groups = np.unique(groups)
    if unique_groups.size < 2:
        return float(alphas[len(alphas) // 2])
    losses = np.zeros(len(alphas), dtype=float)
    counts = np.zeros(len(alphas), dtype=int)
    for group in unique_groups:
        train = groups != group
        test = ~train
        if train.sum() < 3 or test.sum() == 0:
            continue
        scale = np.maximum(np.std(Y[train], axis=0, ddof=0), 1e-8)
        for index, alpha in enumerate(alphas):
            prediction = _ridge_fit_predict(X[train], Y[train], X[test], alpha)
            losses[index] += float(np.sum(((Y[test] - prediction) / scale) ** 2))
            counts[index] += int(Y[test].size)
    mean_loss = np.divide(
        losses,
        counts,
        out=np.full_like(losses, np.inf),
        where=counts > 0,
    )
    return float(alphas[int(np.argmin(mean_loss))])


def _ridge_fit_predict(
    X_train: np.ndarray,
    Y_train: np.ndarray,
    X_test: np.ndarray,
    alpha: float,
) -> np.ndarray:
    prediction, _ = _ridge_fit_predict_with_coefficients(
        X_train, Y_train, X_test, alpha
    )
    return prediction


def _ridge_fit_predict_with_coefficients(
    X_train: np.ndarray,
    Y_train: np.ndarray,
    X_test: np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Predict and return coefficients per one training-SD predictor change."""
    X_train = np.asarray(X_train, dtype=float)
    X_test = np.asarray(X_test, dtype=float)
    Y_train = _as_2d(Y_train)
    x_mean = X_train.mean(axis=0)
    x_scale = X_train.std(axis=0, ddof=0)
    x_scale = np.where(x_scale > 1e-8, x_scale, 1.0)
    y_mean = Y_train.mean(axis=0)
    A = (X_train - x_mean) / x_scale
    B = (X_test - x_mean) / x_scale
    gram = A.T @ A
    coefficients = np.linalg.solve(
        gram + float(alpha) * np.eye(gram.shape[0]),
        A.T @ (Y_train - y_mean),
    )
    return B @ coefficients + y_mean, coefficients


def _crossfit_residuals(
    nuisance: np.ndarray,
    values: np.ndarray,
    epochs: np.ndarray,
    alpha: float,
) -> np.ndarray:
    values = _as_2d(values)
    residuals = np.full_like(values, np.nan, dtype=float)
    for epoch in np.unique(epochs):
        train = epochs != epoch
        test = ~train
        prediction = _ridge_fit_predict(
            nuisance[train], values[train], nuisance[test], alpha
        )
        residuals[test] = values[test] - prediction
    return residuals


def _lag_correlation_matrix(
    neural: np.ndarray,
    error: np.ndarray,
    epochs: np.ndarray,
    centers: np.ndarray,
    lags_s: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    n_lags = lags_s.size
    n_channels = neural.shape[1]
    correlations = np.full((n_lags, n_channels), np.nan, dtype=float)
    counts = np.zeros((n_lags, n_channels), dtype=np.int32)

    for lag_index, lag_s in enumerate(lags_s):
        lag_samples = int(round(float(lag_s) * FS_BEHAVIOR))
        epoch_z: list[np.ndarray] = []
        epoch_weights: list[int] = []
        for epoch in np.unique(epochs):
            rows = np.flatnonzero(epochs == epoch)
            by_center = {int(centers[row]): int(row) for row in rows}
            source: list[int] = []
            outcome: list[int] = []
            for row in rows:
                later = by_center.get(int(centers[row]) + lag_samples)
                if later is not None:
                    source.append(int(row))
                    outcome.append(later)
            if len(source) < 4:
                continue
            x = neural[np.asarray(source)]
            y = error[np.asarray(outcome)]
            x = x - x.mean(axis=0, keepdims=True)
            y = y - y.mean()
            denominator = np.sqrt(np.sum(x * x, axis=0) * np.sum(y * y))
            r = np.divide(
                x.T @ y,
                denominator,
                out=np.full(n_channels, np.nan),
                where=denominator > 1e-12,
            )
            epoch_z.append(np.arctanh(np.clip(r, -0.999999, 0.999999)))
            epoch_weights.append(len(source) - 3)

        if epoch_z:
            z = np.vstack(epoch_z)
            weight = np.asarray(epoch_weights, dtype=float)[:, None]
            valid = np.isfinite(z)
            weighted_sum = np.nansum(z * weight, axis=0)
            total_weight = np.sum(valid * weight, axis=0)
            correlations[lag_index] = np.tanh(
                np.divide(
                    weighted_sum,
                    total_weight,
                    out=np.full(n_channels, np.nan),
                    where=total_weight > 0,
                )
            )
            counts[lag_index] = np.sum(
                valid * (np.asarray(epoch_weights)[:, None] + 3), axis=0
            ).astype(np.int32)
    return correlations, counts


def _circular_shift_by_epoch(
    values: np.ndarray,
    epochs: np.ndarray,
    minimum_shift: int,
    rng: np.random.Generator,
) -> np.ndarray:
    shifted = np.empty_like(values)
    for epoch in np.unique(epochs):
        rows = np.flatnonzero(epochs == epoch)
        n = rows.size
        if n <= 2 * minimum_shift:
            shift = max(1, n // 2)
        else:
            shift = int(rng.integers(minimum_shift, n - minimum_shift + 1))
        shifted[rows] = np.roll(values[rows], shift, axis=0)
    return shifted


def _r2(observed: np.ndarray, predicted: np.ndarray) -> float:
    observed = _as_2d(observed)
    predicted = _as_2d(predicted)
    numerator = float(np.sum((observed - predicted) ** 2))
    denominator = float(np.sum((observed - observed.mean(axis=0)) ** 2))
    return float(1.0 - numerator / denominator) if denominator > 1e-12 else np.nan


def _group_pooled_r2(
    observed: np.ndarray,
    predicted: np.ndarray,
    groups: np.ndarray,
) -> float:
    """Pool SSE/SST after centering each held-out epoch independently."""
    numerator = 0.0
    denominator = 0.0
    for group in np.unique(groups):
        use = groups == group
        y = _as_2d(observed[use])
        p = _as_2d(predicted[use])
        numerator += float(np.sum((y - p) ** 2))
        denominator += float(np.sum((y - y.mean(axis=0)) ** 2))
    return float(1.0 - numerator / denominator) if denominator > 1e-12 else np.nan


def _validate_baseline_result(
    result: ModelComparison,
    table: AnalysisTable,
    band: str,
    task: str,
) -> None:
    if result.subject != table.subject or result.band != band or result.task != task:
        raise ValueError("The supplied baseline_result does not match this analysis.")
    if result.n_windows != table.n_windows or result.n_epochs != table.n_epochs:
        raise ValueError("The supplied baseline_result has incompatible rows/folds.")


def _peak_channel_id(channel_ids: np.ndarray, scores: np.ndarray) -> int | None:
    finite = np.isfinite(scores)
    if not finite.any():
        return None
    index = int(np.nanargmax(scores))
    return int(channel_ids[index])


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=float) - np.mean(x)
    y = np.asarray(y, dtype=float) - np.mean(y)
    denominator = float(np.sqrt(np.sum(x * x) * np.sum(y * y)))
    return float(x @ y / denominator) if denominator > 1e-12 else np.nan


def _as_2d(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    return values[:, None] if values.ndim == 1 else values


def _finite_or_none(value: float | None) -> float | None:
    if value is None or not np.isfinite(value):
        return None
    return float(value)


def _array_json(values: np.ndarray) -> list[float | None]:
    return [_finite_or_none(float(value)) for value in np.asarray(values)]
