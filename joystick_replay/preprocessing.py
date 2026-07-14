"""Neural preprocessing used by the visualization cache.

The source paper used common-average referencing and autoregressive spectral
amplitudes in overlapping 333-ms windows.  This replay keeps the paper's CAR
and frequency-band definitions, but uses Hilbert log-power envelopes so colors
can update smoothly at the behavior's native 25-Hz rate.  These are exploratory
visualization features, not a reproduction of the paper's decoder.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage, signal

from .config import BANDS, FS_BEHAVIOR, FS_ECOG, FS_NEURAL, FS_SPECTRAL


def robust_zscore(values: np.ndarray, reference_mask: np.ndarray) -> np.ndarray:
    """Channel-wise robust z-score using active tracking as the reference."""
    reference = values[reference_mask]
    median = np.nanmedian(reference, axis=0, keepdims=True)
    mad = 1.4826 * np.nanmedian(np.abs(reference - median), axis=0, keepdims=True)
    fallback = np.nanstd(reference, axis=0, keepdims=True)
    scale = np.where(mad > 1e-8, mad, np.maximum(fallback, 1e-8))
    return ((values - median) / scale).astype(np.float32)


def repair_rail_and_nonfinite(raw: np.ndarray) -> tuple[np.ndarray, int]:
    """Interpolate exact integer rails and non-finite samples per channel."""
    source_dtype = raw.dtype
    values = np.asarray(raw, dtype=np.float32).copy()
    bad = ~np.isfinite(values)
    if np.issubdtype(source_dtype, np.integer):
        limits = np.iinfo(source_dtype)
        bad |= raw == limits.min
        bad |= raw == limits.max

    count = int(bad.sum())
    for channel in range(values.shape[1]):
        channel_bad = bad[:, channel]
        if not channel_bad.any():
            continue
        good = ~channel_bad
        if good.sum() < 2:
            values[:, channel] = 0.0
            continue
        values[channel_bad, channel] = np.interp(
            np.flatnonzero(channel_bad),
            np.flatnonzero(good),
            values[good, channel],
        )
    return values, count


def good_channel_mask(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Flag grossly flat/noisy channels before common-average referencing."""
    audit = values[::10]
    center = np.median(audit, axis=0)
    scale = 1.4826 * np.median(np.abs(audit - center), axis=0)
    typical = max(float(np.median(scale[scale > 0])), 1e-8)
    ratio = scale / typical
    good = np.isfinite(ratio) & (ratio >= 0.2) & (ratio <= 5.0)
    return good, ratio.astype(np.float32)


def common_average_and_resample(
    values: np.ndarray,
    good: np.ndarray,
    output_hz: int = FS_NEURAL,
) -> np.ndarray:
    """Apply the paper's CAR and resample to a requested working rate."""
    if output_hz <= 0 or output_hz > FS_ECOG:
        raise ValueError(f"output_hz must be in (0, {FS_ECOG}], got {output_hz}.")
    selected = values[:, good]
    selected -= selected.mean(axis=1, keepdims=True)
    return signal.resample_poly(
        selected, output_hz, FS_ECOG, axis=0
    ).astype(np.float32)


def band_power_envelopes(
    car_spectral: np.ndarray,
    n_behavior_samples: int,
    active_mask: np.ndarray,
    *,
    sampling_hz: int = FS_SPECTRAL,
    channel_chunk_size: int = 8,
) -> dict[str, np.ndarray]:
    """Return smooth log-power envelopes aligned to 25-Hz behavior frames.

    Spectral processing defaults to 500 Hz so the acquisition's usable
    140-190 Hz range remains below Nyquist.  Channels are processed in small
    blocks to avoid allocating a recording-sized complex Hilbert array.
    """
    if sampling_hz % FS_BEHAVIOR:
        raise ValueError(
            f"sampling_hz ({sampling_hz}) must be divisible by the behavior "
            f"rate ({FS_BEHAVIOR})."
        )
    if car_spectral.ndim != 2:
        raise ValueError("car_spectral must have shape (samples, channels).")
    if channel_chunk_size < 1:
        raise ValueError("channel_chunk_size must be at least 1.")

    stride = sampling_hz // FS_BEHAVIOR
    expected_samples = n_behavior_samples * stride
    if car_spectral.shape[0] != expected_samples:
        raise ValueError(
            f"Spectral/behavior alignment failed: got {car_spectral.shape[0]} "
            f"samples, expected {expected_samples}."
        )
    if np.asarray(active_mask).shape != (n_behavior_samples,):
        raise ValueError("active_mask must align one-to-one with behavior frames.")
    if not np.asarray(active_mask, dtype=bool).any():
        raise ValueError("active_mask must contain at least one active frame.")

    output: dict[str, np.ndarray] = {}
    n_channels = car_spectral.shape[1]
    for key, spec in BANDS.items():
        low, high = spec["range"]
        if not 0 < low < high < sampling_hz / 2:
            raise ValueError(
                f"Band {key!r} ({low}-{high} Hz) is invalid at "
                f"{sampling_hz} Hz sampling."
            )
        sos = signal.butter(
            4, (low, high), btype="bandpass", fs=sampling_hz, output="sos"
        ).astype(np.float32)
        smoothing = max(1, int(round(spec["smoothing_s"] * sampling_hz)))
        envelope = np.empty((n_behavior_samples, n_channels), dtype=np.float32)

        for first in range(0, n_channels, channel_chunk_size):
            last = min(first + channel_chunk_size, n_channels)
            filtered = signal.sosfiltfilt(
                sos, car_spectral[:, first:last], axis=0
            )
            analytic = signal.hilbert(filtered, axis=0)
            # Avoid abs(...), square(...), and smoothing copies for long files.
            power = np.square(analytic.real) + np.square(analytic.imag)
            del analytic, filtered
            ndimage.uniform_filter1d(
                power,
                size=smoothing,
                axis=0,
                mode="nearest",
                output=power,
            )
            np.maximum(power, np.float32(1e-20), out=power)
            np.log(power, out=power)
            frames = power[::stride]
            envelope[:, first:last] = robust_zscore(frames, active_mask)

        output[key] = envelope
    return output
