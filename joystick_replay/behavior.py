"""Behavioral features computed at the coordinates' native 25-Hz rate."""

from __future__ import annotations

import numpy as np
from scipy import signal

from .config import FS_BEHAVIOR


def contiguous_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return half-open intervals for contiguous True values."""
    mask = np.asarray(mask, dtype=bool)
    padded = np.r_[False, mask, False]
    starts = np.flatnonzero(np.diff(padded.astype(np.int8)) == 1)
    stops = np.flatnonzero(np.diff(padded.astype(np.int8)) == -1)
    return [(int(start), int(stop)) for start, stop in zip(starts, stops)]


def detect_tracking_epochs(
    target_x: np.ndarray,
    target_y: np.ndarray,
    *,
    minimum_duration_s: float = 50.0,
) -> np.ndarray:
    """Recover long target-motion periods without inventing trial labels.

    The target normally advances roughly 560 coordinate units per 25-Hz frame.
    Initialization, pauses, and reset jumps fall outside the 100-2000 range.
    """
    step = np.hypot(np.diff(target_x), np.diff(target_y))
    normal_interval = (step > 100.0) & (step < 2000.0)
    # An interval k connects samples k and k+1, so include the right sample.
    sample_mask = np.r_[normal_interval, False] | np.r_[False, normal_interval]
    minimum_samples = int(round(minimum_duration_s * FS_BEHAVIOR))
    runs = [(start, stop) for start, stop in contiguous_runs(sample_mask)
            if stop - start >= minimum_samples]
    return np.asarray(runs, dtype=np.int64).reshape(-1, 2)


def tracking_mask(n_samples: int, epochs: np.ndarray) -> np.ndarray:
    mask = np.zeros(n_samples, dtype=bool)
    for start, stop in epochs:
        mask[int(start):int(stop)] = True
    return mask


def estimate_target_geometry(
    target_x: np.ndarray,
    target_y: np.ndarray,
    mask: np.ndarray,
) -> tuple[np.ndarray, float]:
    center = np.array(
        [np.median(target_x[mask]), np.median(target_y[mask])], dtype=float
    )
    radius = float(
        np.median(np.hypot(target_x[mask] - center[0], target_y[mask] - center[1]))
    )
    return center, radius


def _smooth_derivative(values: np.ndarray, radius: float) -> np.ndarray:
    n = values.size
    if n < 5:
        return np.gradient(values / radius, 1.0 / FS_BEHAVIOR)
    window = min(11, n if n % 2 else n - 1)
    window = max(window, 5)
    return signal.savgol_filter(
        values / radius,
        window_length=window,
        polyorder=2,
        deriv=1,
        delta=1.0 / FS_BEHAVIOR,
        mode="interp",
    )


def compute_behavior_features(
    target_x: np.ndarray,
    target_y: np.ndarray,
    cursor_x: np.ndarray,
    cursor_y: np.ndarray,
    epochs: np.ndarray,
    center: np.ndarray,
    radius: float,
) -> dict[str, np.ndarray]:
    """Compute movement/error variables without crossing pause boundaries."""
    n = target_x.size
    names = (
        "error",
        "radial_error",
        "tangential_error",
        "cursor_speed",
        "correction_rate",
        "cursor_heading",
        "target_heading",
        "cursor_vx",
        "cursor_vy",
    )
    out = {name: np.full(n, np.nan, dtype=np.float32) for name in names}

    for start, stop in epochs:
        sl = slice(int(start), int(stop))
        tx, ty = target_x[sl], target_y[sl]
        cx, cy = cursor_x[sl], cursor_y[sl]

        # Error vector points from cursor toward target.
        ex, ey = tx - cx, ty - cy
        distance = np.hypot(ex, ey) / radius

        radial_x, radial_y = tx - center[0], ty - center[1]
        radial_norm = np.maximum(np.hypot(radial_x, radial_y), 1e-8)
        radial_x, radial_y = radial_x / radial_norm, radial_y / radial_norm
        tangent_x, tangent_y = -radial_y, radial_x
        cursor_minus_target_x = cx - tx
        cursor_minus_target_y = cy - ty

        cvx = _smooth_derivative(cx, radius)
        cvy = _smooth_derivative(cy, radius)
        tvx = _smooth_derivative(tx, radius)
        tvy = _smooth_derivative(ty, radius)
        derror = _smooth_derivative(distance, 1.0)

        out["error"][sl] = distance
        out["radial_error"][sl] = (
            cursor_minus_target_x * radial_x + cursor_minus_target_y * radial_y
        ) / radius
        out["tangential_error"][sl] = (
            cursor_minus_target_x * tangent_x + cursor_minus_target_y * tangent_y
        ) / radius
        out["cursor_vx"][sl] = cvx
        out["cursor_vy"][sl] = cvy
        out["cursor_speed"][sl] = np.hypot(cvx, cvy)
        # Positive means cursor-target distance is shrinking.
        out["correction_rate"][sl] = -derror
        out["cursor_heading"][sl] = np.degrees(np.arctan2(cvy, cvx))
        out["target_heading"][sl] = np.degrees(np.arctan2(tvy, tvx))

    return out
