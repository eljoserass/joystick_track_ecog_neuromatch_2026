from __future__ import annotations

import numpy as np

from joystick_replay.behavior import (
    compute_behavior_features,
    contiguous_runs,
    detect_tracking_epochs,
    tracking_mask,
)
from joystick_replay.config import FS_BEHAVIOR


def test_contiguous_runs_are_half_open() -> None:
    mask = np.array([False, True, True, False, True, False])

    assert contiguous_runs(mask) == [(1, 3), (4, 5)]


def test_detect_tracking_epoch_from_circular_target_motion() -> None:
    """Stationary lead-in/tail must not leak into a recovered epoch."""
    start = 50
    stop = start + 60 * FS_BEHAVIOR
    n_samples = stop + 50
    angle = np.arange(stop - start) / FS_BEHAVIOR  # 1 radian/s
    moving_x = 14_000.0 * np.cos(angle)
    moving_y = 14_000.0 * np.sin(angle)

    target_x = np.empty(n_samples)
    target_y = np.empty(n_samples)
    target_x[:start], target_y[:start] = moving_x[0], moving_y[0]
    target_x[start:stop], target_y[start:stop] = moving_x, moving_y
    target_x[stop:], target_y[stop:] = moving_x[-1], moving_y[-1]

    epochs = detect_tracking_epochs(target_x, target_y)

    np.testing.assert_array_equal(epochs, [[start, stop]])
    recovered = tracking_mask(n_samples, epochs)
    assert not recovered[start - 1]
    assert recovered[start]
    assert recovered[stop - 1]
    assert not recovered[stop]
    assert recovered.sum() == stop - start


def test_behavior_feature_sign_conventions_and_pause_boundaries() -> None:
    n_active = 101
    n_samples = n_active + 4
    active = np.arange(n_active)
    target_x = np.ones(n_samples)
    target_y = np.zeros(n_samples)

    # At target angle zero, +x is radially outward and +y is forward along the
    # counter-clockwise tangent. The cursor approaches radially while staying
    # a fixed distance ahead in the tangential direction.
    cursor_x = np.ones(n_samples)
    cursor_y = np.zeros(n_samples)
    cursor_x[:n_active] = np.linspace(2.0, 1.1, n_active)
    cursor_y[:n_active] = 0.25
    epochs = np.array([[0, n_active]], dtype=np.int64)

    features = compute_behavior_features(
        target_x,
        target_y,
        cursor_x,
        cursor_y,
        epochs,
        center=np.array([0.0, 0.0]),
        radius=1.0,
    )

    interior = active[6:-6]
    assert np.all(features["radial_error"][interior] > 0)
    assert np.all(features["tangential_error"][interior] > 0)
    assert np.all(features["cursor_vx"][interior] < 0)
    assert np.all(features["correction_rate"][interior] > 0)
    np.testing.assert_allclose(
        features["error"][:n_active],
        np.hypot(target_x[:n_active] - cursor_x[:n_active], -cursor_y[:n_active]),
        rtol=2e-6,
    )

    # Feature computation is segmented: pauses remain missing rather than
    # inheriting a derivative across an epoch boundary.
    for values in features.values():
        assert np.isnan(values[n_active:]).all()

