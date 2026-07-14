from __future__ import annotations

import numpy as np
import pytest

from joystick_replay.config import BANDS, DEFAULT_DATA_DIR, FS_BEHAVIOR
from joystick_replay.data import SubjectRepository


pytestmark = pytest.mark.skipif(
    not DEFAULT_DATA_DIR.is_dir(), reason="public JoystickTrack MAT files are absent"
)


def test_all_public_recordings_match_the_audited_contract() -> None:
    repository = SubjectRepository()
    expected = {
        "FP": (9319, 60, 6, [], 1),
        "GF": (6216, 63, 4, [58], 7234),
        "RH": (3359, 64, 2, [], 0),
        "RR": (6498, 48, 4, [], 0),
    }

    assert repository.available_subjects() == list(expected)
    for subject, (frames, channels, epochs, excluded, rails) in expected.items():
        data = repository.load(subject)
        assert data.n_behavior_samples == frames
        assert data.n_channels == channels
        assert len(data.epochs) == epochs
        assert data.bad_channel_ids.tolist() == excluded
        assert data.rail_sample_count == rails
        assert data.car_250.shape == (frames * 10, channels)
        assert set(data.band_power) == set(BANDS)
        assert all(values.shape == (frames, channels) for values in data.band_power.values())
        assert all(np.isfinite(values).all() for values in data.band_power.values())

        # The paper reports a counter-clockwise revolution in about 6.3 s:
        # angular speed should therefore be approximately 1 radian/s.
        phase = np.unwrap(
            np.arctan2(data.target_y - data.center[1], data.target_x - data.center[0])
        )
        for start, stop in data.epochs:
            omega = np.median(np.diff(phase[start:stop])) * FS_BEHAVIOR
            assert omega == pytest.approx(1.0, abs=0.02)

