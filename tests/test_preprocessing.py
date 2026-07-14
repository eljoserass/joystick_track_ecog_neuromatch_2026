from __future__ import annotations

import numpy as np

from joystick_replay.config import BANDS, FS_BEHAVIOR, FS_SPECTRAL
from joystick_replay.preprocessing import (
    band_power_envelopes,
    repair_rail_and_nonfinite,
)


def test_repair_integer_rails_by_channelwise_interpolation() -> None:
    low, high = np.iinfo(np.int16).min, np.iinfo(np.int16).max
    raw = np.array(
        [
            [0, 0],
            [100, 5],
            [low, 10],
            [300, 15],
            [high, 20],
            [500, 25],
        ],
        dtype=np.int16,
    )

    repaired, count = repair_rail_and_nonfinite(raw)

    assert count == 2
    assert repaired.dtype == np.float32
    np.testing.assert_allclose(repaired[:, 0], [0, 100, 200, 300, 400, 500])
    np.testing.assert_allclose(repaired[:, 1], raw[:, 1])
    # The source array must stay untouched because it may be memory-mapped or
    # reused for quality-control reporting.
    assert raw[2, 0] == low
    assert raw[4, 0] == high


def test_repair_nonfinite_float_values() -> None:
    raw = np.array([[1.0], [np.nan], [np.inf], [4.0]], dtype=np.float32)

    repaired, count = repair_rail_and_nonfinite(raw)

    assert count == 2
    assert np.isfinite(repaired).all()
    np.testing.assert_allclose(repaired[:, 0], [1.0, 2.0, 3.0, 4.0])


def test_band_power_is_finite_and_aligned_to_behavior_frames() -> None:
    duration_s = 4
    n_neural = duration_s * FS_SPECTRAL
    n_behavior = duration_s * FS_BEHAVIOR
    time = np.arange(n_neural) / FS_SPECTRAL
    rng = np.random.default_rng(1234)
    car_spectral = np.column_stack(
        [
            np.sin(2 * np.pi * 6 * time),
            np.sin(2 * np.pi * 20 * time + 0.2),
            np.sin(2 * np.pi * 85 * time + 0.5),
        ]
    )
    car_spectral += 0.02 * rng.standard_normal(car_spectral.shape)
    active_mask = np.ones(n_behavior, dtype=bool)

    power = band_power_envelopes(
        car_spectral.astype(np.float32), n_behavior, active_mask
    )

    assert set(power) == set(BANDS)
    for values in power.values():
        assert values.shape == (n_behavior, 3)
        assert values.dtype == np.float32
        assert np.isfinite(values).all()


def test_band_catalog_has_conventional_and_exact_paper_ranges() -> None:
    expected = {
        "delta": (1.0, 4.0),
        "theta": (4.0, 8.0),
        "alpha": (8.0, 13.0),
        "beta": (13.0, 30.0),
        "low_gamma": (30.0, 70.0),
        "high_gamma": (70.0, 100.0),
        "paper_mu_8_12": (8.0, 12.0),
        "paper_beta_18_24": (18.0, 24.0),
        "paper_gamma_35_42": (35.0, 42.0),
        "paper_gamma_42_70": (42.0, 70.0),
        "paper_high_gamma_100_140": (100.0, 140.0),
        "paper_high_gamma_140_190": (140.0, 190.0),
    }

    assert {key: spec["range"] for key, spec in BANDS.items()} == expected


def test_140_190_hz_envelope_survives_spectral_working_rate() -> None:
    duration_s = 12
    n_spectral = duration_s * FS_SPECTRAL
    n_behavior = duration_s * FS_BEHAVIOR
    time = np.arange(n_spectral) / FS_SPECTRAL
    modulation = 1.0 + 0.65 * np.sin(2 * np.pi * 0.5 * time)
    signal_165_hz = modulation * np.sin(2 * np.pi * 165 * time)
    car_spectral = signal_165_hz[:, None].astype(np.float32)
    active_mask = np.ones(n_behavior, dtype=bool)

    power = band_power_envelopes(
        car_spectral,
        n_behavior,
        active_mask,
        channel_chunk_size=1,
    )["paper_high_gamma_140_190"][:, 0]

    expected_envelope = modulation[:: FS_SPECTRAL // FS_BEHAVIOR]
    interior = slice(FS_BEHAVIOR, -FS_BEHAVIOR)
    correlation = np.corrcoef(power[interior], expected_envelope[interior])[0, 1]
    assert correlation > 0.95


def test_paper_high_bands_are_rejected_at_250_hz_nyquist() -> None:
    n_behavior = 100
    too_slow = np.zeros((n_behavior * 10, 2), dtype=np.float32)

    with np.testing.assert_raises_regex(ValueError, "sampling"):
        band_power_envelopes(
            too_slow,
            n_behavior,
            np.ones(n_behavior, dtype=bool),
            sampling_hz=250,
        )
