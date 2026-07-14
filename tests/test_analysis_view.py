from joystick_replay.analysis_view import analysis_note, build_analysis_figure


def _model(baseline: float, neural: float) -> dict[str, object]:
    return {
        "baseline_r2": baseline,
        "neural_r2": neural,
        "delta_r2": neural - baseline,
        "fold_delta_r2": [0.02, -0.01],
    }


def test_academic_view_reads_current_direction_localization_schema() -> None:
    summary = {
        "FP": {
            "error_models": {"theta": _model(-0.10, -0.04)},
            "kinematic_models": {"theta": _model(0.50, 0.47)},
            "direction_models": {"theta": _model(0.60, 0.62)},
            "direction_localization": {
                "theta": {
                    "channels": [
                        {"channel_id": 1, "delta_r2": -0.002},
                        {"channel_id": 2, "delta_r2": 0.014},
                    ]
                }
            },
            "error_direction_overlap": {
                "theta": {
                    "spearman_r": 0.31,
                    "spearman_permutation_p": 0.08,
                }
            },
            "lagged_error": {
                "theta": {
                    "lags_s": [-0.4, 0.0, 0.4],
                    "channel_ids": [1, 2],
                    "correlations": [
                        [0.01, 0.05],
                        [0.02, 0.06],
                        [0.03, 0.07],
                    ],
                    "max_stat_p": 0.22,
                }
            },
        }
    }

    figure = build_analysis_figure(summary, "FP", "theta", 2)
    names = [trace.name for trace in figure.data]
    assert "Selected E2: direction ΔR²" in names
    assert any("Movement direction" in item.text for item in figure.layout.annotations)

    note = analysis_note(summary, "FP", "theta")
    assert "Movement direction: baseline R² +0.600" in note
    assert "Spearman ρ +0.310" in note
    assert "permutation p = 0.080" in note


def test_low_gamma_view_includes_line_noise_caution() -> None:
    summary = {
        "FP": {
            "error_models": {"low_gamma": _model(-0.2, -0.1)},
            "kinematic_models": {"low_gamma": _model(0.4, 0.3)},
            "lagged_error": {"low_gamma": {"max_stat_p": None}},
        }
    }

    figure = build_analysis_figure(summary, "FP", "low_gamma", 1)
    captions = " ".join(item.text or "" for item in figure.layout.annotations)
    assert "60 Hz" in captions
    assert "60 Hz" in analysis_note(summary, "FP", "low_gamma")
