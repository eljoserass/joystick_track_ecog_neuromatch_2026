from types import SimpleNamespace

import numpy as np

from joystick_replay.analysis import (
    AnalysisConfig,
    AnalysisTable,
    SubjectAnalysis,
    build_analysis_table,
    compare_direction_models,
    compare_error_models,
    compare_kinematic_models,
    electrode_score_overlap,
    lagged_partial_correlations,
    save_summary,
    single_electrode_direction_scores,
    single_electrode_error_scores,
)


def _replay_like_subject() -> SimpleNamespace:
    rng = np.random.default_rng(4)
    n = 320
    epochs = np.array([[0, 150], [170, 320]])
    tracking = np.zeros(n, dtype=bool)
    for start, stop in epochs:
        tracking[start:stop] = True
    phase = np.linspace(0, 5 * np.pi, n)
    target_x = 100 * np.cos(phase)
    target_y = 100 * np.sin(phase)
    cursor_x = 92 * np.cos(phase - 0.15)
    cursor_y = 92 * np.sin(phase - 0.15)
    vx = np.gradient(cursor_x / 100, 1 / 25)
    vy = np.gradient(cursor_y / 100, 1 / 25)
    speed = np.hypot(vx, vy)
    radial = np.full(n, -0.08)
    tangent = np.full(n, -0.14)
    error = np.hypot(radial, tangent)
    edge = np.zeros(n, dtype=bool)
    edge[33] = True
    return SimpleNamespace(
        subject="SYN",
        epochs=epochs,
        tracking_mask=tracking,
        edge_mask=edge,
        center=np.array([0.0, 0.0]),
        target_x=target_x,
        target_y=target_y,
        error=error,
        radial_error=radial,
        tangential_error=tangent,
        cursor_vx=vx,
        cursor_vy=vy,
        cursor_speed=speed,
        cursor_heading=np.degrees(np.arctan2(vy, vx)),
        band_power={
            "theta": rng.normal(size=(n, 3)),
            "beta": rng.normal(size=(n, 3)),
        },
        channel_ids=np.array([2, 5, 9]),
    )


def test_build_table_never_crosses_epochs_or_edge_samples():
    data = _replay_like_subject()
    config = AnalysisConfig(window_s=0.4, trim_s=0.4, lags_s=(0.0, 0.4))
    table = build_analysis_table(data, config)

    assert table.n_epochs == 2
    assert table.band_power["theta"].shape == (table.n_windows, 3)
    assert table.kinematic_controls.shape[1] == 8
    assert table.error_controls.shape[1] == 6
    assert table.direction_controls.shape[1] == 7
    np.testing.assert_allclose(
        np.linalg.norm(table.direction, axis=1), 1.0, atol=1e-12
    )
    width = config.window_samples
    for center, epoch in zip(table.centers, table.epochs):
        start = center - width // 2
        stop = start + width
        epoch_start, epoch_stop = data.epochs[epoch]
        assert epoch_start <= start < stop <= epoch_stop
        assert not data.edge_mask[start:stop].any()
        assert data.tracking_mask[start:stop].all()


def _predictive_table(seed: int = 12) -> AnalysisTable:
    rng = np.random.default_rng(seed)
    n_epochs, per_epoch = 5, 72
    n = n_epochs * per_epoch
    epochs = np.repeat(np.arange(n_epochs), per_epoch)
    within = np.tile(np.arange(per_epoch), n_epochs)
    centers = epochs * 10_000 + within * 10 + 5
    chunks = epochs * 100 + within // 12
    kinematic = rng.normal(size=(n, 8))
    error_state = rng.normal(size=(n, 6))
    neural = rng.normal(size=(n, 5))
    error = (
        kinematic @ np.array([0.35, -0.2, 0.1, 0.0, 0.0, 0.2, -0.1, 0.0])
        + 1.25 * neural[:, 0]
        + rng.normal(scale=0.16, size=n)
    )
    velocity = error_state @ rng.normal(scale=0.25, size=(6, 2))
    velocity[:, 0] += 1.05 * neural[:, 1]
    velocity[:, 1] -= 0.80 * neural[:, 1]
    velocity += rng.normal(scale=0.18, size=(n, 2))
    direction_angle = rng.uniform(-np.pi, np.pi, size=n)
    direction = np.column_stack(
        (np.cos(direction_angle), np.sin(direction_angle))
    )
    direction_controls = rng.normal(size=(n, 7))
    # Electrode 3 has stable direction information that is independent of the
    # task/error controls. Other electrodes retain their earlier roles.
    neural[:, 2] = direction[:, 0] + rng.normal(scale=0.05, size=n)
    return AnalysisTable(
        subject="SYN",
        centers=centers,
        epochs=epochs,
        chunks=chunks,
        error=error,
        velocity=velocity,
        kinematic_controls=kinematic,
        error_controls=error_state,
        band_power={"theta": neural},
        channel_ids=np.arange(1, 6),
        window_s=0.4,
        direction=direction,
        direction_controls=direction_controls,
        electrodes_mni=np.arange(15, dtype=float).reshape(5, 3),
    )


def test_nested_epoch_models_find_stable_incremental_information():
    table = _predictive_table()
    config = AnalysisConfig(window_s=0.4, ridge_alphas=(0.1, 1.0, 10.0))

    error_result = compare_error_models(table, "theta", config)
    movement_result = compare_kinematic_models(table, "theta", config)

    assert error_result.delta_r2 > 0.70
    assert movement_result.delta_r2 > 0.45
    assert np.all(error_result.fold_delta_r2 > 0.4)
    assert np.isfinite(error_result.neural_prediction).all()
    assert error_result.baseline_alpha.shape == (5,)


def test_direction_population_and_single_electrode_scores_are_held_out():
    table = _predictive_table()
    config = AnalysisConfig(window_s=0.4, ridge_alphas=(0.1, 1.0, 10.0))

    population = compare_direction_models(table, "theta", config)
    localization = single_electrode_direction_scores(
        table, "theta", config, baseline_result=population
    )
    error_population = compare_error_models(table, "theta", config)
    error_localization = single_electrode_error_scores(
        table, "theta", config, baseline_result=error_population
    )
    overlap = electrode_score_overlap(
        error_localization, localization, n_permutations=49, random_state=3
    )

    assert population.task == "direction_from_task_error_geometry"
    assert population.delta_r2 > 0.35
    assert localization.peak_channel_id == 3
    assert localization.delta_r2[2] > 0.35
    assert localization.preferred_direction_consistency[2] > 0.9
    # Electrode 3 predicts the cosine component, so its coefficient points
    # close to zero degrees in (cos heading, sin heading) space.
    angle = localization.preferred_direction_deg[2]
    assert min(angle, 360 - angle) < 10
    assert localization.fold_delta_r2.shape == (5, 5)
    assert localization.coefficient_vectors.shape == (5, 5, 2)
    assert localization.electrodes_mni.shape == (5, 3)
    np.testing.assert_array_equal(overlap.channel_ids, table.channel_ids)
    np.testing.assert_allclose(overlap.error_delta_r2, error_localization.delta_r2)
    np.testing.assert_allclose(overlap.direction_delta_r2, localization.delta_r2)
    assert 0 < overlap.pearson_p <= 1
    assert 0 < overlap.spearman_p <= 1


def _lagged_table(seed: int = 8) -> AnalysisTable:
    rng = np.random.default_rng(seed)
    n_epochs, per_epoch = 5, 100
    n = n_epochs * per_epoch
    epochs = np.repeat(np.arange(n_epochs), per_epoch)
    within = np.tile(np.arange(per_epoch), n_epochs)
    centers = epochs * 10_000 + within * 10 + 5
    chunks = epochs * 100 + within // 16
    nuisance = rng.normal(size=(n, 8))
    neural = rng.normal(size=(n, 3))
    error = rng.normal(scale=0.08, size=n)
    for epoch in range(n_epochs):
        rows = np.flatnonzero(epochs == epoch)
        error[rows[1:]] += 1.4 * neural[rows[:-1], 0]
    return AnalysisTable(
        subject="LAG",
        centers=centers,
        epochs=epochs,
        chunks=chunks,
        error=error,
        velocity=rng.normal(size=(n, 2)),
        kinematic_controls=nuisance,
        error_controls=rng.normal(size=(n, 6)),
        band_power={"beta": neural},
        channel_ids=np.array([7, 8, 9]),
        window_s=0.4,
    )


def test_lag_convention_and_circular_max_statistic():
    table = _lagged_table()
    config = AnalysisConfig(
        window_s=0.4,
        lags_s=(-0.4, 0.0, 0.4, 0.8),
        random_state=2,
    )
    result = lagged_partial_correlations(
        table, "beta", config, n_permutations=39
    )

    assert result.peak_channel_id == 7
    assert result.peak_lag_s == 0.4  # neural now, error one window later
    assert result.peak_r > 0.95
    assert result.max_stat_p <= 0.05
    assert result.correlations.shape == (4, 3)


def test_compact_summary_is_json_serializable(tmp_path):
    table = _predictive_table()
    config = AnalysisConfig(window_s=0.4, lags_s=(0.0,))
    error = compare_error_models(table, "theta", config)
    movement = compare_kinematic_models(table, "theta", config)
    lag = lagged_partial_correlations(table, "theta", config)
    result = SubjectAnalysis(
        subject="SYN",
        config=config,
        error_models={"theta": error},
        kinematic_models={"theta": movement},
        lagged_error={"theta": lag},
    )

    destination = save_summary(result, tmp_path / "analysis.json")
    text = destination.read_text()
    assert '"delta_r2"' in text
    assert '"correlations"' in text
    assert '"direction_models"' in text
    assert '"direction_localization"' in text
    assert '"error_localization"' in text
    assert '"error_direction_overlap"' in text
