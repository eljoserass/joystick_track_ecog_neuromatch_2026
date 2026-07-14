"""Precompute small, leakage-aware summaries consumed by the replay UI."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from joystick_replay.analysis import (
    AnalysisConfig,
    SubjectAnalysis,
    analyze_subject,
    save_summary,
)
from joystick_replay.config import ANALYSIS_RESULTS_DIR, BANDS, SUBJECT_INFO
from joystick_replay.data import SubjectRepository


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compare blocked behavior-only models with behavior+ECoG models and "
            "precompute lagged partial correlations."
        )
    )
    parser.add_argument(
        "--subjects",
        nargs="+",
        type=str.upper,
        choices=tuple(SUBJECT_INFO),
        default=list(SUBJECT_INFO),
    )
    parser.add_argument(
        "--bands",
        nargs="+",
        choices=tuple(BANDS),
        default=list(BANDS),
    )
    parser.add_argument(
        "--permutations",
        type=int,
        default=199,
        help="within-epoch circular shifts per participant/band (default: 199)",
    )
    parser.add_argument(
        "--overlap-permutations",
        type=int,
        default=999,
        help=(
            "electrode-label permutations for error/direction map overlap "
            "within each participant/band (default: 999)"
        ),
    )
    parser.add_argument("--output-dir", type=Path, default=ANALYSIS_RESULTS_DIR)
    return parser


def _rows(results: dict[str, SubjectAnalysis]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for subject, result in results.items():
        for band, error in result.error_models.items():
            movement = result.kinematic_models[band]
            direction = result.direction_models[band]
            direction_map = result.direction_localization[band]
            error_map = result.error_localization[band]
            overlap = result.error_direction_overlap[band]
            lag = result.lagged_error[band]

            direction_peak_position = (
                int((direction_map.channel_ids == direction_map.peak_channel_id).nonzero()[0][0])
                if direction_map.peak_channel_id is not None
                else None
            )
            error_peak_position = (
                int((error_map.channel_ids == error_map.peak_channel_id).nonzero()[0][0])
                if error_map.peak_channel_id is not None
                else None
            )
            rows.append(
                {
                    "subject": subject,
                    "band": band,
                    "band_label": BANDS[band]["label"],
                    "n_windows": error.n_windows,
                    "n_epochs": error.n_epochs,
                    "error_baseline_r2": error.baseline_r2,
                    "error_neural_r2": error.neural_r2,
                    "error_delta_r2": error.delta_r2,
                    "error_positive_folds": int((error.fold_delta_r2 > 0).sum()),
                    "velocity_baseline_r2": movement.baseline_r2,
                    "velocity_neural_r2": movement.neural_r2,
                    "velocity_delta_r2": movement.delta_r2,
                    "velocity_positive_folds": int(
                        (movement.fold_delta_r2 > 0).sum()
                    ),
                    "direction_baseline_r2": direction.baseline_r2,
                    "direction_neural_r2": direction.neural_r2,
                    "direction_delta_r2": direction.delta_r2,
                    "direction_positive_folds": int(
                        (direction.fold_delta_r2 > 0).sum()
                    ),
                    "direction_peak_electrode": direction_map.peak_channel_id,
                    "direction_peak_delta_r2": (
                        direction_map.delta_r2[direction_peak_position]
                        if direction_peak_position is not None
                        else None
                    ),
                    "direction_peak_preferred_deg": (
                        direction_map.preferred_direction_deg[
                            direction_peak_position
                        ]
                        if direction_peak_position is not None
                        else None
                    ),
                    "direction_peak_consistency": (
                        direction_map.preferred_direction_consistency[
                            direction_peak_position
                        ]
                        if direction_peak_position is not None
                        else None
                    ),
                    "error_peak_electrode": error_map.peak_channel_id,
                    "error_peak_delta_r2": (
                        error_map.delta_r2[error_peak_position]
                        if error_peak_position is not None
                        else None
                    ),
                    "map_overlap_pearson_r": overlap.pearson_r,
                    "map_overlap_pearson_p": overlap.pearson_p,
                    "map_overlap_spearman_r": overlap.spearman_r,
                    "map_overlap_spearman_p": overlap.spearman_p,
                    "map_overlap_permutations": overlap.n_permutations,
                    "lag_peak_electrode": lag.peak_channel_id,
                    "lag_peak_s": lag.peak_lag_s,
                    "lag_peak_r": lag.peak_r,
                    "lag_max_stat_p": lag.max_stat_p,
                    "lag_permutations": lag.n_permutations,
                }
            )
    return rows


def _electrode_rows(results: dict[str, SubjectAnalysis]) -> list[dict[str, object]]:
    """Return one transparent localization row per subject/band/electrode."""
    rows: list[dict[str, object]] = []
    for subject, result in results.items():
        for band, direction in result.direction_localization.items():
            error = result.error_localization[band]
            for index, channel_id in enumerate(direction.channel_ids):
                coordinates = (
                    (None, None, None)
                    if direction.electrodes_mni is None
                    else tuple(direction.electrodes_mni[index])
                )
                rows.append(
                    {
                        "subject": subject,
                        "grid_coverage": SUBJECT_INFO[subject]["grid"],
                        "band": band,
                        "band_label": BANDS[band]["label"],
                        "channel_id": int(channel_id),
                        "mni_x": coordinates[0],
                        "mni_y": coordinates[1],
                        "mni_z": coordinates[2],
                        "error_neural_r2": error.neural_r2[index],
                        "error_delta_r2": error.delta_r2[index],
                        "error_coefficient": error.mean_coefficient[index],
                        "direction_neural_r2": direction.neural_r2[index],
                        "direction_delta_r2": direction.delta_r2[index],
                        "direction_coefficient_cos": (
                            direction.mean_coefficient_vectors[index, 0]
                        ),
                        "direction_coefficient_sin": (
                            direction.mean_coefficient_vectors[index, 1]
                        ),
                        "preferred_direction_deg": (
                            direction.preferred_direction_deg[index]
                        ),
                        "preferred_direction_consistency": (
                            direction.preferred_direction_consistency[index]
                        ),
                    }
                )
    return rows


def _write_csv(rows: list[dict[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_readme(rows: list[dict[str, object]], path: Path) -> None:
    positive_error = [row for row in rows if float(row["error_delta_r2"]) > 0]
    positive_velocity = [row for row in rows if float(row["velocity_delta_r2"]) > 0]
    positive_direction = [
        row for row in rows if float(row["direction_delta_r2"]) > 0
    ]
    smallest_p = sorted(
        (row for row in rows if row["lag_max_stat_p"] is not None),
        key=lambda row: float(row["lag_max_stat_p"]),
    )[:8]
    smallest_overlap_p = sorted(
        (row for row in rows if row["map_overlap_spearman_p"] is not None),
        key=lambda row: float(row["map_overlap_spearman_p"]),
    )[:8]
    lines = [
        "# Cross-validated error and direction analysis\n\n",
        "This directory contains the participant-specific results consumed by the "
        "replay and research notebook. Models use non-overlapping 0.4-second "
        "windows, discard cursor-edge windows, leave out complete tracking epochs, "
        "and fit scaling and ridge tuning only on training data. Every configured "
        "band is analyzed by the same pipeline.\n\n",
        "## Estimands\n\n",
        "- `error_delta_r2`: held-out change when all electrodes from one band are "
        "added to cursor velocity/direction, target phase, and time controls.\n",
        "- `velocity_delta_r2`: held-out change when the band is added to distance, "
        "radial/tangential error, target phase, and time controls.\n",
        "- `direction_delta_r2`: held-out change when the band is added to expected "
        "circular direction, speed, error geometry, and time controls. Direction is "
        "represented by its cosine/sine unit vector.\n",
        "- `map_overlap_*`: association across aligned electrode-level error and "
        "direction ΔR² maps. Electrode-label permutation p-values are exploratory; "
        "they do not model spatial autocorrelation or correct across bands/subjects.\n",
        "- Positive values mean added held-out information; negative values mean "
        "the larger model generalized worse. These are associations, not causal or "
        "population-level claims.\n\n",
        "A negative R² means a model predicted a held-out epoch worse than that "
        "epoch's mean. ΔR² is the difference between two held-out scores; it is not "
        "a correlation and does not by itself establish statistical significance.\n\n",
        "## Result audit\n\n",
        f"Across {len(rows)} participant × band comparisons, "
        f"{len(positive_error)} had positive error ΔR² and "
        f"{len(positive_velocity)} had positive velocity ΔR²; "
        f"{len(positive_direction)} had positive direction ΔR². These counts are "
        "descriptive because the bands overlap and the comparisons are not "
        "independent.\n\n",
        "The broad 30–70 Hz feature spans 60-Hz mains frequency. Large effects in "
        "that band require a line-noise-sensitive reanalysis before being described "
        "as neural low gamma.\n\n",
        "## Positive population direction comparisons\n\n",
        "| Participant | Band | Baseline R² | Full R² | ΔR² | Positive epochs |\n",
        "|---|---|---:|---:|---:|---:|\n",
    ]
    for row in positive_direction:
        lines.append(
            f"| {row['subject']} | {row['band_label']} | "
            f"{float(row['direction_baseline_r2']):+.3f} | "
            f"{float(row['direction_neural_r2']):+.3f} | "
            f"{float(row['direction_delta_r2']):+.3f} | "
            f"{row['direction_positive_folds']}/{row['n_epochs']} |\n"
        )
    if not positive_direction:
        lines.append("| — | — | — | — | — | — |\n")
    lines.extend(
        [
        "\nBoth a positive ΔR² and a positive full R² are needed before calling a "
        "model usefully predictive. Fold agreement and replication across people "
        "remain separate requirements.\n\n",
        "## Smallest within-band residual-error lag p-values\n\n",
        "| Participant | Band | Peak electrode | Lag (s) | r | p |\n",
        "|---|---|---:|---:|---:|---:|\n",
        ]
    )
    for row in smallest_p:
        lines.append(
            f"| {row['subject']} | {row['band_label']} | "
            f"E{row['lag_peak_electrode']} | {float(row['lag_peak_s']):+.1f} | "
            f"{float(row['lag_peak_r']):+.3f} | "
            f"{float(row['lag_max_stat_p']):.3f} |\n"
        )
    lines.append(
        "\nA positive lag means band power comes first and residual error later. "
        "Zero-phase envelope filtering prevents precise latency claims, and p-values "
        "above are corrected over lags/electrodes within a band—not over all "
        "participants and bands.\n\n"
    )
    lines.extend(
        [
            "## Smallest error–direction electrode-map permutation p-values\n\n",
            "| Participant | Band | Spearman ρ | Label-permutation p |\n",
            "|---|---|---:|---:|\n",
        ]
    )
    for row in smallest_overlap_p:
        lines.append(
            f"| {row['subject']} | {row['band_label']} | "
            f"{float(row['map_overlap_spearman_r']):+.3f} | "
            f"{float(row['map_overlap_spearman_p']):.3f} |\n"
        )
    lines.append(
        "\nThese label-permutation values do not account for spatial "
        "autocorrelation and are not corrected across participants and bands.\n\n"
    )
    lines.extend(
        [
            "## Files\n\n",
            "- `encoding_summary.json`: model details, fold scores, lag matrices, "
            "and electrode maps used by the app.\n",
            "- `encoding_summary.csv`: one row per participant and band.\n",
            "- `encoding_electrodes.csv`: one row per participant, band, and "
            "electrode for explicit localization auditing.\n",
            "\nThe executable research record is "
            "[`notebooks/03_error_direction_hypothesis.ipynb`](../../notebooks/03_error_direction_hypothesis.ipynb).\n",
        ]
    )
    path.write_text("".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.permutations < 0 or args.overlap_permutations < 0:
        raise SystemExit("permutation counts must be non-negative")
    repository = SubjectRepository()
    config = AnalysisConfig()
    results: dict[str, SubjectAnalysis] = {}
    for subject in args.subjects:
        print(f"Analyzing {subject}: {len(args.bands)} bands …", flush=True)
        results[subject] = analyze_subject(
            repository.load(subject),
            config,
            bands=args.bands,
            lag_permutations=args.permutations,
            overlap_permutations=args.overlap_permutations,
        )

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    save_summary(results, output / "encoding_summary.json")
    rows = _rows(results)
    _write_csv(rows, output / "encoding_summary.csv")
    _write_csv(_electrode_rows(results), output / "encoding_electrodes.csv")
    _write_readme(rows, output / "README.md")
    print(f"Wrote {len(rows)} participant × band rows to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
