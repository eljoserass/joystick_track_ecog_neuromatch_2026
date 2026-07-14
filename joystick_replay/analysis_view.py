"""Publication-style views over the precomputed held-out analysis summary."""

from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .config import ANALYSIS_RESULTS_DIR, BANDS


DEFAULT_SUMMARY_PATH = ANALYSIS_RESULTS_DIR / "encoding_summary.json"


@lru_cache(maxsize=4)
def load_analysis_summary(path: str | Path = DEFAULT_SUMMARY_PATH) -> dict[str, Any]:
    """Load the small generated JSON once; return an empty mapping if absent."""
    source = Path(path)
    if not source.is_file():
        return {}
    value = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Analysis summary at {source} must contain a JSON object.")
    return value


def _empty_figure(message: str) -> go.Figure:
    fig = go.Figure()
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        margin={"l": 36, "r": 36, "t": 36, "b": 36},
        annotations=[
            {
                "text": message,
                "x": 0.5,
                "y": 0.5,
                "xref": "paper",
                "yref": "paper",
                "showarrow": False,
                "font": {"color": "#5f6770", "size": 12},
            }
        ],
    )
    return fig


def _band_label(key: str) -> str:
    """Compact labels keep every candidate band legible at equal weight."""
    spec = BANDS.get(key, {})
    low, high = spec.get("range", (np.nan, np.nan))
    conventional = {
        "delta": "delta",
        "theta": "theta",
        "alpha": "alpha",
        "beta": "beta",
        "low_gamma": "low gamma",
        "high_gamma": "high gamma",
    }
    name = conventional.get(key, "Schalk 07")
    return f"{name}<br>{low:g}–{high:g} Hz"


def _number(value: Any) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return result if np.isfinite(result) else float("nan")


def _series(models: Mapping[str, Any], bands: list[str], key: str) -> list[float]:
    return [
        _number(models.get(band, {}).get(key))
        if isinstance(models.get(band), Mapping)
        else float("nan")
        for band in bands
    ]


def _fold_description(model: Any) -> str:
    if not isinstance(model, Mapping):
        return "fold results unavailable"
    folds = [_number(value) for value in model.get("fold_delta_r2", [])]
    finite = [value for value in folds if np.isfinite(value)]
    if not finite:
        return "fold results unavailable"
    positive = sum(value > 0 for value in finite)
    return f"ΔR² > 0 in {positive}/{len(finite)} held-out epochs"


def _contains_60_hz(band_key: str) -> bool:
    low, high = BANDS.get(band_key, {}).get("range", (np.nan, np.nan))
    return bool(np.isfinite(low) and np.isfinite(high) and low <= 60.0 <= high)


def _selected_electrode_direction_delta(
    model: Any, channel_id: int
) -> float | None:
    """Read an optional single-electrode direction result from the summary."""
    if not isinstance(model, Mapping):
        return None
    # Current summaries use explicit channel records.  Accept the earlier
    # flat-array draft as a fallback so cached development results remain
    # readable.
    channels = model.get("channels", [])
    if isinstance(channels, list):
        for row in channels:
            if not isinstance(row, Mapping):
                continue
            if int(row.get("channel_id", -1)) == int(channel_id):
                value = _number(row.get("delta_r2"))
                return value if np.isfinite(value) else None
    ids = np.asarray(model.get("electrode_ids", []), dtype=int)
    values = np.asarray(model.get("electrode_delta_r2", []), dtype=float)
    if ids.ndim == 1 and values.ndim == 1 and ids.size == values.size:
        matches = np.flatnonzero(ids == int(channel_id))
        if matches.size:
            value = float(values[int(matches[0])])
            return value if np.isfinite(value) else None
    return None


def build_analysis_figure(
    summary: Mapping[str, Any],
    subject: str,
    band_key: str,
    channel_id: int,
) -> go.Figure:
    """Compare held-out model scores and show an explicitly exploratory lag scan."""
    participant = summary.get(subject)
    if not isinstance(participant, Mapping):
        return _empty_figure(
            "No precomputed result. Run: python scripts/precompute_analysis.py"
        )

    error_models = participant.get("error_models", {})
    movement_models = participant.get("kinematic_models", {})
    direction_models = participant.get("direction_models", {})
    direction_localization = participant.get("direction_localization", {})
    lagged = participant.get("lagged_error", {})
    if not isinstance(error_models, Mapping):
        error_models = {}
    if not isinstance(movement_models, Mapping):
        movement_models = {}
    if not isinstance(direction_models, Mapping):
        direction_models = {}
    if not isinstance(direction_localization, Mapping):
        direction_localization = {}
    if not isinstance(lagged, Mapping):
        lagged = {}

    ordered = [
        key
        for key in BANDS
        if key in error_models or key in movement_models or key in direction_models
    ]
    if not ordered:
        return _empty_figure("No band comparisons were found in the analysis summary.")
    if band_key not in ordered:
        band_key = ordered[0]

    tasks: list[tuple[str, str, str, Mapping[str, Any]]] = [
        ("A", "Error distance", "baseline: movement controls", error_models),
        ("B", "Cursor velocity", "baseline: error geometry", movement_models),
    ]
    if any(key in direction_models for key in ordered):
        tasks.append(
            ("C", "Movement direction", "baseline: non-neural controls", direction_models)
        )

    n_rows = len(tasks)
    specs: list[list[dict[str, Any] | None]] = [
        [{"secondary_y": True}, {"rowspan": n_rows}]
    ]
    specs.extend([[{"secondary_y": True}, None] for _ in range(1, n_rows)])
    titles = [
        f"{letter}. {name} <span style='font-size:10px;color:#68717a'>({baseline})</span>"
        for letter, name, baseline, _models in tasks
    ]
    subplot_titles = [titles[0], "Exploratory lag scan · selected electrode"] + titles[1:]
    fig = make_subplots(
        rows=n_rows,
        cols=2,
        specs=specs,
        shared_xaxes=True,
        column_widths=[0.70, 0.30],
        horizontal_spacing=0.13,
        vertical_spacing=0.10 if n_rows == 2 else 0.075,
        subplot_titles=tuple(subplot_titles),
    )

    labels = [_band_label(key) for key in ordered]
    selected_position = ordered.index(band_key)
    # Selection is shown by the neutral column, not by making one result larger
    # or more saturated than its peers.
    marker_sizes = [7 for _key in ordered]
    marker_widths = [0.9 for _key in ordered]
    full_labels = [str(BANDS[key].get("label", key)) for key in ordered]

    for row, (_letter, _name, _baseline, models) in enumerate(tasks, start=1):
        baseline = _series(models, ordered, "baseline_r2")
        neural = _series(models, ordered, "neural_r2")
        delta = _series(models, ordered, "delta_r2")

        connector_x: list[str | None] = []
        connector_y: list[float | None] = []
        for label, baseline_value, neural_value in zip(labels, baseline, neural):
            if np.isfinite(baseline_value) and np.isfinite(neural_value):
                connector_x.extend([label, label, None])
                connector_y.extend([baseline_value, neural_value, None])
        fig.add_trace(
            go.Scatter(
                x=connector_x,
                y=connector_y,
                mode="lines",
                line={"color": "#c7ccd1", "width": 1},
                hoverinfo="skip",
                showlegend=False,
            ),
            row=row,
            col=1,
            secondary_y=False,
        )
        fig.add_trace(
            go.Scatter(
                x=labels,
                y=baseline,
                mode="markers",
                name="Baseline controls: R²",
                legendgroup="baseline",
                showlegend=row == 1,
                marker={
                    "symbol": "circle-open",
                    "size": marker_sizes,
                    "color": "#6f7780",
                    "line": {"color": "#4f565d", "width": marker_widths},
                },
                text=full_labels,
                hovertemplate="%{text}<br>baseline held-out R² = %{y:+.3f}<extra></extra>",
            ),
            row=row,
            col=1,
            secondary_y=False,
        )
        fig.add_trace(
            go.Scatter(
                x=labels,
                y=neural,
                mode="markers",
                name="Controls + all electrodes: R²",
                legendgroup="neural",
                showlegend=row == 1,
                marker={
                    "symbol": "circle",
                    "size": marker_sizes,
                    "color": "#355f7d",
                    "line": {"color": "#203c50", "width": marker_widths},
                },
                text=full_labels,
                hovertemplate="%{text}<br>full neural held-out R² = %{y:+.3f}<extra></extra>",
            ),
            row=row,
            col=1,
            secondary_y=False,
        )
        delta_text = [
            f"{full_label}<br>ΔR² = full neural R² − baseline R²"
            f"<br>{_fold_description(models.get(key))}"
            for key, full_label in zip(ordered, full_labels)
        ]
        fig.add_trace(
            go.Scatter(
                x=labels,
                y=delta,
                mode="markers",
                name="Increment from neural data: ΔR²",
                legendgroup="delta",
                showlegend=row == 1,
                marker={
                    "symbol": "diamond",
                    "size": marker_sizes,
                    "color": "#a45a44",
                    "line": {"color": "#733e2f", "width": marker_widths},
                },
                text=delta_text,
                hovertemplate="%{text}<br>held-out ΔR² = %{y:+.3f}<extra></extra>",
            ),
            row=row,
            col=1,
            secondary_y=True,
        )

        # A light gray column communicates UI selection only; it is deliberately
        # neutral and does not encode rank or statistical preference.
        fig.add_vrect(
            x0=selected_position - 0.42,
            x1=selected_position + 0.42,
            fillcolor="rgba(45, 52, 58, 0.055)",
            line_width=0,
            layer="below",
            row=row,
            col=1,
        )

        if _name == "Movement direction":
            selected_delta = _selected_electrode_direction_delta(
                direction_localization.get(band_key), channel_id
            )
            if selected_delta is not None:
                fig.add_trace(
                    go.Scatter(
                        x=[labels[selected_position]],
                        y=[selected_delta],
                        mode="markers",
                        name=f"Selected E{int(channel_id)}: direction ΔR²",
                        marker={
                            "symbol": "x",
                            "size": 9,
                            "color": "#2f3438",
                            "line": {"width": 1},
                        },
                        hovertemplate=(
                            f"E{int(channel_id)} · {BANDS[band_key]['label']}"
                            "<br>single-electrode direction ΔR² = %{y:+.3f}"
                            "<extra></extra>"
                        ),
                    ),
                    row=row,
                    col=1,
                    secondary_y=True,
                )

    lag = lagged.get(band_key, {})
    lags = np.asarray(lag.get("lags_s", []), dtype=float) if isinstance(lag, Mapping) else np.array([])
    channels = (
        np.asarray(lag.get("channel_ids", []), dtype=int)
        if isinstance(lag, Mapping)
        else np.array([], dtype=int)
    )
    correlations = (
        np.asarray(lag.get("correlations", []), dtype=float)
        if isinstance(lag, Mapping)
        else np.array([])
    )
    if correlations.ndim == 2 and correlations.shape == (lags.size, channels.size):
        matches = np.flatnonzero(channels == int(channel_id))
        selected_channel_position = int(matches[0]) if matches.size else 0
        if channels.size:
            selected_actual = int(channels[selected_channel_position])
            fig.add_trace(
                go.Scatter(
                    x=lags,
                    y=correlations[:, selected_channel_position],
                    mode="lines+markers",
                    line={"color": "#355f7d", "width": 1.6},
                    marker={"size": 5, "color": "#355f7d"},
                    name=f"Exploratory lag: E{selected_actual}",
                    showlegend=False,
                    hovertemplate=(
                        "lag = %{x:+.1f} s (positive: neural first)"
                        "<br>partial r = %{y:+.3f}<extra></extra>"
                    ),
                ),
                row=1,
                col=2,
            )
    else:
        fig.add_annotation(
            x=0.5,
            y=0.5,
            xref="x domain",
            yref="y domain",
            text="No lag result for this band",
            showarrow=False,
            font={"size": 11, "color": "#68717a"},
            row=1,
            col=2,
        )

    fig.add_hline(
        y=0,
        line={"color": "#848b91", "width": 0.8, "dash": "dot"},
        row=1,
        col=2,
    )

    axis = {
        "showgrid": True,
        "gridcolor": "#e6e8ea",
        "gridwidth": 0.7,
        "showline": True,
        "linecolor": "#8a9197",
        "linewidth": 0.8,
        "ticks": "outside",
        "tickcolor": "#8a9197",
        "tickfont": {"color": "#42484e", "size": 8},
        "zeroline": True,
        "zerolinecolor": "#8a9197",
        "zerolinewidth": 0.8,
    }
    for row in range(1, n_rows + 1):
        fig.update_xaxes(
            **axis,
            categoryorder="array",
            categoryarray=labels,
            showticklabels=row == n_rows,
            tickangle=-38,
            row=row,
            col=1,
        )
        fig.update_yaxes(
            **axis,
            rangemode="tozero",
            title_text="held-out R²",
            title_font={"size": 9, "color": "#42484e"},
            row=row,
            col=1,
            secondary_y=False,
        )
        fig.update_yaxes(
            showgrid=False,
            showline=True,
            linecolor="#b1b6bb",
            linewidth=0.7,
            ticks="outside",
            tickcolor="#a45a44",
            tickfont={"color": "#8a4b39", "size": 8},
            zeroline=True,
            zerolinecolor="#b88676",
            zerolinewidth=0.7,
            rangemode="tozero",
            title_text="ΔR²",
            title_font={"size": 9, "color": "#8a4b39"},
            row=row,
            col=1,
            secondary_y=True,
        )
    fig.update_xaxes(
        **axis,
        title_text="lag (s); positive means neural activity precedes error",
        title_font={"size": 9, "color": "#42484e"},
        row=1,
        col=2,
    )
    fig.update_yaxes(
        **axis,
        title_text="partial correlation r",
        title_font={"size": 9, "color": "#42484e"},
        row=1,
        col=2,
    )

    selected_label = str(BANDS[band_key].get("label", band_key))
    fig.add_annotation(
        x=0,
        y=1.18,
        xref="paper",
        yref="paper",
        xanchor="left",
        text=(
            f"<b>{subject}</b> · held-out model comparison · "
            f"gray column marks the selected band: {selected_label}"
        ),
        showarrow=False,
        font={"size": 12, "color": "#2f3438"},
    )
    caption = (
        "Baseline R² and full neural R² use the left axes; ΔR² = full − "
        "baseline uses the rust-colored right axes. Lag correlations are descriptive: "
        "neither electrode nor lag is treated here as a held-out confirmatory choice."
    )
    if _contains_60_hz(band_key):
        caption += (
            " <b>Caution:</b> the selected band contains 60 Hz and may include "
            "residual mains contamination."
        )
    fig.add_annotation(
        x=0,
        y=-0.29,
        xref="paper",
        yref="paper",
        xanchor="left",
        align="left",
        text=caption,
        showarrow=False,
        font={"size": 9, "color": "#555d64"},
    )

    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font={
            "family": "Inter, Arial, sans-serif",
            "color": "#2f3438",
            "size": 10,
        },
        margin={"l": 64, "r": 70, "t": 92, "b": 132},
        legend={
            "orientation": "h",
            "x": 1,
            "y": 1.18,
            "xanchor": "right",
            "yanchor": "middle",
            "font": {"size": 9, "color": "#42484e"},
            "bgcolor": "rgba(255,255,255,0)",
            "borderwidth": 0,
            "traceorder": "normal",
        },
        bargap=0.5,
        hoverlabel={"bgcolor": "#ffffff", "font": {"color": "#252a2e", "size": 11}},
        uirevision=f"analysis-{subject}-{band_key}-{int(channel_id)}",
    )
    for annotation in fig.layout.annotations:
        if annotation.text and annotation.text.startswith(("A.", "B.", "C.", "Exploratory")):
            annotation.font = {"size": 11, "color": "#2f3438"}
    return fig


def _model_note(label: str, model: Any) -> str | None:
    if not isinstance(model, Mapping):
        return None
    baseline = _number(model.get("baseline_r2"))
    neural = _number(model.get("neural_r2"))
    delta = _number(model.get("delta_r2"))
    if not all(np.isfinite(value) for value in (baseline, neural, delta)):
        return None
    return (
        f"{label}: baseline R² {baseline:+.3f}, full neural R² {neural:+.3f}, "
        f"ΔR² {delta:+.3f} ({_fold_description(model)})."
    )


def analysis_note(
    summary: Mapping[str, Any],
    subject: str,
    band_key: str,
) -> str:
    """State the selected-band numbers without ranking or causal language."""
    participant = summary.get(subject, {})
    if not isinstance(participant, Mapping):
        return "Precomputed comparisons are unavailable. Run scripts/precompute_analysis.py."
    error = participant.get("error_models", {}).get(band_key)
    movement = participant.get("kinematic_models", {}).get(band_key)
    direction = participant.get("direction_models", {}).get(band_key)
    if not error or not movement:
        return "Precomputed comparisons are unavailable. Run scripts/precompute_analysis.py."

    sentences = [f"{subject} · {BANDS[band_key]['label']}."]
    for label, model in (
        ("Error distance", error),
        ("Cursor velocity", movement),
        ("Movement direction", direction),
    ):
        note = _model_note(label, model)
        if note:
            sentences.append(note)

    overlap = participant.get("error_direction_overlap", {}).get(band_key, {})
    if isinstance(overlap, Mapping):
        rho = _number(overlap.get("spearman_r"))
        overlap_p = _number(overlap.get("spearman_permutation_p"))
        if np.isfinite(rho):
            p_text = f"{overlap_p:.3f}" if np.isfinite(overlap_p) else "not computed"
            sentences.append(
                "Exploratory electrode-map overlap: "
                f"Spearman ρ {rho:+.3f}, electrode-label permutation p = {p_text}; "
                "this does not account for spatial autocorrelation or searches "
                "across bands and participants."
            )

    lag = participant.get("lagged_error", {}).get(band_key, {})
    p_value = lag.get("max_stat_p") if isinstance(lag, Mapping) else None
    p_text = "not computed" if p_value is None else f"{float(p_value):.3f}"
    sentences.append(
        f"Exploratory lag scan: within-band max-statistic p = {p_text}; no "
        "correction across participants and bands, and no lag or electrode is "
        "presented as a confirmatory held-out selection."
    )
    sentences.append(
        "Negative held-out R² means worse prediction than the held-out mean; "
        "negative ΔR² means the larger neural model generalized worse than its baseline."
    )
    if _contains_60_hz(band_key):
        sentences.append(
            "Caution: this band contains 60 Hz and may include residual mains contamination."
        )
    return " ".join(sentences)


__all__ = ["analysis_note", "build_analysis_figure", "load_analysis_summary"]
