"""Plotly figures for the continuous joystick/ECoG replay.

All animation-facing functions accept a frame at the behavioral sampling rate
(25 Hz).  Cursor, neural, and behavior views use a frame relative to the
selected :class:`~joystick_replay.models.Segment`; the brain view uses an
absolute recording frame.  The corresponding ``update_*`` helpers return Dash
``Patch`` objects, so playback changes only moving marks rather than repeatedly
serializing cortical meshes and full time series.

The neural colors show robust-z-scored, smoothed Hilbert log power.  They are a
visualization feature aligned to the 25-Hz behavior stream, not a reproduction
of the autoregressive decoder in Schalk et al. (2007).
"""

from __future__ import annotations

from typing import Any

from dash import Patch
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .brain import FSAVERAGE_ATTRIBUTION, load_fsaverage_surfaces
from .config import BANDS, FS_BEHAVIOR
from .models import Segment, SubjectData


# A restrained, color-blind-friendly dark palette.  Figure backgrounds remain
# transparent so the plots sit naturally inside the app's cards.
_TEXT = "#dce6f2"
_MUTED = "#8fa2b7"
_GRID = "rgba(151, 171, 194, 0.15)"
_TARGET = "#5dd39e"
_CURSOR = "#6eb7ff"
_ERROR = "#ff7b72"
_RADIAL = "#b798ff"
_TANGENTIAL = "#ffb45e"
_SPEED = "#58d5e8"
_CORRECTION = "#f28cb1"
_CURRENT = "rgba(245, 248, 252, 0.78)"
_TRACKING_FILL = "rgba(93, 211, 158, 0.055)"
_ACTIVITY_SCALE = [
    [0.00, "#253494"],
    [0.22, "#2c7fb8"],
    [0.42, "#7fcdbb"],
    [0.50, "#edf4f3"],
    [0.68, "#fdae61"],
    [0.84, "#ef6548"],
    [1.00, "#b3003c"],
]


def _base_layout(*, uirevision: str, margin: dict[str, int] | None = None) -> dict:
    return {
        "template": "plotly_dark",
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "font": {"family": "Inter, ui-sans-serif, system-ui, sans-serif", "color": _TEXT},
        "hoverlabel": {"font": {"family": "Inter, ui-sans-serif, system-ui, sans-serif"}},
        "margin": margin or {"l": 54, "r": 20, "t": 20, "b": 44},
        "uirevision": uirevision,
    }


def _axis_style(title: str | None = None) -> dict:
    axis = {
        "showgrid": True,
        "gridcolor": _GRID,
        "zeroline": True,
        "zerolinecolor": "rgba(151, 171, 194, 0.24)",
        "linecolor": "rgba(151, 171, 194, 0.20)",
        "tickfont": {"color": _MUTED, "size": 10},
        "automargin": True,
    }
    if title:
        axis["title"] = {"text": title, "font": {"color": _MUTED, "size": 11}}
    return axis


def _check_band(subject: SubjectData, band_key: str) -> np.ndarray:
    if band_key not in subject.band_power:
        choices = ", ".join(subject.band_power)
        raise KeyError(f"Unknown band {band_key!r}; available bands: {choices}.")
    values = np.asarray(subject.band_power[band_key])
    expected = (subject.n_behavior_samples, subject.n_channels)
    if values.shape != expected:
        raise ValueError(
            f"Band {band_key!r} has shape {values.shape}; expected {expected}."
        )
    return values


def _relative_frame(segment: Segment, frame_rel: int | float) -> int:
    if segment.n_samples <= 0:
        raise ValueError(f"Segment {segment.key!r} contains no samples.")
    value = int(round(float(frame_rel)))
    return int(np.clip(value, 0, segment.n_samples - 1))


def _absolute_frame(subject: SubjectData, frame_abs: int | float) -> int:
    if subject.n_behavior_samples <= 0:
        raise ValueError("Subject recording contains no behavioral samples.")
    return int(np.clip(int(round(float(frame_abs))), 0, subject.n_behavior_samples - 1))


def _channel_position(subject: SubjectData, channel_id: int | float) -> int:
    return subject.channel_position(int(channel_id))


def _decimation_indices(length: int, maximum: int = 3000) -> np.ndarray:
    """Return stable endpoints-inclusive indices for browser-sized traces."""
    if length <= maximum:
        return np.arange(length, dtype=np.int64)
    return np.unique(np.linspace(0, length - 1, maximum).round().astype(np.int64))


def _timeline_shapes(
    subject: SubjectData,
    segment: Segment,
    frame_rel: int,
) -> list[dict[str, Any]]:
    """Current-time line followed by data-derived active-tracking spans."""
    current_s = frame_rel / FS_BEHAVIOR
    shapes: list[dict[str, Any]] = [
        {
            "type": "line",
            "x0": current_s,
            "x1": current_s,
            "y0": 0,
            "y1": 1,
            "xref": "x",
            "yref": "paper",
            "line": {"color": _CURRENT, "width": 1.5},
            "layer": "above",
        }
    ]
    for start, stop in np.asarray(subject.epochs, dtype=np.int64).reshape(-1, 2):
        left = max(int(start), segment.start)
        right = min(int(stop), segment.stop)
        if right <= left:
            continue
        shapes.append(
            {
                "type": "rect",
                "x0": (left - segment.start) / FS_BEHAVIOR,
                "x1": (right - segment.start) / FS_BEHAVIOR,
                "y0": 0,
                "y1": 1,
                "xref": "x",
                "yref": "paper",
                "fillcolor": _TRACKING_FILL,
                "line": {"width": 0},
                "layer": "below",
            }
        )
    return shapes


def _cursor_status(subject: SubjectData, frame_abs: int) -> tuple[str, str]:
    if bool(subject.edge_mask[frame_abs]):
        return "Cursor at display edge / clipped", "#ffb45e"
    if bool(subject.tracking_mask[frame_abs]):
        return "Active tracking", _TARGET
    return "Pause or setup interval", _MUTED


def _normalized_xy(
    subject: SubjectData, x: np.ndarray | float, y: np.ndarray | float
) -> tuple[np.ndarray, np.ndarray]:
    scale = max(float(subject.radius), np.finfo(float).eps)
    return (
        (np.asarray(x, dtype=float) - float(subject.center[0])) / scale,
        (np.asarray(y, dtype=float) - float(subject.center[1])) / scale,
    )


def _cursor_payload(
    subject: SubjectData,
    segment: Segment,
    frame_rel: int,
    *,
    trail_seconds: float = 2.5,
) -> dict[str, Any]:
    rel = _relative_frame(segment, frame_rel)
    absolute = segment.start + rel
    trail_samples = max(2, int(round(trail_seconds * FS_BEHAVIOR)))
    start = max(segment.start, absolute - trail_samples + 1)
    sl = slice(start, absolute + 1)
    target_x, target_y = _normalized_xy(
        subject, subject.target_x[sl], subject.target_y[sl]
    )
    cursor_x, cursor_y = _normalized_xy(
        subject, subject.cursor_x[sl], subject.cursor_y[sl]
    )
    tx, ty = float(target_x[-1]), float(target_y[-1])
    cx, cy = float(cursor_x[-1]), float(cursor_y[-1])
    valid_error = (
        bool(subject.tracking_mask[absolute])
        and not bool(subject.edge_mask[absolute])
        and np.isfinite([tx, ty, cx, cy]).all()
    )
    error_x = [cx, tx] if valid_error else []
    error_y = [cy, ty] if valid_error else []
    status, status_color = _cursor_status(subject, absolute)
    return {
        "frame_rel": rel,
        "frame_abs": absolute,
        "target_x": target_x,
        "target_y": target_y,
        "cursor_x": cursor_x,
        "cursor_y": cursor_y,
        "tx": tx,
        "ty": ty,
        "cx": cx,
        "cy": cy,
        "error_x": error_x,
        "error_y": error_y,
        "cursor_color": "#ffb45e" if subject.edge_mask[absolute] else _CURSOR,
        "cursor_symbol": "x" if subject.edge_mask[absolute] else "circle",
        "status": status,
        "status_color": status_color,
    }


def build_cursor_figure(
    subject: SubjectData,
    segment: Segment,
    frame_rel: int | float,
) -> go.Figure:
    """Build the equal-aspect cursor/target replay in target-radius units."""
    payload = _cursor_payload(subject, segment, _relative_frame(segment, frame_rel))
    angle = np.linspace(0.0, 2.0 * np.pi, 256)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=np.cos(angle),
            y=np.sin(angle),
            mode="lines",
            line={"color": "rgba(93, 211, 158, 0.35)", "width": 1.2, "dash": "dot"},
            hoverinfo="skip",
            name="target path",
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=payload["target_x"],
            y=payload["target_y"],
            mode="lines",
            line={"color": "rgba(93, 211, 158, 0.75)", "width": 2},
            hoverinfo="skip",
            name="target trail",
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=payload["cursor_x"],
            y=payload["cursor_y"],
            mode="lines",
            line={"color": "rgba(110, 183, 255, 0.72)", "width": 3},
            hoverinfo="skip",
            name="cursor trail",
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=payload["error_x"],
            y=payload["error_y"],
            mode="lines",
            line={"color": _ERROR, "width": 2, "dash": "dash"},
            hoverinfo="skip",
            name="cursor → target error",
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[payload["tx"]],
            y=[payload["ty"]],
            mode="markers",
            marker={"size": 13, "color": _TARGET, "line": {"color": "#d7fff0", "width": 1}},
            name="Target",
            hovertemplate="Target<br>x=%{x:.3f} R<br>y=%{y:.3f} R<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[payload["cx"]],
            y=[payload["cy"]],
            mode="markers",
            marker={
                "size": 12,
                "color": payload["cursor_color"],
                "symbol": payload["cursor_symbol"],
                "line": {"color": "#e7f2ff", "width": 1},
            },
            name="Cursor",
            hovertemplate="Cursor<br>x=%{x:.3f} R<br>y=%{y:.3f} R<extra></extra>",
        )
    )
    fig.update_layout(
        **_base_layout(uirevision=f"cursor-{subject.subject}-{segment.key}", margin={"l": 42, "r": 22, "t": 34, "b": 38}),
        showlegend=False,
        hovermode="closest",
        annotations=[
            {
                "text": payload["status"],
                "x": 0.01,
                "y": 1.04,
                "xref": "paper",
                "yref": "paper",
                "xanchor": "left",
                "showarrow": False,
                "font": {"size": 11, "color": payload["status_color"]},
            }
        ],
    )
    fig.update_xaxes(
        **_axis_style("horizontal position · target radii"),
        range=[-1.28, 1.28],
        constrain="domain",
    )
    fig.update_yaxes(
        **_axis_style("vertical position · target radii"),
        range=[-1.28, 1.28],
        scaleanchor="x",
        scaleratio=1,
    )
    return fig


def update_cursor_figure(
    subject: SubjectData,
    segment: Segment,
    frame_rel: int | float,
) -> Patch:
    """Return a lightweight frame-only update for ``build_cursor_figure``."""
    payload = _cursor_payload(subject, segment, _relative_frame(segment, frame_rel))
    patch = Patch()
    patch["data"][1]["x"] = payload["target_x"].tolist()
    patch["data"][1]["y"] = payload["target_y"].tolist()
    patch["data"][2]["x"] = payload["cursor_x"].tolist()
    patch["data"][2]["y"] = payload["cursor_y"].tolist()
    patch["data"][3]["x"] = payload["error_x"]
    patch["data"][3]["y"] = payload["error_y"]
    patch["data"][4]["x"] = [payload["tx"]]
    patch["data"][4]["y"] = [payload["ty"]]
    patch["data"][5]["x"] = [payload["cx"]]
    patch["data"][5]["y"] = [payload["cy"]]
    patch["data"][5]["marker"]["color"] = payload["cursor_color"]
    patch["data"][5]["marker"]["symbol"] = payload["cursor_symbol"]
    patch["layout"]["annotations"][0]["text"] = payload["status"]
    patch["layout"]["annotations"][0]["font"]["color"] = payload["status_color"]
    return patch


def build_brain_figure(
    subject: SubjectData,
    band_key: str,
    channel_id: int,
    frame_abs: int | float,
) -> go.Figure:
    """Build a rotatable fsaverage5 brain with band activity at electrodes."""
    activity = _check_band(subject, band_key)
    absolute = _absolute_frame(subject, frame_abs)
    values = np.asarray(activity[absolute], dtype=float)
    selected_position = _channel_position(subject, channel_id)
    selected_coordinate = subject.electrodes_mni[selected_position]
    surfaces = load_fsaverage_surfaces()

    fig = go.Figure()
    for hemisphere in ("left", "right"):
        surface = surfaces[hemisphere]
        fig.add_trace(
            go.Mesh3d(
                x=surface.vertices[:, 0],
                y=surface.vertices[:, 1],
                z=surface.vertices[:, 2],
                i=surface.faces[:, 0],
                j=surface.faces[:, 1],
                k=surface.faces[:, 2],
                color="#aeb9c7",
                opacity=0.16,
                flatshading=False,
                lighting={
                    "ambient": 0.48,
                    "diffuse": 0.72,
                    "specular": 0.18,
                    "roughness": 0.88,
                    "fresnel": 0.10,
                },
                lightposition={"x": 120, "y": -180, "z": 180},
                hoverinfo="skip",
                showscale=False,
                name=f"{hemisphere} hemisphere",
            )
        )

    hover = np.column_stack([subject.channel_ids.astype(float), values])
    fig.add_trace(
        go.Scatter3d(
            x=subject.electrodes_mni[:, 0],
            y=subject.electrodes_mni[:, 1],
            z=subject.electrodes_mni[:, 2],
            mode="markers",
            marker={
                "size": 5.5,
                "color": values,
                "colorscale": _ACTIVITY_SCALE,
                "cmin": -3.0,
                "cmax": 3.0,
                "opacity": 0.98,
                "line": {"color": "rgba(235,245,255,0.68)", "width": 0.5},
                "colorbar": {
                    "title": {"text": "band power<br>robust z", "side": "right"},
                    "thickness": 10,
                    "len": 0.54,
                    "x": 0.98,
                    "tickfont": {"size": 9, "color": _MUTED},
                    "outlinewidth": 0,
                },
            },
            customdata=hover,
            hovertemplate=(
                "Electrode E%{customdata[0]:.0f}<br>"
                "activity=%{customdata[1]:+.2f} robust z<extra></extra>"
            ),
            name="electrodes",
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter3d(
            x=[selected_coordinate[0]],
            y=[selected_coordinate[1]],
            z=[selected_coordinate[2]],
            mode="markers",
            marker={
                "size": 10,
                "color": "rgba(255, 218, 112, 0.82)",
                "symbol": "circle-open",
                "line": {"color": "#ffda70", "width": 3},
            },
            hoverinfo="skip",
            name=f"selected E{int(subject.channel_ids[selected_position])}",
            showlegend=False,
        )
    )

    mean_x = float(np.nanmean(subject.electrodes_mni[:, 0]))
    side = -1.0 if mean_x < 0 else 1.0
    scene_axis = {
        "visible": False,
        "showbackground": False,
        "showgrid": False,
        "zeroline": False,
        "showticklabels": False,
    }
    fig.update_layout(
        **_base_layout(uirevision=f"brain-{subject.subject}", margin={"l": 0, "r": 24, "t": 34, "b": 4}),
        scene={
            "xaxis": scene_axis,
            "yaxis": scene_axis,
            "zaxis": scene_axis,
            "aspectmode": "data",
            "camera": {
                "eye": {"x": 1.45 * side, "y": -1.38, "z": 0.62},
                "up": {"x": 0, "y": 0, "z": 1},
            },
            "bgcolor": "rgba(0,0,0,0)",
        },
        annotations=[
            {
                "text": f"{BANDS.get(band_key, {}).get('label', band_key)} · standard MNI brain",
                "x": 0.01,
                "y": 1.02,
                "xref": "paper",
                "yref": "paper",
                "xanchor": "left",
                "showarrow": False,
                "font": {"size": 11, "color": _MUTED},
            }
        ],
        showlegend=False,
    )
    return fig


def update_brain_figure(
    subject: SubjectData,
    band_key: str,
    channel_id: int,
    frame_abs: int | float,
) -> Patch:
    """Update electrode colors and the selected-electrode halo only."""
    activity = _check_band(subject, band_key)
    absolute = _absolute_frame(subject, frame_abs)
    values = np.asarray(activity[absolute], dtype=float)
    selected_position = _channel_position(subject, channel_id)
    coordinate = subject.electrodes_mni[selected_position]
    patch = Patch()
    # Traces 0/1 are the static hemispheres; trace 2 contains all electrodes.
    patch["data"][2]["marker"]["color"] = values.tolist()
    patch["data"][2]["customdata"] = np.column_stack(
        [subject.channel_ids.astype(float), values]
    ).tolist()
    patch["data"][3]["x"] = [float(coordinate[0])]
    patch["data"][3]["y"] = [float(coordinate[1])]
    patch["data"][3]["z"] = [float(coordinate[2])]
    patch["data"][3]["name"] = f"selected E{int(subject.channel_ids[selected_position])}"
    return patch


def _channel_tick_labels(channel_ids: np.ndarray) -> tuple[list[str], list[str]]:
    labels = [f"E{int(channel)}" for channel in channel_ids]
    stride = max(1, int(np.ceil(len(labels) / 9)))
    tickvals = labels[::stride]
    return labels, tickvals


def build_neural_figure(
    subject: SubjectData,
    segment: Segment,
    band_key: str,
    channel_id: int,
    frame_rel: int | float,
) -> go.Figure:
    """Build all-electrode band-power heatmap plus one editable channel trace."""
    activity = _check_band(subject, band_key)
    rel = _relative_frame(segment, frame_rel)
    absolute = segment.start + rel
    channel_position = _channel_position(subject, channel_id)
    channel_actual = int(subject.channel_ids[channel_position])
    indices = _decimation_indices(segment.n_samples)
    absolute_indices = segment.start + indices
    time_s = indices / FS_BEHAVIOR
    displayed = np.asarray(activity[absolute_indices], dtype=float)
    labels, tickvals = _channel_tick_labels(subject.channel_ids)

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.07,
        row_heights=[0.70, 0.30],
    )
    fig.add_trace(
        go.Heatmap(
            x=time_s,
            y=labels,
            z=displayed.T,
            colorscale=_ACTIVITY_SCALE,
            zmin=-3.0,
            zmax=3.0,
            zmid=0.0,
            colorbar={
                "title": {"text": "robust z", "side": "right"},
                "thickness": 10,
                "len": 0.55,
                "y": 0.71,
                "tickfont": {"size": 9, "color": _MUTED},
                "outlinewidth": 0,
            },
            hovertemplate="t=%{x:.2f} s<br>%{y}<br>activity=%{z:+.2f} robust z<extra></extra>",
            name="all electrodes",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scattergl(
            x=time_s,
            y=displayed[:, channel_position],
            mode="lines",
            line={"color": _CURSOR, "width": 1.4},
            hovertemplate="t=%{x:.2f} s<br>activity=%{y:+.2f} robust z<extra></extra>",
            name=f"E{channel_actual}",
            showlegend=False,
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=[rel / FS_BEHAVIOR],
            y=[float(activity[absolute, channel_position])],
            mode="markers",
            marker={"size": 8, "color": "#f8fbff", "line": {"color": _CURSOR, "width": 2}},
            hoverinfo="skip",
            name="current",
            showlegend=False,
        ),
        row=2,
        col=1,
    )
    fig.update_layout(
        **_base_layout(uirevision=f"neural-{subject.subject}-{segment.key}-{band_key}-{channel_actual}", margin={"l": 58, "r": 54, "t": 30, "b": 42}),
        shapes=_timeline_shapes(subject, segment, rel),
        showlegend=False,
        hovermode="x unified",
        annotations=[
            {
                "text": f"{BANDS.get(band_key, {}).get('label', band_key)} · all retained electrodes",
                "x": 0.0,
                "y": 1.04,
                "xref": "paper",
                "yref": "paper",
                "xanchor": "left",
                "showarrow": False,
                "font": {"size": 11, "color": _MUTED},
            },
            {
                "text": f"selected E{channel_actual}",
                "x": 0.0,
                "y": 0.265,
                "xref": "paper",
                "yref": "paper",
                "xanchor": "left",
                "showarrow": False,
                "font": {"size": 10, "color": _CURSOR},
            },
        ],
    )
    fig.update_xaxes(**_axis_style(), showticklabels=False, row=1, col=1)
    fig.update_xaxes(**_axis_style("time in selected view · s"), row=2, col=1)
    fig.update_yaxes(
        **_axis_style("electrode"),
        tickmode="array",
        tickvals=tickvals,
        categoryorder="array",
        categoryarray=labels,
        row=1,
        col=1,
    )
    fig.update_yaxes(**_axis_style("robust z"), range=[-4.0, 4.0], row=2, col=1)
    return fig


def update_neural_figure(
    subject: SubjectData,
    segment: Segment,
    band_key: str,
    channel_id: int,
    frame_rel: int | float,
) -> Patch:
    """Update the neural current-time line and selected-channel point.

    Rebuild the base figure after changing participant, view, band, or selected
    electrode; this patch is intentionally small for consecutive replay frames.
    """
    activity = _check_band(subject, band_key)
    rel = _relative_frame(segment, frame_rel)
    absolute = segment.start + rel
    channel_position = _channel_position(subject, channel_id)
    time_s = rel / FS_BEHAVIOR
    value = float(activity[absolute, channel_position])
    patch = Patch()
    patch["layout"]["shapes"][0]["x0"] = time_s
    patch["layout"]["shapes"][0]["x1"] = time_s
    patch["data"][2]["x"] = [time_s]
    patch["data"][2]["y"] = [value]
    return patch


def _without_wrap_jumps(values: np.ndarray) -> np.ndarray:
    """Insert gaps at the -180/180 seam so headings do not draw fake jumps."""
    result = np.asarray(values, dtype=float).copy()
    finite_pair = np.isfinite(result[1:]) & np.isfinite(result[:-1])
    jumps = finite_pair & (np.abs(np.diff(result)) > 180.0)
    result[1:][jumps] = np.nan
    return result


def build_behavior_figure(
    subject: SubjectData,
    segment: Segment,
    frame_rel: int | float,
) -> go.Figure:
    """Build aligned error, movement/correction, and direction traces."""
    rel = _relative_frame(segment, frame_rel)
    indices = _decimation_indices(segment.n_samples)
    absolute = segment.start + indices
    time_s = indices / FS_BEHAVIOR

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.055,
        row_heights=[0.38, 0.31, 0.31],
    )

    def add(
        values: np.ndarray,
        *,
        row: int,
        name: str,
        color: str,
        scale: float = 1.0,
        dash: str = "solid",
    ) -> None:
        fig.add_trace(
            go.Scattergl(
                x=time_s,
                y=np.asarray(values[absolute], dtype=float) * scale,
                mode="lines",
                line={"color": color, "width": 1.5, "dash": dash},
                name=name,
                hovertemplate=f"{name}<br>t=%{{x:.2f}} s<br>value=%{{y:+.2f}}<extra></extra>",
                connectgaps=False,
            ),
            row=row,
            col=1,
        )

    add(subject.error, row=1, name="distance", color=_ERROR, scale=100.0)
    add(subject.radial_error, row=1, name="radial", color=_RADIAL, scale=100.0)
    add(subject.tangential_error, row=1, name="tangential", color=_TANGENTIAL, scale=100.0)
    add(subject.cursor_speed, row=2, name="cursor speed", color=_SPEED)
    add(subject.correction_rate, row=2, name="correction rate", color=_CORRECTION)

    cursor_heading = np.asarray(subject.cursor_heading, dtype=float).copy()
    target_heading = np.asarray(subject.target_heading, dtype=float).copy()
    cursor_heading[segment.start:segment.stop] = _without_wrap_jumps(
        cursor_heading[segment.start:segment.stop]
    )
    target_heading[segment.start:segment.stop] = _without_wrap_jumps(
        target_heading[segment.start:segment.stop]
    )
    add(cursor_heading, row=3, name="cursor direction", color=_CURSOR)
    add(target_heading, row=3, name="target direction", color=_TARGET, dash="dot")

    fig.update_layout(
        **_base_layout(uirevision=f"behavior-{subject.subject}-{segment.key}", margin={"l": 58, "r": 20, "t": 44, "b": 42}),
        shapes=_timeline_shapes(subject, segment, rel),
        hovermode="x unified",
        legend={
            "orientation": "h",
            "x": 0,
            "y": 1.09,
            "xanchor": "left",
            "yanchor": "top",
            "font": {"size": 10, "color": _MUTED},
            "bgcolor": "rgba(0,0,0,0)",
            "tracegroupgap": 4,
        },
    )
    fig.update_xaxes(**_axis_style(), showticklabels=False, row=1, col=1)
    fig.update_xaxes(**_axis_style(), showticklabels=False, row=2, col=1)
    fig.update_xaxes(**_axis_style("time in selected view · s"), row=3, col=1)
    fig.update_yaxes(**_axis_style("error · % target radius"), row=1, col=1)
    fig.update_yaxes(**_axis_style("movement · radii/s"), row=2, col=1)
    fig.update_yaxes(
        **_axis_style("direction · degrees"),
        range=[-190, 190],
        tickvals=[-180, -90, 0, 90, 180],
        row=3,
        col=1,
    )
    return fig


def update_behavior_figure(frame_rel: int | float, segment: Segment) -> Patch:
    """Move the current-time line in a behavior figure."""
    rel = _relative_frame(segment, frame_rel)
    time_s = rel / FS_BEHAVIOR
    patch = Patch()
    patch["layout"]["shapes"][0]["x0"] = time_s
    patch["layout"]["shapes"][0]["x1"] = time_s
    return patch


def frame_metrics(
    subject: SubjectData,
    band_key: str,
    channel_id: int,
    frame_abs: int | float,
) -> dict[str, Any]:
    """Return callback-ready values for KPI labels at one absolute frame."""
    activity = _check_band(subject, band_key)
    absolute = _absolute_frame(subject, frame_abs)
    channel_position = _channel_position(subject, channel_id)

    def scalar(values: np.ndarray, *, scale: float = 1.0) -> float | None:
        value = float(values[absolute]) * scale
        return value if np.isfinite(value) else None

    return {
        "frame_abs": absolute,
        "recording_time_s": absolute / FS_BEHAVIOR,
        "tracking": bool(subject.tracking_mask[absolute]),
        "cursor_edge": bool(subject.edge_mask[absolute]),
        "error_percent_radius": scalar(subject.error, scale=100.0),
        "radial_error_percent_radius": scalar(subject.radial_error, scale=100.0),
        "tangential_error_percent_radius": scalar(subject.tangential_error, scale=100.0),
        "cursor_speed_radii_s": scalar(subject.cursor_speed),
        "correction_rate_radii_s": scalar(subject.correction_rate),
        "cursor_direction_deg": scalar(subject.cursor_heading),
        "electrode_id": int(subject.channel_ids[channel_position]),
        "band_power_robust_z": float(activity[absolute, channel_position]),
        "brain_attribution": FSAVERAGE_ATTRIBUTION,
    }


__all__ = [
    "build_behavior_figure",
    "build_brain_figure",
    "build_cursor_figure",
    "build_neural_figure",
    "frame_metrics",
    "update_behavior_figure",
    "update_brain_figure",
    "update_cursor_figure",
    "update_neural_figure",
]
