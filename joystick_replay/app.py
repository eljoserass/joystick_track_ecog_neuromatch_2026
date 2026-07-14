"""Dash application wiring for the continuous joystick/ECoG replay.

The callbacks intentionally keep large arrays on the Python side.  A browser
receives decimated overview traces once, followed by small Plotly ``Patch``
updates during playback.  This makes the code useful as an editable research
viewer without turning the raw recording into client-side application state.
"""

from __future__ import annotations

from typing import Any

from dash import Dash, Input, Output, State, ctx, dcc, html
from dash.exceptions import PreventUpdate
import numpy as np

from .analysis_view import analysis_note, build_analysis_figure, load_analysis_summary
from .config import BANDS, FS_BEHAVIOR, SUBJECT_INFO
from .data import SubjectRepository
from .figures import (
    build_behavior_figure,
    build_brain_figure,
    build_cursor_figure,
    build_neural_figure,
    frame_metrics,
    update_behavior_figure,
    update_brain_figure,
    update_cursor_figure,
    update_neural_figure,
)
from .models import Segment, SubjectData


_GRAPH_CONFIG = {
    "displaylogo": False,
    "displayModeBar": False,
    "responsive": True,
    "scrollZoom": False,
    "modeBarButtonsToRemove": ["lasso2d", "select2d"],
}
_BRAIN_CONFIG = {**_GRAPH_CONFIG, "scrollZoom": True}


def _clock(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    minutes, remainder = divmod(seconds, 60.0)
    return f"{int(minutes):02d}:{remainder:04.1f}"


def _slider_marks(segment: Segment) -> dict[int, str]:
    """Five readable time labels, expressed relative to the selected view."""
    maximum = max(segment.n_samples - 1, 0)
    positions = np.unique(np.linspace(0, maximum, 5).round().astype(int))
    return {int(value): _clock(value / FS_BEHAVIOR) for value in positions}


def _participant_options(repository: SubjectRepository) -> list[dict[str, Any]]:
    options = []
    for subject in repository.available_subjects():
        info = SUBJECT_INFO[subject]
        options.append(
            {
                "label": f"{subject} · {info['grid']}",
                "value": subject,
            }
        )
    return options


def _segment_options(data: SubjectData) -> list[dict[str, str]]:
    return [{"label": item.label, "value": item.key} for item in data.segments()]


def _electrode_options(data: SubjectData) -> list[dict[str, int]]:
    return [
        {"label": f"E{int(channel)}", "value": int(channel)}
        for channel in data.channel_ids
    ]


def _valid_channel(data: SubjectData, channel_id: Any) -> int:
    try:
        requested = int(channel_id)
    except (TypeError, ValueError):
        requested = int(data.channel_ids[0])
    if not np.any(data.channel_ids == requested):
        return int(data.channel_ids[0])
    return requested


def _coverage_note(data: SubjectData) -> str:
    info = SUBJECT_INFO[data.subject]
    excluded = (
        "none"
        if not data.bad_channel_ids.size
        else ", ".join(f"E{int(value)}" for value in data.bad_channel_ids)
    )
    return (
        f"Participant {data.subject} (paper subject {info['paper_id']}) · "
        f"{info['grid']} grid · {data.n_channels} retained electrodes · "
        f"excluded: {excluded}"
    )


def _metric_strings(
    data: SubjectData,
    band_key: str,
    channel_id: int,
    frame_abs: int,
) -> tuple[str, str, str, str, str]:
    metrics = frame_metrics(data, band_key, channel_id, frame_abs)
    time_text = _clock(metrics["recording_time_s"])

    if metrics["cursor_edge"]:
        state_text = "Edge / suspect cursor"
    elif metrics["tracking"]:
        state_text = "Active tracking"
    else:
        state_text = "Pause / setup"

    error = metrics["error_percent_radius"]
    radial = metrics["radial_error_percent_radius"]
    tangential = metrics["tangential_error_percent_radius"]
    if error is None:
        error_text = "—"
    else:
        error_text = f"{error:.1f}% · r {radial:+.1f}% · t {tangential:+.1f}%"

    speed = metrics["cursor_speed_radii_s"]
    heading = metrics["cursor_direction_deg"]
    correction = metrics["correction_rate_radii_s"]
    if speed is None:
        motion_text = "—"
    else:
        motion_text = f"{speed:.2f} R/s · {heading:+.0f}° · corr {correction:+.2f}"

    activity_text = (
        f"E{metrics['electrode_id']} · {metrics['band_power_robust_z']:+.2f} z"
    )
    return time_text, state_text, error_text, motion_text, activity_text


def _metric(label: str, value: str, value_id: str, *, small: bool = False) -> html.Div:
    class_name = "metric-value small" if small else "metric-value"
    return html.Div(
        [html.Div(label, className="metric-label"), html.Div(value, id=value_id, className=class_name)],
        className="metric",
    )


def _control(label: str, child: Any) -> html.Div:
    return html.Div([html.Label(label), child], className="control")


def _panel(
    title: str,
    subtitle: str,
    graph: dcc.Graph,
    *,
    full: bool = False,
    footer: Any | None = None,
) -> html.Section:
    class_name = "panel full" if full else "panel"
    children: list[Any] = [
        html.Div([html.H2(title), html.Span(subtitle)], className="panel-heading"),
        graph,
    ]
    if footer is not None:
        children.append(footer)
    return html.Section(children, className=class_name)


def create_app(
    *,
    repository: SubjectRepository | None = None,
    initial_subject: str = "FP",
    initial_segment: str = "full",
    initial_band: str = "high_gamma",
) -> Dash:
    """Create a configured app; paths and starting controls remain injectable."""
    repository = repository or SubjectRepository()
    subjects = repository.available_subjects()
    if not subjects:
        raise FileNotFoundError(
            f"No joystick MAT files were found under {repository.data_dir}."
        )
    subject_key = str(initial_subject).upper()
    if subject_key not in subjects:
        subject_key = subjects[0]
    band_key = initial_band if initial_band in BANDS else "high_gamma"

    # Eagerly loading one participant means the initial page is complete and
    # prevents concurrent first-load callbacks from repeating preprocessing.
    data = repository.load(subject_key)
    segment = data.segment(initial_segment)
    channel_id = int(data.channel_ids[0])
    frame_rel = 0
    frame_abs = segment.start
    initial_metrics = _metric_strings(data, band_key, channel_id, frame_abs)
    analysis_summary = load_analysis_summary()

    app = Dash(
        __name__,
        title="Joystick ECoG replay",
        update_title="Updating replay…",
        suppress_callback_exceptions=False,
    )

    app.layout = html.Main(
        [
            html.Header(
                [
                    html.Div(
                        [
                            html.P("Neuromatch · JoystickTrack", className="eyebrow"),
                            html.H1("Continuous joystick tracking with ECoG"),
                            html.P(
                                "Synchronized behavioral and intracranial signals, with "
                                "participant-specific cross-validated analyses of distance, "
                                "velocity, and movement direction.",
                                className="subtitle",
                            ),
                        ]
                    ),
                    html.Div(_coverage_note(data), id="coverage-note", className="method-badge"),
                ],
                className="masthead",
            ),
            html.Section(
                [
                    _control(
                        "Participant",
                        dcc.Dropdown(
                            id="participant-select",
                            options=_participant_options(repository),
                            value=data.subject,
                            clearable=False,
                            searchable=False,
                        ),
                    ),
                    _control(
                        "View",
                        dcc.Dropdown(
                            id="segment-select",
                            options=_segment_options(data),
                            value=segment.key,
                            clearable=False,
                            searchable=False,
                        ),
                    ),
                    _control(
                        "Activity",
                        dcc.Dropdown(
                            id="band-select",
                            options=[
                                {"label": spec["label"], "value": key}
                                for key, spec in BANDS.items()
                            ],
                            value=band_key,
                            clearable=False,
                            searchable=False,
                        ),
                    ),
                    _control(
                        "Selected electrode",
                        dcc.Dropdown(
                            id="electrode-select",
                            options=_electrode_options(data),
                            value=channel_id,
                            clearable=False,
                        ),
                    ),
                    _control(
                        "Speed",
                        dcc.Dropdown(
                            id="speed-select",
                            options=[
                                {"label": f"{speed:g}×", "value": speed}
                                for speed in (0.5, 1.0, 2.0, 4.0)
                            ],
                            value=1.0,
                            clearable=False,
                            searchable=False,
                        ),
                    ),
                    html.Div(
                        [
                            html.Button("▶ Play", id="play-button", n_clicks=0, className="transport primary"),
                            html.Button("Reset", id="reset-button", n_clicks=0, className="transport"),
                        ],
                        className="button-row",
                    ),
                ],
                className="control-panel",
            ),
            html.Section(
                [
                    html.Div(
                        [
                            html.Span(segment.label, id="timeline-view-label"),
                            html.Span("Behavior clock: 25 Hz"),
                        ],
                        className="timeline-title",
                    ),
                    dcc.Slider(
                        id="time-slider",
                        min=0,
                        max=max(segment.n_samples - 1, 0),
                        step=1,
                        value=frame_rel,
                        marks=_slider_marks(segment),
                        updatemode="drag",
                    ),
                ],
                className="timeline",
            ),
            # Five visual updates per second is smooth enough for pursuit while
            # leaving headroom for the 3-D Plotly patch in an ordinary laptop
            # browser. Frame increments still preserve the requested data rate.
            dcc.Interval(id="replay-interval", interval=200, n_intervals=0, disabled=True),
            html.Section(
                [
                    _metric("Recording time", initial_metrics[0], "metric-time"),
                    _metric("Task state", initial_metrics[1], "metric-state"),
                    _metric("Error · distance / radial / tangent", initial_metrics[2], "metric-error", small=True),
                    _metric("Motion · speed / direction / correction", initial_metrics[3], "metric-motion", small=True),
                    _metric("Selected activity", initial_metrics[4], "metric-activity"),
                ],
                className="status-strip",
            ),
            html.Details(
                [
                    html.Summary(
                        "What “distance error” means — and why it is not automatically a brain error signal"
                    ),
                    html.Div(
                        [
                            html.Div(
                                [
                                    html.Strong("Distance"),
                                    html.Code("d(t) = √[(xₜ−x꜀)² + (yₜ−y꜀)²] / R"),
                                    html.P(
                                        "Zero means cursor and target coincide. A value of 1 (100%) means they are one target-circle radius apart; it does not mean “100% failure.”"
                                    ),
                                ],
                                className="distance-item",
                            ),
                            html.Div(
                                [
                                    html.Strong("Radial component"),
                                    html.P(
                                        "Projects cursor-minus-target onto the outward radius: positive is outside the circular path, negative is cutting inside."
                                    ),
                                ],
                                className="distance-item",
                            ),
                            html.Div(
                                [
                                    html.Strong("Tangential component"),
                                    html.P(
                                        "Projects onto the direction of target travel: positive is ahead and negative is behind the target."
                                    ),
                                ],
                                className="distance-item",
                            ),
                            html.Div(
                                [
                                    html.Strong("Correction rate"),
                                    html.Code("−d[d(t)]/dt"),
                                    html.P(
                                        "Positive means the gap is shrinking. Distance can still reflect ordinary pursuit lag, inside-cutting, target phase, or display-edge clipping—not only neural error processing."
                                    ),
                                ],
                                className="distance-item",
                            ),
                        ],
                        className="distance-grid",
                    ),
                ],
                className="distance-explainer",
            ),
            html.Div(
                [
                    _panel(
                        "Task replay",
                        "Positions in target-circle radii · 2.5 s trail",
                        dcc.Graph(
                            id="cursor-graph",
                            figure=build_cursor_figure(data, segment, frame_rel),
                            config=_GRAPH_CONFIG,
                            className="graph",
                            style={"height": "430px"},
                        ),
                    ),
                    _panel(
                        "Electrode activity",
                        "Drag to rotate · click an electrode to select",
                        dcc.Graph(
                            id="brain-graph",
                            figure=build_brain_figure(data, band_key, channel_id, frame_abs),
                            config=_BRAIN_CONFIG,
                            className="graph",
                            style={"height": "430px"},
                        ),
                    ),
                ],
                className="top-grid",
            ),
            _panel(
                "Neural activity over time",
                "All retained electrodes + selected-electrode trace · robust z",
                dcc.Graph(
                    id="neural-graph",
                    figure=build_neural_figure(data, segment, band_key, channel_id, frame_rel),
                    config=_GRAPH_CONFIG,
                    className="graph wide",
                    style={"height": "360px"},
                ),
                full=True,
            ),
            _panel(
                "Movement and online-correction variables",
                "Derived only during data-detected target motion",
                dcc.Graph(
                    id="behavior-graph",
                    figure=build_behavior_figure(data, segment, frame_rel),
                    config=_GRAPH_CONFIG,
                    className="graph behavior",
                    style={"height": "460px"},
                ),
                full=True,
            ),
            _panel(
                "Cross-validated encoding analysis",
                "Leave-one-epoch-out ridge models · fixed band set · no channel preselection",
                dcc.Graph(
                    id="analysis-graph",
                    figure=build_analysis_figure(
                        analysis_summary, data.subject, band_key, channel_id
                    ),
                    config=_GRAPH_CONFIG,
                    className="graph analysis",
                    style={"height": "520px"},
                ),
                full=True,
                footer=html.Div(
                    analysis_note(analysis_summary, data.subject, band_key),
                    id="analysis-note",
                    className="analysis-note",
                ),
            ),
            html.Section(
                [
                    html.Div(
                        [
                            html.Strong("What follows the paper. "),
                            "Physical joystick tracking, 1,000 Hz ECoG acquisition, common-average reference, and the paper’s 70–100 Hz high-gamma band. ",
                            "Behavior is correctly read at its native 25 Hz sample-and-hold rate.",
                        ],
                        className="note",
                    ),
                    html.Div(
                        [
                            html.Strong("What is only for visualization. "),
                            "Colors are smoothed Hilbert log-power z-scores, not the paper’s autoregressive decoder features. ",
                            "Bands spanning 60 Hz can include line noise, and 140–190 Hz is close to the acquisition roll-off. ",
                            "The brain is a standard MNI/fsaverage surface, not participant anatomy; tracking epochs are inferred shortcuts, not recorded trial labels. ",
                            html.Span(
                                f"This participant has {data.rail_sample_count:,} repaired ADC-rail/non-finite samples.",
                                id="qc-note",
                            ),
                        ],
                        className="note",
                    ),
                ],
                className="notes",
            ),
        ],
        className="replay-shell",
    )

    @app.callback(
        Output("segment-select", "options"),
        Output("segment-select", "value"),
        Output("electrode-select", "options"),
        Output("electrode-select", "value"),
        Output("coverage-note", "children"),
        Output("qc-note", "children"),
        Input("participant-select", "value"),
        prevent_initial_call=True,
    )
    def change_participant(subject: str):
        selected = repository.load(subject)
        first_channel = int(selected.channel_ids[0])
        qc = (
            f"This participant has {selected.rail_sample_count:,} repaired "
            "ADC-rail/non-finite samples."
        )
        return (
            _segment_options(selected),
            "full",
            _electrode_options(selected),
            first_channel,
            _coverage_note(selected),
            qc,
        )

    @app.callback(
        Output("electrode-select", "value", allow_duplicate=True),
        Input("brain-graph", "clickData"),
        State("participant-select", "value"),
        prevent_initial_call=True,
    )
    def select_electrode_from_brain(click_data: dict[str, Any] | None, subject: str):
        if not click_data or not click_data.get("points"):
            raise PreventUpdate
        point = click_data["points"][0]
        # Traces 0/1 are cortex meshes; trace 2 is the electrode cloud.
        if int(point.get("curveNumber", -1)) != 2:
            raise PreventUpdate
        selected = repository.load(subject)
        index = int(point.get("pointIndex", -1))
        if index < 0 or index >= selected.n_channels:
            raise PreventUpdate
        return int(selected.channel_ids[index])

    @app.callback(
        Output("time-slider", "max"),
        Output("time-slider", "marks"),
        Output("time-slider", "value"),
        Output("timeline-view-label", "children"),
        Input("participant-select", "value"),
        Input("segment-select", "value"),
        Input("replay-interval", "n_intervals"),
        Input("reset-button", "n_clicks"),
        State("time-slider", "value"),
        State("speed-select", "value"),
    )
    def drive_timeline(
        subject: str,
        segment_key: str,
        _ticks: int,
        _resets: int,
        current: int | None,
        speed: float,
    ):
        selected = repository.load(subject)
        selected_segment = selected.segment(segment_key)
        maximum = max(selected_segment.n_samples - 1, 0)
        if ctx.triggered_id == "replay-interval":
            # Each 200-ms visual update advances five 25-Hz behavior frames at
            # 1×. Fractional values make 0.5× exact on average; figure helpers
            # select the nearest recorded behavior frame.
            increment = 5.0 * float(speed or 1.0)
            value = (float(current or 0) + increment) % (maximum + 1)
        else:
            value = 0
        return maximum, _slider_marks(selected_segment), value, selected_segment.label

    @app.callback(
        Output("replay-interval", "disabled"),
        Output("play-button", "children"),
        Input("play-button", "n_clicks"),
        Input("participant-select", "value"),
        Input("segment-select", "value"),
        Input("reset-button", "n_clicks"),
        State("replay-interval", "disabled"),
    )
    def toggle_playback(
        _plays: int,
        _subject: str,
        _segment: str,
        _resets: int,
        disabled: bool,
    ):
        if ctx.triggered_id == "play-button":
            new_disabled = not bool(disabled)
        else:
            new_disabled = True
        return new_disabled, "▶ Play" if new_disabled else "Ⅱ Pause"

    @app.callback(
        Output("cursor-graph", "figure"),
        Output("brain-graph", "figure"),
        Output("neural-graph", "figure"),
        Output("behavior-graph", "figure"),
        Output("metric-time", "children"),
        Output("metric-state", "children"),
        Output("metric-error", "children"),
        Output("metric-motion", "children"),
        Output("metric-activity", "children"),
        Input("participant-select", "value"),
        Input("segment-select", "value"),
        Input("band-select", "value"),
        Input("electrode-select", "value"),
        Input("time-slider", "value"),
    )
    def update_replay(
        subject: str,
        segment_key: str,
        requested_band: str,
        requested_channel: int,
        requested_frame: int | None,
    ):
        selected = repository.load(subject)
        selected_segment = selected.segment(segment_key)
        selected_band = requested_band if requested_band in BANDS else "high_gamma"
        selected_channel = _valid_channel(selected, requested_channel)
        frame = int(np.clip(int(requested_frame or 0), 0, selected_segment.n_samples - 1))
        absolute = selected_segment.start + frame

        only_frame_changed = set(ctx.triggered_prop_ids) == {"time-slider.value"}
        if only_frame_changed:
            cursor_figure = update_cursor_figure(selected, selected_segment, frame)
            brain_figure = update_brain_figure(selected, selected_band, selected_channel, absolute)
            neural_figure = update_neural_figure(selected, selected_segment, selected_band, selected_channel, frame)
            behavior_figure = update_behavior_figure(frame, selected_segment)
        else:
            cursor_figure = build_cursor_figure(selected, selected_segment, frame)
            brain_figure = build_brain_figure(selected, selected_band, selected_channel, absolute)
            neural_figure = build_neural_figure(selected, selected_segment, selected_band, selected_channel, frame)
            behavior_figure = build_behavior_figure(selected, selected_segment, frame)

        values = _metric_strings(selected, selected_band, selected_channel, absolute)
        return cursor_figure, brain_figure, neural_figure, behavior_figure, *values

    @app.callback(
        Output("analysis-graph", "figure"),
        Output("analysis-note", "children"),
        Input("participant-select", "value"),
        Input("band-select", "value"),
        Input("electrode-select", "value"),
    )
    def update_analysis(subject: str, requested_band: str, requested_channel: int):
        selected = repository.load(subject)
        selected_band = requested_band if requested_band in BANDS else "high_gamma"
        selected_channel = _valid_channel(selected, requested_channel)
        return (
            build_analysis_figure(
                analysis_summary, selected.subject, selected_band, selected_channel
            ),
            analysis_note(analysis_summary, selected.subject, selected_band),
        )

    return app


__all__ = ["create_app"]
