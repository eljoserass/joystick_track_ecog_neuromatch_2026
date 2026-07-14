from __future__ import annotations

import json

import pytest

from joystick_replay.app import create_app
from joystick_replay.config import DEFAULT_DATA_DIR
from joystick_replay.data import SubjectRepository


pytestmark = pytest.mark.skipif(
    not DEFAULT_DATA_DIR.is_dir(), reason="public JoystickTrack MAT files are absent"
)


def test_dash_layout_and_assets_are_served() -> None:
    app = create_app(repository=SubjectRepository(), initial_subject="FP")
    client = app.server.test_client()

    page = client.get("/")
    css = client.get("/assets/replay.css")
    layout = client.get("/_dash-layout")

    assert page.status_code == 200
    assert b"Joystick ECoG replay" in page.data
    assert css.status_code == 200
    assert b".top-grid" in css.data
    assert layout.status_code == 200

    serialized = json.dumps(layout.get_json())
    for component_id in (
        "participant-select",
        "segment-select",
        "band-select",
        "electrode-select",
        "time-slider",
        "cursor-graph",
        "brain-graph",
        "neural-graph",
        "behavior-graph",
        "analysis-graph",
    ):
        assert component_id in serialized
    assert len(app.callback_map) == 6
