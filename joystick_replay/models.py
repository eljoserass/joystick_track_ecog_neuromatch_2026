"""Typed containers used between data processing, figures, and callbacks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Segment:
    """A contiguous view into one participant's recording."""

    key: str
    label: str
    start: int
    stop: int  # exclusive, in 25-Hz behavior samples

    @property
    def n_samples(self) -> int:
        return self.stop - self.start


@dataclass
class SubjectData:
    """Processed, time-aligned arrays for one continuous recording."""

    subject: str
    source_path: Path
    target_x: np.ndarray
    target_y: np.ndarray
    cursor_x: np.ndarray
    cursor_y: np.ndarray
    tracking_mask: np.ndarray
    edge_mask: np.ndarray
    epochs: np.ndarray
    center: np.ndarray
    radius: float
    error: np.ndarray
    radial_error: np.ndarray
    tangential_error: np.ndarray
    cursor_speed: np.ndarray
    correction_rate: np.ndarray
    cursor_heading: np.ndarray
    target_heading: np.ndarray
    cursor_vx: np.ndarray
    cursor_vy: np.ndarray
    car_250: np.ndarray
    band_power: dict[str, np.ndarray]
    channel_ids: np.ndarray
    bad_channel_ids: np.ndarray
    electrodes_tal: np.ndarray
    electrodes_mni: np.ndarray
    rail_sample_count: int

    @property
    def n_behavior_samples(self) -> int:
        return self.target_x.size

    @property
    def n_channels(self) -> int:
        return self.channel_ids.size

    @property
    def duration_s(self) -> float:
        from .config import FS_BEHAVIOR

        return self.n_behavior_samples / FS_BEHAVIOR

    def segments(self) -> list[Segment]:
        """Return the full recording plus honest data-derived tracking epochs."""
        from .config import FS_BEHAVIOR

        out = [
            Segment(
                key="full",
                label=f"Full continuous recording · {self.duration_s:.1f} s",
                start=0,
                stop=self.n_behavior_samples,
            )
        ]
        for number, (start, stop) in enumerate(self.epochs, start=1):
            duration = (int(stop) - int(start)) / FS_BEHAVIOR
            out.append(
                Segment(
                    key=f"epoch:{number - 1}",
                    label=f"Tracking epoch {number} · {duration:.1f} s",
                    start=int(start),
                    stop=int(stop),
                )
            )
        return out

    def segment(self, key: str) -> Segment:
        by_key = {segment.key: segment for segment in self.segments()}
        return by_key.get(key, by_key["full"])

    def channel_position(self, channel_id: int) -> int:
        matches = np.flatnonzero(self.channel_ids == int(channel_id))
        return int(matches[0]) if matches.size else 0
