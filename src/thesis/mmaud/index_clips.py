"""Persist frozen short-clip assignments without running the split planner."""

import hashlib
import json
import sqlite3
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np

from thesis.mmaud.clipping import (
    AUDIO_LANES,
    LIDAR_LANES,
    RELATIVE_GT_TOPICS,
    RGB_LANE,
    SPLITS,
    ClipConfig,
    sensor_availability,
)

_SCHEMA = """
CREATE TABLE clips (
    sequence TEXT NOT NULL, clip_id TEXT NOT NULL, split TEXT NOT NULL
        CHECK (split IN ('train', 'val', 'test')),
    nominal_start_ns INTEGER NOT NULL, nominal_end_ns INTEGER NOT NULL,
    start_ns INTEGER NOT NULL, end_ns INTEGER NOT NULL, n_eligible INTEGER NOT NULL,
    PRIMARY KEY (sequence, clip_id)
);
CREATE INDEX clips_split ON clips (split, sequence, start_ns);
CREATE TABLE clip_labels (
    sequence TEXT NOT NULL, gt_ns INTEGER NOT NULL, clip_id TEXT NOT NULL,
    PRIMARY KEY (sequence, gt_ns),
    FOREIGN KEY (sequence, gt_ns) REFERENCES labels (sequence, ts_ns),
    FOREIGN KEY (sequence, clip_id) REFERENCES clips (sequence, clip_id)
);
CREATE INDEX clip_labels_clip ON clip_labels (sequence, clip_id, gt_ns);
"""

_CONFIG_FIELDS = (
    "min_gap_s",
    "context_s",
    "rgb_max_age_ms",
    "audio_window_ms",
    "min_audio_channels",
    "audio_max_gap_s",
    "lidar_max_age_ms",
    "min_lidar_sensors",
)


@dataclass(frozen=True)
class FrozenClip:
    recording: str
    clip_id: str
    split: str
    nominal_start_ns: int
    nominal_end_ns: int
    start_ns: int
    end_ns: int
    n_eligible: int

    def validate(self) -> None:
        if (
            not isinstance(self.recording, str)
            or not self.recording
            or not isinstance(self.clip_id, str)
            or not self.clip_id.startswith(f"{self.recording}:")
            or self.split not in SPLITS
        ):
            raise ValueError(f"{self.clip_id!r}: invalid recording, clip ID or split")
        numbers = (
            self.nominal_start_ns,
            self.start_ns,
            self.end_ns,
            self.nominal_end_ns,
            self.n_eligible,
        )
        if (
            any(type(value) is not int or not 0 <= value <= 2**63 - 1 for value in numbers)
            or not (self.nominal_start_ns <= self.start_ns < self.end_ns <= self.nominal_end_ns)
            or not self.n_eligible
        ):
            raise ValueError(f"{self.clip_id}: invalid clip bounds or eligible count")


def _read_manifest(path: Path) -> tuple[ClipConfig, dict[str, list[FrozenClip]], str]:
    try:
        raw = path.read_bytes()
        payload = json.loads(raw)
        if type(payload["schema_version"]) is not int or payload["schema_version"] != 1:
            raise ValueError("expected schema_version 1")
        settings = payload["config"]
        config = ClipConfig(**{name: settings[name] for name in _CONFIG_FIELDS})
        config.validate()
        grouped = defaultdict(list)
        seen_ids = set()
        for item in payload["clips"]:
            clip = FrozenClip(**item)
            clip.validate()
            if clip.clip_id in seen_ids:
                raise ValueError(f"duplicate clip ID {clip.clip_id}")
            seen_ids.add(clip.clip_id)
            grouped[clip.recording].append(clip)
        for clips in grouped.values():
            clips.sort(key=lambda clip: clip.start_ns)
            for left, right in pairwise(clips):
                min_gap = config.gap_ns if left.split != right.split else 0
                if right.start_ns - left.end_ns < min_gap:
                    raise ValueError(
                        f"overlap or insufficient split gap: {left.clip_id}, {right.clip_id}"
                    )
        return config, dict(grouped), hashlib.sha256(raw).hexdigest()
    except (OSError, KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{path}: invalid frozen clip manifest: {exc}") from exc


def _available_labels(conn: sqlite3.Connection, sequence: str, config: ClipConfig) -> np.ndarray:
    candidates = np.array(
        [
            stamp
            for (stamp,) in conn.execute(
                "SELECT ts_ns FROM labels WHERE sequence = ? ORDER BY ts_ns", (sequence,)
            )
        ],
        dtype=np.int64,
    )
    lanes = {}
    for lane in (RGB_LANE, *AUDIO_LANES, *LIDAR_LANES):
        topic = lane.split(":", 1)[1]
        lanes[lane] = np.array(
            [
                stamp
                for (stamp,) in conn.execute(
                    """SELECT DISTINCT ts_ns FROM observations
                   WHERE sequence = ? AND topic = ? ORDER BY ts_ns""",
                    (sequence, topic),
                )
            ],
            dtype=np.int64,
        )
    return candidates[sensor_availability(candidates, lanes, config)["all"]]


def add_frozen_clips(
    conn: sqlite3.Connection,
    path: Path,
    sequences: Sequence[str],
    gt_topic: str,
    rules_ns: Mapping[str, tuple[str, int]],
) -> None:
    """Store reviewed cuts and only link labels whose context fits inside their clip."""
    if gt_topic not in RELATIVE_GT_TOPICS:
        raise ValueError("the frozen clip manifest requires relative Leica labels")
    config, grouped, digest = _read_manifest(path)
    if missing := set(sequences) - grouped.keys():
        raise ValueError(f"{path}: no frozen clips for {', '.join(sorted(missing))}")
    lookback = max(
        (duration for mode, duration in rules_ns.values() if mode != "after"),
        default=0,
    )
    lookahead = max(
        (duration for mode, duration in rules_ns.values() if mode in {"after", "any"}),
        default=0,
    )
    conn.executescript(_SCHEMA)
    conn.executemany(
        "INSERT INTO build_meta (key, value) VALUES (?, ?)",
        [("clip_manifest", path.name), ("clip_manifest_sha256", digest)],
    )
    for sequence in sequences:
        available = _available_labels(conn, sequence, config)
        for clip in grouped[sequence]:
            reviewed = available[
                (available >= clip.start_ns + config.effective_context_ns)
                & (available < clip.end_ns)
            ]
            if len(reviewed) != clip.n_eligible:
                raise ValueError(
                    f"{clip.clip_id}: expected {clip.n_eligible} eligible labels from frozen "
                    f"manifest, found {len(reviewed)}; check the derived inputs"
                )
            conn.execute(
                "INSERT INTO clips VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    sequence,
                    clip.clip_id,
                    clip.split,
                    clip.nominal_start_ns,
                    clip.nominal_end_ns,
                    clip.start_ns,
                    clip.end_ns,
                    clip.n_eligible,
                ),
            )
            conn.executemany(
                "INSERT INTO clip_labels VALUES (?, ?, ?)",
                (
                    (sequence, stamp, clip.clip_id)
                    for stamp in map(int, reviewed)
                    if stamp - lookback >= clip.start_ns and stamp + lookahead < clip.end_ns
                ),
            )
