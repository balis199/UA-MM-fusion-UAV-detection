"""Persist frozen short-clip assignments without running the split planner."""

import json
import os
import re
import sqlite3
import tempfile
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from itertools import pairwise
from pathlib import Path

import numpy as np

from thesis.mmaud.clip_paths import CANONICAL_CLIP_MANIFEST, CLIP_ASSIGNMENTS_DIR
from thesis.mmaud.clipping import (
    AUDIO_LANES,
    LIDAR_LANES,
    RELATIVE_GT_TOPICS,
    RGB_LANE,
    SPLITS,
    ClipConfig,
    sensor_availability,
)
from thesis.mmaud.fdti_repeats import REPEAT_BLOCKS, REPEAT_FRACTIONS, REPEAT_STRATEGY
from thesis.mmaud.manifest_identity import manifest_metadata
from thesis.mmaud.short_clips import ShortClipConfig

SECTION_STRATEGY = "mmaud-section-clips-v1"
SECTIONED_SHORT_STRATEGY = "mmaud-sectioned-short-clips-v1"
CROSS_SPLIT_POLICY = "cross_split"
_SAFE_RECORDING_COMPONENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")

_RESERVED_MANIFEST_NAMES = {
    CANONICAL_CLIP_MANIFEST.name.casefold(),
    "short-clips-v1.json",
}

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


def context_offset_ns(config: ClipConfig, boundary_policy: str = "clip") -> int:
    """Return the lookback excluded at a clip start for the selected boundary policy."""
    if boundary_policy == CROSS_SPLIT_POLICY:
        return 0
    if boundary_policy == "clip":
        return config.effective_context_ns
    raise ValueError(f"unknown clip boundary policy {boundary_policy!r}")


def validate_manifest_payload(
    payload: Mapping,
) -> tuple[
    ClipConfig,
    dict[str, list[FrozenClip]],
    list[tuple[FrozenClip, dict]],
]:
    """Validate the shared builder/authoring schema without reading derived assets."""
    if not isinstance(payload, Mapping) or type(payload.get("schema_version")) is not int:
        raise ValueError("expected a manifest dictionary with integer schema_version")
    if payload["schema_version"] != 1:
        raise ValueError("expected schema_version 1")
    settings = payload["config"]
    items = payload["clips"]
    if not isinstance(settings, Mapping) or not isinstance(items, list):
        raise ValueError("config must be a mapping and clips must be a list")
    settings = dict(settings)
    recordings = [
        item["recording"]
        for item in items
        if isinstance(item, Mapping) and isinstance(item.get("recording"), str)
    ]
    invalid = sorted({name for name in recordings if not _SAFE_RECORDING_COMPONENT.fullmatch(name)})
    if invalid:
        raise ValueError(
            f"unsupported recording(s): {', '.join(invalid)}; expected a safe single "
            "component matching [A-Za-z0-9][A-Za-z0-9_-]*"
        )

    strategy = payload.get("strategy")
    boundary_policy = settings.get("boundary_policy", "clip")
    if strategy != REPEAT_STRATEGY and boundary_policy != "clip":
        raise ValueError(
            f"boundary_policy={boundary_policy!r} requires strategy={REPEAT_STRATEGY!r}"
        )
    if strategy == REPEAT_STRATEGY:
        if (
            type(settings.get("repeat_blocks")) is not int
            or settings["repeat_blocks"] != REPEAT_BLOCKS
        ):
            raise ValueError(f"repeat manifests require repeat_blocks={REPEAT_BLOCKS}")
        if boundary_policy != CROSS_SPLIT_POLICY:
            raise ValueError(f"repeat manifests require boundary_policy={CROSS_SPLIT_POLICY!r}")
        if settings.get("split_fractions") != REPEAT_FRACTIONS:
            raise ValueError(f"repeat manifests require split_fractions={REPEAT_FRACTIONS}")
        if any(
            type(settings.get(name)) not in (int, float) or settings[name] != 0
            for name in ("min_gap_s", "context_s")
        ):
            raise ValueError("repeat manifests require zero min_gap_s and context_s")
        config = ClipConfig(
            **{
                field.name: settings[field.name]
                for field in fields(ClipConfig)
                if field.name in settings
                and field.name not in {"split_sections", "long_recording_s"}
            }
        )
    elif strategy in (SECTION_STRATEGY, SECTIONED_SHORT_STRATEGY):
        if settings.get("clip_overrides"):
            raise ValueError("clip_overrides are not supported by section-clip manifests")
        if strategy == SECTIONED_SHORT_STRATEGY:
            if "clip_length_s" not in settings:
                raise ValueError("sectioned short-clip manifests require clip_length_s")
            short_settings = {
                field.name: settings[field.name]
                for field in fields(ShortClipConfig)
                if field.name in settings
            }
            ShortClipConfig(**short_settings).validate()
        config = ClipConfig(
            **{
                field.name: settings[field.name]
                for field in fields(ClipConfig)
                if field.name in settings
            }
        )
    else:
        short_settings = {
            field.name: settings[field.name]
            for field in fields(ShortClipConfig)
            if field.name in settings
        }
        short_config = ShortClipConfig(**short_settings)
        short_config.validate()
        config = ClipConfig(
            **{name: settings[name] for name in _CONFIG_FIELDS},
            gt_gap_factor=short_config.gt_gap_factor,
            gt_gap_min_s=short_config.gt_gap_min_s,
        )
    config.validate()
    context_offset_ns(config, boundary_policy)

    grouped = defaultdict(list)
    clips = []
    seen_ids = set()
    for item in items:
        if not isinstance(item, Mapping):
            raise ValueError("each clip must be a mapping")
        frozen = FrozenClip(**dict(item))
        frozen.validate()
        if frozen.clip_id in seen_ids:
            raise ValueError(f"duplicate clip ID {frozen.clip_id}")
        seen_ids.add(frozen.clip_id)
        clips.append((frozen, dict(item)))
        grouped[frozen.recording].append(frozen)
    for recording, recording_clips in grouped.items():
        recording_clips.sort(key=lambda clip: clip.start_ns)
        for left, right in pairwise(recording_clips):
            min_gap = (
                config.gap_ns
                if left.split != right.split and boundary_policy != CROSS_SPLIT_POLICY
                else 0
            )
            if right.start_ns - left.end_ns < min_gap:
                raise ValueError(
                    f"{recording}: overlap or insufficient split gap: "
                    f"{left.clip_id}, {right.clip_id}"
                )
    return config, dict(grouped), clips


def _read_manifest(
    path: Path,
) -> tuple[ClipConfig, dict[str, list[FrozenClip]], dict[str, str], str]:
    try:
        raw = path.read_bytes()
        payload = json.loads(raw)
        config, grouped, _ = validate_manifest_payload(payload)
        boundary_policy = payload["config"].get("boundary_policy", "clip")
        return config, grouped, manifest_metadata(raw, payload), boundary_policy
    except (OSError, KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{path}: invalid frozen clip manifest: {exc}") from exc


def available_assignment_name(name: str, *, directory: Path = CLIP_ASSIGNMENTS_DIR) -> str:
    """Return a filename stem, adding -v1, -v2, ... when names already exist."""
    stem = name.strip()
    if stem.lower().endswith(".json"):
        stem = stem[:-5]
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", stem):
        raise ValueError("use 1 to 80 letters, numbers, hyphens or underscores for the filename")
    for version in range(10000):
        suffix = "" if version == 0 else f"-v{version}"
        candidate = f"{stem}{suffix}"
        if len(candidate) > 80:
            raise ValueError("filename is too long to add a version suffix")
        if not (directory / f"{candidate}.json").exists():
            return candidate
    raise ValueError("could not find an unused filename")


def save_clip_assignment(
    name: str, manifest: dict, *, directory: Path = CLIP_ASSIGNMENTS_DIR
) -> Path:
    """Validate and publish a new assignment without replacing an existing one."""
    stem = name.strip()
    if stem.lower().endswith(".json"):
        stem = stem[:-5]
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", stem):
        raise ValueError("use 1 to 80 letters, numbers, hyphens or underscores for the filename")
    filename = f"{stem}.json"
    if filename.casefold() in _RESERVED_MANIFEST_NAMES:
        raise ValueError(f"{filename} is reserved for the reviewed assignment")

    payload = json.dumps(manifest, indent=2, allow_nan=False) + "\n"
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / filename
    descriptor, temporary_name = tempfile.mkstemp(dir=directory, suffix=".tmp")
    staged = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as file:
            file.write(payload)
        if not _read_manifest(staged)[1]:
            raise ValueError("cannot save an assignment without clips")
        if target.exists():
            raise FileExistsError(target)
        # Link publishes a complete file and fails rather than replacing a race winner.
        os.link(staged, target)
    finally:
        staged.unlink(missing_ok=True)
    return target


def validate_frozen_clip_eligibility(
    clips: Sequence[FrozenClip],
    candidates: np.ndarray,
    lanes: Mapping[str, np.ndarray],
    config: ClipConfig,
    boundary_policy: str = "clip",
) -> np.ndarray:
    """Return builder-available labels or raise the expected/actual clip drift error."""
    available = candidates[sensor_availability(candidates, lanes, config)["all"]]
    offset_ns = context_offset_ns(config, boundary_policy)
    for clip in clips:
        reviewed = available[(available >= clip.start_ns + offset_ns) & (available < clip.end_ns)]
        if len(reviewed) != clip.n_eligible:
            raise ValueError(
                f"{clip.clip_id}: expected {clip.n_eligible} eligible labels from frozen "
                f"manifest, found {len(reviewed)}; check the derived inputs"
            )
    return available


def _label_lanes(
    conn: sqlite3.Connection, sequence: str
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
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
    return candidates, lanes


def add_frozen_clips(
    conn: sqlite3.Connection,
    path: Path,
    sequences: Sequence[str],
    gt_topic: str,
    rules_ns: Mapping[str, tuple[str, int]],
) -> None:
    """Store reviewed cuts and link labels using the manifest boundary policy."""
    if gt_topic not in RELATIVE_GT_TOPICS:
        raise ValueError("the frozen clip manifest requires relative Leica labels")
    config, grouped, metadata, boundary_policy = _read_manifest(path)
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
    if boundary_policy == CROSS_SPLIT_POLICY:
        lookback = lookahead = 0
    offset_ns = context_offset_ns(config, boundary_policy)
    conn.executescript(_SCHEMA)
    meta_rows = [("clip_manifest", path.name), *metadata.items()]
    if boundary_policy == CROSS_SPLIT_POLICY:
        meta_rows.append(("clip_boundary_policy", boundary_policy))
    conn.executemany(
        "INSERT INTO build_meta (key, value) VALUES (?, ?)",
        meta_rows,
    )
    for sequence in sequences:
        candidates, lanes = _label_lanes(conn, sequence)
        available = validate_frozen_clip_eligibility(
            grouped[sequence], candidates, lanes, config, boundary_policy
        )
        for clip in grouped[sequence]:
            reviewed = available[
                (available >= clip.start_ns + offset_ns) & (available < clip.end_ns)
            ]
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
