"""Create and analyze frozen clip assignments from local derived MMAUD data."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import asdict, fields
from itertools import pairwise
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

from thesis.mmaud.clipping import (
    AUDIO_LANES,
    GT_LANE,
    LIDAR_LANES,
    NS_PER_S,
    RELATIVE_GT_TOPICS,
    RGB_LANE,
    SPLITS,
    ClipConfig,
    context_eligible,
    plan_recording,
    sensor_availability,
)
from thesis.mmaud.clipping import check_invariants as check_section_invariants
from thesis.mmaud.index import V1_SEQUENCES
from thesis.mmaud.index_clips import FrozenClip
from thesis.mmaud.indexes import cloud_timestamps
from thesis.mmaud.short_clips import (
    ShortClipConfig,
    apply_edits,
    check_invariants,
    draft_short_clips,
)
from thesis.paths import MMAUD_DATA_DIR

_V2_V3_SEQUENCES = ("m300s1", "m300s2", "m30s1", "m30s2", "m3e", "p4s1", "p4s2")
RECORDING_GROUPS = {
    "V1": V1_SEQUENCES,
    "V2/V3": _V2_V3_SEQUENCES,
    "ALL": V1_SEQUENCES + _V2_V3_SEQUENCES,
}

_STRATEGY = "mmaud-short-clips-v1"
_SECTION_STRATEGY = "mmaud-section-clips-v1"
_SECTIONED_SHORT_STRATEGY = "mmaud-sectioned-short-clips-v1"
_SAFE_RECORDING_COMPONENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")
_INTERVAL_CONVENTION = (
    "half-open [start_ns, end_ns), integer nanoseconds on the derived ts_ns indexes"
)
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


def _validate_supported_recording_names(recordings: Iterable[str]) -> None:
    unsupported = sorted(set(recordings) - set(RECORDING_GROUPS["ALL"]))
    if unsupported:
        raise ValueError(
            f"unsupported recording(s): {', '.join(unsupported)}; "
            f"expected one of {', '.join(RECORDING_GROUPS['ALL'])}"
        )


def _validate_safe_recording_names(recordings: Iterable[str]) -> None:
    invalid = sorted({name for name in recordings if not _SAFE_RECORDING_COMPONENT.fullmatch(name)})
    if invalid:
        raise ValueError(
            f"unsupported recording(s): {', '.join(invalid)}; expected a safe single "
            "component matching [A-Za-z0-9][A-Za-z0-9_-]*"
        )


def _load_recording(
    data_root: Path, recording: str
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Load timestamp lanes and finite, unique relative GT with aligned XYZ."""
    folder = Path(data_root) / "derived" / recording
    frames_path = folder / "frames.parquet"
    if not frames_path.is_file():
        raise FileNotFoundError(f"no frames.parquet in {folder}")
    lanes = {RGB_LANE: cloud_timestamps(frames_path)}
    empty = np.empty(0, dtype=np.int64)
    lanes.update(dict.fromkeys(AUDIO_LANES, empty))

    audio_path = folder / "audio.parquet"
    if audio_path.is_file():
        packets = pq.read_table(audio_path, columns=["topic", "ts_ns"])
        for lane in AUDIO_LANES:
            topic = lane.removeprefix("audio:")
            stamps = packets["ts_ns"].filter(pc.equal(packets["topic"], topic))
            lanes[lane] = np.asarray(np.unique(stamps.to_numpy()), dtype=np.int64)

    for lane in LIDAR_LANES:
        topic = lane.removeprefix("lidar:")
        path = folder / f"lidar_{quote(topic.strip('/'), safe='')}.parquet"
        lanes[lane] = cloud_timestamps(path) if path.is_file() else empty

    gt_path = None
    for topic in RELATIVE_GT_TOPICS:
        candidate = folder / f"poses_{quote(topic.strip('/'), safe='')}.parquet"
        if candidate.is_file():
            gt_path = candidate
            break
    if gt_path is None:
        raise FileNotFoundError(f"no relative Leica index in {folder}")
    table = pq.read_table(gt_path, columns=["ts_ns", "x", "y", "z"]).to_pydict()
    stamps = np.asarray(table["ts_ns"], dtype=np.int64)
    xyz = np.column_stack([table["x"], table["y"], table["z"]]).astype(float)
    finite = np.isfinite(xyz).all(axis=1)
    candidate_ts, first = np.unique(stamps[finite], return_index=True)
    candidate_xyz = xyz[finite][first]
    lanes[GT_LANE] = candidate_ts
    return lanes, candidate_ts, candidate_xyz


def _create_section_assignment(
    config: ShortClipConfig,
    recordings: tuple[str, ...],
    data_root: Path,
    split_sections: Mapping[str, int],
    *,
    subdivide_sections: bool = False,
) -> dict:
    if subdivide_sections and config.clip_ns < 1:
        raise ValueError("clip_length_s is too small: clip_ns must be at least 1")
    section_config = ClipConfig(
        split_fractions=config.split_fractions,
        split_sections=dict(split_sections),
        min_gap_s=config.min_gap_s,
        context_s=config.context_s,
        long_recording_s=1e-9,
        rgb_max_age_ms=config.rgb_max_age_ms,
        audio_window_ms=config.audio_window_ms,
        min_audio_channels=config.min_audio_channels,
        audio_max_gap_s=config.audio_max_gap_s,
        lidar_max_age_ms=config.lidar_max_age_ms,
        min_lidar_sensors=config.min_lidar_sensors,
        gt_gap_factor=config.gt_gap_factor,
        gt_gap_min_s=config.gt_gap_min_s,
    )
    section_config.validate()
    if config.clip_overrides:
        raise ValueError("clip_overrides are not supported when split_sections is supplied")

    clips = []
    for recording in recordings:
        lanes, _, _ = _load_recording(data_root, recording)
        plan = plan_recording(recording, lanes, section_config)
        problems = check_section_invariants(plan, section_config)
        if problems:
            raise ValueError(f"{recording}: section-clip invariant violations: {problems}")

        recording_clips = []
        retained_splits = set()
        for section in plan.sections:
            for fragment_index, (start, end) in enumerate(section.clips):
                if any(start < gap_end and end > gap_start for gap_start, gap_end in plan.gaps):
                    raise ValueError(f"{recording}: section fragment crosses a split gap")
                fragment_bounds = [(start, end)]
                if subdivide_sections:
                    fragment_bounds = []
                    subclip_start = start
                    while subclip_start < end:
                        subclip_end = min(subclip_start + config.clip_ns, end)
                        fragment_bounds.append((subclip_start, subclip_end))
                        subclip_start = subclip_end
                for subclip_index, (clip_start, clip_end) in enumerate(fragment_bounds):
                    eligible = (
                        context_eligible(
                            plan.candidate_ts,
                            clip_start,
                            clip_end,
                            section_config.effective_context_ns,
                        )
                        & plan.available
                    )
                    n_eligible = int(eligible.sum())
                    if not n_eligible:
                        if subdivide_sections:
                            continue
                        raise ValueError(
                            f"{recording}: planned section fragment has no eligible moments"
                        )
                    clip_id = f"{recording}:s{section.index:02d}c{fragment_index:02d}"
                    if subdivide_sections:
                        clip_id += f"p{subclip_index:02d}"
                    item = {
                        "recording": recording,
                        "clip_id": clip_id,
                        "split": section.split,
                        "nominal_start_ns": section.nominal[0],
                        "nominal_end_ns": section.nominal[1],
                        "start_ns": clip_start,
                        "end_ns": clip_end,
                        "n_eligible": n_eligible,
                    }
                    FrozenClip(**item).validate()
                    recording_clips.append(item)
                    retained_splits.add(section.split)

        if not recording_clips:
            raise ValueError(f"{recording}: section planning retained zero clips after trimming")
        missing = sorted(set(SPLITS) - retained_splits)
        if missing:
            raise ValueError(
                f"{recording}: section planning retained no clips for requested split(s): "
                f"{', '.join(missing)}"
            )
        clips.extend(recording_clips)

    settings = asdict(section_config)
    if subdivide_sections:
        settings["clip_length_s"] = config.clip_length_s
    manifest = {
        "schema_version": 1,
        "strategy": _SECTIONED_SHORT_STRATEGY if subdivide_sections else _SECTION_STRATEGY,
        "interval_convention": _INTERVAL_CONVENTION,
        "config": settings,
        "clips": clips,
    }
    if subdivide_sections:
        _read_assignment(manifest)
    return manifest


def create_assignment(
    config: ShortClipConfig,
    recordings: Iterable[str],
    data_root: Path = MMAUD_DATA_DIR,
    *,
    split_sections: Mapping[str, int] | None = None,
    subdivide_sections: bool = False,
) -> dict:
    """Plan selected recordings in memory and return a frozen manifest V1 dictionary."""
    config.validate()
    names = tuple(recordings)
    if not names or any(not isinstance(name, str) or not name for name in names):
        raise ValueError("recordings must contain at least one nonempty name")
    if len(set(names)) != len(names):
        raise ValueError("recordings must be distinct")
    _validate_supported_recording_names(names)
    if subdivide_sections and split_sections is None:
        raise ValueError("subdivide_sections requires non-None split_sections")
    if split_sections is not None:
        return _create_section_assignment(
            config,
            names,
            Path(data_root),
            split_sections,
            subdivide_sections=subdivide_sections,
        )
    overrides = dict(config.clip_overrides)

    drafts = {}
    clip_recordings = {}
    for recording in names:
        lanes, _, _ = _load_recording(Path(data_root), recording)
        draft = draft_short_clips(recording, lanes, config)
        drafts[recording] = draft
        for clip_id, _ in draft.nominal:
            clip_recordings[clip_id] = recording
    unknown = sorted(set(overrides) - clip_recordings.keys())
    if unknown:
        raise ValueError(f"unknown clip IDs in overrides across selected recordings: {unknown}")

    clips = []
    for recording, draft in drafts.items():
        edits = {
            clip_id: target
            for clip_id, target in overrides.items()
            if clip_recordings[clip_id] == recording
        }
        plan = apply_edits(draft, config, edits)
        if not plan.clips:
            raise ValueError(f"{recording}: selected recording created zero clips")
        problems = check_invariants(plan, config)
        if problems:
            raise ValueError(f"{recording}: short-clip invariant violations: {problems}")
        for clip in plan.clips:
            clips.append(
                {
                    "recording": recording,
                    "clip_id": clip.clip_id,
                    "split": clip.split,
                    "nominal_start_ns": clip.nominal[0],
                    "nominal_end_ns": clip.nominal[1],
                    "start_ns": clip.effective[0],
                    "end_ns": clip.effective[1],
                    "n_eligible": clip.n_eligible,
                }
            )

    settings = asdict(config)
    settings["derived"] = {
        "clip_ns": config.clip_ns,
        "context_ns": config.context_ns,
        "effective_context_ns": config.effective_context_ns,
        "gap_ns": config.gap_ns,
    }
    return {
        "schema_version": 1,
        "strategy": _STRATEGY,
        "interval_convention": _INTERVAL_CONVENTION,
        "config": settings,
        "clips": clips,
    }


def _read_assignment(manifest: dict) -> tuple[ClipConfig, list[tuple[FrozenClip, dict]]]:
    try:
        if not isinstance(manifest, Mapping) or type(manifest.get("schema_version")) is not int:
            raise ValueError("expected a manifest dictionary with integer schema_version")
        if manifest["schema_version"] != 1:
            raise ValueError("expected schema_version 1")
        settings = manifest["config"]
        items = manifest["clips"]
        if not isinstance(settings, Mapping) or not isinstance(items, list):
            raise ValueError("config must be a mapping and clips must be a list")
        recordings = [
            item["recording"]
            for item in items
            if isinstance(item, Mapping) and isinstance(item.get("recording"), str)
        ]
        _validate_safe_recording_names(recordings)
        strategy = manifest.get("strategy")
        if strategy in (_SECTION_STRATEGY, _SECTIONED_SHORT_STRATEGY):
            if settings.get("clip_overrides"):
                raise ValueError("clip_overrides are not supported by section-clip manifests")
            if strategy == _SECTIONED_SHORT_STRATEGY:
                if "clip_length_s" not in settings:
                    raise ValueError("sectioned short-clip manifests require clip_length_s")
                short_settings = {
                    config_field.name: settings[config_field.name]
                    for config_field in fields(ShortClipConfig)
                    if config_field.name in settings
                }
                ShortClipConfig(**short_settings).validate()
            config = ClipConfig(
                **{
                    config_field.name: settings[config_field.name]
                    for config_field in fields(ClipConfig)
                }
            )
        else:
            short_settings = {
                config_field.name: settings[config_field.name]
                for config_field in fields(ShortClipConfig)
                if config_field.name in settings
            }
            ShortClipConfig(**short_settings).validate()
            config = ClipConfig(**{name: settings[name] for name in _CONFIG_FIELDS})
        config.validate()
        clips = []
        seen = set()
        grouped = defaultdict(list)
        for item in items:
            if not isinstance(item, Mapping):
                raise ValueError("each clip must be a mapping")
            frozen = FrozenClip(**dict(item))
            frozen.validate()
            if frozen.clip_id in seen:
                raise ValueError(f"duplicate clip ID {frozen.clip_id}")
            seen.add(frozen.clip_id)
            clips.append((frozen, dict(item)))
            grouped[frozen.recording].append(frozen)
        for recording, recording_clips in grouped.items():
            ordered = sorted(recording_clips, key=lambda clip: clip.start_ns)
            for left, right in pairwise(ordered):
                min_gap = config.gap_ns if left.split != right.split else 0
                if right.start_ns - left.end_ns < min_gap:
                    raise ValueError(
                        f"{recording}: overlap or insufficient split gap: "
                        f"{left.clip_id}, {right.clip_id}"
                    )
        return config, clips
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"invalid frozen clip manifest: {exc}") from exc


def _track_metrics(stamps: np.ndarray, xyz: np.ndarray) -> dict:
    elapsed = (stamps - stamps[0]) / NS_PER_S if len(stamps) else np.empty(0, dtype=float)
    path_length = float(np.linalg.norm(np.diff(xyz, axis=0), axis=1).sum()) if len(xyz) > 1 else 0.0
    displacement = float(np.linalg.norm(xyz[-1] - xyz[0])) if len(xyz) else 0.0
    median_altitude = float(np.median(xyz[:, 2])) if len(xyz) else float("nan")
    altitude_span = float(np.ptp(xyz[:, 2])) if len(xyz) else float("nan")
    return {
        "xyz_m": xyz,
        "elapsed_s": elapsed,
        "path_length_m": path_length,
        "displacement_m": displacement,
        "median_altitude_m": median_altitude,
        "altitude_span_m": altitude_span,
    }


def analyze_assignment(manifest: dict, data_root: Path = MMAUD_DATA_DIR) -> list[dict]:
    """Analyze frozen clips read-only, flagging eligibility drift without replanning."""
    config, clips = _read_assignment(manifest)
    by_recording = defaultdict(list)
    for index, (clip, _) in enumerate(clips):
        by_recording[clip.recording].append(index)
    rows = [None] * len(clips)

    for recording, indexes in by_recording.items():
        lanes, candidate_ts, candidate_xyz = _load_recording(Path(data_root), recording)
        available = candidate_ts[sensor_availability(candidate_ts, lanes, config)["all"]]
        for index in indexes:
            clip, original = clips[index]
            stamps = available[
                (available >= clip.start_ns + config.effective_context_ns)
                & (available < clip.end_ns)
            ]
            xyz = candidate_xyz[np.searchsorted(candidate_ts, stamps)]
            row = dict(original)
            row.update(_track_metrics(stamps, xyz))
            row["eligible_count_matches"] = len(stamps) == clip.n_eligible
            rows[index] = row
    return rows
