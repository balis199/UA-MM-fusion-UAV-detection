"""Create and analyze frozen clip assignments from local derived MMAUD data."""

from __future__ import annotations

import wave
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import asdict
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
    gt_outages,
    open_outage_interval,
    plan_recording,
    sensor_availability,
    subtract_intervals,
)
from thesis.mmaud.clipping import check_invariants as check_section_invariants
from thesis.mmaud.fdti_repeats import (
    REPEAT_BLOCKS,
    REPEAT_FRACTIONS,
    REPEAT_STRATEGY,
    repeat_split_counts,
)
from thesis.mmaud.index import (
    LEICA_TOPICS,
    V1_SEQUENCES,
    DerivedSequence,
    _rules_ns,
    read_derived_sequence,
)
from thesis.mmaud.index_clips import (
    CROSS_SPLIT_POLICY,
    SECTION_STRATEGY,
    SECTIONED_SHORT_STRATEGY,
    FrozenClip,
    context_offset_ns,
    validate_frozen_clip_eligibility,
    validate_manifest_payload,
)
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
_SECTION_STRATEGY = SECTION_STRATEGY
_SECTIONED_SHORT_STRATEGY = SECTIONED_SHORT_STRATEGY
_INTERVAL_CONVENTION = (
    "half-open [start_ns, end_ns), integer nanoseconds on the derived ts_ns indexes"
)
_AnalysisInputs = tuple[Mapping[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray]


def _validate_supported_recording_names(recordings: Iterable[str]) -> None:
    unsupported = sorted(set(recordings) - set(RECORDING_GROUPS["ALL"]))
    if unsupported:
        raise ValueError(
            f"unsupported recording(s): {', '.join(unsupported)}; "
            f"expected one of {', '.join(RECORDING_GROUPS['ALL'])}"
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


def _create_repeat_assignment(
    config: ShortClipConfig,
    recordings: tuple[str, ...],
    data_root: Path,
) -> dict:
    repeat_config = ClipConfig(
        split_fractions=dict(REPEAT_FRACTIONS),
        min_gap_s=0.0,
        context_s=0.0,
        rgb_max_age_ms=config.rgb_max_age_ms,
        audio_window_ms=config.audio_window_ms,
        min_audio_channels=config.min_audio_channels,
        audio_max_gap_s=config.audio_max_gap_s,
        lidar_max_age_ms=config.lidar_max_age_ms,
        min_lidar_sensors=config.min_lidar_sensors,
        gt_gap_factor=config.gt_gap_factor,
        gt_gap_min_s=config.gt_gap_min_s,
    )
    repeat_config.validate()
    clips = []
    for recording in recordings:
        lanes, _, _ = _load_recording(data_root, recording)
        gt_ts = np.asarray(lanes[GT_LANE], dtype=np.int64)
        rgb_ts = np.asarray(lanes.get(RGB_LANE, np.empty(0, np.int64)), dtype=np.int64)
        if len(gt_ts) == 0 or len(rgb_ts) == 0:
            raise ValueError(
                f"{recording}: need both relative GT and RGB lanes for the base extent"
            )
        extent = (
            max(int(gt_ts[0]), int(rgb_ts[0])),
            min(int(gt_ts[-1]), int(rgb_ts[-1])),
        )
        if extent[0] >= extent[1]:
            raise ValueError(f"{recording}: empty base extent {extent}")
        candidates = gt_ts[(gt_ts >= extent[0]) & (gt_ts < extent[1])]
        anchors = candidates[sensor_availability(candidates, lanes, repeat_config)["all"]]
        if len(anchors) < 7 * REPEAT_BLOCKS:
            raise ValueError(
                f"{recording}: fdti_repeats requires at least {7 * REPEAT_BLOCKS} "
                f"sensor-available GT anchors; found {len(anchors)}"
            )

        blocks = []
        repeat_size, larger_repeats = divmod(len(anchors), REPEAT_BLOCKS)
        anchor_offset = 0
        previous_cumulative = [0] * len(SPLITS)
        for repeat_index in range(REPEAT_BLOCKS):
            size = repeat_size + int(repeat_index < larger_repeats)
            repeat_anchors = anchors[anchor_offset : anchor_offset + size]
            anchor_offset += size
            cumulative = repeat_split_counts(anchor_offset)
            counts = [
                current - previous
                for current, previous in zip(cumulative, previous_cumulative, strict=True)
            ]
            if any(count <= 0 for count in counts):
                raise ValueError(
                    f"{recording}: cumulative repeat apportionment produced non-positive "
                    f"local counts in repeat {repeat_index}: {counts}"
                )
            previous_cumulative = cumulative
            split_offset = 0
            for split, count in zip(SPLITS, counts, strict=True):
                block_anchors = repeat_anchors[split_offset : split_offset + count]
                blocks.append((split, block_anchors))
                split_offset += count

        open_outages = [
            open_outage_interval(outage)
            for outage in gt_outages(
                candidates, repeat_config.gt_gap_factor, repeat_config.gt_gap_min_s
            )
        ]
        for block_index, (split, block_anchors) in enumerate(blocks):
            nominal_start = extent[0] if block_index == 0 else int(block_anchors[0])
            nominal_end = (
                extent[1] if block_index == len(blocks) - 1 else int(blocks[block_index + 1][1][0])
            )
            fragments = subtract_intervals(nominal_start, nominal_end, open_outages)
            retained = 0
            for fragment_index, (start, end) in enumerate(fragments):
                n_eligible = int(((block_anchors >= start) & (block_anchors < end)).sum())
                if not n_eligible:
                    continue
                item = {
                    "recording": recording,
                    "clip_id": f"{recording}:s{block_index:03d}c{fragment_index:02d}",
                    "split": split,
                    "nominal_start_ns": nominal_start,
                    "nominal_end_ns": nominal_end,
                    "start_ns": start,
                    "end_ns": end,
                    "n_eligible": n_eligible,
                }
                FrozenClip(**item).validate()
                clips.append(item)
                retained += n_eligible
            if retained != len(block_anchors):
                raise ValueError(
                    f"{recording}: logical repeat block {block_index} lost assigned anchors"
                )

    settings = asdict(repeat_config)
    settings.pop("split_sections")
    settings.pop("long_recording_s")
    settings.update(repeat_blocks=REPEAT_BLOCKS, boundary_policy=CROSS_SPLIT_POLICY)
    manifest = {
        "schema_version": 1,
        "strategy": REPEAT_STRATEGY,
        "interval_convention": _INTERVAL_CONVENTION,
        "config": settings,
        "clips": clips,
    }
    _read_assignment(manifest)
    return manifest


def create_assignment(
    config: ShortClipConfig,
    recordings: Iterable[str],
    data_root: Path = MMAUD_DATA_DIR,
    *,
    split_sections: Mapping[str, int] | None = None,
    subdivide_sections: bool = False,
    fdti_repeats: bool = False,
) -> dict:
    """Plan selected recordings in memory and return a frozen manifest V1 dictionary."""
    config.validate()
    names = tuple(recordings)
    if not names or any(not isinstance(name, str) or not name for name in names):
        raise ValueError("recordings must contain at least one nonempty name")
    if len(set(names)) != len(names):
        raise ValueError("recordings must be distinct")
    _validate_supported_recording_names(names)
    if fdti_repeats:
        if split_sections is not None or subdivide_sections:
            raise ValueError("fdti_repeats cannot be combined with section options")
        if config.clip_overrides:
            raise ValueError("clip_overrides are not supported with fdti_repeats")
        return _create_repeat_assignment(config, names, Path(data_root))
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
        config, _, clips = validate_manifest_payload(manifest)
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


def _recording_timeline(
    recording: str,
    lanes: Mapping[str, np.ndarray],
    candidate_ts: np.ndarray,
    clips: list[FrozenClip],
    config: ClipConfig,
) -> dict:
    rgb_ts = np.asarray(lanes.get(RGB_LANE, np.empty(0, np.int64)), dtype=np.int64)
    if len(candidate_ts) == 0 or len(rgb_ts) == 0:
        raise ValueError(f"{recording}: need both relative GT and RGB lanes for the base extent")
    extent = (
        max(int(candidate_ts[0]), int(rgb_ts[0])),
        min(int(candidate_ts[-1]), int(rgb_ts[-1])),
    )
    if extent[0] >= extent[1]:
        raise ValueError(f"{recording}: empty base extent {extent}")

    extent_candidates = candidate_ts[(candidate_ts >= extent[0]) & (candidate_ts < extent[1])]
    outages = []
    for outage in gt_outages(extent_candidates, config.gt_gap_factor, config.gt_gap_min_s):
        start, end = open_outage_interval(outage)
        start, end = max(extent[0], start), min(extent[1], end)
        if start < end:
            outages.append((start, end))

    ordered = sorted(clips, key=lambda clip: clip.start_ns)
    split_gaps = [
        (int(left.end_ns), int(right.start_ns))
        for left, right in pairwise(ordered)
        if left.split != right.split and right.start_ns > left.end_ns
    ]
    return {
        "extent_ns": extent,
        "outages_ns": outages,
        "split_gaps_ns": split_gaps,
    }


def _inspect_clips(
    config: ClipConfig,
    clips: list[tuple[FrozenClip, dict]],
    data_root: Path,
    recordings: set[str] | None,
    validated: Mapping[str, _AnalysisInputs] | None = None,
    boundary_policy: str = "clip",
) -> tuple[list[dict], dict[str, dict]]:
    offset_ns = context_offset_ns(config, boundary_policy)
    if recordings is not None:
        clips = [item for item in clips if item[0].recording in recordings]
    by_recording = defaultdict(list)
    for index, (clip, _) in enumerate(clips):
        by_recording[clip.recording].append(index)
    rows = [None] * len(clips)
    timelines = {}

    for recording, indexes in by_recording.items():
        if validated is None:
            lanes, candidate_ts, candidate_xyz = _load_recording(data_root, recording)
            available = candidate_ts[sensor_availability(candidate_ts, lanes, config)["all"]]
        else:
            lanes, candidate_ts, candidate_xyz, available = validated[recording]
        recording_clips = [clips[index][0] for index in indexes]
        timelines[recording] = _recording_timeline(
            recording, lanes, candidate_ts, recording_clips, config
        )
        for index in indexes:
            clip, original = clips[index]
            stamps = available[(available >= clip.start_ns + offset_ns) & (available < clip.end_ns)]
            xyz = candidate_xyz[np.searchsorted(candidate_ts, stamps)]
            row = dict(original)
            row.update(_track_metrics(stamps, xyz))
            row["eligible_count_matches"] = len(stamps) == clip.n_eligible
            rows[index] = row
    return rows, timelines


def inspect_assignment(
    manifest: dict, data_root: Path = MMAUD_DATA_DIR
) -> tuple[list[dict], dict[str, dict]]:
    """Analyze saved clips and build integer-ns timelines read-only, without replanning.

    Split gaps are the actual positive unassigned intervals between consecutive
    retained clips of unlike splits. They may include outages and trimmed fragments,
    so they need not equal the original planned safety buffer.
    """
    config, clips = _read_assignment(manifest)
    boundary_policy = manifest["config"].get("boundary_policy", "clip")
    return _inspect_clips(config, clips, Path(data_root), None, boundary_policy=boundary_policy)


def _availability_inputs(
    derived: DerivedSequence,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    labels = derived.labels[derived.gt_topic]
    candidates = np.asarray(sorted(labels), dtype=np.int64)
    candidate_xyz = np.asarray([labels[int(stamp)] for stamp in candidates], dtype=float)
    lanes = {}
    for lane in (RGB_LANE, *AUDIO_LANES, *LIDAR_LANES):
        topic = lane.split(":", 1)[1]
        lanes[lane] = np.asarray(
            sorted({row[0] for row in derived.observations.get(topic, [])}),
            dtype=np.int64,
        )
    return candidates, candidate_xyz, lanes


def preview_assignment(
    manifest: dict, data_root: Path = MMAUD_DATA_DIR
) -> tuple[list[dict], dict[str, dict], list[str]]:
    """Validate every V1 entry with builder reads, then render only that buildable subset."""
    config, clips = _read_assignment(manifest)
    boundary_policy = manifest["config"].get("boundary_policy", "clip")
    recordings = {clip.recording for clip, _ in clips}
    indexed = sorted(recordings.intersection(V1_SEQUENCES))
    if not indexed:
        raise ValueError(
            "no V1 recordings with clips; the SQLite builder requires at least one of "
            f"{', '.join(V1_SEQUENCES)}"
        )
    not_indexed = sorted(recordings.difference(V1_SEQUENCES))
    rules = _rules_ns(None)
    validated = {}
    for recording in indexed:
        folder = Path(data_root) / "derived" / recording
        try:
            derived = read_derived_sequence(folder, LEICA_TOPICS[0], rules)
        except (OSError, KeyError, TypeError, ValueError, wave.Error) as exc:
            raise ValueError(f"{folder}: {exc}") from exc
        candidates, candidate_xyz, lanes = _availability_inputs(derived)
        recording_clips = [clip for clip, _ in clips if clip.recording == recording]
        available = validate_frozen_clip_eligibility(
            recording_clips, candidates, lanes, config, boundary_policy
        )
        validated[recording] = (lanes, candidates, candidate_xyz, available)

    rows, timelines = _inspect_clips(
        config,
        clips,
        Path(data_root),
        set(indexed),
        validated,
        boundary_policy,
    )
    return rows, timelines, not_indexed


def analyze_assignment(manifest: dict, data_root: Path = MMAUD_DATA_DIR) -> list[dict]:
    """Analyze frozen clips read-only, flagging eligibility drift without replanning."""
    rows, _ = inspect_assignment(manifest, data_root)
    return rows
