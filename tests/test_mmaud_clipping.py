"""Outcome-driven checks for thesis.mmaud.clipping: retained sides around hard
outages, split buffers and half-open safety, recalibration, sensor availability,
config validation, and no-viable-data handling. No dataset needed."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from thesis.mmaud import clipping
from thesis.mmaud.clipping import ClipConfig

S = clipping.NS_PER_S
BASE = 1_700_000_000_000_000_000


def every_second(count: int) -> np.ndarray:
    """count GT stamps one second apart from BASE."""
    return BASE + np.arange(count).astype(np.int64) * S


def with_outage(full: np.ndarray, drop_from_s: float, resume_at_s: float) -> np.ndarray:
    """Remove labels in [drop_from_s, resume_at_s), leaving a hard outage."""
    return np.concatenate(
        [full[full < BASE + drop_from_s * S], full[full >= BASE + resume_at_s * S]]
    )


def dense_lanes(gt_ts: np.ndarray) -> dict[str, np.ndarray]:
    """Every lane densely covers the GT moments: rgb/lidar 50 ms in the past,
    audio 100 Hz per topic."""
    lanes = {clipping.GT_LANE: gt_ts}
    lanes[clipping.RGB_LANE] = gt_ts - 50_000_000
    lanes[clipping.LIDAR_LANES[0]] = gt_ts - 50_000_000
    lanes[clipping.LIDAR_LANES[1]] = gt_ts - 50_000_000
    for lane in clipping.AUDIO_LANES:
        lanes[lane] = gt_ts - 500_000_000 + (np.arange(len(gt_ts)) * 10_000_000).astype(np.int64)
    return lanes


def plan(gt_ts: np.ndarray, **overrides) -> clipping.RecordingPlan:
    return clipping.plan_recording(
        "syn", dense_lanes(gt_ts), ClipConfig(long_recording_s=1000.0, **overrides)
    )


def test_pham4_like_middle_outage_keeps_both_sides_as_clips() -> None:
    # 100 s at 1 Hz with a 21 s hard outage between labels t=29 and t=50
    gt_ts = with_outage(every_second(100), 30, 50)
    config = ClipConfig(long_recording_s=1000.0)
    result = plan(gt_ts)
    assert result.outages == [(BASE + 29 * S, BASE + 50 * S)]
    open_start, open_end = clipping.open_outage_interval(result.outages[0])
    ts = result.candidate_ts
    kept = np.zeros(len(ts), dtype=bool)
    for _section, (start, end) in result.clip_items():
        assert not (start < open_end and end > open_start)  # no clip spans the outage
        kept |= (ts >= start) & (ts < end)
    # the outage lands inside the train section: both healthy parts survive as two
    # independent clips of the same split, with no safety gap between them
    train = next(s for s in result.sections if s.split == "train")
    assert len(train.clips) == 2
    left, right = train.clips
    assert left[1] <= open_start and right[0] >= open_end
    assert not (kept & (ts >= open_start) & (ts < open_end)).any()
    # context restarts per clip: the first moment of each clip is context-unsafe
    for _s, (a, b) in result.clip_items():
        first = ts[(ts >= a) & (ts < b)]
        assert len(first) == 0 or first[0] - config.effective_context_ns < a
    assert sum(result.losses.values()) == len(ts)
    assert clipping.check_invariants(result, config) == []


def test_partial_gap_overlap_still_excludes_no_label_interval() -> None:
    # the 5 s safety gap may cover part of the no-label interval, but no kept clip
    # may contain any of it
    gt_ts = with_outage(every_second(100), 70, 91)
    config = ClipConfig(long_recording_s=1000.0)
    result = plan(gt_ts)
    assert result.outages == [(BASE + 69 * S, BASE + 91 * S)]
    open_start, open_end = clipping.open_outage_interval(result.outages[0])
    for _s, (start, end) in result.clip_items():
        assert not (start < open_end and end > open_start)
    assert clipping.check_invariants(result, config) == []


def test_unlike_splits_keep_safety_gap_half_open_bounds() -> None:
    gt_ts = every_second(200)
    config = ClipConfig(long_recording_s=1000.0, min_gap_s=5.0)
    result = plan(gt_ts)
    assert result.gaps and len(result.gaps) == 2
    items = sorted(((s.split, c) for s, c in result.clip_items()), key=lambda x: x[1][0])
    for (split1, (_a1, b1)), (split2, (a2, _b2)) in itertools.pairwise(items):
        assert b1 <= a2  # half-open, disjoint
        if split1 != split2:
            assert a2 - b1 >= config.gap_ns  # full safety gap between unlike splits
    assert clipping.check_invariants(result, config) == []


def test_recalibration_improves_shares_without_emptying_splits() -> None:
    # skewed: audio policy makes t >= 80 s unavailable, so nominal 70/15/15 cuts
    # over all available moments land badly; recalibration must improve the error
    full = every_second(200)
    lanes = dense_lanes(full)
    for lane in clipping.AUDIO_LANES:
        lanes[lane] = lanes[lane][:80]
    config = ClipConfig(long_recording_s=1000.0)
    result = clipping.plan_recording("syn", lanes, config)
    rank = result.candidate_ts[result.available]
    nominal = clipping.nominal_section_bounds(
        result.extent[0],
        result.extent[1],
        rank,
        ["train", "val", "test"],
        config.split_fractions,
        {"train": 1, "val": 1, "test": 1},
    )
    nom_sections, _, nom_losses, _ = clipping._evaluate_bounds(
        nominal,
        result.candidate_ts,
        result.available,
        result.outages,
        config.gap_ns,
        config.effective_context_ns,
    )
    nom_penalty = clipping._ratio_penalty(clipping._shares(nom_sections), config.split_fractions)
    fin_penalty = clipping._ratio_penalty(result.realized_shares(), config.split_fractions)
    assert fin_penalty <= nom_penalty + 1e-12
    assert all(
        any(s.split == split and s.n_eligible > 0 for s in result.sections)
        for split in clipping.SPLITS
    )
    assert result.losses["eligible"] >= nom_losses["eligible"] - max(
        1, nom_losses["eligible"] // 100
    )
    assert clipping.check_invariants(result, config) == []


def test_recalibration_keeps_outage_out_of_clips() -> None:
    gt_ts = with_outage(every_second(160), 80, 100)
    config = ClipConfig(long_recording_s=1000.0)
    result = plan(gt_ts)
    assert result.outages == [(BASE + 79 * S, BASE + 100 * S)]
    open_start, open_end = clipping.open_outage_interval(result.outages[0])
    for _s, (start, end) in result.clip_items():
        assert not (start < open_end and end > open_start)
    assert clipping.check_invariants(result, config) == []


def test_audio_lidar_short_drops_tolerated_and_zero_disables() -> None:
    gt_ts = every_second(200)
    lanes = dense_lanes(gt_ts)
    # one audio topic stops at t=71 s: with min 4/4 channels, moments >= 72 s fail;
    # one lidar stops at t=10 s but the other stays dense (min 1/2 satisfied)
    lanes[clipping.AUDIO_LANES[3]] = lanes[clipping.AUDIO_LANES[3]][:71]
    lanes[clipping.LIDAR_LANES[1]] = lanes[clipping.LIDAR_LANES[1]][:11]
    config = ClipConfig(long_recording_s=1000.0)
    avail = clipping.sensor_availability(gt_ts, lanes, config)
    assert avail["audio"][:71].all() and not avail["audio"][72:].any()
    assert avail["lidar"].all()
    # zero requirement disables the lane and never truncates the extent
    off = ClipConfig(long_recording_s=1000.0, min_audio_channels=0, min_lidar_sensors=0)
    result = clipping.plan_recording(
        "syn", {**lanes, clipping.AUDIO_LANES[0]: lanes[clipping.AUDIO_LANES[0]][:3]}, off
    )
    rgb_ts = lanes[clipping.RGB_LANE]
    assert result.extent == (
        max(int(gt_ts[0]), int(rgb_ts[0])),
        min(int(gt_ts[-1]), int(rgb_ts[-1])),
    )
    assert result.losses["unavailable"] == 0
    assert clipping.check_invariants(result, off) == []


def test_hard_outage_floor_and_mavic3_like_short_hole() -> None:
    # 4 s hole at 1 Hz is hard via the default 2 s floor; a ~0.7 s hole at 20 Hz is not
    gt4 = with_outage(every_second(100), 40, 44)
    assert clipping.gt_outages(gt4, 3.0, 2.0) == [(BASE + 39 * S, BASE + 44 * S)]
    step = 50_000_000
    full = BASE + np.arange(400) * step
    gt_fast = np.concatenate([full[full < BASE + 400 * step], full[full >= BASE + 414 * step]])
    config = ClipConfig(long_recording_s=1000.0)
    assert clipping.gt_outages(gt_fast, config.gt_gap_factor, config.gt_gap_min_s) == []
    result = plan(gt_fast)
    assert result.outages == []
    assert clipping.check_invariants(result, config) == []


def test_distributed_layout_and_config_sections() -> None:
    gt_ts = every_second(400)
    config = ClipConfig(long_recording_s=300.0)  # 400 s extent -> distributed
    result = clipping.plan_recording("syn", dense_lanes(gt_ts), config)
    assert result.layout == "distributed"
    assert [s.split for s in result.sections] == [
        "train",
        "val",
        "test",
        "train",
        "test",
        "val",
        "train",
    ]
    assert len(result.gaps) == 6
    assert sum(result.losses.values()) == len(result.candidate_ts)
    assert clipping.check_invariants(result, config) == []
    custom = ClipConfig(split_sections={"train": 2, "val": 2, "test": 1}, long_recording_s=300.0)
    result2 = clipping.plan_recording("syn", dense_lanes(gt_ts), custom)
    assert [s.split for s in result2.sections] == ["train", "val", "test", "train", "val"]
    assert len(result2.gaps) == 4


def test_missing_lane_reported_and_no_available_moments_raises() -> None:
    lanes = dense_lanes(every_second(20))
    del lanes[clipping.LIDAR_LANES[1]]
    result = clipping.plan_recording("syn", lanes, ClipConfig(long_recording_s=1000.0))
    assert clipping.LIDAR_LANES[1] in result.missing_lanes
    lanes[clipping.RGB_LANE] = np.empty(0, np.int64)  # required lane empty
    with pytest.raises(ValueError, match="RGB"):
        clipping.plan_recording("syn", lanes, ClipConfig(long_recording_s=1000.0))


def test_config_validation() -> None:
    with pytest.raises(ValueError):
        ClipConfig(split_fractions={"train": 0.7, "val": 0.3}).validate()
    with pytest.raises(ValueError):
        ClipConfig(split_fractions={"train": 0.5, "val": 0.3, "test": 0.1}).validate()
    with pytest.raises(ValueError):
        ClipConfig(min_audio_channels=5).validate()
    with pytest.raises(ValueError):
        ClipConfig(split_sections={"train": 1, "val": 0, "test": 1}).validate()
    with pytest.raises(ValueError):
        ClipConfig(gt_gap_min_s=-1.0).validate()
