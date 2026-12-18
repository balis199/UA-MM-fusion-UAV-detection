"""Outcome-driven checks for thesis.mmaud.short_clips: 20 s clips never crossing
hard outages, stable IDs and overrides, split assignment balance, safety gaps, and
no-viable-data handling. No dataset needed."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from thesis.mmaud import clipping, short_clips
from thesis.mmaud.short_clips import ShortClipConfig

S = clipping.NS_PER_S
BASE = 1_700_000_000_000_000_000


def every_second(count: int) -> np.ndarray:
    return BASE + np.arange(count).astype(np.int64) * S


def with_outage(full: np.ndarray, drop_from_s: float, resume_at_s: float) -> np.ndarray:
    return np.concatenate(
        [full[full < BASE + drop_from_s * S], full[full >= BASE + resume_at_s * S]]
    )


def dense_lanes(gt_ts: np.ndarray) -> dict[str, np.ndarray]:
    lanes = {clipping.GT_LANE: gt_ts}
    lanes[clipping.RGB_LANE] = gt_ts - 50_000_000
    lanes[clipping.LIDAR_LANES[0]] = gt_ts - 50_000_000
    lanes[clipping.LIDAR_LANES[1]] = gt_ts - 50_000_000
    for lane in clipping.AUDIO_LANES:
        lanes[lane] = gt_ts - 500_000_000 + (np.arange(len(gt_ts)) * 10_000_000).astype(np.int64)
    return lanes


def plan(gt_ts: np.ndarray, **overrides) -> short_clips.ShortClipPlan:
    return short_clips.plan_short_clips("syn", dense_lanes(gt_ts), ShortClipConfig(**overrides))


def test_natural_outage_gap_replaces_synthetic_trim() -> None:
    # hard outage between t=40 and t=60 leaves a 20 s natural gap between the clips
    # ending at t=40 and starting at t=60; with gap_ns=5 s no synthetic gap is reported
    # and neither edge is trimmed
    gt_ts = with_outage(every_second(100), 40, 60)
    config = ShortClipConfig(min_gap_s=5.0)
    result = plan(gt_ts)
    assert result.outages == [(BASE + 39 * S, BASE + 60 * S)]
    # wherever unlike neighbors are separated by >= gap_ns naturally, no synthetic
    # gap is recorded and no edge is trimmed
    by_time = sorted(result.clips, key=lambda c: c.effective[0])
    unlike = [(a, b) for a, b in itertools.pairwise(by_time) if a.split != b.split]
    assert unlike  # at least one unlike boundary exists
    for a, b in unlike:
        natural = b.nominal[0] - a.nominal[1]
        if natural >= config.gap_ns:
            # natural separation suffices: left edge untrimmed, no synthetic gap over it
            assert a.effective[1] == a.nominal[1]
            assert not any(g[0] < b.nominal[0] and g[1] > a.nominal[1] for g in result.gaps)
    assert short_clips.check_invariants(result, config) == []


def test_manual_drop_creates_natural_gap_without_extra_trim() -> None:
    gt_ts = every_second(200)
    draft = short_clips.draft_short_clips("syn", dense_lanes(gt_ts), ShortClipConfig())
    # drop the middle clip; the neighbors' natural gap (20 s) already exceeds gap_ns
    mid = draft.nominal[len(draft.nominal) // 2][0]
    config = ShortClipConfig(min_gap_s=5.0)
    result = short_clips.apply_edits(draft, config, {mid: "drop"})
    assert mid in [cid for cid, _ in result.dropped]
    # the dropped clip leaves a 20 s natural gap >= gap_ns between its former
    # neighbors: no synthetic gap there and no edge trim on those two clips
    nominal_bounds = {cid: b for cid, b in draft.nominal}
    by_time = sorted(result.clips, key=lambda c: c.effective[0])
    # the pair straddling the dropped clip: natural gap 20 s >= gap_ns 5 s, so the
    # left edge is untrimmed and no synthetic gap covers that boundary
    left = max(
        (c for c in by_time if c.nominal[1] <= nominal_bounds[mid][0]), key=lambda c: c.nominal[1]
    )
    right = min(
        (c for c in by_time if c.nominal[0] >= nominal_bounds[mid][1]), key=lambda c: c.nominal[0]
    )
    assert left.effective[1] == left.nominal[1]  # no right-trim from the natural gap
    assert not any(
        g[0] < right.nominal[0] and g[1] > left.nominal[1] for g in result.gaps
    )  # no synthetic gap over the natural one
    assert short_clips.check_invariants(result, config) == []


def test_apply_edits_reuses_draft_ids_and_auto_splits() -> None:
    gt_ts = every_second(200)
    config = ShortClipConfig()
    draft = short_clips.draft_short_clips("syn", dense_lanes(gt_ts), config)
    # no edits: final plan keeps the draft's IDs and bounds; splits equal the auto
    # assignment except where the bounded after-trim adjustment improved the actual
    # balance (still no IDs/bounds change)
    result = short_clips.apply_edits(draft, config, {})
    assert {c.clip_id for c in result.clips} == set(draft.auto_split)
    assert {c.clip_id: c.nominal for c in result.clips} == dict(draft.nominal)
    # reassign one clip: only that clip's split changes, IDs/bounds unchanged
    target = result.clips[0].clip_id
    result2 = short_clips.apply_edits(draft, config, {target: "test"})
    assert next(c for c in result2.clips if c.clip_id == target).split == "test"
    assert {c.clip_id: c.nominal for c in result2.clips if c.clip_id != target} == {
        c.clip_id: c.nominal for c in result.clips if c.clip_id != target
    }
    # unknown IDs raise against the generated manifest
    with pytest.raises(ValueError, match="unknown clip IDs"):
        short_clips.apply_edits(draft, config, {"syn:r9c99": "drop"})


def test_clips_are_20s_grid_and_never_cross_hard_outage() -> None:
    # 100 s at 1 Hz, hard outage between t=29 and t=50 -> two runs
    gt_ts = with_outage(every_second(100), 30, 50)
    result = plan(gt_ts)
    assert result.outages == [(BASE + 29 * S, BASE + 50 * S)]
    open_start, open_end = clipping.open_outage_interval(result.outages[0])
    assert len(result.clips) > 0
    for clip in result.clips:
        assert clip.nominal[1] - clip.nominal[0] <= 20 * S
        assert not (clip.nominal[0] < open_end and clip.nominal[1] > open_start)
    # stable IDs: run ordinal prefixes r0/r1, no clip from run 0 extends past the outage
    ids = [c.clip_id for c in result.clips]
    assert len(ids) == len(set(ids))
    assert any(i.endswith("r0c00") for i in ids) and any("r1c00" in i for i in ids)


def test_pham4_like_outage_keeps_clips_on_both_sides() -> None:
    gt_ts = with_outage(every_second(100), 30, 50)
    config = ShortClipConfig()
    result = plan(gt_ts)
    open_start, open_end = clipping.open_outage_interval(result.outages[0])
    for clip in result.clips:
        assert not (clip.effective[0] < open_end and clip.effective[1] > open_start)
    assert any(c.effective[1] <= open_start for c in result.clips)
    assert any(c.effective[0] >= open_end for c in result.clips)
    assert short_clips.check_invariants(result, config) == []


def test_unlike_neighbors_keep_safety_gap_same_split_contiguous() -> None:
    gt_ts = every_second(200)  # 10 nominal clips, no outage
    config = ShortClipConfig(min_gap_s=5.0)
    result = plan(gt_ts)
    items = sorted(((c.split, c.effective) for c in result.clips), key=lambda x: x[1][0])
    for (split1, (_, b1)), (split2, (a2, _)) in itertools.pairwise(items):
        assert b1 <= a2  # half-open, disjoint
        if split1 != split2:
            assert a2 - b1 >= config.gap_ns
    assert short_clips.check_invariants(result, config) == []


def test_split_assignment_balances_and_reports_deviation() -> None:
    gt_ts = every_second(400)  # 20 clips of 20 s
    config = ShortClipConfig()
    result = plan(gt_ts)
    shares = result.realized_shares()
    # discrete clip assignment: close to 70/15/15 but deviation is transparent
    assert abs(shares["train"] - 0.70) <= 0.10
    assert result.share_deviation_pp(config.split_fractions) < 10.0
    assert all(
        any(c.split == s and c.n_eligible > 0 for c in result.clips) for s in clipping.SPLITS
    )
    assert sum(result.losses.values()) == len(result.candidate_ts)
    assert short_clips.check_invariants(result, config) == []


def test_override_drop_and_reassign_by_id_without_moving_other_cuts() -> None:
    gt_ts = every_second(200)
    result = plan(gt_ts)
    nominal_by_id = {c.clip_id: c.nominal for c in result.clips}
    target = result.clips[0].clip_id
    cfg = ShortClipConfig(clip_overrides={target: "drop"})
    result2 = short_clips.plan_short_clips("syn", dense_lanes(gt_ts), cfg)
    assert target in [cid for cid, _ in result2.dropped]
    assert target not in [c.clip_id for c in result2.clips]
    # every other nominal cut is unchanged
    for c in result2.clips:
        assert c.nominal == nominal_by_id[c.clip_id]
    # reassign to another split
    cfg2 = ShortClipConfig(clip_overrides={target: "test"})
    result3 = short_clips.plan_short_clips("syn", dense_lanes(gt_ts), cfg2)
    moved = next(c for c in result3.clips if c.clip_id == target)
    assert moved.split == "test"
    # unknown IDs raise clearly
    with pytest.raises(ValueError, match="unknown clip IDs"):
        short_clips.plan_short_clips(
            "syn", dense_lanes(gt_ts), ShortClipConfig(clip_overrides={"syn:r9c99": "drop"})
        )


def test_zero_eligible_clip_dropped_and_neighbors_safe() -> None:
    # audio policy kills the middle clips; they must drop, not stay unsafe
    full = every_second(200)
    lanes = dense_lanes(full)
    for lane in clipping.AUDIO_LANES:
        packets = lanes[lane]
        lanes[lane] = packets[
            (packets < BASE + 39 * S) | (packets >= BASE + 81 * S)
        ]  # kill t=40..80
    config = ShortClipConfig()
    result = short_clips.plan_short_clips("syn", lanes, config)
    assert result.dropped  # some clips dropped
    for c in result.clips:
        assert c.n_eligible > 0
    assert short_clips.check_invariants(result, config) == []


def test_short_hole_not_outage_and_floor_hard_outage() -> None:
    # ~0.7 s hole at 20 Hz is below the 2 s floor: clips may span it
    step = 50_000_000
    full = BASE + np.arange(400) * step
    gt_fast = np.concatenate([full[full < BASE + 400 * step], full[full >= BASE + 414 * step]])
    result = plan(gt_fast)
    assert result.outages == [] and result.outage_seconds == 0.0
    # 4 s hole at 1 Hz is hard via the floor
    gt4 = with_outage(every_second(100), 40, 44)
    assert clipping.gt_outages(gt4, 3.0, 2.0) == [(BASE + 39 * S, BASE + 44 * S)]


def test_no_available_moments_raises_and_missing_lane_reported() -> None:
    lanes = dense_lanes(every_second(20))
    lanes[clipping.RGB_LANE] = np.empty(0, np.int64)
    with pytest.raises(ValueError, match="RGB"):
        short_clips.plan_short_clips("syn", lanes, ShortClipConfig())
    lanes = dense_lanes(every_second(20))
    del lanes[clipping.LIDAR_LANES[1]]
    result = short_clips.plan_short_clips("syn", lanes, ShortClipConfig())
    assert clipping.LIDAR_LANES[1] in result.missing_lanes


def test_config_validation() -> None:
    with pytest.raises(ValueError):
        ShortClipConfig(split_fractions={"train": 0.7, "val": 0.3}).validate()
    with pytest.raises(ValueError):
        ShortClipConfig(clip_length_s=0).validate()
    with pytest.raises(ValueError):
        ShortClipConfig(clip_overrides={"x": "nope"}).validate()
    with pytest.raises(ValueError):
        ShortClipConfig(min_audio_channels=5).validate()
