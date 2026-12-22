"""Short-clip planning for MMAUD recordings: assign ~20 s clips to train/val/test.

Companion to `thesis.mmaud.clipping` (section-based planner, kept unchanged): same
shared policy helpers (`sensor_availability`, `gt_outages`, `open_outage_interval`,
`subtract_intervals`, `context_eligible`, `finite_unique_gt`) are reused from there;
only the assignment strategy lives here.

All math is integer nanoseconds on the derived indexes (`ts_ns`); intervals are
half-open `[start_ns, end_ns)`. Each recording is cut into roughly `clip_length_s`
(20 s) clips that never cross a hard Leica outage: clips are gridded inside each
hard-GT-contiguous run of the base extent. Every clip gets a stable ID
`{recording}:r{run}c{ordinal}` derived before any filtering, so clips can be dropped
or reassigned by ID via `clip_overrides` without moving any other cut.

Whole clips are assigned to splits by cumulative eligible-moment targets, then one
bounded refinement pass moves a boundary clip to the neighboring split when it
strictly reduces the worst share deviation without emptying a split. Because
assignment is discrete, realized shares deviate from the target; the deviation is
reported, not hidden. Clips with no eligible moment (after context and sensor
availability, including after safety trims) are dropped and reported, so a
zero-eligible clip never leaves unsafe neighbors.

Between consecutive retained clips of unlike splits, a safety gap of width
`max(min_gap_s, effective context)` is trimmed from the shared boundary (half from
each side); same-split neighbors stay contiguous. Context restarts at every
effective clip edge. The base extent is the RGB ∩ GT intersection and never the
shorter optional lanes.
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from thesis.mmaud.clipping import (
    AUDIO_LANES,
    GT_LANE,
    LIDAR_LANES,
    NS_PER_S,
    RGB_LANE,
    SPLITS,
    context_eligible,
    gt_outages,
    open_outage_interval,
    sensor_availability,
    subtract_intervals,
)

DROP = "drop"


@dataclass(frozen=True)
class ShortClipConfig:
    """Editable knobs for the short-clip plan; see module docstring for semantics."""

    split_fractions: Mapping[str, float] = field(
        default_factory=lambda: {"train": 0.70, "val": 0.15, "test": 0.15}
    )
    clip_length_s: float = 20.0  # nominal clip length inside each hard-outage-free run
    # clip_id -> split ("train"/"val"/"test") or "drop"; unknown IDs raise
    clip_overrides: Mapping[str, str] = field(default_factory=dict)
    min_gap_s: float = 5.0
    context_s: float = 1.0
    rgb_max_age_ms: int = 100
    audio_window_ms: int = 1_000
    min_audio_channels: int = 4
    audio_max_gap_s: float | None = 1.0
    lidar_max_age_ms: int = 100
    min_lidar_sensors: int = 1
    gt_gap_factor: float = 3.0
    gt_gap_min_s: float = 2.0

    def validate(self) -> None:
        fractions = dict(self.split_fractions)
        if set(fractions) != set(SPLITS) or any(v <= 0 for v in fractions.values()):
            raise ValueError(f"split_fractions must be positive for exactly {SPLITS}")
        if abs(sum(fractions.values()) - 1.0) > 1e-9:
            raise ValueError("split_fractions must sum to 1")
        if self.clip_length_s <= 0:
            raise ValueError("clip_length_s must be positive")
        for clip_id, target in dict(self.clip_overrides).items():
            if target != DROP and target not in SPLITS:
                raise ValueError(f"clip_overrides[{clip_id!r}] must be a split or {DROP!r}")
        if self.min_gap_s < 0 or self.context_s < 0:
            raise ValueError("gap and context durations must be nonnegative")
        if self.rgb_max_age_ms < 0 or self.lidar_max_age_ms < 0 or self.audio_window_ms <= 0:
            raise ValueError("match tolerances/windows must be positive")
        if not 0 <= self.min_audio_channels <= len(AUDIO_LANES):
            raise ValueError(f"min_audio_channels must be in 0..{len(AUDIO_LANES)}")
        if self.audio_max_gap_s is not None and self.audio_max_gap_s < 0:
            raise ValueError("audio_max_gap_s must be nonnegative or None")
        if not 0 <= self.min_lidar_sensors <= len(LIDAR_LANES):
            raise ValueError(f"min_lidar_sensors must be in 0..{len(LIDAR_LANES)}")
        if self.gt_gap_factor <= 0 or self.gt_gap_min_s < 0:
            raise ValueError("gt gap factor must be positive and the floor nonnegative")

    @property
    def clip_ns(self) -> int:
        return round(self.clip_length_s * NS_PER_S)

    @property
    def context_ns(self) -> int:
        return round(self.context_s * NS_PER_S)

    @property
    def effective_context_ns(self) -> int:
        """Longest lookback among the enabled input lanes."""
        lookbacks_ns = [self.context_ns, self.rgb_max_age_ms * 1_000_000]
        if self.min_audio_channels:
            lookbacks_ns.append(self.audio_window_ms * 1_000_000)
        if self.min_lidar_sensors:
            lookbacks_ns.append(self.lidar_max_age_ms * 1_000_000)
        return max(lookbacks_ns)

    @property
    def gap_ns(self) -> int:
        """Safety gap trimmed around the boundary between consecutive unlike-split clips."""
        return max(round(self.min_gap_s * NS_PER_S), self.effective_context_ns)


@dataclass
class ShortClip:
    clip_id: str
    split: str
    nominal: tuple[int, int]  # grid clip, never crosses a hard outage
    effective: tuple[int, int]  # after local safety trims around unlike neighbors
    n_eligible: int


@dataclass
class ShortClipPlan:
    recording: str
    extent: tuple[int, int]
    clips: list[ShortClip]  # retained clips, time order
    dropped: list[tuple[str, str]]  # (clip_id, reason)
    gaps: list[tuple[int, int]]
    outages: list[tuple[int, int]]  # label-bounded (a, b); no-label interval is [a + 1, b)
    outage_seconds: float
    missing_lanes: list[str]
    candidate_ts: np.ndarray
    available: np.ndarray
    eligible: np.ndarray
    losses: dict[str, int]  # split_gaps, context_edge, unavailable, eligible

    def realized_shares(self) -> dict[str, float]:
        counts = {split: 0 for split in SPLITS}
        for clip in self.clips:
            counts[clip.split] += clip.n_eligible
        total = sum(counts.values())
        return {split: (count / total if total else 0.0) for split, count in counts.items()}

    def share_deviation_pp(self, fractions: Mapping[str, float]) -> float:
        return 100.0 * max(
            abs(self.realized_shares()[split] - fractions[split]) for split in SPLITS
        )


def _assign_splits(eligible_counts: list[int], fractions: Mapping[str, float]) -> list[str]:
    """Assign whole clips to splits so cumulative eligible moments track the target
    fractions (clip-center rule), then bounded refinement: move a boundary clip to the
    neighboring split when it strictly reduces the worst share deviation without
    emptying a split."""
    total = sum(eligible_counts)
    bounds = [fractions["train"] * total, (fractions["train"] + fractions["val"]) * total]
    splits: list[str] = []
    cum = 0.0
    for count in eligible_counts:
        center = cum + count / 2
        splits.append("train" if center < bounds[0] else "val" if center < bounds[1] else "test")
        cum += count

    def penalty(assign: list[str]) -> float:
        if not total:
            return 0.0
        counts = {split: 0 for split in SPLITS}
        for split, count in zip(assign, eligible_counts, strict=True):
            counts[split] += count
        return max(abs(counts[s] / total - fractions[s]) for s in SPLITS)

    best_penalty = penalty(splits)
    for _ in range(2):
        improved = False
        for i in range(1, len(splits)):
            if splits[i] == splits[i - 1]:
                continue
            trial = list(splits)
            trial[i] = splits[i - 1]
            counts = {split: 0 for split in SPLITS}
            for split, count in zip(trial, eligible_counts, strict=True):
                counts[split] += count
            if any(counts[s] == 0 for s in SPLITS):
                continue
            trial_penalty = penalty(trial)
            if trial_penalty < best_penalty - 1e-12:
                splits, best_penalty, improved = trial, trial_penalty, True
        if not improved:
            break
    return splits


@dataclass
class ShortClipDraft:
    """Generated candidate clips before any manual edits: stable nominal IDs and the
    automatic split suggestion. `apply_edits` consumes this unchanged."""

    recording: str
    extent: tuple[int, int]
    nominal: list[tuple[str, tuple[int, int]]]  # (clip_id, nominal bounds), time order
    auto_split: dict[str, str]  # automatic suggestion per clip_id
    eligible_counts: dict[str, int]  # per nominal clip_id
    outages: list[tuple[int, int]]
    missing_lanes: list[str]
    candidate_ts: np.ndarray
    available: np.ndarray


def draft_short_clips(
    recording: str,
    lanes: Mapping[str, np.ndarray],
    config: ShortClipConfig,
) -> ShortClipDraft:
    """Generate the candidate clip list for one recording: 20 s grid inside each
    hard-outage-free run of the base extent, stable IDs, automatic split suggestion.
    No trims or drops are applied yet; `lanes` uses the lane names from
    `thesis.mmaud.clipping`."""
    config.validate()
    gt_ts = np.asarray(lanes[GT_LANE], dtype=np.int64)
    rgb_ts = np.asarray(lanes.get(RGB_LANE, np.empty(0, np.int64)), dtype=np.int64)
    if len(gt_ts) == 0 or len(rgb_ts) == 0:
        raise ValueError(f"{recording}: need both relative GT and RGB lanes for the base extent")
    extent = (max(int(gt_ts[0]), int(rgb_ts[0])), min(int(gt_ts[-1]), int(rgb_ts[-1])))
    if extent[0] >= extent[1]:
        raise ValueError(f"{recording}: empty base extent {extent}")
    candidates = gt_ts[(gt_ts >= extent[0]) & (gt_ts < extent[1])]
    available = sensor_availability(candidates, lanes, _as_clip_config(config))["all"]
    if not available.any():
        raise ValueError(f"{recording}: no sensor-available GT moment in the base extent")
    outages = gt_outages(candidates, config.gt_gap_factor, config.gt_gap_min_s)
    context_ns = config.effective_context_ns

    runs = subtract_intervals(extent[0], extent[1], [open_outage_interval(o) for o in outages])
    nominal: list[tuple[str, tuple[int, int]]] = []
    for run_idx, (run_start, run_end) in enumerate(runs):
        ordinal = 0
        start = run_start
        while start < run_end:
            end = min(start + config.clip_ns, run_end)
            nominal.append((f"{recording}:r{run_idx}c{ordinal:02d}", (start, end)))
            start = end
            ordinal += 1

    def clip_eligible(bounds: tuple[int, int]) -> np.ndarray:
        start, end = bounds
        return (
            (candidates >= start)
            & (candidates < end)
            & context_eligible(candidates, start, end, context_ns)
            & available
        )

    eligible_counts = {clip_id: int(clip_eligible(bounds).sum()) for clip_id, bounds in nominal}
    kept = [clip_id for clip_id, _ in nominal if eligible_counts[clip_id] > 0]
    auto_split = {
        clip_id: split
        for (clip_id, _), split in zip(
            [(c, b) for c, b in nominal if c in kept],
            _assign_splits([eligible_counts[c] for c in kept], config.split_fractions),
            strict=True,
        )
    }
    expected = [GT_LANE, RGB_LANE, *AUDIO_LANES, *LIDAR_LANES]
    missing = [lane for lane in expected if lane not in lanes or len(lanes[lane]) == 0]
    return ShortClipDraft(
        recording=recording,
        extent=extent,
        nominal=nominal,
        auto_split=auto_split,
        eligible_counts=eligible_counts,
        outages=outages,
        missing_lanes=missing,
        candidate_ts=candidates,
        available=available,
    )


def apply_edits(
    draft: ShortClipDraft,
    config: ShortClipConfig,
    overrides: Mapping[str, str],
) -> ShortClipPlan:
    """Apply manual clip edits to a draft without regenerating IDs or replanning
    unedited recordings' cuts: starts from the draft's automatic assignment, applies
    drop/reassign overrides, then runs trims and (only when no reassign overrides
    exist) the bounded after-trim balance adjustment on unpinned labels."""
    config.validate()
    nominal = draft.nominal
    nominal_bounds = {clip_id: bounds for clip_id, bounds in nominal}
    candidates = draft.candidate_ts
    available = draft.available
    outages = draft.outages
    context_ns = config.effective_context_ns
    gap_ns = config.gap_ns

    known_ids = {clip_id for clip_id, _ in nominal}
    unknown = sorted(set(dict(overrides)) - known_ids)
    if unknown:
        raise ValueError(f"{draft.recording}: unknown clip IDs in overrides: {unknown}")

    def clip_eligible(bounds: tuple[int, int]) -> np.ndarray:
        start, end = bounds
        return (
            (candidates >= start)
            & (candidates < end)
            & context_eligible(candidates, start, end, context_ns)
            & available
        )

    dropped: list[tuple[str, str]] = [
        (clip_id, "no eligible moment")
        for clip_id, _ in nominal
        if draft.eligible_counts[clip_id] == 0
    ]
    assign = dict(draft.auto_split)
    for clip_id, target in dict(overrides).items():
        if target == DROP:
            if clip_id in assign:
                dropped.append((clip_id, "dropped by override"))
                del assign[clip_id]
        else:
            assign[clip_id] = target

    # local safety trims around unlike consecutive retained clips. A natural time
    # gap (hard outage or manually dropped clip) already separating the neighbors counts
    # towards the required gap: only the missing part is trimmed, split across the two
    # edges, and a fully covered boundary reports no synthetic gap. Clips that lose all
    # eligible moments to the trim drop out so neighbors never stay unsafe.
    retained_ids = [clip_id for clip_id, _ in nominal if clip_id in assign]

    def trim_and_evaluate(
        kept_ids: list[str], assign_map: dict[str, str]
    ) -> tuple[dict[str, tuple[int, int]], list[tuple[int, int]], list[str]]:
        ordered = sorted(kept_ids, key=lambda c: nominal_bounds[c][0])
        effective: dict[str, tuple[int, int]] = {c: nominal_bounds[c] for c in ordered}
        gaps: list[tuple[int, int]] = []
        for pos in range(len(ordered) - 1):
            left, right = ordered[pos], ordered[pos + 1]
            if assign_map[left] == assign_map[right]:
                continue
            natural = nominal_bounds[right][0] - nominal_bounds[left][1]
            missing = max(0, gap_ns - natural)
            if missing == 0:
                continue  # natural gap already provides the full safety separation
            left_trim = missing // 2
            right_trim = missing - left_trim
            gaps.append(
                (nominal_bounds[right][0] - right_trim, nominal_bounds[right][0] + left_trim)
            )
            l_start, l_end = effective[left]
            effective[left] = (l_start, max(l_start, l_end - right_trim))
            r_start, r_end = effective[right]
            effective[right] = (r_start + left_trim, max(r_start + left_trim, r_end))
        alive = [c for c in ordered if clip_eligible(effective[c]).any()]
        return effective, gaps, alive

    effective, gaps, alive = trim_and_evaluate(retained_ids, assign)
    for _ in range(len(retained_ids) + 2):
        newly = [c for c in retained_ids if c not in alive]
        for c in newly:
            dropped.append((c, "no eligible moment after safety trim"))
        if not newly:
            break
        retained_ids = alive
        effective, gaps, alive = trim_and_evaluate(retained_ids, assign)

    # bounded final adjustment on automatic (unpinned) labels only, targeting the
    # ACTUAL after-trim balance: try moving one clip to another split; accept only a
    # strictly better actual share error with all splits alive. Skipped when manual
    # overrides exist (any kind), so with edits the draft's automatic assignment is
    # preserved exactly apart from the edited IDs.
    if not dict(overrides) and len(retained_ids) >= 3:

        def actual_penalty(assign_map: dict[str, str]) -> float:
            eff, _g, alive_ids = trim_and_evaluate(
                [c for c in retained_ids if assign_map.get(c) != DROP], assign_map
            )
            counts = {split: 0 for split in SPLITS}
            for c in alive_ids:
                counts[assign_map[c]] += int(clip_eligible(eff[c]).sum())
            total = sum(counts.values())
            if not total:
                return 0.0
            return max(abs(counts[s] / total - config.split_fractions[s]) for s in SPLITS)

        best_penalty = actual_penalty(assign)
        for _ in range(2):
            improved = False
            for c in retained_ids:
                for target in SPLITS:
                    if target == assign[c]:
                        continue
                    trial = dict(assign)
                    trial[c] = target
                    p = actual_penalty(trial)
                    alive_splits = {
                        trial[j] for j in retained_ids if clip_eligible(nominal_bounds[j]).any()
                    }
                    if set(alive_splits) == set(SPLITS) and p < best_penalty - 1e-12:
                        assign, best_penalty, improved = trial, p, True
            if not improved:
                break
        effective, gaps, alive = trim_and_evaluate(retained_ids, assign)
        retained_ids = alive

    clips: list[ShortClip] = []
    eligible_mask = np.zeros(len(candidates), dtype=bool)
    in_gap = np.zeros(len(candidates), dtype=bool)
    for gap_start, gap_end in gaps:
        in_gap |= (candidates >= gap_start) & (candidates < gap_end)
    in_clip = np.zeros(len(candidates), dtype=bool)
    safe = np.zeros(len(candidates), dtype=bool)
    for c in retained_ids:
        start, end = effective[c]
        mask = clip_eligible((start, end))
        clips.append(ShortClip(c, assign[c], nominal_bounds[c], (start, end), int(mask.sum())))
        eligible_mask |= mask
        in_clip |= (candidates >= start) & (candidates < end)
        safe |= (
            (candidates >= start)
            & (candidates < end)
            & context_eligible(candidates, start, end, context_ns)
        )
    clips.sort(key=lambda c: c.effective[0])

    # candidates outside every retained effective clip and outside all safety gaps
    # are dropped clips' moments; they are reported via `dropped`, not as a loss bucket
    losses = {
        "split_gaps": int(in_gap.sum()),
        "context_edge": int((in_clip & ~in_gap & ~safe).sum()),
        "unavailable": int((in_clip & ~in_gap & safe & ~available).sum()),
        "eligible": int((in_clip & ~in_gap & safe & available).sum()),
        "dropped_clips": int((~in_gap & ~in_clip).sum()),
    }
    return ShortClipPlan(
        recording=draft.recording,
        extent=draft.extent,
        clips=clips,
        dropped=dropped,
        gaps=gaps,
        outages=outages,
        outage_seconds=sum((b - a - 1) / NS_PER_S for a, b in outages),
        missing_lanes=draft.missing_lanes,
        candidate_ts=candidates,
        available=available,
        eligible=eligible_mask,
        losses=losses,
    )


def plan_short_clips(
    recording: str,
    lanes: Mapping[str, np.ndarray],
    config: ShortClipConfig,
) -> ShortClipPlan:
    """Draft + apply with no edits; convenience wrapper used by the notebook's S2 cell."""
    return apply_edits(draft_short_clips(recording, lanes, config), config, config.clip_overrides)


def _as_clip_config(config: ShortClipConfig):
    """Adapt ShortClipConfig to the shared sensor_availability signature (ClipConfig)."""
    from thesis.mmaud.clipping import ClipConfig

    return ClipConfig(
        split_fractions=config.split_fractions,
        min_gap_s=config.min_gap_s,
        context_s=config.context_s,
        rgb_max_age_ms=config.rgb_max_age_ms,
        audio_window_ms=config.audio_window_ms,
        min_audio_channels=config.min_audio_channels,
        audio_max_gap_s=config.audio_max_gap_s,
        lidar_max_age_ms=config.lidar_max_age_ms,
        min_lidar_sensors=config.min_lidar_sensors,
        gt_gap_factor=config.gt_gap_factor,
        gt_gap_min_s=config.gt_gap_min_s,
    )


def check_invariants(plan: ShortClipPlan, config: ShortClipConfig) -> list[str]:
    """Structural checks; returns violation messages (empty = ok). Effective clips are
    disjoint, unlike-split neighbors are separated by at least `gap_ns`, no clip
    overlaps a no-label outage interval, loss buckets partition all candidates, and the
    stored eligible mask matches the loss bucket and per-clip counts."""
    problems: list[str] = []
    ts = plan.candidate_ts
    items = sorted(((c.split, c.effective) for c in plan.clips), key=lambda x: x[1][0])
    for (split1, (_, b1)), (split2, (a2, _)) in itertools.pairwise(items):
        if a2 < b1:
            problems.append(f"clips overlap: {split1} ends {b1}, {split2} starts {a2}")
        if split1 != split2 and a2 - b1 < config.gap_ns:
            problems.append(
                f"unlike splits closer than gap_ns: {split1} ends {b1}, {split2} starts {a2}"
            )
    for split, (start, end) in items:
        for outage_start, outage_end in plan.outages:
            open_start, open_end = open_outage_interval((outage_start, outage_end))
            if start < open_end and end > open_start:
                problems.append(
                    f"clip {split}{(start, end)} overlaps no-label interval [{open_start}, {open_end})"
                )
    if sum(plan.losses.values()) != len(ts):
        problems.append(f"loss buckets sum to {sum(plan.losses.values())}, expected {len(ts)}")
    if int(plan.eligible.sum()) != plan.losses["eligible"]:
        problems.append("stored eligible mask differs from loss bucket")
    clip_sum = sum(c.n_eligible for c in plan.clips)
    if clip_sum != plan.losses["eligible"]:
        problems.append(f"clip eligible sum {clip_sum} != loss bucket {plan.losses['eligible']}")
    return problems
