"""Clip planning for MMAUD recordings: assign GT moments to train/val/test sections.

All math is integer nanoseconds on the derived indexes (`ts_ns`). Intervals are
half-open `[start_ns, end_ns)`. A *section* is one logical split-assignment region
of the timeline; it may contain several independent contiguous *clips*. Hard GT
outages are removed first, and every surviving fragment of a section stays as its
own clip of the same split (fragments with no eligible moments are dropped and
reported). No stitching across an outage: model context restarts at each clip edge.

A safety gap of width `max(min_gap_s, effective context)` is centered on each
boundary between sections of unlike splits only; same-split clips around an outage
get no buffer.

Two layouts: recordings whose base extent is at least `long_recording_s` get the
configured `split_sections` counts (default 3/2/2 in the order
train, val, test, train, test, val, train); shorter recordings use the 1/1/1
reference. Initial cuts sit at cumulative fractions of the sensor-eligible
candidate moments; a deterministic bounded recalibration pass then moves each
unlike-split cut along the surviving eligible moments to minimize the worst
per-split share error, keeping the best feasible solution (no split emptied,
eligible count within a ~1% budget of the nominal baseline). No optimizer, no
stitching.

The base extent is the intersection of RGB and relative Leica GT only. Audio and
LiDAR are optional lanes: they never truncate the recording extent, they only
decide per-moment availability, and short drops in them are tolerated through
configurable per-channel criteria.

Hard GT outages (steps between consecutive valid Leica moments exceeding
`max(gt_gap_min_s, gt_gap_factor * median positive step)`, default floor 2 s) are
never interpolated over: no clip may contain their no-label open interval
`(a, b)` = `[a + 1, b)` in integer ns. Shorter holes contain no fabricated labels
either (labels exist only at real GT stamps), but they may remain inside a clip.
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

NS_PER_S = 1_000_000_000
NS_PER_MS = 1_000_000

SPLITS = ("train", "val", "test")

# lanes expected in every recording index; absence is reported, never fatal
RGB_LANE = "rgb:/usb_cam/image_raw"
AUDIO_LANES = tuple(f"audio:/audio{i}/audio" for i in range(1, 5))
LIDAR_LANES = ("lidar:/livox_avia/lidar", "lidar:/livox_mid360/lidar")
GT_LANE = "gt:leica/relative"

# V1 recordings carry /leica/point/relative, V2/V3 carry /leica/pose/relative
RELATIVE_GT_TOPICS = ("/leica/point/relative", "/leica/pose/relative")

REFERENCE_SECTIONS: dict[str, int] = {"train": 1, "val": 1, "test": 1}
DISTRIBUTED_SECTIONS: dict[str, int] = {"train": 3, "val": 2, "test": 2}


@dataclass(frozen=True)
class ClipConfig:
    """Editable knobs for one clipping run; see module docstring for semantics."""

    split_fractions: Mapping[str, float] = field(
        default_factory=lambda: {"train": 0.70, "val": 0.15, "test": 0.15}
    )
    # section counts per split for recordings with base extent >= long_recording_s;
    # short recordings always use the 1/1/1 reference
    split_sections: Mapping[str, int] = field(default_factory=lambda: dict(DISTRIBUTED_SECTIONS))
    min_gap_s: float = 5.0
    context_s: float = 1.0  # preceding lookback every moment needs inside its clip
    long_recording_s: float = 300.0
    rgb_max_age_ms: int = 100  # required lane: past-only RGB frame within this age
    audio_window_ms: int = 1_000  # per audio topic: packets in [t - window, t]
    min_audio_channels: int = 4  # of 4 audio topics needing packets in the window; 0 disables
    audio_max_gap_s: float | None = 1.0  # max tolerated packet gap inside the window
    lidar_max_age_ms: int = 100  # past-only LiDAR cloud within this age
    min_lidar_sensors: int = 1  # of 2 LiDARs that must match; 0 disables
    gt_gap_factor: float = 3.0  # hard outage: step > factor * median positive step ...
    gt_gap_min_s: float = 2.0  # ... or longer than this many seconds, whichever is larger

    def validate(self) -> None:
        fractions = dict(self.split_fractions)
        if set(fractions) != set(SPLITS) or any(v <= 0 for v in fractions.values()):
            raise ValueError(f"split_fractions must be positive for exactly {SPLITS}")
        if abs(sum(fractions.values()) - 1.0) > 1e-9:
            raise ValueError("split_fractions must sum to 1")
        sections = dict(self.split_sections)
        if set(sections) != set(SPLITS) or any(
            not isinstance(v, int) or v < 1 for v in sections.values()
        ):
            raise ValueError(f"split_sections must be ints >= 1 for exactly {SPLITS}")
        if self.min_gap_s < 0 or self.context_s < 0 or self.long_recording_s <= 0:
            raise ValueError("gap, context and threshold durations must be nonnegative")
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
    def context_ns(self) -> int:
        return round(self.context_s * NS_PER_S)

    @property
    def effective_context_ns(self) -> int:
        """Longest lookback among the enabled input lanes. The clip context can never
        be shorter than what the matched inputs need to stay inside their clip."""
        lookbacks_ns = [self.context_ns, self.rgb_max_age_ms * NS_PER_MS]
        if self.min_audio_channels:
            lookbacks_ns.append(self.audio_window_ms * NS_PER_MS)
        if self.min_lidar_sensors:
            lookbacks_ns.append(self.lidar_max_age_ms * NS_PER_MS)
        return max(lookbacks_ns)

    @property
    def gap_ns(self) -> int:
        """Total width of the safety gap centered on each nominal cut between unlike splits."""
        return max(round(self.min_gap_s * NS_PER_S), self.effective_context_ns)


def build_section_order(sections: Mapping[str, int]) -> list[str]:
    """Round-robin train, val, test (val/test swapped on odd rounds), so 3/2/2
    yields train, val, test, train, test, val, train. Requested counts are preserved
    exactly: adjacent same-split sections stay separate entries (contiguous in time,
    but independent context units)."""
    remaining = {split: int(sections[split]) for split in SPLITS}
    order: list[str] = []
    round_index = 0
    while any(remaining.values()):
        for split in ("train", "val", "test") if round_index % 2 == 0 else ("train", "test", "val"):
            if remaining[split] > 0:
                order.append(split)
                remaining[split] -= 1
        round_index += 1
    return order


def nominal_section_bounds(
    extent_start: int,
    extent_end: int,
    candidates: np.ndarray,
    order: list[str],
    split_fractions: Mapping[str, float],
    split_sections: Mapping[str, int],
) -> list[tuple[str, int, int]]:
    """Half-open nominal [start_ns, end_ns) per section, cut at cumulative fractions
    of candidate moment counts; a candidate exactly on a cut belongs to the later
    section (half-open)."""
    n = len(candidates)
    if n == 0:
        raise ValueError("no candidate moments in the extent")
    bounds: list[tuple[str, int, int]] = []
    cum = 0.0
    start = extent_start
    for i, split in enumerate(order):
        cum += n * split_fractions[split] / split_sections[split]
        if i == len(order) - 1:
            end = extent_end
        else:
            cut_index = min(int(cum), n - 1)
            end = int(candidates[cut_index])
        bounds.append((split, start, end))
        start = end
    return bounds


def apply_split_gaps(
    bounds: list[tuple[str, int, int]], gap_ns: int
) -> tuple[list[tuple[str, int, int]], list[tuple[int, int]]]:
    """Remove a safety gap of width `gap_ns` centered on each boundary between unlike
    splits. Same-split neighbors stay contiguous. Returns (clips, gaps); a clip with
    start >= end is empty and kept for reporting."""
    clips: list[tuple[str, int, int]] = []
    gaps: list[tuple[int, int]] = []
    half = gap_ns // 2
    for i, (split, start, end) in enumerate(bounds):
        if i > 0 and bounds[i - 1][0] != split:
            cut = start
            gap_start = cut - half
            gap_end = gap_start + gap_ns
            gaps.append((gap_start, gap_end))
            start = gap_end
            end = max(end, start)  # a section narrower than the gap comes out empty
        if i < len(bounds) - 1 and bounds[i + 1][0] != split:
            end = max(start, end - half)
        clips.append((split, start, end))
    return clips, gaps


def gt_outages(
    candidates: np.ndarray, gap_factor: float, gap_min_s: float
) -> list[tuple[int, int]]:
    """All hard GT outages as label-bounded (a, b) pairs between consecutive valid
    Leica moments, independent of any split gap: a physical dropout overlapping a
    buffer is still a dropout. The no-label open interval is (a, b) = [a + 1, b)."""
    if len(candidates) < 2:
        return []
    steps_s = np.diff(candidates) / NS_PER_S
    positive = steps_s[steps_s > 0]
    median_step_s = float(np.median(positive)) if len(positive) else 0.0
    threshold_s = max(gap_min_s, gap_factor * median_step_s)
    return [
        (int(candidates[k]), int(candidates[k + 1])) for k in np.nonzero(steps_s > threshold_s)[0]
    ]


def open_outage_interval(outage: tuple[int, int]) -> tuple[int, int]:
    """The integer-ns no-label interval of a label-bounded outage (a, b): [a + 1, b).
    Endpoint `a` is a real label and is preserved; `b` is the next real label."""
    a, b = outage
    return a + 1, b


def subtract_intervals(
    start: int, end: int, open_intervals: list[tuple[int, int]]
) -> list[tuple[int, int]]:
    """Contiguous fragments of [start, end) after removing the given open intervals.
    The label point at lo - 1 stays in the left fragment, so the left fragment is
    [.., lo) and the right one starts at hi."""
    cuts = {start, end}
    for lo, hi in open_intervals:
        a, b = max(start, lo), min(end, hi)
        if a < b:
            cuts.add(a)
            cuts.add(b)
    ordered = sorted(cuts)
    frags = [
        (ordered[i], ordered[i + 1]) for i in range(len(ordered) - 1) if ordered[i + 1] > ordered[i]
    ]
    # drop fragments that lie entirely inside a removed open interval (they carry no
    # real label); the preserved label point at lo - 1 stays in the left fragment
    return [(a, b) for a, b in frags if not any(a >= lo and b <= hi for lo, hi in open_intervals)]


def context_eligible(candidates: np.ndarray, start: int, end: int, context_ns: int) -> np.ndarray:
    """A moment is context-safe inside [start, end) when the moment and its whole
    preceding context window [t - context_ns, t] stay in the clip (half-open)."""
    return (candidates >= start) & (candidates < end) & (candidates - context_ns >= start)


def _past_within(candidates: np.ndarray, stamps: np.ndarray, max_age_ns: int) -> np.ndarray:
    """Past-only match: the latest stamp at or before each candidate, within max_age."""
    if len(stamps) == 0:
        return np.zeros(len(candidates), dtype=bool)
    idx = np.searchsorted(stamps, candidates, side="right") - 1
    valid = idx >= 0
    ages = np.full(len(candidates), np.iinfo(np.int64).max, dtype=np.int64)
    ages[valid] = candidates[valid] - stamps[idx[valid]]
    return ages <= max_age_ns


def _audio_channel_ok(
    candidates: np.ndarray, packets: np.ndarray, window_ns: int, max_gap_ns: int | None
) -> np.ndarray:
    """One audio topic passes at a moment when it has a packet in [t - window, t]
    and every gap inside that window (packet-to-packet and to both edges) is at
    most max_gap_ns."""
    if len(packets) == 0:
        return np.zeros(len(candidates), dtype=bool)
    lo = np.searchsorted(packets, candidates - window_ns, side="left")
    hi = np.searchsorted(packets, candidates, side="right")
    has = hi > lo
    if max_gap_ns is None:
        return has
    ok = has.copy()
    for j in np.nonzero(has)[0]:
        seg = packets[lo[j] : hi[j]]
        worst = max(
            int(np.diff(seg).max(initial=0)),
            int(candidates[j] - seg[-1]),
            int(seg[0] - (candidates[j] - window_ns)),
        )
        ok[j] = worst <= max_gap_ns
    return ok


def sensor_availability(
    candidates: np.ndarray, lanes: Mapping[str, np.ndarray], config: ClipConfig
) -> dict[str, np.ndarray]:
    """Per-lane availability masks over all candidates, independent of any clip:
    rgb (required), audio (min_audio_channels of 4 topics with short drops
    tolerated up to audio_max_gap_s inside the window), lidar (min_lidar_sensors of
    2, past-only within lidar_max_age_ms). A zero requirement disables the lane."""
    rgb = _past_within(
        candidates, lanes.get(RGB_LANE, np.empty(0, np.int64)), config.rgb_max_age_ms * NS_PER_MS
    )
    window_ns = config.audio_window_ms * NS_PER_MS
    max_gap_ns = (
        None if config.audio_max_gap_s is None else round(config.audio_max_gap_s * NS_PER_S)
    )
    channel_ok = [
        _audio_channel_ok(candidates, lanes.get(lane, np.empty(0, np.int64)), window_ns, max_gap_ns)
        for lane in AUDIO_LANES
    ]
    if config.min_audio_channels == 0:  # disabled: lane not required at all
        audio = np.ones(len(candidates), dtype=bool)
    else:
        audio = np.sum(channel_ok, axis=0) >= config.min_audio_channels
    lidar_hits = [
        _past_within(
            candidates, lanes.get(lane, np.empty(0, np.int64)), config.lidar_max_age_ms * NS_PER_MS
        )
        for lane in LIDAR_LANES
    ]
    if config.min_lidar_sensors == 0:  # disabled: lane not required at all
        lidar = np.ones(len(candidates), dtype=bool)
    else:
        lidar = np.sum(lidar_hits, axis=0) >= config.min_lidar_sensors
    return {"rgb": rgb, "audio": audio, "lidar": lidar, "all": rgb & audio & lidar}


def finite_unique_gt(
    ts_ns: np.ndarray, xyz: np.ndarray | None = None
) -> tuple[np.ndarray, int, int]:
    """Candidate moments: unique ts_ns of rows with finite xyz (all finite when xyz
    is None). Returns (sorted unique ts_ns, non-finite row count, duplicate count)."""
    ts_ns = np.asarray(ts_ns, dtype=np.int64)
    if xyz is not None:
        finite = np.isfinite(xyz).all(axis=1)
        non_finite = int((~finite).sum())
        ts_ns = ts_ns[finite]
    else:
        non_finite = 0
    unique = np.unique(ts_ns)
    duplicates = int(len(ts_ns) - len(unique))
    return unique, non_finite, duplicates


@dataclass
class SectionPlan:
    split: str
    index: int
    nominal: tuple[int, int]
    clips: list[tuple[int, int]]  # kept contiguous clips; context restarts at each edge
    trimmed: list[tuple[int, int, int]]  # dropped fragments (start, end, eligible moments)
    n_candidates: int  # valid GT moments inside the section's fragments
    n_available: int  # sensor-available moments inside the fragments
    n_eligible: int  # available and context-safe moments inside the kept clips


@dataclass
class RecordingPlan:
    extent: tuple[int, int]
    layout: str
    sections: list[SectionPlan]
    gaps: list[tuple[int, int]]
    outages: list[tuple[int, int]]  # label-bounded (a, b); no-label interval is [a + 1, b)
    missing_lanes: list[str]
    candidate_ts: np.ndarray  # all valid GT moments inside the extent
    available: np.ndarray  # sensor-availability mask over candidate_ts
    losses: dict[str, int]  # mutually exclusive: split_gaps, context_edge, unavailable, eligible

    def clip_items(self) -> list[tuple[SectionPlan, tuple[int, int]]]:
        """All kept (section, clip) pairs in section order."""
        return [(section, clip) for section in self.sections for clip in section.clips]

    def realized_shares(self) -> dict[str, float]:
        """Eligible-moment share per split after all removals (0.0 when none)."""
        return _shares(self.sections)


def _shares(sections: list[SectionPlan]) -> dict[str, float]:
    counts = {split: 0 for split in SPLITS}
    for section in sections:
        counts[section.split] += section.n_eligible
    total = sum(counts.values())
    return {split: (count / total if total else 0.0) for split, count in counts.items()}


def _ratio_penalty(shares: dict[str, float], fractions: Mapping[str, float]) -> float:
    """Worst absolute deviation of realized eligible shares from target fractions."""
    return max(abs(shares[split] - fractions[split]) for split in SPLITS)


def _evaluate_bounds(
    bounds: list[tuple[str, int, int]],
    candidates: np.ndarray,
    available: np.ndarray,
    outages: list[tuple[int, int]],
    gap_ns: int,
    context_ns: int,
) -> tuple[list[SectionPlan], list[tuple[int, int]], dict[str, int], np.ndarray]:
    """Sections, safety gaps, mutually exclusive loss buckets and the eligible mask
    for one bound set. Hard outages are removed first; each surviving fragment of a
    section becomes its own clip when it holds at least one eligible moment."""
    clips_bounds, gaps = apply_split_gaps(bounds, gap_ns)
    open_intervals = [open_outage_interval(outage) for outage in outages]

    in_gap = np.zeros(len(candidates), dtype=bool)
    for gap_start, gap_end in gaps:
        in_gap |= (candidates >= gap_start) & (candidates < gap_end)
    # the no-label open interval [a + 1, b) contains no real label, so no candidate
    # can fall inside it; outages are reported as duration via plan.outages, not as a
    # moment bucket

    sections: list[SectionPlan] = []
    in_frag = np.zeros(len(candidates), dtype=bool)
    frag_safe = np.zeros(len(candidates), dtype=bool)
    eligible_mask = np.zeros(len(candidates), dtype=bool)
    for index, ((split, nominal_start, nominal_end), (_, clip_start, clip_end)) in enumerate(
        zip(bounds, clips_bounds, strict=True)
    ):
        fragments = subtract_intervals(clip_start, clip_end, open_intervals)
        kept: list[tuple[int, int]] = []
        trimmed: list[tuple[int, int, int]] = []
        n_cand = n_avail = n_elig = 0
        for frag_start, frag_end in fragments:
            in_f = (candidates >= frag_start) & (candidates < frag_end)
            safe = context_eligible(candidates, frag_start, frag_end, context_ns)
            elig = in_f & safe & available
            in_frag |= in_f
            frag_safe |= in_f & safe
            n_cand += int(in_f.sum())
            n_avail += int((in_f & available).sum())
            n_elig += int(elig.sum())
            if elig.any():
                kept.append((frag_start, frag_end))
                eligible_mask |= elig
            else:
                trimmed.append((frag_start, frag_end, 0))
        sections.append(
            SectionPlan(
                split, index, (nominal_start, nominal_end), kept, trimmed, n_cand, n_avail, n_elig
            )
        )

    losses = {
        "split_gaps": int(in_gap.sum()),
        "context_edge": int((in_frag & ~in_gap & ~frag_safe).sum()),
        "unavailable": int((in_frag & ~in_gap & frag_safe & ~available).sum()),
        "eligible": int((in_frag & ~in_gap & frag_safe & available).sum()),
    }
    return sections, gaps, losses, eligible_mask


def _recalibrate(
    bounds: list[tuple[str, int, int]],
    order: list[str],
    config: ClipConfig,
    candidates: np.ndarray,
    available: np.ndarray,
    outages: list[tuple[int, int]],
    sections_cfg: Mapping[str, int],
    context_ns: int,
    baseline_eligible: int,
    eligible_mask: np.ndarray,
) -> tuple[list[tuple[str, int, int]], list[SectionPlan], list[tuple[int, int]], dict[str, int]]:
    """Deterministic bounded recalibration towards the target split fractions.

    Unlike-split cuts are tracked as ranks into the surviving eligible moments. Each
    pass moves every unlike-split cut by the difference between cumulative target and
    cumulative realized eligible moments, rebuilds the bounds monotonically (clamped
    against fixed same-split boundaries), and evaluates. A rejected step is retried
    at half size; the best feasible solution wins: no split emptied, eligible count
    within the loss budget of the nominal baseline, worst per-split share error
    minimized. Safety gaps, clip contiguity and section counts are untouched."""
    best_bounds = bounds
    best_sections, best_gaps, best_losses, _ = _evaluate_bounds(
        bounds, candidates, available, outages, config.gap_ns, context_ns
    )
    best_penalty = _ratio_penalty(_shares(best_sections), config.split_fractions)
    # small bounded loss budget: at most ~1% of uncalibrated eligible moments, so
    # minor timestamp-rounding losses don't block every ratio-improving move
    loss_budget = max(1, baseline_eligible // 100)
    survivors = candidates[eligible_mask]
    n_surv = len(survivors)
    if n_surv < 2:
        return best_bounds, best_sections, best_gaps, best_losses
    cut_positions = [i for i in range(len(order) - 1) if order[i] != order[i + 1]]
    cut_ranks = [
        min(int(np.searchsorted(survivors, bounds[i][2], side="left")), n_surv - 1)
        for i in cut_positions
    ]
    fixed_positions = [i for i in range(len(order) - 1) if order[i] == order[i + 1]]

    def bounds_from_ranks(ranks: list[int]) -> list[tuple[str, int, int]]:
        cuts = [int(survivors[r]) for r in ranks]
        out: list[tuple[str, int, int]] = []
        start = bounds[0][1]
        prev_cut = start
        k = 0
        for i, split in enumerate(order):
            if i == len(order) - 1:
                end = bounds[-1][2]
            else:
                end = cuts[k] if i in cut_positions else bounds[i][2]
                if i in cut_positions:
                    end = max(end, prev_cut)
                    prev_cut = end
                    k += 1
            out.append((split, start, end))
            start = end
        return out

    def feasible(
        ranks: list[int],
    ) -> tuple[list[SectionPlan], list[tuple[int, int]], dict[str, int], float] | None:
        new_bounds = bounds_from_ranks(ranks)
        adj_sections, adj_gaps, adj_losses, _ = _evaluate_bounds(
            new_bounds, candidates, available, outages, config.gap_ns, context_ns
        )
        alive = all(
            any(s.split == split and s.n_eligible > 0 for s in adj_sections) for split in SPLITS
        )
        penalty = _ratio_penalty(_shares(adj_sections), config.split_fractions)
        if not alive or adj_losses["eligible"] < baseline_eligible - loss_budget:
            return None
        return adj_sections, adj_gaps, adj_losses, penalty

    sections = best_sections
    for _ in range(5):
        total = sum(s.n_eligible for s in sections)
        if not total:
            break
        new_ranks = list(cut_ranks)
        for k, i in enumerate(cut_positions):
            cum_have = sum(s.n_eligible for s in sections[: i + 1])
            cum_target = sum(
                config.split_fractions[order[j]] / sections_cfg[order[j]] * total
                for j in range(i + 1)
            )
            delta = round(cum_target - cum_have)
            new_ranks[k] = min(max(cut_ranks[k] + delta, 0), n_surv - 1)
        # clamp monotone crossings against fixed same-split boundaries
        for i in fixed_positions:
            left = max((k for k, p in enumerate(cut_positions) if p < i), default=None)
            right = min((k for k, p in enumerate(cut_positions) if p > i), default=None)
            fixed_cut = bounds[i][2]
            if left is not None:
                new_ranks[left] = min(
                    new_ranks[left], int(np.searchsorted(survivors, fixed_cut, side="left")) - 1
                )
            if right is not None:
                new_ranks[right] = max(
                    new_ranks[right], int(np.searchsorted(survivors, fixed_cut, side="left"))
                )
        new_ranks = [min(max(r, 0), n_surv - 1) for r in new_ranks]
        if new_ranks == cut_ranks:
            break
        result = feasible(new_ranks)
        if result is None:
            # try a halved step instead of bailing outright
            half = [(cut_ranks[k] + r) // 2 for k, r in enumerate(new_ranks)]
            if half == cut_ranks:
                break
            result = feasible(half)
            if result is None:
                break
            new_ranks = half
        adj_sections, adj_gaps, adj_losses, penalty = result
        cut_ranks = new_ranks
        bounds = bounds_from_ranks(new_ranks)
        sections, gaps, losses = adj_sections, adj_gaps, adj_losses
        if penalty < best_penalty - 1e-12:
            best_bounds, best_sections, best_gaps, best_losses = bounds, sections, gaps, losses
            best_penalty = penalty
    return best_bounds, best_sections, best_gaps, best_losses


def plan_recording(
    recording: str,
    lanes: Mapping[str, np.ndarray],
    config: ClipConfig,
) -> RecordingPlan:
    """Plan one recording. `lanes` maps lane names (see RGB_LANE/AUDIO_LANES/
    LIDAR_LANES/GT_LANE) to sorted unique int64 ts_ns arrays; the GT lane carries all
    valid Leica moments. The base extent is the RGB ∩ GT intersection and never the
    shorter optional lanes. Initial cuts rank sensor-eligible moments; a bounded
    recalibration pass then moves unlike-split cuts towards the target shares on the
    surviving eligible moments."""
    config.validate()
    gt_ts = np.asarray(lanes[GT_LANE], dtype=np.int64)
    rgb_ts = np.asarray(lanes.get(RGB_LANE, np.empty(0, np.int64)), dtype=np.int64)
    if len(gt_ts) == 0 or len(rgb_ts) == 0:
        raise ValueError(f"{recording}: need both relative GT and RGB lanes for the base extent")
    extent = (max(int(gt_ts[0]), int(rgb_ts[0])), min(int(gt_ts[-1]), int(rgb_ts[-1])))
    if extent[0] >= extent[1]:
        raise ValueError(f"{recording}: empty base extent {extent}")
    candidates = gt_ts[(gt_ts >= extent[0]) & (gt_ts < extent[1])]
    available = sensor_availability(candidates, lanes, config)["all"]
    rank = candidates[available]
    if len(rank) == 0:
        raise ValueError(f"{recording}: no sensor-available GT moment in the base extent")
    layout = (
        "distributed"
        if (extent[1] - extent[0]) / NS_PER_S >= config.long_recording_s
        else "reference"
    )
    sections_cfg = (
        dict(config.split_sections) if layout == "distributed" else dict(REFERENCE_SECTIONS)
    )
    order = build_section_order(sections_cfg)
    outages = gt_outages(candidates, config.gt_gap_factor, config.gt_gap_min_s)
    context_ns = config.effective_context_ns

    bounds = nominal_section_bounds(
        extent[0], extent[1], rank, order, config.split_fractions, sections_cfg
    )
    sections, gaps, losses, eligible_mask = _evaluate_bounds(
        bounds, candidates, available, outages, config.gap_ns, context_ns
    )
    baseline_eligible = losses["eligible"]

    bounds, sections, gaps, losses = _recalibrate(
        bounds,
        order,
        config,
        candidates,
        available,
        outages,
        sections_cfg,
        context_ns,
        baseline_eligible,
        eligible_mask,
    )

    expected = [GT_LANE, RGB_LANE, *AUDIO_LANES, *LIDAR_LANES]
    missing = [lane for lane in expected if lane not in lanes or len(lanes[lane]) == 0]
    return RecordingPlan(
        extent=extent,
        layout=layout,
        sections=sections,
        gaps=gaps,
        outages=outages,
        missing_lanes=missing,
        candidate_ts=candidates,
        available=available,
        losses=losses,
    )


def check_invariants(plan: RecordingPlan, config: ClipConfig) -> list[str]:
    """Structural checks on a plan; returns a list of violation messages (empty = ok).

    Clips are pairwise disjoint, clips of unlike splits are separated by at least
    `gap_ns`, no clip overlaps a no-label outage interval [a + 1, b), the loss
    buckets partition all candidates, and each eligible moment belongs to exactly
    one clip."""
    problems: list[str] = []
    ts = plan.candidate_ts
    items = sorted(
        ((section.split, clip) for section, clip in plan.clip_items()),
        key=lambda item: item[1][0],
    )
    for (split1, (_, b1)), (split2, (a2, _)) in itertools.pairwise(items):
        if a2 < b1:
            problems.append(f"clips overlap: {split1}{(_, b1)} vs {split2}{(a2, _)}")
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
    eligible_total = np.zeros(len(ts), dtype=bool)
    for _section, (start, end) in plan.clip_items():
        mask = (
            (ts >= start)
            & (ts < end)
            & context_eligible(ts, start, end, config.effective_context_ns)
            & plan.available
        )
        if (mask & eligible_total).any():
            problems.append("an eligible moment belongs to two clips")
        eligible_total |= mask
    recomputed = int(eligible_total.sum())
    section_sum = sum(section.n_eligible for section in plan.sections)
    if recomputed != plan.losses["eligible"] or section_sum != plan.losses["eligible"]:
        problems.append(
            f"eligible mismatch: recomputed={recomputed}, sections={section_sum}, "
            f"loss bucket={plan.losses['eligible']}"
        )
    return problems
