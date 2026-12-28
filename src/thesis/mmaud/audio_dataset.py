"""Fixed-length four-topic audio windows for frozen MMAUD clip anchors.

Exactly matching packet spans, common frame endpoints, and the 50 ms packet-gap
and packet-age limits are provisional V1 bag-availability checks, not capture
synchronization claims. Online windows are causal. Centered windows are offline
and noncausal: their midpoint is the same bag-time endpoint proxy, so
``packet_age_ns`` describes midpoint lag rather than capture synchronization.
Use the left WAV channel: the derived audio notebook verifies duplicate stereo
channels for V1.
"""

import hashlib
import json
import sqlite3
import wave
from contextlib import closing
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np
from torch.utils.data import Dataset

from thesis.mmaud.clip_paths import default_clip_index
from thesis.mmaud.clipping import SPLITS
from thesis.mmaud.index import AUDIO_ATTACHMENT_POLICY, AUDIO_TOPICS
from thesis.mmaud.index_clips import CROSS_SPLIT_POLICY
from thesis.paths import MMAUD_AUDIO_DATA_DIR, join

SAMPLE_RATE = 48_000
WINDOW_FRAMES = SAMPLE_RATE
MAX_PACKET_GAP_NS = 50_000_000
MAX_PACKET_AGE_NS = 50_000_000
# Measured FDTI-minus-shared-start offsets, in WAV frames per microphone.
FDTI_OFFSETS = {
    "Mavic2": (0, 0, -331, -331),
    "Mavic3": (0, -328, -379, -431),
    "Pham4": (0, -96, -333, -333),
    "Avata": (0, -191, -391, -391),
    "M300": (0, -96, -290, -290),
}
_REBUILD_INSTRUCTIONS = (
    "rebuild the matching index with `uv run python scripts/mmaud/sqlite_index.py --replace`; "
    "pass `--db` and `--clip-manifest` for a custom index"
)


@dataclass(frozen=True)
class _Packet:
    stamp_ns: int
    path: Path
    offset: int
    count: int


@dataclass(frozen=True)
class _PacketIndex:
    by_end: dict[int, _Packet]
    min_offset: int
    by_start: dict[int, list[_Packet]]


@dataclass(frozen=True)
class _Window:
    path: Path
    start: int


@dataclass(frozen=True)
class _Sample:
    sequence: str
    gt_ns: int
    clip_id: str
    xyz_m: np.ndarray
    windows: tuple[_Window, ...]
    packet_age_ns: np.ndarray


def _validate_wav(wav: wave.Wave_read, path: Path) -> None:
    if (
        wav.getframerate() != SAMPLE_RATE
        or wav.getnchannels() != 2
        or wav.getsampwidth() != 2
        or wav.getcomptype() != "NONE"
    ):
        raise ValueError(f"{path}: expected 48 kHz stereo 16-bit PCM WAV")


def _read_packet_index(folder: Path, topic: str, rows: list[tuple]) -> _PacketIndex:
    packets = []
    packet_paths = {}
    for stamp, source, offset, count in rows:
        if source not in packet_paths:
            packet_paths[source] = join(folder, source)
        packets.append(_Packet(stamp, packet_paths[source], offset, count))
    lengths = {}
    by_end = {}
    by_start = {}
    for packet in packets:
        if packet.path not in lengths:
            with wave.open(str(packet.path), "rb") as wav:
                _validate_wav(wav, packet.path)
                lengths[packet.path] = wav.getnframes()
        if (
            type(packet.stamp_ns) is not int
            or type(packet.offset) is not int
            or type(packet.count) is not int
            or packet.offset < 0
            or packet.count <= 0
            or packet.offset + packet.count > lengths[packet.path]
        ):
            raise ValueError(f"{packet.path}: invalid packet timestamp or WAV span")
        frame_end = packet.offset + packet.count
        if frame_end in by_end:
            raise ValueError(
                f"{folder.name} {topic}: ambiguous duplicate span key at frame {frame_end}"
            )
        by_end[frame_end] = packet
        by_start.setdefault(packet.offset, []).append(packet)
    min_offset = min((packet.offset for packet in packets), default=0)
    return _PacketIndex(by_end, min_offset, by_start)


def _attached_endpoints(
    rows: list[tuple],
    indexes: tuple[_PacketIndex, ...],
    folder: Path,
    sequence: str,
    gt_ns: int,
) -> list[_Packet]:
    if not rows:
        return []
    topics = [row[0] for row in rows]
    if len(set(topics)) != len(topics):
        raise ValueError(f"{sequence} {gt_ns}: duplicate audio attachment topic")
    if len(rows) != len(AUDIO_TOPICS):
        raise ValueError(f"{sequence} {gt_ns}: expected four audio attachments, found {len(rows)}")
    by_topic = {row[0]: row for row in rows}
    if set(by_topic) != set(AUDIO_TOPICS):
        raise ValueError(f"{sequence} {gt_ns}: audio attachment topics do not match the four lanes")

    endpoints = []
    spans = set()
    for topic, index in zip(AUDIO_TOPICS, indexes, strict=True):
        _, observation_id, stamp, source, offset, count = by_topic[topic]
        if (
            type(observation_id) is not int
            or type(stamp) is not int
            or not isinstance(source, str)
            or type(offset) is not int
            or type(count) is not int
        ):
            raise ValueError(
                f"{sequence} {gt_ns} {topic}: malformed audio attachment {observation_id!r}"
            )
        packet = _Packet(stamp, join(folder, source), offset, count)
        if index.by_end.get(offset + count) != packet:
            raise ValueError(
                f"{sequence} {gt_ns} {topic}: attachment observation {observation_id} "
                "does not match the indexed span"
            )
        endpoints.append(packet)
        spans.add((offset, count))
    if len(spans) != 1:
        raise ValueError(f"{sequence} {gt_ns}: unequal audio attachment spans")
    if any(packet.stamp_ns > gt_ns for packet in endpoints):
        raise ValueError(f"{sequence} {gt_ns}: future audio endpoint")
    return endpoints


def _find_window(
    index: _PacketIndex,
    endpoint: _Packet,
    gt_ns: int,
    clip_start_ns: int,
    clip_end_ns: int,
    *,
    centered: bool = False,
) -> tuple[_Window, int] | str:
    midpoint = endpoint.offset + endpoint.count
    start = midpoint - (WINDOW_FRAMES // 2 if centered else WINDOW_FRAMES)
    if start < 0:
        return "short"

    used = [endpoint]
    current = endpoint
    while current.offset > start:
        previous = index.by_end.get(current.offset)
        if previous is None:
            return "short" if current.offset == index.min_offset else "discontinuous"
        if previous.path != current.path:
            return "discontinuous"
        used.append(previous)
        current = previous

    if centered:
        current = endpoint
        while current.offset + current.count < start + WINDOW_FRAMES:
            following = index.by_start.get(current.offset + current.count)
            if not following or len(following) != 1 or following[0].path != endpoint.path:
                return "discontinuous"
            current = following[0]
            used.append(current)
    elif any(packet.stamp_ns > gt_ns for packet in used):
        return "future_packet"
    if not clip_start_ns <= gt_ns < clip_end_ns or any(
        not clip_start_ns <= packet.stamp_ns < clip_end_ns for packet in used
    ):
        return "cross_clip"
    age_ns = gt_ns - endpoint.stamp_ns
    if age_ns > MAX_PACKET_AGE_NS:
        return "stale"
    by_arrival = sorted(used, key=lambda packet: packet.stamp_ns)
    if any(
        later.stamp_ns - earlier.stamp_ns > MAX_PACKET_GAP_NS
        for earlier, later in pairwise(by_arrival)
    ):
        return "packet_gap"
    return _Window(endpoint.path, start), age_ns


def _evaluate_windows(
    mode: str,
    indexes: tuple[_PacketIndex, ...],
    endpoints: list[_Packet],
    gt_ns: int,
    clip_start_ns: int,
    clip_end_ns: int,
) -> tuple[list[_Window], list[int], str | None]:
    if not endpoints:
        return [], [], "missing_common"
    windows = []
    ages = []
    for index, packet in zip(indexes, endpoints, strict=True):
        result = _find_window(
            index, packet, gt_ns, clip_start_ns, clip_end_ns, centered=mode == "centered"
        )
        if isinstance(result, str):
            return [], [], result
        window, age_ns = result
        windows.append(window)
        ages.append(age_ns)
    return windows, ages, None


class MMAUDAudioDataset(Dataset):
    """Read indexed WAV spans without retaining SQLite or WAV handles.

    ``online`` retains the causal V1 window. ``centered`` reads an offline,
    noncausal window around the same endpoint proxy; its midpoint lag is reported
    in ``packet_age_ns``. ``matched_windows`` intersects both modes' valid anchors.
    """

    def __init__(
        self,
        split: str,
        *,
        data_root: Path | str = MMAUD_AUDIO_DATA_DIR,
        index_path: Path | str | None = None,
        window_mode: str = "online",
        matched_windows: bool = False,
        use_fdti_offsets: bool = False,
    ) -> None:
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
        if window_mode not in {"online", "centered"}:
            raise ValueError("window_mode must be 'online' or 'centered'")
        self.split = split
        self.data_root = Path(data_root)
        self.window_mode = window_mode
        self.matched_windows = matched_windows
        self.use_fdti_offsets = use_fdti_offsets
        if use_fdti_offsets and window_mode != "online":
            raise ValueError("use_fdti_offsets requires window_mode='online'")
        self.rejections: dict[str, dict[str, int]] = {}
        self._samples: list[_Sample] = []

        database = (
            Path(index_path) if index_path is not None else default_clip_index(self.data_root)
        )
        if not database.is_file():
            raise FileNotFoundError(database)
        with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
            self.meta = dict(conn.execute("SELECT key, value FROM build_meta"))
            if "diagnostic_identity" in self.meta:
                raise ValueError(f"{database}: diagnostic audio indexes are unsupported")
            boundary_policy = self.meta.get("clip_boundary_policy", "clip")
            if boundary_policy not in {"clip", CROSS_SPLIT_POLICY}:
                raise ValueError(f"unknown clip_boundary_policy {boundary_policy!r}")
            policy = self.meta.get("audio_attachment_policy")
            if policy != AUDIO_ATTACHMENT_POLICY:
                raise ValueError(
                    f"audio_attachment_policy must be {AUDIO_ATTACHMENT_POLICY!r}, "
                    f"got {policy!r}; {_REBUILD_INSTRUCTIONS}"
                )
            anchor_rows = conn.execute(
                """SELECT clip_labels.sequence, clip_labels.gt_ns, clip_labels.clip_id,
                          labels.x, labels.y, labels.z, clips.start_ns, clips.end_ns,
                          attachments.topic, attachments.observation_id,
                          observations.ts_ns, observations.source_path,
                          observations.sample_offset, observations.sample_count
                   FROM clip_labels
                   JOIN clips ON clips.sequence = clip_labels.sequence
                             AND clips.clip_id = clip_labels.clip_id
                   JOIN labels ON labels.sequence = clip_labels.sequence
                              AND labels.ts_ns = clip_labels.gt_ns
                   LEFT JOIN attachments ON attachments.sequence = clip_labels.sequence
                                        AND attachments.gt_ns = clip_labels.gt_ns
                                        AND attachments.topic IN (?, ?, ?, ?)
                   LEFT JOIN observations ON observations.sequence = attachments.sequence
                                         AND observations.topic = attachments.topic
                                         AND observations.observation_id =
                                             attachments.observation_id
                   WHERE clips.split = ?
                   ORDER BY clip_labels.sequence, clip_labels.gt_ns,
                            attachments.topic, attachments.observation_id""",
                (*AUDIO_TOPICS, split),
            )
            anchors = []
            attachment_rows = {}
            for row in anchor_rows:
                key = (row[0], row[1])
                if key not in attachment_rows:
                    anchors.append(row[:8])
                    attachment_rows[key] = []
                if row[8] is not None:
                    attachment_rows[key].append(row[8:])
            packet_indexes = {}
            for sequence in sorted({row[0] for row in anchors}):
                folder = self.data_root / "derived" / sequence
                for topic in AUDIO_TOPICS:
                    rows = conn.execute(
                        # Frame-span lookup does not depend on database row order.
                        """SELECT ts_ns, source_path, sample_offset, sample_count
                           FROM observations
                           WHERE sequence = ? AND topic = ?""",
                        (sequence, topic),
                    ).fetchall()
                    packet_indexes[sequence, topic] = _read_packet_index(folder, topic, rows)

        cross_split = boundary_policy == CROSS_SPLIT_POLICY
        if window_mode == "online":
            clip_policy = (
                "contributing packets may cross clip and split boundaries"
                if cross_split
                else "contributing packets stay inside the clip"
            )
            window_policy = (
                f"last {WINDOW_FRAMES} contiguous frames ending at the "
                f"{AUDIO_ATTACHMENT_POLICY} attachment with exactly matching spans and all "
                f"four bag timestamps at or before gt_ns; {clip_policy}; provisional "
                f"{MAX_PACKET_GAP_NS // 1_000_000} ms gap and "
                f"{MAX_PACKET_AGE_NS // 1_000_000} ms age limits for the V1 "
                "bag-availability baseline; equal frame endpoints do not claim "
                "capture synchronization"
            )
        else:
            half_frames = WINDOW_FRAMES // 2
            clip_policy = (
                "contributing packets stay in one WAV path and recording but may cross clip "
                "and split boundaries"
                if cross_split
                else "contributing packets stay in one WAV path and the same clip without "
                "split or recording crossing"
            )
            window_policy = (
                f"offline/noncausal centered {WINDOW_FRAMES} frame window with {half_frames} "
                "frames on each side of the existing latest shared complete packet frame "
                "endpoint at or before gt_ns; the endpoint is a bag-time midpoint proxy, not "
                "capture synchronization; packet_age_ns is gt_ns minus each endpoint bag "
                "timestamp at that midpoint (midpoint lag); future WAV spans may be read; "
                f"frame and clip intervals are half-open, {clip_policy}; provisional "
                f"{MAX_PACKET_GAP_NS // 1_000_000} ms gap and "
                f"{MAX_PACKET_AGE_NS // 1_000_000} ms age limits apply"
            )
        self.meta.update(
            {
                "audio_window_frames": str(WINDOW_FRAMES),
                "audio_max_packet_gap_ns": str(MAX_PACKET_GAP_NS),
                "audio_max_packet_age_ns": str(MAX_PACKET_AGE_NS),
                "audio_window_mode": window_mode,
                "audio_window_policy": window_policy,
                "use_fdti_offsets": str(use_fdti_offsets).lower(),
                "fdti_offsets_frames": json.dumps(FDTI_OFFSETS, sort_keys=True),
            }
        )

        for sequence, gt_ns, clip_id, x, y, z, clip_start_ns, clip_end_ns in anchors:
            indexes = tuple(packet_indexes[sequence, topic] for topic in AUDIO_TOPICS)
            endpoints = _attached_endpoints(
                attachment_rows[sequence, gt_ns],
                indexes,
                self.data_root / "derived" / sequence,
                sequence,
                gt_ns,
            )

            modes = ("online", "centered") if matched_windows else (window_mode,)
            window_start_ns, window_end_ns = (
                (0, 2**63 - 1) if cross_split else (clip_start_ns, clip_end_ns)
            )
            results = {
                mode: _evaluate_windows(
                    mode, indexes, endpoints, gt_ns, window_start_ns, window_end_ns
                )
                for mode in modes
            }
            rejection = next((results[mode][2] for mode in modes if results[mode][2]), None)
            if rejection is not None:
                counts = self.rejections.setdefault(sequence, {})
                counts[rejection] = counts.get(rejection, 0) + 1
                continue
            windows, ages, _ = results[window_mode]
            self._samples.append(
                _Sample(
                    sequence,
                    gt_ns,
                    clip_id,
                    np.asarray([x, y, z], dtype=np.float32),
                    tuple(windows),
                    np.asarray(ages, dtype=np.int64),
                )
            )

        anchor_json = json.dumps(
            [[sample.sequence, sample.gt_ns, sample.clip_id] for sample in self._samples],
            ensure_ascii=False,
            separators=(",", ":"),
        )
        self.meta["audio_anchor_sha256"] = hashlib.sha256(anchor_json.encode()).hexdigest()

    def __len__(self) -> int:
        return len(self._samples)

    def sample_indices_by_clip(self) -> dict[str, list[int]]:
        """Group sample indices by clip without reading PCM."""
        clips: dict[str, list[int]] = {}
        for index, sample in enumerate(self._samples):
            clips.setdefault(sample.clip_id, []).append(index)
        return clips

    def sample_indices_by_sequence(self) -> dict[str, list[int]]:
        """Group sample indices by recording without reading PCM."""
        sequences: dict[str, list[int]] = {}
        for index, sample in enumerate(self._samples):
            sequences.setdefault(sample.sequence, []).append(index)
        return sequences

    def __getitem__(self, index: int) -> dict:
        sample = self._samples[index]
        audio = np.empty((len(AUDIO_TOPICS), WINDOW_FRAMES), dtype=np.float32)
        for channel, window in enumerate(sample.windows):
            if self.use_fdti_offsets and sample.sequence not in FDTI_OFFSETS:
                raise ValueError(f"no measured FDTI offsets for sequence {sample.sequence!r}")
            offset = FDTI_OFFSETS[sample.sequence][channel] if self.use_fdti_offsets else 0
            start = window.start + offset
            with wave.open(str(window.path), "rb") as wav:
                _validate_wav(wav, window.path)
                if start < 0 or start + WINDOW_FRAMES > wav.getnframes():
                    raise ValueError(
                        f"{sample.sequence}: FDTI offset window is outside {window.path}"
                    )
                wav.setpos(start)
                raw = wav.readframes(WINDOW_FRAMES)
            pcm = np.frombuffer(raw, dtype="<i2")
            if pcm.size != WINDOW_FRAMES * 2:
                raise ValueError(f"{window.path}: short read at frame {window.start}")
            left = pcm.reshape(WINDOW_FRAMES, 2)[:, 0]
            audio[channel] = left.astype(np.float32) / 32768.0
        return {
            "audio": audio,
            "xyz_m": sample.xyz_m.copy(),
            "gt_ns": sample.gt_ns,
            "clip_id": sample.clip_id,
            "sequence": sample.sequence,
            "packet_age_ns": sample.packet_age_ns.copy(),
        }
