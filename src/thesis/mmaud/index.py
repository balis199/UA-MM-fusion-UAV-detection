"""Build a V1 SQLite index over derived MMAUD labels and sensor observations."""

import json
import math
import os
import sqlite3
import tempfile
import wave
from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from urllib.parse import quote

import pyarrow.parquet as pq

from thesis.mmaud import indexes
from thesis.mmaud.index_clips import add_frozen_clips

V1_SEQUENCES = ("Avata", "M300", "Mavic2", "Mavic3", "Pham4")
CAMERA_TOPIC = "/usb_cam/image_raw"
LEICA_TOPICS = ("/leica/point/relative", "/leica/point/absolute")
AUDIO_TOPICS = tuple(f"/audio{channel}/audio" for channel in range(1, 5))
AUDIO_ATTACHMENT_POLICY = "shared_endpoint_v1"
DEFAULT_RULES = {
    CAMERA_TOPIC: ("before", 100),
    **{topic: ("past_window", 1_000) for topic in AUDIO_TOPICS},
    "/livox_avia/lidar": ("before", 100),
    "/livox_mid360/lidar": ("before", 100),
    "/radar_enhanced_pcl": ("before", 100),
    "/radar_pcl": ("before", 100),
    "/radar_trk": ("before", 100),
}
_MODES = {"any", "before", "after", "past_window"}

_SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE topics (
    sequence TEXT NOT NULL, topic TEXT NOT NULL, kind TEXT NOT NULL,
    manifest_messages INTEGER, indexed_rows INTEGER NOT NULL,
    PRIMARY KEY (sequence, topic)
);
CREATE TABLE labels (
    sequence TEXT NOT NULL, ts_ns INTEGER NOT NULL, topic TEXT NOT NULL,
    x REAL NOT NULL, y REAL NOT NULL, z REAL NOT NULL,
    PRIMARY KEY (sequence, ts_ns),
    FOREIGN KEY (sequence, topic) REFERENCES topics (sequence, topic)
);
CREATE TABLE observations (
    sequence TEXT NOT NULL, topic TEXT NOT NULL, observation_id INTEGER NOT NULL,
    ts_ns INTEGER NOT NULL, source_path TEXT NOT NULL,
    sample_offset INTEGER, sample_count INTEGER,
    PRIMARY KEY (sequence, topic, observation_id),
    FOREIGN KEY (sequence, topic) REFERENCES topics (sequence, topic)
);
CREATE TABLE attachments (
    sequence TEXT NOT NULL, topic TEXT NOT NULL, gt_ns INTEGER NOT NULL,
    observation_id INTEGER NOT NULL,
    PRIMARY KEY (sequence, topic, gt_ns, observation_id),
    FOREIGN KEY (sequence, gt_ns) REFERENCES labels (sequence, ts_ns),
    FOREIGN KEY (sequence, topic, observation_id)
        REFERENCES observations (sequence, topic, observation_id)
);
CREATE VIEW attachment_offsets AS
SELECT a.*, o.ts_ns - a.gt_ns AS offset_ns
FROM attachments AS a JOIN observations AS o USING (sequence, topic, observation_id);
CREATE TABLE build_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


def add_observations_spans_index(conn: sqlite3.Connection) -> None:
    """Make observation span reads covering without changing stored rows."""
    conn.execute(
        """CREATE INDEX IF NOT EXISTS observations_spans ON observations (
           sequence, topic, observation_id, ts_ns, source_path, sample_offset, sample_count
        )"""
    )


def observation_ids(
    label_ns: int, stamps: Sequence[int], mode: str, duration_ns: int
) -> range | tuple[int, ...]:
    """Match sorted stamps; single matches use the first row at a tied timestamp."""
    split = bisect_left(stamps, label_ns)
    if mode == "past_window":
        return range(bisect_left(stamps, label_ns - duration_ns), bisect_right(stamps, label_ns))
    if mode == "before":
        candidates = (bisect_right(stamps, label_ns) - 1,)
    elif mode == "after":
        candidates = (split,)
    else:
        candidates = (split - 1, split)
    best = min(
        (index for index in candidates if 0 <= index < len(stamps)),
        key=lambda index: (abs(stamps[index] - label_ns), stamps[index]),
        default=None,
    )
    if best is None or abs(stamps[best] - label_ns) > duration_ns:
        return ()
    return (bisect_left(stamps, stamps[best]),)


def _rules_ns(overrides: Mapping | None) -> dict[str, tuple[str, int]]:
    if overrides is not None and not isinstance(overrides, Mapping):
        raise ValueError("rules must map topics to [mode, duration_ms]")
    rules = DEFAULT_RULES | (dict(overrides) if overrides is not None else {})
    converted = {}
    for topic, rule in rules.items():
        if not isinstance(topic, str) or not topic.startswith("/"):
            raise ValueError(f"{topic!r}: expected a ROS topic starting with '/'")
        if not isinstance(rule, (list, tuple)) or len(rule) != 2:
            raise ValueError(f"{topic}: expected [mode, duration_ms]")
        mode, duration_ms = rule
        if not isinstance(mode, str) or mode not in _MODES:
            raise ValueError(f"{topic}: expected any, before, after or past_window")
        if (
            type(duration_ms) not in (int, float)
            or not 0 <= duration_ms <= (2**63 - 1) // 1_000_000
        ):
            raise ValueError(f"{topic}: duration_ms must be nonnegative and fit in nanoseconds")
        converted[topic] = mode, round(duration_ms * 1_000_000)
    return converted


def _rows(path: Path, *columns: str):
    table = pq.read_table(path, columns=list(columns))
    return zip(*(table[column].to_pylist() for column in columns), strict=True)


def _stamp(value: int) -> int:
    if type(value) is not int or not 0 <= value <= 2**63 - 1:
        raise ValueError(f"invalid ROS bag timestamp: {value!r}")
    return value


def _audio_rows(folder: Path) -> dict[str, list[tuple]]:
    rows = defaultdict(list)
    lengths = {}
    frame_ends = defaultdict(set)
    for topic, stamp, path, offset, count in _rows(
        folder / "audio.parquet", "topic", "ts_ns", "wav", "sample_offset", "sample_count"
    ):
        parts = path.split("/") if isinstance(path, str) else []
        if (
            len(parts) != 2
            or parts[0] != "audio"
            or "\\" in path
            or PureWindowsPath(parts[1]).drive
            or not parts[1].endswith(".wav")
        ):
            raise ValueError(f"{topic}: invalid relative WAV path {path!r}")
        if path not in lengths:
            with wave.open(str(folder / path), "rb") as wav:
                lengths[path] = wav.getnframes()
        if (
            type(offset) is not int
            or type(count) is not int
            or offset < 0
            or count <= 0
            or offset + count > lengths[path]
        ):
            raise ValueError(
                f"{topic}: invalid WAV slice in {path} (offset={offset}, count={count})"
            )
        frame_end = offset + count
        if frame_end in frame_ends[topic]:
            raise ValueError(
                f"{folder.name} {topic}: ambiguous duplicate span key at frame {frame_end}"
            )
        frame_ends[topic].add(frame_end)
        rows[topic].append((_stamp(stamp), path, offset, count))
    return rows


def add_audio_attachments(conn: sqlite3.Connection) -> None:
    """Write shared V1 audio endpoints during a fresh index build."""
    placeholders = ", ".join("?" for _ in AUDIO_TOPICS)
    matches = []
    sequences = conn.execute("SELECT DISTINCT sequence FROM labels ORDER BY sequence").fetchall()
    for (sequence,) in sequences:
        by_topic = {topic: {} for topic in AUDIO_TOPICS}
        rows = conn.execute(
            f"""SELECT topic, observation_id, ts_ns, sample_offset, sample_count
                FROM observations
                WHERE sequence = ? AND topic IN ({placeholders})
                ORDER BY topic, observation_id""",
            (sequence, *AUDIO_TOPICS),
        )
        for topic, observation_id, stamp, offset, count in rows:
            if type(offset) is not int or type(count) is not int or offset < 0 or count <= 0:
                raise ValueError(
                    f"{sequence} {topic}: invalid audio span at observation {observation_id}"
                )
            frame_end = offset + count
            if frame_end in by_topic[topic]:
                raise ValueError(
                    f"{sequence} {topic}: ambiguous duplicate span key at frame {frame_end}"
                )
            by_topic[topic][frame_end] = (offset, count, _stamp(stamp), observation_id)

        if any(not endpoints for endpoints in by_topic.values()):
            continue
        common_ends = set(by_topic[AUDIO_TOPICS[0]])
        for topic in AUDIO_TOPICS[1:]:
            common_ends.intersection_update(by_topic[topic])
        pending = []
        for frame_end in common_ends:
            packets = [by_topic[topic][frame_end] for topic in AUDIO_TOPICS]
            if len({packet[:2] for packet in packets}) != 1:
                continue
            ready_ns = max(packet[2] for packet in packets)
            observation_ids = tuple(packet[3] for packet in packets)
            pending.append((ready_ns, frame_end, observation_ids))
        pending.sort(key=lambda endpoint: (endpoint[0], endpoint[1]))

        best_end = None
        best_observation_ids = None
        next_endpoint = 0
        labels = conn.execute(
            "SELECT ts_ns FROM labels WHERE sequence = ? ORDER BY ts_ns", (sequence,)
        )
        for (gt_ns,) in labels:
            while next_endpoint < len(pending) and pending[next_endpoint][0] <= gt_ns:
                _, frame_end, observation_ids = pending[next_endpoint]
                if best_end is None or frame_end > best_end:
                    best_end = frame_end
                    best_observation_ids = observation_ids
                next_endpoint += 1
            if best_observation_ids is not None:
                matches.extend(
                    (sequence, topic, gt_ns, observation_id)
                    for topic, observation_id in zip(
                        AUDIO_TOPICS, best_observation_ids, strict=True
                    )
                )

    conn.executemany("INSERT INTO attachments VALUES (?, ?, ?, ?)", matches)
    conn.execute(
        "INSERT INTO build_meta (key, value) VALUES (?, ?)",
        ("audio_attachment_policy", AUDIO_ATTACHMENT_POLICY),
    )


def _frame_rows(folder: Path) -> list[tuple]:
    filenames = {entry.name for entry in (folder / "frames").iterdir() if entry.is_file()}
    rows = []
    for stamp, name in _rows(folder / "frames.parquet", "ts_ns", "frame"):
        if not isinstance(name, str) or not name.endswith(".jpg") or name not in filenames:
            raise ValueError(f"invalid or missing JPEG {name!r} in {folder / 'frames'}")
        rows.append((_stamp(stamp), f"frames/{name}", None, None))
    return rows


def _pose_rows(path: Path) -> dict[int, tuple]:
    poses = {}
    for stamp, *xyz in _rows(path, "ts_ns", "x", "y", "z"):
        if all(value is not None and math.isfinite(value) for value in xyz):
            poses.setdefault(_stamp(stamp), tuple(xyz))
    return poses


@dataclass
class DerivedSequence:
    sequence: str
    gt_topic: str
    counts: Mapping[str, int]
    kinds: dict[str, str]
    labels: dict[str, dict[int, tuple]]
    observations: dict[str, list[tuple]]


def read_derived_sequence(
    folder: Path,
    gt_topic: str,
    rules: Mapping[str, tuple[str, int]],
) -> DerivedSequence:
    """Read and validate builder inputs without writing SQL or building attachments."""
    sequence = folder.name
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if manifest["sequence"] != sequence or any(
        value is not None for value in manifest["window"].values()
    ):
        raise ValueError("expected a full derived extraction for this sequence")
    counts = manifest.get("counts", {})
    kinds = {topic: "unknown" for topic in counts}
    for modality in manifest["modalities"]:
        kind, _, topic = modality.partition(":")
        kinds[topic or CAMERA_TOPIC] = kind
    if gt_topic not in kinds or kinds[gt_topic] != "poses":
        raise ValueError(f"missing derived labels for {gt_topic}")
    if missing := kinds.keys() - set(LEICA_TOPICS) - rules.keys():
        raise ValueError(f"missing matching rules for {', '.join(sorted(missing))}")
    audio = _audio_rows(folder) if "audio" in kinds.values() else {}
    if unknown := audio.keys() - {topic for topic, kind in kinds.items() if kind == "audio"}:
        raise ValueError(
            f"audio parquet has topics missing from manifest: {', '.join(sorted(unknown))}"
        )

    labels = {}
    for topic in LEICA_TOPICS:
        if kinds.get(topic) != "poses":
            continue
        path = folder / f"poses_{quote(topic.strip('/'), safe='')}.parquet"
        labels[topic] = _pose_rows(path)
    if not labels.get(gt_topic):
        raise ValueError(f"no finite Leica labels for {gt_topic}")

    observations = {}
    for topic, kind in kinds.items():
        if topic in LEICA_TOPICS:
            continue
        if kind == "frames":
            rows = _frame_rows(folder)
        elif kind == "audio":
            rows = audio.get(topic, [])
        elif kind in {"lidar", "radar", "poses"}:
            path = folder / f"{kind}_{quote(topic.strip('/'), safe='')}.parquet"
            rows = [
                (_stamp(stamp), path.name, None, None)
                for stamp in indexes.cloud_timestamps(path).tolist()
            ]
        else:
            raise ValueError(f"{topic}: missing or unsupported derived kind {kind!r}")
        rows.sort(key=lambda row: row[0])
        observations[topic] = rows
    return DerivedSequence(sequence, gt_topic, counts, kinds, labels, observations)


def _index_sequence(
    conn: sqlite3.Connection,
    folder: Path,
    gt_topic: str,
    rules: Mapping[str, tuple[str, int]],
) -> int:
    derived = read_derived_sequence(folder, gt_topic, rules)
    sequence = derived.sequence
    labels = {}
    for topic in LEICA_TOPICS:
        if derived.kinds.get(topic) != "poses":
            continue
        poses = derived.labels[topic]
        conn.execute(
            "INSERT INTO topics VALUES (?, ?, 'label', ?, ?)",
            (sequence, topic, derived.counts.get(topic), len(poses)),
        )
        if topic == gt_topic:
            labels = poses
    conn.executemany(
        "INSERT INTO labels VALUES (?, ?, ?, ?, ?, ?)",
        ((sequence, stamp, gt_topic, *xyz) for stamp, xyz in labels.items()),
    )

    observation_count = 0
    for topic, kind in derived.kinds.items():
        if topic in LEICA_TOPICS:
            continue
        rows = derived.observations[topic]
        stamps = [row[0] for row in rows]
        conn.execute(
            "INSERT INTO topics VALUES (?, ?, ?, ?, ?)",
            (sequence, topic, kind, derived.counts.get(topic), len(rows)),
        )
        conn.executemany(
            "INSERT INTO observations VALUES (?, ?, ?, ?, ?, ?, ?)",
            ((sequence, topic, index, *row) for index, row in enumerate(rows)),
        )
        mode, duration_ns = rules[topic]
        if topic not in AUDIO_TOPICS:
            conn.executemany(
                "INSERT INTO attachments VALUES (?, ?, ?, ?)",
                (
                    (sequence, topic, stamp, index)
                    for stamp in sorted(labels)
                    for index in observation_ids(stamp, stamps, mode, duration_ns)
                ),
            )
        observation_count += len(rows)
    return observation_count


def build_index(
    db_path: Path,
    *,
    sequences: Sequence[str] = V1_SEQUENCES,
    gt_topic: str = LEICA_TOPICS[0],
    rules: Mapping | None = None,
    clip_manifest: Path | None = None,
    derived_root: Path | None = None,
    replace: bool = False,
) -> Path:
    """Build from local derived data. Non-audio rules override defaults in milliseconds.

    V1 audio rules cannot be overridden; their defaults remain clip context. With a frozen
    manifest, use ``clip_labels`` joined to ``clips`` to select split
    samples. The raw labels and attachments remain available for coverage diagnostics.
    ``derived_root`` defaults to the current ``indexes.DERIVED_ROOT``.
    """
    sequences = tuple(sequences)
    if not sequences or len(set(sequences)) != len(sequences) or set(sequences) - set(V1_SEQUENCES):
        raise ValueError(f"choose distinct V1 sequences from {', '.join(V1_SEQUENCES)}")
    if gt_topic not in LEICA_TOPICS:
        raise ValueError(f"choose a Leica label topic from {', '.join(LEICA_TOPICS)}")
    rules_ns = _rules_ns(rules)
    if rules is not None:
        default_rules_ns = _rules_ns(None)
        if any(
            topic in rules and rules_ns[topic] != default_rules_ns[topic] for topic in AUDIO_TOPICS
        ):
            raise ValueError("custom rules for V1 audio topics are not supported")
    db_path = Path(db_path)
    derived_root = Path(indexes.DERIVED_ROOT if derived_root is None else derived_root)
    if db_path.exists() and not replace:
        raise FileExistsError(f"index already exists: {db_path}")

    descriptor, name = tempfile.mkstemp(dir=db_path.parent, prefix=".mmaud-index-", suffix=".db")
    os.close(descriptor)
    staged = Path(name)
    try:
        with closing(sqlite3.connect(staged)) as conn, conn:
            conn.executescript(_SCHEMA)
            conn.executemany(
                "INSERT INTO build_meta VALUES (?, ?)",
                [("gt_topic", gt_topic), ("rules_ns", json.dumps(rules_ns, sort_keys=True))],
            )
            total = 0
            for sequence in sequences:
                folder = derived_root / sequence
                try:
                    total += _index_sequence(conn, folder, gt_topic, rules_ns)
                except (OSError, KeyError, TypeError, ValueError, wave.Error) as exc:
                    raise ValueError(f"{folder}: {exc}") from exc
            add_observations_spans_index(conn)
            add_audio_attachments(conn)
            if clip_manifest is not None:
                add_frozen_clips(conn, Path(clip_manifest), sequences, gt_topic, rules_ns)
            conn.execute("CREATE INDEX attachments_label ON attachments (sequence, gt_ns)")
            if conn.execute("PRAGMA foreign_key_check").fetchone() is not None:
                raise ValueError("SQLite foreign key validation failed")
            if conn.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
                raise ValueError("SQLite integrity check failed")
            if conn.execute("SELECT COUNT(*) FROM observations").fetchone()[0] != total:
                raise ValueError("SQLite observation count mismatch")
        if replace:
            staged.replace(db_path)
        elif os.name == "nt":
            # Windows rename fails if the destination was created during the build.
            staged.rename(db_path)
        else:
            os.link(staged, db_path)
    finally:
        staged.unlink(missing_ok=True)
    return db_path
