r"""Chunk-parallel recording pipeline.

Rerun does not need messages in time order (every log call carries its own timestamp), so
instead of `reader.messages()` + `_Prefetcher` this pipeline:

1. caches the bag index (connections, chunk_infos, chunk positions/sizes, per-connection
   index entries) once per bag as a pickle under `D:\MMAUD\replay\.cache\<bag>.idx.pkl`,
   keyed by path, size and mtime;
2. plans the chunks holding selected messages in the [start, duration) window (an optional
   `image_hz` keeps every k-th camera frame and drops chunks whose only selected content
   is a skipped frame);
3. runs workers that do everything for one chunk: read with their own file handle,
   decompress, walk records with rosbags' `Header.read`, filter, convert, and return
   `(entity, ts_ns, archetype)`; the main thread only logs;
4. writes to `<name>.rrd.partial` and renames on success.

Entity and message counts per topic match the serial path in `replay.record()`.
"""

from __future__ import annotations

import bz2
import pickle
import struct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import rerun as rr
from rosbags.rosbag1 import Reader

from thesis.mmaud.replay import (
    _MSG_LIVOX,
    DEFAULT_EXCLUDED_TOPICS,
    _convert,
    _livox_layout_ok,
    _log_records,
    _topic_selected,
    _typestore,
)
from thesis.paths import MMAUD_DATA_DIR, join

# rosbags rosbag1 record opcodes
_OP_MSG_DATA = 0x02


def chunk_is_bz2(index: dict, pos: int) -> bool:
    """Whether a chunk in the cached index is bz2-compressed (m30s2 is; fixtures may not be)."""
    return index["chunks"][pos].get("compressed", True)


def _index_cache_path(bag: Path) -> Path:
    r"""Pickle cache for a bag's parsed index, next to the bag's own dataset root (same
    rule as the bag_info cache: never write into the real D:\MMAUD from tests)."""
    import hashlib

    from thesis.mmaud.replay import _bag_info_cache_root

    root = _bag_info_cache_root(bag)
    key = hashlib.sha256(str(bag.resolve()).encode()).hexdigest()[:16]
    return root / "replay" / ".cache" / f"{bag.name}.{key}.idx.pkl"


def _load_index(bag: Path) -> dict:
    """Parse (or load from cache) the bag's connections, chunk infos and index entries."""
    cache = _index_cache_path(bag)
    stat = bag.stat()
    try:
        entry = pickle.loads(cache.read_bytes())
        if entry["size"] == stat.st_size and entry["mtime_ns"] == stat.st_mtime_ns:
            return entry["index"]
    except (OSError, pickle.PickleError, KeyError):
        pass
    with Reader(bag) as reader:
        index = {
            "connections": [
                {
                    "id": c.id,
                    "topic": c.topic,
                    "msgtype": c.msgtype,
                    "msgdef": getattr(c.msgdef, "text", None)
                    or getattr(c.msgdef, "data", "")
                    or "",
                }
                for c in reader.connections
            ],
            "chunks": {
                ci.pos: {
                    "datapos": reader.chunks[ci.pos].datapos,
                    "datasize": reader.chunks[ci.pos].datasize,
                    "start_time": ci.start_time,
                    "end_time": ci.end_time,
                    "connection_counts": dict(ci.connection_counts),
                    "compressed": reader.chunks[ci.pos].decompressor is bz2.decompress,
                }
                for ci in reader.chunk_infos
            },
            "indexes": {
                cid: [(e.chunk_pos, e.time, e.offset) for e in entries]
                for cid, entries in reader.indexes.items()
            },
            "start_time": reader.start_time,
            "end_time": reader.end_time,
        }
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(
            pickle.dumps({"size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "index": index})
        )
    except OSError:
        pass
    return index


def _chunk_plan(
    index: dict,
    selected_ids: set[int],
    start_ns: int | None,
    stop_ns: int | None,
    image_topic: str | None,
    image_hz: int,
) -> list[int]:
    """Chunk positions holding selected messages in the window; with image_hz > 0, chunks
    whose only selected content is a skipped camera frame are dropped."""
    positions = {
        chunk_pos
        for cid in selected_ids
        for chunk_pos, t, _off in index["indexes"].get(cid, [])
        if (start_ns is None or t >= start_ns) and (stop_ns is None or t < stop_ns)
    }
    if start_ns is not None or stop_ns is not None:
        times = {pos: (c["start_time"], c["end_time"]) for pos, c in index["chunks"].items()}
        positions = {
            p
            for p in positions
            if p in times
            and (start_ns is None or times[p][1] >= start_ns)
            and (stop_ns is None or times[p][0] < stop_ns)
        }
    if image_hz > 1 and image_topic is not None:
        # per-connection camera frame timestamps, to decide which frames survive
        cam_id = next((c["id"] for c in index["connections"] if c["topic"] == image_topic), None)
        if cam_id is not None:
            cam_times = sorted(
                t
                for _, t in index["indexes"].get(cam_id, [])
                if (start_ns is None or t >= start_ns) and (stop_ns is None or t < stop_ns)
            )
            keep_times = set(cam_times[::image_hz])
            kept_chunks = set()
            for cid in selected_ids:
                for chunk_pos, t, _off in index["indexes"].get(cid, []):
                    if chunk_pos in positions:
                        if cid == cam_id and t not in keep_times:
                            continue  # this entry is a skipped frame
                        kept_chunks.add(chunk_pos)
            # a chunk survives only if it has a non-camera selected entry or a kept frame
            positions = kept_chunks
    return sorted(positions)


def _walk_chunk_msgs(raw: bytes):
    """Yield (conn_id, time_ns, msg_bytes) for each MSG_DATA record in a decompressed chunk.

    rosbag1 record layout (as rosbags' Reader.messages reads it): uint32 header size,
    header fields (each uint32 size + `name=value`; first field is `op`), then the record
    payload. For MSG_DATA (op 0x02) the payload is uint32 data size + message bytes;
    CONNECTION records (op 0x07) carry connection info and are skipped."""
    pos = 0
    n = len(raw)
    while pos + 4 <= n:
        (hsize,) = struct.unpack_from("<I", raw, pos)
        pos += 4
        if hsize == 0 or pos + hsize > n:
            break
        header = raw[pos : pos + hsize]
        pos += hsize
        if not header:
            continue
        # parse header fields: uint32 field size + name=value bytes
        hpos = 0
        op = None
        conn = time_ns = None
        while hpos + 4 <= len(header):
            (fsize,) = struct.unpack_from("<I", header, hpos)
            hpos += 4
            field = header[hpos : hpos + fsize]
            hpos += fsize
            eq = field.index(b"=")
            name = field[:eq].decode()
            val = field[eq + 1 :]
            if name == "op":
                op = val[0]
            elif name == "conn":
                conn = struct.unpack("<I", val)[0]
            elif name == "time":
                sec, nsec = struct.unpack("<II", val)  # rosbag1 time = {uint32 sec, uint32 nsec}
                time_ns = sec * 10**9 + nsec
        if op != _OP_MSG_DATA or conn is None or time_ns is None:
            continue
        if pos + 4 > n:
            break
        (dsize,) = struct.unpack_from("<I", raw, pos)
        pos += 4
        if pos + dsize > n:
            break
        yield conn, time_ns, raw[pos : pos + dsize]
        pos += dsize


def record_parallel(
    bags: list[str | Path],
    output: str | Path,
    *,
    topics: list[str] | None = None,
    start: float | None = None,
    duration: float | None = None,
    point_stride: int = 1,
    image_scale: float = 1.0,
    image_jpeg: bool = True,
    jpeg_quality: int = 90,
    image_hz: int = 0,
    workers: int = 8,
    spawn: bool = False,
) -> Path:
    """Chunk-parallel build of a .rrd from the given bags. Same logged content as
    `replay.record()` (same entities, counts, timestamps); writes `<name>.rrd.partial`
    and renames on success."""
    paths = [join(MMAUD_DATA_DIR, b) if not Path(b).is_absolute() else Path(b) for b in bags]
    paths = [p for p in paths if p.is_file()]
    if not paths:
        raise FileNotFoundError(f"no readable bag files among {bags}")

    topic_set = set(topics) if topics is not None else None
    excluded = set() if topics is not None else set(DEFAULT_EXCLUDED_TOPICS)

    out = Path(output)
    partial = out.with_suffix(out.suffix + ".partial")
    out.parent.mkdir(parents=True, exist_ok=True)

    indexes = [_load_index(p) for p in paths]
    msgdefs = {
        c["msgtype"]: c["msgdef"] for idx in indexes for c in idx["connections"] if c["msgdef"]
    }
    ts = _typestore(msgdefs)
    raw_livox = {
        c["id"]
        for idx in indexes
        for c in idx["connections"]
        if c["msgtype"] in _MSG_LIVOX and _livox_layout_ok(c["msgdef"])
    }
    conn_by_id = {(i, c["id"]): c for i, idx in enumerate(indexes) for c in idx["connections"]}

    start_ns = min(idx["start_time"] for idx in indexes)
    if start is not None:
        start_ns += int(start * 1e9)
    stop_ns = None if duration is None else start_ns + int(duration * 1e9)

    image_topic = "/usb_cam/image_raw" if image_hz > 0 else None
    plan: list[tuple[int, int]] = []  # (bag index, chunk pos)
    for i, idx in enumerate(indexes):
        sel = {
            c["id"] for c in idx["connections"] if _topic_selected(c["topic"], topic_set, excluded)
        }
        for pos in _chunk_plan(idx, sel, start_ns, stop_ns, image_topic, image_hz):
            plan.append((i, pos))

    rec = rr.RecordingStream(application_id="mmaud-replay-parallel")
    rr.save(partial, recording=rec)

    # camera frames to keep when image_hz > 0 (every image_hz-th frame in the window)
    keep_frames: set[int] = set()
    if image_hz > 1 and image_topic is not None:
        for idx in indexes:
            cam_id = next((c["id"] for c in idx["connections"] if c["topic"] == image_topic), None)
            if cam_id is None:
                continue
            times = sorted(
                t
                for _, t, _ in idx["indexes"].get(cam_id, [])
                if (start_ns is None or t >= start_ns) and (stop_ns is None or t < stop_ns)
            )
            keep_frames.update(times[::image_hz])

    def process_chunk(bag_i: int, pos: int):
        bag = paths[bag_i]
        idx = indexes[bag_i]
        chunk = idx["chunks"][pos]
        with open(bag, "rb") as f:
            f.seek(chunk["datapos"])
            compressed = f.read(chunk["datasize"])
        raw = bz2.decompress(compressed) if chunk_is_bz2(idx, pos) else compressed
        results = []
        for conn_id, t, msg_raw in _walk_chunk_msgs(raw):
            c = conn_by_id.get((bag_i, conn_id))
            if c is None or not _topic_selected(c["topic"], topic_set, excluded):
                continue
            if start_ns is not None and t < start_ns:
                continue
            if stop_ns is not None and t >= stop_ns:
                continue
            if image_hz > 1 and c["topic"] == image_topic and t not in keep_frames:
                continue  # skipped camera frame
            mtype = c["msgtype"]
            if conn_id in raw_livox:
                msg, raw_arg = None, msg_raw
            else:
                try:
                    msg, raw_arg = ts.deserialize_ros1(msg_raw, mtype), None
                except Exception:
                    continue  # undecodable custom type: skip
            for entity, kind, payload in _convert(
                c["topic"],
                msg,
                point_stride=point_stride,
                image_scale=image_scale,
                image_jpeg=image_jpeg,
                jpeg_quality=jpeg_quality,
                raw=raw_arg,
                msgtype=mtype if msg is None else None,
            ):
                results.append((entity, t, kind, payload))
        return results

    counts: dict[str, int] = {}
    with ThreadPoolExecutor(workers) as ex:
        for results in ex.map(lambda bp: process_chunk(*bp), plan):
            for entity, t, kind, payload in results:
                rec.set_time("time", timestamp=np.datetime64(t, "ns"))
                _log_records(rec, [(entity, kind, payload)], None)
                counts[entity] = counts.get(entity, 0) + 1
    rec.flush()
    partial.replace(out)
    print(f"parallel build: {sum(counts.values()):,} messages from {len(paths)} bag(s) -> {out}")
    for topic, n in sorted(counts.items(), key=lambda kv: -kv[1]):
        print(f"  {topic:45s} {n:>8,}")
    if spawn:
        rr.spawn(recording=rec)
    return out
