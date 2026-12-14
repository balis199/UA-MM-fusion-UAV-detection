r"""Extract one MMAUD sequence into derived files under `D:\MMAUD\derived\<seq>/`.

Written once per sequence so both the Rerun replayer and the detection dataloader
can read them without touching the multi-GB bz2 bags:

- camera frames as JPEG files at a fixed quality, plus `frames.parquet`
  (frame index -> timestamp ns),
- lidar per sensor as Parquet/Arrow (`ts, x, y, z, refl`, zero points dropped),
- radar and ground truth as Parquet.

Resumable per modality: finished outputs (listed in `manifest.json`) are skipped on a
re-run. Reuses the replayer's bounded prefetcher, livox numpy parser and JPEG
pool instead of duplicating them. Extraction parameters and per-topic counts go
into `manifest.json` next to the files.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from rosbags.rosbag1 import Reader

from thesis.mmaud.data import bag_status, mmaud_bags, sequence_filter
from thesis.mmaud.replay import (
    _MSG_IMAGE,
    _MSG_LIVOX,
    _MSG_POINTCLOUD,
    _MSG_POINTCLOUD2,
    _MSG_POSE_STAMPED,
    DEFAULT_EXCLUDED_TOPICS,
    _encode_jpeg,
    _livox_layout_ok,
    _livox_raw,
    _pointcloud,
    _pointcloud2,
    _Prefetcher,
    _topic_selected,
    _typestore,
)
from thesis.paths import MMAUD_DATA_DIR, join

DERIVED_ROOT = Path(MMAUD_DATA_DIR) / "derived"


def derived_dir(sequence: str) -> Path:
    """Output root for a sequence's derived files: `<MMAUD_DATA_DIR>/derived/<seq>/`."""
    return DERIVED_ROOT / sequence_filter(sequence)


def extract_sequence(
    sequence: str,
    *,
    jpeg_quality: int = 92,
    point_stride: int = 1,
    start: float | None = None,
    duration: float | None = None,
    prefetch_workers: int = 8,
    jpeg_workers: int = 4,
    prefetch_ahead: int = 64,
    clean: bool = False,
) -> Path:
    """Extract a sequence's rosbag into derived files; returns the output dir.

    Skips modalities already present in `manifest.json` for the same `--start`/
    `--duration` window (a different window restarts extraction). Camera frames are
    JPEG (`jpeg_quality`); lidar/radar/ground truth are Parquet. Never touches the bags."""
    seq = sequence_filter(sequence)
    bags = [b for b in mmaud_bags(seq, kind="rosbag") if bag_status(b) == "ok"]
    gt_bags = [b for b in mmaud_bags(seq, kind="ground_truth") if bag_status(b) == "ok"]
    paths = [join(MMAUD_DATA_DIR, b) for b in bags + gt_bags]
    if not paths:
        raise FileNotFoundError(f"no complete bags on disk for sequence {seq!r}")

    out = derived_dir(seq)
    if clean:
        import shutil

        shutil.rmtree(out, ignore_errors=True)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    manifest_path = out / "manifest.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.is_file()
        else {"sequence": seq, "bags": [str(p) for p in paths], "modalities": {}}
    )
    # a --start/--duration window changes the output, so only resume a matching manifest;
    # a manifest without a window key is from before window tracking: treat as mismatch
    window = {"start": start, "duration": duration}
    if manifest.get("window") != window:
        manifest["modalities"] = {}
    manifest["window"] = window

    readers = [Reader(p) for p in paths]
    for r in readers:
        r.open()
    try:
        msgdefs: dict[str, str] = {}
        for reader in readers:
            for conn in reader.connections:
                text = getattr(conn.msgdef, "text", None) or getattr(conn.msgdef, "data", "")
                if text:
                    msgdefs[conn.msgtype] = text
        ts = _typestore(msgdefs)
        raw_livox = {
            conn.id
            for reader in readers
            for conn in reader.connections
            if conn.msgtype in _MSG_LIVOX
            and _livox_layout_ok(
                getattr(conn.msgdef, "text", None) or getattr(conn.msgdef, "data", "") or ""
            )
        }

        start_ns = min(r.start_time for r in readers)
        if start is not None:
            start_ns += int(start * 1e9)
        stop_ns = None if duration is None else start_ns + int(duration * 1e9)

        for reader in readers:
            conns = [
                c
                for c in reader.connections
                if _topic_selected(c.topic, None, set(DEFAULT_EXCLUDED_TOPICS))
            ]
            bag_counts = _extract_bag(
                reader,
                conns,
                ts,
                raw_livox,
                out,
                manifest,
                manifest_path,
                jpeg_quality,
                point_stride,
                prefetch_workers,
                jpeg_workers,
                prefetch_ahead,
                start_ns,
                stop_ns,
            )
            # merge per-bag counts into the manifest instead of overwriting
            all_counts = manifest.setdefault("counts", {})
            for topic, n in bag_counts.items():
                all_counts[topic] = all_counts.get(topic, 0) + n
    finally:
        for r in readers:
            r.close()
    return out


def _extract_bag(
    reader: Reader,
    conns,
    ts,
    raw_livox: set[int],
    out: Path,
    manifest: dict,
    manifest_path: Path,
    jpeg_quality: int,
    point_stride: int,
    prefetch_workers: int,
    jpeg_workers: int,
    prefetch_ahead: int,
    start_ns: int | None = None,
    stop_ns: int | None = None,
) -> dict:
    """Extract one bag, one modality at a time, skipping finished ones.

    Returns this bag's per-topic message counts (the caller merges them into the
    manifest, so a second bag cannot overwrite the first bag's counts)."""
    pf = _Prefetcher(
        reader,
        conns,
        workers=prefetch_workers,
        ahead=prefetch_ahead,
        start_ns=start_ns,
        stop_ns=stop_ns,
    )
    pf.schedule()
    frames: list[tuple[int, Path]] = []  # (ts_ns, jpeg path), small: one entry per frame
    counts: dict[str, int] = {}
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor

    jpeg_ex = ThreadPoolExecutor(jpeg_workers) if jpeg_workers > 0 else None
    jpeg_futs: deque = deque()  # in-flight JPEG encodes, capped like the recorder's pool
    jpeg_errors: list[Exception] = []
    max_inflight = 32

    def _submit_jpeg(msg, path):
        fut = jpeg_ex.submit(_encode_jpeg, msg, 1.0, jpeg_quality)
        jpeg_futs.append((fut, path))

    def _drain_jpeg(block: bool = False):
        while jpeg_futs and (block or len(jpeg_futs) >= max_inflight):
            fut, path = jpeg_futs.popleft()
            try:
                path.write_bytes(fut.result())  # a failed write must not be swallowed
            except Exception as e:
                jpeg_errors.append(e)
                raise

    # one ParquetWriter per output topic, written per message so a 46 GB bag never
    # accumulates in RAM; modalities already in the manifest are not reopened
    done = manifest.setdefault("modalities", {})
    writers: dict[str, pq.ParquetWriter] = {}
    written: dict[str, int] = {}

    def _writer(
        key: str, prefix: str, topic: str, cols: dict[str, pa.DataType]
    ) -> pq.ParquetWriter:
        if key in done:
            return None
        path = out / f"{prefix}_{quote(topic.strip('/'), safe='')}.parquet"
        return pq.ParquetWriter(path, pa.schema(list(cols.items())))

    lidar_cols = {
        "ts_ns": pa.int64(),
        "x": pa.float32(),
        "y": pa.float32(),
        "z": pa.float32(),
        "refl": pa.float32(),
    }
    xyz_cols = {"ts_ns": pa.int64(), "x": pa.float32(), "y": pa.float32(), "z": pa.float32()}

    def _write_points(
        key: str,
        prefix: str,
        topic: str,
        ts_ns: int,
        xyz: np.ndarray,
        extra: np.ndarray | None,
        cols,
    ) -> None:
        w = writers.get(key)
        if w is None:
            w = _writer(key, prefix, topic, cols)
            if w is None:
                return
            writers[key] = w
        data = {
            "ts_ns": np.full(len(xyz), ts_ns, dtype=np.int64),
            "x": xyz[:, 0],
            "y": xyz[:, 1],
            "z": xyz[:, 2],
        }
        if extra is not None:
            data["refl"] = extra
        w.write_table(pa.table(data))
        written[key] = written.get(key, 0) + len(xyz)

    try:
        for conn, ts_ns, raw in reader.messages(connections=conns, start=start_ns, stop=stop_ns):
            pf.apply_done()
            pf.schedule()
            topic = conn.topic
            counts[topic] = counts.get(topic, 0) + 1
            mtype = conn.msgtype
            if mtype == _MSG_IMAGE and "frames" not in done:
                msg = ts.deserialize_ros1(raw, mtype)
                name = f"{len(frames):06d}.jpg"
                path = out / "frames" / name
                if jpeg_ex is not None:
                    _drain_jpeg(block=False)
                    _submit_jpeg(msg, path)
                else:
                    path.write_bytes(_encode_jpeg(msg, 1.0, jpeg_quality))
                frames.append((ts_ns, path))
            elif conn.id in raw_livox:
                xyz, refl = _livox_raw(raw, 1 if topic == "/livox_avia/lidar" else point_stride)
                if len(xyz):
                    _write_points(f"lidar:{topic}", "lidar", topic, ts_ns, xyz, refl, lidar_cols)
            elif mtype in (_MSG_POINTCLOUD2, _MSG_POINTCLOUD, _MSG_POSE_STAMPED):
                msg = ts.deserialize_ros1(raw, mtype)
                if mtype == _MSG_POINTCLOUD2:
                    xyz, intensity = _pointcloud2(msg, point_stride)
                    if len(xyz):
                        _write_points(
                            f"lidar:{topic}", "lidar", topic, ts_ns, xyz, intensity, lidar_cols
                        )
                elif mtype == _MSG_POINTCLOUD:
                    xyz, intensity = _pointcloud(msg, 1)
                    if len(xyz):
                        _write_points(f"radar:{topic}", "radar", topic, ts_ns, xyz, None, xyz_cols)
                else:
                    p = msg.pose.position
                    _write_points(
                        f"poses:{topic}",
                        "poses",
                        topic,
                        ts_ns,
                        np.array([[p.x, p.y, p.z]], dtype=np.float32),
                        None,
                        xyz_cols,
                    )
    finally:
        pf.close()
        if jpeg_ex is not None:
            _drain_jpeg(block=True)  # wait for every frame, propagate any failure
            jpeg_ex.shutdown(wait=True)
        for w in writers.values():
            w.close()
    if jpeg_errors:
        raise jpeg_errors[0]

    if frames and "frames" not in done:
        (out / "frames").mkdir(parents=True, exist_ok=True)
        table = pa.table(
            {
                "frame": pa.array([p.name for _, p in frames]),
                "ts_ns": pa.array([t for t, _ in frames], pa.int64()),
            }
        )
        pq.write_table(table, out / "frames.parquet")
        done["frames"] = {"count": len(frames), "jpeg_quality": jpeg_quality}
    for key, n in written.items():
        if key not in done:
            done[key] = {"count": n}
    manifest["extracted_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return counts
