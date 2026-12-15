"""MMAUD rosbag replayer: stream bag messages into a Rerun recording (.rrd).

All logic lives here; `scripts/mmaud/build_recording.py` (long-running build CLI)
and `notebooks/mmaud/replay_rosbag.py` (marimo viewer UI) are thin wrappers. Bags are
local-first: only bags whose status is `ok` under MMAUD_DATA_DIR are read
(see `bag_status` in `src/thesis/mmaud/data.py`); split/missing bags are
skipped with a clear message, because the on-the-fly HF fallback must never
pull 12-55 GB bags. Measured build numbers live in docs/benchmarks.md.

Topic -> Rerun mapping (by ROS msg type):
- sensor_msgs/Image, sensor_msgs/CompressedImage -> rr.Image (cv2 decode, optional scale)
  or rr.EncodedImage JPEG (image_jpeg=True; raw 2560x960 frames are ~30x larger in the
  .rrd and ~4x slower to encode than q90 JPEG)
- sensor_msgs/PointCloud2 -> rr.Points3D (x/y/z + intensity, strided)
- livox CustomMsg (lidar) -> rr.Points3D (x/y/z + reflectivity, zero points dropped;
  mid360 strided by --point-stride, avia always whole: median 48 valid points/msg)
- sensor_msgs/PointCloud (radar) -> rr.Points3D unstrided (sparse: median 0-13 points)
- geometry_msgs/PoseStamped -> rr.Transform3D + a 3D track of positions
- tf2_msgs/TFMessage -> rr.Transform3D per transform
- audio_common_msgs/AudioData -> excluded by default (V2_V3/audio/<seq>/*.wav on disk
  has the same audio); with --topics /audio... it is streamed per message into a WAV next
  to the .rrd, logged as rr.AssetAudio at the topic's first packet (rerun 0.45 has no
  streaming audio component). Avata bag audio is MP3, decoded to PCM WAV with ffmpeg

Times come from the bag message timestamps (ns since epoch) on the `time` timeline.
"""

from __future__ import annotations

import bz2
import contextlib
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PureWindowsPath

import numpy as np
import psutil
import rerun as rr
from rosbags.rosbag1 import Reader
from rosbags.typesys import Stores, get_types_from_msg, get_typestore
from tqdm import tqdm

from thesis.mmaud.data import bag_status, mmaud_bags, sequence_filter
from thesis.paths import MMAUD_DATA_DIR, OUTPUT_DIR, join

# fallback output root for recordings (gitignored); when MMAUD_DATA_DIR is the
# external disk (D:\MMAUD), recordings go next to the bags there instead
REPLAY_OUTPUT_DIR = OUTPUT_DIR / "mmaud"

# ROS msg types the replayer knows how to map to Rerun; anything else is skipped
_MSG_IMAGE = "sensor_msgs/msg/Image"
_MSG_COMPRESSED_IMAGE = "sensor_msgs/msg/CompressedImage"
_MSG_POINTCLOUD2 = "sensor_msgs/msg/PointCloud2"
_MSG_POINTCLOUD = "sensor_msgs/msg/PointCloud"  # radar topics use PointCloud (Point32 channels)
_MSG_POSE_STAMPED = "geometry_msgs/msg/PoseStamped"
_MSG_TF = "tf2_msgs/msg/TFMessage"
_MSG_AUDIO = "audio_common_msgs/msg/AudioData"  # PCM chunks, or MP3 on Avata /audioN/audio
_MSG_LIVOX = ("livox_ros_driver/msg/CustomMsg", "livox_ros_driver2/msg/CustomMsg")


def _typestore(bag_msgdefs: dict[str, str] | None = None):
    """ROS1 Noetic typestore plus the bag's own msgdefs.

    Bags carry their full message definitions in the connection headers, so
    bag-specific types (tf2_msgs/TFMessage, audio_common_msgs/AudioData, the
    livox CustomMsg packets, ...) are registered from those, not hardcoded."""
    ts = get_typestore(Stores.ROS1_NOETIC)
    for typename, msgdef in (bag_msgdefs or {}).items():
        if typename not in ts.types:
            # undecodable custom type: its messages are skipped at log time
            with contextlib.suppress(Exception):
                ts.register(get_types_from_msg(msgdef, typename))
    return ts


def _bag_info_cache_root(bag_path: Path) -> Path:
    """Dataset root of a bag, for the cache location: the ancestor dir that contains
    `V1` or `V2_V3` (i.e. MMAUD_DATA_DIR), resolved from the bag path itself so tests
    with a monkeypatched data dir never touch the real external disk."""
    p = bag_path.resolve()
    for i, part in enumerate(p.parts):
        if part in ("V1", "V2_V3"):
            return Path(*p.parts[:i])
    return p.parent  # bag not under a V1/V2_V3 root: cache next to the bag


def _bag_info_cache_path(path: Path) -> Path:
    """JSON cache file for a bag's `bag_info()` result, under `<root>/replay/.cache/`."""
    import hashlib

    p = path.resolve()
    key = hashlib.sha256(str(p).encode()).hexdigest()[:16]
    return _bag_info_cache_root(p) / "replay" / ".cache" / f"{p.name}.{key}.json"


def bag_info(path: str | Path) -> dict:
    """Topics, per-topic message counts and time range of a bag file.

    Returns {"path", "start_ns", "end_ns", "duration_s", "message_count",
    "topics": {topic: {"msgtype", "msgcount"}}}. Results are cached as JSON in
    `<MMAUD_DATA_DIR>/replay/.cache/`, keyed by bag path, size and mtime, because
    `Reader.open()` parses the whole index (~13 s per sensor bag) on every call."""
    import json

    p = Path(path)
    cache = _bag_info_cache_path(p)
    try:
        stat = p.stat()
        entry = json.loads(cache.read_text(encoding="utf-8"))
        if entry.get("size") == stat.st_size and entry.get("mtime_ns") == stat.st_mtime_ns:
            return entry["info"]
    except (OSError, ValueError, KeyError):
        pass
    with Reader(p) as reader:
        topics = {
            topic: {"msgtype": info.msgtype, "msgcount": info.msgcount}
            for topic, info in reader.topics.items()
        }
        info = {
            "path": str(path),
            "start_ns": reader.start_time,
            "end_ns": reader.end_time,
            "duration_s": reader.duration / 1e9,
            "message_count": reader.message_count,
            "topics": topics,
        }
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(
            json.dumps({"size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "info": info}),
            encoding="utf-8",
        )
    except OSError:
        pass  # cache is best-effort; never fail the call because of it
    return info


def sequence_bags(sequence: str | None = None) -> dict[str, list[str]]:
    """Dataset-relative bag files of a sequence, split by kind, keeping only bags
    that are complete on disk (`bag_status == "ok"`). Skipped bags are returned
    under "skipped" as (bag, status) so callers can print a clear message.

    Applies the saved selection when ``sequence`` is None; pass ``ALL`` for all
    sequences."""
    seq = sequence_filter(sequence)
    out: dict[str, list[str]] = {"rosbag": [], "ground_truth": [], "skipped": []}
    for kind in ("rosbag", "ground_truth"):
        for bag in mmaud_bags(seq, kind=kind):
            status = bag_status(bag)
            if status == "ok":
                out[kind].append(bag)
            else:
                out["skipped"].append((bag, status))
    return out


def _stamp_ns(stamp) -> int:
    return stamp.sec * 10**9 + stamp.nanosec


def _decode_image(msg, scale: float) -> np.ndarray:
    """sensor_msgs/Image or CompressedImage -> HxWx3 uint8 RGB array."""
    import cv2

    if msg.__msgtype__ == _MSG_COMPRESSED_IMAGE:
        arr = np.frombuffer(msg.data, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("could not decode CompressedImage")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    else:
        dtype = np.uint8 if "8" in msg.encoding else np.uint16
        channels = 3 if "rgb" in msg.encoding or "bgr" in msg.encoding else 1
        arr = np.frombuffer(msg.data, dtype=dtype)
        if arr.size != msg.height * msg.step // (2 if dtype == np.uint16 else 1):
            arr = arr[: msg.height * msg.width * channels]
        rgb = arr.reshape(msg.height, msg.width, channels)
        if "bgr" in msg.encoding:
            rgb = rgb[..., ::-1]
        if channels == 1:
            rgb = np.repeat(rgb, 3, axis=2)
    if scale != 1.0:
        new_size = (max(1, int(rgb.shape[1] * scale)), max(1, int(rgb.shape[0] * scale)))
        rgb = cv2.resize(rgb, new_size, interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(rgb)


def _pointcloud2(msg, stride: int) -> tuple[np.ndarray, np.ndarray | None]:
    """sensor_msgs/PointCloud2 -> (N,3) float32 positions and optional (N,) intensity."""
    fields = {f.name: f for f in msg.fields}
    if not {"x", "y", "z"} <= fields.keys():
        raise ValueError("PointCloud2 without x/y/z fields")
    offsets = [fields[k].offset for k in ("x", "y", "z")]
    n = msg.width * msg.height
    if stride > 1:
        n = (n + stride - 1) // stride
    buf = np.frombuffer(msg.data, dtype=np.uint8)
    step = msg.point_step
    usable = (len(buf) // step) * step
    points = np.lib.stride_tricks.as_strided(
        buf[:usable].view(np.uint8),
        shape=(usable // step, step),
        strides=(step, 1),
    )
    if stride > 1:
        points = points[::stride]
    xyz = np.stack(
        [points[:, off : off + 4].copy().view(np.float32).reshape(-1) for off in offsets], axis=1
    )
    intensity = None
    if "intensity" in fields:
        off = fields["intensity"].offset
        intensity = points[:, off : off + 4].copy().view(np.float32).reshape(-1)
    return xyz.astype(np.float32), (intensity.astype(np.float32) if intensity is not None else None)


def _pointcloud(msg, stride: int) -> tuple[np.ndarray, np.ndarray | None]:
    """sensor_msgs/PointCloud (Point32 channels) -> (N,3) float32 + optional intensity."""
    channels = {c.name: c for c in msg.channels}
    pts = np.array([(p.x, p.y, p.z) for p in msg.points], dtype=np.float32).reshape(-1, 3)
    if stride > 1:
        pts = pts[::stride]
    xyz = pts
    intensity = None
    if "intensity" in channels:
        intensity = np.array(msg.channels[channels["intensity"].name].values, dtype=np.float32)
        if stride > 1:
            intensity = intensity[::stride]
    return xyz, intensity


def _livox_custom(msg, stride: int) -> tuple[np.ndarray, np.ndarray | None]:
    """livox_ros_driver(2)/msg/CustomMsg -> (N,3) float32 + reflectivity.

    Drops all-zero (0,0,0) points first: 77-100% of livox points are zero padding,
    keeping them would bloat the recording and render as a dot at the origin."""
    pts = np.array([(p.x, p.y, p.z) for p in msg.points], dtype=np.float32).reshape(-1, 3)
    refl = np.array([p.reflectivity for p in msg.points], dtype=np.float32)
    nonzero = np.abs(pts).sum(axis=1) > 1e-6
    pts, refl = pts[nonzero], refl[nonzero]
    if stride > 1:
        pts, refl = pts[::stride], refl[::stride]
    return pts, refl  # empty when the message had no valid points (e.g. all-zero avia packets)


# ROS1 wire layout of one livox CustomPoint: uint32 offset_time, float32 x/y/z,
# uint8 reflectivity, uint8 tag, uint8 line (19 bytes packed)
_LIVOX_PT = np.dtype(
    [
        ("t", "<u4"),
        ("x", "<f4"),
        ("y", "<f4"),
        ("z", "<f4"),
        ("refl", "u1"),
        ("tag", "u1"),
        ("line", "u1"),
    ]
)
# expected msgdef field names, in wire order, for the fast path to apply
_LIVOX_MSG_FIELDS = ("header", "timebase", "point_num", "lidar_id", "rsvd", "points")
_LIVOX_POINT_FIELDS = ("offset_time", "x", "y", "z", "reflectivity", "tag", "line")


def _livox_layout_ok(msgdef_text: str) -> bool:
    """True when the msgdef matches the wire layout `_livox_raw` parses: the top-level
    fields in order, and a CustomPoint MSG block with the packed 19-byte fields."""
    lines = [ln.split("#", 1)[0].strip() for ln in msgdef_text.splitlines()]
    lines = [ln for ln in lines if ln]
    sep = next((i for i, ln in enumerate(lines) if ln.startswith("==")), None)
    if sep is None:
        return False
    top = lines[:sep]
    if tuple(ln.split()[-1] for ln in top) != _LIVOX_MSG_FIELDS:
        return False
    # find the CustomPoint block among the nested MSG sections
    blocks: dict[str, list[str]] = {}
    current: str | None = None
    for ln in lines[sep + 1 :]:
        if ln.startswith("MSG:"):
            current = ln.split(":", 1)[1].strip()
            blocks[current] = []
        elif current is not None:
            blocks[current].append(ln)
    pt_block = next((b for name, b in blocks.items() if name.endswith("CustomPoint")), None)
    if pt_block is None:
        return False
    return tuple(ln.split()[-1] for ln in pt_block) == _LIVOX_POINT_FIELDS


def _livox_raw(raw: bytes, stride: int) -> tuple[np.ndarray, np.ndarray]:
    """Parse the raw ROS1 bytes of a livox CustomMsg without deserialize_ros1.

    Layout: Header (uint32 seq, sec, nsec + string frame_id), uint64 timebase,
    uint32 point_num, uint8 lidar_id, uint8[3] rsvd, then uint32 count + packed
    19-byte CustomPoint records. Same output as `_livox_custom` on the deserialized
    message (zero points dropped, then strided)."""
    o = 12
    o += 4 + int.from_bytes(raw[o : o + 4], "little")  # frame_id
    o += 8 + 4 + 1 + 3
    n = int.from_bytes(raw[o : o + 4], "little")
    o += 4
    pts = np.frombuffer(raw, _LIVOX_PT, count=n, offset=o)
    nonzero = (np.abs(pts["x"]) + np.abs(pts["y"]) + np.abs(pts["z"])) > 1e-6
    pts = pts[nonzero][::stride]
    xyz = np.stack([pts["x"], pts["y"], pts["z"]], axis=1)
    return xyz, pts["refl"].astype(np.float32)


def _encode_jpeg(msg, image_scale: float, jpeg_quality: int) -> bytes:
    """Decode a raw sensor_msgs/Image, scale it and JPEG-encode it (pool worker body).

    Resize happens before the colour convert; for bgr8 the array goes to imencode
    directly (no flip to RGB and back), other encodings go through `_decode_image`."""
    import cv2

    if msg.encoding == "bgr8":
        img = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3)
        is_bgr = True
    else:
        img = _decode_image(msg, 1.0)  # RGB
        is_bgr = False
    if image_scale != 1.0:
        new_size = (
            max(1, int(img.shape[1] * image_scale)),
            max(1, int(img.shape[0] * image_scale)),
        )
        img = cv2.resize(img, new_size, interpolation=cv2.INTER_AREA)
    if not is_bgr:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
    if not ok:
        raise ValueError("cv2.imencode failed")
    return buf.tobytes()


class _JpegEncoder:
    """JPEG-encodes raw Image messages on a thread pool, logging in submission order.

    The deque of in-flight encodes is capped at 32 entries; when full the main thread
    waits for the oldest. Results are logged on the main thread (Rerun's time context is
    thread-local, so `set_time` must happen right before each `log`). With
    `workers=0` encoding happens inline, exactly as before."""

    def __init__(
        self,
        rec: rr.RecordingStream,
        workers: int,
        image_scale: float,
        jpeg_quality: int,
        flush: _FlushTracker | None = None,
        max_inflight: int = 32,
    ) -> None:
        self.rec = rec
        self.image_scale = image_scale
        self.jpeg_quality = jpeg_quality
        self.flush = flush
        self._deque: deque = deque()
        self._max = max_inflight
        if workers > 0:
            import cv2

            cv2.setNumThreads(1)  # keep OpenCV's threads from competing with the pools
            self._ex: ThreadPoolExecutor | None = ThreadPoolExecutor(workers)
        else:
            self._ex = None

    def submit(self, entity: str, ts_ns: int, msg) -> None:
        if self._ex is None:
            jpeg = _encode_jpeg(msg, self.image_scale, self.jpeg_quality)
            self._log(entity, ts_ns, jpeg)
            return
        while len(self._deque) >= self._max:
            self._log_next()
        fut = self._ex.submit(_encode_jpeg, msg, self.image_scale, self.jpeg_quality)
        self._deque.append((entity, ts_ns, fut, msg))

    def _log_next(self) -> None:
        entity, ts_ns, fut, msg = self._deque.popleft()
        try:
            jpeg = fut.result()
        except Exception:
            jpeg = None  # encode failed: fall back to the raw frame, as the inline path does
        if jpeg is not None:
            self._log(entity, ts_ns, jpeg)
        else:
            rgb = _decode_image(msg, self.image_scale)
            self.rec.set_time("time", timestamp=np.datetime64(ts_ns, "ns"))
            self.rec.log(entity, rr.Image(rgb))
            if self.flush is not None:
                self.flush.add(rgb.nbytes)

    def _log(self, entity: str, ts_ns: int, jpeg: bytes) -> None:
        self.rec.set_time("time", timestamp=np.datetime64(ts_ns, "ns"))
        self.rec.log(entity, rr.EncodedImage(contents=jpeg, media_type="image/jpeg"))
        if self.flush is not None:
            self.flush.add(len(jpeg))

    def drain(self) -> None:
        while self._deque:
            self._log_next()

    def close(self) -> None:
        self.drain()
        if self._ex is not None:
            self._ex.shutdown(wait=True)


def _convert(
    topic: str,
    msg,
    *,
    point_stride: int,
    image_scale: float,
    image_jpeg: bool,
    jpeg_quality: int,
    raw: bytes | None = None,
    msgtype: str | None = None,
) -> list[tuple[str, str, object]]:
    """Convert one ROS message to (entity, kind, payload) log records.

    kind is "audio" (payload = PCM bytes), "jpeg" (JPEG bytes), "image" (HxWx3 uint8),
    "points" ((xyz, intensity|None)) or "pose" ((position, quaternion)); TF expands to
    one ("tf/<child>", "transform", ...) record per transform. Empty results mean nothing
    to log (undecodable or all-zero livox message)."""
    mtype = msg.__msgtype__ if msg is not None else msgtype
    entity = topic.strip("/")
    if mtype == _MSG_AUDIO:
        return [(entity, "audio", bytes(msg.data))]
    if mtype in (_MSG_IMAGE, _MSG_COMPRESSED_IMAGE):
        if image_jpeg and mtype == _MSG_IMAGE:
            try:
                return [(entity, "jpeg", _encode_jpeg(msg, image_scale, jpeg_quality))]
            except Exception:
                pass  # fall back to the raw frame
        return [(entity, "image", _decode_image(msg, image_scale))]
    if mtype in (_MSG_POINTCLOUD2, _MSG_POINTCLOUD, *_MSG_LIVOX):
        if mtype == _MSG_POINTCLOUD2:
            xyz, intensity = _pointcloud2(msg, point_stride)
        elif mtype == _MSG_POINTCLOUD:
            xyz, intensity = _pointcloud(msg, 1)
        elif raw is not None:
            xyz, intensity = _livox_raw(raw, 1 if topic == "/livox_avia/lidar" else point_stride)
        elif topic == "/livox_avia/lidar":
            xyz, intensity = _livox_custom(msg, 1)
        else:
            xyz, intensity = _livox_custom(msg, point_stride)
        if len(xyz) == 0:
            return []
        return [(entity, "points", (xyz, intensity))]
    if mtype == _MSG_POSE_STAMPED:
        p, q = msg.pose.position, msg.pose.orientation
        return [
            (entity, "pose", (p, q)),
            (entity + "/track", "track", (p.x, p.y, p.z)),
        ]
    if mtype == _MSG_TF:
        out = []
        for tf in msg.transforms:
            t, r = tf.transform.translation, tf.transform.rotation
            child = tf.child_frame_id.strip("/") or "unknown"
            out.append(
                (
                    f"tf/{child}",
                    "transform",
                    (
                        [t.x, t.y, t.z],
                        [r.x, r.y, r.z, r.w],
                        tf.header.frame_id.strip("/") or None,
                        child,
                    ),
                )
            )
        return out
    return []


def _log_records(
    rec: rr.RecordingStream,
    records: list[tuple[str, str, object]],
    flush: _FlushTracker | None,
) -> None:
    """Log converted records on the current time; the caller sets `time` once per message."""
    for entity, kind, payload in records:
        if kind == "jpeg":
            rec.log(entity, rr.EncodedImage(contents=payload, media_type="image/jpeg"))
            if flush is not None:
                flush.add(len(payload))
        elif kind == "image":
            rec.log(entity, rr.Image(payload))
            if flush is not None:
                flush.add(payload.nbytes)
        elif kind == "points":
            xyz, intensity = payload
            colors = None
            if intensity is not None and len(intensity) > 0:
                lo, hi = float(intensity.min()), float(intensity.max())
                norm = (intensity - lo) / (hi - lo) if hi > lo else np.zeros_like(intensity)
                gray = (norm * 255).astype(np.uint8)
                colors = np.stack(
                    [gray, np.zeros_like(gray), 255 - gray, np.full_like(gray, 255)], axis=1
                )
            rec.log(entity, rr.Points3D(xyz, colors=colors))
            if flush is not None:
                flush.add(xyz.nbytes + (colors.nbytes if colors is not None else 0))
        elif kind == "pose":
            p, q = payload
            rec.log(
                entity, rr.Transform3D(translation=[p.x, p.y, p.z], quaternion=[q.x, q.y, q.z, q.w])
            )
        elif kind == "track":
            rec.log(entity, rr.Points3D([list(payload)]))
        elif kind == "transform":
            t, q, parent, child = payload
            rec.log(
                entity,
                rr.Transform3D(translation=t, quaternion=q, parent_frame=parent, child_frame=child),
            )


def _log_message(
    rec: rr.RecordingStream,
    topic: str,
    msg,
    ts_ns: int,
    point_stride: int,
    image_scale: float,
    image_jpeg: bool = False,
    jpeg_quality: int = 90,
    prof: _Profiler | None = None,
    flush: _FlushTracker | None = None,
    raw: bytes | None = None,
    msgtype: str | None = None,
    jpeg_encoder: _JpegEncoder | None = None,
    audio_writer: _AudioWriter | None = None,
) -> None:
    """Convert one ROS message and log it at `ts_ns`; audio goes to the WAV writer,
    JPEG frames may go through the encoder pool, and `prof` times conversion vs rec.log."""
    t0 = time.perf_counter()
    entity = topic.strip("/")
    if (
        image_jpeg
        and jpeg_encoder is not None
        and (msg is not None and msg.__msgtype__ == _MSG_IMAGE)
    ):
        # hand the frame to the encoder pool; it logs in order with its own set_time
        jpeg_encoder.submit(entity, ts_ns, msg)
        if prof is not None:
            prof._tick(f"convert {topic}", time.perf_counter() - t0)
            prof.count(topic)
        return
    records = _convert(
        topic,
        msg,
        point_stride=point_stride,
        image_scale=image_scale,
        image_jpeg=image_jpeg,
        jpeg_quality=jpeg_quality,
        raw=raw,
        msgtype=msgtype,
    )
    if audio_writer is not None:
        for _e, kind, payload in records:
            if kind == "audio":
                audio_writer.append(topic, payload, ts_ns)
        records = [(e, k, p) for e, k, p in records if k != "audio"]
    rec.set_time("time", timestamp=np.datetime64(ts_ns, "ns"))  # exact ns, no float round-trip
    log_time = 0.0
    if records:
        tl0 = time.perf_counter()
        _log_records(rec, records, flush)
        log_time = time.perf_counter() - tl0
    _finish(prof, topic, t0, log_time)


def _finish(prof: _Profiler | None, topic: str, t0: float, log_time: float) -> None:
    """Close out one profiled message: conversion time plus the `rec.log` time."""
    if prof is None:
        return
    now = time.perf_counter()
    prof._tick(f"convert {topic}", now - log_time - t0)
    prof._tick("rec.log", log_time)
    prof.count(topic)


class _FlushTracker:
    """Counts bytes handed to `rec.log` and calls the blocking `rec.flush()` every
    ~256 MB, so rerun's internal send buffer cannot grow unbounded on fast producers
    (with rr.save the writer drains asynchronously; without a flush RSS balloons)."""

    def __init__(self, rec: rr.RecordingStream, every_mb: float = 256.0) -> None:
        self.rec = rec
        self.every = every_mb * 1e6
        self.since_flush = 0
        self.flushes = 0

    def add(self, nbytes: int) -> None:
        self.since_flush += nbytes
        if self.since_flush >= self.every:
            self.rec.flush()
            self.flushes += 1
            self.since_flush = 0

    def drain(self) -> None:
        if self.since_flush > 0:
            self.rec.flush()
            self.flushes += 1
            self.since_flush = 0


# topics excluded by default: /tf (frame tree, useful for calibration only, ~272 MB
# per 2 s of dynamic transforms), /rosout (logger noise), and /audio* (the same PCM
# already ships as V2_V3/audio/<seq>/*.wav on disk; the bag audio is 63% of all
# messages but 0.02% of the bytes, and costs a deserialize per message)
DEFAULT_EXCLUDED_TOPICS = ("/tf", "/rosout")
DEFAULT_EXCLUDED_PREFIXES = ("/audio",)


def _topic_selected(topic: str, topic_set: set[str] | None, excluded: set[str]) -> bool:
    """Topic filter: explicit ``topic_set`` wins; else exclude the default topics
    (exact or child path) and prefixes."""
    if topic_set is not None:
        return topic in topic_set
    return not any(topic == x or topic.startswith(x + "/") for x in excluded) and not any(
        topic.startswith(x) for x in DEFAULT_EXCLUDED_PREFIXES
    )


class _Profiler:
    """Accumulates wall-clock time per pipeline stage and peak RSS while recording.

    Timed stages: waiting for the next `reader.messages()` item, prefetcher
    `schedule()`+`apply_done()`, `deserialize_ros1`, per-topic conversion (decoded
    inside `_log_message`) and `rec.log`. Peak RSS is sampled from a watchdog thread
    every ~1 s; per-topic logged-message counts are kept alongside."""

    def __init__(self) -> None:
        self.times: dict[str, float] = {}
        self.topic_counts: dict[str, int] = {}
        self.peak_rss = 0
        self.rate_samples: list[tuple[float, float]] = []  # (pct of total, msg/s)
        self._total = 0
        self._stop = threading.Event()

    def _tick(self, stage: str, dt: float) -> None:
        self.times[stage] = self.times.get(stage, 0.0) + dt

    def count(self, topic: str) -> None:
        self.topic_counts[topic] = self.topic_counts.get(topic, 0) + 1

    def set_total(self, total: int) -> None:
        self._total = total

    def sample_rate(self, logged: int, rate: float) -> None:
        """Record a rolling msg/s sample at the current progress fraction."""
        if self._total:
            self.rate_samples.append((logged / self._total, rate))

    def _watch_rss(self) -> None:
        proc = psutil.Process()
        while not self._stop.is_set():
            self.peak_rss = max(self.peak_rss, proc.memory_info().rss)
            self._stop.wait(1.0)

    def __enter__(self) -> _Profiler:
        self._thread = threading.Thread(target=self._watch_rss, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join()
        proc = psutil.Process()
        self.peak_rss = max(self.peak_rss, proc.memory_info().rss)

    def _rate_at(self, frac: float) -> float | None:
        """Mean msg/s of the samples closest to `frac` of the run (within 2%)."""
        near = [r for f, r in self.rate_samples if abs(f - frac) <= 0.02]
        return sum(near) / len(near) if near else None

    def report(self, total_msgs: int, wall_s: float) -> None:
        print("\n--- profile ---")
        print(
            f"wall time: {wall_s:.1f} s   messages: {total_msgs:,}   "
            f"rate: {total_msgs / wall_s if wall_s else 0:.1f} msg/s   "
            f"peak RSS: {self.peak_rss / 1e9:.2f} GB"
        )
        r10, r90 = self._rate_at(0.10), self._rate_at(0.90)
        print(f"  msg/s at 10%: {r10:.0f}   at 90%: {r90:.0f}" if r10 and r90 else "")
        for stage, secs in sorted(self.times.items(), key=lambda kv: -kv[1]):
            print(f"  {stage:28s} {secs:8.1f} s")
        print("  logged messages per topic:")
        for topic, count in sorted(self.topic_counts.items(), key=lambda kv: -kv[1]):
            print(f"    {topic:45s} {count:>8,}")


class _Prefetcher:
    """Background bz2 chunk prefetcher for one open rosbags Reader.

    rosbags decompresses a chunk on first access, single-threaded (~30 MB/s out, GIL-bound
    bz2); MMAUD bags are bz2, so streaming is decompression-bound. bz2 releases the GIL,
    so a thread pool scales it (measured 25 s -> 2.2 s for 40 chunks at 8 workers).

    Workers do the disk read too, each with its own file handle, so `schedule()` on the
    main thread only submits work. `ahead` bounds *every* chunk held in memory (pending
    futures plus patched decompressed buffers), so a full-bag run cannot accumulate the
    whole decompressed bag in RSS. Patched chunks get `datasize=0`: rosbags' `messages()`
    seeks and reads `datasize` bytes before calling the decompressor, so this stops the
    duplicate read of the compressed bytes; the real size is restored on eviction."""

    def __init__(
        self,
        reader: Reader,
        conns: list,
        workers: int = 8,
        ahead: int = 128,
        start_ns: int | None = None,
        stop_ns: int | None = None,
    ):
        self.reader = reader
        self.conn_ids = {c.id for c in conns}
        self.workers = workers
        self.ahead = ahead
        # only chunks that actually overlap the [start_ns, stop_ns) window: with a
        # --duration window this skips pre-decompressing the rest of the bag
        positions = {
            e.chunk_pos
            for cid in self.conn_ids
            for e in reader.indexes.get(cid, [])
            if (start_ns is None or e.time >= start_ns) and (stop_ns is None or e.time < stop_ns)
        }
        # chunk_infos carry per-chunk time ranges: drop chunks wholly outside the window
        if start_ns is not None or stop_ns is not None:
            chunk_times = {c.pos: (c.start_time, c.end_time) for c in reader.chunk_infos}
            positions = {
                p
                for p in positions
                if p in chunk_times
                and (start_ns is None or chunk_times[p][1] >= start_ns)
                and (stop_ns is None or chunk_times[p][0] < stop_ns)
            }
        self._positions = sorted(positions)
        self._cursor = 0  # next position index to schedule
        self._ex = ThreadPoolExecutor(workers)
        self._pending: dict[int, object] = {}  # chunk_pos -> Future of decompressed bytes
        self._patched: set[int] = set()  # chunk positions with a cached decompressed buffer
        self._tls = threading.local()  # per-worker file handle
        self._handles: list = []  # opened handles, closed in close()
        self._sizes: dict[int, int] = {}  # chunk_pos -> real datasize while patched to 0
        self._stream_pos = -1  # highest chunk position the stream has reached
        assert reader.bio is not None

    def _load(self, datapos: int, datasize: int) -> bytes:
        """Read + decompress one chunk in a worker thread (own file handle per thread)."""
        f = getattr(self._tls, "f", None)
        if f is None:
            f = self._tls.f = open(self.reader.path, "rb")  # noqa: SIM115 (closed in close())
            self._handles.append(f)
        f.seek(datapos)
        return bz2.decompress(f.read(datasize))

    def schedule(self) -> None:
        """Queue decompression so that at most `ahead` chunks are held (main thread).

        Held = pending futures + patched decompressed buffers, so finished chunks count
        against the window too and get evicted as the stream passes them. Each scheduled
        chunk is patched *immediately* with a decompressor that waits for the worker's
        future, so rosbags' `messages()` can never decompress the same chunk again on the
        main thread while a worker is doing the same work (duplicate decompression)."""
        # _pending and _patched hold the same positions (patched on submit), so count
        # the union once; eviction removes from both
        held = len(set(self._pending) | self._patched)
        while held < self.ahead and self._cursor < len(self._positions):
            pos = self._positions[self._cursor]
            self._cursor += 1
            chunk = self.reader.chunks[pos]
            if chunk.decompressor is not bz2.decompress:
                continue  # already prefetched
            fut = self._ex.submit(self._load, chunk.datapos, chunk.datasize)
            self._pending[pos] = fut
            self._sizes[pos] = chunk.datasize
            self.reader.chunks[pos] = chunk._replace(
                decompressor=lambda _data, _fut=fut: _fut.result(), datasize=0
            )
            self._patched.add(pos)
            held += 1

    def apply_done(self) -> None:
        """Release finished futures (main thread only); chunks stay patched on their
        wait-for-future decompressor, so no duplicate decompression can happen. Buffers
        are released once the stream moves past a chunk, in `_evict_past()`."""
        for pos in [p for p, f in self._pending.items() if f.done()]:
            fut = self._pending.pop(pos)
            raw = fut.result()
            chunk = self.reader.chunks[pos]
            # swap the wait-for-future decompressor for one serving the finished bytes
            self.reader.chunks[pos] = chunk._replace(
                decompressor=lambda _data, _raw=raw: _raw, datasize=0
            )
        self._evict_past()

    def _evict_past(self) -> None:
        """Drop decompressed buffers for chunks the stream has already passed.

        `messages()` walks index entries in time order and re-reads only the current
        chunk (`current_chunk[0]` = current chunk *position*, an index into
        `reader.chunks`, not a byte offset). A patched chunk is past when its position
        is below the cursor: restore the real datasize and the bz2 decompressor, and
        drop the future/buffer."""
        # evict by stream order: track the highest chunk position the stream has reached
        # (rosbags' current_chunk[0] is that chunk's byte offset, and chunk positions
        # are increasing offsets, so pos < current means "already passed")
        current = self.reader.current_chunk[0]
        self._stream_pos = max(self._stream_pos, current)
        # a patched chunk is past when the stream has moved to a later chunk; chunk
        # positions are increasing byte offsets, and current is the current offset
        for pos in [p for p in self._patched if p < self._stream_pos]:
            chunk = self.reader.chunks[pos]
            datasize = self._sizes.pop(pos, chunk.datasize)
            self.reader.chunks[pos] = chunk._replace(decompressor=bz2.decompress, datasize=datasize)
            self._patched.discard(pos)
            self._pending.pop(pos, None)  # future already consumed by the patched decompressor

    def close(self) -> None:
        for fut in self._pending.values():
            fut.cancel()
        self._ex.shutdown(wait=False, cancel_futures=True)
        for f in self._handles:
            with contextlib.suppress(Exception):
                f.close()


def record(
    bags: list[str | Path],
    output: str | Path,
    *,
    topics: list[str] | None = None,
    start: float | None = None,
    duration: float | None = None,
    max_msgs: int | None = None,
    point_stride: int = 1,
    image_scale: float = 1.0,
    image_jpeg: bool = False,
    jpeg_quality: int = 90,
    spawn: bool = False,
    prefetch_workers: int = 8,
    prefetch_ahead: int = 64,
    attach_wavs: bool = True,
    profile: bool = False,
    jpeg_workers: int = 4,
    low_priority: bool = True,
) -> Path:
    # low_priority defaults True (below-normal, the documented standard); pass
    # low_priority=False (CLI --normal-priority) to opt into normal priority
    """Record the given bag files (dataset-relative or local paths) into one .rrd.

    ``topics`` filters by topic name (None = all except `DEFAULT_EXCLUDED_TOPICS` and the
    `/audio*` prefix); ``start``/``duration`` are seconds
    relative to the earliest bag start; ``max_msgs`` caps total messages (smoke tests).
    ``image_jpeg`` logs raw Image messages as JPEG (much smaller .rrd, faster encode).
    Returns the written .rrd path. With ``spawn=True`` also opens the Rerun viewer."""
    paths = [join(MMAUD_DATA_DIR, b) if not Path(b).is_absolute() else Path(b) for b in bags]
    paths = [p for p in paths if p.is_file()]
    if not paths:
        raise FileNotFoundError(f"no readable bag files among {bags}")

    # topics=None -> all except the default exclusions; explicit list -> exactly those
    # (so /tf or /audio1/audio can be included for calibration/audio recordings)
    topic_set = set(topics) if topics is not None else None
    excluded = set() if topics is not None else set(DEFAULT_EXCLUDED_TOPICS)

    def _selected(c) -> bool:
        return _topic_selected(c.topic, topic_set, excluded)

    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    # long builds must not hog the machine: below-normal priority where supported
    # (Windows: BELOW_NORMAL_PRIORITY_CLASS; Unix: nice +5); --normal-priority opts out.
    # A/B numbers on hybrid CPUs: docs/benchmarks.md
    if low_priority:
        if sys.platform == "win32":
            import ctypes

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
            kernel32.SetPriorityClass.restype = ctypes.c_int
            kernel32.GetCurrentProcess.restype = ctypes.c_void_p
            ok = kernel32.SetPriorityClass(
                kernel32.GetCurrentProcess(),
                0x4000,  # BELOW_NORMAL_PRIORITY_CLASS
            )
            if not ok:
                print("warning: SetPriorityClass(BELOW_NORMAL) failed, staying at normal priority")
        else:
            import os

            with contextlib.suppress(Exception):
                os.nice(5)
    rec = rr.RecordingStream(application_id="mmaud-replay")
    rr.save(out, recording=rec)
    # shortcut: interrupting (Ctrl+C) leaves a partial .rrd at the expected path with no
    # marker and no resume; upgrade to write <name>.rrd.partial + rename on success (and
    # optionally checkpoint per bag for resume) if interrupted builds become a problem

    # open each bag exactly once: Reader.open() parses the whole index byte-by-byte
    # (~13 s per open on a 12-55 GB bag), so re-opening per pass dominated the runtime
    readers = [Reader(p) for p in paths]
    for r in readers:
        r.open()
    audio_writer = _AudioWriter(out)  # stream /audio* chunks to WAV files
    try:
        msgdefs: dict[str, str] = {}
        for reader in readers:
            for conn in reader.connections:
                text = getattr(conn.msgdef, "text", None) or getattr(conn.msgdef, "data", "")
                if text:
                    msgdefs[conn.msgtype] = text
        ts = _typestore(msgdefs)

        # connections whose msgdef matches the livox CustomMsg wire layout get the
        # numpy fast path (raw bytes instead of deserialize_ros1); on mismatch warn and
        # fall back to the generic deserialized path for that connection
        raw_livox: dict[int, str] = {}  # conn id -> msgtype, for fast-path connections
        for reader in readers:
            for conn in reader.connections:
                text = getattr(conn.msgdef, "text", None) or getattr(conn.msgdef, "data", "")
                if conn.msgtype in _MSG_LIVOX and text and _livox_layout_ok(text):
                    raw_livox[conn.id] = conn.msgtype
                elif conn.msgtype in _MSG_LIVOX:
                    print(
                        f"warning: {conn.topic} msgdef does not match the livox wire "
                        "layout; using the slow deserialize path for it"
                    )

        start_ns = min(r.start_time for r in readers)
        stop_ns = None
        if start is not None:
            start_ns = start_ns + int(start * 1e9)
        if duration is not None:
            stop_ns = start_ns + int(duration * 1e9)

        # total in-window message count across the selected bags, for the tqdm bar
        # (index entries are per message, so this is exact, not the bag-wide msgcount)
        total = 0
        for reader in readers:
            conns = [c for c in reader.connections if _selected(c)]
            ids = {c.id for c in conns}
            total += sum(
                1
                for cid, entries in reader.indexes.items()
                if cid in ids
                for e in entries
                if (start_ns is None or e.time >= start_ns)
                and (stop_ns is None or e.time < stop_ns)
            )
        if max_msgs is not None:
            total = min(total, max_msgs)

        logged = 0
        wall_start = time.perf_counter()
        prof = _Profiler() if profile else None
        if prof is not None:
            prof.set_total(total)
        flush = _FlushTracker(rec)
        jpeg_enc = (
            _JpegEncoder(rec, jpeg_workers, image_scale, jpeg_quality, flush)
            if image_jpeg and jpeg_workers > 0
            else None
        )
        with (
            prof or contextlib.nullcontext(),
            tqdm(total=total, unit="msg", desc=f"recording {out.name}") as bar,
        ):
            rate_start, rate_msgs = time.perf_counter(), 0
            for reader in readers:
                conns = [c for c in reader.connections if _selected(c)]
                pf = _Prefetcher(
                    reader,
                    conns,
                    workers=prefetch_workers,
                    ahead=prefetch_ahead,
                    start_ns=start_ns,
                    stop_ns=stop_ns,
                )
                pf.schedule()
                try:
                    t_next = time.perf_counter()
                    for conn, ts_ns, raw in reader.messages(
                        connections=conns, start=start_ns, stop=stop_ns
                    ):
                        t_msg = time.perf_counter()
                        if prof is not None:
                            prof._tick("reader.messages wait", t_msg - t_next)
                        pf.apply_done()  # patch finished chunks, keep window full
                        pf.schedule()
                        t_pf = time.perf_counter()
                        if prof is not None:
                            prof._tick("prefetch apply+schedule", t_pf - t_msg)
                        if conn.id in raw_livox:
                            msg = None
                            if prof is not None:
                                prof._tick("deserialize_ros1", time.perf_counter() - t_pf)
                        else:
                            try:
                                msg = ts.deserialize_ros1(raw, conn.msgtype)
                            except Exception:
                                if prof is not None:
                                    prof._tick("deserialize_ros1", time.perf_counter() - t_pf)
                                continue  # undecodable custom type: skip
                            if prof is not None:
                                prof._tick("deserialize_ros1", time.perf_counter() - t_pf)
                        _log_message(
                            rec,
                            conn.topic,
                            msg,
                            ts_ns,
                            point_stride,
                            image_scale,
                            image_jpeg=image_jpeg,
                            jpeg_quality=jpeg_quality,
                            prof=prof,
                            flush=flush,
                            raw=raw if conn.id in raw_livox else None,
                            msgtype=raw_livox.get(conn.id),
                            jpeg_encoder=jpeg_enc,
                            audio_writer=audio_writer,
                        )
                        t_next = time.perf_counter()
                        logged += 1
                        rate_msgs += 1
                        bar.update(1)
                        now = time.perf_counter()
                        if now - rate_start >= 1.0:
                            cur_rate = rate_msgs / (now - rate_start)
                            bar.set_postfix(rate=f"{cur_rate:.0f} msg/s")
                            if prof is not None:
                                prof.sample_rate(logged, cur_rate)
                            rate_start, rate_msgs = now, 0
                        if max_msgs is not None and logged >= max_msgs:
                            bar.close()
                            print(f"max_msgs={max_msgs} reached, stopping")
                            if jpeg_enc is not None:
                                jpeg_enc.close()
                            flush.drain()
                            audio_writer.finish(rec)
                            if prof is not None:
                                prof.report(logged, time.perf_counter() - wall_start)
                            if spawn:
                                rr.spawn(recording=rec)
                            return out
                finally:
                    pf.close()
        flush.drain()
        audio_writer.finish(rec)  # before the finally: needs the temp MP3 files alive
    finally:
        audio_writer.close()  # close WAV/temp handles and drop the temp dir even on failure
        for r in readers:
            r.close()
    if jpeg_enc is not None:
        jpeg_enc.close()
    if attach_wavs:
        _attach_wavs(rec, paths, start_ns)
    if prof is not None:
        prof.report(logged, time.perf_counter() - wall_start)
    print(f"recorded {logged:,} messages from {len(paths)} bag(s) -> {out}")
    # warn when the recording exceeds half of physical RAM; the viewer drops the
    # oldest data above its memory limit, so a too-big .rrd shows gaps when scrubbing
    try:
        size = out.stat().st_size
        half_ram = psutil.virtual_memory().total / 2
        if size > half_ram:
            print(
                f"warning: {out.name} is {size / 1e9:.1f} GB, over half of physical RAM "
                f"({half_ram / 1e9:.1f} GB); the viewer may drop old data. Consider "
                "--image-jpeg, --image-scale or a shorter --duration."
            )
    except OSError:
        pass
    if spawn:
        rr.spawn(recording=rec)
    return out


# MPEG audio bitrate tables kbps per 4-bit header index, per version bits; index 0 and
# 15 are bad. Layer III only. Sample rates per version bits, index 3 is bad.
_BITRATES = {
    0b11: (None, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, None),  # MPEG 1
    0b10: (None, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160, None),  # MPEG 2
    0b00: (None, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160, None),  # MPEG 2.5
}
_SAMPLERATES = {
    0b11: (44100, 48000, 32000, None),  # MPEG 1
    0b10: (22050, 24000, 16000, None),  # MPEG 2
    0b00: (11025, 12000, 8000, None),  # MPEG 2.5
}


def _mp3_frame_header(data: bytes, offset: int = 0) -> tuple[int, int] | None:
    """(frame_length, samplerate) of the MPEG Layer III frame at `offset`, or None
    when the bytes there are not a valid frame header. Frame length is
    144 * bitrate / samplerate + padding for MPEG 1, 72 * ... for MPEG 2/2.5."""
    if offset + 4 > len(data) or data[offset] != 0xFF or data[offset + 1] & 0xE0 != 0xE0:
        return None
    version = (data[offset + 1] >> 3) & 0x03
    layer = (data[offset + 1] >> 1) & 0x03
    if version == 0x01 or layer != 0x01:  # version 01 and layer 00 are reserved
        return None
    bitrate = _BITRATES[version][(data[offset + 2] >> 4) & 0x0F]
    samplerate = _SAMPLERATES[version][(data[offset + 2] >> 2) & 0x03]
    if bitrate is None or samplerate is None:
        return None
    padding = (data[offset + 2] >> 1) & 0x01
    coefficient = 144 if version == 0b11 else 72
    return coefficient * bitrate * 1000 // samplerate + padding, samplerate


def _is_mp3(data: bytes) -> bool:
    """True when the first bytes are a valid MPEG Layer III frame header (Avata bags
    start FF FB 84 64: MPEG 1, Layer III, 112 kbps, 48 kHz); a bare sync word is not
    enough, PCM audio can contain such byte pairs by chance."""
    return _mp3_frame_header(data, 0) is not None


class _AudioWriter:
    """Streams one audio topic's chunks straight into a file on disk instead of
    buffering them all in RAM (~2.8 GB per hour of bag at 48 kHz stereo 16-bit).

    One open handle per topic, created on the topic's first message (the first
    chunk decides PCM vs MP3 via `_is_mp3`). PCM chunks go straight into the WAV;
    MP3 chunks (Avata) go into a temp .mp3 next to the output and are decoded to
    the final WAV by `finish()`. `close()` deterministically closes every handle
    and removes the temp dir, even when record processing fails mid-way."""

    def __init__(self, out: Path) -> None:
        self.out = out
        self._stack = contextlib.ExitStack()  # wave writers + MP3 temp handles
        # topic -> (handle, wav_path, first_ns, kind); kind is "pcm" or "mp3", decided
        # by the first chunk, so finish() never re-detects from file existence
        self._writers: dict[str, tuple] = {}
        # temp files live next to the output (same disk as the multi-GB .rrd),
        # not on the repo/system temp drive
        self._tmpdir = Path(tempfile.mkdtemp(prefix=".mmaud_mp3_", dir=out.parent))
        self._stack.callback(shutil.rmtree, self._tmpdir, True)

    def append(self, topic: str, data: bytes, ts_ns: int) -> None:
        import wave

        entry = self._writers.get(topic)
        if entry is None:
            name = topic.strip("/").replace("/", "_")
            wav_path = self.out.with_name(f"{self.out.stem}_{name}.wav")
            if _is_mp3(data):
                kind = "mp3"
                handle = self._stack.enter_context(
                    open(self._tmpdir / f"{name}.mp3", "wb")  # noqa: SIM115 (ExitStack closes it)
                )
            else:
                kind = "pcm"
                w = wave.open(str(wav_path), "wb")  # noqa: SIM115 (ExitStack closes it)
                w.setnchannels(2)
                w.setsampwidth(2)
                w.setframerate(48000)
                handle = self._stack.enter_context(w)
            entry = (handle, wav_path, ts_ns, kind)
            self._writers[topic] = entry
        handle, _path, _first_ns, kind = entry
        if kind == "pcm":
            handle.writeframes(data)
        else:
            handle.write(data)

    def finish(self, rec: rr.RecordingStream) -> None:
        """Close all handles, decode MP3 temps into the final WAVs, and log each as
        AssetAudio at the topic's first packet timestamp."""
        for topic, (handle, wav_path, first_ns, kind) in self._writers.items():
            handle.close()
            if kind == "mp3":
                _mp3_to_wav(self._tmpdir / f"{topic.strip('/').replace('/', '_')}.mp3", wav_path)
            rec.set_time("time", timestamp=np.datetime64(first_ns, "ns"))
            rec.log(topic.strip("/") + "/audio", rr.AssetAudio(path=wav_path))
            print(f"  audio {topic} -> {wav_path.name} ({wav_path.stat().st_size / 1e6:.1f} MB)")
        self.close()  # release handles and the temp dir; the finally in record() repeats this safely

    def close(self) -> None:
        """Close every open handle and remove the temp dir; safe to call twice."""
        self._writers.clear()
        self._stack.close()


def _mp3_to_wav(mp3_path: Path, wav_path: Path) -> None:
    """Decode an MP3 stream to a 48 kHz stereo 16-bit WAV with the system ffmpeg.

    Bounded memory: ffmpeg streams from the temp file, nothing is held in RAM.
    The decode goes to a staged file that replaces the final WAV only on success,
    so a failed decode never truncates an existing good WAV. Raises on a missing
    ffmpeg or a failed decode."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError(
            f"audio topic is MP3 ({mp3_path.name}) but ffmpeg is not on PATH; "
            "install ffmpeg to decode bag audio to WAV"
        )
    staged = wav_path.with_name(wav_path.name + ".part.wav")
    proc = subprocess.run(
        [
            ffmpeg,
            "-xerror",
            "-i",
            str(mp3_path),
            "-ar",
            "48000",
            "-ac",
            "2",
            "-c:a",
            "pcm_s16le",
            "-f",
            "wav",
            "-y",
            str(staged),
        ],
        capture_output=True,
    )
    if proc.returncode != 0 or not staged.is_file() or staged.stat().st_size <= 44:
        staged.unlink(missing_ok=True)
        raise RuntimeError(
            f"ffmpeg failed to decode {mp3_path.name}: {proc.stderr.decode(errors='replace')[-500:]}"
        )
    os.replace(staged, wav_path)


def _sequence_wavs(bag_paths: list[Path]) -> list[tuple[str, Path]]:
    """On-disk audio WAVs matching the given bags: `V2_V3/rosbag/m30s2.bag` ->
    `V2_V3/audio/m30s2/*.wav` under MMAUD_DATA_DIR. Returns (entity, path) pairs;
    V1 audio is in the bags, not in standalone WAVs published with the dataset."""
    out = []
    seen: set[Path] = set()
    for bag in bag_paths:
        parts = PureWindowsPath(str(bag)).parts
        # Only V2_V3 has published standalone WAVs.
        if len(parts) < 3 or parts[-3] != "V2_V3" or parts[-2] != "rosbag":
            continue
        seq = PureWindowsPath(parts[-1]).stem  # m30s2.bag -> m30s2 (also m3e.bag)
        audio_dir = join(MMAUD_DATA_DIR, f"V2_V3/audio/{seq}")
        if not audio_dir.is_dir():
            continue
        for wav in sorted(audio_dir.glob("*.wav")):
            if wav not in seen:
                seen.add(wav)
                out.append((f"audio/{seq}/{wav.stem}", wav))
    return out


def _attach_wavs(rec: rr.RecordingStream, bag_paths: list[Path], start_ns: int) -> None:
    """Log the sequence's on-disk WAVs as AssetAudio at the recording start, so they play
    in the viewer's AudioView in sync with the timeline without reading /audio* from the
    bag (those topics are excluded by default)."""
    for entity, wav in _sequence_wavs(bag_paths):
        rec.set_time("time", timestamp=np.datetime64(start_ns, "ns"))
        rec.log(entity, rr.AssetAudio(path=wav))
        print(f"  audio asset {entity} <- {wav.relative_to(MMAUD_DATA_DIR)}")


def default_output(sequence: str | None, *, full: bool = False) -> Path:
    """Default .rrd path for a sequence: under `MMAUD_DATA_DIR/replay/` when that is
    the external disk (recordings are multi-GB, keep them off the repo drive), else
    the gitignored `outputs/mmaud/` in the repo. With ``full=True`` (a full-sequence
    build) and no external disk, raise instead of filling the laptop drive."""
    name = sequence_filter(sequence) or "all"
    root = Path(MMAUD_DATA_DIR)
    if root.resolve() != (Path(__file__).resolve().parents[3] / "data" / "MMAUD").resolve():
        return root / "replay" / f"{name}.rrd"
    if full:
        raise RuntimeError(
            f"no external disk at {root}; a full-sequence recording would be written to "
            f"{REPLAY_OUTPUT_DIR / (name + '.rrd')} on the repo drive, which has too "
            "little free space. Connect D:\\MMAUD or pass --output on the external disk."
        )
    return REPLAY_OUTPUT_DIR / f"{name}.rrd"


def available_recordings() -> list[Path]:
    """Existing .rrd recordings at the expected location(s): `MMAUD_DATA_DIR/replay/`
    plus the repo-local `outputs/mmaud/` fallback, newest first."""
    roots = [Path(MMAUD_DATA_DIR) / "replay", REPLAY_OUTPUT_DIR]
    seen: set[Path] = set()
    out = []
    for root in roots:
        if root.is_dir():
            for p in root.glob("*.rrd"):
                if p not in seen:
                    seen.add(p)
                    out.append(p)
    return sorted(out, key=lambda p: p.stat().st_mtime, reverse=True)
