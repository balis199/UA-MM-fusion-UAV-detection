"""MMAUD rosbag replayer: stream bag messages into a Rerun recording (.rrd).

All logic lives here; `scripts/mmaud/build_recording.py` (long-running build CLI)
and `notebooks/mmaud/replay_rosbag.py` (marimo viewer UI) are thin wrappers. Bags are
local-first: only bags whose status is `ok` under MMAUD_DATA_DIR are read
(see `bag_status` in `src/thesis/mmaud/data.py`); split/missing bags are
skipped with a clear message, because the on-the-fly HF fallback must never
pull 12-55 GB bags.

Topic -> Rerun mapping (by ROS msg type):
- sensor_msgs/Image, sensor_msgs/CompressedImage -> rr.Image (cv2 decode, optional scale)
- sensor_msgs/PointCloud2 -> rr.Points3D (x/y/z + intensity, strided)
- livox CustomMsg (lidar) -> rr.Points3D (x/y/z + reflectivity, zero points dropped;
  mid360 strided by --point-stride, avia always whole: median 48 valid points/msg)
- sensor_msgs/PointCloud (radar) -> rr.Points3D unstrided (sparse: median 0-13 points)
- geometry_msgs/PoseStamped -> rr.Transform3D + a 3D track of positions
- tf2_msgs/TFMessage -> rr.Transform3D per transform
- audio_common_msgs/AudioData -> buffered per topic and written as a WAV next to the
  .rrd at the end, logged as rr.AssetAudio (rerun 0.45 has no streaming audio component)

Times come from the bag message timestamps (ns since epoch) on the `time` timeline.
"""

from __future__ import annotations

import bz2
import contextlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import rerun as rr
from rosbags.rosbag1 import Reader
from rosbags.rosbag1.reader import read_bytes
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
_MSG_AUDIO = "audio_common_msgs/msg/AudioData"  # raw PCM chunks on /audioN/audio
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


def bag_info(path: str | Path) -> dict:
    """Topics, per-topic message counts and time range of a bag file.

    Returns {"path", "start_ns", "end_ns", "duration_s", "message_count",
    "topics": {topic: {"msgtype", "msgcount"}}}."""
    with Reader(Path(path)) as reader:
        topics = {
            topic: {"msgtype": info.msgtype, "msgcount": info.msgcount}
            for topic, info in reader.topics.items()
        }
        return {
            "path": str(path),
            "start_ns": reader.start_time,
            "end_ns": reader.end_time,
            "duration_s": reader.duration / 1e9,
            "message_count": reader.message_count,
            "topics": topics,
        }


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


def _log_message(
    rec: rr.RecordingStream,
    topic: str,
    msg,
    ts_ns: int,
    point_stride: int,
    image_scale: float,
    audio_buffers: dict[str, list] | None = None,
) -> None:
    """Log one deserialized ROS message to the recording at `ts_ns` on the `time` timeline.

    Audio messages are appended to ``audio_buffers[topic]`` instead of logged directly;
    `record()` writes them as WAV files next to the .rrd when done."""
    rec.set_time("time", timestamp=ts_ns / 1e9)  # bag stamps are ns; rerun wants seconds
    mtype = msg.__msgtype__
    entity = topic.strip("/").replace("/", "/")
    if mtype == _MSG_AUDIO:
        if audio_buffers is not None:
            audio_buffers.setdefault(topic, []).append(bytes(msg.data))
        return
    if mtype in (_MSG_IMAGE, _MSG_COMPRESSED_IMAGE):
        rec.log(entity, rr.Image(_decode_image(msg, image_scale)))
        return
    if mtype in (_MSG_POINTCLOUD2, _MSG_POINTCLOUD, *_MSG_LIVOX):
        # stride only the dense clouds; radar PointCloud (median 0-13 points) and
        # livox_avia (median 48 valid points/msg) are sparse, striding drops everything
        if mtype == _MSG_POINTCLOUD2:
            xyz, intensity = _pointcloud2(msg, point_stride)
        elif mtype == _MSG_POINTCLOUD:
            xyz, intensity = _pointcloud(msg, 1)
        elif topic == "/livox_avia/lidar":
            xyz, intensity = _livox_custom(msg, 1)
        else:
            xyz, intensity = _livox_custom(msg, point_stride)
        if len(xyz) == 0:
            return  # livox message without valid points: nothing to show
        colors = None
        if intensity is not None and len(intensity) > 0:
            lo, hi = float(intensity.min()), float(intensity.max())
            norm = (intensity - lo) / (hi - lo) if hi > lo else np.zeros_like(intensity)
            gray = (norm * 255).astype(np.uint8)
            colors = np.stack(
                [gray, np.zeros_like(gray), 255 - gray, np.full_like(gray, 255)], axis=1
            )
        rec.log(entity, rr.Points3D(xyz, colors=colors))
    elif mtype == _MSG_POSE_STAMPED:
        p, q = msg.pose.position, msg.pose.orientation
        rec.log(
            entity, rr.Transform3D(translation=[p.x, p.y, p.z], quaternion=[q.x, q.y, q.z, q.w])
        )
        rec.log(entity + "/track", rr.Points3D([[p.x, p.y, p.z]]))
    elif mtype == _MSG_TF:
        for tf in msg.transforms:
            t, r = tf.transform.translation, tf.transform.rotation
            child = tf.child_frame_id.strip("/") or "unknown"
            rec.log(
                f"tf/{child}",
                rr.Transform3D(
                    translation=[t.x, t.y, t.z],
                    quaternion=[r.x, r.y, r.z, r.w],
                    parent_frame=tf.header.frame_id.strip("/") or None,
                    child_frame=child,
                ),
            )
    # other msg types are skipped


# topics excluded by default: /tf (frame tree, useful for calibration only, ~272 MB
# per 2 s of dynamic transforms) and /rosout (logger noise)
DEFAULT_EXCLUDED_TOPICS = ("/tf", "/rosout")


class _Prefetcher:
    """Background bz2 chunk prefetcher for one open rosbags Reader.

    rosbags decompresses a chunk on first access, single-threaded (~30 MB/s out, GIL-bound
    bz2); MMAUD bags are bz2, so streaming is decompression-bound. bz2 releases the GIL,
    so a thread pool scales it (measured 25 s -> 2.2 s for 40 chunks at 8 workers).

    The reader is single-threaded, so only the main thread touches `reader.bio` /
    `reader.chunks`: workers just decompress bytes already read by the main thread, and
    results are applied (decompressor patch) by the main thread between messages."""

    def __init__(
        self,
        reader: Reader,
        conns: list,
        workers: int = 8,
        ahead: int = 128,
        max_inflight_mb: float = 512.0,
    ):
        self.reader = reader
        self.conn_ids = {c.id for c in conns}
        self.workers = workers
        self.ahead = ahead
        self._budget = max_inflight_mb * 1e6  # compressed bytes in flight
        self._positions = sorted(
            {e.chunk_pos for cid in self.conn_ids for e in reader.indexes.get(cid, [])}
        )
        self._cursor = 0  # next position index to schedule
        self._ex = ThreadPoolExecutor(workers)
        self._pending: dict[int, object] = {}  # chunk_pos -> (Future, compressed size)
        assert reader.bio is not None

    def schedule(self) -> None:
        """Queue decompression of up to `ahead` chunks ahead of the stream (main thread).

        Also capped by compressed bytes in flight: at ~4x compression that bounds cached
        decompressed bytes to ~4x max_inflight_mb."""
        reader = self.reader
        assert reader.bio is not None
        inflight = sum(size for _, size in self._pending.values())
        while (
            len(self._pending) < self.ahead
            and self._cursor < len(self._positions)
            and inflight < self._budget
        ):
            pos = self._positions[self._cursor]
            chunk = reader.chunks[pos]
            self._cursor += 1
            if chunk.decompressor is not bz2.decompress:
                continue  # already prefetched
            reader.bio.seek(chunk.datapos)
            data = read_bytes(reader.bio, chunk.datasize)
            self._pending[pos] = (self._ex.submit(bz2.decompress, data), chunk.datasize)
            inflight += chunk.datasize

    def apply_done(self) -> None:
        """Patch every finished chunk (main thread only); frees the byte budget."""
        from io import BytesIO

        for pos in [p for p, (f, _) in self._pending.items() if f.done()]:
            fut, _size = self._pending.pop(pos)
            raw = fut.result()
            buf = BytesIO(raw)
            self.reader.chunks[pos] = self.reader.chunks[pos]._replace(
                decompressor=lambda _data, _buf=buf: _buf.getvalue()
            )

    def close(self) -> None:
        for fut, _size in self._pending.values():
            fut.cancel()
        self._ex.shutdown(wait=False, cancel_futures=True)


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
    spawn: bool = False,
    prefetch_workers: int = 8,
    prefetch_ahead: int = 128,
) -> Path:
    """Record the given bag files (dataset-relative or local paths) into one .rrd.

    ``topics`` filters by topic name (None = all except `DEFAULT_EXCLUDED_TOPICS`);
    ``start``/``duration`` are seconds
    relative to the earliest bag start; ``max_msgs`` caps total messages (smoke tests).
    Returns the written .rrd path. With ``spawn=True`` also opens the Rerun viewer."""
    paths = [join(MMAUD_DATA_DIR, b) if not Path(b).is_absolute() else Path(b) for b in bags]
    paths = [p for p in paths if p.is_file()]
    if not paths:
        raise FileNotFoundError(f"no readable bag files among {bags}")

    # topics=None -> all except DEFAULT_EXCLUDED_TOPICS; explicit list -> exactly those
    # (so /tf can be included for calibration recordings via --topics /tf ...)
    topic_set = set(topics) if topics is not None else None
    excluded = None if topics is not None else set(DEFAULT_EXCLUDED_TOPICS)

    def _selected(c) -> bool:
        if topic_set is not None:
            return c.topic in topic_set
        return c.topic not in excluded

    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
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
    try:
        msgdefs: dict[str, str] = {}
        for reader in readers:
            for conn in reader.connections:
                text = getattr(conn.msgdef, "text", None) or getattr(conn.msgdef, "data", "")
                if text:
                    msgdefs[conn.msgtype] = text
        ts = _typestore(msgdefs)

        start_ns = min(r.start_time for r in readers)
        stop_ns = None
        if start is not None:
            start_ns = start_ns + int(start * 1e9)
        if duration is not None:
            stop_ns = start_ns + int(duration * 1e9)

        # total message count across the selected bags, for the tqdm bar
        total = 0
        for reader in readers:
            conns = [c for c in reader.connections if _selected(c)]
            total += sum(reader.topics[c.topic].msgcount for c in conns)
        if max_msgs is not None:
            total = min(total, max_msgs)

        logged = 0
        audio_buffers: dict[str, list[bytes]] = {}
        with tqdm(total=total, unit="msg", desc=f"recording {out.name}") as bar:
            for reader in readers:
                conns = [c for c in reader.connections if _selected(c)]
                pf = _Prefetcher(reader, conns, workers=prefetch_workers, ahead=prefetch_ahead)
                pf.schedule()
                try:
                    for conn, ts_ns, raw in reader.messages(
                        connections=conns, start=start_ns, stop=stop_ns
                    ):
                        pf.apply_done()  # patch finished chunks, keep window full
                        pf.schedule()
                        try:
                            msg = ts.deserialize_ros1(raw, conn.msgtype)
                        except Exception:
                            continue  # undecodable custom type (e.g. livox packets): skip
                        _log_message(
                            rec, conn.topic, msg, ts_ns, point_stride, image_scale, audio_buffers
                        )
                        logged += 1
                        bar.update(1)
                        if max_msgs is not None and logged >= max_msgs:
                            bar.close()
                            print(f"max_msgs={max_msgs} reached, stopping")
                            _write_audio(out, audio_buffers, rec)
                            if spawn:
                                rr.spawn(recording=rec)
                            return out
                finally:
                    pf.close()
    finally:
        for r in readers:
            r.close()
    _write_audio(out, audio_buffers, rec)
    print(f"recorded {logged:,} messages from {len(paths)} bag(s) -> {out}")
    if spawn:
        rr.spawn(recording=rec)
    return out


def _write_audio(out: Path, audio_buffers: dict[str, list[bytes]], rec: rr.RecordingStream) -> None:
    """Write each buffered audio topic as a WAV next to the .rrd and log it as AssetAudio.

    MMAUD audio is 48 kHz stereo 16-bit PCM (matches V2_V3/audio/*.wav); chunks are
    concatenated in bag order."""
    import wave

    for topic, chunks in audio_buffers.items():
        if not chunks:
            continue
        name = topic.strip("/").replace("/", "_")
        wav_path = out.with_name(f"{out.stem}_{name}.wav")
        with wave.open(str(wav_path), "wb") as w:
            w.setnchannels(2)
            w.setsampwidth(2)
            w.setframerate(48000)
            w.writeframes(b"".join(chunks))
        rec.log(topic.strip("/").replace("/", "/") + "/audio", rr.AssetAudio(path=wav_path))
        print(
            f"  audio {topic} -> {wav_path.name} ({sum(len(c) for c in chunks) / 1e6:.1f} MB PCM)"
        )


def default_output(sequence: str | None) -> Path:
    """Default .rrd path for a sequence: under `MMAUD_DATA_DIR/replay/` when that is
    the external disk (recordings are multi-GB, keep them off the repo drive), else
    the gitignored `outputs/mmaud/` in the repo."""
    name = sequence_filter(sequence) or "all"
    root = Path(MMAUD_DATA_DIR)
    if root.resolve() != (Path(__file__).resolve().parents[3] / "data" / "MMAUD").resolve():
        return root / "replay" / f"{name}.rrd"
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
