r"""Extract one MMAUD sequence into derived files under `D:\MMAUD\derived\<seq>/`.

Bounded windows use isolated folders under the sibling `D:\MMAUD\derived_windows\` root.

Written once per sequence so both the Rerun replayer and the detection dataloader
can read them without touching the multi-GB bz2 bags:

- camera frames as JPEG files at a fixed quality, plus `frames.parquet`
  (frame index -> timestamp ns),
- lidar per sensor as Parquet/Arrow (`ts, x, y, z, refl`, zero points dropped),
- radar and ground truth as Parquet,
- one 48 kHz stereo PCM WAV per audio topic under `audio/`, plus `audio.parquet`
  (per packet: topic, wav, ts_ns, sample_offset, sample_count in WAV frames).

Resumable per modality: finished outputs (listed in `manifest.json`) are skipped on a
re-run, so a missing audio index backfills audio without touching finished modalities.
Audio is resumable as one unit: if any audio topic of the selected window is incomplete,
all audio topics and the shared index are rebuilt together.
Reuses the replayer's bounded prefetcher, livox numpy parser and JPEG
pool instead of duplicating them. Extraction parameters and per-topic counts go
into `manifest.json` next to the files.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from rosbags.rosbag1 import Reader

from thesis.mmaud.data import bag_status, mmaud_bags, sequence_filter
from thesis.mmaud.indexes import DERIVED_ROOT
from thesis.mmaud.replay import (
    _MSG_AUDIO,
    _MSG_IMAGE,
    _MSG_LIVOX,
    _MSG_POINTCLOUD,
    _MSG_POINTCLOUD2,
    _MSG_POSE_STAMPED,
    DEFAULT_EXCLUDED_TOPICS,
    _encode_jpeg,
    _is_mp3,
    _livox_layout_ok,
    _livox_raw,
    _mp3_frame_header,
    _mp3_to_wav,
    _pointcloud,
    _pointcloud2,
    _Prefetcher,
    _topic_selected,
    _typestore,
)
from thesis.paths import MMAUD_DATA_DIR, join

_MSG_POINT_STAMPED = "geometry_msgs/msg/PointStamped"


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
    `--duration` window. Bounded windows write to isolated folders, while a full
    extraction keeps using `derived_dir(seq)`. Camera frames are JPEG (`jpeg_quality`);
    lidar/radar/ground truth are Parquet. Never touches the bags."""
    seq = sequence_filter(sequence)
    bags = [b for b in mmaud_bags(seq, kind="rosbag") if bag_status(b) == "ok"]
    gt_bags = [b for b in mmaud_bags(seq, kind="ground_truth") if bag_status(b) == "ok"]
    paths = [join(MMAUD_DATA_DIR, b) for b in bags + gt_bags]
    if not paths:
        raise FileNotFoundError(f"no complete bags on disk for sequence {seq!r}")

    window = {"start": start, "duration": duration}
    out = derived_dir(seq)
    if start is not None or duration is not None:
        key = quote(json.dumps(window, sort_keys=True, separators=(",", ":")), safe="")
        out = DERIVED_ROOT.parent / "derived_windows" / seq / key
    if clean and out.exists():
        shutil.rmtree(out)
    manifest_path = out / "manifest.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.is_file()
        else {"sequence": seq, "bags": [str(p) for p in paths], "modalities": {}}
    )
    if "window" in manifest and manifest["window"] != window:
        raise RuntimeError(
            f"{out} contains outputs for a different window; refusing to mix them with "
            "this extraction. Verify the existing outputs before rebuilding with --clean."
        )
    (out / "frames").mkdir(parents=True, exist_ok=True)
    if "window" not in manifest:
        manifest["modalities"] = {}
        # Without window metadata, stale audio offsets cannot be trusted.
        (out / "audio.parquet").unlink(missing_ok=True)
        audio_dir = out / "audio"
        if audio_dir.is_dir():
            for stale in audio_dir.glob("*.wav"):
                stale.unlink()
            shutil.rmtree(audio_dir / ".tmp", ignore_errors=True)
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
        start_ns = min(r.start_time for r in readers)
        if start is not None:
            start_ns += int(start * 1e9)
        stop_ns = None if duration is None else start_ns + int(duration * 1e9)

        audio_topics_in_window = {
            conn.topic
            for reader in readers
            for conn in reader.connections
            if conn.msgtype == _MSG_AUDIO
            and any(
                start_ns <= entry.time and (stop_ns is None or entry.time < stop_ns)
                for entry in reader.indexes.get(conn.id, ())
            )
        }
        # audio is one unit: a rebuild covers every audio topic that has packets in
        # the selected window; topics without packets in the window are not incomplete
        audio_rebuild = _audio_needs_rebuild(manifest, audio_topics_in_window, out)

        sinks: dict[str, _AudioSink] = {}
        try:
            if audio_rebuild:
                # drop the audio manifest entries so every topic is re-extracted, and
                # unlink the stale index first: a failed rebuild must not expose old
                # offsets next to rebuilt WAVs (each staged .part replaces its WAV name)
                done = manifest.setdefault("modalities", {})
                for key in [k for k in done if k.startswith("audio:")]:
                    del done[key]
                (out / "audio.parquet").unlink(missing_ok=True)
            for reader in readers:
                conns = [
                    c
                    for c in reader.connections
                    # audio topics are included despite the /audio* default exclusion
                    if _topic_selected(c.topic, None, set(DEFAULT_EXCLUDED_TOPICS))
                    or c.msgtype == _MSG_AUDIO
                ]
                bag_counts = _extract_bag(
                    reader,
                    conns,
                    ts,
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
                    sinks,
                )
                # merge per-bag counts into the manifest instead of overwriting
                all_counts = manifest.setdefault("counts", {})
                for topic, n in bag_counts.items():
                    all_counts[topic] = all_counts.get(topic, 0) + n
            # publish the audio index only once every topic's WAV finished and
            # validated, so readers never see offsets without a complete WAV
            if sinks:
                _publish_audio(out, sinks, manifest)
        except BaseException:
            for sink in sinks.values():
                sink.abort()
            (out / "audio.parquet.part").unlink(missing_ok=True)
            raise
    finally:
        for r in readers:
            r.close()
    return out


_AUDIO_SAMPLE_RATE = 48000
_AUDIO_CHANNELS = 2
_AUDIO_SAMPLE_WIDTH = 2  # bytes per sample; one WAV frame = channels * width = 4 bytes
_MP3_MPEG1_SAMPLES_PER_FRAME = 1152  # Layer III granule size at 48 kHz


def _mp3_block_frames(data: bytes) -> int:
    """WAV frames produced by one MP3 bag packet, counting every complete MPEG
    Layer III frame in the block (Avata packets carry one 1152-sample frame, but
    multiple are allowed). Raises on anything else: no offsets are inferred for
    unsupported layouts (non-MPEG1, non-Layer III, truncated tail, trailing bytes)."""
    frames = 0
    offset = 0
    while offset < len(data):
        header = _mp3_frame_header(data, offset)
        if header is None:
            raise ValueError(f"audio packet is not a clean MPEG Layer III stream at byte {offset}")
        length, samplerate = header
        if (data[offset + 1] >> 3) & 0x03 != 0b11:
            raise ValueError("only MPEG 1 Layer III audio can be mapped to WAV sample offsets")
        if samplerate != _AUDIO_SAMPLE_RATE:
            raise ValueError(f"MP3 audio is {samplerate} Hz, expected {_AUDIO_SAMPLE_RATE} Hz")
        if offset + length > len(data):
            raise ValueError(f"truncated MP3 frame at byte {offset} (incomplete packet)")
        frames += _MP3_MPEG1_SAMPLES_PER_FRAME
        offset += length
    if offset != len(data):
        raise ValueError("trailing bytes after the last complete MP3 frame")
    return frames


class _AudioSink:
    """One audio topic's derived outputs: packets stream to disk (PCM straight into
    the staged WAV, MP3 into a temp file decoded by ffmpeg at finish), and each
    packet's (ts_ns, sample_offset, sample_count) is collected for audio.parquet.

    Outputs are staged (`audio/<name>.wav.part` + temp mp3 under `audio/.tmp/`) and
    only renamed to their final names by `finish()` after the decoded WAV frame count
    was validated against the cumulative frame count; the caller publishes
    audio.parquet only when every topic finished."""

    def __init__(self, out: Path, topic: str) -> None:
        self.out = out
        self.topic = topic
        self.name = topic.strip("/").replace("/", "_")
        self.wav_rel = f"audio/{self.name}.wav"
        self.wav_path = out / "audio" / f"{self.name}.wav"
        self._staged = self.wav_path.with_name(self.wav_path.name + ".part")
        self._tmp = out / "audio" / ".tmp"
        self._tmp.mkdir(parents=True, exist_ok=True)
        self._mp3_path = self._tmp / f"{self.name}.mp3"
        self.kind: str | None = None
        self._handle = None
        self.rows: list[tuple[int, int, int]] = []  # (ts_ns, sample_offset, sample_count)
        self._offset = 0

    def append(self, data: bytes, ts_ns: int) -> None:
        import wave

        if self.kind is None:
            self.kind = "mp3" if _is_mp3(data) else "pcm"
            if self.kind == "pcm":
                w = wave.open(str(self._staged), "wb")  # noqa: SIM115 (closed in finish()/abort())
                w.setnchannels(_AUDIO_CHANNELS)
                w.setsampwidth(_AUDIO_SAMPLE_WIDTH)
                w.setframerate(_AUDIO_SAMPLE_RATE)
                self._handle = w
            else:
                self._handle = open(self._mp3_path, "wb")  # noqa: SIM115 (closed in finish()/abort())
        if self.kind == "pcm":
            if len(data) % (_AUDIO_CHANNELS * _AUDIO_SAMPLE_WIDTH) != 0:
                raise ValueError(f"PCM audio packet of {self.topic} ends mid-frame")
            count = len(data) // (_AUDIO_CHANNELS * _AUDIO_SAMPLE_WIDTH)
            self._handle.writeframes(data)
        else:
            count = _mp3_block_frames(data)
            self._handle.write(data)
        self.rows.append((ts_ns, self._offset, count))
        self._offset += count

    def finish(self) -> None:
        """Close the stream, decode MP3 if needed, validate the WAV frame count
        against the cumulative packet frames, and move the WAV to its final name."""
        import wave

        self._handle.close()
        self._handle = None
        if self.kind == "mp3":
            _mp3_to_wav(self._mp3_path, self._staged)
            self._mp3_path.unlink(missing_ok=True)
        with wave.open(str(self._staged), "rb") as w:
            if (
                w.getframerate() != _AUDIO_SAMPLE_RATE
                or w.getnchannels() != _AUDIO_CHANNELS
                or w.getsampwidth() != _AUDIO_SAMPLE_WIDTH
            ):
                raise ValueError(f"decoded WAV of {self.topic} is not 48 kHz stereo 16-bit")
            if w.getnframes() != self._offset:
                raise ValueError(
                    f"decoded WAV of {self.topic} has {w.getnframes()} frames, "
                    f"packets account for {self._offset}"
                )
        os.replace(self._staged, self.wav_path)

    def abort(self) -> None:
        """Close the stream and drop all staged outputs (failed extraction)."""
        if self._handle is not None:
            self._handle.close()
            self._handle = None
        self._staged.unlink(missing_ok=True)
        self._mp3_path.unlink(missing_ok=True)


def _audio_needs_rebuild(manifest: dict, audio_topics: set[str], out: Path) -> bool:
    """Whether the audio unit must be (re)built on this run.

    Audio is treated as one unit: if any audio topic with packets in the selected
    window is missing from the manifest, or the shared `audio.parquet` / any of its
    WAVs is missing, every audio topic is rebuilt. A healthy resume (all topics
    present, index and WAVs on disk) skips audio entirely. An index that claims
    completion but has no rows for an existing topic is inconsistent and also
    triggers a rebuild. With no audio packets in the window, leftover audio manifest
    entries or an index are stale and count as needing a rebuild."""
    done = manifest.get("modalities", {})
    claimed = {k.removeprefix("audio:") for k in done if k.startswith("audio:")}
    if claimed != audio_topics:
        return True
    if not audio_topics:
        return (out / "audio.parquet").is_file()
    if not (out / "audio.parquet").is_file():
        return True
    for topic in audio_topics:
        name = topic.strip("/").replace("/", "_")
        if not (out / "audio" / f"{name}.wav").is_file():
            return True
    try:
        topics = set(
            pq.read_table(out / "audio.parquet", columns=["topic"]).column("topic").to_pylist()
        )
    except (OSError, pa.ArrowInvalid):
        return True
    return topics != audio_topics


def _publish_audio(out: Path, sinks: dict[str, _AudioSink], manifest: dict) -> None:
    """Finish every audio sink (decode MP3, validate WAV frames, move WAVs to their
    final names), then atomically publish `audio.parquet` and mark the topics done
    in the manifest. Raises (leaving audio.parquet unpublished) when any WAV fails
    validation."""
    rows: list[tuple[str, str, int, int, int]] = []
    for topic, sink in sorted(sinks.items()):
        sink.finish()
        for ts_ns, offset, count in sink.rows:
            rows.append((topic, sink.wav_rel, ts_ns, offset, count))
    done = manifest.setdefault("modalities", {})
    if rows:
        table = pa.table(
            {
                "topic": pa.array([r[0] for r in rows]),
                "wav": pa.array([r[1] for r in rows]),
                "ts_ns": pa.array([r[2] for r in rows], pa.int64()),
                "sample_offset": pa.array([r[3] for r in rows], pa.int64()),
                "sample_count": pa.array([r[4] for r in rows], pa.int64()),
            }
        )
        staged = out / "audio.parquet.part"
        pq.write_table(table, staged)
        os.replace(staged, out / "audio.parquet")
    for topic in sinks:
        done[f"audio:{topic}"] = {"count": len(sinks[topic].rows)}
    manifest["extracted_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def _extract_bag(
    reader: Reader,
    conns,
    ts,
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
    sinks: dict[str, _AudioSink] | None = None,
) -> dict:
    """Extract one bag, one modality at a time, skipping finished ones.

    Returns this bag's per-topic message counts (the caller merges them into the
    manifest, so a second bag cannot overwrite the first bag's counts). Audio
    packets go into the caller-owned `sinks` (published once after all bags)."""
    # Connection IDs can be reused by the sensor and ground-truth bags.
    raw_livox = {
        conn.id
        for conn in conns
        if conn.msgtype in _MSG_LIVOX
        and _livox_layout_ok(
            getattr(conn.msgdef, "text", None) or getattr(conn.msgdef, "data", "") or ""
        )
    }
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
    # one _AudioSink per audio topic, owned by the caller across bags; a finished
    # audio topic in the manifest means its WAV is complete, so skip its messages
    if sinks is None:
        sinks = {}
    audio_done = {k.removeprefix("audio:") for k in done if k.startswith("audio:")}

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
            if mtype == _MSG_AUDIO:
                if topic in audio_done:
                    continue
                sink = sinks.get(topic)
                if sink is None:
                    sink = sinks[topic] = _AudioSink(out, topic)
                msg = ts.deserialize_ros1(raw, mtype)
                sink.append(bytes(msg.data), ts_ns)
            elif mtype == _MSG_IMAGE and "frames" not in done:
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
            elif mtype in (
                _MSG_POINTCLOUD2,
                _MSG_POINTCLOUD,
                _MSG_POSE_STAMPED,
                _MSG_POINT_STAMPED,
            ):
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
                    p = msg.point if mtype == _MSG_POINT_STAMPED else msg.pose.position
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
