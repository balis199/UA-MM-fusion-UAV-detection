r"""Build Rerun recordings from derived files (no bz2 decompression involved).

- `record_overview(sequence)`: every 6th frame (5 Hz) downscaled to 0.25 and
  re-encoded, plus all lidar/radar/ground truth; small (tens of MB), builds in seconds.
- `record_detail(sequence, start, duration)`: full-resolution frames for the window,
  logging the stored JPEG bytes unchanged (byte-identical to the derived files).
- audio: optional `audio.parquet` index + one WAV per topic; overview attaches the full
  WAV, detail a window-clipped snippet, both as AssetAudio.
"""

from __future__ import annotations

import io
import wave
from collections import defaultdict
from pathlib import Path
from urllib.parse import unquote

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import rerun as rr

from thesis.mmaud.derived import derived_dir


def _entity_of(pq_path: Path) -> str:
    """Original ROS topic from the url-quoted parquet filename."""
    stem = pq_path.stem
    for prefix in ("lidar_", "radar_", "poses_"):
        if stem.startswith(prefix):
            return unquote(stem.removeprefix(prefix))
    return unquote(stem)


def _log_points_by_ts(
    rec: rr.RecordingStream, entity: str, ts: np.ndarray, xyz: np.ndarray
) -> None:
    """Log one Points3D per unique timestamp (one ROS message each)."""
    order = np.argsort(ts, kind="stable")
    ts_s, xyz_s = ts[order], xyz[order]
    uniq, start_idx = np.unique(ts_s, return_index=True)
    for t, s in zip(uniq, start_idx, strict=False):
        e = s + 1
        while e < len(ts_s) and ts_s[e] == t:
            e += 1
        rec.set_time("time", timestamp=np.datetime64(int(t), "ns"))
        rec.log(entity, rr.Points3D(xyz_s[s:e]))


def _audio_index(src: Path) -> pa.Table | None:
    """`audio.parquet` of the sequence, or None for no-audio/old derived dirs."""
    path = src / "audio.parquet"
    return pq.read_table(path) if path.is_file() else None


def _by_topic(audio: pa.Table) -> dict[str, list[dict]]:
    """Index rows grouped by topic, keeping the file's (topic, ts) row order."""
    cols = audio.to_pylist()
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in cols:
        groups[row["topic"]].append(row)
    return dict(groups)


def _log_wav_overview(rec: rr.RecordingStream, src: Path, audio: pa.Table) -> None:
    """One playable AssetAudio per topic: the full WAV at the topic's first packet."""
    for topic, rows in _by_topic(audio).items():
        wav = (src / rows[0]["wav"]).read_bytes()
        rec.set_time("time", timestamp=np.datetime64(int(rows[0]["ts_ns"]), "ns"))
        rec.log(topic.strip("/") + "/audio", rr.AssetAudio(contents=wav, media_type="audio/wav"))


def _frame_at(t_ns: int, pkt: tuple[int, int, int], framerate: int) -> int:
    """Approximate WAV frame whose time is `t_ns` inside packet (ts, offset, count),
    clamped to the packet's frame range."""
    ts, off, cnt = pkt
    return off + max(0, min(cnt, round((t_ns - ts) * framerate / 1e9)))


def _read_wav_frames(wav_path: Path, first_frame: int, frame_count: int) -> bytes | None:
    """Read `frame_count` PCM frames from `first_frame` on, seeking in the file instead
    of loading the whole WAV. None when nothing is left at that position."""
    with wave.open(str(wav_path), "rb") as w:
        w.setpos(max(0, min(first_frame, w.getnframes())))
        payload = w.readframes(frame_count)  # stops at EOF
    return payload or None


def _wrap_wav(payload: bytes, nchannels: int, sampwidth: int, framerate: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as out:
        out.setnchannels(nchannels)
        out.setsampwidth(sampwidth)
        out.setframerate(framerate)
        out.writeframes(payload)
    return buf.getvalue()


def _log_wav_detail(
    rec: rr.RecordingStream, src: Path, audio: pa.Table, t_start_ns: int, t_stop_ns: int
) -> None:
    """One snippet per topic, trimmed to the window at packet granularity: the leading
    packet overlapping the window start is kept with its head cut, the trailing packet
    is cut at the window end. Gaps between packets are not reconstructed."""
    for topic, rows in _by_topic(audio).items():
        wav_path = src / rows[0]["wav"]
        with wave.open(str(wav_path), "rb") as w:
            nch, width, rate = w.getnchannels(), w.getsampwidth(), w.getframerate()
            nframes = w.getnframes()
        span = [(r["ts_ns"], r["sample_offset"], r["sample_count"]) for r in rows]
        kept = [p for p in span if t_start_ns <= p[0] < t_stop_ns]
        # boundary packet starting before the window but reaching into it
        lead = max(
            (p for p in span if p[0] < t_start_ns and p[1] + p[2] > _frame_at(t_start_ns, p, rate)),
            key=lambda p: p[0],
            default=None,
        )
        if lead is not None and (not kept or lead[0] < kept[0][0]):
            kept.insert(0, lead)
        if not kept:
            continue
        first, last = kept[0], kept[-1]
        start_frame = max(first[1], _frame_at(t_start_ns, first, rate))
        stop_frame = min(last[1] + last[2], _frame_at(t_stop_ns, last, rate), nframes)
        payload = _read_wav_frames(wav_path, start_frame, max(0, stop_frame - start_frame))
        if payload is None:
            continue  # empty clip: log no asset rather than anchoring the full WAV
        # anchor at the first retained frame's approximate time inside its packet
        anchor_ns = first[0] + (start_frame - first[1]) * 10**9 // rate
        rec.set_time("time", timestamp=np.datetime64(anchor_ns, "ns"))
        rec.log(
            topic.strip("/") + "/audio",
            rr.AssetAudio(contents=_wrap_wav(payload, nch, width, rate), media_type="audio/wav"),
        )


def record_overview(sequence: str, output: str | Path) -> Path:
    """Overview .rrd per sequence for browsing: every 6th frame at 0.25 scale + all
    lidar/radar/poses from the derived parquet files."""
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    src = derived_dir(sequence)
    frames = pq.read_table(src / "frames.parquet")
    rec = rr.RecordingStream(application_id=f"mmaud-overview-{sequence}")
    rr.save(out, recording=rec)
    import cv2

    frame_dir = src / "frames"
    for i in range(0, frames.num_rows, 6):
        ts_ns = frames.column("ts_ns")[i].as_py()
        name = frames.column("frame")[i].as_py()
        img = cv2.imread(str(frame_dir / name))
        if img is None:
            continue
        img = cv2.resize(img, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if ok:
            rec.set_time("time", timestamp=np.datetime64(ts_ns, "ns"))
            rec.log(
                "usb_cam/image_raw",
                rr.EncodedImage(contents=buf.tobytes(), media_type="image/jpeg"),
            )
    for pq_path in (
        sorted(src.glob("lidar_*.parquet"))
        + sorted(src.glob("radar_*.parquet"))
        + sorted(src.glob("poses_*.parquet"))
    ):
        table = pq.read_table(pq_path)
        xyz = np.stack([table.column(c).to_numpy() for c in ("x", "y", "z")], axis=1).astype(
            np.float32
        )
        _log_points_by_ts(rec, _entity_of(pq_path), table.column("ts_ns").to_numpy(), xyz)
    audio = _audio_index(src)
    if audio is not None:
        _log_wav_overview(rec, src, audio)
    rec.flush()
    return out


def record_detail(sequence: str, start: float, duration: float, output: str | Path) -> Path:
    """Detail .rrd for a [start, start+duration) window: stored JPEG bytes logged
    unchanged (byte-identical to the derived JPEG files), plus lidar/radar/poses in window."""
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    src = derived_dir(sequence)
    frames = pq.read_table(src / "frames.parquet")
    ts = frames.column("ts_ns").to_numpy()
    names = frames.column("frame").to_pylist()
    rec = rr.RecordingStream(application_id=f"mmaud-detail-{sequence}")
    rr.save(out, recording=rec)
    # bag start from the first frame; window in seconds relative to it
    t_start_ns = ts[0] + int(start * 1e9)
    t_stop_ns = t_start_ns + int(duration * 1e9)
    frame_dir = src / "frames"
    for i, t in enumerate(ts):
        if t < t_start_ns or t >= t_stop_ns:
            continue
        data = (frame_dir / names[i]).read_bytes()  # stored JPEG, logged unchanged
        rec.set_time("time", timestamp=np.datetime64(int(t), "ns"))
        rec.log("usb_cam/image_raw", rr.EncodedImage(contents=data, media_type="image/jpeg"))
    for pq_path in (
        sorted(src.glob("lidar_*.parquet"))
        + sorted(src.glob("radar_*.parquet"))
        + sorted(src.glob("poses_*.parquet"))
    ):
        table = pq.read_table(pq_path)
        ts = table.column("ts_ns").to_numpy()
        mask = (ts >= t_start_ns) & (ts < t_stop_ns)
        if not mask.any():
            continue
        xyz = np.stack([table.column(c).to_numpy()[mask] for c in ("x", "y", "z")], axis=1).astype(
            np.float32
        )
        _log_points_by_ts(rec, _entity_of(pq_path), ts[mask], xyz)
    audio = _audio_index(src)
    if audio is not None:
        _log_wav_detail(rec, src, audio, t_start_ns, t_stop_ns)
    rec.flush()
    return out
