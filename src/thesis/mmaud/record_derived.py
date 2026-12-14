r"""Build Rerun recordings from derived files (no bz2 decompression involved).

- `record_overview(sequence)`: every 6th frame (5 Hz) downscaled to 0.25 and
  re-encoded, plus all lidar/radar/ground truth; small (tens of MB), builds in seconds.
- `record_detail(sequence, start, duration)`: full-resolution frames for the window,
  logging the stored JPEG bytes unchanged (byte-identical to the derived files).

Both read `D:\MMAUD\derived\<seq>/` written by `extract_sequence.py`; sequences without
derived files fall back to `build_recording.py` from the bags.
"""

from __future__ import annotations

from pathlib import Path
from urllib.parse import unquote

import numpy as np
import pyarrow.parquet as pq
import rerun as rr

from thesis.mmaud.derived import derived_dir


def _entity_of(pq_path: Path) -> str:
    """Original ROS topic from the parquet filename (written url-quoted by derived.py)."""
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
    rec.flush()
    return out
