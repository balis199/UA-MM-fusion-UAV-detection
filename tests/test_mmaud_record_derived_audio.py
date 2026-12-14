"""Tests for audio assets in record_derived (audio.parquet index + per-topic WAV).

Derived dirs are built directly in tmp_path (frames.parquet + frames/ + audio.parquet
+ WAVs); `record_derived.derived_dir` is monkeypatched to point at them, so no real
MMAUD_DATA_DIR is touched.
"""

from __future__ import annotations

import io
import wave
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import rerun as rr

from thesis.mmaud import record_derived

SEQ = "TestSeq"
BASE = 1700000000 * 10**9
SR = 48000
# one packet per 0.5 s of audio, 10000 WAV frames each; WAV holds 30000 frames total
# (kept under 32768 so the int16 fixture values never wrap)
PACKETS = [
    (BASE + int(0.25e9), 0, 10000),
    (BASE + int(0.75e9), 10000, 10000),
    (BASE + int(1.25e9), 20000, 10000),
]


def _make_wav(path: Path, frames: int) -> bytes:
    """48 kHz stereo 16-bit WAV where frame i carries value i in both channels."""
    vals = np.repeat(np.arange(frames, dtype=np.int16), 2)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(vals.tobytes())
    data = buf.getvalue()
    path.write_bytes(data)
    return data


def _write_audio_index(src: Path, wav_name: str, topic: str) -> None:
    table = pa.table(
        {
            "topic": pa.array([topic] * len(PACKETS), pa.string()),
            "wav": pa.array([wav_name] * len(PACKETS), pa.string()),
            "ts_ns": pa.array([p[0] for p in PACKETS], pa.int64()),
            "sample_offset": pa.array([p[1] for p in PACKETS], pa.int64()),
            "sample_count": pa.array([p[2] for p in PACKETS], pa.int64()),
        }
    )
    pq.write_table(table, src / "audio.parquet")


@pytest.fixture
def derived_src(tmp_path, monkeypatch) -> Path:
    """Derived dir with 3 camera frames, one lidar parquet, and audio for 2 topics."""
    import cv2

    src = tmp_path / "derived" / SEQ
    (src / "frames").mkdir(parents=True)
    ok, jpg = cv2.imencode(".jpg", np.zeros((4, 4, 3), dtype=np.uint8))
    assert ok
    names, tss = [], []
    for i in range(3):
        name = f"{i:06d}.jpg"
        (src / "frames" / name).write_bytes(jpg.tobytes())
        names.append(name)
        tss.append(BASE + i * 10**9)
    pq.write_table(
        pa.table(
            {
                "frame": pa.array(names, pa.string()),
                "ts_ns": pa.array(tss, pa.int64()),
            }
        ),
        src / "frames.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "ts_ns": pa.array([BASE, BASE + 10**9], pa.int64()),
                "x": pa.array([1.0, 2.0], pa.float32()),
                "y": pa.array([0.0, 0.0], pa.float32()),
                "z": pa.array([0.0, 0.0], pa.float32()),
            }
        ),
        src / "lidar_livox_mid360%2Flidar.parquet",
    )
    _make_wav(src / "audio1_audio.wav", 30000)
    _make_wav(src / "audio2_audio.wav", 30000)
    _write_audio_index(src, "audio1_audio.wav", "/audio1/audio")
    # second topic appended to the same index, grouped by topic
    table = pq.read_table(src / "audio.parquet")
    other = pa.table(
        {
            "topic": pa.array(["/audio2/audio"] * len(PACKETS), pa.string()),
            "wav": pa.array(["audio2_audio.wav"] * len(PACKETS), pa.string()),
            "ts_ns": pa.array([p[0] for p in PACKETS], pa.int64()),
            "sample_offset": pa.array([p[1] for p in PACKETS], pa.int64()),
            "sample_count": pa.array([p[2] for p in PACKETS], pa.int64()),
        }
    )
    pq.write_table(pa.concat_tables([table, other]), src / "audio.parquet")
    monkeypatch.setattr(record_derived, "derived_dir", lambda seq: src)
    return src


@pytest.fixture
def spy_log(monkeypatch):
    """Capture (entity, archetype, time) of every log and set_time call."""
    events: list[tuple] = []
    orig_log = rr.RecordingStream.log
    orig_set_time = rr.RecordingStream.set_time
    state = {"ts": None}

    def spy_set_time(self, time_column, **kw):
        state["ts"] = kw.get("timestamp")
        return orig_set_time(self, time_column, **kw)

    def spy_log(self, entity_path, archetype, *a, **kw):
        events.append((entity_path, archetype, state["ts"]))
        return orig_log(self, entity_path, archetype, *a, **kw)

    monkeypatch.setattr(rr.RecordingStream, "set_time", spy_set_time)
    monkeypatch.setattr(rr.RecordingStream, "log", spy_log)
    return events


def _audio_events(events) -> list[tuple]:
    return [(e, a, t) for e, a, t in events if isinstance(a, rr.AssetAudio)]


def _blob(archetype) -> bytes:
    return bytes(archetype.blob.as_arrow_array().to_pylist()[0])


def _wav_frames(data: bytes) -> np.ndarray:
    with wave.open(io.BytesIO(data), "rb") as w:
        assert (w.getnchannels(), w.getsampwidth(), w.getframerate()) == (2, 2, SR)
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)


def test_overview_logs_full_wav_per_topic_at_first_packet(derived_src, spy_log, tmp_path):
    out = record_derived.record_overview(SEQ, tmp_path / "ov.rrd")
    assert out.is_file()
    audio = _audio_events(spy_log)
    assert [e for e, _, _ in audio] == ["audio1/audio/audio", "audio2/audio/audio"]
    for entity, arch, ts in audio:
        assert _blob(arch) == (derived_src / f"{entity.split('/')[0]}_audio.wav").read_bytes()
        assert int(np.datetime64(ts, "ns").astype("int64")) == PACKETS[0][0]
    # previous camera/points behavior is preserved
    entities = [e for e, _, _ in spy_log]
    assert "usb_cam/image_raw" in entities
    assert "livox_mid360/lidar" in entities  # _entity_of strips the leading slash


def test_detail_clips_snippet_from_indexed_offsets(spy_log, derived_src, tmp_path, monkeypatch):
    read_bytes = Path.read_bytes

    def reject_full_wav(path):
        assert path.suffix != ".wav", f"Detail read the full WAV: {path}"
        return read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", reject_full_wav)
    # Both edges of [0.3 s, 1.35 s) fall inside audio packets.
    out = record_derived.record_detail(SEQ, 0.3, 1.05, tmp_path / "det.rrd")
    assert out.is_file()
    audio = _audio_events(spy_log)
    assert [entity for entity, _, _ in audio] == ["audio1/audio/audio", "audio2/audio/audio"]
    for _entity, arch, ts in audio:
        assert int(np.datetime64(ts, "ns").astype("int64")) == BASE + 300_000_000
        frames = _wav_frames(_blob(arch))
        np.testing.assert_array_equal(frames, np.repeat(np.arange(2400, 24800, dtype=np.int16), 2))
    assert "usb_cam/image_raw" in [entity for entity, _, _ in spy_log]


def test_detail_window_past_all_audio_logs_no_asset(derived_src, spy_log, tmp_path):
    """A window with no audio packets (and no overlapping boundary packet) logs nothing."""
    out = record_derived.record_detail(SEQ, 2.5, 0.5, tmp_path / "det.rrd")
    assert out.is_file()
    assert _audio_events(spy_log) == []


def test_no_audio_index_still_valid(derived_src, spy_log, tmp_path):
    """Old derived dirs without audio.parquet record exactly as before."""
    (derived_src / "audio.parquet").unlink()
    out1 = record_derived.record_overview(SEQ, tmp_path / "ov.rrd")
    out2 = record_derived.record_detail(SEQ, 0.0, 3.0, tmp_path / "det.rrd")
    assert out1.is_file() and out2.is_file()
    assert _audio_events(spy_log) == []
    entities = [e for e, _, _ in spy_log]
    assert "usb_cam/image_raw" in entities and "livox_mid360/lidar" in entities
