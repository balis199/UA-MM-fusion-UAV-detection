"""Tests for derived audio extraction: one decoded WAV per audio topic plus
`audio.parquet` mapping each bag packet timestamp to its WAV sample offset.

Fixtures are tiny bags written into a temp MMAUD_DATA_DIR: PCM AudioData packets for
the index-exactness and resume cases, and a real ffmpeg-encoded MP3 (MPEG1 Layer III,
48 kHz stereo, raw frames like the Avata bags) for the decode case."""

from __future__ import annotations

import json
import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest
from rosbags.rosbag1 import Writer
from rosbags.typesys import Stores, get_types_from_msg, get_typestore

from thesis.mmaud import data as mmaud_data
from thesis.mmaud import derived, replay

SEQ = "AudioSeq"
BAG_REL = f"V1/rosbag/{SEQ}.bag"

_AUDIO_MSGDEF = "uint8[] data"


def _typestore_with_audio():
    ts = get_typestore(Stores.ROS1_NOETIC)
    ts.register(get_types_from_msg(_AUDIO_MSGDEF, "audio_common_msgs/msg/AudioData"))
    return ts


def _write_audio_bag(
    path: Path,
    topics: str | list[tuple[str, list[tuple[int, bytes]]]],
    packets: list[tuple[int, bytes]] | None = None,
) -> None:
    """Write a bag with AudioData connections and the given (ts_ns, payload) packets.

    Either one topic with `packets`, or several `topics=[(topic, packets), ...]` whose
    packets are merged in timestamp order."""
    if packets is not None:
        topics = [(topics, packets)]
    ts = _typestore_with_audio()
    audio_type = ts.types["audio_common_msgs/msg/AudioData"]
    with Writer(path) as writer:
        conns = {
            topic: writer.add_connection(topic, "audio_common_msgs/msg/AudioData", typestore=ts)
            for topic, _ in topics
        }
        merged = sorted(
            ((ts_ns, topic, payload) for topic, ps in topics for ts_ns, payload in ps),
            key=lambda x: x[0],
        )
        for ts_ns, topic, payload in merged:
            writer.write(
                conns[topic],
                ts_ns,
                ts.serialize_ros1(
                    audio_type(data=np.frombuffer(payload, dtype=np.uint8)),
                    "audio_common_msgs/msg/AudioData",
                ),
            )


def _ffmpeg_mp3_packets(tmp_path: Path, topic_payloads: int = 4) -> list[bytes]:
    """Real MP3 (MPEG1 Layer III, 48 kHz stereo, no ID3/Xing header like the Avata
    bags) split into one packet per MPEG frame. Skips when ffmpeg is missing."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        pytest.skip("ffmpeg not on PATH")
    mp3 = tmp_path / "tone.mp3"
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=0.1",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-c:a",
            "libmp3lame",
            "-b:a",
            "128k",
            "-id3v2_version",
            "0",
            "-write_xing",
            "0",
            str(mp3),
        ],
        check=True,
        capture_output=True,
    )
    data = mp3.read_bytes()
    assert replay._is_mp3(data)
    # split into one packet per complete MPEG frame using the same header math
    packets = []
    offset = 0
    while offset < len(data):
        header = replay._mp3_frame_header(data, offset)
        assert header is not None
        length = header[0]
        packets.append(data[offset : offset + length])
        offset += length
    assert len(packets) >= topic_payloads
    return packets[:topic_payloads]


@pytest.fixture
def disk_env(tmp_path, monkeypatch):
    """Temp MMAUD_DATA_DIR with an (empty) fixture bag listing, like the replay tests."""
    root = tmp_path / "MMAUD"
    (root / "V1" / "rosbag").mkdir(parents=True)
    (root / "V1" / "ground_truth").mkdir(parents=True)
    monkeypatch.setattr(mmaud_data, "MMAUD_DATA_DIR", root)
    monkeypatch.setattr(derived, "MMAUD_DATA_DIR", root)
    monkeypatch.setattr(mmaud_data, "_repo_files", lambda repo_id=mmaud_data.REPO_ID: [BAG_REL])
    monkeypatch.setattr(
        mmaud_data, "_repo_file_set", lambda repo_id=mmaud_data.REPO_ID: frozenset([BAG_REL])
    )
    monkeypatch.setattr(mmaud_data, "get_sequence", lambda: None)
    monkeypatch.setattr(derived, "DERIVED_ROOT", tmp_path / "derived")
    return root


def _read_audio_index(out: Path) -> pq.Table:
    return pq.read_table(out / "audio.parquet")


def test_pcm_audio_index_exact_offsets(disk_env, tmp_path):
    """PCM packets: one 48k stereo WAV, audio.parquet rows carry exact ts, sample
    offsets and counts (4 bytes per stereo frame), ordered per topic."""
    base = 1700000000 * 10**9
    chunks = [bytes([i % 256]) * 960 for i in range(5)]  # 5 x 240 stereo frames (4 B each)
    ts = [base + i * 10**8 for i in range(5)]
    _write_audio_bag(disk_env / BAG_REL, "/audio1/audio", list(zip(ts, chunks, strict=True)))

    out = derived.extract_sequence(SEQ, jpeg_workers=0)

    table = _read_audio_index(out)
    assert table.column("topic").to_pylist() == ["/audio1/audio"] * 5
    assert table.column("wav").to_pylist() == ["audio/audio1_audio.wav"] * 5
    assert table.column("ts_ns").to_pylist() == ts
    assert table.column("sample_offset").to_pylist() == [240 * i for i in range(5)]
    assert table.column("sample_count").to_pylist() == [240] * 5
    with wave.open(str(out / "audio" / "audio1_audio.wav"), "rb") as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (48000, 2, 2)
        assert w.getnframes() == 240 * 5
        assert w.readframes(w.getnframes()) == b"".join(chunks)
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["modalities"]["audio:/audio1/audio"]["count"] == 5


def test_mp3_audio_decoded_with_exact_sample_offsets(disk_env, tmp_path):
    """ffmpeg-encoded MP3 packets (one MPEG frame each): the decoded WAV exists, is
    48k stereo, and audio.parquet maps each packet to cumulative 1152-frame offsets
    that sum to the decoded WAV frame count."""
    packets = _ffmpeg_mp3_packets(tmp_path)
    base = 1700000000 * 10**9
    ts = [base + i * 10**8 for i in range(len(packets))]
    _write_audio_bag(disk_env / BAG_REL, "/audio1/audio", list(zip(ts, packets, strict=True)))

    out = derived.extract_sequence(SEQ, jpeg_workers=0)

    table = _read_audio_index(out)
    assert table.column("ts_ns").to_pylist() == ts
    assert table.column("sample_offset").to_pylist() == [1152 * i for i in range(len(packets))]
    assert table.column("sample_count").to_pylist() == [1152] * len(packets)
    with wave.open(str(out / "audio" / "audio1_audio.wav"), "rb") as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (48000, 2, 2)
        assert w.getnframes() == 1152 * len(packets)  # cumulative frames == decoded WAV


def test_mp3_block_frames_validation():
    """_mp3_block_frames counts complete frames per block and rejects unsupported
    or truncated layouts instead of inferring offsets."""
    # byte2 0x94: bitrate index 9 (128 kbps), samplerate index 1 (48000 Hz) -> 384 B
    length = 144 * 128 * 1000 // 48000
    good = b"\xff\xfb\x94\x00" + b"\x00" * (length - 4)
    assert derived._mp3_block_frames(good) == 1152
    two = good + good
    assert derived._mp3_block_frames(two) == 2304
    with pytest.raises(ValueError, match="truncated"):
        derived._mp3_block_frames(good[:-1])
    with pytest.raises(ValueError, match="not a clean"):
        derived._mp3_block_frames(good + b"\x00")
    with pytest.raises(ValueError, match="MPEG 1"):
        mpeg2 = b"\xff\xe3\x50\x00" + b"\x00" * 100  # MPEG 2 Layer III header
        assert replay._mp3_frame_header(mpeg2, 0) is not None
        derived._mp3_block_frames(mpeg2)
    with pytest.raises(ValueError, match="48000"):
        # byte2 0x80: bitrate index 8 (112 kbps), samplerate index 0 = 44100 Hz
        mpeg1_44k = b"\xff\xfb\x80\x00"
        length = replay._mp3_frame_header(mpeg1_44k, 0)[0]
        derived._mp3_block_frames(mpeg1_44k + b"\x00" * (length - 4))


def test_pcm_incomplete_frame_rejected(disk_env, tmp_path):
    """A PCM packet that ends mid-frame (not a multiple of 4 bytes) fails the run and
    leaves no audio.parquet and no staged files behind."""
    base = 1700000000 * 10**9
    _write_audio_bag(
        disk_env / BAG_REL,
        "/audio1/audio",
        [(base, b"\x01" * 480), (base + 10**8, b"\x02" * 481)],
    )
    with pytest.raises(ValueError, match="mid-frame"):
        derived.extract_sequence(SEQ, jpeg_workers=0)
    out = derived.DERIVED_ROOT / SEQ
    assert not (out / "audio.parquet").exists()
    assert not list((out / "audio").glob("*.wav"))
    assert not list((out / "audio").glob("*.part"))
    assert not (out / "audio.parquet.part").exists()


def test_audio_backfill_preserves_finished_modalities(disk_env, tmp_path):
    """Resume: a manifest with finished non-audio modalities but no audio index
    backfills audio only, without rewriting the existing outputs."""
    base = 1700000000 * 10**9
    chunks = [b"\x07\x08" * 240, b"\x09\x0a" * 240]
    _write_audio_bag(
        disk_env / BAG_REL, "/audio1/audio", [(base, chunks[0]), (base + 10**8, chunks[1])]
    )

    out = derived.extract_sequence(SEQ, jpeg_workers=0)
    index = _read_audio_index(out)
    wav_path = out / "audio" / "audio1_audio.wav"
    wav_bytes = wav_path.read_bytes()
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))

    # simulate a legacy manifest without the audio entry (audio not yet extracted)
    for key in [k for k in manifest["modalities"] if k.startswith("audio:")]:
        del manifest["modalities"][key]
    (out / "audio.parquet").unlink()
    wav_path.unlink()
    (out / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    out2 = derived.extract_sequence(SEQ, jpeg_workers=0)
    assert out2 == out
    manifest2 = json.loads((out2 / "manifest.json").read_text(encoding="utf-8"))
    assert manifest2["modalities"]["audio:/audio1/audio"]["count"] == 2
    # audio backfilled byte-identically, and the other modalities untouched
    assert wav_path.read_bytes() == wav_bytes
    assert _read_audio_index(out2).num_rows == index.num_rows
    assert manifest2["modalities"].keys() >= manifest["modalities"].keys() | {"audio:/audio1/audio"}


def test_window_change_drops_stale_audio(disk_env, tmp_path):
    """A --start/--duration change invalidates the window: the old audio.parquet and
    WAVs are removed so stale audio is never falsely visible, then re-extracted."""
    base = 1700000000 * 10**9
    chunks = [b"\x03\x04" * 480 for _ in range(4)]  # 960 B = 240 stereo frames each
    _write_audio_bag(
        disk_env / BAG_REL, "/audio1/audio", [(base + i * 10**8, c) for i, c in enumerate(chunks)]
    )

    out = derived.extract_sequence(SEQ, jpeg_workers=0)
    assert (out / "audio.parquet").is_file()
    first_count = _read_audio_index(out).num_rows

    out2 = derived.extract_sequence(SEQ, jpeg_workers=0, start=0.0, duration=0.2)
    table = _read_audio_index(out2)
    # only packets in the 0.2 s window remain visible
    assert table.num_rows < first_count
    assert table.column("ts_ns").to_pylist() == [base, base + 10**8]
    # and the WAV on disk matches the new (shorter) index, not the stale one
    with wave.open(str(out2 / "audio" / "audio1_audio.wav"), "rb") as w:
        assert w.getnframes() == 2 * 240


BASE_NS = 1700000000 * 10**9
# two audio topics, packets interleaved in time
TWO_TOPICS = [
    ("/audio1/audio", [(BASE_NS + i * 10**8, b"\x01\x02" * 240) for i in range(3)]),
    ("/audio2/audio", [(BASE_NS + i * 10**8, b"\x03\x04" * 240) for i in range(2)]),
]


def _wav_name(topic: str) -> str:
    return f"{topic.strip('/').replace('/', '_')}.wav"


@pytest.fixture
def two_topic_out(disk_env):
    """Fresh extraction of the two-topic bag: (out, manifest, {topic: wav bytes})."""
    _write_audio_bag(disk_env / BAG_REL, TWO_TOPICS)
    out = derived.extract_sequence(SEQ, jpeg_workers=0)
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    wavs = {t: (out / "audio" / _wav_name(t)).read_bytes() for t, _ in TWO_TOPICS}
    return out, manifest, wavs


def _rewrite_manifest(out: Path, manifest: dict) -> None:
    (out / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


@pytest.mark.parametrize(
    "damage",
    [
        pytest.param("drop_one_key", id="partial-manifest"),
        pytest.param("drop_wav", id="missing-wav"),
        pytest.param("drop_index", id="missing-index"),
        pytest.param("truncate_index", id="index-missing-topic-rows"),
    ],
)
def test_inconsistent_audio_state_rebuilds_all_audio_topics(two_topic_out, damage):
    """Audio is one unit: one topic's manifest entry dropped (the original failure),
    one WAV deleted, the shared index deleted, or the index rewritten without one
    topic's rows all rebuild every audio topic and the shared index together, leaving
    non-audio artifacts untouched."""
    out, manifest, wavs = two_topic_out
    if damage == "drop_one_key":
        del manifest["modalities"]["audio:/audio2/audio"]  # the other stays marked done
    elif damage == "drop_wav":
        (out / "audio" / _wav_name("/audio2/audio")).unlink()
    elif damage == "drop_index":
        (out / "audio.parquet").unlink()
    else:
        table = _read_audio_index(out)
        pq.write_table(
            table.filter(pc.equal(table.column("topic"), "/audio1/audio")),
            out / "audio.parquet",
        )
    _rewrite_manifest(out, manifest)
    sentinel = out / "frames" / "sentinel.txt"
    sentinel.write_bytes(b"not audio")
    sentinel_mtime = sentinel.stat().st_mtime_ns

    out2 = derived.extract_sequence(SEQ, jpeg_workers=0)

    assert out2 == out
    manifest2 = json.loads((out2 / "manifest.json").read_text(encoding="utf-8"))
    assert manifest2["modalities"]["audio:/audio1/audio"]["count"] == 3
    assert manifest2["modalities"]["audio:/audio2/audio"]["count"] == 2
    table = _read_audio_index(out2)
    assert set(table.column("topic").to_pylist()) == {t for t, _ in TWO_TOPICS}
    assert table.num_rows == 5
    # both WAVs rebuilt byte-identically from the same packets
    for topic, data in wavs.items():
        assert (out2 / "audio" / _wav_name(topic)).read_bytes() == data
    # the non-audio artifact survived untouched
    assert sentinel.read_bytes() == b"not audio"
    assert sentinel.stat().st_mtime_ns == sentinel_mtime


def test_healthy_resume_with_outside_window_topic_skips_audio_rewrite(disk_env):
    """Healthy resume for a bounded window: the in-window topic's WAV and the index
    are not rewritten, and a second topic whose packets all fall outside the window
    does not make the resume look incomplete."""
    topics = [
        ("/audio1/audio", [(BASE_NS + i * 10**8, b"\x05\x06" * 240) for i in range(4)]),
        # all packets beyond the 0.2 s window
        ("/audio2/audio", [(BASE_NS + 10**9 + i * 10**8, b"\x07\x08" * 240) for i in range(2)]),
    ]
    _write_audio_bag(disk_env / BAG_REL, topics)
    out = derived.extract_sequence(SEQ, jpeg_workers=0, start=0.0, duration=0.2)
    assert set(_read_audio_index(out).column("topic").to_pylist()) == {"/audio1/audio"}
    wav_path = out / "audio" / _wav_name("/audio1/audio")
    index_path = out / "audio.parquet"
    stats = {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in (wav_path, index_path)}

    out2 = derived.extract_sequence(SEQ, jpeg_workers=0, start=0.0, duration=0.2)

    assert out2 == out
    for p, (mtime, data) in stats.items():
        assert p.stat().st_mtime_ns == mtime
        assert p.read_bytes() == data
    manifest2 = json.loads((out2 / "manifest.json").read_text(encoding="utf-8"))
    assert manifest2["modalities"]["audio:/audio1/audio"]["count"] == 2
    assert "audio:/audio2/audio" not in manifest2["modalities"]
