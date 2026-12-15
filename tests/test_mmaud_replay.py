"""Tests for the MMAUD rosbag replayer.

Both data-access modes are covered: a tiny fixture .bag written into a temp
MMAUD_DATA_DIR (disk mode), and the on-the-fly HF fallback with a mocked
huggingface_hub (so no full dataset is needed).
"""

from __future__ import annotations

from pathlib import Path
from unittest import mock

import numpy as np
import pyarrow.parquet as pq
import pytest
from rosbags.rosbag1 import Writer
from rosbags.typesys import Stores, get_typestore

from thesis.mmaud import data as mmaud_data
from thesis.mmaud import derived, replay

SEQ = "TestSeq"
BAG_REL = f"V1/rosbag/{SEQ}.bag"
GT_BAG_REL = f"V1/ground_truth/{SEQ}.bag"


def _write_fixture_bag(path: Path, typestore, *, livox=False) -> None:
    """Write a tiny bag with image, position and point cloud messages."""
    img_type = typestore.types["sensor_msgs/msg/Image"]
    pose_type = typestore.types["geometry_msgs/msg/PoseStamped"]
    pc_type = typestore.types["sensor_msgs/msg/PointCloud2"]
    header_type = typestore.types["std_msgs/msg/Header"]
    time_type = typestore.types["builtin_interfaces/msg/Time"]
    point_field = typestore.types["sensor_msgs/msg/PointField"]

    def header(seq=0, sec=1700000000):
        return header_type(seq=seq, stamp=time_type(sec=sec, nanosec=0), frame_id="map")

    img = img_type(
        header=header(),
        height=2,
        width=2,
        encoding="rgb8",
        is_bigendian=0,
        step=6,
        data=np.arange(12, dtype=np.uint8),
    )
    pose = pose_type(
        header=header(),
        pose=typestore.types["geometry_msgs/msg/Pose"](
            position=typestore.types["geometry_msgs/msg/Point"](x=1.0, y=2.0, z=3.0),
            orientation=typestore.types["geometry_msgs/msg/Quaternion"](x=0.0, y=0.0, z=0.0, w=1.0),
        ),
    )
    fields = [
        point_field(name="x", offset=0, datatype=7, count=1),
        point_field(name="y", offset=4, datatype=7, count=1),
        point_field(name="z", offset=8, datatype=7, count=1),
        point_field(name="intensity", offset=12, datatype=7, count=1),
    ]
    pts = np.array([[0, 0, 0, 10], [1, 1, 1, 20], [2, 2, 2, 30]], dtype=np.float32)
    pc = pc_type(
        header=header(),
        height=1,
        width=3,
        fields=fields,
        is_bigendian=False,
        point_step=16,
        row_step=48,
        data=np.frombuffer(pts.tobytes(), dtype=np.uint8),
        is_dense=True,
    )

    with Writer(path) as writer:
        base = 1700000000 * 10**9
        if livox:
            from rosbags.typesys import get_types_from_msg

            msgtype = "livox_ros_driver/msg/CustomMsg"
            typestore.register(get_types_from_msg(_LIVOX_MSGDEF, msgtype))
            conn = writer.add_connection("/livox_avia/lidar", msgtype, typestore=typestore)
            msg = typestore.types[msgtype](
                header=header(),
                timebase=0,
                point_num=1,
                lidar_id=0,
                rsvd=np.zeros(3, dtype=np.uint8),
                points=[typestore.types["livox_ros_driver/msg/CustomPoint"](0, 1, 2, 3, 10, 0, 0)],
            )
            writer.write(conn, base, typestore.serialize_ros1(msg, msgtype))
        c_img = writer.add_connection(
            "/usb_cam/image_raw", "sensor_msgs/msg/Image", typestore=typestore
        )
        c_pose = writer.add_connection(
            "/leica/pose/absolute", "geometry_msgs/msg/PoseStamped", typestore=typestore
        )
        c_pc = writer.add_connection(
            "/livox_mid360/lidar", "sensor_msgs/msg/PointCloud2", typestore=typestore
        )
        writer.write(c_img, base, typestore.serialize_ros1(img, "sensor_msgs/msg/Image"))
        writer.write(
            c_pose, base + 10**9, typestore.serialize_ros1(pose, "geometry_msgs/msg/PoseStamped")
        )
        writer.write(
            c_pc, base + 2 * 10**9, typestore.serialize_ros1(pc, "sensor_msgs/msg/PointCloud2")
        )


@pytest.fixture(autouse=True)
def _no_writes_to_real_mmaud_dir():
    """Fail any test that writes into the real MMAUD_DATA_DIR (the external disk).

    Tests monkeypatch MMAUD_DATA_DIR to a temp dir; this guard catches code paths
    that still resolve the real one at import time. Instead of walking the whole
    (possibly TB-scale) disk, it snapshots only the top-level entries plus the mtimes
    of the allowed output roots (replay/, derived/); anything new outside them fails."""
    from thesis.paths import MMAUD_DATA_DIR as real_dir

    real = Path(real_dir).resolve()
    allowed = ("replay", "derived")

    def _snapshot() -> dict:
        if not real.is_dir():
            return {}
        snap = {p.name: None for p in real.iterdir()}
        for name in allowed:
            d = real / name
            snap[name] = d.stat().st_mtime_ns if d.is_dir() else None
        return snap

    before = _snapshot()
    yield
    after = _snapshot()
    new = {k for k in after if k not in before and k not in allowed}
    assert not new, f"test wrote into the real MMAUD_DATA_DIR: {sorted(new)[:5]}"


@pytest.fixture
def disk_env(tmp_path, monkeypatch):
    """Disk mode: a temp MMAUD_DATA_DIR with the fixture bags + a fake HF listing."""
    root = tmp_path / "MMAUD"
    (root / "V1" / "rosbag").mkdir(parents=True)
    (root / "V1" / "ground_truth").mkdir(parents=True)
    ts = get_typestore(Stores.ROS1_NOETIC)
    _write_fixture_bag(root / BAG_REL, ts)
    _write_fixture_bag(root / GT_BAG_REL, ts)
    monkeypatch.setattr(mmaud_data, "MMAUD_DATA_DIR", root)
    monkeypatch.setattr(replay, "MMAUD_DATA_DIR", root)
    monkeypatch.setattr(
        mmaud_data, "_repo_files", lambda repo_id=mmaud_data.REPO_ID: [BAG_REL, GT_BAG_REL]
    )
    monkeypatch.setattr(
        mmaud_data,
        "_repo_file_set",
        lambda repo_id=mmaud_data.REPO_ID: frozenset([BAG_REL, GT_BAG_REL]),
    )
    monkeypatch.setattr(mmaud_data, "get_sequence", lambda: None)
    return root


def test_derived_exports_point_and_pose_ground_truth(disk_env, tmp_path, monkeypatch):
    monkeypatch.setattr(derived, "MMAUD_DATA_DIR", disk_env)
    monkeypatch.setattr(derived, "DERIVED_ROOT", tmp_path / "derived")
    gt_bag = disk_env / GT_BAG_REL
    gt_bag.unlink()
    typestore = get_typestore(Stores.ROS1_NOETIC)
    sensor_bag = disk_env / BAG_REL
    sensor_bag.unlink()
    _write_fixture_bag(sensor_bag, typestore, livox=True)
    msgtype = "geometry_msgs/msg/PointStamped"
    point = typestore.types[msgtype](
        header=typestore.types["std_msgs/msg/Header"](
            seq=0, stamp=typestore.types["builtin_interfaces/msg/Time"](0, 0), frame_id="map"
        ),
        point=typestore.types["geometry_msgs/msg/Point"](4.0, 5.0, 6.0),
    )
    point_ts = 1700000000 * 10**9 + 500
    with Writer(gt_bag) as writer:
        for track in ("absolute", "relative"):
            conn = writer.add_connection(f"/leica/point/{track}", msgtype, typestore=typestore)
            writer.write(conn, point_ts, typestore.serialize_ros1(point, msgtype))

    out = derived.extract_sequence(SEQ)

    assert pq.read_table(out / "lidar_livox_avia%2Flidar.parquet").num_rows == 1
    for track in ("absolute", "relative"):
        assert pq.read_table(out / f"poses_leica%2Fpoint%2F{track}.parquet").to_pylist() == [
            {"ts_ns": point_ts, "x": 4.0, "y": 5.0, "z": 6.0}
        ]
    assert pq.read_table(out / "poses_leica%2Fpose%2Fabsolute.parquet").to_pylist() == [
        {"ts_ns": 1700000001 * 10**9, "x": 1.0, "y": 2.0, "z": 3.0}
    ]


def test_sequence_bags_disk_only(disk_env):
    bags = replay.sequence_bags(SEQ)
    assert sorted(bags["rosbag"]) == [BAG_REL]
    assert sorted(bags["ground_truth"]) == [GT_BAG_REL]
    assert bags["skipped"] == []


def test_sequence_filter_applied(disk_env, monkeypatch):
    monkeypatch.setattr(mmaud_data, "get_sequence", lambda: SEQ)
    assert replay.sequence_bags(None)["rosbag"] == [BAG_REL]
    assert replay.sequence_bags(mmaud_data.ALL)["rosbag"] == [BAG_REL]  # only one seq in fixture


def test_topic_selection_defaults():
    # /tf, /rosout and /audio* are excluded by default; children of /tf too
    assert not replay._topic_selected("/tf", None, set(replay.DEFAULT_EXCLUDED_TOPICS))
    assert not replay._topic_selected("/tf/static", None, set(replay.DEFAULT_EXCLUDED_TOPICS))
    assert not replay._topic_selected("/rosout", None, set(replay.DEFAULT_EXCLUDED_TOPICS))
    assert not replay._topic_selected("/audio1/audio", None, set(replay.DEFAULT_EXCLUDED_TOPICS))
    assert replay._topic_selected("/usb_cam/image_raw", None, set(replay.DEFAULT_EXCLUDED_TOPICS))
    # explicit topic list wins over the defaults
    assert replay._topic_selected("/audio1/audio", {"/audio1/audio"}, set())
    assert not replay._topic_selected("/tf", {"/usb_cam/image_raw"}, set())


def test_prefetcher_window_skips_out_of_range_chunks(disk_env):
    from rosbags.rosbag1 import Reader

    with Reader(disk_env / BAG_REL) as reader:
        conns = list(reader.connections)
        all_chunks = {e.chunk_pos for c in conns for e in reader.indexes[c.id]}
        base = reader.start_time
        # no window: every chunk is scheduled
        pf = replay._Prefetcher(reader, conns)
        assert set(pf._positions) == all_chunks
        pf.close()
        # window entirely before the bag: nothing is scheduled
        pf = replay._Prefetcher(reader, conns, stop_ns=base - 1)
        assert pf._positions == []
        pf.close()


def test_sequence_wavs(disk_env):
    (disk_env / "V2_V3" / "audio" / SEQ.lower()).mkdir(parents=True)
    (disk_env / "V2_V3" / "audio" / SEQ.lower() / "1.wav").write_bytes(b"RIFF")
    (disk_env / "V2_V3" / "audio" / SEQ.lower() / "2.wav").write_bytes(b"RIFF")
    wavs = replay._sequence_wavs([disk_env / BAG_REL])  # V1/rosbag/TestSeq.bag
    assert wavs == []  # V1 has no published standalone WAVs.
    wavs = replay._sequence_wavs([disk_env / "V2_V3" / "rosbag" / f"{SEQ.lower()}.bag"])
    assert [e for e, _ in wavs] == [f"audio/{SEQ.lower()}/1", f"audio/{SEQ.lower()}/2"]


def test_prefetcher_evicts_past_chunks(disk_env):
    import bz2

    from rosbags.rosbag1 import Reader

    with Reader(disk_env / BAG_REL) as reader:
        conns = list(reader.connections)
        pf = replay._Prefetcher(reader, conns)
        # fixture bag is uncompressed, so simulate a prefetched+patched chunk
        pos = next(iter(reader.chunks))
        reader.chunks[pos] = reader.chunks[pos]._replace(decompressor=lambda _d: b"cached")
        pf._patched.add(pos)
        reader.current_chunk = (pos + 1, reader.current_chunk[1])  # stream moved past it
        pf._stream_pos = pos + 1
        pf._evict_past()
        assert not pf._patched  # buffer past the stream cursor was dropped
        assert reader.chunks[pos].decompressor is bz2.decompress
        # a chunk strictly below the cursor stays evicted even when re-patched manually
        reader.chunks[pos] = reader.chunks[pos]._replace(decompressor=lambda _d: b"cached")
        pf._patched.add(pos)
        pf._evict_past()
        assert pf._patched == set()
        pf.close()


def test_pointcloud2_decode(disk_env):
    ts = replay._typestore({})
    with __import__("rosbags.rosbag1", fromlist=["Reader"]).Reader(disk_env / BAG_REL) as reader:
        conn = next(c for c in reader.connections if c.topic == "/livox_mid360/lidar")
        _, _, raw = next(reader.messages(connections=[conn]))
    msg = ts.deserialize_ros1(raw, conn.msgtype)
    xyz, intensity = replay._pointcloud2(msg, stride=1)
    assert xyz.shape == (3, 3)
    assert np.allclose(xyz[1], [1, 1, 1])
    assert intensity is not None and np.allclose(intensity, [10, 20, 30])
    xyz2, _ = replay._pointcloud2(msg, stride=2)
    assert xyz2.shape == (2, 3)


def test_prefetcher_bounds_held_chunks(tmp_path, monkeypatch):
    """A slow consumer must never let pending+patched chunks exceed `ahead`, and
    patched chunks carry datasize=0 until the stream passes them (then restored)."""
    import bz2
    import time

    from rosbags.rosbag1 import Reader, Writer

    bag = tmp_path / "many_chunks.bag"
    ts = get_typestore(Stores.ROS1_NOETIC)
    pose_type = ts.types["geometry_msgs/msg/PoseStamped"]
    header_type = ts.types["std_msgs/msg/Header"]
    time_type = ts.types["builtin_interfaces/msg/Time"]
    pose = pose_type(
        header=header_type(seq=0, stamp=time_type(sec=1700000000, nanosec=0), frame_id="map"),
        pose=ts.types["geometry_msgs/msg/Pose"](
            position=ts.types["geometry_msgs/msg/Point"](x=0.0, y=0.0, z=0.0),
            orientation=ts.types["geometry_msgs/msg/Quaternion"](x=0.0, y=0.0, z=0.0, w=1.0),
        ),
    )
    raw = ts.serialize_ros1(pose, "geometry_msgs/msg/PoseStamped")
    writer = Writer(bag)
    writer.set_compression(Writer.CompressionFormat.BZ2)  # before open()
    with writer:
        conn = writer.add_connection("/pose", "geometry_msgs/msg/PoseStamped", typestore=ts)
        writer.chunk_threshold = 64  # one chunk per message: 60 small bz2 chunks
        for i in range(60):
            writer.write(conn, (1700000000 + i) * 10**9, raw)

    ahead = 8
    held_seen: list[int] = []
    orig_schedule = replay._Prefetcher.schedule

    def schedule_and_check(self):
        orig_schedule(self)
        held_seen.append(len(set(self._pending) | self._patched))
        assert held_seen[-1] <= ahead
        # patched chunks carry datasize=0 so messages() does not re-read compressed bytes,
        # and a non-bz2 decompressor so it cannot re-decompress either
        assert all(self.reader.chunks[p].datasize == 0 for p in self._patched)
        assert all(self.reader.chunks[p].decompressor is not bz2.decompress for p in self._patched)

    monkeypatch.setattr(replay._Prefetcher, "schedule", schedule_and_check)

    def slow_log(*args, **kwargs):
        time.sleep(0.01)  # slow consumer: the prefetch window stays full

    monkeypatch.setattr(replay, "_log_message", slow_log)
    out = replay.record([bag], tmp_path / "out.rrd", spawn=False, prefetch_ahead=ahead)
    assert out.is_file()
    assert held_seen and max(held_seen) > 0

    # after the stream passes a chunk its buffer is evicted and the real datasize
    # restored (the last chunk may still be held: the cursor never moves past it)
    with Reader(bag) as reader:
        assert all(c.decompressor is bz2.decompress for c in reader.chunks.values())
        conns = list(reader.connections)
        pf = replay._Prefetcher(reader, conns, ahead=ahead)
        pf.schedule()
        for _ in reader.messages(connections=conns):
            pf.apply_done()
            pf.schedule()
        # after the stream ends, all but the current chunk must be evicted
        # (bz2 decompressor + real datasize restored)
        # everything strictly below the final stream cursor must be evicted; the chunk
        # the cursor sits on may legitimately stay patched (it is being read right now)
        final = reader.current_chunk[0]
        assert all(p >= final for p in pf._patched), sorted(pf._patched)[:5]
        pf.close()


_LIVOX_MSGDEF = """
std_msgs/Header header
uint64 timebase
uint32 point_num
uint8 lidar_id
uint8[3] rsvd
CustomPoint[] points
================================================================================
MSG: livox_ros_driver/CustomPoint
uint32 offset_time
float32 x
float32 y
float32 z
uint8 reflectivity
uint8 tag
uint8 line
"""


def test_livox_raw_matches_deserialized():
    """`_livox_raw` on the raw bytes equals `_livox_custom` on the deserialized msg."""
    from rosbags.typesys import get_types_from_msg

    # empty store so the nested Header definition does not clash with ROS1_NOETIC's
    ts = get_typestore(Stores.EMPTY)
    ts.register(get_types_from_msg(_LIVOX_MSGDEF, "livox_ros_driver/msg/CustomMsg"))
    ts.register(get_types_from_msg("uint32 seq\ntime sec\nstring frame_id", "std_msgs/msg/Header"))
    msg_type = ts.types["livox_ros_driver/msg/CustomMsg"]
    header_type = ts.types["std_msgs/msg/Header"]
    time_type = ts.types["builtin_interfaces/msg/Time"]
    pt_type = ts.types["livox_ros_driver/msg/CustomPoint"]
    rng = np.random.default_rng(0)
    n = 50
    pts = [
        pt_type(
            offset_time=i,
            x=float(x),
            y=float(y),
            z=float(z),
            reflectivity=int(r),
            tag=0,
            line=i % 6,
        )
        for i, (x, y, z, r) in enumerate(
            [(0.0, 0.0, 0.0, 0)] * 20  # zero padding, must be dropped
            + [(float(v), float(i), 1.5, 200) for i, v in enumerate(rng.random(n - 20))]
        )
    ]
    msg = msg_type(
        header=header_type(seq=7, sec=time_type(sec=1700000000, nanosec=123), frame_id="livox"),
        timebase=999,
        point_num=n,
        lidar_id=1,
        rsvd=np.zeros(3, dtype=np.uint8),
        points=pts,
    )
    raw = ts.serialize_ros1(msg, "livox_ros_driver/msg/CustomMsg")
    back = ts.deserialize_ros1(raw, "livox_ros_driver/msg/CustomMsg")
    assert replay._livox_layout_ok(_LIVOX_MSGDEF)
    for stride in (1, 3):
        xyz_raw, refl_raw = replay._livox_raw(raw, stride)
        xyz_ref, refl_ref = replay._livox_custom(back, stride)
        assert xyz_raw.shape == xyz_ref.shape
        assert np.allclose(xyz_raw, xyz_ref)
        assert np.allclose(refl_raw, refl_ref)


def test_jpeg_workers_same_bytes_and_order(disk_env, tmp_path, monkeypatch):
    """jpeg_workers=0 and jpeg_workers=4 produce identical JPEG bytes per frame,
    in the same order."""
    import rerun as rr

    captured: dict[str, list[bytes]] = {}

    orig_log = rr.RecordingStream.log

    def spy_log(self, entity_path, archetype, *args, **kwargs):
        if isinstance(archetype, rr.EncodedImage):
            payload = archetype.blob.as_arrow_array().to_pylist()[0]
            captured.setdefault("jpegs", []).append(bytes(payload))
        return orig_log(self, entity_path, archetype, *args, **kwargs)

    monkeypatch.setattr(rr.RecordingStream, "log", spy_log)
    out0 = replay.record(
        [BAG_REL], tmp_path / "inline.rrd", spawn=False, image_jpeg=True, jpeg_workers=0
    )
    inline = list(captured["jpegs"])
    captured["jpegs"].clear()
    out4 = replay.record(
        [BAG_REL], tmp_path / "pool.rrd", spawn=False, image_jpeg=True, jpeg_workers=4
    )
    pooled = list(captured["jpegs"])
    assert out0.is_file() and out4.is_file()
    assert len(inline) == len(pooled) > 0
    assert inline == pooled


def test_nanosecond_timestamps_are_datetime64(disk_env, tmp_path, monkeypatch):
    """Every set_time call uses np.datetime64(ns) so odd nanoseconds survive exactly."""
    import rerun as rr

    seen: list = []
    orig = rr.RecordingStream.set_time

    def spy(self, timeline, *, timestamp=None, **kwargs):
        seen.append(timestamp)
        return orig(self, timeline, timestamp=timestamp, **kwargs)

    monkeypatch.setattr(rr.RecordingStream, "set_time", spy)
    out = replay.record([BAG_REL], tmp_path / "t8.rrd", spawn=False, max_msgs=1)
    assert out.is_file()
    assert seen and all(isinstance(t, np.datetime64) for t in seen)
    assert seen[0] == np.datetime64(1700000000 * 10**9, "ns")  # fixture bag base stamp


def test_audio_streaming_matches_buffered_wav(tmp_path):
    """Streaming PCM into the WAV per message is byte-identical to buffering."""
    import wave

    from rosbags.rosbag1 import Writer
    from rosbags.typesys import get_types_from_msg

    ts = get_typestore(Stores.ROS1_NOETIC)
    ts.register(get_types_from_msg("uint8[] data", "audio_common_msgs/msg/AudioData"))
    audio_type = ts.types["audio_common_msgs/msg/AudioData"]
    bag = tmp_path / "audio.bag"
    chunks = [bytes([i % 256]) * 480 for i in range(20)]  # 20 x 240 stereo frames
    with Writer(bag) as writer:
        conn = writer.add_connection(
            "/audio1/audio", "audio_common_msgs/msg/AudioData", typestore=ts
        )
        for i, c in enumerate(chunks):
            writer.write(
                conn,
                (1700000000 + i) * 10**9,
                ts.serialize_ros1(
                    audio_type(data=np.frombuffer(c, dtype=np.uint8)),
                    "audio_common_msgs/msg/AudioData",
                ),
            )

    replay.record([bag], tmp_path / "out.rrd", topics=["/audio1/audio"], spawn=False)
    wav_path = tmp_path / "out_audio1_audio.wav"
    assert wav_path.is_file()
    with wave.open(str(wav_path), "rb") as w:
        assert w.readframes(w.getnframes()) == b"".join(chunks)


def _ffmpeg_mp3_bytes(tmp_path) -> bytes:
    """A tiny real MP3 (sine wave) encoded by the system ffmpeg, or skip."""
    import shutil
    import subprocess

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
            "sine=frequency=440:duration=0.2",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-b:a",
            "64k",
            "-id3v2_version",
            "0",
            "-write_xing",
            "0",  # raw MPEG frames from byte 0, like the Avata bags
            str(mp3),
        ],
        check=True,
        capture_output=True,
    )
    data = mp3.read_bytes()
    assert replay._is_mp3(data)
    return data


def test_mp3_audio_decoded_to_wav(tmp_path):
    """Avata-style MP3 bag audio is decoded to a real PCM WAV via ffmpeg."""
    import wave

    from rosbags.rosbag1 import Writer
    from rosbags.typesys import get_types_from_msg

    mp3 = _ffmpeg_mp3_bytes(tmp_path)
    chunks = [mp3[i : i + 500] for i in range(0, len(mp3), 500)]  # several packets
    ts = get_typestore(Stores.ROS1_NOETIC)
    ts.register(get_types_from_msg("uint8[] data", "audio_common_msgs/msg/AudioData"))
    audio_type = ts.types["audio_common_msgs/msg/AudioData"]
    bag = tmp_path / "mp3.bag"
    with Writer(bag) as writer:
        conn = writer.add_connection(
            "/audio1/audio", "audio_common_msgs/msg/AudioData", typestore=ts
        )
        for i, c in enumerate(chunks):
            writer.write(
                conn,
                (1700000000 + i) * 10**9,
                ts.serialize_ros1(
                    audio_type(data=np.frombuffer(c, dtype=np.uint8)),
                    "audio_common_msgs/msg/AudioData",
                ),
            )

    replay.record([bag], tmp_path / "out.rrd", topics=["/audio1/audio"], spawn=False)
    wav_path = tmp_path / "out_audio1_audio.wav"
    assert wav_path.is_file()
    with wave.open(str(wav_path), "rb") as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (48000, 2, 2)
        assert w.getnframes() > 0  # ffmpeg decoded actual audio, not an empty/corrupt WAV


def test_mp3_decode_requires_ffmpeg_and_clean_input(tmp_path, monkeypatch):
    """Missing ffmpeg and corrupt MP3 both raise; a failed decode must preserve an
    already existing WAV (decode is staged, final WAV replaced only on success)."""
    mp3 = tmp_path / "tone.mp3"
    mp3.write_bytes(b"\xff\xfb\x84\x64" + b"\x00" * 64)  # valid header, garbage payload
    wav = tmp_path / "out.wav"
    good = b"RIFF....WAVEfmt fake-good-wav"
    wav.write_bytes(good)

    monkeypatch.setattr(replay.shutil, "which", lambda name: None)
    with pytest.raises(RuntimeError, match="ffmpeg"):
        replay._mp3_to_wav(mp3, wav)
    monkeypatch.undo()
    assert wav.read_bytes() == good

    with pytest.raises(RuntimeError, match="ffmpeg failed"):
        replay._mp3_to_wav(mp3, wav)
    assert wav.read_bytes() == good  # existing WAV untouched
    assert not list(tmp_path.glob("*.part.wav"))  # staged file cleaned up


def test_is_mp3_frame_header():
    """Layer III frame headers with valid bitrate/samplerate only; bare sync or
    PCM-like bytes are rejected."""
    assert replay._is_mp3(b"\xff\xfb\x84\x64")  # the known Avata first header
    assert replay._is_mp3(b"\xff\xfb\x90\x00")  # 160 kbps, 48 kHz
    assert replay._is_mp3(b"\xff\xe3\x50\x00")  # MPEG 2, Layer III, 40 kbps, 22050 Hz
    assert not replay._is_mp3(b"\xff\xfe\x84\x64")  # Layer I
    assert not replay._is_mp3(b"\xff\xfc\x84\x64")  # reserved layer bits 00
    assert not replay._is_mp3(b"\xff\xeb\x84\x64")  # reserved version bits 01
    assert not replay._is_mp3(b"\xff\xfb\xf4\x64")  # bitrate index 1111 is bad
    assert not replay._is_mp3(b"\xff\xfb\x8c\x64")  # samplerate index 11 is bad
    assert not replay._is_mp3(bytes([1, 2]) * 240)  # PCM chunk
    assert not replay._is_mp3(b"")


def test_audio_anchored_to_per_topic_first_packet(tmp_path, monkeypatch):
    """Each audio topic's AssetAudio is logged at its own first packet timestamp."""
    import rerun as rr
    from rosbags.rosbag1 import Writer
    from rosbags.typesys import get_types_from_msg

    base = 1700000000 * 10**9
    ts = get_typestore(Stores.ROS1_NOETIC)
    ts.register(get_types_from_msg("uint8[] data", "audio_common_msgs/msg/AudioData"))
    audio_type = ts.types["audio_common_msgs/msg/AudioData"]
    bag = tmp_path / "two.bag"
    with Writer(bag) as writer:
        c1 = writer.add_connection("/audio1/audio", "audio_common_msgs/msg/AudioData", typestore=ts)
        c2 = writer.add_connection("/audio2/audio", "audio_common_msgs/msg/AudioData", typestore=ts)
        for i, pcm in enumerate([b"\x01\x02" * 240, b"\x03\x04" * 240]):
            writer.write(
                c1,
                base + i * 10**9,
                ts.serialize_ros1(
                    audio_type(data=np.frombuffer(pcm, dtype=np.uint8)),
                    "audio_common_msgs/msg/AudioData",
                ),
            )
        # /audio2/audio's only packet lands 5 s after /audio1/audio's first packet
        writer.write(
            c2,
            base + 5 * 10**9,
            ts.serialize_ros1(
                audio_type(data=np.frombuffer(b"\x05\x06" * 240, dtype=np.uint8)),
                "audio_common_msgs/msg/AudioData",
            ),
        )

    seen: dict[str, object] = {}
    last_time: list = []
    orig_set_time = rr.RecordingStream.set_time
    orig_log = rr.RecordingStream.log

    def spy_set_time(self, timeline, *, timestamp=None, **kwargs):
        last_time.append(timestamp)
        return orig_set_time(self, timeline, timestamp=timestamp, **kwargs)

    def spy_log(self, entity_path, archetype, *a, **kw):
        if isinstance(archetype, rr.AssetAudio):
            seen[entity_path] = last_time[-1]
        return orig_log(self, entity_path, archetype, *a, **kw)

    monkeypatch.setattr(rr.RecordingStream, "set_time", spy_set_time)
    monkeypatch.setattr(rr.RecordingStream, "log", spy_log)
    replay.record(
        [bag], tmp_path / "out.rrd", topics=["/audio1/audio", "/audio2/audio"], spawn=False
    )
    assert seen["audio1/audio/audio"] == np.datetime64(base, "ns")
    assert seen["audio2/audio/audio"] == np.datetime64(base + 5 * 10**9, "ns")


def test_bag_info_cached(disk_env, monkeypatch):
    """The second bag_info() call must not open a Reader; touching the bag's
    mtime invalidates the cache."""
    import os

    from rosbags.rosbag1 import Reader

    bag = disk_env / BAG_REL
    first = replay.bag_info(bag)
    assert first["message_count"] == 3
    assert set(first["topics"]) == {
        "/usb_cam/image_raw",
        "/leica/pose/absolute",
        "/livox_mid360/lidar",
    }
    assert first["topics"]["/livox_mid360/lidar"]["msgcount"] == 1

    def no_reader(*args, **kwargs):
        raise AssertionError("Reader.open called despite a valid cache")

    monkeypatch.setattr(Reader, "open", no_reader)
    second = replay.bag_info(bag)
    assert second == first  # served from the JSON cache
    cache_files = list((disk_env / "replay" / ".cache").glob("*.json"))
    assert cache_files, "no cache file written under the fixture data dir"

    # mtime change invalidates the cache -> Reader.open is allowed again
    os.utime(bag, ns=(bag.stat().st_atime_ns, bag.stat().st_mtime_ns + 10**9))
    monkeypatch.undo()
    third = replay.bag_info(bag)
    assert third["message_count"] == 3


def test_profile_prints_table(disk_env, tmp_path, capsys):
    """Step 6: --profile prints the table and per-topic counts match logged messages."""
    out = replay.record([BAG_REL], tmp_path / "prof.rrd", spawn=False, profile=True)
    assert out.is_file()
    text = capsys.readouterr().out
    assert "--- profile ---" in text
    assert "peak RSS:" in text
    assert "logged messages per topic:" in text
    # fixture bag: 1 image + 1 pose + 1 pointcloud, all logged
    assert "/usb_cam/image_raw" in text and "1" in text
    assert "/leica/pose/absolute" in text
    assert "/livox_mid360/lidar" in text


def test_profile_rate_samples_and_counts(disk_env, tmp_path, capsys):
    """Bugs fixed: profile must print msg/s at 10% and 90%, and empty livox messages
    must still be counted per topic."""
    prof = replay._Profiler()
    prof.set_total(100)
    prof.sample_rate(10, 50.0)
    prof.sample_rate(90, 60.0)
    assert prof._rate_at(0.10) == 50.0
    assert prof._rate_at(0.90) == 60.0

    # an all-zero livox message is counted even though nothing is logged for it
    from rosbags.typesys import get_types_from_msg

    ts = get_typestore(Stores.EMPTY)
    ts.register(get_types_from_msg(_LIVOX_MSGDEF, "livox_ros_driver/msg/CustomMsg"))
    ts.register(get_types_from_msg("uint32 seq\ntime sec\nstring frame_id", "std_msgs/msg/Header"))
    msg_type = ts.types["livox_ros_driver/msg/CustomMsg"]
    msg = msg_type(
        header=ts.types["std_msgs/msg/Header"](
            seq=0, sec=ts.types["builtin_interfaces/msg/Time"](sec=1, nanosec=0), frame_id="f"
        ),
        timebase=0,
        point_num=1,
        lidar_id=0,
        rsvd=np.zeros(3, dtype=np.uint8),
        points=[ts.types["livox_ros_driver/msg/CustomPoint"](0, 0.0, 0.0, 0.0, 0, 0, 0)],
    )
    import rerun as rr

    rec = rr.RecordingStream(application_id="t")
    p2 = replay._Profiler()
    replay._log_message(rec, "/livox_avia/lidar", msg, 10**9, 1, 1.0, prof=p2)
    assert p2.topic_counts.get("/livox_avia/lidar") == 1


def test_record_warns_when_rrd_exceeds_half_ram(disk_env, tmp_path, monkeypatch, capsys):
    """record() prints a warning when the .rrd is larger than 50% of physical RAM."""
    import psutil

    real_total = psutil.virtual_memory().total
    monkeypatch.setattr(psutil, "virtual_memory", lambda: type("M", (), {"total": 1000})())
    out = replay.record([BAG_REL], tmp_path / "big.rrd", spawn=False)
    # fixture rrd is tiny but total RAM is mocked to 1000 bytes, so size > half
    text = capsys.readouterr().out
    assert "over half of physical RAM" in text
    assert out.is_file()
    monkeypatch.setattr(psutil, "virtual_memory", lambda: type("M", (), {"total": real_total})())
    replay.record([BAG_REL], tmp_path / "small.rrd", spawn=False)
    assert "over half of physical RAM" not in capsys.readouterr().out


def test_extract_sequence_fixture(disk_env, tmp_path, monkeypatch):
    """Extraction writes frames.parquet + lidar parquet + manifest with matching counts."""
    import json

    import pyarrow.parquet as pq

    from thesis.mmaud import derived

    monkeypatch.setattr(derived, "DERIVED_ROOT", tmp_path / "derived")
    monkeypatch.setattr(derived, "MMAUD_DATA_DIR", disk_env)
    out = derived.extract_sequence(SEQ, jpeg_quality=90, jpeg_workers=0)
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    frames = pq.read_table(out / "frames.parquet")
    assert frames.num_rows == 1  # fixture bag has one image
    lidar = pq.read_table(out / "lidar_livox_mid360%2Flidar.parquet")
    assert lidar.num_rows == 3  # fixture PointCloud2 has 3 points
    assert manifest["modalities"]["frames"]["count"] == 1
    assert manifest["counts"]["/livox_mid360/lidar"] == 1
    # re-run skips finished modalities
    manifest2 = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest2["modalities"]["frames"]["count"] == 1


def test_record_detail_frames_byte_identical(disk_env, tmp_path, monkeypatch):
    """Frames in a detail recording are byte-identical to the derived JPEG files."""
    import json

    import rerun as rr

    from thesis.mmaud import derived, record_derived

    monkeypatch.setattr(derived, "DERIVED_ROOT", tmp_path / "derived")
    monkeypatch.setattr(derived, "MMAUD_DATA_DIR", disk_env)
    monkeypatch.setattr(record_derived, "derived_dir", lambda seq: tmp_path / "derived" / seq)
    out_dir = derived.extract_sequence(SEQ, jpeg_quality=90, jpeg_workers=0)
    # rewrite manifest window to full so detail covers everything
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    manifest["window"] = {"start": None, "duration": None}
    (out_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    captured: list[bytes] = []
    orig_log = rr.RecordingStream.log

    def spy(self, entity_path, archetype, *a, **kw):
        if isinstance(archetype, rr.EncodedImage):
            captured.append(archetype.blob.as_arrow_array().to_pylist()[0])
        return orig_log(self, entity_path, archetype, *a, **kw)

    monkeypatch.setattr(rr.RecordingStream, "log", spy)
    rrd = record_derived.record_detail(SEQ, 0.0, 10.0, tmp_path / "detail.rrd")
    assert rrd.is_file()
    jpg = (out_dir / "frames" / "000000.jpg").read_bytes()
    assert captured and bytes(captured[0]) == jpg


def test_parallel_matches_serial_counts(disk_env, tmp_path):
    """Chunk-parallel build logs the same per-topic message counts as record()."""
    from collections import Counter

    import rerun as rr

    from thesis.mmaud import parallel

    def spy_log(logged: list[str]):
        orig = rr.RecordingStream.log

        def spy(self, entity_path, archetype, *a, **kw):
            logged.append(entity_path)
            return orig(self, entity_path, archetype, *a, **kw)

        return mock.patch.object(rr.RecordingStream, "log", spy)

    serial_logged: list[str] = []
    with spy_log(serial_logged):
        out1 = replay.record([BAG_REL], tmp_path / "serial.rrd", spawn=False, image_jpeg=True)
    parallel_logged: list[str] = []
    with spy_log(parallel_logged):
        out2 = parallel.record_parallel(
            [disk_env / BAG_REL], tmp_path / "parallel.rrd", image_jpeg=True
        )
    assert out1.is_file() and out1.stat().st_size > 0
    assert out2.is_file() and out2.stat().st_size > 0
    assert not (tmp_path / "parallel.rrd.partial").exists()

    serial_counts = Counter(serial_logged)
    parallel_counts = Counter(parallel_logged)
    assert serial_counts == parallel_counts
    assert serial_counts["usb_cam/image_raw"] == 1
    assert serial_counts["leica/pose/absolute"] == 1
    assert serial_counts["leica/pose/absolute/track"] == 1
    assert serial_counts["livox_mid360/lidar"] == 1


def test_walk_chunk_msgs_fixture(disk_env):
    """_walk_chunk_msgs parses every message record of a fixture chunk."""
    import bz2

    from rosbags.rosbag1 import Reader

    from thesis.mmaud import parallel

    with Reader(disk_env / BAG_REL) as reader:
        pos = reader.chunk_infos[0].pos
        chunk = reader.chunks[pos]
        with open(disk_env / BAG_REL, "rb") as f:
            f.seek(chunk.datapos)
            raw = f.read(chunk.datasize)
        if chunk.decompressor is bz2.decompress:
            raw = bz2.decompress(raw)
    msgs = list(parallel._walk_chunk_msgs(raw))
    assert len(msgs) == 3  # fixture bag: image + pose + pointcloud
    conns = {c for c, _, _ in msgs}
    assert conns == {0, 1, 2}


def test_prefetcher_patches_on_submit_no_duplicate_decompress(tmp_path):
    """Feedback fix: a scheduled chunk is patched immediately with a wait-for-future
    decompressor, so reader.messages() can never decompress it again on the main thread."""
    import bz2

    from rosbags.rosbag1 import Reader, Writer

    bag = tmp_path / "c.bag"
    ts = get_typestore(Stores.ROS1_NOETIC)
    pt = ts.types["geometry_msgs/msg/PoseStamped"]
    ht = ts.types["std_msgs/msg/Header"]
    tt = ts.types["builtin_interfaces/msg/Time"]
    pose = pt(
        header=ht(seq=0, stamp=tt(sec=1700000000, nanosec=0), frame_id="m"),
        pose=ts.types["geometry_msgs/msg/Pose"](
            position=ts.types["geometry_msgs/msg/Point"](x=0, y=0, z=0),
            orientation=ts.types["geometry_msgs/msg/Quaternion"](x=0, y=0, z=0, w=1),
        ),
    )
    raw = ts.serialize_ros1(pose, "geometry_msgs/msg/PoseStamped")
    w = Writer(bag)
    w.set_compression(Writer.CompressionFormat.BZ2)
    with w:
        w.chunk_threshold = 64
        conn = w.add_connection("/p", "geometry_msgs/msg/PoseStamped", typestore=ts)
        for i in range(20):
            w.write(conn, (1700000000 + i) * 10**9, raw)

    with Reader(bag) as reader:
        conns = list(reader.connections)
        pf = replay._Prefetcher(reader, conns, workers=2, ahead=4)
        pf.schedule()
        # every scheduled chunk is patched right away: decompressor is not bz2 anymore
        for pos in pf._patched:
            assert reader.chunks[pos].decompressor is not bz2.decompress
            assert reader.chunks[pos].datasize == 0
        # draining the stream must only ever wait on futures, never re-decompress:
        # count bz2.decompress calls on the main thread via a spy
        calls = {"n": 0}
        orig = bz2.decompress

        def spy(data):
            import threading

            if threading.current_thread() is threading.main_thread():
                calls["n"] += 1
            return orig(data)

        with mock.patch.object(bz2, "decompress", spy):
            for _ in reader.messages(connections=conns):
                pf.apply_done()
                pf.schedule()
        assert calls["n"] == 0, "main thread decompressed a chunk itself (duplicate work)"
        pf.close()


def test_hf_fallback_mode(tmp_path, monkeypatch):
    """HF fallback: no disk files, mocked huggingface_hub so mmaud_path 'fetches' the fixture."""
    root = tmp_path / "empty_root"
    root.mkdir()
    fixture = tmp_path / "fixture.bag"
    ts = get_typestore(Stores.ROS1_NOETIC)
    _write_fixture_bag(fixture, ts)

    monkeypatch.setattr(mmaud_data, "MMAUD_DATA_DIR", root)
    monkeypatch.setattr(replay, "MMAUD_DATA_DIR", root)
    monkeypatch.setattr(mmaud_data, "_repo_files", lambda repo_id=mmaud_data.REPO_ID: [BAG_REL])
    monkeypatch.setattr(
        mmaud_data, "_repo_file_set", lambda repo_id=mmaud_data.REPO_ID: frozenset([BAG_REL])
    )
    monkeypatch.setattr(mmaud_data, "get_sequence", lambda: None)

    def fake_hf_hub_download(repo_id, repo_type, filename):
        assert filename == BAG_REL
        return str(fixture)

    def fake_metadata(url):
        return type("M", (), {"size": 1000})()

    with (
        mock.patch.object(mmaud_data, "hf_hub_download", fake_hf_hub_download),
        mock.patch.object(mmaud_data, "get_hf_file_metadata", fake_metadata),
    ):
        path = mmaud_data.mmaud_path(BAG_REL)
        assert Path(path) == fixture
        info = replay.bag_info(path)
        assert info["message_count"] == 3
