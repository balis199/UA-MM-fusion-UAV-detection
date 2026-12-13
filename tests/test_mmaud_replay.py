"""Tests for the MMAUD rosbag replayer.

Both data-access modes are covered: a tiny fixture .bag written into a temp
MMAUD_DATA_DIR (disk mode), and the on-the-fly HF fallback with a mocked
huggingface_hub (so no full dataset is needed).
"""

from __future__ import annotations

from pathlib import Path
from unittest import mock

import numpy as np
import pytest
from rosbags.rosbag1 import Writer
from rosbags.typesys import Stores, get_typestore

from thesis.mmaud import data as mmaud_data
from thesis.mmaud import replay

SEQ = "TestSeq"
BAG_REL = f"V1/rosbag/{SEQ}.bag"
GT_BAG_REL = f"V1/ground_truth/{SEQ}.bag"


def _write_fixture_bag(path: Path, typestore) -> None:
    """Write a tiny bag with one Image, one PoseStamped and one PointCloud2 message."""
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
        c_img = writer.add_connection(
            "/usb_cam/image_raw", "sensor_msgs/msg/Image", typestore=typestore
        )
        c_pose = writer.add_connection(
            "/leica/pose/absolute", "geometry_msgs/msg/PoseStamped", typestore=typestore
        )
        c_pc = writer.add_connection(
            "/livox_mid360/lidar", "sensor_msgs/msg/PointCloud2", typestore=typestore
        )
        base = 1700000000 * 10**9
        writer.write(c_img, base, typestore.serialize_ros1(img, "sensor_msgs/msg/Image"))
        writer.write(
            c_pose, base + 10**9, typestore.serialize_ros1(pose, "geometry_msgs/msg/PoseStamped")
        )
        writer.write(
            c_pc, base + 2 * 10**9, typestore.serialize_ros1(pc, "sensor_msgs/msg/PointCloud2")
        )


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
    mmaud_data._repo_files.cache_clear() if hasattr(mmaud_data._repo_files, "cache_clear") else None
    monkeypatch.setattr(mmaud_data, "get_sequence", lambda: None)
    return root


def test_bag_info(disk_env):
    info = replay.bag_info(disk_env / BAG_REL)
    assert info["message_count"] == 3
    assert set(info["topics"]) == {
        "/usb_cam/image_raw",
        "/leica/pose/absolute",
        "/livox_mid360/lidar",
    }
    assert info["topics"]["/livox_mid360/lidar"]["msgcount"] == 1


def test_sequence_bags_disk_only(disk_env):
    bags = replay.sequence_bags(SEQ)
    assert sorted(bags["rosbag"]) == [BAG_REL]
    assert sorted(bags["ground_truth"]) == [GT_BAG_REL]
    assert bags["skipped"] == []


def test_sequence_filter_applied(disk_env, monkeypatch):
    monkeypatch.setattr(mmaud_data, "get_sequence", lambda: SEQ)
    assert replay.sequence_bags(None)["rosbag"] == [BAG_REL]
    assert replay.sequence_bags(mmaud_data.ALL)["rosbag"] == [BAG_REL]  # only one seq in fixture


def test_record_smoke(disk_env, tmp_path):
    out = replay.record([BAG_REL], tmp_path / "out.rrd", max_msgs=5, spawn=False)
    assert out.is_file() and out.stat().st_size > 0


def test_record_topic_filter(disk_env, tmp_path):
    out = replay.record([BAG_REL], tmp_path / "out.rrd", topics=["/usb_cam/image_raw"], spawn=False)
    assert out.is_file()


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
