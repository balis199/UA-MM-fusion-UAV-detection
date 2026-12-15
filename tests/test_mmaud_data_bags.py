"""Regression tests for `mmaud_bags` split-bag selection.

`mmaud_bags` must return only actual bag paths (`.bag` / `.bag.bz2`), never the
split parts (`*.partNNN`) or the manifest (`*.parts.json`); a split bag appears
once, as its assembled name, and only in the `kind` its manifest lives in. Both
data-access modes are covered: a temp local MMAUD_DATA_DIR and a mocked HF listing.
"""

from __future__ import annotations

from thesis.mmaud import data as mmaud_data

SEQ = "TestSeq"
SPLIT = "SplitSeq"
ROSBAG = f"V1/rosbag/{SEQ}.bag"
ROSBAG_BZ2 = f"V2_V3/rosbag/{SEQ}_20230815.bag.bz2"
GT_BAG = f"V2_V3/ground_truth/{SEQ}.bag"
# a split sensor bag: parts + manifest, no assembled file
SPLIT_ROSBAG = f"V1/rosbag/{SPLIT}.bag"
SPLIT_PARTS = [f"{SPLIT_ROSBAG}.part{n:03d}" for n in (1, 2)]
SPLIT_MANIFEST = f"{SPLIT_ROSBAG}.parts.json"
# a split ground-truth bag whose manifest must not leak into kind="rosbag"
SPLIT_GT = f"V2_V3/ground_truth/{SPLIT}.bag"
SPLIT_GT_MANIFEST = f"{SPLIT_GT}.parts.json"

ALL_FILES = [
    ROSBAG,
    ROSBAG_BZ2,
    GT_BAG,
    *SPLIT_PARTS,
    SPLIT_MANIFEST,
    SPLIT_GT_MANIFEST,
    "V1/rosbag/calibration.bag",
    f"V1/filesystem_format/{SEQ}/image/1700000000.jpg",
]


def _mock_listing(monkeypatch, files):
    monkeypatch.setattr(mmaud_data, "_repo_files", lambda repo_id=mmaud_data.REPO_ID: files)
    monkeypatch.setattr(
        mmaud_data, "_repo_file_set", lambda repo_id=mmaud_data.REPO_ID: frozenset(files)
    )
    monkeypatch.setattr(mmaud_data, "get_sequence", lambda: None)


def test_mmaud_bags_disk_mode(tmp_path, monkeypatch):
    """Local dataset: parts/manifest excluded, split bag as assembled name, per-kind."""
    root = tmp_path / "MMAUD"
    for rel in (ROSBAG, ROSBAG_BZ2, GT_BAG, *SPLIT_PARTS, SPLIT_MANIFEST, SPLIT_GT_MANIFEST):
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"")
    monkeypatch.setattr(mmaud_data, "MMAUD_DATA_DIR", root)
    _mock_listing(monkeypatch, ALL_FILES)

    assert mmaud_data.mmaud_bags(SEQ, kind="rosbag") == [ROSBAG, ROSBAG_BZ2]
    assert mmaud_data.mmaud_bags(SEQ, kind="ground_truth") == [GT_BAG]
    # split-only bag: assembled name once, in its own kind, no parts/manifest
    assert mmaud_data.mmaud_bags(SPLIT, kind="rosbag") == [SPLIT_ROSBAG]
    assert mmaud_data.mmaud_bags(SPLIT, kind="ground_truth") == [SPLIT_GT]
    # the ground-truth manifest must not leak the assembled bag into kind="rosbag"
    assert SPLIT_GT not in mmaud_data.mmaud_bags(SPLIT, kind="rosbag")
    # split-only status is preserved for the assembled name
    assert mmaud_data.bag_status(SPLIT_ROSBAG) == "split"
    assert mmaud_data.bag_status(ROSBAG) == "ok"


def test_mmaud_bags_mocked_hf_listing(monkeypatch):
    """Mocked HF listing (no disk): same selection rules from the Hub listing alone."""
    _mock_listing(monkeypatch, ALL_FILES)

    rosbag = mmaud_data.mmaud_bags(SEQ, kind="rosbag")
    assert rosbag == [ROSBAG, ROSBAG_BZ2]
    assert not any(".part" in b for b in rosbag)
    assert mmaud_data.mmaud_bags(SEQ, kind="ground_truth") == [GT_BAG]
    assert mmaud_data.mmaud_bags(SPLIT, kind="rosbag") == [SPLIT_ROSBAG]
    assert mmaud_data.mmaud_bags(SPLIT, kind="ground_truth") == [SPLIT_GT]
    assert SPLIT_GT not in mmaud_data.mmaud_bags(SPLIT, kind="rosbag")
