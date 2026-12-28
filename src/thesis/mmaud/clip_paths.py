"""Shared paths for saved MMAUD clip assignments and indexes."""

from pathlib import Path

from thesis.paths import REPO_ROOT

CLIP_ASSIGNMENTS_DIR = REPO_ROOT / "configs" / "mmaud" / "clip_assignments"
CANONICAL_CLIP_MANIFEST = CLIP_ASSIGNMENTS_DIR / "mmaud-sectioned-short-clips-v1.json"
# Retain the old import name without retaining a second default.
REVIEWED_CLIP_MANIFEST = CANONICAL_CLIP_MANIFEST


def clip_index_path(data_root: Path | str, manifest: Path | str) -> Path:
    return Path(data_root) / "indexes" / f"{Path(manifest).stem}.db"


def default_clip_index(data_root: Path | str) -> Path:
    return clip_index_path(data_root, CANONICAL_CLIP_MANIFEST)
