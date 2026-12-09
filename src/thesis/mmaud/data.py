"""MMAUD data access: one entry point for disk vs on-the-fly Hugging Face reads.

All upcoming MMAUD scripts and notebooks read files through `mmaud_path()` (or
`mmaud_url()` for streaming), never by hand-rolling `MMAUD_DATA_DIR` joins or
`hf_hub_download` calls:

- `mmaud_path(relative)` returns the file under `MMAUD_DATA_DIR` when it exists
  there, otherwise fetches just that file from Hugging Face (`REPO_ID`) into the
  HF cache via `hf_hub_download`. Either way the caller gets a plain `Path` to
  open with any library (PIL, numpy, rosbags, ...), exactly as when reading from
  disk. Nothing is written into the repo: the HF fallback goes to the HF cache,
  not to `data/MMAUD`.
- `mmaud_url(relative)` returns the remote URL of a file, for streaming / HTTP
  range reads of huge files (audio WAVs, rosbags) without downloading them fully.
- `mmaud_files(pattern, sequence=...)` lists dataset-relative file paths from the
  HF repo listing (the source of truth, so partial local copies don't hide files),
  falling back to the disk listing under `MMAUD_DATA_DIR` when offline.

Selected sequence: `set_sequence()` / `get_sequence()` persist the active sequence
to `SELECTED_SEQUENCE_FILE` under `MMAUD_DATA_DIR`, read back through
`thesis.paths.join` like any other dataset file. `mmaud_files()` applies it, so
downstream tasks (e.g. the rosbag replayer, TODO.md item 2) only show that
sequence instead of all sequences. Set it with `scripts/mmaud/select_sequence.py`.

Tests must cover both modes (TODO.md item 22): a populated local MMAUD_DATA_DIR
and the on-the-fly HF fallback (tiny fixtures or a mocked huggingface_hub).
"""

from __future__ import annotations

import re
import warnings
from fnmatch import fnmatch
from pathlib import Path, PureWindowsPath

from huggingface_hub import hf_hub_download, hf_hub_url, list_repo_files

from thesis.paths import MMAUD_DATA_DIR, join
from thesis.utils.json_io import load_json, save_json

REPO_ID = "Yuan-Shenghai/MMAUD"  # MMAUD, arXiv 2402.03706 (github.com/ntu-aris/MMAUD)

# file under MMAUD_DATA_DIR that stores the selected sequence
SELECTED_SEQUENCE_FILE = "selected_sequence.json"

# dataset-relative roots whose child directories are sequence names
_SEQUENCE_ROOTS = ("V1/filesystem_format", "V2_V3/filesystem_format", "V2_V3/audio")

# dataset-relative bag dirs (V1/rosbag, V2_V3/ground_truth, ...) whose bag file
# names are sequence names, e.g. V1/rosbag/Avata.bag
_BAG_DIRS = ("rosbag", "ground_truth")

# non-sequence bag names under the bag dirs
_NON_SEQUENCE_BAGS = ("calibration",)

# bag file suffix, incl. split parts: Avata.bag, Avata.bag.bz2, m3e.bag.part001, ...
_BAG_NAME_RE = re.compile(r"\.bag(?:\.bz2)?(?:\.parts\.json|\.part\d+|\.part)?$")


def _posix(relative: str | Path) -> str:
    """Dataset-relative path with forward slashes (HF filenames, glob patterns)."""
    return "/".join(PureWindowsPath(str(relative)).parts)


def mmaud_path(relative: str | Path, *, repo_id: str = REPO_ID) -> Path:
    """Local `Path` to an MMAUD file: from `MMAUD_DATA_DIR` when present there,
    else fetched on the fly from Hugging Face into the HF cache."""
    local = join(MMAUD_DATA_DIR, relative)
    if local.is_file():
        return local
    return Path(hf_hub_download(repo_id=repo_id, repo_type="dataset", filename=_posix(relative)))


def mmaud_url(relative: str | Path, *, repo_id: str = REPO_ID) -> str:
    """Remote URL of an MMAUD file, for streaming / range requests (no full download)."""
    return hf_hub_url(repo_id, _posix(relative), repo_type="dataset")


def _matches_sequence(rel_path: str, sequence: str) -> bool:
    """True when a dataset-relative path belongs to ``sequence``.

    Matches a path component equal to the sequence or starting with it, so one
    sequence string covers both the per-frame folders (``Avata/image/...``) and
    bag file names (``Avata_20230815.bag.bz2``).
    """
    return any(
        part == sequence or part.startswith(f"{sequence}_") or part.startswith(f"{sequence}.")
        for part in rel_path.split("/")
    )


def _disk_files() -> list[str]:
    """Dataset-relative paths of all files under `MMAUD_DATA_DIR` (empty if absent)."""
    root = Path(MMAUD_DATA_DIR)
    if not root.is_dir():
        return []
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())


def _repo_files(repo_id: str = REPO_ID) -> list[str]:
    """Dataset-relative paths of all files in the HF repo, falling back to the disk
    listing under `MMAUD_DATA_DIR` when the HF listing is unreachable (offline)."""
    try:
        return list_repo_files(repo_id, repo_type="dataset")
    except Exception as exc:
        warnings.warn(
            f"HF repo listing of {repo_id} failed ({exc}); "
            f"falling back to the disk listing under {MMAUD_DATA_DIR}",
            stacklevel=2,
        )
        return _disk_files()


def _all_files(*, sequence: str | None = None, repo_id: str = REPO_ID) -> list[str]:
    """All dataset-relative file paths (HF listing, disk fallback), filtered by
    ``sequence`` when given."""
    files = _repo_files(repo_id)
    if sequence is not None:
        files = [f for f in files if _matches_sequence(f, sequence)]
    return files


def mmaud_files(
    pattern: str = "*", *, sequence: str | None = None, repo_id: str = REPO_ID
) -> list[str]:
    """Dataset-relative file paths matching ``pattern`` (fnmatch against the relative
    path; default ``"*"`` is everything). When ``sequence`` is None, the saved
    selection (see `get_sequence`) is applied, so only that sequence's files are
    listed."""
    seq = sequence if sequence is not None else get_sequence()
    return sorted(f for f in _all_files(sequence=seq, repo_id=repo_id) if fnmatch(f, pattern))


def _sequence_name(rel_path: str) -> str | None:
    """The sequence a dataset-relative path belongs to: the child dir under a
    sequence root (``V1/filesystem_format/Avata/...`` -> ``Avata``) or the bag file
    stem under a bag dir (``V1/rosbag/Avata.bag`` -> ``Avata``)."""
    parts = rel_path.split("/")
    if len(parts) >= 3 and "/".join(parts[:2]) in _SEQUENCE_ROOTS:
        return parts[2]
    if len(parts) >= 3 and parts[0] in ("V1", "V2_V3") and parts[1] in _BAG_DIRS:
        name = _BAG_NAME_RE.sub("", parts[-1])
        if name and name not in _NON_SEQUENCE_BAGS:
            return name
    return None


def list_sequences(*, repo_id: str = REPO_ID) -> list[str]:
    """Sequence names present in the dataset (sequence roots + bag file names)."""
    return sorted({s for f in _repo_files(repo_id) if (s := _sequence_name(f)) is not None})


def _sequence_file() -> Path:
    return join(MMAUD_DATA_DIR, SELECTED_SEQUENCE_FILE)


def set_sequence(sequence: str | None) -> Path:
    """Persist the selected sequence (None clears it) to `SELECTED_SEQUENCE_FILE`
    under `MMAUD_DATA_DIR`, read back like any other dataset file via
    `thesis.paths.join`. Returns the file written."""
    path = _sequence_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    save_json(path, {"sequence": sequence or ""})
    return path


def get_sequence() -> str | None:
    """The saved selected sequence, or None when unset or the file is missing."""
    path = _sequence_file()
    if not path.is_file():
        return None
    value = load_json(path).get("sequence")
    return str(value) if value else None


def sequence_filter(sequence: str | None = None) -> str | None:
    """Effective sequence filter: explicit ``sequence``, else the saved selection."""
    return sequence if sequence is not None else get_sequence()
