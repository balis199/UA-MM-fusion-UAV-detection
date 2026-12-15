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
- `mmaud_bags(sequence, kind="rosbag"|"ground_truth")` lists a sequence's bag files;
  `bag_status(rel)` says whether a bag is `ok` (on disk), `split` (parts + manifest,
  needs reassembly), or `missing`; `disk_sequences()` lists the sequences whose sensor
  bag is complete on disk - what the replayer UI offers for selection.
- `fetch_sequence(sequence, ...)` downloads one sequence's small files (GT bag, audio,
  a capped time-prefix of per-frame files) from HF into `MMAUD_DATA_DIR`, so small
  subsets can be checked when the external disk is absent. The 12-55 GB sensor bags
  stay disk-only unless explicitly requested.

Selected sequence: `set_sequence()` / `get_sequence()` persist the active sequence
to `SELECTED_SEQUENCE_FILE` under `MMAUD_DATA_DIR`, read back through
`thesis.paths.join` like any other dataset file. `mmaud_files()` applies it, so
downstream tasks (e.g. the rosbag replayer) only show that
sequence instead of all sequences. Set it with `scripts/mmaud/select_sequence.py`.
Pass `sequence=ALL` to the listing helpers to ignore the saved selection.

Tests must cover both modes: a populated local MMAUD_DATA_DIR
and the on-the-fly HF fallback (tiny fixtures or a mocked huggingface_hub).
"""

from __future__ import annotations

import re
import warnings
from collections import defaultdict
from fnmatch import fnmatch
from functools import lru_cache
from pathlib import Path, PureWindowsPath

from huggingface_hub import (
    HfApi,
    get_hf_file_metadata,
    hf_hub_download,
    hf_hub_url,
    list_repo_files,
    snapshot_download,
)

from thesis.paths import MMAUD_DATA_DIR, join
from thesis.utils.json_io import load_json, save_json

REPO_ID = "Yuan-Shenghai/MMAUD"  # MMAUD, arXiv 2402.03706 (github.com/ntu-aris/MMAUD)

# file under MMAUD_DATA_DIR that stores the selected sequence
SELECTED_SEQUENCE_FILE = "selected_sequence.json"

# pass as `sequence=...` to the listing helpers to ignore the saved selection
ALL = "*"

# dataset-relative roots whose child directories are sequence names
_SEQUENCE_ROOTS = ("V1/filesystem_format", "V2_V3/filesystem_format", "V2_V3/audio")

# dataset-relative bag dirs (V1/rosbag, V2_V3/ground_truth, ...) whose bag file
# names are sequence names, e.g. V1/rosbag/Avata.bag
_BAG_DIRS = ("rosbag", "ground_truth")

# non-sequence bag names under the bag dirs
_NON_SEQUENCE_BAGS = ("calibration",)

# bag file suffix, incl. split parts: Avata.bag, Avata.bag.bz2, m3e.bag.part001, ...
_BAG_NAME_RE = re.compile(r"\.bag(?:\.bz2)?(?:\.parts\.json|\.part\d+|\.part)?$")

# suffix of an actual (possibly compressed) bag file, without split parts or manifest
_BAG_FILE_RE = re.compile(r"\.bag(?:\.bz2)?$")


def _posix(relative: str | Path) -> str:
    """Dataset-relative path with forward slashes (HF filenames, glob patterns)."""
    return "/".join(PureWindowsPath(str(relative)).parts)


def mmaud_path(
    relative: str | Path, *, repo_id: str = REPO_ID, warn_above_bytes: float = 1e9
) -> Path:
    """Local `Path` to an MMAUD file: from `MMAUD_DATA_DIR` when present there,
    else fetched on the fly from Hugging Face into the HF cache. Warns loudly when the
    HF fallback pulls a large file (> `warn_above_bytes`, default 1 GB) - for big files
    prefer the external disk or `fetch_sequence()`."""
    local = join(MMAUD_DATA_DIR, relative)
    if local.is_file():
        return local
    rel = _posix(relative)
    size = get_hf_file_metadata(hf_hub_url(repo_id, rel, repo_type="dataset")).size or 0
    if size > warn_above_bytes:
        warnings.warn(
            f"{rel} is not under {MMAUD_DATA_DIR}; fetching {size / 1e9:.1f} GB from HF into "
            f"the HF cache. For big files prefer the external disk (D:\\MMAUD) or "
            f"fetch_sequence() / scripts/mmaud/download.py.",
            stacklevel=2,
        )
    return Path(hf_hub_download(repo_id=repo_id, repo_type="dataset", filename=rel))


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


@lru_cache(maxsize=4)
def _repo_files(repo_id: str = REPO_ID) -> list[str]:
    """Dataset-relative paths of all files in the HF repo, falling back to the disk
    listing under `MMAUD_DATA_DIR` when the HF listing is unreachable (offline).
    Cached (the listing is 83k+ files); tests can reset via `_repo_files.cache_clear()`."""
    try:
        return list_repo_files(repo_id, repo_type="dataset")
    except Exception as exc:
        warnings.warn(
            f"HF repo listing of {repo_id} failed ({exc}); "
            f"falling back to the disk listing under {MMAUD_DATA_DIR}",
            stacklevel=2,
        )
        return _disk_files()


@lru_cache(maxsize=4)
def _repo_file_set(repo_id: str = REPO_ID) -> frozenset[str]:
    """The repo listing as a set, cached alongside `_repo_files` (83k+ entries)."""
    return frozenset(_repo_files(repo_id))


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
    listed; pass ``sequence=ALL`` to list all sequences regardless of the selection."""
    seq = sequence_filter(sequence)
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
    """Effective sequence filter: ``ALL`` -> None (no filter), explicit ``sequence`` ->
    itself, else the saved selection."""
    if sequence == ALL:
        return None
    return sequence if sequence is not None else get_sequence()


def mmaud_bags(
    sequence: str | None = None, *, kind: str = "rosbag", repo_id: str = REPO_ID
) -> list[str]:
    """Bag files (dataset-relative) of a sequence: ``kind="rosbag"`` -> `*/rosbag/<seq>*`
    sensor bags, ``kind="ground_truth"`` -> `*/ground_truth/<seq>.bag`. Split bags are
    represented by their assembled name derived from the `.parts.json` manifest
    (`m3e.bag.part001` + `m3e.bag.parts.json` -> `m3e.bag`). Applies the saved selection
    when ``sequence`` is None; pass ``ALL`` for all sequences."""
    seq = sequence_filter(sequence)
    files = _all_files(sequence=seq, repo_id=repo_id)
    in_kind = [f for f in files if f"/{kind}/" in f]
    bags = {
        f
        for f in in_kind
        if _BAG_FILE_RE.search(f.rsplit("/", 1)[-1])
        and _BAG_NAME_RE.sub("", f.rsplit("/", 1)[-1]) not in _NON_SEQUENCE_BAGS
    }
    # a split bag is listed once, as its assembled name, and only in the kind its
    # manifest lives in (the union above would otherwise leak it into every kind)
    bags |= {m[: -len(".parts.json")] for m in in_kind if m.endswith(".parts.json")}
    return sorted(bags)


def bag_status(
    relative: str | Path, *, repo_id: str = REPO_ID, repo_files: frozenset[str] | None = None
) -> str:
    """Status of a bag: ``"ok"`` when the assembled bag file exists under
    `MMAUD_DATA_DIR`; ``"split"`` when it is distributed as parts (a `<bag>.parts.json`
    manifest exists but the assembled bag is not on disk - reassemble with the dataset's
    `reassemble_bag.py`); ``"missing"`` when it is in the HF repo but not downloaded;
    ``"unknown"`` otherwise. Pass `repo_files` (a cached set) when checking many bags."""
    rel = _posix(relative)
    if join(MMAUD_DATA_DIR, rel).is_file():
        return "ok"
    if repo_files is None:
        repo_files = _repo_file_set(repo_id)
    if f"{rel}.parts.json" in repo_files or join(MMAUD_DATA_DIR, f"{rel}.parts.json").is_file():
        return "split"
    if rel in repo_files:
        return "missing"
    return "unknown"


def disk_sequences(*, repo_id: str = REPO_ID) -> list[str]:
    """Sequences whose sensor rosbag is complete on disk under `MMAUD_DATA_DIR`
    (assembled `.bag` present; split bags like `m3e` count as unavailable until
    reassembled). This is what the replayer UI offers for selection - HF-only sequences
    would stall on multi-GB downloads."""
    repo_files = _repo_file_set(repo_id)
    all_files = _repo_files(repo_id)
    out = []
    for seq in list_sequences(repo_id=repo_id):
        bags = [
            f
            for f in all_files
            if _matches_sequence(f, seq)
            and "/rosbag/" in f
            and ".bag" in f
            and _BAG_NAME_RE.sub("", f.rsplit("/", 1)[-1]) not in _NON_SEQUENCE_BAGS
            and f.endswith(".bag")
        ]
        if bags and all(
            bag_status(b, repo_id=repo_id, repo_files=repo_files) == "ok" for b in bags
        ):
            out.append(seq)
    return sorted(out)


def fetch_sequence(
    sequence: str,
    *,
    max_frames_per_modality: int | None = 200,
    include_audio: bool = True,
    include_rosbag: bool = False,
    dry_run: bool = False,
    workers: int = 8,
    repo_id: str = REPO_ID,
) -> list[Path]:
    """Download a single sequence from Hugging Face into `MMAUD_DATA_DIR` (repo-local
    `data/MMAUD` when the external disk is absent), so small subsets can be checked
    without `D:\\MMAUD`. Loudly prints what it fetches.

    Default selection: the sequence's ground-truth bag(s) (a few MB), its audio WAVs
    (`V2_V3/audio/<seq>/`, ~19 MB each), and up to `max_frames_per_modality` timestamped
    files per modality under `V1/filesystem_format/<seq>/` (names sort in time order, so
    this is a time prefix; None = all frames). The 12-55 GB sensor rosbag is only fetched
    with ``include_rosbag=True`` (as parts + manifest, with a size warning) - for full
    bags prefer the external disk or `scripts/mmaud/download.py`.

    Returns the local paths of the fetched files ([] on dry_run).
    """
    files = _all_files(sequence=sequence, repo_id=repo_id)
    gt_bags = [f for f in files if "/ground_truth/" in f and f.endswith(".bag")]
    audio = [f for f in files if f.startswith("V2_V3/audio/") and f.endswith(".wav")]
    frames = [f for f in files if f.startswith("V1/filesystem_format/")]
    bags = mmaud_bags(sequence, kind="rosbag", repo_id=repo_id)

    chosen = list(gt_bags)
    if include_audio:
        chosen += audio
    if max_frames_per_modality is not None:
        by_modality: dict[str, list[str]] = defaultdict(list)
        for f in frames:  # V1/filesystem_format/<seq>/<modality>/<timestamp>.<ext>
            by_modality[f.split("/")[3]].append(f)
        for modality in sorted(by_modality):
            chosen += sorted(by_modality[modality])[:max_frames_per_modality]
    else:
        chosen += frames
    if include_rosbag:
        for bag in bags:
            chosen += [f for f in files if f == bag or f.startswith(f"{bag}.")]
    chosen = sorted(set(chosen))

    sizes = {
        s.rfilename: s.size or 0
        for s in HfApi().dataset_info(repo_id, files_metadata=True).siblings
        if s.rfilename in set(chosen)
    }
    total = sum(sizes.values())
    n_frames = sum(1 for f in chosen if f.startswith("V1/filesystem_format/"))
    n_bag_files = sum(
        1
        for f in chosen
        if f not in gt_bags and f not in audio and not f.startswith("V1/filesystem_format/")
    )
    print(f"fetch_sequence({sequence!r}) -> {MMAUD_DATA_DIR}")
    print(
        f"  {len(chosen):,} files, {total / 1e9:.2f} GB: {len(gt_bags)} ground-truth bags, "
        f"{len(audio) if include_audio else 0} audio WAVs, {n_frames} frame files, "
        f"{n_bag_files} sensor-bag files"
        + (
            ""
            if include_rosbag
            else " (sensor bag EXCLUDED - include_rosbag=True or use D:\\MMAUD for it)"
        )
    )
    if include_rosbag and total > 1e9:
        warnings.warn(
            f"fetch_sequence({sequence!r}, include_rosbag=True) downloads {total / 1e9:.1f} GB "
            f"into {MMAUD_DATA_DIR}; the repo drive may not have room - prefer D:\\MMAUD.",
            stacklevel=2,
        )
    if dry_run:
        for f in chosen:
            print(f"    {f}")
        return []
    if chosen:
        snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            local_dir=Path(MMAUD_DATA_DIR),
            allow_patterns=chosen,
            max_workers=workers,
        )
    print(f"  done: {len(chosen)} files under {MMAUD_DATA_DIR}")
    return [join(MMAUD_DATA_DIR, f) for f in chosen]
