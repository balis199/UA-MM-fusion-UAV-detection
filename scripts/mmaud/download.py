"""Download the full MMAUD dataset from Hugging Face into MMAUD_DATA_DIR.

Pulls every file of the Yuan-Shenghai/MMAUD dataset repo (all sequences, all
modalities). The dataset is too big for the repo drive, so it goes to D:\\MMAUD
by default (repo-local data/MMAUD as fallback; override with the MMAUD_DATA_DIR
environment variable).

The repo double-stores the data (raw rosbags under V1/rosbag + V2_V3, plus the
extracted per-frame files under V1/filesystem_format), so download only the form
you need; for exploration you can also stream files straight from Hugging Face
via HfFileSystem/hf_hub_url without downloading at all.

Files are downloaded through huggingface_hub, which uses the Xet client for
Xet-backed files. High-performance Xet transfers are enabled by default;
--workers controls how many files the Hub downloads concurrently. Re-running
reuses completed files and the Hub's download metadata; Ctrl+C can be followed
by re-running the same command. For speed, log in with a read-only token
(https://huggingface.co/settings/tokens) via `uv run hf auth login` (saves to
~/.cache/huggingface/token) or set the HF_TOKEN environment variable.
Unauthenticated requests may be rate-limited. Never put the token in the repo.

Examples:
    uv run python scripts/mmaud/download.py --list
    uv run python scripts/mmaud/download.py --include "V1/filesystem_format/*"
    uv run python scripts/mmaud/download.py --include "V1/rosbag/*" "V2_V3/*"
    uv run python scripts/mmaud/download.py --include "V1/filesystem_format/Avata/*"
    uv run python scripts/mmaud/download.py --include "V1/filesystem_format/*" --no-xet   # many small files: plain HTTP
    uv run python scripts/mmaud/download.py --exclude "V1/filesystem_format/*"
    uv run python scripts/mmaud/download.py --workers 16
"""

from __future__ import annotations

import argparse
import os
import sys
from collections import defaultdict
from fnmatch import fnmatch
from pathlib import Path

# Must be set before huggingface_hub imports hf_xet. --no-xet disables xet entirely
# (set here because hf_xet reads the env at import time): use it for batches of many
# small files, where the xet high-performance bulk prepare stalls - plain HTTP per-file
# downloads are much faster there. Keep xet (default) for big files like the rosbags.
if "--no-xet" in sys.argv:
    os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")

import time
from types import SimpleNamespace

from huggingface_hub import HfApi, get_token, snapshot_download
from huggingface_hub.hf_api import RepoFile

from thesis.mmaud.data import REPO_ID
from thesis.paths import MMAUD_DATA_DIR


def _positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive integer") from exc
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def _list_repo_files(api: HfApi, repo_id: str, retries: int = 4) -> list:
    """All (rfilename, size) in the repo, as SimpleNamespace, via paginated tree pages.

    Uses list_repo_tree instead of dataset_info(files_metadata=True): the latter returns
    one large (~21 MB) JSON body which the HF CDN intermittently cuts mid-transfer
    ("peer closed connection"), while the paginated tree pages are small and reliable.
    Retries a few times anyway.
    """
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            return [
                SimpleNamespace(rfilename=f.path, size=f.size)
                for f in api.list_repo_tree(
                    repo_id, repo_type="dataset", recursive=True, expand=True
                )
                if isinstance(f, RepoFile)
            ]
        except Exception as exc:  # retry any transient HF/HTTP failure
            last_exc = exc
            print(f"repo listing attempt {attempt + 1}/{retries} failed: {exc}; retrying...")
            time.sleep(2**attempt)
    raise RuntimeError(f"repo listing of {repo_id} failed after {retries} attempts") from last_exc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "dataset_root",
        nargs="?",
        type=Path,
        default=MMAUD_DATA_DIR,
        help="Where to put the dataset (default: MMAUD_DATA_DIR, %(default)s)",
    )
    parser.add_argument(
        "--repo-id", default=REPO_ID, help="Hugging Face dataset repo (default: %(default)s)"
    )
    parser.add_argument(
        "--include",
        nargs="+",
        default=None,
        metavar="PATTERN",
        help="Only download files matching these glob patterns (default: everything)",
    )
    parser.add_argument(
        "--exclude",
        nargs="+",
        default=None,
        metavar="PATTERN",
        help="Skip files matching these glob patterns (applied after --include)",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="Only list the repo files by top-level directory (with sizes), do not download",
    )
    parser.add_argument(
        "--workers",
        type=_positive_int,
        default=16,
        help="Concurrent file downloads (default: %(default)s)",
    )
    parser.add_argument(
        "--no-xet",
        action="store_true",
        help="Disable the xet transfer backend (plain HTTP per file). Faster for batches of "
        "many small files (e.g. V1/filesystem_format); the xet bulk prepare stalls there. "
        "Keep xet for big files like the rosbags.",
    )
    args = parser.parse_args()
    if args.no_xet:
        print("xet disabled (HF_HUB_DISABLE_XET=1): plain HTTP per file")

    token = get_token()
    if token is None:
        print(
            "warning: no HF_TOKEN set; unauthenticated requests may be rate-limited. "
            "Create a read token at https://huggingface.co/settings/tokens and set it "
            "as the HF_TOKEN environment variable."
        )

    siblings = _list_repo_files(HfApi(), args.repo_id)
    if not siblings:
        raise RuntimeError(f"Hugging Face returned no file metadata for {args.repo_id}")

    if args.list:
        by_prefix: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        for s in siblings:
            entry = by_prefix[s.rfilename.split("/")[0]]
            entry[0] += 1
            entry[1] += s.size or 0
        total_n = sum(v[0] for v in by_prefix.values())
        total_b = sum(v[1] for v in by_prefix.values())
        print(f"{args.repo_id}: {total_n:,} files, {total_b / 1e9:.1f} GB")
        for prefix, (count, size) in sorted(by_prefix.items(), key=lambda kv: -kv[1][1]):
            print(f"  {prefix:22s} {count:>7,} files  {size / 1e9:8.2f} GB")
        return

    include_patterns = args.include or []
    exclude_patterns = args.exclude or []
    included = [
        s
        for s in siblings
        if (not include_patterns or any(fnmatch(s.rfilename, p) for p in include_patterns))
        and not any(fnmatch(s.rfilename, p) for p in exclude_patterns)
    ]
    root = args.dataset_root.expanduser().resolve()
    have_n = todo_n = todo_b = 0
    todo_files: list[str] = []
    for s in included:
        size = s.size or 0
        local_file = root / s.rfilename
        if local_file.is_file() and local_file.stat().st_size == size:
            have_n += 1
        else:
            todo_n += 1
            todo_b += size
            todo_files.append(s.rfilename)
    print(
        f"Already present: {have_n:,}/{len(included):,} files; "
        f"to download: {todo_n:,} files ({todo_b / 1e9:.1f} GB)"
    )
    total_b = sum(s.size or 0 for s in included)
    try:
        if todo_files:
            snapshot_download(
                repo_id=args.repo_id,
                repo_type="dataset",
                local_dir=root,
                allow_patterns=todo_files,
                token=token,
                max_workers=args.workers,
            )
    except KeyboardInterrupt:
        print(
            "\nInterrupted; re-run the same command to reuse completed downloads and resume.",
            flush=True,
        )
        return
    print(f"Done: {len(included):,} files ({total_b:,} bytes) in {root}")


if __name__ == "__main__":
    main()
