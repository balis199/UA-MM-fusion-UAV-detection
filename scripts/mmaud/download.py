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
    python scripts/mmaud/download.py --list
    python scripts/mmaud/download.py --include "V1/filesystem_format/*"
    python scripts/mmaud/download.py --include "V1/rosbag/*" "V2_V3/*"
    python scripts/mmaud/download.py --include "V1/filesystem_format/Avata/*"
    python scripts/mmaud/download.py --exclude "V1/filesystem_format/*"
    python scripts/mmaud/download.py --workers 16
"""

from __future__ import annotations

import argparse
import os
from collections import defaultdict
from fnmatch import fnmatch
from pathlib import Path

# Must be set before huggingface_hub imports hf_xet.
os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")

from huggingface_hub import HfApi, get_token, snapshot_download

from thesis.paths import MMAUD_DATA_DIR

REPO_ID = "Yuan-Shenghai/MMAUD"  # MMAUD, arXiv 2402.03706 (github.com/ntu-aris/MMAUD)


def _positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive integer") from exc
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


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
    args = parser.parse_args()

    token = get_token()
    if token is None:
        print(
            "warning: no HF_TOKEN set; unauthenticated requests may be rate-limited. "
            "Create a read token at https://huggingface.co/settings/tokens and set it "
            "as the HF_TOKEN environment variable."
        )

    siblings = HfApi().dataset_info(args.repo_id, files_metadata=True).siblings
    if siblings is None:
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
