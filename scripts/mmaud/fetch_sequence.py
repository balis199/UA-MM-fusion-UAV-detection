"""Fetch a single MMAUD sequence from Hugging Face into MMAUD_DATA_DIR.

Use this when the external disk (D:\\MMAUD) is not connected: MMAUD_DATA_DIR then falls
back to the repo-local data/MMAUD (gitignored), and this runner pulls just one sequence's
small files there - ground-truth bag, audio WAVs, and a capped time-prefix of the
per-frame files - so small subsets can still be inspected (see src/thesis/mmaud/data.py).
The 12-55 GB sensor rosbags are only fetched with --include-rosbag; for full bags prefer
the external disk or scripts/mmaud/download.py.

Examples:
    uv run python scripts/mmaud/fetch_sequence.py --list-sequences
    uv run python scripts/mmaud/fetch_sequence.py Avata                 # default selection saved via select_sequence.py
    uv run python scripts/mmaud/fetch_sequence.py Avata --max-frames-per-modality 50
    uv run python scripts/mmaud/fetch_sequence.py m30s2 --max-frames-per-modality 0   # no frame files
    uv run python scripts/mmaud/fetch_sequence.py Avata --dry-run       # list only, download nothing
    uv run python scripts/mmaud/fetch_sequence.py m3e --include-rosbag  # 55 GB, loud warning
    # (the sequence is a positional argument, not --sequence)
"""

from __future__ import annotations

import argparse

from thesis.mmaud.data import fetch_sequence, get_sequence, list_sequences


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "sequence",
        nargs="?",
        default=None,
        help="sequence name (see --list-sequences); default: the saved selection",
    )
    parser.add_argument(
        "--list-sequences", action="store_true", help="list sequence names and exit"
    )
    parser.add_argument(
        "--max-frames-per-modality",
        type=int,
        default=200,
        help="cap on timestamped files per modality under V1/filesystem_format/<seq>/ "
        "(0 = none, -1 = all; default: %(default)s)",
    )
    parser.add_argument("--no-audio", action="store_true", help="skip the V2_V3 audio WAVs")
    parser.add_argument(
        "--include-rosbag",
        action="store_true",
        help="also fetch the sensor rosbag (12-55 GB, as parts + manifest); prefer D:\\MMAUD",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="list what would be fetched, download nothing"
    )
    parser.add_argument(
        "--workers", type=int, default=8, help="concurrent downloads (default: %(default)s)"
    )
    args = parser.parse_args()

    if args.list_sequences:
        for seq in list_sequences():
            print(seq)
        return

    sequence = args.sequence or get_sequence()
    if sequence is None:
        parser.error(
            "no sequence given and no saved selection (scripts/mmaud/select_sequence.py --set SEQ)"
        )

    max_frames = None if args.max_frames_per_modality < 0 else args.max_frames_per_modality
    paths = fetch_sequence(
        sequence,
        max_frames_per_modality=max_frames,
        include_audio=not args.no_audio,
        include_rosbag=args.include_rosbag,
        dry_run=args.dry_run,
        workers=args.workers,
    )
    print(f"{len(paths)} local files ready under MMAUD_DATA_DIR")


if __name__ == "__main__":
    main()
