"""Select the active MMAUD sequence.

The selection is saved to `selected_sequence.json` under MMAUD_DATA_DIR and read
back through `thesis.paths.join`, exactly like any other dataset file (see
`src/thesis/mmaud/data.py`). All MMAUD helpers apply it: `mmaud_files()` lists
only that sequence's files, and downstream runners (e.g. the rosbag replayer,
TODO.md item 2) show only that sequence instead of all sequences.

Examples:
    uv run python scripts/mmaud/select_sequence.py --set Avata
    uv run python scripts/mmaud/select_sequence.py               # show current selection
    uv run python scripts/mmaud/select_sequence.py --list        # available sequences
    uv run python scripts/mmaud/select_sequence.py --files "V1/rosbag/*"
    uv run python scripts/mmaud/select_sequence.py --clear
"""

from __future__ import annotations

import argparse

from thesis.mmaud.data import (
    disk_sequences,
    get_sequence,
    list_sequences,
    mmaud_files,
    set_sequence,
)
from thesis.paths import MMAUD_DATA_DIR


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--set", metavar="SEQUENCE", help="select a sequence (persisted under MMAUD_DATA_DIR)"
    )
    group.add_argument(
        "--clear", action="store_true", help="clear the selection (downstream shows all sequences)"
    )
    parser.add_argument("--list", action="store_true", help="list the available sequences")
    parser.add_argument(
        "--files",
        metavar="PATTERN",
        default=None,
        help="list files matching PATTERN (fnmatch; the saved selection is applied)",
    )
    args = parser.parse_args()

    if args.set is not None:
        print(f"selected sequence {args.set!r} -> {set_sequence(args.set)}")
    if args.clear:
        print(f"cleared selection -> {set_sequence(None)}")

    if args.list:
        selected = get_sequence()
        disk = set(disk_sequences())
        print(
            "available sequences (* = selected, disk-ok = sensor bag complete on disk, hf-only = needs download):"
        )
        for seq in list_sequences():
            marks = []
            if seq == selected:
                marks.append("*selected")
            marks.append("disk-ok" if seq in disk else "hf-only")
            print(f"  {seq:10s} {' '.join(marks)}")
        if not disk:
            print(
                f"\nLOUD: no complete sensor bags on disk under MMAUD_DATA_DIR ({MMAUD_DATA_DIR}).\n"
                "Connect D:\\MMAUD or run scripts/mmaud/download.py for full bags; for small subsets\n"
                "of one sequence into the repo-local root instead: scripts/mmaud/fetch_sequence.py --sequence SEQ"
            )

    if args.files is not None:
        seq = get_sequence()
        files = mmaud_files(args.files)
        where = f" of sequence {seq!r}" if seq else ""
        print(f"{len(files):,} files{where} matching {args.files!r}:")
        for f in files:
            print(f"  {f}")

    if not (args.set or args.clear or args.list or args.files is not None):
        seq = get_sequence()
        if seq is None:
            print("selected sequence: none (downstream tasks show all sequences)")
        else:
            print(f"selected sequence: {seq!r}")


if __name__ == "__main__":
    main()
