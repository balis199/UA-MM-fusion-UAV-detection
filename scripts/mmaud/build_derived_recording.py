r"""Build a Rerun recording from derived files (no bz2 decompression).

    uv run python scripts/mmaud/build_derived_recording.py --sequence m30s2 --overview
    uv run python scripts/mmaud/build_derived_recording.py --sequence m30s2 --start 10 --duration 30 --detail

Reads `D:\MMAUD\derived\<seq>/` written by `scripts/mmaud/extract_sequence.py`; for
sequences without derived files use `scripts/mmaud/build_recording.py` (from the bags).
"""

from __future__ import annotations

import argparse
import subprocess
import time

from thesis.mmaud.record_derived import record_detail, record_overview
from thesis.paths import MMAUD_DATA_DIR


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence", default=None, help="sequence name (default: saved selection)")
    parser.add_argument("--overview", action="store_true", help="build the 5 Hz browsing overview")
    parser.add_argument(
        "--detail", action="store_true", help="build a full-resolution window recording"
    )
    parser.add_argument("--start", type=float, default=0.0, help="detail window start in seconds")
    parser.add_argument(
        "--duration", type=float, default=30.0, help="detail window length in seconds"
    )
    parser.add_argument("--output", default=None, help=".rrd output path")
    parser.add_argument(
        "--open", action="store_true", help="open the recording in Rerun after building"
    )
    args = parser.parse_args()

    seq = args.sequence
    if args.overview:
        out = args.output or str(MMAUD_DATA_DIR / "replay" / f"{seq}_overview.rrd")
        t0 = time.perf_counter()
        record_overview(seq, out)
        print(f"overview -> {out} in {time.perf_counter() - t0:.1f} s")
    elif args.detail:
        out = args.output or str(
            MMAUD_DATA_DIR / "replay" / f"{seq}_detail_{args.start:.0f}s_{args.duration:.0f}s.rrd"
        )
        t0 = time.perf_counter()
        record_detail(seq, args.start, args.duration, out)
        print(f"detail -> {out} in {time.perf_counter() - t0:.1f} s")
    else:
        parser.error("pass --overview or --detail")

    if args.open:
        subprocess.Popen(["rerun", out])


if __name__ == "__main__":
    main()
