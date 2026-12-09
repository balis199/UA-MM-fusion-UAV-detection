"""Measure write/read speed of the dataset disk (default: MMAUD_DATA_DIR).

Writes a test file of --size-mib MiB in --chunk-mib MiB chunks, reads it back,
then deletes it. Run while no download is in progress for clean numbers.

Example:
    uv run python scripts/mmaud/disk_speed.py
    uv run python scripts/mmaud/disk_speed.py --size-mib 4096
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from thesis.paths import MMAUD_DATA_DIR


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "target",
        nargs="?",
        type=Path,
        default=MMAUD_DATA_DIR,
        help="Directory to test (default: MMAUD_DATA_DIR, %(default)s)",
    )
    parser.add_argument(
        "--size-mib", type=int, default=1024, help="Test file size in MiB (default: %(default)s)"
    )
    parser.add_argument(
        "--chunk-mib", type=int, default=64, help="Write chunk in MiB (default: %(default)s)"
    )
    args = parser.parse_args()

    target = args.target.expanduser().resolve()
    target.mkdir(parents=True, exist_ok=True)
    test_file = target / ".disk_speed_test.bin"
    chunk = b"\0" * (args.chunk_mib * 1024 * 1024)
    total = args.size_mib * 1024 * 1024

    t0 = time.perf_counter()
    written = 0
    with test_file.open("wb") as f:
        while written < total:
            n = min(len(chunk), total - written)
            f.write(memoryview(chunk)[:n])
            written += n
    dt = time.perf_counter() - t0
    print(f"write: {written / 2**20 / dt:.1f} MiB/s ({written / 2**20:.0f} MiB in {dt:.1f}s)")

    t0 = time.perf_counter()
    read = 0
    with test_file.open("rb") as f:
        while block := f.read(len(chunk)):
            read += len(block)
    dt = time.perf_counter() - t0
    print(f"read:  {read / 2**20 / dt:.1f} MiB/s ({read / 2**20:.0f} MiB in {dt:.1f}s)")

    test_file.unlink()
    print(f"removed {test_file}")


if __name__ == "__main__":
    main()
