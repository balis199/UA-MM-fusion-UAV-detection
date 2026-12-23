r"""Extract one MMAUD sequence into files under `MMAUD_DATA_DIR/derived/<seq>/`.

Bounded windows use isolated folders under `MMAUD_DATA_DIR/derived_windows/<seq>/`.
Long-running batch step, like the recorder: camera frames as JPEG at a fixed quality plus
`frames.parquet`, lidar/radar/ground truth as Parquet, with a `manifest.json` per
sequence. Resumable per modality (finished modalities in the manifest are skipped).

Example:
    uv run python scripts/mmaud/extract_sequence.py --sequence m30s2
    uv run python scripts/mmaud/extract_sequence.py --sequence m30s2 --jpeg-quality 95
"""

from __future__ import annotations

import argparse

from thesis.mmaud.derived import extract_sequence


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence", default=None, help="sequence name (default: saved selection)")
    parser.add_argument(
        "--clean",
        action="store_true",
        help=(
            "wipe the chosen full or bounded output folder first "
            "(default: resume finished modalities)"
        ),
    )
    parser.add_argument(
        "--jpeg-quality", type=int, default=92, help="JPEG quality for frames (default: 92)"
    )
    parser.add_argument(
        "--point-stride", type=int, default=1, help="keep every Nth lidar point (default: 1)"
    )
    parser.add_argument("--start", type=float, default=None, help="start offset in seconds")
    parser.add_argument("--duration", type=float, default=None, help="window length in seconds")
    parser.add_argument("--prefetch-workers", type=int, default=8)
    parser.add_argument("--jpeg-workers", type=int, default=4)
    args = parser.parse_args()

    out = extract_sequence(
        args.sequence,
        jpeg_quality=args.jpeg_quality,
        point_stride=args.point_stride,
        start=args.start,
        duration=args.duration,
        prefetch_workers=args.prefetch_workers,
        jpeg_workers=args.jpeg_workers,
        clean=args.clean,
    )
    print(f"derived files for {args.sequence} -> {out}")


if __name__ == "__main__":
    main()
