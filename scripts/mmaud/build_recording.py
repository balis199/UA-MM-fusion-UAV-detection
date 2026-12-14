"""Build a Rerun recording (.rrd) for an MMAUD sequence from its rosbags.

Long-running batch step (bags are 12-55 GB, recordings multi-GB), like the data
import: run it ahead of time, with a tqdm progress bar over the messages. The
marimo replayer UI (`notebooks/mmaud/replay_rosbag.py`) only lists and opens the
recordings this script produces at the expected location.

Output goes to `MMAUD_DATA_DIR/replay/<sequence>.rrd` when the external disk is
connected (keep multi-GB recordings off the repo drive), else the gitignored
`outputs/mmaud/<sequence>.rrd`. Only bags complete on disk are read; split/missing
bags are skipped with a message. The viewer is NOT spawned here (--spawn opts in).

Examples:
    uv run python scripts/mmaud/build_recording.py --list-sequences
    uv run python scripts/mmaud/build_recording.py --sequence m30s2 --list
    uv run python scripts/mmaud/build_recording.py --sequence m30s2 --image-scale 0.25 --point-stride 100
    uv run python scripts/mmaud/build_recording.py --sequence m30s2 --topics /usb_cam/image_raw /radar_enhanced_pcl --duration 60
    uv run python scripts/mmaud/build_recording.py --sequence m30s2 --no-image-jpeg --duration 30   # lossless images
    uv run python scripts/mmaud/build_recording.py            # saved selection (select_sequence.py --set SEQ)
    uv run python scripts/mmaud/build_recording.py --sequence ALL --max-msgs 5000   # smoke test, all sequences
"""

from __future__ import annotations

import argparse

from thesis.mmaud.data import ALL, disk_sequences, get_sequence
from thesis.mmaud.replay import bag_info, default_output, record, sequence_bags
from thesis.paths import MMAUD_DATA_DIR, join


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sequence",
        default=None,
        help="sequence name (default: the saved selection; ALL = all sequences)",
    )
    parser.add_argument(
        "--list-sequences", action="store_true", help="list disk-ok sequences and exit"
    )
    parser.add_argument(
        "--list", action="store_true", help="list topics/msgcounts/duration per bag, no recording"
    )
    parser.add_argument(
        "--topics",
        nargs="+",
        default=None,
        help="only these topics (default: all except /tf, /rosout and /audio*; pass "
        "--topics /tf ... or /audio1/audio ... explicitly to include them). "
        "Decoding MP3 bag audio requires ffmpeg on PATH.",
    )
    parser.add_argument("--start", type=float, default=None, help="start offset in seconds")
    parser.add_argument("--duration", type=float, default=None, help="window length in seconds")
    parser.add_argument("--max-msgs", type=int, default=None, help="cap total messages")
    parser.add_argument(
        "--point-stride",
        type=int,
        default=1,
        help="keep every Nth point of PointCloud2 and livox_mid360 clouds (default: 1 "
        "= all; lidar is cheap: ~0.9 MB per 10 s even strided, images dominate the "
        ".rrd). radar PointCloud and livox_avia are always logged whole "
        "(sparse: median 0-13 and 48 valid points/msg)",
    )
    parser.add_argument("--image-scale", type=float, default=1.0, help="image downscale factor")
    parser.add_argument(
        "--image-jpeg",
        action="store_true",
        default=True,
        help="log raw Image messages as JPEG (default; ~30x smaller .rrd, faster encode). "
        "Use --no-image-jpeg for lossless raw RGB",
    )
    parser.add_argument(
        "--no-image-jpeg",
        dest="image_jpeg",
        action="store_false",
        help="log raw Image messages as raw RGB pixels instead of JPEG",
    )
    parser.add_argument(
        "--jpeg-quality", type=int, default=90, help="JPEG quality for --image-jpeg (default: 90)"
    )
    parser.add_argument(
        "--output",
        default=None,
        help=".rrd output path (default: MMAUD_DATA_DIR/replay/<sequence>.rrd when the "
        "external disk is connected, else outputs/mmaud/<sequence>.rrd)",
    )
    parser.add_argument(
        "--spawn", action="store_true", help="open the Rerun viewer after recording"
    )
    parser.add_argument(
        "--no-wav",
        dest="attach_wavs",
        action="store_false",
        default=True,
        help="do not attach the sequence's on-disk V2_V3/audio/<seq>/*.wav to the recording "
        "as playable audio (attached by default; /audio* bag topics stay excluded)",
    )
    parser.add_argument(
        "--prefetch-workers",
        type=int,
        default=8,
        help="threads for parallel bz2 chunk decompression (default: 8; bz2 scales to ~8 cores "
        "here, more does not help. The process also runs at below-normal priority, so the "
        "laptop stays usable)",
    )
    parser.add_argument(
        "--prefetch-ahead",
        type=int,
        default=64,
        help="chunks to pre-decompress ahead of the stream (default: 64; a larger "
        "window just smooths bursts)",
    )
    parser.add_argument(
        "--profile",
        action="store_true",
        help="print a per-stage timing table, peak RSS and per-topic message counts at the end",
    )
    parser.add_argument(
        "--jpeg-workers",
        type=int,
        default=4,
        help="threads for parallel JPEG encoding of raw Image messages (default: 4; "
        "0 = encode inline on the main thread)",
    )
    parser.add_argument(
        "--normal-priority",
        action="store_true",
        help="keep normal process priority instead of below-normal (A/B on hybrid CPUs)",
    )
    args = parser.parse_args()

    if args.list_sequences:
        for seq in disk_sequences():
            print(seq)
        return

    sequence = args.sequence if args.sequence is not None else get_sequence()
    if sequence == "ALL":  # CLI spelling of the ALL sentinel ("*")
        sequence = ALL
    bags = sequence_bags(sequence)
    for bag, status in bags["skipped"]:
        print(f"SKIP {bag}: bag_status={status} (not complete on disk under {MMAUD_DATA_DIR})")
    all_bags = bags["rosbag"] + bags["ground_truth"]
    if not all_bags:
        parser.error(
            f"no complete bags on disk for sequence {sequence!r}; disk-ok sequences: "
            f"{disk_sequences() or 'none'} (connect D:\\MMAUD or run scripts/mmaud/download.py)"
        )

    if args.list:
        for bag in all_bags:
            info = bag_info(join(MMAUD_DATA_DIR, bag))
            print(f"{bag}  ({info['duration_s']:.1f} s, {info['message_count']:,} msgs)")
            for topic, t in sorted(info["topics"].items()):
                print(f"    {topic:45s} {t['msgtype']:40s} {t['msgcount']:>8,}")
        return

    # a full-sequence build must never land on the repo drive (too little free space)
    full = args.duration is None and args.max_msgs is None
    output = args.output or default_output(sequence, full=full)
    record(
        all_bags,
        output,
        topics=args.topics,
        start=args.start,
        duration=args.duration,
        max_msgs=args.max_msgs,
        point_stride=args.point_stride,
        image_scale=args.image_scale,
        image_jpeg=args.image_jpeg,
        jpeg_quality=args.jpeg_quality,
        spawn=args.spawn,
        prefetch_workers=args.prefetch_workers,
        prefetch_ahead=args.prefetch_ahead,
        attach_wavs=args.attach_wavs,
        profile=args.profile,
        jpeg_workers=args.jpeg_workers,
        low_priority=not args.normal_priority,
    )


if __name__ == "__main__":
    main()
