"""Build the MMAUD V1 SQLite index from derived data and the frozen split manifest.

Example: uv run python scripts/mmaud/sqlite_index.py --sequences Mavic3 --db smoke.db
"""

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from thesis.mmaud.index import LEICA_TOPICS, V1_SEQUENCES, build_index
from thesis.paths import MMAUD_DATA_DIR

FROZEN_CLIPS = Path(__file__).resolve().parents[2] / "notebooks/mmaud/short-clips-v1.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=MMAUD_DATA_DIR / "index.db")
    parser.add_argument("--sequences", nargs="+", choices=V1_SEQUENCES, default=V1_SEQUENCES)
    parser.add_argument("--gt-topic", choices=LEICA_TOPICS, default=LEICA_TOPICS[0])
    parser.add_argument("--rules", type=Path, help="JSON overrides: topic to [mode, duration_ms]")
    clips = parser.add_mutually_exclusive_group()
    clips.add_argument("--clip-manifest", type=Path, default=FROZEN_CLIPS)
    clips.add_argument(
        "--no-clips",
        action="store_true",
        help="build an unsplit inspection index (e.g. absolute GT)",
    )
    parser.add_argument(
        "--replace", action="store_true", help="replace the existing index on success"
    )
    args = parser.parse_args()
    try:
        rules = json.loads(args.rules.read_text(encoding="utf-8")) if args.rules else None
        if args.rules and not isinstance(rules, dict):
            raise ValueError(f"{args.rules}: expected a JSON object of per-topic rules")
        db_path = build_index(
            args.db,
            sequences=args.sequences,
            gt_topic=args.gt_topic,
            rules=rules,
            clip_manifest=None if args.no_clips else args.clip_manifest,
            replace=args.replace,
        )
    except (OSError, ValueError, sqlite3.Error) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"Index written to {db_path}")
    if not args.no_clips:
        with closing(sqlite3.connect(db_path)) as conn:
            for split, clip_count, label_count in conn.execute(
                """SELECT split, COUNT(DISTINCT clip_id), COUNT(gt_ns)
                   FROM clips LEFT JOIN clip_labels USING (sequence, clip_id)
                   GROUP BY split ORDER BY CASE split WHEN 'train' THEN 0 WHEN 'val' THEN 1 ELSE 2 END"""
            ):
                print(f"{split}: {clip_count} clips, {label_count} eligible labels")


if __name__ == "__main__":
    main()
