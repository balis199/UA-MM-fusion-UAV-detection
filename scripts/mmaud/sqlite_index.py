"""Build the MMAUD V1 SQLite index from derived data and the frozen split manifest.

Example: uv run python scripts/mmaud/sqlite_index.py --sequences Mavic3 --db smoke.db
"""

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from thesis.mmaud.clip_paths import CANONICAL_CLIP_MANIFEST, clip_index_path
from thesis.mmaud.index import (
    LEICA_TOPICS,
    V1_SEQUENCES,
    add_observations_spans_index,
    build_index,
)
from thesis.paths import MMAUD_DATA_DIR


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path)
    parser.add_argument("--sequences", nargs="+", choices=V1_SEQUENCES, default=V1_SEQUENCES)
    parser.add_argument("--gt-topic", choices=LEICA_TOPICS, default=LEICA_TOPICS[0])
    parser.add_argument("--rules", type=Path, help="JSON overrides: topic to [mode, duration_ms]")
    clips = parser.add_mutually_exclusive_group()
    clips.add_argument("--clip-manifest", type=Path, default=CANONICAL_CLIP_MANIFEST)
    clips.add_argument(
        "--no-clips",
        action="store_true",
        help="build an unsplit inspection index (e.g. absolute GT)",
    )
    writes = parser.add_mutually_exclusive_group()
    writes.add_argument(
        "--replace", action="store_true", help="replace the existing index on success"
    )
    writes.add_argument(
        "--add-observations-index",
        action="store_true",
        help="add the covering index in place without rebuilding; requires an existing --db",
    )
    args = parser.parse_args()
    if args.add_observations_index:
        if args.db is None:
            parser.error("--add-observations-index requires --db")
        try:
            uri = args.db.resolve().as_uri() + "?mode=rw"
            with closing(sqlite3.connect(uri, uri=True)) as conn, conn:
                add_observations_spans_index(conn)
        except (OSError, sqlite3.Error) as exc:
            parser.exit(1, f"{args.db}: {exc}\n")
        print(f"Covering index ready in {args.db}")
        return
    if args.db is None:
        full_v1 = len(args.sequences) == len(V1_SEQUENCES) and set(args.sequences) == set(
            V1_SEQUENCES
        )
        if args.no_clips or not full_v1:
            parser.error("--db is required with --no-clips or when not building all V1 sequences")
        args.db = clip_index_path(MMAUD_DATA_DIR, args.clip_manifest)
    try:
        rules = json.loads(args.rules.read_text(encoding="utf-8")) if args.rules else None
        if args.rules and not isinstance(rules, dict):
            raise ValueError(f"{args.rules}: expected a JSON object of per-topic rules")
        args.db.parent.mkdir(parents=True, exist_ok=True)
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
