"""Read derived indexes without importing the rosbag extractor."""

from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

from thesis.paths import MMAUD_DATA_DIR

DERIVED_ROOT = Path(MMAUD_DATA_DIR) / "derived"


def cloud_timestamps(path: Path) -> np.ndarray:
    """Sorted unique non-null timestamps from a derived point-cloud index."""
    with pq.ParquetFile(path) as parquet:
        column = parquet.schema.names.index("ts_ns")
        stamps, scan_groups = set(), []
        # Derived clouds normally have one timestamp per row group.
        for index in range(parquet.num_row_groups):
            stats = parquet.metadata.row_group(index).column(column).statistics
            if stats is not None and stats.has_min_max and stats.min == stats.max:
                stamps.add(stats.min)
            else:
                scan_groups.append(index)
        if scan_groups:
            for batch in parquet.iter_batches(row_groups=scan_groups, columns=["ts_ns"]):
                stamps.update(pc.unique(batch.column(0)).drop_null().to_pylist())
    return np.asarray(sorted(stamps), dtype=np.int64)


def cloud_point_counts(parquet: pq.ParquetFile) -> dict[int, int]:
    """Count points per non-null timestamp without loading whole clouds."""
    column = parquet.schema.names.index("ts_ns")
    counts, scan_groups = Counter(), []
    for index in range(parquet.num_row_groups):
        group = parquet.metadata.row_group(index)
        stats = group.column(column).statistics
        if stats is not None and stats.has_min_max and stats.min == stats.max:
            counts[stats.min] += stats.num_values
        else:
            scan_groups.append(index)
    if scan_groups:
        for batch in parquet.iter_batches(row_groups=scan_groups, columns=["ts_ns"]):
            for entry in pc.value_counts(batch.column(0).drop_null()).to_pylist():
                counts[entry["values"]] += entry["counts"]
    return dict(sorted(counts.items()))
