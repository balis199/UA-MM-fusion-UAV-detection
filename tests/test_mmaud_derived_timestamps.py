import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from thesis.mmaud.indexes import cloud_point_counts, cloud_timestamps


@pytest.mark.parametrize("write_statistics", [True, False])
def test_cloud_timestamps_deduplicates_and_sorts(tmp_path, write_statistics):
    path = tmp_path / "cloud.parquet"
    timestamps = pa.array([30, 30, 30, 10, None, 20, 20, 20, 20, 30, None, None, None, None, None])
    pq.write_table(
        pa.table({"ts_ns": timestamps}),
        path,
        row_group_size=3,
        write_statistics=write_statistics,
    )

    np.testing.assert_array_equal(cloud_timestamps(path), np.array([10, 20, 30], dtype=np.int64))
    with pq.ParquetFile(path) as parquet:
        assert cloud_point_counts(parquet) == {10: 1, 20: 4, 30: 4}
