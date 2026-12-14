# Benchmarks: MMAUD rosbag -> Rerun recording

Measured natively on sequence `m30s2` (12.7 GB bz2 bag, ~46 GB raw) on the D: external
disk (~1600 MB/s), laptop with 10 physical cores. Hardware-specific; re-measure on new
hardware before quoting.

## Full default build

| metric | value |
|---|---|
| wall time (normal priority) | ~429 s |
| message rate, 10%/90% percentile | ~46-51 msg/s |
| peak RSS | 0.84 GB |
| bz2-only decompression floor | 365 s at 8 prefetch workers |
| build vs floor | 1.18x |

## bz2 prefetch workers (bz2-only throwaway script, m30s2)

| workers | result |
|---|---|
| 4 | slower |
| 6 | slower |
| 8 | 365 s (best) |
| 12 | slower |

## Process priority A/B (60 s window on m30s2, hybrid CPU: 2 fast + 8 efficiency cores)

| priority | wall time |
|---|---|
| below-normal (default) | 168 s |
| normal (`--normal-priority`) | 105 s |

Windows schedules below-normal work onto the efficiency cores on hybrid CPUs, so CPU-bound
benchmark runs may opt into normal priority explicitly.

## Recording size levers

| lever | effect |
|---|---|
| `--image-jpeg` (default, q90) | .rrd ~30x smaller than raw RGB, encode ~4x faster |
| `--image-scale 0.25` | smaller frames |
| `--point-stride N` | keeps every Nth point of PointCloud2 / livox mid360 (~0.9 MB per 10 s even strided) |
| `--duration` / `--start` | only chunks overlapping the window are decompressed |

## Viewer

Rerun viewer memory limit is set to 75% of physical RAM; a .rrd larger than half of RAM gets a
warning at build time because the viewer drops the oldest data above its limit.
