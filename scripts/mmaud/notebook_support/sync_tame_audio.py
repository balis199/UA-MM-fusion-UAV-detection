"""Map TAME Data-M waveforms to derived V1 WAV frames and online windows."""

import argparse
import csv
from bisect import bisect_left, bisect_right
from collections import defaultdict
from contextlib import nullcontext
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pyarrow.parquet as pq
from scipy.io import wavfile
from scipy.signal import correlate

from thesis.mmaud.audio_dataset import SAMPLE_RATE, WINDOW_FRAMES, MMAUDAudioDataset
from thesis.mmaud.index import AUDIO_TOPICS
from thesis.paths import MMAUD_AUDIO_DATA_DIR, OUTPUT_DIR

# Rounded first label times from the pinned TAME result_csv/test.txt seed the search only.
GROUPS = (
    ("Mavic2", 1692845357),
    ("Mavic3", 1692846887),
    ("Pham4", 1692847902),
    ("Avata", 1692848870),
    ("M300", 1692849594),
)
TAME_FRAMES = 9_600
MIN_CORRELATION = 0.99
DESTINATION = OUTPUT_DIR / "mmaud" / "tame_audio_sync.csv"


def exact_hop(previous, current):
    candidates = np.flatnonzero(np.all(previous[:, :-255] == current[:, :1], axis=0))
    for offset in candidates:
        suffix = previous[:, offset:]
        if np.array_equal(suffix, current[:, : suffix.shape[1]]) and np.ptp(suffix, axis=1).any():
            return int(offset)
    return None


def score_at(wav, target, offset):
    if offset < 0 or offset + len(target) > len(wav):
        return 0.0
    signal = wav[offset : offset + len(target)].astype(np.float64)
    signal -= signal.mean()
    denominator = np.linalg.norm(signal) * np.linalg.norm(target)
    return float(np.dot(signal, target) / denominator) if denominator else 0.0


def search(wav, target, center, radius):
    start = max(0, center - radius)
    stop = min(len(wav), center + radius + len(target))
    signal = wav[start:stop].astype(np.float64)
    length = len(target)
    if len(signal) < length:
        return start, 0.0
    sums = np.r_[0.0, np.cumsum(signal)]
    squares = np.r_[0.0, np.cumsum(signal**2)]
    energy = squares[length:] - squares[:-length] - (sums[length:] - sums[:-length]) ** 2 / length
    dot = correlate(signal, target, mode="valid", method="fft")
    norm = np.linalg.norm(target) * np.sqrt(energy.clip(min=0))
    scores = np.divide(dot, norm, out=np.zeros_like(dot), where=norm > 0)
    winner = int(scores.argmax())
    return start + winner, score_at(wav, target, start + winner)


def load_recording(sequence):
    folder = MMAUD_AUDIO_DATA_DIR / "derived" / sequence
    packets = pq.read_table(folder / "audio.parquet").to_pandas()
    tracks = []
    for topic in AUDIO_TOPICS:
        spans = packets.loc[packets["topic"] == topic].sort_values("sample_offset")
        (relative,) = spans["wav"].unique()
        rate, frames = wavfile.read(folder / relative, mmap=True)
        if (
            rate != SAMPLE_RATE
            or frames.dtype != np.int16
            or frames.ndim != 2
            or frames.shape[1] != 2
        ):
            raise ValueError(f"{sequence} {topic}: expected 48 kHz stereo PCM16")
        offsets = spans["sample_offset"].to_numpy()
        stamps = spans["ts_ns"].to_numpy()
        counts = spans["sample_count"].to_numpy()
        if offsets[0] != 0 or not np.array_equal(offsets[1:], (offsets + counts)[:-1]):
            raise ValueError(f"{sequence} {topic}: packet WAV spans are not contiguous")
        if offsets[-1] + counts[-1] != len(frames) or np.any(stamps[1:] < stamps[:-1]):
            raise ValueError(f"{sequence} {topic}: packet index does not match the WAV timeline")
        tracks.append((frames[:, 0], stamps, offsets))
    return tracks


def align_clip(tracks, waveform, stamp, predicted):
    starts, scores = [], []
    for mic, (wav, stamps, offsets) in enumerate(tracks):
        target = waveform[mic].astype(np.float64)
        target -= target.mean()
        center = int(offsets[max(0, np.searchsorted(stamps, stamp, side="right") - 1)])
        if predicted is None:
            offset, score = search(wav, target, center, 2 * SAMPLE_RATE)
        else:
            offset = predicted[mic]
            score = score_at(wav, target, offset)
            if score < MIN_CORRELATION:
                offset, score = search(wav, target, offset, 1_024)
            if score < MIN_CORRELATION:
                offset, score = search(wav, target, center, 2 * SAMPLE_RATE)
        starts.append(offset)
        scores.append(score)
    return starts, scores


def online_windows():
    windows = defaultdict(list)
    for split in ("train", "val", "test"):
        dataset = MMAUDAudioDataset(split, window_mode="online", matched_windows=True)
        for sample in dataset._samples:
            starts = tuple(window.start for window in sample.windows)
            windows[sample.sequence].append((starts, sample.gt_ns, sample.clip_id, split))
    return {sequence: sorted(entries) for sequence, entries in windows.items()}


def containing_window(entries, starts, frame_count):
    headroom = WINDOW_FRAMES - frame_count
    earliest = starts[0] - headroom
    latest = starts[0]
    first = bisect_left(entries, earliest, key=lambda row: row[0][0])
    after = bisect_right(entries, latest, key=lambda row: row[0][0])
    best = None
    best_distance = None
    for own_starts, stamp, clip_id, split in entries[first:after]:
        deltas = [start - own for start, own in zip(starts, own_starts, strict=True)]
        if not all(0 <= delta <= headroom for delta in deltas):
            continue
        distance = sum(abs(delta - headroom // 2) for delta in deltas)
        if best_distance is None or distance < best_distance:
            best = (clip_id, split, stamp, *deltas)
            best_distance = distance
    return best or (None,) * 7


def sync_group(read_bytes, files, sequence, first_second, entries, writer, test_keys):
    tracks = load_recording(sequence)
    last_wave = last_starts = None
    matched = contained = 0
    for sample_id, key in files:
        wave = np.load(BytesIO(read_bytes(f"audio_npy/{key}")), allow_pickle=False)
        if (
            wave.ndim != 2
            or wave.shape[0] != len(AUDIO_TOPICS)
            or wave.shape[1] not in (TAME_FRAMES, TAME_FRAMES - 1)
            or not np.isfinite(wave).all()
        ):
            raise ValueError(f"{key}: invalid TAME waveform")
        frame_count = wave.shape[1]
        stamp = first_second * 10**9 + sample_id * 10**9 // 30
        predicted = None
        if last_starts is not None:
            hop = exact_hop(last_wave, wave)
            if hop is not None:
                predicted = [start + hop for start in last_starts]
        starts, scores = align_clip(tracks, wave, stamp, predicted)
        prefix = (key, sequence, "test" if key in test_keys else "train", frame_count)
        if min(scores) < MIN_CORRELATION:
            writer.writerow((*prefix, "unmatched", round(min(scores), 7), *([None] * 12)))
            continue

        assert all(
            0 <= start <= len(track[0]) - frame_count
            for start, track in zip(starts, tracks, strict=True)
        )
        last_wave, last_starts = wave, starts
        _, mic1_stamps, mic1_offsets = tracks[0]
        packet_stamp = int(mic1_stamps[bisect_right(mic1_offsets, starts[0]) - 1])
        link = containing_window(entries, starts, frame_count)
        writer.writerow((*prefix, "matched", round(min(scores), 7), *starts, packet_stamp, *link))
        matched += 1
        contained += link[0] is not None
    print(
        f"{sequence}: {matched:,}/{len(files):,} WAV matches, {contained:,} inside an online window",
        flush=True,
    )


def sync_data(data_m, archive):
    def read_local(name):
        return (data_m / name).read_bytes()

    read_bytes = archive.read if archive is not None else read_local
    train_keys, test_keys = (
        set(
            read_bytes(f"annotation/annotation_{split}_all/trainval.txt")
            .decode("utf-8-sig")
            .split()
        )
        for split in ("train", "test")
    )
    if archive is None:
        audio_root = data_m / "audio_npy"
        available = {path.relative_to(audio_root).as_posix() for path in audio_root.glob("*/*.npy")}
    else:
        available = {
            name.removeprefix("audio_npy/")
            for name in archive.namelist()
            if name.startswith("audio_npy/") and name.endswith(".npy")
        }
    if train_keys & test_keys or train_keys | test_keys != available:
        raise ValueError("The root TAME manifests must partition the supplied waveforms")
    groups = defaultdict(list)
    for key in available:
        group, filename = key.split("/")
        groups[int(group)].append((int(filename.removesuffix(".npy")), key))
    if set(groups) != set(range(len(GROUPS))):
        raise ValueError("Expected the five V1 TAME waveform groups")
    windows = online_windows()

    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    staged = DESTINATION.with_suffix(".csv.part")
    try:
        with staged.open("w", encoding="utf-8", newline="") as output:
            writer = csv.writer(output)
            writer.writerow(
                (
                    "tame_id",
                    "sequence",
                    "tame_root_split",
                    "tame_frame_count",
                    "status",
                    "min_mic_correlation",
                    *(f"mic{mic}_wav_start_frame" for mic in range(1, 5)),
                    "mic1_start_packet_bag_ns",
                    "our_clip_id",
                    "our_split",
                    "our_gt_ns",
                    *(f"mic{mic}_offset_in_our_window" for mic in range(1, 5)),
                )
            )
            for group, (sequence, first_second) in enumerate(GROUPS):
                sync_group(
                    read_bytes,
                    sorted(groups[group]),
                    sequence,
                    first_second,
                    windows.get(sequence, []),
                    writer,
                    test_keys,
                )
        staged.replace(DESTINATION)
    finally:
        staged.unlink(missing_ok=True)
    print(DESTINATION)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_m", type=Path, help="Data-M.zip or the extracted Data-M directory")
    args = parser.parse_args()
    with nullcontext() if args.data_m.is_dir() else ZipFile(args.data_m) as archive:
        sync_data(args.data_m, archive)


if __name__ == "__main__":
    main()
