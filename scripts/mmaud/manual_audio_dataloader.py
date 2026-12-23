"""Smoke-test audio batches using the local MMAUD index and derived WAVs."""

import argparse
from itertools import islice
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from thesis.mmaud.audio_dataset import MMAUDAudioDataset
from thesis.mmaud.audio_transforms import AUDIO_TRANSFORMS, audio_collate
from thesis.mmaud.clipping import SPLITS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=SPLITS, default="train")
    parser.add_argument("--index-path", type=Path)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-batches", type=int, default=1)
    parser.add_argument("--transform", choices=AUDIO_TRANSFORMS, default="waveform")
    args = parser.parse_args()
    if args.batch_size < 1 or args.num_workers < 0 or args.max_batches < 1:
        parser.error("batch size and max batches must be positive; workers cannot be negative")

    dataset = MMAUDAudioDataset(args.split, index_path=args.index_path)
    print(f"{args.split}: {len(dataset)} usable anchors; rejected: {dataset.rejections}")
    print(f"Clip manifest SHA-256: {dataset.meta['clip_manifest_sha256']}")
    if not len(dataset):
        parser.exit(1, "No usable audio anchors\n")

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=args.split == "train",
        num_workers=args.num_workers,
        collate_fn=audio_collate(args.transform),
    )
    for batch in islice(loader, args.max_batches):
        audio, xyz = batch["audio"], batch["xyz_m"]
        batch_size = len(batch["sequence"])
        if (
            audio.shape != (batch_size, *AUDIO_TRANSFORMS[args.transform])
            or xyz.shape != (batch_size, 3)
            or audio.dtype != torch.float32
            or xyz.dtype != torch.float32
            or not torch.isfinite(audio).all()
            or not torch.isfinite(xyz).all()
            or (args.transform == "waveform" and audio.abs().max() > 1)
        ):
            raise RuntimeError("Unexpected audio or XYZ shape, dtype or range")
        age_ms = batch["packet_age_ns"].max().item() / 1e6
        print(
            f"{args.transform}: audio {tuple(audio.shape)}, XYZ {tuple(xyz.shape)}, "
            f"max packet age {age_ms:.2f} ms"
        )


if __name__ == "__main__":
    main()
