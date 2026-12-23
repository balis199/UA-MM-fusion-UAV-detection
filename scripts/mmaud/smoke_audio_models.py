"""Check audio specialists on one local MMAUD training batch."""

import argparse

import torch
from torch.nn.functional import l1_loss
from torch.utils.data import DataLoader

from thesis.mmaud.audio_dataset import MMAUDAudioDataset
from thesis.mmaud.audio_transforms import audio_collate
from thesis.mmaud.models.audio_factory import (
    AUDIO_MODELS,
    audio_transform_for_model,
    build_audio_model,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--model", choices=AUDIO_MODELS)
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; run on a GPU allocation with CUDA-enabled PyTorch")

    dataset = MMAUDAudioDataset("train")
    if not len(dataset):
        parser.exit(1, "No usable training anchors\n")
    for preset in (args.model,) if args.model else AUDIO_MODELS:
        collate = audio_collate(audio_transform_for_model(preset))
        loader = DataLoader(dataset, batch_size=2, collate_fn=collate)
        batch = next(iter(loader))
        model = build_audio_model(preset).to(args.device)
        target = batch["xyz_m"].to(args.device)
        predicted = model(batch["audio"].to(args.device))
        if predicted.shape != target.shape or not torch.isfinite(predicted).all():
            raise RuntimeError(f"{preset}: invalid XYZ predictions")
        loss = l1_loss(predicted, target)
        loss.backward()
        # The reference discards the last frequency mixer output.
        unused = set(model.encoder.f_backbone[-1].parameters()) if preset == "av-dtec-v2" else set()
        for name, parameter in model.named_parameters():
            if parameter.grad is None and parameter in unused:
                continue
            if parameter.grad is None or not torch.isfinite(parameter.grad).all():
                raise RuntimeError(f"{preset}: missing or nonfinite gradient for {name}")
        print(
            f"{preset}: {tuple(batch['audio'].shape)} -> {tuple(predicted.shape)} ({args.device})"
        )


if __name__ == "__main__":
    main()
