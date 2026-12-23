"""Train an audio specialist on frozen MMAUD train and validation clips."""

import argparse
import json
import math
import subprocess
from contextlib import nullcontext
from datetime import UTC, datetime
from pathlib import Path

import torch
from torch.nn.functional import l1_loss
from torch.utils.data import DataLoader
from tqdm import tqdm

from thesis.mmaud.audio_dataset import MMAUDAudioDataset
from thesis.mmaud.audio_experiment_config import prepare_audio_index, read_audio_config
from thesis.mmaud.audio_transforms import AUDIO_TRANSFORMS, audio_collate
from thesis.mmaud.clip_paths import CANONICAL_CLIP_MANIFEST
from thesis.mmaud.manifest_identity import IDENTITY_KEY
from thesis.mmaud.models.audio_factory import (
    AUDIO_MODELS,
    audio_transform_for_model,
    build_audio_model,
)
from thesis.paths import MMAUD_DATA_DIR, REPO_ROOT


def _git_provenance() -> dict[str, str | bool] | None:
    commands = (
        ["git", "rev-parse", "HEAD"],
        ["git", "status", "--porcelain"],
    )
    results = []
    try:
        for command in commands:
            results.append(
                subprocess.run(
                    command,
                    cwd=REPO_ROOT,
                    check=True,
                    capture_output=True,
                    text=True,
                ).stdout.strip()
            )
    except (OSError, subprocess.CalledProcessError):
        return None
    return {"commit": results[0], "dirty": bool(results[1])}


def _run_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    *,
    progress: str | None = None,
) -> dict[str, float | int]:
    training = optimizer is not None
    if training:
        model.train()
    else:
        model.eval()

    axis_absolute_sum = torch.zeros(3, dtype=torch.float64, device=device)
    axis_error_sum = torch.zeros_like(axis_absolute_sum)
    euclidean_error_sum = 0.0
    sample_count = 0
    batches = (
        tqdm(loader, desc=progress, unit="batch", dynamic_ncols=True, leave=False)
        if progress is not None
        else loader
    )
    for batch in batches:
        audio = batch["audio"].to(device)
        target = batch["xyz_m"].to(device)
        if target.ndim != 2 or target.shape[1] != 3 or target.shape[0] == 0:
            raise RuntimeError(f"expected XYZ targets with shape [B, 3], got {tuple(target.shape)}")
        if not torch.isfinite(target).all():
            raise RuntimeError("nonfinite XYZ target")

        if training:
            optimizer.zero_grad(set_to_none=True)
        with nullcontext() if training else torch.no_grad():
            predicted = model(audio)
            if predicted.shape != target.shape:
                raise RuntimeError(
                    f"expected predictions with shape {tuple(target.shape)}, "
                    f"got {tuple(predicted.shape)}"
                )
            if not torch.isfinite(predicted).all():
                raise RuntimeError("nonfinite XYZ predictions")
            loss = l1_loss(predicted, target)
            if not torch.isfinite(loss):
                raise RuntimeError("nonfinite coordinate L1 loss")

            errors = (predicted - target).detach().double()
            axis_absolute_sum += errors.abs().sum(dim=0)
            axis_error_sum += errors.sum(dim=0)
            batch_euclidean_sum = torch.linalg.vector_norm(errors, dim=1).sum().item()
            if not math.isfinite(batch_euclidean_sum):
                raise RuntimeError("nonfinite epoch metric")
            if training:
                loss.backward()
                optimizer.step()

        batch_size = target.shape[0]
        euclidean_error_sum += batch_euclidean_sum
        sample_count += batch_size

    if sample_count == 0:
        raise RuntimeError("cannot run an epoch with no samples")
    axis_mae = (axis_absolute_sum / sample_count).tolist()
    axis_bias = (axis_error_sum / sample_count).tolist()
    metrics = {
        "coordinate_mae_m": sum(axis_mae) / 3,
        "mean_3d_error_m": euclidean_error_sum / sample_count,
        **{f"{axis}_mae_m": value for axis, value in zip("xyz", axis_mae, strict=True)},
        **{f"{axis}_bias_m": value for axis, value in zip("xyz", axis_bias, strict=True)},
        "samples": sample_count,
    }
    if not all(math.isfinite(value) for key, value in metrics.items() if key != "samples"):
        raise RuntimeError("nonfinite aggregate epoch metric")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--config",
        type=Path,
        help="JSON path or filename in configs/mmaud; explicit CLI flags override settings",
    )
    parser.add_argument("--model", choices=AUDIO_MODELS)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument(
        "--progress", action="store_true", help="show train and validation batch bars"
    )
    args = parser.parse_args()
    dataset_settings = {}
    configured_transform = None
    if args.config is not None:
        try:
            settings = read_audio_config(args.config)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        dataset_settings = settings.pop("dataset", {})
        configured_transform = settings.pop("transform", None)
        parser.set_defaults(**settings)
        args = parser.parse_args()
    if args.model not in AUDIO_MODELS:
        parser.error(f"set model to one of {', '.join(AUDIO_MODELS)} in the config or with --model")
    default_transform = audio_transform_for_model(args.model)
    transform = configured_transform or default_transform
    if transform not in AUDIO_TRANSFORMS:
        parser.error(
            f"unknown audio transform {transform!r}; choose from {', '.join(AUDIO_TRANSFORMS)}"
        )
    if AUDIO_TRANSFORMS[transform] != AUDIO_TRANSFORMS[default_transform]:
        parser.error(f"audio transform {transform!r} is incompatible with model {args.model!r}")
    if args.device not in ("cpu", "cuda"):
        parser.error("device must be cpu or cuda")
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("epochs and batch size must be positive")
    if args.num_workers < 0:
        parser.error("num workers must be nonnegative")
    if args.seed < 0:
        parser.error("seed must be nonnegative")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("lr must be positive and finite")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; use --device cpu or a CUDA-enabled PyTorch runtime")

    window_mode = dataset_settings.get("window_mode", "online")
    matched_windows = dataset_settings.get("matched_windows", False)
    clip_manifest = Path(dataset_settings.get("clip_manifest", CANONICAL_CLIP_MANIFEST))
    if args.run_dir is None:
        timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S_%fZ")
        run_dir = (
            REPO_ROOT
            / "experiments"
            / "mmaud"
            / "audio"
            / f"{timestamp}-{args.model}-{window_mode}"
        )
    else:
        run_dir = args.run_dir.expanduser()
    run_dir = run_dir.resolve()
    if run_dir.exists():
        parser.error(f"run directory already exists: {run_dir}")

    data_root = Path(dataset_settings.get("data_root", MMAUD_DATA_DIR)).expanduser().resolve()
    try:
        index_path = prepare_audio_index(
            dataset_settings | {"data_root": data_root, "clip_manifest": clip_manifest}
        )
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    datasets = {
        split: MMAUDAudioDataset(
            split,
            data_root=data_root,
            index_path=index_path,
            window_mode=window_mode,
            matched_windows=matched_windows,
        )
        for split in ("train", "val")
    }
    for split, dataset in datasets.items():
        if len(dataset) == 0:
            parser.exit(
                1,
                f"{split} split has no usable audio anchors; rejected: {dataset.rejections}\n",
            )
    manifest_hash = datasets["train"].meta.get("clip_manifest_sha256")
    if not manifest_hash or datasets["val"].meta.get("clip_manifest_sha256") != manifest_hash:
        raise RuntimeError("train and val must share a nonempty clip_manifest_sha256")

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    model = build_audio_model(args.model).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    shuffle_generator = torch.Generator().manual_seed(args.seed)
    collate = audio_collate(transform)
    loaders = {
        "train": DataLoader(
            datasets["train"],
            batch_size=args.batch_size,
            shuffle=True,
            generator=shuffle_generator,
            collate_fn=collate,
            num_workers=args.num_workers,
            persistent_workers=args.num_workers > 0,
            drop_last=False,
        ),
        "val": DataLoader(
            datasets["val"],
            batch_size=args.batch_size,
            shuffle=False,
            collate_fn=collate,
            num_workers=args.num_workers,
            persistent_workers=args.num_workers > 0,
            drop_last=False,
        ),
    }

    try:
        run_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error(f"run directory already exists: {run_dir}")
    config = {
        "model": args.model,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "device": args.device,
        "seed": args.seed,
        "progress": args.progress,
        "optimizer": {
            "name": "AdamW",
            "lr": optimizer.param_groups[0]["lr"],
            "weight_decay": optimizer.param_groups[0]["weight_decay"],
        },
        "loss": {
            "name": "coordinate_l1",
            "reduction": "mean_over_samples_and_coordinates",
            "unit": "m",
        },
        "transform": transform,
        "input_shape": AUDIO_TRANSFORMS[transform],
        "data_root": str(data_root),
        "dataset": {
            "data_root": str(data_root),
            "index_path": str(index_path),
            "clip_manifest": str(clip_manifest),
            "build_if_missing": dataset_settings.get("build_if_missing", False),
            "window_mode": window_mode,
            "matched_windows": matched_windows,
            "anchor_sha256": {
                split: dataset.meta["audio_anchor_sha256"] for split, dataset in datasets.items()
            },
        },
        "clip_manifest_sha256": manifest_hash,
        "train_samples": len(datasets["train"]),
        "val_samples": len(datasets["val"]),
        "torch_version": torch.__version__,
    }
    if identity := datasets["train"].meta.get(IDENTITY_KEY):
        config[IDENTITY_KEY] = identity
    if provenance := _git_provenance():
        config["git"] = provenance
    (run_dir / "config.json").write_text(
        json.dumps(config, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(
        f"run_dir={run_dir} model={args.model} device={args.device} "
        f"window_mode={window_mode} matched_windows={matched_windows} "
        f"train_samples={len(datasets['train'])} val_samples={len(datasets['val'])}",
        flush=True,
    )

    best_val_error = math.inf
    for epoch in range(1, args.epochs + 1):
        epoch_label = f"Epoch {epoch}/{args.epochs}"
        train_metrics = _run_epoch(
            model,
            loaders["train"],
            device,
            optimizer,
            progress=f"{epoch_label} train" if args.progress else None,
        )
        val_metrics = _run_epoch(
            model,
            loaders["val"],
            device,
            progress=f"{epoch_label} val" if args.progress else None,
        )
        record = {"epoch": epoch, "train": train_metrics, "val": val_metrics}
        with (run_dir / "metrics.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
        summary = " ".join(
            f"{split}_{key}={metrics[key]:.6f}"
            for split, metrics in (("train", train_metrics), ("val", val_metrics))
            for key in ("coordinate_mae_m", "mean_3d_error_m")
        )
        print(f"epoch={epoch}/{args.epochs} {summary}", flush=True)
        if val_metrics["mean_3d_error_m"] < best_val_error:
            best_val_error = val_metrics["mean_3d_error_m"]
            torch.save(model.state_dict(), run_dir / "best.pt")
            print(f"saved best.pt val_mean_3d_error_m={best_val_error:.6f}", flush=True)


if __name__ == "__main__":
    main()
