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
from thesis.mmaud.models.audio import audio_factory
from thesis.mmaud.models.audio.audio_factory import (
    AUDIO_MODELS,
    audio_transform_for_model,
    build_audio_model,
)
from thesis.paths import MMAUD_AUDIO_DATA_DIR, REPO_ROOT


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


def gaussian_axis_nll(
    xyz_m: torch.Tensor, log_var_m2: torch.Tensor, target_xyz_m: torch.Tensor
) -> torch.Tensor:
    """Return full Gaussian NLL in nats for each sample and coordinate axis."""
    xyz_m = xyz_m.float()
    log_var_m2 = log_var_m2.float()
    target_xyz_m = target_xyz_m.float()
    residual = target_xyz_m - xyz_m
    return 0.5 * (residual.square() * torch.exp(-log_var_m2) + log_var_m2 + math.log(2 * math.pi))


def _run_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    *,
    progress: str | None = None,
    head: str = "point",
) -> dict[str, float | int]:
    if head not in {"point", "gaussian"}:
        raise ValueError(f"unknown head {head!r}")
    training = optimizer is not None
    if training:
        model.train()
    else:
        model.eval()

    axis_absolute_sum = torch.zeros(3, dtype=torch.float64, device=device)
    axis_error_sum = torch.zeros_like(axis_absolute_sum)
    gaussian_nll_sum = torch.zeros((), dtype=torch.float64, device=device)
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
            output = model(audio)
            if head == "gaussian":
                try:
                    predicted = output.xyz_m
                    log_var_m2 = output.log_var_m2
                except AttributeError as exc:
                    raise RuntimeError(
                        "expected Gaussian predictions with xyz_m and log_var_m2"
                    ) from exc
                if log_var_m2.shape != target.shape:
                    raise RuntimeError(
                        f"expected Gaussian log variances with shape {tuple(target.shape)}, "
                        f"got {tuple(log_var_m2.shape)}"
                    )
                if not torch.isfinite(log_var_m2).all():
                    raise RuntimeError("nonfinite Gaussian log variances")
            else:
                predicted = output
            if predicted.shape != target.shape:
                raise RuntimeError(
                    f"expected predictions with shape {tuple(target.shape)}, "
                    f"got {tuple(predicted.shape)}"
                )
            if not torch.isfinite(predicted).all():
                raise RuntimeError("nonfinite XYZ predictions")
            if head == "gaussian":
                axis_nll = gaussian_axis_nll(predicted, log_var_m2, target)
                loss = axis_nll.mean()
                gaussian_nll_sum += axis_nll.detach().double().mean(dim=1).sum()
            else:
                loss = l1_loss(predicted, target)
            if not torch.isfinite(loss):
                loss_name = "Gaussian NLL" if head == "gaussian" else "coordinate L1"
                raise RuntimeError(f"nonfinite {loss_name} loss")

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
    if head == "gaussian":
        metrics["gaussian_nll_nats_per_axis"] = (gaussian_nll_sum / sample_count).item()
    if not all(math.isfinite(value) for key, value in metrics.items() if key != "samples"):
        raise RuntimeError("nonfinite aggregate epoch metric")
    return metrics


def _dataset_for_index(index_path: Path, split: str, settings: dict):
    return MMAUDAudioDataset(split, index_path=index_path, **settings)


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
    parser.add_argument("--head", choices=("point", "gaussian"), default="point")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.999)
    parser.add_argument("--eps", type=float, default=1e-8)
    parser.add_argument("--amsgrad", action=argparse.BooleanOptionalAction, default=False)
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
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error("weight decay must be nonnegative and finite")
    for name in ("beta1", "beta2"):
        value = getattr(args, name)
        if not math.isfinite(value) or not 0 <= value < 1:
            parser.error(f"{name} must be finite and in [0, 1)")
    if not math.isfinite(args.eps) or args.eps <= 0:
        parser.error("eps must be positive and finite")
    if type(args.amsgrad) is not bool:
        parser.error("amsgrad must be a boolean")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; use --device cpu or a CUDA-enabled PyTorch runtime")

    window_mode = dataset_settings.get("window_mode", "online")
    matched_windows = dataset_settings.get("matched_windows", False)
    use_fdti_offsets = dataset_settings.get("use_fdti_offsets", False)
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

    data_root = Path(dataset_settings.get("data_root", MMAUD_AUDIO_DATA_DIR)).expanduser().resolve()
    try:
        index_path = prepare_audio_index(
            dataset_settings | {"data_root": data_root, "clip_manifest": clip_manifest}
        )
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    constructor_settings = {
        "data_root": data_root,
        "window_mode": window_mode,
        "matched_windows": matched_windows,
        "use_fdti_offsets": use_fdti_offsets,
    }
    datasets = {
        split: _dataset_for_index(index_path, split, constructor_settings)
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
    model = build_audio_model(args.model, head=args.head).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(args.beta1, args.beta2),
        eps=args.eps,
        amsgrad=args.amsgrad,
    )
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
    loss = {
        "name": "gaussian_nll" if args.head == "gaussian" else "coordinate_l1",
        "reduction": "mean_over_samples_and_coordinates",
        "unit": "nats_per_axis" if args.head == "gaussian" else "m",
    }
    if args.head == "gaussian":
        loss.update(
            {
                "coordinate_unit": "m",
                "var_floor_m2": audio_factory.GAUSSIAN_VAR_FLOOR_M2,
                "initial_var_m2": audio_factory.GAUSSIAN_INITIAL_VAR_M2,
            }
        )
    config = {
        "model": args.model,
        "head": args.head,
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
            "betas": optimizer.param_groups[0]["betas"],
            "eps": optimizer.param_groups[0]["eps"],
            "amsgrad": optimizer.param_groups[0]["amsgrad"],
        },
        "loss": loss,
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
            "use_fdti_offsets": use_fdti_offsets,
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
            head=args.head,
        )
        val_metrics = _run_epoch(
            model,
            loaders["val"],
            device,
            progress=f"{epoch_label} val" if args.progress else None,
            head=args.head,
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
