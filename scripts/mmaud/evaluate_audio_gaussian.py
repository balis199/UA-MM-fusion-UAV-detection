"""Score the Gaussian audio checkpoint on frozen MMAUD validation clips."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from scipy.stats import chi2, norm, rankdata
from torch.utils.data import DataLoader
from train_audio import _dataset_for_index, gaussian_axis_nll

from thesis.mmaud.audio_transforms import audio_collate
from thesis.mmaud.manifest_identity import IDENTITY_KEY
from thesis.mmaud.models.audio.audio_factory import build_audio_model

_LEVELS = (50, 80, 90, 95)


def _check_identity(config: dict, split: str, metadata: dict) -> None:
    for key in ("clip_manifest_sha256", IDENTITY_KEY):
        expected = config.get(key)
        if (key == "clip_manifest_sha256" and not expected) or metadata.get(key) != expected:
            raise ValueError(f"{split} dataset does not match run {key}")
    expected = config["dataset"]["anchor_sha256"].get(split)
    if (split == "val" and not expected) or (
        expected is not None and metadata.get("audio_anchor_sha256") != expected
    ):
        raise ValueError(f"{split} anchors do not match the saved run")


def _score(
    target: torch.Tensor,
    mean: torch.Tensor,
    log_var: torch.Tensor,
    failure_m: float | None,
) -> dict:
    target, mean, log_var = target.double(), mean.double(), log_var.double()
    if (
        target.ndim != 2
        or target.shape[1] != 3
        or target.shape[0] == 0
        or mean.shape != target.shape
        or log_var.shape != target.shape
    ):
        raise ValueError("expected nonempty matching target, mean and log variance of shape [B, 3]")
    variance = log_var.exp()
    std = variance.sqrt()
    residual = mean - target
    standardized = residual / std
    error_3d = torch.linalg.vector_norm(residual, dim=1)
    nll = gaussian_axis_nll(mean, log_var, target).mean()
    if not all(
        torch.isfinite(value).all()
        for value in (target, mean, log_var, variance, standardized, error_3d, nll)
    ):
        raise ValueError("nonfinite Gaussian evaluation values")
    distance_sq = standardized.square().sum(dim=1)
    if not torch.isfinite(distance_sq).all():
        raise ValueError("nonfinite Gaussian ellipsoid distances")
    report = {
        "samples": len(target),
        "mean_3d_error_m": error_3d.mean().item(),
        "axis_mae_m": residual.abs().mean(dim=0).tolist(),
        "axis_mean_std_m": std.mean(dim=0).tolist(),
        "gaussian_nll_nats_per_axis": nll.item(),
        "marginal_coverage_xyz": {
            str(level): (standardized.abs() <= norm.ppf((1 + level / 100) / 2))
            .double()
            .mean(dim=0)
            .tolist()
            for level in _LEVELS
        },
        "joint_coverage": {
            str(level): (distance_sq <= chi2.ppf(level / 100, df=3)).double().mean().item()
            for level in _LEVELS
        },
    }
    if failure_m is not None:
        failures = (error_3d > failure_m).numpy()
        count = int(failures.sum())
        other = len(failures) - count
        auroc = None
        if count and other:
            ranks = rankdata(torch.linalg.vector_norm(std, dim=1).numpy())
            auroc = float((ranks[failures].sum() - count * (count + 1) / 2) / (count * other))
        report["failure_detection"] = {"threshold_m": failure_m, "failures": count, "auroc": auroc}
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--failure-m", type=float, help="Predeclared 3D error tolerance in meters")
    args = parser.parse_args()
    if args.failure_m is not None and (not math.isfinite(args.failure_m) or args.failure_m <= 0):
        parser.error("--failure-m must be positive and finite")

    config = json.loads((args.run_dir / "config.json").read_text(encoding="utf-8"))
    if config.get("head") != "gaussian":
        parser.error("this evaluator requires a Gaussian run")
    dataset_config = config["dataset"]
    settings = {
        key: dataset_config[key]
        for key in ("data_root", "window_mode", "matched_windows", "use_fdti_offsets")
        if key in dataset_config
    }
    settings["data_root"] = Path(settings["data_root"])
    index = Path(dataset_config["index_path"])
    validation = _dataset_for_index(index, "val", settings)
    _check_identity(config, "val", validation.meta)
    dataset = validation
    if args.split == "test":
        dataset = _dataset_for_index(index, "test", settings)
        _check_identity(config, "test", dataset.meta)
    if not len(dataset):
        parser.error(f"{args.split} split has no usable audio anchors")

    model = build_audio_model(config["model"], head="gaussian")
    model.load_state_dict(
        torch.load(args.run_dir / "best.pt", map_location="cpu", weights_only=True)
    )
    model.eval()
    loader = DataLoader(
        dataset, batch_size=config["batch_size"], collate_fn=audio_collate(config["transform"])
    )
    columns = {key: [] for key in ("target_xyz_m", "xyz_m", "log_var_m2", "gt_ns")}
    clips = []
    sequences = []
    with torch.inference_mode():
        for batch in loader:
            prediction = model(batch["audio"])
            columns["target_xyz_m"].append(batch["xyz_m"])
            columns["xyz_m"].append(prediction.xyz_m)
            columns["log_var_m2"].append(prediction.log_var_m2)
            columns["gt_ns"].append(batch["gt_ns"])
            clips.extend(batch["clip_id"])
            sequences.extend(batch["sequence"])
    data = {key: torch.cat(parts) for key, parts in columns.items()}
    report = _score(data["target_xyz_m"], data["xyz_m"], data["log_var_m2"], args.failure_m)
    report.update(
        split=args.split,
        clips=len(set(zip(sequences, clips, strict=True))),
        anchor_sha256=dataset.meta["audio_anchor_sha256"],
    )
    artifact = args.run_dir / f"gaussian-{args.split}.npz"
    text = json.dumps(report, indent=2, allow_nan=False)
    with artifact.open("xb") as file:
        np.savez_compressed(
            file,
            **{name: value.numpy() for name, value in data.items()},
            var_m2=data["log_var_m2"].double().exp().numpy(),
            clip_id=np.asarray(clips, dtype=str),
            sequence=np.asarray(sequences, dtype=str),
            report=text,
        )
    print(text)


if __name__ == "__main__":
    main()
