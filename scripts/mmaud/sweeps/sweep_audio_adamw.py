"""Run a resumable one-factor-at-a-time AdamW sweep for MMAUD audio."""

import json
import math
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import psutil

from thesis.paths import REPO_ROOT

TRAIN_SCRIPT = REPO_ROOT / "scripts" / "mmaud" / "train_audio.py"
BASE_CONFIG = REPO_ROOT / "configs" / "mmaud" / "audio-fdti-v2-repeats-v1.json"
SWEEP_ROOT = REPO_ROOT / "experiments" / "mmaud" / "audio" / "sweep-adamw"
EPOCHS = 10
FIXED_SETTINGS = {
    "epochs": EPOCHS,
    "device": "cpu",
    "batch_size": 32,
    "num_workers": 0,
    "seed": 42,
}
DEFAULT_PARAMETERS = {
    "lr": 0.0001,
    "weight_decay": 0.01,
    "beta1": 0.9,
    "beta2": 0.999,
    "eps": 1e-8,
    "amsgrad": False,
}
STAGES = (
    ("lr", (0.00005, 0.0001, 0.0002, 0.0005)),
    ("weight_decay", (0.0, 0.001, 0.01)),
    ("beta1", (0.85, 0.9, 0.95)),
    ("beta2", (0.99, 0.999, 0.9999)),
    ("eps", (1e-8, 1e-7, 1e-6)),
    ("amsgrad", (False, True)),
)

Parameters = dict[str, float | bool]


@dataclass(frozen=True)
class Candidate:
    parameters: Parameters
    run_dir: Path
    baseline_reuse: bool = False


def run_dir_name(parameters: Parameters) -> str:
    amsgrad = str(parameters["amsgrad"]).lower()
    return (
        f"lr-{parameters['lr']}_wd-{parameters['weight_decay']}_"
        f"beta1-{parameters['beta1']}_beta2-{parameters['beta2']}_"
        f"eps-{parameters['eps']}_amsgrad-{amsgrad}"
    )


def plan_stage(stage_index: int, current_best: dict | None, sweep_root: Path) -> list[Candidate]:
    parameter, values = STAGES[stage_index]
    inherited = DEFAULT_PARAMETERS if current_best is None else current_best["parameters"]
    candidates = []
    for value in values:
        parameters = dict(inherited)
        parameters[parameter] = value
        baseline_reuse = current_best is not None and parameters == current_best["parameters"]
        candidates.append(
            Candidate(parameters, sweep_root / run_dir_name(parameters), baseline_reuse)
        )
    return candidates


def select_best(results: list[dict]) -> dict:
    if not results:
        raise ValueError("cannot select a best row from an empty stage")
    best = results[0]
    for result in results[1:]:
        if (
            result["best_validation"]["mean_3d_error_m"]
            < best["best_validation"]["mean_3d_error_m"]
        ):
            best = result
    return best


def optimizer_arguments(parameters: Parameters) -> list[str]:
    arguments = []
    for flag, key in (
        ("--lr", "lr"),
        ("--weight-decay", "weight_decay"),
        ("--beta1", "beta1"),
        ("--beta2", "beta2"),
        ("--eps", "eps"),
    ):
        arguments.extend((flag, str(parameters[key])))
    arguments.append("--amsgrad" if parameters["amsgrad"] else "--no-amsgrad")
    return arguments


def build_train_command(candidate: Candidate, base_config: Path, train_script: Path) -> list[str]:
    return [
        sys.executable,
        str(train_script),
        "--config",
        str(base_config),
        "--epochs",
        str(EPOCHS),
        "--device",
        "cpu",
        "--batch-size",
        "32",
        "--num-workers",
        "0",
        "--seed",
        "42",
        "--run-dir",
        str(candidate.run_dir),
        *optimizer_arguments(candidate.parameters),
    ]


def _expected_config(parameters: Parameters, base_config: Path) -> dict:
    preset = json.loads(base_config.read_text(encoding="utf-8"))
    overridden = {
        "dataset",
        "run_dir",
        *FIXED_SETTINGS,
        *DEFAULT_PARAMETERS,
    }
    expected = {key: value for key, value in preset.items() if key not in overridden}
    expected.update(FIXED_SETTINGS)
    expected["optimizer"] = {
        "name": "AdamW",
        "lr": parameters["lr"],
        "weight_decay": parameters["weight_decay"],
        "betas": [parameters["beta1"], parameters["beta2"]],
        "eps": parameters["eps"],
        "amsgrad": parameters["amsgrad"],
    }
    if "dataset" in preset:
        dataset = {}
        for key, value in preset["dataset"].items():
            if key in {"data_root", "index_path", "clip_manifest"}:
                path = Path(value).expanduser()
                dataset[key] = str(
                    (path if path.is_absolute() else base_config.parent / path).resolve()
                )
            else:
                dataset[key] = value
        expected["dataset"] = dataset
    return expected


def _assert_config_matches(actual: dict, expected: dict, prefix: str = "config") -> None:
    for key, expected_value in expected.items():
        location = f"{prefix}.{key}"
        if key not in actual:
            raise ValueError(f"missing {location}")
        actual_value = actual[key]
        if isinstance(expected_value, dict):
            if not isinstance(actual_value, dict):
                raise ValueError(f"{location} is not an object")
            _assert_config_matches(actual_value, expected_value, location)
        elif isinstance(expected_value, list):
            if not isinstance(actual_value, list) or len(actual_value) != len(expected_value):
                raise ValueError(f"{location} does not match")
            for index, (actual_item, expected_item) in enumerate(
                zip(actual_value, expected_value, strict=True)
            ):
                if actual_item != expected_item:
                    raise ValueError(f"{location}[{index}] does not match")
        elif isinstance(expected_value, bool):
            if type(actual_value) is not bool or actual_value != expected_value:
                raise ValueError(f"{location} does not match")
        elif isinstance(expected_value, (int, float)):
            if (
                isinstance(actual_value, bool)
                or not isinstance(actual_value, (int, float))
                or actual_value != expected_value
            ):
                raise ValueError(f"{location} does not match")
        elif actual_value != expected_value:
            raise ValueError(f"{location} does not match")


def _read_validation_rows(run_dir: Path) -> list[dict]:
    metrics_path = run_dir / "metrics.jsonl"
    if not metrics_path.is_file():
        raise ValueError(f"incomplete run dir {run_dir}: missing metrics.jsonl")
    try:
        rows = [
            json.loads(line)
            for line in metrics_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid metrics.jsonl in {run_dir}: {exc}") from exc
    if len(rows) != EPOCHS:
        raise ValueError(f"incomplete run dir {run_dir}: expected 10 metric rows, got {len(rows)}")
    for row in rows:
        try:
            value = row["val"]["mean_3d_error_m"]
        except (KeyError, TypeError) as exc:
            raise ValueError(f"invalid validation metrics in {run_dir}") from exc
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise ValueError(f"invalid validation mean_3d_error_m in {run_dir}")
    return rows


def _validation_summary(row: dict) -> dict:
    summary = dict(row["val"])
    summary["epoch"] = row.get("epoch")
    return summary


def _read_completed_run(candidate: Candidate, expected_config: dict) -> dict:
    run_dir = candidate.run_dir
    config_path = run_dir / "config.json"
    if not config_path.is_file():
        raise ValueError(f"incomplete run dir {run_dir}: missing config.json")
    if not (run_dir / "best.pt").is_file():
        raise ValueError(f"incomplete run dir {run_dir}: missing best.pt")
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid config.json in {run_dir}: {exc}") from exc
    if not isinstance(config, dict):
        raise ValueError(f"invalid config.json in {run_dir}: expected an object")
    try:
        _assert_config_matches(config, expected_config)
    except ValueError as exc:
        raise ValueError(f"mismatched run config in {run_dir}: {exc}") from exc

    rows = _read_validation_rows(run_dir)
    best_row = rows[0]
    for row in rows[1:]:
        if row["val"]["mean_3d_error_m"] < best_row["val"]["mean_3d_error_m"]:
            best_row = row
    return {
        "run_dir": str(run_dir),
        "parameters": dict(candidate.parameters),
        "best_validation": _validation_summary(best_row),
        "latest_validation": _validation_summary(rows[-1]),
    }


def _write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_name(path.name + ".tmp")
    try:
        staged.write_text(
            json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


def _previous_wall_seconds(run_dir: Path) -> float | None:
    sidecar_path = run_dir / "sweep-result.json"
    if not sidecar_path.exists():
        return None
    try:
        sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid sweep-result.json in {run_dir}: {exc}") from exc
    if not isinstance(sidecar, dict):
        raise ValueError(f"invalid sweep-result.json in {run_dir}: expected an object")
    value = sidecar.get("wall_seconds")
    if value is None:
        return None
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError(f"invalid wall_seconds in {sidecar_path}")
    return float(value)


def execute_candidate(candidate: Candidate, base_config: Path, train_script: Path) -> dict:
    expected_config = _expected_config(candidate.parameters, base_config)
    if candidate.run_dir.exists():
        if not candidate.run_dir.is_dir():
            raise ValueError(f"run dir is not a directory: {candidate.run_dir}")
        result = _read_completed_run(candidate, expected_config)
        result["wall_seconds"] = _previous_wall_seconds(candidate.run_dir)
        result["reused"] = True
    else:
        if candidate.baseline_reuse:
            raise ValueError(f"baseline run dir is missing: {candidate.run_dir}")
        started = time.monotonic()
        subprocess.run(
            build_train_command(candidate, base_config, train_script),
            cwd=REPO_ROOT,
            check=True,
        )
        wall_seconds = time.monotonic() - started
        result = _read_completed_run(candidate, expected_config)
        result["wall_seconds"] = wall_seconds
        result["reused"] = False
    _write_json_atomic(candidate.run_dir / "sweep-result.json", result)
    return result


def ensure_no_active_training() -> None:
    active_pids = []
    for process in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            if process.pid == os.getpid():
                continue
            info = process.info
            name = (info.get("name") or "").lower()
            command = info.get("cmdline") or []
            is_trainer = any(
                argument.replace("\\", "/").rsplit("/", 1)[-1].lower() == "train_audio.py"
                for argument in command
            )
            if name.startswith("python") and is_trainer:
                active_pids.append(process.pid)
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue
    if active_pids:
        pids = ", ".join(str(pid) for pid in active_pids)
        raise RuntimeError(f"refusing to start while python train_audio.py is active: PIDs {pids}")


def run_sweep(
    sweep_root: Path,
    *,
    base_config: Path = BASE_CONFIG,
    train_script: Path = TRAIN_SCRIPT,
) -> dict:
    ensure_no_active_training()
    summary = {
        "base_config": str(base_config),
        "settings": FIXED_SETTINGS,
        "stages": [],
        "selected_best": None,
    }
    current_best = None
    for stage_index, (parameter, _) in enumerate(STAGES):
        candidates = plan_stage(stage_index, current_best, sweep_root)
        results = []
        for candidate in candidates:
            results.append(execute_candidate(candidate, base_config, train_script))
        current_best = select_best(results)
        summary["stages"].append(
            {
                "parameter": parameter,
                "candidates": results,
                "selected_best": current_best,
            }
        )
        summary["selected_best"] = current_best
        _write_json_atomic(sweep_root / "sweep-summary.json", summary)
        metric = current_best["best_validation"]["mean_3d_error_m"]
        print(
            f"stage={parameter} winner={current_best['run_dir']} val_mean_3d_error_m={metric}",
            flush=True,
        )

    print(f"final overall best run dir: {current_best['run_dir']}", flush=True)
    metrics = {
        "best_validation": current_best["best_validation"],
        "latest_validation": current_best["latest_validation"],
    }
    print(f"final overall best metrics: {json.dumps(metrics, sort_keys=True)}", flush=True)
    return summary


def main() -> None:
    run_sweep(SWEEP_ROOT)


if __name__ == "__main__":
    main()
