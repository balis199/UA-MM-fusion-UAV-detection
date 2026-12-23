"""JSON configuration and index preparation for MMAUD audio experiments."""

import hashlib
import json
import math
import sqlite3
from contextlib import closing
from pathlib import Path

from thesis.mmaud.index import build_index
from thesis.paths import MMAUD_DATA_DIR, REPO_ROOT

_ROOT_TYPES = {
    "model": (str,),
    "epochs": (int,),
    "batch_size": (int,),
    "device": (str,),
    "seed": (int,),
    "lr": (int, float),
    "run_dir": (str,),
    "progress": (bool,),
    "dataset": (dict,),
}
_DATASET_TYPES = {
    "data_root": (str,),
    "index_path": (str,),
    "clip_manifest": (str,),
    "build_if_missing": (bool,),
    "window_mode": (str,),
    "matched_windows": (bool,),
}


def _check_object(value, allowed, name: str) -> dict:
    if type(value) is not dict:
        raise ValueError(f"{name} must be a JSON object")
    if unknown := set(value) - set(allowed):
        raise ValueError(f"unknown {name} keys: {', '.join(sorted(unknown))}")
    return value


def _check_types(settings: dict, types: dict, prefix: str = "") -> None:
    for key, expected in types.items():
        if key in settings and type(settings[key]) not in expected:
            names = " or ".join(item.__name__ for item in expected)
            raise ValueError(f"{prefix}{key} must be {names}")


def _resolve_path(base: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return (path if path.is_absolute() else base / path).resolve()


def read_audio_config(path: Path) -> dict:
    """Read a config path or preset filename, resolving settings relative to that file."""
    path = Path(path).expanduser()
    if path == Path(path.name) and not path.exists():
        preset = REPO_ROOT / "configs" / "mmaud" / path
        if preset.is_file():
            path = preset
    path = path.resolve()
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}: invalid JSON: {exc.msg}") from exc
    _check_object(config, _ROOT_TYPES, "config")
    _check_types(config, _ROOT_TYPES)

    for key in ("epochs", "batch_size"):
        if key in config and config[key] < 1:
            raise ValueError(f"{key} must be positive")
    if "seed" in config and config["seed"] < 0:
        raise ValueError("seed must be nonnegative")
    if "lr" in config and (not math.isfinite(config["lr"]) or config["lr"] <= 0):
        raise ValueError("lr must be positive and finite")
    for key in ("model", "device", "run_dir"):
        if key in config and not config[key]:
            raise ValueError(f"{key} must be a nonempty string")

    if "dataset" in config:
        dataset = _check_object(config["dataset"], _DATASET_TYPES, "dataset")
        _check_types(dataset, _DATASET_TYPES, "dataset.")
        for key in ("data_root", "index_path", "clip_manifest"):
            if key in dataset and not dataset[key]:
                raise ValueError(f"dataset.{key} must be a nonempty string")
        if "window_mode" in dataset and dataset["window_mode"] not in {"online", "centered"}:
            raise ValueError('dataset.window_mode must be "online" or "centered"')
        for key in ("data_root", "index_path", "clip_manifest"):
            if key in dataset:
                dataset[key] = _resolve_path(path.parent, dataset[key])
    if "run_dir" in config:
        config["run_dir"] = _resolve_path(path.parent, config["run_dir"])
    return config


def prepare_audio_index(settings: dict) -> Path:
    """Return the configured index, building it only when explicitly allowed and missing."""
    data_root = Path(settings.get("data_root", MMAUD_DATA_DIR))
    index_path = Path(settings.get("index_path", data_root / "index.db"))
    clip_manifest = settings.get("clip_manifest")

    if index_path.exists():
        if clip_manifest is not None:
            manifest_path = Path(clip_manifest)
            digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
            try:
                uri = index_path.resolve().as_uri() + "?mode=ro"
                with closing(sqlite3.connect(uri, uri=True)) as conn:
                    row = conn.execute(
                        "SELECT value FROM build_meta WHERE key = 'clip_manifest_sha256'"
                    ).fetchone()
            except sqlite3.Error as exc:
                raise ValueError(f"{index_path}: cannot verify clip manifest: {exc}") from exc
            if row is None or row[0] != digest:
                raise ValueError(f"{index_path}: clip manifest hash mismatch: {manifest_path}")
        return index_path

    if settings.get("build_if_missing", False) is not True:
        raise FileNotFoundError(f"audio index not found: {index_path}")
    manifest_path = (
        Path(clip_manifest)
        if clip_manifest is not None
        else REPO_ROOT / "notebooks" / "mmaud" / "short-clips-v1.json"
    )
    return build_index(
        index_path,
        clip_manifest=manifest_path,
        derived_root=data_root / "derived",
    )
