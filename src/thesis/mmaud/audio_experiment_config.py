"""JSON configuration and index preparation for MMAUD audio experiments."""

import json
import math
import sqlite3
from contextlib import closing
from pathlib import Path

from thesis.mmaud.clip_paths import CANONICAL_CLIP_MANIFEST, clip_index_path, default_clip_index
from thesis.mmaud.index import build_index
from thesis.mmaud.manifest_identity import verify_manifest_identity
from thesis.paths import MMAUD_AUDIO_DATA_DIR, REPO_ROOT

_ROOT_TYPES = {
    "model": (str,),
    "head": (str,),
    "transform": (str,),
    "epochs": (int,),
    "batch_size": (int,),
    "num_workers": (int,),
    "device": (str,),
    "seed": (int,),
    "lr": (int, float),
    "weight_decay": (int, float),
    "beta1": (int, float),
    "beta2": (int, float),
    "eps": (int, float),
    "amsgrad": (bool,),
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
    "use_fdti_offsets": (bool,),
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
    if "num_workers" in config and config["num_workers"] < 0:
        raise ValueError("num_workers must be nonnegative")
    if "seed" in config and config["seed"] < 0:
        raise ValueError("seed must be nonnegative")
    if "lr" in config and (not math.isfinite(config["lr"]) or config["lr"] <= 0):
        raise ValueError("lr must be positive and finite")
    if "weight_decay" in config and (
        not math.isfinite(config["weight_decay"]) or config["weight_decay"] < 0
    ):
        raise ValueError("weight_decay must be nonnegative and finite")
    for key in ("beta1", "beta2"):
        if key in config and (not math.isfinite(config[key]) or not 0 <= config[key] < 1):
            raise ValueError(f"{key} must be finite and in [0, 1)")
    if "eps" in config and (not math.isfinite(config["eps"]) or config["eps"] <= 0):
        raise ValueError("eps must be positive and finite")
    for key in ("model", "transform", "device", "run_dir"):
        if key in config and not config[key]:
            raise ValueError(f"{key} must be a nonempty string")
    if "head" in config and config["head"] not in {"point", "gaussian"}:
        raise ValueError('head must be "point" or "gaussian"')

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


def read_build_meta(index_path: Path) -> dict[str, str]:
    uri = Path(index_path).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as conn:
        return dict(conn.execute("SELECT key, value FROM build_meta"))


def prepare_audio_index(settings: dict) -> Path:
    """Return the configured index, building it only when explicitly allowed and missing."""
    data_root = Path(settings.get("data_root", MMAUD_AUDIO_DATA_DIR))
    clip_manifest = settings.get("clip_manifest")
    manifest_path = Path(clip_manifest) if clip_manifest is not None else CANONICAL_CLIP_MANIFEST
    if "index_path" in settings:
        index_path = Path(settings["index_path"])
    elif clip_manifest is not None:
        index_path = clip_index_path(data_root, manifest_path)
    else:
        index_path = default_clip_index(data_root)

    if index_path.exists():
        try:
            metadata = read_build_meta(index_path)
        except sqlite3.Error as exc:
            raise ValueError(f"{index_path}: cannot verify clip manifest: {exc}") from exc
        raw = manifest_path.read_bytes()
        try:
            verify_manifest_identity(raw, metadata)
        except ValueError as exc:
            raise ValueError(f"{index_path}: {exc}: {manifest_path}") from exc
        return index_path

    if settings.get("build_if_missing", False) is not True:
        raise FileNotFoundError(f"audio index not found: {index_path}")
    index_path.parent.mkdir(parents=True, exist_ok=True)
    return build_index(
        index_path,
        clip_manifest=manifest_path,
        derived_root=data_root / "derived",
    )
