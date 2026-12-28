"""Single source of truth for repo paths, plus a helper for dataset-relative paths.

Set MMAUD_DATA_DIR (and any other env override) before importing this module;
the constants are resolved once at import time and later env changes have no effect.

Generic dirs (DATA_DIR, OUTPUT_DIR, MODEL_WEIGHTS_DIR) and dataset roots. All
directory constants are anchored at REPO_ROOT, so they resolve correctly
regardless of the working directory the
code (notebook, script, ...) is launched from. Never hardcode paths elsewhere.
MMAUD_DATA_DIR can be set in the environment. It defaults to the external disk
D:\\MMAUD when that directory exists, else the repo-local data/MMAUD (with a warning).
MMAUD_AUDIO_DATA_DIR also respects MMAUD_DATA_DIR when set; otherwise it prefers
repo-local derived audio so training does not need the external disk.

Use these constants and `join()` for local dataset paths. For raw MMAUD files,
use the helpers in `src/thesis/mmaud/data.py` (`mmaud_path` / `mmaud_url` /
`mmaud_files`), which do exactly this: read from MMAUD_DATA_DIR when the file is
there, else fetch just that file on the fly from Hugging Face (Yuan-Shenghai/MMAUD)
via huggingface_hub (hf_hub_download into the HF cache, or hf_hub_url for
streaming); never download into the repo.
Derived data and SQLite indexes stay local. Tests of raw MMAUD access cover
both populated local data and the mocked Hugging Face fallback.

The sqlite index stores frame paths relative to the dataset root, with Windows
separators if the index was built on Windows. `join()` accepts both separator
styles on any host OS, so callers never hand-roll `.replace("\\", "/")`.
"""

import os
import warnings
from pathlib import Path, PureWindowsPath

# repo root (UA-MM-fusion-UAV-detection), two levels above this file
REPO_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = REPO_ROOT / "data"
OUTPUT_DIR = REPO_ROOT / "outputs"
MODEL_WEIGHTS_DIR = REPO_ROOT / "model_weights"
# Anti-UAV RGB-T dataset root (paused for now, see README "Current status")
ANTI_UAV_DATA_DIR = DATA_DIR / "Anti-UAV-RGBT"


# MMAUD dataset root (active dataset; imported from Hugging Face). Too big for
# the repo drive, so it defaults to the external disk D:\MMAUD when that
# directory exists, else the repo-local data/MMAUD (with a warning). The
# MMAUD_DATA_DIR environment variable overrides both, e.g. MMAUD_DATA_DIR=D:\MMAUD
MMAUD_EXTERNAL_DATA_DIR = Path("D:/MMAUD")


def _mmaud_data_dir() -> Path:
    r"""Resolve the MMAUD root: env var, else D:\MMAUD if it exists, else repo-local."""
    env = os.environ.get("MMAUD_DATA_DIR")
    if env:
        return Path(env).expanduser()
    if MMAUD_EXTERNAL_DATA_DIR.is_dir():
        return MMAUD_EXTERNAL_DATA_DIR
    fallback = DATA_DIR / "MMAUD"
    warnings.warn(
        f"MMAUD_DATA_DIR is not set and {MMAUD_EXTERNAL_DATA_DIR} does not exist; "
        f"falling back to the repo-local {fallback}. Set MMAUD_DATA_DIR or run "
        "scripts/mmaud/download.py to import the full dataset.",
        stacklevel=2,
    )
    return fallback


MMAUD_DATA_DIR = _mmaud_data_dir()


def _mmaud_audio_data_dir() -> Path:
    local = DATA_DIR / "MMAUD"
    if not os.environ.get("MMAUD_DATA_DIR") and any(local.glob("derived/*/audio.parquet")):
        return local
    return MMAUD_DATA_DIR


MMAUD_AUDIO_DATA_DIR = _mmaud_audio_data_dir()


def join(root: Path | str, relative: str | Path) -> Path:
    """Join a dataset-relative path onto ``root``, accepting Windows separators.

    PureWindowsPath parses both ``\\`` and ``/`` as separators on any host OS.
    """
    return Path(root).joinpath(*PureWindowsPath(str(relative)).parts)
