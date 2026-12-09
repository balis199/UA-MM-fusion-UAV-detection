"""Run configuration dataclass (data + model settings), dataset-agnostic.

Not wired to `config/default.json` yet: nothing loads the json and the
`data_name` defaults disagree (dataclass "boxes" vs json "visible"). The
Anti-UAV dataloader path does not use `Config` at all (it passes kwargs to
`AntiUAVFrames` directly). Decide json vs kwargs-only before wiring more CLIs
to `Config` (TODO.md item 18).
"""

from dataclasses import dataclass
from pathlib import Path

from thesis.paths import CONFIG_DIR, DATA_DIR, OUTPUT_DIR


@dataclass()
class Config:
    config_path: Path = CONFIG_DIR / "default.json"

    # Basics
    debug: bool = False
    data_dir: Path = DATA_DIR
    output_dir: Path = OUTPUT_DIR

    # Data
    # leftover from the removed template toy dataset (data/boxes); unused, see module docstring
    data_name: str = "boxes"
    data_split: str = "train"
    data_frac: float = 1.0
    data_seed: int = 7
    data_batch_size: int = 32

    # Model - common
    model_name: str = "yolov5s"

    # --- Individual model configs ---

    # yolo
    model_yolo_pretrained: bool = True
    # local checkpoint (e.g. model_weights/edtc_yolov5s.pt); when set, loaded via
    # torch.hub "custom" instead of the pretrained hub model
    model_yolo_weights: Path | None = None

    # unet
    model_unet_in_channels: int = 3
    model_unet_out_channels: int = 1
    model_unet_init_features: int = 32
    model_unet_pretrained: bool = True
