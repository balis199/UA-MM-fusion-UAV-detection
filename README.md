# UA-MM-fusion-UAV-detection

Thesis code for uncertainty-aware multimodal UAV detection in adverse and out-of-distribution conditions. The current MMAUD audio baselines estimate 3D position in the relative Leica frame.

## Current status

MMAUD is active. The first audio baselines and derived-data tooling are in place; see [TODO.md](TODO.md) for what comes next. [Anti-UAV RGB-T](docs/antiuav.md) is paused.

## Setup

Run commands from the repo root. Install [uv](https://docs.astral.sh/uv/) and run `uv sync`; the repo selects Python 3.13 and installs the `thesis` package.

Set `MMAUD_DATA_DIR` before starting Python if your data is elsewhere. The default is `D:\MMAUD` when it exists, otherwise `data/MMAUD/`. On Slurm the batch script defaults to `/scratch-shared/$USER/MMAUD`.

### Work on audio without the external drive

Keep the derived WAVs and `audio.parquet` files under `data/MMAUD/derived/<sequence>/` and the matching SQLite indexes under `data/MMAUD/indexes/`. These folders are gitignored. Audio training and inspection prefer the local derived audio when `MMAUD_DATA_DIR` is unset. Raw and multimodal tools keep using the normal MMAUD root.

With the audio and matching indexes in place, skip extraction and indexing below and start at step 3. To build an index for a new split, use the full derived extraction and write the result into the local `data/MMAUD/indexes/` folder with `sqlite_index.py --clip-manifest PATH --db PATH`. The audio copy alone does not include the camera and LiDAR inputs used to validate the frozen split. If you re-extract on the external drive, refresh the local WAVs, `audio.parquet` files, and matching indexes together.

## MMAUD: extract, index, train

1. **Extract from complete local bags.** Run this for each V1 recording used for training: `Avata`, `M300`, `Mavic2`, `Mavic3`, and `Pham4`. Omit `--start` and `--duration` for training data. MP3 bag audio requires `ffmpeg` on `PATH`.

   ```sh
   uv run python scripts/mmaud/extract_sequence.py --sequence Avata
   ```

2. **Build the standard split index.** The default preset is [`mmaud-sectioned-short-clips-v1.json`](configs/mmaud/clip_assignments/mmaud-sectioned-short-clips-v1.json). The builder uses the five V1 recordings even though the assignment also contains later recordings.

   ```sh
   uv run python scripts/mmaud/sqlite_index.py
   uv run python scripts/mmaud/manual_audio_dataloader.py --split train --max-batches 1
   ```

   The build writes `indexes/mmaud-sectioned-short-clips-v1.db` under `MMAUD_DATA_DIR`. Skip the build if you already have the matching DB. Pass `--replace` to rebuild it, or `--no-clips --db PATH` for a separate unsplit inspection index. To use an older split, set `dataset.clip_manifest` and `dataset.index_path` in the training config. Relative paths in JSON resolve from the config file.

   New indexes match manifests by JSON content, so indentation, key order and line endings do not matter. Existing indexes that stored a file-byte hash still accept Windows and Linux line endings. If other formatting changed, use the original manifest or rebuild the old index.

3. **Run an audio smoke test, then train.** CPU is the default. Add `--device cuda` on a CUDA-enabled machine.

   ```sh
   uv run python scripts/mmaud/train_audio.py --config audio-online.json --epochs 1 --progress
   ```

   On the cluster, use a Linux `.venv` with CUDA-enabled PyTorch and submit from the repo root:

   ```sh
   sbatch scripts/mmaud/train_audio.sbatch 10 av-dtec
   ```

   The batch script takes an epoch count and an optional model name. It requests `gpu_mig` for 20 minutes; override `--time` at submission for longer runs. It stores runs in `$HOME/mmaud-runs/`; local runs go to `experiments/mmaud/audio/`. Each run records resolved settings and input hashes in `config.json`, epoch metrics in `metrics.jsonl`, and the lowest-validation-error weights in `best.pt`.

### Data and index roles

- **Raw MMAUD:** Use `thesis.mmaud.data` to read raw files. `mmaud_path` checks local disk before Hugging Face, `mmaud_url` supports streaming, and `mmaud_files` lists the Hub first with a disk fallback. Replay and extraction require complete local bags. For a small inspection download, run `uv run python scripts/mmaud/fetch_sequence.py Avata --max-frames-per-modality 5`. Sensor bags are opt-in. `download.py` fetches the full dataset.
- **Derived data:** Full extractions live in `MMAUD_DATA_DIR/derived/<sequence>/`. Parquet holds timestamps, observations and file or sample offsets; JPEGs and WAVs hold the image and audio payloads. Timestamps use bag time; audio offsets count WAV sample frames, not individual channel samples. Bounded extractions write under `MMAUD_DATA_DIR/derived_windows/` and cannot replace full training inputs.
- **SQLite:** The DB indexes observations and Leica labels, records time matches, and applies the selected clip assignment. Both Parquet and SQLite use integer nanoseconds for bag timestamps. The DB references the derived files; rebuild it when the source extraction or assignment changes. Use one DB for the same recording set, split assignment and modalities.
- **Rerun:** `.rrd` files are for viewing, not training. They can be regenerated from raw bags or derived files.

### Evaluation protocol

The standard split is a **within-recording holdout**. Each recording contributes separate time sections to train, validation, and test. Each short clip inherits its section's split. The sections keep train and evaluation audio windows apart, but the splits share recording conditions. This protocol does not measure generalization to unseen recordings or out-of-distribution settings. The trainer uses only train and validation.

Keep the manifest content identity and anchor hashes fixed when comparing models or transforms. `audio-online.json` and `audio-centered.json` use the same eligible anchors: online windows use past audio; centered windows can use future audio and are offline only. See [temporal alignment notes](docs/mmaud-alignment.md) and [upstream challenge splits](docs/mmaud-splits.md) for how our protocol differs from prior work.

The available model presets are `av-dtec`, `av-dtec-v2`, `av-fdti`, `av-fdti-v2`, and `tame`. V2 presets change more than the encoder, so do not treat v1 versus v2 as an encoder-only ablation. To compare TAME normalization, use `tame-log-mel.json` (shared-reference log-mel) and `tame-original.json` (per-microphone min-max mel). Keep the other settings fixed and start with a small batch.

### Inspect data and runs

```sh
uv run python scripts/mmaud/build_derived_recording.py --sequence Avata --overview
uv run python scripts/mmaud/build_recording.py --sequence Avata --list
uv run marimo run notebooks/mmaud/replay_rosbag.py
uv run marimo run notebooks/mmaud/clip_authoring.py
uv run marimo run notebooks/mmaud/audio_experiments.py
```

`build_derived_recording.py --detail --start 10 --duration 30` views a window of a full derived extraction. The raw bag recorder supports `--duration` for a small replay. See [benchmarks](docs/benchmarks.md) for recording performance.

The clip authoring app checks an assignment against local derived data before showing its V1 timeline and counts. Later recordings stay in the assignment but are marked as not indexed. If a check fails, the app shows the error instead of the preview. Saving a valid draft under `configs/mmaud/clip_assignments/` does not rebuild SQLite or change the training default. The experiments app shows metrics and single-clip prediction previews from saved runs.

## Development

- `src/thesis/`: reusable dataset and model code. `scripts/`: CLI entry points. `notebooks/`: exploration and inspection apps. `configs/`: experiment and split presets.
- Run `uv run ruff check .` and `uv run ruff format --check .`. Ruff excludes notebooks in directory scans.
- Data, generated indexes and recordings, model weights, and experiment outputs stay out of version control.
- License: [MIT](LICENSE). The project layout draws on `am00ma/thesis-template`.
