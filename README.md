# UA-MM-fusion-UAV-detection
A repo that explores Uncertainty Aware Multimodal Fusion for UAV detection in adverse and out-of-distribution conditions.


Project structure adapted from am00ma/thesis-template.

## Current status

- **Anti-UAV is paused for now; MMAUD is next** (supervisor decision after the alignment analysis below): dataset import + exploration come first; the full MMAUD pipeline plan is in TODO.md. Everything Anti-UAV-specific is annotated as such; see "Generic vs dataset-specific" below the repository layout.
- **Data pipeline is done**: the Anti-UAV RGB-T videos are cut up into per-frame PNGs (`data/Anti-UAV-RGBT/processed/`) and indexed into a SQLite database (`index.db`) that maps every frame to its ground-truth box, drone-presence flag and adverse-condition tags.
- **A PyTorch dataloader now exists**: `src/thesis/antiuav/dataset.py` (`AntiUAVFrames`) joins the `frames_rgb` / `frames_thermal` index tables on `(sequence, frame_id)` and yields aligned RGB-T frame-pair samples (images, per-modality GT boxes, drone flag, condition one-hots). `scripts/antiuav/manual_dataloader.py` iterates batches of it as a manual smoke test (the shared `make_dataloader(...)` factory for new code is planned next).
- **Modality alignment was explored and ruled out**: the RGB and IR ground-truth boxes themselves disagree, so pixel-level alignment of the two streams is not feasible to rely on. Current direction is **unaligned fusion**; "disagreement uncertainty" cannot be separated from GT disagreement, so it is not very explorable.
- **Model side is in early stages**: YOLOv5/UNet loading via `torch.hub` (`models.py`) and a feature-extraction loop over the Anti-UAV frames (`antiuav/extract.py`) exist, plus a YOLOv5s checkpoint (`model_weights/edtc_yolov5s.pt`) and `notebooks/antiuav/predict_thermal_edtc.ipynb` with first thermal predictions from that checkpoint. There is no fusion model, training loop or evaluation yet.

## Repository layout

```
├── TODO.md                             # prioritized next steps (mirrored by the Obsidian todo board)
├── deprecated/                         # retired Anti-UAV plan docs (DATALOADER.md, OVERVIEW.md), kept as history
├── model_weights/                      # model checkpoints (untracked)
│   └── edtc_yolov5s.pt                 #   YOLOv5s DetectionModel weights (~16 MB)
├── data/Anti-UAV-RGBT/                 # dataset root (gitignored, ~30 GB, NOT in the repo)
│   ├── train/ val/ test/               # 160 / 67 / 91 sequences of visible.mp4/json + infrared.mp4/json
│   ├── label_new/                      # <split>.json: sequence -> adverse-condition tags
│   ├── processed/                      # cut-up frames: <split>/<seq>/{visible,infrared}/*.png
│   ├── index.db                        # SQLite index: tables [frames_rgb], [frames_thermal], [sequences]
│   ├── datasette-metadata.yml          # canned queries for the datasette UI
│   └── framecut.py                     # original dataset video->jpg helper (not used by the pipeline)
├── data/MMAUD/                         # dataset root, from Hugging Face (full import: scripts/mmaud/download.py). Too big for the repo drive: defaults to D:\MMAUD on the external disk (see "MMAUD")
├── experiments/ logs/                  # reserved for run outputs (gitignored)
├── notebooks/
│   └── antiuav/                        # Anti-UAV exploration (jupyter/marimo)
│       ├── check.ipynb                 # sanity check: show one RGB/IR frame + GT box per modality
│       ├── check_alignment.ipynb       # RGB/IR alignment: naive overlay, GT-center affine, train-only regression
│       ├── check_alignment_interactive.py   # marimo app: global transforms (reg/radial/fisheye/+wh), IoU & AP on test
│       ├── check_alignment_per_sequence.py  # marimo app: per-sequence fits with outlier handling (none/mad/ransac)
│       └── predict_thermal_edtc.ipynb  # first thermal predictions with edtc_yolov5s.pt
│   └── mmaud/                          # MMAUD exploration (jupyter/marimo)
│       ├── check.ipynb                 # display a tiny MMAUD sample from disk or Hugging Face
│       └── replay_rosbag.py            # marimo app: watch the selected sequence's bags in the Rerun viewer
├── scripts/
│   ├── serve_datasette.py              # generic: serve any dataset's index.db in datasette (defaults to Anti-UAV)
│   ├── antiuav/                        # Anti-UAV CLI runners
│       ├── preprocess.py               # CLI wrapper around the preprocessing pipeline
│       ├── sqlite_index.py             # CLI wrapper: build index.db from processed frames + labels
│       ├── manual_dataloader.py       # CLI: manual DataLoader smoke test over AntiUAVFrames (shared make_dataloader planned, TODO 7)
│       └── extract_features.py         # CLI wrapper: feature extraction over a split (AntiUAVFrames + model)
│   └── mmaud/                          # MMAUD CLI runners
│       ├── download.py                 # full dataset import from Hugging Face into MMAUD_DATA_DIR
│       ├── fetch_sequence.py           # CLI: fetch one sequence's small files into MMAUD_DATA_DIR (repo-local fallback)
│       ├── select_sequence.py          # CLI: set/show/clear the selected sequence + disk-ok/hf-only markers
│       ├── build_recording.py          # CLI: build a sequence's .rrd recording (tqdm-tracked, long-running)
│       └── disk_speed.py              # disk throughput measurement for the MMAUD import
└── src/thesis/
    ├── paths.py                        # repo path constants (DATA_DIR, OUTPUT_DIR, ANTI_UAV_DATA_DIR, ...)
    ├── config.py                       # Config dataclass: data + model (yolo/unet) settings
    ├── transforms.py                   # default image transform + YOLO NMS box post-processing (sample for custom transforms)
    ├── models.py                       # load_model(): yolov5 (ultralytics) / unet (brain-segmentation-pytorch) via torch.hub
    ├── utils/                          # sqlite helpers (db.py), generic DataFrameDataset base with views
    │                                   #   (dataset.py), git status helper (git.py), json helpers (json_io.py)
    ├── mmaud/                          # MMAUD data access (dataset-specific)
    │   ├── data.py                     #   mmaud_path/mmaud_url/mmaud_files: disk vs on-the-fly HF reads + selected sequence
│   └── replay.py                   #   rosbag replayer: bag_info / sequence_bags / record -> .rrd (Rerun)
    └── antiuav/                        # Anti-UAV RGB-T pipeline (dataset-specific)
        ├── preprocess.py               # Frame / Sequence / Preprocess: video -> cut-up frames (resumable)
        ├── index.py                    # build index.db from processed frames + raw labels + conditions
        ├── dataset.py                  # AntiUAVFrames: torch Dataset of aligned RGB-T frame pairs over index.db
        └── extract.py                  # feature-extraction loop over AntiUAVFrames (work in progress)
```

### Generic vs dataset-specific

- Generic, shared by all datasets: `src/thesis/paths.py`, `config.py`, `transforms.py`, `models.py`, `src/thesis/utils/`, the planned `src/thesis/dataloader.py` (`make_dataloader`) and `scripts/serve_datasette.py`.
- Dataset-specific, in per-dataset folders named after the dataset: `src/thesis/antiuav/`, `scripts/antiuav/`, `notebooks/antiuav/`, `data/Anti-UAV-RGBT/` (the retired plan docs live in `deprecated/`).
- A new dataset (next: MMAUD) gets its own `src/thesis/<dataset>/`, `scripts/<dataset>/`, `notebooks/<dataset>/` folders plus a dataset-root constant in `src/thesis/paths.py` (e.g. `MMAUD_DATA_DIR`); it reuses the generic modules above and follows the same pipeline shape (preprocess -> sqlite index -> torch Dataset over the index with views).

## Setup

Requires Python 3.13+ and [uv](https://docs.astral.sh/uv/) (`.python-version` pins 3.13):

```bash
uv sync        # creates .venv, installs the `thesis` package (editable, src layout) + dependencies
```

The distribution is named `ua-mm-fusion-uav-detection`, but the import package stays `thesis` (`src/thesis`) via `[tool.uv.build-backend] module-name = "thesis"` in `pyproject.toml`.

Runtime dependencies (what `src/thesis` actually imports): torch, torchvision, opencv-python, numpy, pandas, Pillow, tqdm.
The dev group adds the notebook/exploration tooling: jupyter, ipykernel, marimo, matplotlib, scikit-learn, distinctipy, huggingface-hub (MMAUD import), pyyaml, datasette + datasette-render-image-tags, and ruff (lint/format, line-length 100, configured in `pyproject.toml`).
`.vscode/settings.json` enables ruff format-on-save. Ruff is configured in `pyproject.toml` (line-length 100); `notebooks/` is excluded from `ruff check`/`ruff format` runs (the editor still formats notebooks on save).

## Quick reference

```bash
uv sync                                                            # setup
uv run python scripts/antiuav/preprocess.py --step 10       # videos -> frames (resumable)
uv run python scripts/antiuav/sqlite_index.py                      # frames + labels -> index.db
uv run python scripts/serve_datasette.py                          # browse the index at http://127.0.0.1:8001
uv run python scripts/antiuav/manual_dataloader.py --split val --batch-size 8 --max-batches 5
uv run python scripts/antiuav/manual_dataloader.py --split test --conditions FM --drone-only  # per-condition view
uv run python scripts/antiuav/extract_features.py                    # feature extraction over a split
uv run python scripts/mmaud/build_recording.py --sequence m30s2 --list  # topics/counts/duration per bag
uv run python scripts/mmaud/build_recording.py --sequence m30s2 --image-scale 0.25 --point-stride 100  # build .rrd
uv run marimo edit notebooks/mmaud/replay_rosbag.py                   # replayer UI: list + open existing .rrd
uv run marimo edit notebooks/antiuav/check_alignment_interactive.py  # marimo alignment app
uv run ruff check . && uv run ruff format --check .                # lint/format
```

## Dataset: Anti-UAV RGB-T

The dataset is **not included** in this repo (`/data` is gitignored). Place it at `data/Anti-UAV-RGBT/`:

- `<split>/<sequence>/` contains `visible.mp4` + `visible.json` and `infrared.mp4` + `infrared.json`.
  - Videos: 1000 frames @ 20 fps; RGB 1920x1080, IR 640x512.
  - Per-sequence JSON: `exist` (per-frame drone-presence flags) and `gt_rect` (per-frame `[x, y, w, h]` boxes).
- `label_new/<split>.json` maps each sequence to its adverse-condition tags. The 10 tags (one-hot encoded as columns in the index): `FM, LI, LR, OC, OV, SV, TC, TC-EASY, TC-MID, TC-HARD`.

Local copy: 318 sequences (train 160 / val 67 / test 91); after preprocessing with `--step 10`, 29,727 frames per modality.

### 1. Preprocess: video -> frames

```bash
uv run python scripts/antiuav/preprocess.py --step 10
```

Cuts every sequence into `processed/<split>/<seq>/<modality>/<seq>_<modality>_frame_XXXXXX.png`.
Resumable: sequence/modality pairs whose frames already exist are skipped. `--shift N` time-shifts the extracted windows by N frames (RGB and IR stay in sync because the shift is defined once per sequence).

### 2. Index into SQLite

```bash
uv run python scripts/antiuav/sqlite_index.py
```

Builds `data/Anti-UAV-RGBT/index.db` with three tables:

| table            | rows    | columns                                                                 |
|------------------|---------|-------------------------------------------------------------------------|
| `frames_rgb`     | 29,727  | path, sequence, split, frame_id, gt_x/y/w/h, drone_exists, 10 one-hot condition columns |
| `frames_thermal` | 29,727  | same as `frames_rgb`                                                     |
| `sequences`      | 318     | sequence, split, path, num_frames                                        |

### 3. Browse in datasette

```bash
uv run python scripts/serve_datasette.py
# then open http://127.0.0.1:8001
```

Serves `index.db` (immutable) with the dataset folder mounted at `/dataset/...`, so frame thumbnails render inline via datasette-render-image-tags. Canned queries live in `data/Anti-UAV-RGBT/datasette-metadata.yml` and can be extended per run with `--query NAME SQL`.

### 4. DataLoader over the index (PyTorch)

```bash
uv run python scripts/antiuav/manual_dataloader.py --split val --batch-size 8 --max-batches 5
```

The script builds the `DataLoader` by hand (manual smoke test) and stays as is; a shared `make_dataloader(...)` factory in `src/thesis/dataloader.py` is the next step and should be used in all new code.

`AntiUAVFrames` (`src/thesis/antiuav/dataset.py`) joins `frames_rgb` and `frames_thermal` on `(sequence, frame_id)` (both modalities are cut up with the same parameters, so they align 1:1) and returns one dict sample per RGB-T pair:

| key            | content                                                              |
|----------------|----------------------------------------------------------------------|
| `rgb`          | transformed RGB image tensor (default: 3x224x224)                   |
| `thermal`      | transformed thermal tensor (RGB by default, or 1-channel grayscale via `thermal_channels=1`) |
| `box_rgb`      | `[4]` float32 GT box (x, y, w, h) in RGB pixel coordinates           |
| `box_thermal`  | `[4]` float32 GT box in thermal pixel coordinates (640x512 space)    |
| `drone_exists` | scalar long                                                          |
| `conditions`   | `[10]` float32 one-hot over `condition_columns`                      |
| `sequence`, `frame_id`, `rgb_path`, `thermal_path` | metadata (strings survive the default collate as lists) |

Options: `split`, `dataset_root`, `db_name`, `transform`/`thermal_transform`, `thermal_channels`, `drone_only`, `condition_columns`, `frac` + `seed` (subsampling). The full index slice stays available as `dataset.df`.

#### Views and transforms

`AntiUAVFrames` subclasses the generic `DataFrameDataset` (`src/thesis/utils/dataset.py`), which provides chainable sub-dataset views over the same df without re-reading `index.db`:

```python
fm = ds.view(conditions=["FM"], how="any", drone_only=True)  # one adverse condition, drones only
both = ds.view(conditions=["LI", "FM"], how="all")  # sequences tagged with both
clean = ds.view(conditions=["neutral"])  # no tags at all (in-distribution; virtual tag NEUTRAL)
ood = ds.view(sequences=["01739", "01740"])  # hand-picked sequences
small = ds.view(frac=0.1, seed=7)  # subsample
train_v = fm.with_transform(train_transform)  # swap transforms on a copy
```

`view(...)` narrows, never widens: a view of a view only shrinks further. Build a fresh `AntiUAVFrames` to widen. `conditions` + `how="any"|"all"` keeps frames whose sequence carries any/all of the given tags; the virtual tag `"neutral"` (`NEUTRAL` in `antiuav/dataset.py`) selects frames whose sequence has no tags at all (none of the condition columns = 1) and combines with real tags like any other condition; `sequences=[...]` restricts to the listed sequences; plus `drone_only` and `frac` + `seed`. `with_transform(transform, thermal_transform=None)` returns a copy that shares the df, so a train view can use augmentation while an eval view of the same frames uses the plain resize. CLI equivalents on `scripts/antiuav/manual_dataloader.py`: `--conditions FM LI --condition-how any|all --sequences ... --drone-only --frac --seed` (e.g. `--conditions neutral` for the in-distribution view).

### 5. Notebooks

- `antiuav/check.ipynb` - quick data sanity check (Jupyter).
- `antiuav/check_alignment_interactive.py` / `antiuav/check_alignment_per_sequence.py` - marimo apps for the RGB/IR alignment analysis:

  ```bash
  uv run marimo edit notebooks/antiuav/check_alignment_interactive.py
  ```

- `antiuav/predict_thermal_edtc.ipynb` - first thermal-frame predictions with `model_weights/edtc_yolov5s.pt`.

## Dataset: MMAUD (next)

MMAUD is the active dataset (Anti-UAV is paused, see "Current status"). The raw data is
not in the repo (`/data` is gitignored). `notebooks/mmaud/check.ipynb` shows a
tiny time-aligned slice (stereo image, both LiDARs, radar, Leica ground truth) and a
separate audio clip. It checks `MMAUD_DATA_DIR` first (defaults to `D:\MMAUD`, falling
back to `data/MMAUD/`). Missing sample files go into the
[Hugging Face](https://huggingface.co/datasets/Yuan-Shenghai/MMAUD) cache; missing
audio is streamed as a prefix.
Import the full dataset (all 83k+ files, all sequences and modalities) with
`uv run python scripts/mmaud/download.py`). From there it
follows the same pipeline shape as Anti-UAV (sqlite index -> torch Dataset over the
index with views), in `src/thesis/mmaud/`, `scripts/mmaud/` and `notebooks/mmaud/`.
Exploration comes first (`notebooks/mmaud/`): visualise all modalities
and the ground truth and check the creators' preprocessing and augmentation notes
 before building the index.

See [MMAUD challenge split downloads](docs/mmaud-splits.md) for the upstream
train, validation and test links, separate from the raw recordings.

### Rosbag replayer (Rerun)

`scripts/mmaud/build_recording.py` builds a sequence's bags (sensor + ground truth) into
`MMAUD_DATA_DIR/replay/<sequence>.rrd` when the external disk is connected (recordings are
multi-GB, so they stay off the repo drive), else `outputs/mmaud/<sequence>.rrd`. The
viewer is NOT spawned by default; `--spawn` opens it after the build. The default
sequence is the saved selection, `--sequence ALL` ignores it. A full-sequence build
without the external disk fails instead of writing multi-GB files onto the repo drive. Recordings are built ahead
of time and expected at `MMAUD_DATA_DIR/replay/<sequence>.rrd` (or `outputs/mmaud/` without
the external disk); the marimo UI lists those existing files and opens them. Only bags complete on disk
under `MMAUD_DATA_DIR` are read (`bag_status == "ok"`); split/missing bags are skipped with
a message. Options: `--list` (topics/counts/duration, no viewer), `--topics`, `--start` /
`--duration` (seconds), `--max-msgs`, `--point-stride`, `--image-scale`, `--image-jpeg` /
`--no-image-jpeg`, `--jpeg-quality`, `--output`, `--profile`, `--jpeg-workers`,
`--prefetch-workers`, `--prefetch-ahead`, `--normal-priority` (opt out of below-normal
priority). Builds run at below-normal process priority by default
(Task Manager shows "Below normal") and only pre-decompress the chunks inside the
`--start`/`--duration` window, so short windows are quick even on the 12-55 GB bags.
Measured build numbers (m30s2, this laptop): docs/benchmarks.md. Scheduled chunks are
patched with a wait-for-future decompressor, so no chunk is ever decompressed twice. The prefetcher counts every held chunk (pending +
patched) against `--prefetch-ahead`, reads compressed bytes in its worker threads, and
the main thread flushes the recording every ~256 MB of logged bytes; livox CustomMsg
packets are parsed as raw numpy records and JPEG encoding runs on `--jpeg-workers`
threads, so the main thread only waits on messages and logs. `--profile` prints a
per-stage timing table, peak RSS and per-topic message counts at the end. `/audio*`
topics are excluded by default (the same PCM ships as `V2_V3/audio/<seq>/*.wav`, which
are attached to the recording as playable `rr.AssetAudio` instead, `--no-wav` to skip);
when selected via `--topics /audio...`, PCM is streamed to a WAV next to the .rrd per
message instead of buffered in RAM. Raw Image messages are logged as JPEG by default
(`--no-image-jpeg` for lossless). Topic mapping: Image/CompressedImage ->
`rr.EncodedImage` (JPEG) or `rr.Image`, PointCloud2/PointCloud ->
`rr.Points3D` (strided, intensity-colored), PoseStamped -> `rr.Transform3D` + position
track, TFMessage -> `rr.Transform3D`; bag audio (when selected via `--topics /audio...`)
is written as a WAV next to the .rrd. `bag_info()` results are cached as JSON under
`MMAUD_DATA_DIR/replay/.cache/` (keyed by path, size, mtime) so repeated `--list` calls
do not re-parse the bag index. A full-sequence build without the external disk fails
instead of writing multi-GB files onto the repo drive (pass `--output` on D:).
The marimo UI (`notebooks/mmaud/replay_rosbag.py`) lists the existing `.rrd` files at the
expected location, shows each recording's size against the viewer memory limit (75% of
RAM) and opens the selected one with `rerun --memory-limit`; building is done by the
script above. Use `scripts/mmaud/extract_sequence.py --sequence SEQ` to generate the
training and inspection data under `<MMAUD_DATA_DIR>/derived/<seq>/`: JPEG frames,
Parquet tables, and one WAV per audio topic. MP3 bag audio requires `ffmpeg` on `PATH`.
In `audio.parquet`, `wav` is relative to the sequence folder, `ts_ns` is the packet's
bag timestamp, and `sample_offset` and `sample_count` are measured in WAV sample frames,
not individual channel samples. Bag timestamps describe packet arrival, not exact
microphone capture time. Rerun plays consecutive WAV samples without filling packet gaps
with silence. Use `scripts/mmaud/build_derived_recording.py` with `--sequence SEQ --overview`
to inspect the derived files; `.rrd` files are not training inputs.

### Train the audio specialists locally

From the repo root, with the frozen MMAUD `index.db` and its derived WAVs under
`MMAUD_DATA_DIR`, run:

```shell
uv run python scripts/mmaud/train_audio.py --model av-dtec --epochs 1
uv run python scripts/mmaud/train_audio.py --model av-fdti --epochs 1
```

Both use the frozen train and validation clips, AdamW, and coordinate-wise L1
loss. The test split is not loaded. CPU is the default; use `--device cuda`
inside a GPU allocation or on a CUDA-enabled machine. Add `--progress` for
training and validation batch bars; without it, only epoch summaries print.

Use the same CLI settings to compare models. Each run gets a new directory under
`experiments/mmaud/audio/` (or a new path supplied with `--run-dir`), with:

- `config.json`: resolved settings and dataset provenance, including the clip
  manifest hash.
- `metrics.jsonl`: one record per epoch with train and validation coordinate MAE,
  mean 3D error, and per-axis MAE and signed bias (`prediction - target`), all in meters.
- `best.pt`: model weights from the epoch with the lowest validation mean 3D error.

For a matched online versus centered comparison, use the two included configs.
They run AV-DTEC for 10 epochs and differ only in `window_mode`:

```shell
uv run python scripts/mmaud/train_audio.py --config configs/mmaud/audio-online.json --progress
uv run python scripts/mmaud/train_audio.py --config configs/mmaud/audio-centered.json --progress
```

You can also pass a preset's filename alone if no local file has that name.

Online windows use the previous 48,000 frames. Centered windows use 24,000
frames on each side of the shared packet endpoint at or before the Leica label.
This is a bag-time approximation and uses future audio, so it is offline only.
With `matched_windows` enabled, both modes use only anchors valid in both
modes, with no audio crossing a clip boundary. The per-split anchor hashes in
`config.json` should match between runs.

The optional dataset keys `data_root`, `index_path`, and `clip_manifest` select
the derived data, SQLite index, and frozen split file. Relative paths in JSON
are relative to that file. Set `build_if_missing` to `true` to build a missing
index from existing derived V1 files and the selected manifest (or the default
V1 manifest). Existing indexes are never overwritten, and data is not downloaded
or extracted by the trainer.

To browse saved runs and plot their metrics by epoch:

```shell
uv run marimo run notebooks/mmaud/audio_experiments.py
```

Load the clip preview to compare `best.pt` predictions with Leica ground truth
for one training and one validation clip side by side. Track colors show time
since each clip's first anchor. The preview uses the saved window and split settings.

### Author clip assignments

```shell
uv run marimo run notebooks/mmaud/clip_authoring.py
```

Create a draft from local derived recordings using **V1**, **V2/V3**, **ALL**,
or a custom recording selection. You can also open the built-in reviewed
assignment or a previously exported JSON file. The notebook shows split coverage,
track statistics, and 3D Leica tracks by recording. Downloading a draft does not
change the current training split or rebuild its SQLite index. The index builder
still indexes V1 only.

Short clips are the default. Choose **Sections** to set the number of train,
validation, and test sections per recording. These counts apply even to short
recordings; choose `1/1/1` explicitly if you want that layout.
Choose **Sectioned short clips** to apply those counts first, then cut each kept
section into clips up to the configured length. Each clip inherits its section's
split. The **All recordings** 3D view overlays the saved relative Leica
coordinates without registering them to a common frame.

### Data access: disk vs on-the-fly Hugging Face

All MMAUD code reads files through `src/thesis/mmaud/data.py`, never by hand-rolling
`MMAUD_DATA_DIR` joins or `hf_hub_download` calls:

- `mmaud_path(relative)` returns the file under `MMAUD_DATA_DIR` when present there,
  else fetches just that file from Hugging Face into the HF cache. Either way the
  caller gets a plain `Path` to open with any library, exactly as when reading from
  disk; nothing is written into the repo.
- `mmaud_url(relative)` gives the remote URL for streaming / HTTP range reads of huge
  files (audio WAVs, rosbags) without a full download.
- `mmaud_files(pattern)` lists dataset-relative files, from disk when found there,
  else from the HF repo listing.

The full dataset is expected at `MMAUD_DATA_DIR` (default `D:\MMAUD` on the external
disk, `MMAUD_DATA_DIR` env var override, repo-local `data/MMAUD` as fallback); no full
snapshot is required, since missing files are fetched on the fly from
`Yuan-Shenghai/MMAUD`.

Selected sequence: `uv run python scripts/mmaud/select_sequence.py --set Avata` saves
the active sequence to `selected_sequence.json` under `MMAUD_DATA_DIR` (read back via
`thesis.paths.join` like any other dataset file; `get_sequence()` in
`src/thesis/mmaud/data.py`). `mmaud_files()` and downstream runners (e.g. the rosbag
replayer) apply it and only show that sequence instead of all
sequences; no selection (or `sequence=ALL`) means all sequences. Tests of scripts and
notebooks must pass in both data-access modes: with `MMAUD_DATA_DIR` populated on disk,
and with files fetched on the fly from Hugging Face (tiny fixture files or a mocked
`huggingface_hub`, so tests stay fast and do not need the full dataset).

When the external disk is absent (`MMAUD_DATA_DIR` falls back to repo-local
`data/MMAUD`), `disk_sequences()` (sequences whose sensor bag is complete on disk - what
the replayer UI offers) is empty; `select_sequence.py --list` then says so loudly and
points to `uv run python scripts/mmaud/fetch_sequence.py --sequence Avata`, which
downloads just one sequence's small files (ground-truth bag, audio WAVs, a capped
time-prefix of the per-frame files) into the repo-local root. The 12-55 GB sensor bags
stay disk-only (`--include-rosbag` opts in, loudly); `bag_status()` reports
ok/split/missing per bag (split bags like `m3e` need the dataset's `reassemble_bag.py`
once on `D:\MMAUD`).

## Configuration

The `Config` dataclass in `src/thesis/config.py` holds run settings: data dir/split/frac/seed/batch size and the model (`yolov5s` with pretrained weights, or `unet`), constructed from kwargs. The dataloader path does not use `Config`: it takes its kwargs directly on `AntiUAVFrames`.

## Notes / known quirks

- The template's toy-dataset code was removed/rewired: `src/thesis/data.py` (targeted a nonexistent `data/boxes` index) is deleted; `src/thesis/antiuav/extract.py` now runs over `AntiUAVFrames`. The Anti-UAV data flow is `antiuav/preprocess.py` -> `antiuav/index.py` -> `index.db` -> `antiuav/dataset.py`.
- `experiments/` and `logs/` are reserved for run outputs and are gitignored.
- No console script is installed: run the CLIs directly, e.g. `uv run python scripts/antiuav/manual_dataloader.py --split val`. (Distribution name: `ua-mm-fusion-uav-detection`; import package: `thesis`.)
- `data/`, `outputs/`, `model_weights/`, `experiments/`, `logs/`, `.venv/`, `uv.lock` and caches are gitignored; only code, docs and notebooks are tracked.
- Line endings are pinned in `.gitattributes` (git: LF in the repo, CRLF in the working tree) and `.editorconfig` (editor: same, LF for `*.ipynb`). Tools that rewrite whole files (e.g. `uv add`, `sed -i`) emit LF; git converts back to CRLF on the next checkout, so don't "fix" a file to CRLF by hand.

## Branches

- `Data-exploration`: MMAUD derived-data inspection. Extraction supports JPEG,
  Parquet and WAV, and the derived files are being built on the external drive.
- `main`: default integration branch.
- `alignment-exploration`: earlier Anti-UAV alignment analysis.

## License

MIT, see [LICENSE](LICENSE).
