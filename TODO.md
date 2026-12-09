# TODO

Prioritized.

## MMAUD

Anti-UAV is paused for now; MMAUD is the current pivot. Same pipeline shape as
Anti-UAV, in dataset-specific folders: `src/thesis/mmaud/`, `scripts/mmaud/`,
`notebooks/mmaud/`, plus a `MMAUD_DATA_DIR` constant in `src/thesis/paths.py`.

Data-access helper (done): `src/thesis/mmaud/data.py` - `mmaud_path` / `mmaud_url` /
`mmaud_files` smooth disk vs on-the-fly HF reads, and `set_sequence` / `get_sequence`
persist the selected sequence to `selected_sequence.json` under `MMAUD_DATA_DIR`
(set via `scripts/mmaud/select_sequence.py`). All upcoming mmaud scripts use these;
downstream tasks show only the selected sequence instead of all sequences. Also there:
`mmaud_bags` / `bag_status` / `disk_sequences` (bag completeness on disk) and
`fetch_sequence` (`scripts/mmaud/fetch_sequence.py`) which pulls one sequence's small
files (GT bag, audio, capped frame prefix) into `MMAUD_DATA_DIR` - the loud fallback
when `D:\MMAUD` is absent and the repo-local root is empty; sensor bags stay disk-only.

1. **Import infra for MMAUD through Hugging Face**: add `huggingface_hub` to the
   dependencies and a `scripts/mmaud/download.py` runner that pulls the dataset into
   `MMAUD_DATA_DIR`. Done: `huggingface-hub` is a main dependency and
   `scripts/mmaud/download.py` snapshots `Yuan-Shenghai/MMAUD` into `MMAUD_DATA_DIR`
   (defaults to `D:\MMAUD` on the external disk, repo-local `data/MMAUD` as fallback).
2. **Rosbag replayer with sequence selector (UI)**: watch the selected sequence with all
   data streams before anything is indexed. Shape: marimo app `notebooks/mmaud/replay_rosbag.py`
   (sequence dropdown + options + "open in Rerun" button; the rerun viewer provides
   play/pause/next/prev-frame on its timeline, so no hand-rolled playback controls), thin
   headless CLI `scripts/mmaud/replay_rosbag.py`, all logic in `src/thesis/mmaud/replay.py`;
   libs `rosbags` + `rerun-sdk` as dev deps. Plan:
   - Bags are local-first: all sensor bags are byte-complete on `D:\MMAUD` except `m3e`,
     which is split into parts - reassemble once up front with the dataset's own
     `D:\MMAUD\reassemble_bag.py <manifest>` (SHA-256 verified; the stray
     `V1/rosbag/Avata.bag.part` is not in the HF repo, delete it). The on-the-fly HF
     fallback in `mmaud_path` is for small files only, never for 12-55 GB bags.
   - `src/thesis/mmaud/data.py` additions: `bag_status(rel)` -> ok/split/missing (parts
     manifest present, assembled bag absent, or size mismatch vs HF metadata) so the
     replayer skips incomplete bags with a clear message; `disk_sequences()` - sequences
     whose bags are all complete on disk, which is what the marimo dropdown offers (HF-only
     sequences are not selectable in the UI, pulling a 20 GB bag there would stall it);
     `mmaud_bags(sequence, kind)` convenience listing of `*/rosbag/*.bag*` /
     `*/ground_truth/*.bag*`; an escape hatch
     (e.g. `sequence=ALL`) to ignore the saved selection for an `--all` run; a loud warning
     when `mmaud_path` falls back to HF for a large file.
   - UI/CLI options: sequence (default: saved selection via `get_sequence()` when it is
     disk-available), `--list` (topics/msgcounts/duration per bag, no viewer), topic
     multi-select, `--start`/`--duration` time window, `--max-msgs`, `--point-stride`,
     `--image-scale`, output `.rrd` path, then log the bag to rerun and `rr.spawn()` the
     viewer. The CLI mirrors the same options headless. Topic -> rerun mapping:
     Image/CompressedImage -> `rr.Image`, PointCloud2 -> `rr.Points3D` (decimated),
     PoseStamped (Leica GT) -> track, TFMessage -> `rr.Transform3D`, audio -> `rr.Audio`;
     times from bag header stamps.
   - Tests (item 22): tiny fixture `.bag` written with rosbags `Writer` into a temp
     `MMAUD_DATA_DIR` + mocked `huggingface_hub` for the fallback mode; cover
     `bag_status`/`disk_sequences`, sequence filtering, `--list`, and a `--max-msgs 5`
     smoke recording to `.rrd`.
3. **Sqlite database for MMAUD** (like Anti-UAV: `src/thesis/antiuav/preprocess.py` ->
   `src/thesis/antiuav/index.py` -> `scripts/antiuav/sqlite_index.py`): the matching
   `src/thesis/mmaud/` modules and a `scripts/mmaud/sqlite_index.py` runner, with the
   index db under the MMAUD data root.
4. **Analyse MMAUD data**: notebooks in `notebooks/mmaud/` to visualise all
   modalities and the ground truth; look at the preprocessing steps the creators
   mention and at potential augmentation.
   - Calibration / cleaning / preparation check: decide whether MMAUD needs more
     calibration (official camera YAMLs and reports in `calibration/`, plus
     `V2_V3/ground_truth/calibration.bag`), cleaning or preparation beyond the
     creators' own preprocessing steps before indexing.
5. **Torch dataset for MMAUD**: `src/thesis/mmaud/dataset.py` over the sqlite index,
   same shape as `src/thesis/antiuav/dataset.py` (dict samples, views).
6. **Torch dataloader for MMAUD**: a `scripts/mmaud/` runner on the shared
   `make_dataloader(...)` factory (item 7).

## Next

7. **Shared `make_dataloader(...)`** in its own module (e.g. `src/thesis/dataloader.py`):
   one factory (batch_size, shuffle, num_workers, pin_memory on cuda; dict samples
   already work with the default collate). Use it in all new code; do not retrofit
   existing scripts (`scripts/antiuav/manual_dataloader.py`, `src/thesis/antiuav/extract.py`
   keep their hand-rolled `DataLoader(...)` calls).

## Modeling (MMAUD experts + fusion)

The multimodal model plan, in pipeline order: prior art and reference code first,
then augmentation and the uncertainty heads, then one expert per modality, then
per-expert evaluation, ablations, fusion and the baseline comparison.

8. **Prior renditions and reference implementations**: determine how previous
   renditions trained on MMAUD and related multimodal UAV-detection data (papers,
   example GitHub pages); copy the working implementations and find pretrained
   weights to start from (`model_weights/`).
9. **Augmentation setup per modality**: design the augmentation pipeline for the
   modalities (stereo RGB, audio, lidar, radar) on top of the MMAUD dataset views.
10. **Uncertainty on the detection heads**: add uncertainty estimates to the
   detection heads (per-modality and fused).
11. **Expert: stereo RGB** - train the stereo RGB expert.
12. **Expert: audio** - train the audio expert (four WAV channels per sequence).
13. **Expert: lidar** - figure out the lidar expert (both LiDARs; radar as a
    possible additional expert).
14. **Per-expert test results**: evaluate each expert on the test split and record
    results in `experiments/`.
15. **Ablation training and testing setup**: ablation runs (modality subsets,
    uncertainty on/off) with the same train/test protocol as the experts.
16. **Fusion**: implement the multimodal fusion and get the results for it.
17. **Feature-fusion baseline**: reproduce the feature-fusion baseline as the
    comparison for the fusion results.

## Later

18. **Config decision**: `config/default.json` vs the `Config` dataclass (`src/thesis/config.py`)
   are not wired together (nothing loads the json; `data_name` default disagrees:
   dataclass `"boxes"` vs json `"visible"`). Decide: add `Config.from_json(config_path)`
   and use the json as the default run config, or drop `config/default.json` and
   construct `Config` from kwargs only. Decide before wiring more CLIs to `Config`.

19. Suggested `src/thesis/utils/` additions
   - `boxes.py`: box format conversions (xywh <-> xyxy, box centers), currently
     re-implemented in `transforms.py` and the alignment notebooks.
   - `plotting.py`: RGB/IR overlay + GT/prediction box drawing, duplicated across
     `notebooks/antiuav/check.ipynb`, `notebooks/antiuav/check_alignment.ipynb`,
     `notebooks/antiuav/predict_thermal_edtc.ipynb`.
   - `logging.py`: run logging into `logs/` (the repo currently uses `print` only).

20. Use `experiments/` and `logs/` for run outputs (not gitignored: an accidental
   commit would track them; revisit upon starting logs and experiments).
   `src/thesis/utils/git.py` (`check_git_status`) is there to tag runs with
   the commit hash ("dirty-" prefix on uncommitted changes).

21. Remove or actually use the dead helpers in `src/thesis/antiuav/preprocess.py`:
   `Sequence.window()` and `Frame.resize()` (the time-shift idea now lives in `--shift`).

22. **Tests run in both data-access modes** (follows from the data access rule in
   README / `src/thesis/paths.py`): every script and notebook test must pass with
   `MMAUD_DATA_DIR` populated on disk and with the on-the-fly Hugging Face fallback
   (tiny fixture files or a mocked `huggingface_hub`, so no full dataset is needed).
