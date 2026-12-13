# TODO

Plans live here (and on the mirrored Obsidian todo board) only. Other files/notes should not reference todos and do not duplicate the plan to avoid confusion.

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

1. **Import infra for MMAUD through Hugging Face** (done): `huggingface_hub` is a main
   dependency and `scripts/mmaud/download.py` snapshots `Yuan-Shenghai/MMAUD` into
   `MMAUD_DATA_DIR` (defaults to `D:\MMAUD` on the external disk, repo-local
   `data/MMAUD` as fallback).
2. **Rosbag replayer with sequence selector (UI)** (in progress, recorders too slow):
   `src/thesis/mmaud/replay.py` + `scripts/mmaud/build_recording.py` (long-running
   build, tqdm) + `notebooks/mmaud/replay_rosbag.py` (marimo: list + open existing
   .rrd), tests in `tests/test_mmaud_replay.py`. Original plan: watch the selected
   sequence with all data streams before anything is indexed. Shape: marimo app
   `notebooks/mmaud/replay_rosbag.py` (sequence dropdown + options + "open in Rerun"
   button; the rerun viewer provides play/pause/next/prev-frame on its timeline, so
   no hand-rolled playback controls), thin headless CLI
   `scripts/mmaud/build_recording.py`, all logic in `src/thesis/mmaud/replay.py`;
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
   - Tests: tiny fixture `.bag` written with rosbags `Writer` into a temp
     `MMAUD_DATA_DIR` + mocked `huggingface_hub` for the fallback mode; cover
     `bag_status`/`disk_sequences`, sequence filtering, `--list`, and a `--max-msgs 5`
     smoke recording to `.rrd`.
3. **Sqlite database for MMAUD** (like Anti-UAV: `src/thesis/antiuav/preprocess.py` ->
   `src/thesis/antiuav/index.py` -> `scripts/antiuav/sqlite_index.py`): the matching
   `src/thesis/mmaud/` modules and a `scripts/mmaud/sqlite_index.py` runner, with the
   index db under the MMAUD data root.
4. **Torch dataset for MMAUD**: `src/thesis/mmaud/dataset.py` over the sqlite index,
   same shape as `src/thesis/antiuav/dataset.py` (dict samples, views).
5. **Torch dataloader for MMAUD**: a `scripts/mmaud/` runner on the shared
   `make_dataloader(...)` factory (this item, below).

## Data analysis

6. **Analyse MMAUD data**: notebooks in `notebooks/mmaud/` to visualise all
   modalities and the ground truth; look at the preprocessing steps the creators
   mention and at potential augmentation.
   - Calibration / cleaning / preparation check: decide whether MMAUD needs more
     calibration (official camera YAMLs and reports in `calibration/`, plus
     `V2_V3/ground_truth/calibration.bag`), cleaning or preparation beyond the
     creators' own preprocessing steps before indexing. Time sync, noise, axis
     calibration.
   - Split check: which clips belong to the same recording, whether train/val/test
     overlap in recording, row counts (GT/test files vs sequences), and the
     "official" split (UG2+ clips likely share source recordings; test GT possibly
     released, GitHub issue ntu-aris/MMAUD #64). The split decision lives here.

## Modeling (MMAUD experts + fusion)

Pipeline order per the 10 Dec meeting with Arun: prior art and reference code first,
then uncertainty heads, then one unaugmented expert per modality (RGB first) and its
baseline error analysis, then augmentation (picked by that error analysis), per-expert
evaluation, ablations, fusion and the baseline comparison.

7. **Prior renditions and reference implementations**: determine how previous
   renditions trained on MMAUD and related multimodal UAV-detection data (papers,
   example GitHub pages; splits etc., split by sequence, adverse conditions already
   for the ablation study); copy the working implementations and find pretrained
   weights to start from (`model_weights/`).
8. **Uncertainty on the detection heads**: add uncertainty estimates to the
   detection heads, per-modality and fused (Gaussian for localization, Suttorp-style
   for classification; DBF-style usage like Suttorp, weighted averaging for
   localization if nothing better; calibration judges it).
9. **Expert: stereo RGB** (unaugmented baseline first, YOLO-based) - train the
   stereo RGB expert.
10. **Expert: audio** - train the audio expert (four WAV channels per sequence;
    CNN with a temporal component, probably on a spectrogram).
11. **Expert: lidar** - figure out the lidar expert (both LiDARs; radar as a
    possible additional expert; data seems to already be point clouds, non-DL noise
    filtering looks promising).
12. **Per-expert test results**: evaluate each expert on the test split and record
    results in `experiments/` (final deliverable is a score table, one column early
    is safer given the time).

## After the first experiments

13. **Augmentation setup per modality**: design the augmentation pipeline for the
    modalities (stereo RGB, audio, lidar, radar) on top of the MMAUD dataset views
    (RGB/audio seem doable, live audio noise; lidar: drop points or shift apparent
    distance). Comes after the unaugmented baselines and their error analysis, which
    picks the augmentations; ablations then compare augmentation in/out of training
    and the effect on uncertainty. Adverse conditions are part of this.
14. **Repo clean-up** (grouped, was Later items 18-22):
    - Config decision: `config/default.json` vs the `Config` dataclass
      (`src/thesis/config.py`) are not wired together (nothing loads the json;
      `data_name` default disagrees: dataclass `"boxes"` vs json `"visible"`).
      Decide: add `Config.from_json(config_path)` and use the json as the default
      run config, or drop `config/default.json` and construct `Config` from kwargs
      only. Decide before wiring more CLIs to `Config`.
    - Suggested `src/thesis/utils/` additions: `boxes.py` (box format conversions
      xywh <-> xyxy, centers; currently re-implemented in `transforms.py` and the
      alignment notebooks), `plotting.py` (RGB/IR overlay + GT/prediction box
      drawing, duplicated across `notebooks/antiuav/check.ipynb`,
      `check_alignment.ipynb`, `predict_thermal_edtc.ipynb`), `logging.py` (run
      logging into `logs/`; the repo currently uses `print` only).
    - Use `experiments/` and `logs/` for run outputs (not gitignored: an accidental
      commit would track them; revisit upon starting logs and experiments).
      `src/thesis/utils/git.py` (`check_git_status`) is there to tag runs with
      the commit hash ("dirty-" prefix on uncommitted changes).
    - Remove or actually use the dead helpers in `src/thesis/antiuav/preprocess.py`:
      `Sequence.window()` and `Frame.resize()` (the time-shift idea now lives in `--shift`).
    - Tests run in both data-access modes (follows from the data access rule in
      README / `src/thesis/paths.py`): every script and notebook test must pass with
      `MMAUD_DATA_DIR` populated on disk and with the on-the-fly Hugging Face fallback
      (tiny fixture files or a mocked `huggingface_hub`, so no full dataset is needed).
15. **Ablation training and testing setup**: ablation runs (modality subsets,
    uncertainty on/off, augmentation in/out) with the same train/test protocol as the
    experts; includes the normal per-expert setup.
16. **Fusion**: implement the multimodal decision-level fusion and get the results for it.
17. **Feature-fusion baseline**: reproduce the feature-fusion baseline as the
    comparison for the fusion results (preferably multiple baselines, highest
    priority is the feature-fusion one).
