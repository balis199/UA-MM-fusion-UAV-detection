# TODO

Plans live here (and on the mirrored Obsidian todo board) only. Other files/notes should not reference todos and do not duplicate the plan to avoid confusion.

## MMAUD

Current priority, in order: design the evaluation splits, create the SQLite
database, build the PyTorch dataloader for RGB and audio, then train the first
RGB and audio prototypes on V1.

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
2. **Rosbag replayer with sequence selector (UI)** (done for exploration):
   `scripts/mmaud/build_recording.py` builds `.rrd` files from complete local bags,
   and `notebooks/mmaud/replay_rosbag.py` lists and opens existing recordings.
   `scripts/mmaud/extract_sequence.py` writes JPEG and Parquet for Python analysis.
   See `docs/benchmarks.md` for build times. Further replay optimization no longer
   blocks the MMAUD pipeline.
3. **Sqlite database for MMAUD** (like Anti-UAV: `src/thesis/antiuav/preprocess.py` ->
   `src/thesis/antiuav/index.py` -> `scripts/antiuav/sqlite_index.py`): the matching
   `src/thesis/mmaud/` modules and a `scripts/mmaud/sqlite_index.py` runner, with the
   index db under the MMAUD data root. Inspect one completed V1 derived sequence
   before building the index.
   - Use each valid Leica label time as the anchor for the labeled fusion
     dataset. Store file and slice references: latest available camera frame,
     an audio window ending at the anchor, and the latest LiDAR/radar scan
     versus a short history as an ablation. Record time offsets and mark stale
     or missing inputs. See [prior alignment methods](docs/mmaud-alignment.md).
4. **Torch dataset for MMAUD**: `src/thesis/mmaud/dataset.py` over the sqlite index,
   same shape as `src/thesis/antiuav/dataset.py` (dict samples, views).
5. **Torch dataloader for MMAUD**: a `scripts/mmaud/` runner on the shared
   `make_dataloader(...)` factory (this item, below).

## Data analysis

6. **Analyse MMAUD data**: notebooks in `notebooks/mmaud/` to visualise all
   modalities and the ground truth; look at the preprocessing steps the creators
   mention and at potential augmentation.
   - Compare bag and message-header timestamps where both exist, and check
     when each sensor observation would be available before indexing. If using
     camera frames as anchors, interpolate only within valid ground-truth
     intervals and leave gaps unlabeled.
   - Spatial alignment (deferred until after the first V1 baseline):
     - **Leica to Mid360:** Pick a V1 segment with clean returns, favorable range,
       and changes in flight direction. Recover a track from the derived clouds
       with background filtering and clustering, without using Leica to select
       returns. Fit a rigid transform to the time-matched trajectories and validate
       it on a separate segment.
     - **Mid360 to left camera:** Check whether the fisheye calibration bag contains
       overlapping Mid360 and camera data. Initialize from CAD and sensor axis
       conventions, then refine on static geometry at several depths with
       [Koide's calibration tool](https://github.com/koide3/direct_visual_lidar_calibration)
       and the released omni + radtan camera model (see [MMAUD #54](https://github.com/ntu-aris/MMAUD/issues/54#issuecomment-4301338275)).
       Check the projection on a separate static scene before composing the transforms.
     - **Later releases:** Check `V2_V3/ground_truth/calibration.bag` and verify
       which recordings can share a transform.
   - Split check: which clips belong to the same recording, whether train/val/test
     overlap in recording, row counts (GT/test files vs sequences), and the
     "official" split (UG2+ clips likely share source recordings; test GT possibly
     released, GitHub issue ntu-aris/MMAUD #64). The split decision lives here.

## Modeling (MMAUD experts + fusion)

Pipeline order per the 10 Dec meeting with Arun: prior art and reference code first,
then unaugmented per-modality baselines starting with RGB. Get the first RGB score
and analyze its errors before adding uncertainty heads. Use each plain baseline's
errors to guide its uncertainty and augmentation experiments. Evaluate the experts,
run ablations and fusion, and compare against a feature-fusion baseline.

7. **Prior renditions and reference implementations**: determine how previous
   renditions trained on MMAUD and related multimodal UAV-detection data (papers,
   example GitHub pages; splits etc., split by sequence, adverse conditions already
   for the ablation study); copy the working implementations and find pretrained
   weights to start from (`model_weights/`).
8. **Expert: stereo RGB**: build a dual-YOLO feature-fusion baseline for stereo RGB.
   Start on V1 with the derived combined stereo JPEGs
   and time-matched Leica XYZ from the derived pose Parquet, in the original Leica
   frame. Train without augmentation first and analyze its errors. Verify frame
   consistency before pooling recordings or comparing cross-recording scores.
9. **Uncertainty on the detection heads**: after the first plain RGB score and error
   analysis, add uncertainty estimates to the
   detection heads, per-modality and fused (Gaussian for localization, Suttorp-style
   for classification; DBF-style usage like Suttorp, weighted averaging for
   localization if nothing better; calibration judges it).
10. **Expert: audio**: build audio-only baselines based on the AV-DTEC and
    AV-FDTI architectures. Use the derived WAVs and `audio.parquet` to form
    aligned audio samples. The input representation is still open.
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
    - Suggested `src/thesis/utils/` additions: `boxes.py` (box format conversions
      xywh <-> xyxy, centers; currently re-implemented in `transforms.py` and the
      alignment notebooks), `plotting.py` (RGB/IR overlay + GT/prediction box
      drawing, duplicated across `notebooks/antiuav/check.ipynb`,
      `check_alignment.ipynb`, `predict_thermal_edtc.ipynb`), `logging.py` (run
      logging into `logs/`; the repo currently uses `print` only).
    - Remove or use `Frame.resize()` in `src/thesis/antiuav/preprocess.py`.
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
