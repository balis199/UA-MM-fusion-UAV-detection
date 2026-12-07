# TODO

Prioritized.

## MMAUD

Anti-UAV is paused for now; MMAUD is the current pivot. Same pipeline shape as
Anti-UAV, in dataset-specific folders: `src/thesis/mmaud/`, `scripts/mmaud/`,
`notebooks/mmaud/`, plus a `MMAUD_DATA_DIR` constant in `src/thesis/paths.py`.

1. **Import infra for MMAUD through Hugging Face**: add `huggingface_hub` to the
   dependencies and a `scripts/mmaud/download.py` runner that pulls the dataset into
   `MMAUD_DATA_DIR`. Done: `huggingface-hub` is a main dependency and
   `scripts/mmaud/download.py` snapshots `Yuan-Shenghai/MMAUD` into `MMAUD_DATA_DIR`
   (defaults to `D:\MMAUD` on the external disk, repo-local `data/MMAUD` as fallback).
2. **Sqlite database for MMAUD** (like Anti-UAV: `src/thesis/antiuav/preprocess.py` ->
   `src/thesis/antiuav/index.py` -> `scripts/antiuav/sqlite_index.py`): the matching
   `src/thesis/mmaud/` modules and a `scripts/mmaud/sqlite_index.py` runner, with the
   index db under the MMAUD data root.
3. **Analyse MMAUD data**: notebooks in `notebooks/mmaud/` to visualise all
   modalities and the ground truth; look at the preprocessing steps the creators
   mention and at potential augmentation.
   - Rosbag replayer with sequence selector: to watch all sequences with all
     data streams, probably using `rosbags` and `rerun-sdk` (a `scripts/mmaud/`
     runner).
4. **Torch dataset for MMAUD**: `src/thesis/mmaud/dataset.py` over the sqlite index,
   same shape as `src/thesis/antiuav/dataset.py` (dict samples, views).
5. **Torch dataloader for MMAUD**: a `scripts/mmaud/` runner on the shared
   `make_dataloader(...)` factory (item 6).

## Next

6. **Shared `make_dataloader(...)`** in its own module (e.g. `src/thesis/dataloader.py`):
   one factory (batch_size, shuffle, num_workers, pin_memory on cuda; dict samples
   already work with the default collate). Use it in all new code; do not retrofit
   existing scripts (`scripts/antiuav/manual_dataloader.py`, `src/thesis/antiuav/extract.py`
   keep their hand-rolled `DataLoader(...)` calls).

## Later

7. **Config decision**: `config/default.json` vs the `Config` dataclass (`src/thesis/config.py`)
   are not wired together (nothing loads the json; `data_name` default disagrees:
   dataclass `"boxes"` vs json `"visible"`). Decide: add `Config.from_json(config_path)`
   and use the json as the default run config, or drop `config/default.json` and
   construct `Config` from kwargs only. Decide before wiring more CLIs to `Config`.

8. Suggested `src/thesis/utils/` additions
   - `boxes.py`: box format conversions (xywh <-> xyxy, box centers), currently
     re-implemented in `transforms.py` and the alignment notebooks.
   - `plotting.py`: RGB/IR overlay + GT/prediction box drawing, duplicated across
     `notebooks/antiuav/check.ipynb`, `notebooks/antiuav/check_alignment.ipynb`,
     `notebooks/antiuav/predict_thermal_edtc.ipynb`.
   - `logging.py`: run logging into `logs/` (the repo currently uses `print` only).

9. Use `experiments/` and `logs/` for run outputs (dirs kept via `.gitkeep`, contents
   gitignored). `src/thesis/utils/git.py` (`check_git_status`) is there to tag runs with
   the commit hash ("dirty-" prefix on uncommitted changes).

10. Remove or actually use the dead helpers in `src/thesis/antiuav/preprocess.py`:
   `Sequence.window()` and `Frame.resize()` (the time-shift idea now lives in `--shift`).
