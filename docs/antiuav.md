# Anti-UAV RGB-T

This pipeline is paused while the thesis uses MMAUD. The RGB and thermal streams pair by `(sequence, frame_id)`, not by pixel alignment. Ground-truth boxes disagree across sensors, so neither the loader nor downstream analysis should assume that matching frame IDs imply spatial alignment.

## Local workflow

Place the dataset at `data/Anti-UAV-RGBT/`. Each `<split>/<sequence>/` contains `visible.mp4`, `infrared.mp4`, and the corresponding JSON files with `exist` and `gt_rect` labels. `label_new/<split>.json` supplies the per-sequence adverse-condition tags.

```sh
uv run python scripts/antiuav/preprocess.py --step 10
uv run python scripts/antiuav/sqlite_index.py
uv run python scripts/antiuav/manual_dataloader.py --split val --max-batches 1
uv run python scripts/serve_datasette.py
```

Preprocessing extracts PNGs under `processed/`. Indexing writes `index.db` with `frames_rgb`, `frames_thermal` and `sequences`. Datasette serves the index at `http://127.0.0.1:8001`.

`AntiUAVFrames` reads one split and returns RGB and thermal tensors, per-sensor boxes in their original pixel coordinates, drone presence, condition flags and frame metadata. Dataset views can filter by conditions or sequence, subsample, or swap transforms. Run the dataloader script with `--help` for filtering options.

## Analysis

- `notebooks/antiuav/check.ipynb`: inspect a frame pair and its boxes.
- `notebooks/antiuav/check_alignment.ipynb`: compare global alignment methods.
- `notebooks/antiuav/check_alignment_interactive.py` and `check_alignment_per_sequence.py`: explore global and per-sequence fits in marimo.
- `notebooks/antiuav/predict_thermal_edtc.ipynb` and `scripts/antiuav/extract_features.py`: early thermal predictions and feature extraction. The checkpoint under `model_weights/` is not tracked.
