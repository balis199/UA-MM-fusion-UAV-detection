"""Dashboard for MMAUD non-clip audio runs: learning curves plus an on-demand
side-by-side 3D preview of train and validation recordings' ground truth and
predicted trajectories, colored by elapsed seconds."""

import marimo

__generated_with = "0.25.2"
app = marimo.App()


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _(mo):
    mo.md(r"""
    # MMAUD non-clip audio training runs

    Learning-curve tab reads `config.json` and `metrics.jsonl` from the run
    directory only. The recording preview tab additionally reads the local MMAUD
    audio data (train and validation splits, one shared model) and the run's
    `best.pt` weights, but only after you click its load button; nothing is
    written and only the selected recordings' WAV windows are decoded.
    """)
    return


@app.cell
def _():
    import json

    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    from thesis.paths import MMAUD_AUDIO_DATA_DIR, REPO_ROOT

    return MMAUD_AUDIO_DATA_DIR, REPO_ROOT, go, json, make_subplots


@app.cell
def _(REPO_ROOT, json):
    RUNS_ROOT = REPO_ROOT / "experiments" / "mmaud" / "audio"
    METRIC_KEYS = ("coordinate_mae_m", "mean_3d_error_m")

    def list_runs():
        # eligible: run directory with both config.json and metrics.jsonl
        if not RUNS_ROOT.is_dir():
            return []
        return sorted(
            (
                config_path.parent
                for config_path in RUNS_ROOT.rglob("config.json")
                if (config_path.parent / "metrics.jsonl").is_file()
            ),
            key=lambda d: d.relative_to(RUNS_ROOT).as_posix(),
            reverse=True,
        )

    def load_run(run_dir):
        try:
            config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as err:
            config = None
            config_error = f"could not read config.json: {type(err).__name__}: {err}"
        else:
            config_error = ""
        records = []
        skipped = []
        for i, line in enumerate(
            (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines(), start=1
        ):
            line = line.strip()
            if not line:
                skipped.append((i, "empty line"))
                continue
            try:
                record = json.loads(line)
                epoch = int(record["epoch"])
                splits = {
                    split: {k: float(record[split][k]) for k in METRIC_KEYS}
                    for split in ("train", "val")
                }
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as err:
                # train_audio.py appends while running: a truncated last line is normal
                skipped.append((i, f"{type(err).__name__}: {err}"))
                continue
            records.append((epoch, splits))
        records.sort(key=lambda item: item[0])
        return config, config_error, records, skipped

    return RUNS_ROOT, list_runs, load_run


@app.cell
def _(mo):
    refresh = mo.ui.button(value=0, on_click=lambda count: count + 1, label="Rescan runs")
    load_recordings = mo.ui.button(
        value=0, on_click=lambda count: count + 1, label="Load recording data"
    )
    return load_recordings, refresh


@app.cell
def _(RUNS_ROOT, list_runs, mo, refresh):
    runs = list_runs()
    if runs:
        run_select = mo.ui.dropdown(
            options={d.relative_to(RUNS_ROOT).as_posix(): d for d in runs},
            value=runs[0].relative_to(RUNS_ROOT).as_posix(),
            label="run",
        )
    else:
        run_select = None
    return (run_select,)


@app.cell
def _(RUNS_ROOT, go, load_run, make_subplots, mo, run_select):
    run_dir = run_select.value if run_select is not None else None
    if run_dir is None:
        run_config = None
        run_config_error = "select a run above"
        curve_summary = mo.md("select a run above")
        curve_figure = None
    else:
        run_config, run_config_error, records, skipped = load_run(run_dir)
        epochs = [epoch for epoch, _ in records]
        figure = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            subplot_titles=("coordinate MAE (m), train objective", "mean 3D error (m)"),
        )
        styles = {
            "train": {"color": "#0072B2", "dash": "solid", "symbol": "circle"},
            "val": {"color": "#E69F00", "dash": "dash", "symbol": "square"},
        }
        for row, key in enumerate(("coordinate_mae_m", "mean_3d_error_m"), start=1):
            for split, style in styles.items():
                figure.add_trace(
                    go.Scatter(
                        x=epochs,
                        y=[splits[split][key] for _, splits in records],
                        name=split,
                        mode="lines+markers",
                        line={"color": style["color"], "dash": style["dash"]},
                        marker={"symbol": style["symbol"]},
                        legendgroup=split,
                        showlegend=row == 1,
                    ),
                    row=row,
                    col=1,
                )
        figure.update_xaxes(
            title_text="epoch", dtick=1 if len(epochs) <= 20 else None, row=2, col=1
        )
        figure.update_layout(height=650, hovermode="x unified")

        lines = [f"## `{run_dir.relative_to(RUNS_ROOT).as_posix()}`", ""]
        if run_config is None:
            lines.append(f"WARNING: {run_config_error}")
        else:
            optimizer = run_config.get("optimizer", {})
            lines.append(
                f"model `{run_config.get('model')}`, {run_config.get('epochs')} epochs, "
                f"batch size {run_config.get('batch_size')}, device `{run_config.get('device')}`, "
                f"seed {run_config.get('seed')}, lr {optimizer.get('lr')}, "
                f"weight decay {optimizer.get('weight_decay')}, "
                f"train/val samples {run_config.get('train_samples')}/{run_config.get('val_samples')}"
            )
        if records:
            best_epoch, best_splits = min(
                records, key=lambda item: item[1]["val"]["mean_3d_error_m"]
            )
            lines.append(
                f"best validation mean 3D error: "
                f"**{best_splits['val']['mean_3d_error_m']:.4f} m** at epoch {best_epoch}"
            )
        else:
            lines.append("no valid metrics records in this run")
        if skipped:
            detail = "; ".join(f"line {i}: {why}" for i, why in skipped)
            lines.append("")
            lines.append(f"WARNING: skipped malformed `metrics.jsonl` line(s): {detail}")
        curve_summary = mo.md("\n\n".join(lines))
        curve_figure = figure
    return curve_figure, curve_summary, run_config, run_config_error, run_dir


@app.cell
def _():
    from functools import lru_cache

    @lru_cache(maxsize=8)
    def load_dataset(
        split,
        *,
        data_root,
        index_path,
        window_mode,
        matched_windows,
        use_fdti_offsets,
        _index_version,
    ):
        # Index construction is expensive; the mtime prevents stale reuse after rebuilds.
        from thesis.mmaud.audio_dataset import MMAUDAudioDataset

        return MMAUDAudioDataset(
            split,
            data_root=data_root,
            index_path=index_path,
            window_mode=window_mode,
            matched_windows=matched_windows,
            use_fdti_offsets=use_fdti_offsets,
        )

    return (load_dataset,)


@app.cell
def _(MMAUD_AUDIO_DATA_DIR, load_dataset):
    def build_preview(run_dir, config, config_error):
        """Get both splits' datasets and the run's best.pt weights on demand."""
        if config is None:
            return {"error": config_error or "run config is unreadable", "warnings": []}
        dataset_cfg = config.get("dataset") or {}
        data_root = dataset_cfg.get("data_root") or config.get("data_root")
        if not data_root:
            return {
                "error": "run config has no data_root; cannot locate MMAUD data",
                "warnings": [],
            }
        weights_path = run_dir / "best.pt"
        if not weights_path.is_file():
            return {
                "error": "no best.pt in this run; train it first to enable the preview",
                "warnings": [],
            }
        from pathlib import Path, PureWindowsPath

        import torch

        from thesis.mmaud.clip_paths import default_clip_index
        from thesis.mmaud.manifest_identity import IDENTITY_KEY
        from thesis.mmaud.models.audio.audio_factory import build_audio_model
        from thesis.paths import MMAUD_EXTERNAL_DATA_DIR

        try:
            index_path = dataset_cfg.get("index_path")
            database = Path(index_path) if index_path is not None else default_clip_index(data_root)
            saved_root = PureWindowsPath(str(data_root))
            if saved_root == PureWindowsPath(MMAUD_EXTERNAL_DATA_DIR):
                try:
                    relative_index = PureWindowsPath(str(database)).relative_to(saved_root)
                except ValueError:
                    pass
                else:
                    copied_index = Path(MMAUD_AUDIO_DATA_DIR).joinpath(*relative_index.parts)
                    if copied_index.is_file():
                        data_root = MMAUD_AUDIO_DATA_DIR
                        database = copied_index
            index_stat = database.stat()
            splits = {
                split: load_dataset(
                    split,
                    data_root=data_root,
                    index_path=database,
                    window_mode=dataset_cfg.get("window_mode", "online"),
                    matched_windows=bool(dataset_cfg.get("matched_windows", False)),
                    use_fdti_offsets=bool(dataset_cfg.get("use_fdti_offsets", False)),
                    _index_version=(index_stat.st_mtime_ns, index_stat.st_size),
                )
                for split in ("train", "val")
            }
        except (OSError, ValueError) as err:
            return {
                "error": f"could not load the datasets: {type(err).__name__}: {err}",
                "warnings": [],
            }
        warnings = []
        for split, dataset in splits.items():
            expected_anchor = dataset_cfg.get("anchor_sha256", {}).get(split)
            actual_anchor = dataset.meta.get("audio_anchor_sha256")
            if expected_anchor and actual_anchor and expected_anchor != actual_anchor:
                warnings.append(f"{split} audio anchors differ from the run config")
            identity_key = (
                IDENTITY_KEY
                if config.get(IDENTITY_KEY) and dataset.meta.get(IDENTITY_KEY)
                else "clip_manifest_sha256"
            )
            expected_manifest = config.get(identity_key)
            actual_manifest = dataset.meta.get(identity_key)
            if expected_manifest and actual_manifest and expected_manifest != actual_manifest:
                warnings.append("clip manifest fingerprint differs from the run config")
        usable = {split: dataset for split, dataset in splits.items() if len(dataset) > 0}
        for split, dataset in splits.items():
            if len(dataset) == 0:
                warnings.append(
                    f"{split} split has no usable audio anchors; rejections: {dataset.rejections}"
                )
        if not usable:
            return {"error": "neither split has usable audio anchors", "warnings": warnings}
        head = config.get("head", "point")
        model_kwargs = {"head": head} if head != "point" else {}
        try:
            model = build_audio_model(config.get("model"), **model_kwargs)
            model.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
        except (KeyError, RuntimeError, ValueError) as err:
            return {
                "error": f"could not load best.pt: {type(err).__name__}: {err}",
                "warnings": warnings,
            }
        model.eval()
        return {
            "error": "",
            "warnings": warnings,
            "splits": usable,
            "recordings": {
                split: dataset.sample_indices_by_sequence() for split, dataset in usable.items()
            },
            "model": model,
            "head": head,
            "transform": config.get("transform") or config.get("model"),
        }

    def predict_recording(preview, split, recording_id):
        """Run the frozen model over one recording, in dataset (chronological) order."""
        import torch
        from torch.utils.data import DataLoader, Subset

        from thesis.mmaud.audio_transforms import audio_collate

        loader = DataLoader(
            Subset(preview["splits"][split], preview["recordings"][split][recording_id]),
            batch_size=64,
            shuffle=False,
            collate_fn=audio_collate(preview["transform"]),
        )
        targets = []
        predictions = []
        gt_ns = []
        with torch.inference_mode():
            for batch in loader:
                output = preview["model"](batch["audio"])
                predictions.append(
                    output.xyz_m if preview.get("head", "point") == "gaussian" else output
                )
                targets.append(batch["xyz_m"])
                gt_ns.append(batch["gt_ns"])
        gt_ns = torch.cat(gt_ns).numpy().astype("int64")
        elapsed_s = (gt_ns - int(gt_ns[0])) / 1e9
        return torch.cat(targets).numpy(), torch.cat(predictions).numpy(), elapsed_s

    def slice_prediction(prediction, start_s, length_s):
        targets, predictions, elapsed_s = prediction
        mask = (elapsed_s >= start_s) & (elapsed_s <= start_s + length_s + 1e-9)
        return targets[mask], predictions[mask], elapsed_s[mask]

    return build_preview, predict_recording, slice_prediction


@app.cell
def _(build_preview, load_recordings, run_config, run_config_error, run_dir):
    if load_recordings.value < 1:
        preview = None
    else:
        preview = build_preview(run_dir, run_config, run_config_error)
    return (preview,)


@app.cell
def _(mo, preview):
    _recordings = preview.get("recordings") if preview and not preview.get("error") else None

    def _recording_dropdown(split):
        if _recordings is None or not _recordings.get(split):
            return None
        return mo.ui.dropdown(
            options={
                f"{recording_id} ({len(indices)})": recording_id
                for recording_id, indices in _recordings[split].items()
            },
            value=None,
            allow_select_none=True,
            label=f"{split} recording",
        )

    train_recording_select = _recording_dropdown("train")
    val_recording_select = _recording_dropdown("val")
    return train_recording_select, val_recording_select


@app.cell
def _(mo, predict_recording, preview, train_recording_select, val_recording_select):
    predicted = {}
    prediction_error = ""
    _selected = [
        (split, selector.value)
        for split, selector in (("train", train_recording_select), ("val", val_recording_select))
        if selector is not None and selector.value is not None
    ]
    if preview is None:
        prediction_error = (
            "click `Load recording data` to read the local dataset and `best.pt` "
            "for the 3D recording previews"
        )
    elif preview.get("error"):
        prediction_error = f"WARNING: {preview['error']}"
    elif not _selected:
        prediction_error = "select a train and/or a validation recording above"
    else:
        _prediction_cache = preview.setdefault("prediction_cache", {})
        try:
            for _key in _selected:
                if _key not in _prediction_cache:
                    _prediction_cache[_key] = predict_recording(preview, *_key)
                predicted[_key] = _prediction_cache[_key]
        except Exception as _err:  # keep the rest of the dashboard alive
            predicted = {}
            prediction_error = f"WARNING: recording preview failed: {type(_err).__name__}: {_err}"
    return predicted, prediction_error


@app.cell
def _(mo, predicted):
    import math

    if predicted:
        recording_duration = max(float(elapsed.max()) for _, _, elapsed in predicted.values())
        _max_length = max(1, math.ceil(recording_duration))
        slice_length_slider = mo.ui.slider(
            start=1,
            stop=_max_length,
            step=1,
            value=_max_length,
            debounce=True,
            label=f"Slice length (s, {_max_length} = full)",
        )
        slice_start_slider = mo.ui.slider(
            start=0.0,
            stop=max(0.0, recording_duration - 1.0),
            step=0.5,
            value=0.0,
            debounce=True,
            label="Slice start (s)",
        )
    else:
        recording_duration = 0.0
        slice_length_slider = None
        slice_start_slider = None
    return recording_duration, slice_length_slider, slice_start_slider


@app.cell
def _(
    go,
    mo,
    predicted,
    prediction_error,
    preview,
    recording_duration,
    slice_length_slider,
    slice_start_slider,
    slice_prediction,
):
    import numpy as np

    recording_summary = None
    recording_figure = None
    if prediction_error:
        recording_summary = mo.md(prediction_error)
    elif predicted:
        _length = min(float(slice_length_slider.value), recording_duration)
        _start = min(float(slice_start_slider.value), max(0.0, recording_duration - _length))
        _end = _start + _length
        _sliced = {
            _key: slice_prediction(_prediction, _start, _length)
            for _key, _prediction in predicted.items()
        }
        _sliced = {
            _key: _prediction for _key, _prediction in _sliced.items() if len(_prediction[2]) > 0
        }
        if not _sliced:
            recording_summary = mo.md(f"no samples in slice {_start:.1f}-{_end:.1f} s")
        else:
            _lo = min(elapsed.min() for _, _, elapsed in predicted.values())
            _hi = max(elapsed.max() for _, _, elapsed in predicted.values())
            if _hi <= _lo:
                _hi = _lo + 1.0
            # Fixed extents prevent Plotly from autoranging to the visible slice.
            _points = np.concatenate(
                [
                    _track
                    for _targets, _predictions, _ in predicted.values()
                    for _track in (_targets, _predictions)
                ]
            )
            _lower = _points.min(axis=0)
            _upper = _points.max(axis=0)
            _span = _upper - _lower
            _padding = np.where(_span > 0, _span * 0.05, 0.5)
            _axis_ranges = {
                axis: {
                    "range": [
                        float(_lower[index] - _padding[index]),
                        float(_upper[index] + _padding[index]),
                    ]
                }
                for index, axis in enumerate(("xaxis", "yaxis", "zaxis"))
            }
            _scene_of = {
                _key[0]: "scene" if i == 0 else f"scene{i + 1}" for i, _key in enumerate(_sliced)
            }
            # scenes default to the full x/y domain, so place them explicitly
            _domains = (
                {"scene": [0.0, 1.0]}
                if len(_sliced) == 1
                else {"scene": [0.0, 0.47], "scene2": [0.53, 1.0]}
            )
            _titles = {"train": "Train", "val": "Validation"}
            _recording3d = go.Figure()
            _trace_styles = {
                "ground truth": {"dash": "solid", "coloraxis": "coloraxis"},
                "prediction": {"dash": "solid", "coloraxis": "coloraxis2"},
            }
            for _key, (_targets, _points_pred, _elapsed) in _sliced.items():
                for _name, _points, _style in (
                    ("GT slice", _targets, _trace_styles["ground truth"]),
                    ("prediction slice", _points_pred, _trace_styles["prediction"]),
                ):
                    _recording3d.add_trace(
                        go.Scatter3d(
                            x=_points[:, 0],
                            y=_points[:, 1],
                            z=_points[:, 2],
                            mode="lines",
                            name=f"{_key[0]} {_name}",
                            legendgroup=f"{_key[0]} {_name}",
                            scene=_scene_of[_key[0]],
                            line={
                                "width": 6,
                                "dash": _style["dash"],
                                "color": _elapsed,
                                "coloraxis": _style["coloraxis"],
                            },
                        )
                    )
            _recording3d.update_layout(
                coloraxis={
                    "colorscale": "Viridis",
                    "cmin": float(_lo),
                    "cmax": float(_hi),
                    "colorbar": {"title": {"text": "GT elapsed (s)"}, "x": 1.02},
                },
                coloraxis2={
                    "colorscale": "Plasma",
                    "cmin": float(_lo),
                    "cmax": float(_hi),
                    "colorbar": {"title": {"text": "Prediction elapsed (s)"}, "x": 1.17},
                },
                height=620,
                margin={"r": 180},
                legend={"orientation": "h"},
                annotations=[
                    {
                        "text": _titles[_key[0]],
                        "x": sum(_domains[_scene_of[_key[0]]]) / 2,
                        "y": 1.05,
                        "xref": "paper",
                        "yref": "paper",
                        "showarrow": False,
                        "font": {"size": 15},
                    }
                    for _key in _sliced
                ],
                **{
                    scene: {
                        "domain": {"x": domain},
                        **_axis_ranges,
                        "xaxis_title": "x (m)",
                        "yaxis_title": "y (m)",
                        "zaxis_title": "z (m)",
                        "aspectmode": "data",
                    }
                    for scene, domain in _domains.items()
                    if scene in _scene_of.values()
                },
            )
            recording_figure = _recording3d
            _lines = [f"Slice: **{_start:.1f}-{_end:.1f} s**", ""]
            for _key in predicted:
                if _key not in _sliced:
                    _lines.append(f"**{_key[0]}** `{_key[1]}`: no samples in this slice")
                    continue
                _targets, _predictions, _ = _sliced[_key]
                _errors = ((_targets - _predictions) ** 2).sum(axis=1) ** 0.5
                _lines.append(
                    f"**{_key[0]}** `{_key[1]}`: {len(_targets)} points, slice mean 3D error "
                    f"**{_errors.mean():.4f} m** ({len(preview['splits'][_key[0]])} samples in split)"
                )
            _lines.append(
                "axis limits use the complete GT and prediction tracks, not the visible slice. "
                "Both traces share the dataset's world frame (m), no alignment is "
                "applied; color is elapsed seconds since the recording's first ground-truth "
                "timestamp, on one shared scale across panels. Ground truth uses Viridis "
                "and predictions use Plasma"
            )
            recording_summary = mo.md("\n\n".join(_lines))
    return recording_figure, recording_summary


@app.cell
def _(
    recording_figure,
    recording_summary,
    curve_figure,
    curve_summary,
    load_recordings,
    mo,
    preview,
    refresh,
    run_select,
    slice_length_slider,
    slice_start_slider,
    train_recording_select,
    val_recording_select,
):
    controls = mo.hstack(
        [el for el in (refresh, run_select, load_recordings) if el is not None],
        justify="start",
    )
    warnings_banner = (
        mo.callout(mo.md("; ".join(preview["warnings"])), kind="warn")
        if preview and preview.get("warnings")
        else None
    )
    selector_row = (
        mo.hstack([train_recording_select, val_recording_select], justify="start")
        if train_recording_select is not None or val_recording_select is not None
        else None
    )
    slider_row = (
        mo.hstack(
            [el for el in (slice_length_slider, slice_start_slider) if el is not None],
            justify="start",
        )
        if slice_length_slider is not None or slice_start_slider is not None
        else None
    )
    tabs = mo.ui.tabs(
        {
            "Learning curves": mo.vstack(
                [el for el in (curve_summary, curve_figure) if el is not None]
            ),
            "Recording preview (3D)": mo.vstack(
                [
                    el
                    for el in (
                        selector_row,
                        recording_summary,
                        slider_row,
                        recording_figure,
                    )
                    if el is not None
                ]
            ),
        }
    )
    mo.vstack([controls, *([warnings_banner] if warnings_banner else []), tabs])
    return


if __name__ == "__main__":
    app.run()
