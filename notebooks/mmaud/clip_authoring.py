"""Author MMAUD short-clip split assignments interactively: configure, press
**Create clips** (explicit action; nothing is planned on edit), inspect the
analysis, download the draft JSON. Or open a saved assignment (the built-in
reviewed one or a previously created local JSON) and re-analyze it without
replanning: its saved train/val/test assignments are kept as-is, for all the
recordings it contains.

Creation offers recording groups V1, V2/V3, ALL, or a Custom multiselect of
individual recordings. Notebook authoring plans any group; the SQLite trainer
index remains V1-only.
Three planning strategies exist on the Create form: **Short clips** (the default
short-clip planner, where clip length and JSON clip overrides apply),
**Sections** (fixed per-split section counts that apply to every recording size,
with no forced 1/1/1 fallback for short recordings), and **Sectioned short
clips** (sections are planned per split first, then each section is cut into
fixed-length short clips that inherit the section's split and never cross a
section boundary; section counts and clip length both apply).
Uses `thesis.mmaud.clip_authoring.create_assignment` / `analyze_assignment`.
Nothing is written to disk and no database is built here; freezing an index is
a separate explicit step. All interactive controls and the analysis live in the
single dashboard output of the last cell; earlier cells only compute and keep
their outputs suppressed. Heavy create/load runs are memoized per submitted
form values, so toggling modes or tweaking the 3D selector never re-plans."""

import marimo

__generated_with = "0.25.2"
app = marimo.App()


@app.cell
def _():
    import json

    import marimo as mo
    import numpy as np
    import pandas as pd
    import plotly.graph_objects as go

    from thesis.paths import MMAUD_DATA_DIR, REPO_ROOT

    try:
        from thesis.mmaud.clip_authoring import (
            RECORDING_GROUPS,
            analyze_assignment,
            create_assignment,
        )

        CLIP_AUTHORING_ERROR = ""
    except ImportError as exc:
        RECORDING_GROUPS = {}
        analyze_assignment = create_assignment = None
        CLIP_AUTHORING_ERROR = f"thesis.mmaud.clip_authoring is not importable: {exc}"
    from thesis.mmaud.clipping import DISTRIBUTED_SECTIONS, NS_PER_S, SPLITS
    from thesis.mmaud.index import V1_SEQUENCES
    from thesis.mmaud.short_clips import ShortClipConfig

    return (
        CLIP_AUTHORING_ERROR,
        DISTRIBUTED_SECTIONS,
        MMAUD_DATA_DIR,
        NS_PER_S,
        RECORDING_GROUPS,
        REPO_ROOT,
        SPLITS,
        ShortClipConfig,
        V1_SEQUENCES,
        analyze_assignment,
        create_assignment,
        go,
        json,
        mo,
        np,
        pd,
    )


@app.cell
def _(REPO_ROOT, V1_SEQUENCES):
    SPLIT_COLORS = {"train": "#009E73", "val": "#E69F00", "test": "#0072B2"}
    BUILTIN_PATH = REPO_ROOT / "notebooks" / "mmaud" / "short-clips-v1.json"
    return BUILTIN_PATH, SPLIT_COLORS


@app.cell
def _(SPLITS, ShortClipConfig, json):
    def validate_manifest(manifest) -> str | None:
        """Error message for a manifest that analyze_assignment would reject, else None."""
        if not isinstance(manifest, dict):
            return "assignment must be a JSON object"
        if manifest.get("schema_version") != 1:
            return f"unsupported schema_version {manifest.get('schema_version')!r} (expected 1)"
        clips = manifest.get("clips")
        if not isinstance(clips, list) or not clips:
            return "assignment has no nonempty clips list"
        required = (
            "recording",
            "clip_id",
            "split",
            "nominal_start_ns",
            "nominal_end_ns",
            "start_ns",
            "end_ns",
            "n_eligible",
        )
        for index, clip in enumerate(clips):
            if not isinstance(clip, dict):
                return f"clips[{index}] is not a JSON object"
            missing = [key for key in required if key not in clip]
            if missing:
                return f"clips[{index}] is missing {', '.join(missing)}"
            if clip["split"] not in SPLITS:
                return f"clips[{index}] has unknown split {clip['split']!r}"
        return None

    def read_manifest_bytes(data: bytes, source: str) -> dict:
        try:
            return json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"{source}: not valid JSON ({exc})") from exc

    def download_filename(state: dict) -> str:
        manifest = state.get("manifest") or {}
        strategy = manifest.get("strategy") if isinstance(manifest, dict) else None
        stem = "".join(
            c if (c.isalnum() or c in "-_.") else "-" for c in str(strategy or "mmaud-clips")
        )
        # copy = verbatim copy of the built-in reviewed assignment; draft = anything else
        suffix = "copy" if state.get("kind") == "builtin" else "draft"
        return f"{stem}-{suffix}.json"

    def config_from_form(values: dict) -> ShortClipConfig:
        """Build a validated ShortClipConfig from the Create form's submitted values."""
        overrides = json.loads(values["overrides_json"] or "{}")
        if not isinstance(overrides, dict):
            raise ValueError("clip overrides must be a JSON object")
        config = ShortClipConfig(
            split_fractions={
                "train": values["train_pct"] / 100.0,
                "val": values["val_pct"] / 100.0,
                "test": values["test_pct"] / 100.0,
            },
            clip_length_s=float(values["clip_length_s"]),
            clip_overrides=overrides,
            min_gap_s=float(values["min_gap_s"]),
            context_s=float(values["context_s"]),
            rgb_max_age_ms=int(values["rgb_max_age_ms"]),
            audio_window_ms=int(values["audio_window_ms"]),
            min_audio_channels=int(values["min_audio_channels"]),
            audio_max_gap_s=None if values["audio_gap_off"] else float(values["audio_max_gap_s"]),
            lidar_max_age_ms=int(values["lidar_max_age_ms"]),
            min_lidar_sensors=int(values["min_lidar_sensors"]),
            gt_gap_factor=float(values["gt_gap_factor"]),
            gt_gap_min_s=float(values["gt_gap_min_s"]),
        )
        config.validate()
        return config

    return config_from_form, download_filename, read_manifest_bytes, validate_manifest


@app.cell
def _():
    # create/load results, memoized per (mode, submitted values) so mode toggles and
    # plot tweaks never re-run the expensive derived-index reads
    STATE_CACHE = {}
    return (STATE_CACHE,)


@app.cell
def _(
    BUILTIN_PATH,
    CLIP_AUTHORING_ERROR,
    MMAUD_DATA_DIR,
    RECORDING_GROUPS,
    SPLITS,
    STATE_CACHE,
    analyze_assignment,
    config_from_form,
    create_assignment,
    json,
    read_manifest_bytes,
    validate_manifest,
):
    def compute_state(mode_value, create_values, open_values, data_root=MMAUD_DATA_DIR) -> dict:
        """Run Create or Load for the last submitted form values, memoized per values."""
        values = create_values if mode_value == "create" else open_values
        key = mode_value + "|" + json.dumps(values, sort_keys=True, default=str)
        if key in STATE_CACHE:
            return STATE_CACHE[key]
        state = {"manifest": None, "rows": [], "kind": "", "source": "", "error": ""}
        if values is None:
            state["source"] = "none"
        elif create_assignment is None or analyze_assignment is None:
            state["error"] = CLIP_AUTHORING_ERROR
        else:
            try:
                if mode_value == "create":
                    config = config_from_form(create_values)
                    group = str(create_values.get("group") or "")
                    if group in RECORDING_GROUPS:
                        # preset groups plan all their recordings; the multiselect is Custom-only
                        recordings = list(RECORDING_GROUPS[group])
                    else:
                        # Custom group, or legacy payloads submitted before the group key existed
                        recordings = list(create_values.get("recordings") or [])
                        if not recordings:
                            raise ValueError("select at least one recording")
                    # split_sections is passed only in the two section modes, so the
                    # default call stays backward compatible with the short-clip planner
                    strategy = create_values.get("strategy")
                    split_sections = None
                    if strategy in ("sections", "sectioned_short_clips"):
                        split_sections = {
                            split: int(create_values[f"{split}_sections"]) for split in SPLITS
                        }
                    if strategy == "sections":
                        manifest = create_assignment(
                            config, recordings, data_root=data_root, split_sections=split_sections
                        )
                        kind, source = "draft", f"sections plan, {len(recordings)} recording(s)"
                    elif strategy == "sectioned_short_clips":
                        manifest = create_assignment(
                            config,
                            recordings,
                            data_root=data_root,
                            split_sections=split_sections,
                            subdivide_sections=True,
                        )
                        kind, source = (
                            "draft",
                            f"sectioned short-clip plan, {len(recordings)} recording(s)",
                        )
                    else:
                        manifest = create_assignment(config, recordings, data_root=data_root)
                        kind, source = "draft", f"form settings, {len(recordings)} recording(s)"
                else:
                    choice = open_values.get("source")
                    if choice == "builtin":
                        if not BUILTIN_PATH.is_file():
                            raise FileNotFoundError(
                                f"built-in reviewed assignment not found at {BUILTIN_PATH}"
                            )
                        data, name, kind = (
                            BUILTIN_PATH.read_bytes(),
                            BUILTIN_PATH.name,
                            "builtin",
                        )
                    else:
                        uploaded = open_values.get("upload") or ()
                        if not uploaded:
                            raise ValueError(
                                "choose a previously created assignment JSON to upload"
                            )
                        data, name, kind = uploaded[0].contents, uploaded[0].name, "draft"
                    source = name
                    manifest = read_manifest_bytes(data, name)
                problem = validate_manifest(manifest)
                if problem:
                    raise ValueError(problem)
                state["manifest"], state["kind"], state["source"] = manifest, kind, source
                # analysis only reads data and keeps the manifest's saved assignments
                state["rows"] = analyze_assignment(manifest, data_root=data_root)
            except Exception as exc:  # any input/data problem must show, not crash
                state["rows"] = []
                state["error"] = f"{type(exc).__name__}: {exc}"
                if state["manifest"] is None:  # never got past validation
                    state["kind"], state["source"] = "", ""
        STATE_CACHE[key] = state
        return state

    return (compute_state,)


@app.cell
def _(DISTRIBUTED_SECTIONS, RECORDING_GROUPS, V1_SEQUENCES, mo):
    mode = mo.ui.radio(
        options={"Create new clips": "create", "Open existing assignment": "open"},
        value="Create new clips",
        inline=True,
        label="Mode",
    )
    create_form = (
        mo.md(
            r"""
            **New assignment settings** (V1 defaults pre-filled)

            Planning strategy: {strategy}

            Section counts per split, applied to every recording size (Sections and Sectioned short clips only; no forced 1/1/1 fallback for short recordings): train {train_sections} / val {val_sections} / test {test_sections}

            Sectioned short clips plans the sections per split first, then cuts each section into fixed-length short clips that inherit the section's split label and never cross a section boundary.

            Recording group: {group} (notebook authoring plans any group; the SQLite trainer index stays V1-only)

            Recordings (used only when the group is Custom; presets plan the whole group): {recordings}

            Split fractions (%): train {train_pct} / val {val_pct} / test {test_pct}

            Clip length (s) applies to both short modes; JSON clip overrides apply to plain Short clips only: {clip_length_s} - min unlike-split gap (s): {min_gap_s} - context lookback (s): {context_s}

            RGB max age (ms): {rgb_max_age_ms} - audio window (ms): {audio_window_ms} - min audio channels: {min_audio_channels} - audio max packet gap (s): {audio_max_gap_s} {audio_gap_off}

            LiDAR max age (ms): {lidar_max_age_ms} - min LiDAR sensors: {min_lidar_sensors}

            Hard GT outage: step factor {gt_gap_factor} - floor (s) {gt_gap_min_s}

            Clip overrides (JSON, plain Short clips only, `clip_id` -> `"train"`/`"val"`/`"test"`/`"drop"`): {overrides_json}
            """
        )
        .batch(
            strategy=mo.ui.radio(
                options={
                    "Short clips": "short_clips",
                    "Sections": "sections",
                    "Sectioned short clips": "sectioned_short_clips",
                },
                value="Short clips",
                inline=True,
            ),
            group=mo.ui.radio(
                options=["V1", "V2/V3", "ALL", "Custom"],
                value="V1",
                inline=True,
            ),
            train_sections=mo.ui.number(1, 12, value=DISTRIBUTED_SECTIONS["train"], step=1),
            val_sections=mo.ui.number(1, 12, value=DISTRIBUTED_SECTIONS["val"], step=1),
            test_sections=mo.ui.number(1, 12, value=DISTRIBUTED_SECTIONS["test"], step=1),
            recordings=mo.ui.multiselect(
                options=list(RECORDING_GROUPS["ALL"]),
                value=list(V1_SEQUENCES),
                label="Custom-group recordings",
            ),
            train_pct=mo.ui.number(1, 98, value=70, step=1),
            val_pct=mo.ui.number(1, 98, value=15, step=1),
            test_pct=mo.ui.number(1, 98, value=15, step=1),
            clip_length_s=mo.ui.number(1, 120, value=20.0, step=1.0),
            min_gap_s=mo.ui.number(0, 60, value=5.0, step=0.5),
            context_s=mo.ui.number(0, 30, value=1.0, step=0.1),
            rgb_max_age_ms=mo.ui.number(0, 10000, value=100, step=10),
            audio_window_ms=mo.ui.number(1, 10000, value=1000, step=100),
            min_audio_channels=mo.ui.number(0, 4, value=4, step=1),
            audio_max_gap_s=mo.ui.number(0, 60, value=1.0, step=0.1),
            audio_gap_off=mo.ui.checkbox(value=False, label="off (None)"),
            lidar_max_age_ms=mo.ui.number(0, 10000, value=100, step=10),
            min_lidar_sensors=mo.ui.number(0, 2, value=1, step=1),
            gt_gap_factor=mo.ui.number(1.1, 20, value=3.0, step=0.1),
            gt_gap_min_s=mo.ui.number(0, 60, value=2.0, step=0.5),
            overrides_json=mo.ui.text_area(placeholder='{"Avata:r0c00": "drop"}', rows=2),
        )
        .form(
            submit_button_label="Create clips",
            submit_button_tooltip="Plan clips for the selected recordings (reads the derived indexes)",
            bordered=True,
        )
    )
    open_form = (
        mo.md(
            r"""
            **Open a saved assignment** (its saved train/val/test assignments are kept; nothing is replanned, and no recording is filtered out)

            {source}

            {upload}
            """
        )
        .batch(
            source=mo.ui.radio(
                options={
                    "Built-in reviewed assignment (short-clips-v1.json)": "builtin",
                    "Previously created JSON (upload below)": "upload",
                },
                value="Built-in reviewed assignment (short-clips-v1.json)",
            ),
            upload=mo.ui.file(filetypes=[".json"], kind="button", label="Assignment JSON"),
        )
        .form(submit_button_label="Load assignment", bordered=True)
    )
    return create_form, mode, open_form


@app.cell
def _(compute_state, create_form, mode, open_form):
    STATE = compute_state(mode.value, create_form.value, open_form.value)
    return (STATE,)


@app.cell
def _(NS_PER_S, SPLITS, STATE, np, pd):
    if STATE["rows"]:
        clips_df = pd.DataFrame(
            [
                {key: value for key, value in row.items() if not isinstance(value, np.ndarray)}
                for row in STATE["rows"]
            ]
        )
        clips_df["duration_s"] = ((clips_df["end_ns"] - clips_df["start_ns"]) / NS_PER_S).round(2)
        clips_df = clips_df[
            [
                "recording",
                "clip_id",
                "split",
                "nominal_start_ns",
                "nominal_end_ns",
                "start_ns",
                "end_ns",
                "duration_s",
                "n_eligible",
                "path_length_m",
                "displacement_m",
                "median_altitude_m",
                "altitude_span_m",
                "eligible_count_matches",
            ]
        ].round(
            {"path_length_m": 2, "displacement_m": 2, "median_altitude_m": 2, "altitude_span_m": 2}
        )

        def _split_block(table):
            block = {"clips": len(table), "eligible": int(table["n_eligible"].sum())}
            total = table["n_eligible"].sum()
            for split in SPLITS:
                sub = table[table["split"] == split]
                block[f"{split}_clips"] = len(sub)
                block[f"{split}_pct"] = (
                    round(100 * sub["n_eligible"].sum() / total, 2) if total else 0.0
                )
            return block

        summary_rows = []
        for recording, grp in clips_df.groupby("recording", sort=True):
            summary_rows.append({"recording": recording, **_split_block(grp)})
        summary_rows.append({"recording": "OVERALL (pooled)", **_split_block(clips_df)})
        split_summary_df = pd.DataFrame(summary_rows)

        diag_by_split_df = (
            clips_df.groupby("split")
            .agg(
                clips=("clip_id", "count"),
                recordings=("recording", "nunique"),
                eligible=("n_eligible", "sum"),
                mean_path_length_m=("path_length_m", "mean"),
                median_path_length_m=("path_length_m", "median"),
                mean_displacement_m=("displacement_m", "mean"),
                median_altitude_m=("median_altitude_m", "median"),
                mean_altitude_span_m=("altitude_span_m", "mean"),
            )
            .reindex(list(SPLITS))
            .round(2)
        )
        diag_by_recording_df = (
            clips_df.groupby(["recording", "split"])
            .agg(
                clips=("clip_id", "count"),
                eligible=("n_eligible", "sum"),
                mean_path_length_m=("path_length_m", "mean"),
                mean_displacement_m=("displacement_m", "mean"),
                median_altitude_m=("median_altitude_m", "median"),
            )
            .round(2)
        )
    else:
        clips_df = pd.DataFrame()
        split_summary_df = pd.DataFrame()
        diag_by_split_df = pd.DataFrame()
        diag_by_recording_df = pd.DataFrame()
    return clips_df, diag_by_recording_df, diag_by_split_df, split_summary_df


@app.cell
def _(STATE, mo):
    track_recordings = sorted({row["recording"] for row in STATE["rows"]})
    recording_select = mo.ui.dropdown(
        options=["All recordings", *(track_recordings or ["(no clips loaded)"])],
        value=track_recordings[0] if track_recordings else "All recordings",
        label="Recording (3D relative Leica tracks)",
    )
    return (recording_select,)


@app.cell
def _(SPLIT_COLORS, STATE, go, mo, np, recording_select):
    pooled = recording_select.value == "All recordings"
    selected_rows = (
        STATE["rows"]
        if pooled
        else [row for row in STATE["rows"] if row["recording"] == recording_select.value]
    )
    if selected_rows:
        track_figure = go.Figure()
        seen_splits = set()
        for row in sorted(selected_rows, key=lambda item: (item["recording"], item["start_ns"])):
            xyz = np.asarray(row["xyz_m"], dtype=float)
            if len(xyz) == 0 or row["split"] not in SPLIT_COLORS:
                continue
            color = SPLIT_COLORS[row["split"]]
            elapsed = np.asarray(row["elapsed_s"], dtype=float)
            track_figure.add_trace(
                go.Scatter3d(
                    x=xyz[:, 0],
                    y=xyz[:, 1],
                    z=xyz[:, 2],
                    mode="lines+markers",
                    line={"color": color, "width": 4},
                    marker={"size": 2.5, "color": color},
                    name=row["split"],
                    legendgroup=row["split"],
                    showlegend=row["split"] not in seen_splits,
                    customdata=elapsed,
                    hovertemplate=(
                        f"{row['recording']} / {row['clip_id']} ({row['split']})<br>"
                        "t=%{customdata:.1f} s into clip"
                        "<br>x=%{x:.2f} y=%{y:.2f} z=%{z:.2f}<extra></extra>"
                    ),
                )
            )
            seen_splits.add(row["split"])
        scope = (
            f"all recordings ({len({row['recording'] for row in selected_rows})})"
            if pooled
            else recording_select.value
        )
        track_figure.update_layout(
            title=f"{scope}: relative Leica tracks inside clips, colored by split",
            scene={
                "aspectmode": "data",
                "xaxis_title": "x (m)",
                "yaxis_title": "y (m)",
                "zaxis_title": "z (m)",
            },
            legend={"itemsizing": "constant"},
            margin={"l": 0, "r": 0, "t": 60, "b": 0},
            height=560,
        )
    else:
        track_figure = mo.md("No clips to draw: create or load an assignment first.")
    return (track_figure,)


@app.cell
def _(STATE, download_filename, json, mo):
    download = mo.download(
        data=lambda: json.dumps(
            STATE["manifest"],
            indent=2,
            default=lambda obj: obj.item() if hasattr(obj, "item") else str(obj),
        ),
        filename=lambda: download_filename(STATE),
        mimetype="application/json",
        disabled=STATE["manifest"] is None,
        label="Download assignment JSON",
    )
    return (download,)


@app.cell
def _(
    BUILTIN_PATH,
    STATE,
    clips_df,
    create_form,
    diag_by_recording_df,
    diag_by_split_df,
    download,
    mode,
    mo,
    open_form,
    recording_select,
    split_summary_df,
    track_figure,
):
    action = "create" if mode.value == "create" else "load"
    if STATE["error"]:
        kept = (
            " The assignment itself is loaded and can still be downloaded below."
            if STATE["manifest"] is not None
            else ""
        )
        status = mo.callout(
            mo.md(f"**Could not fully {action} the assignment**: {STATE['error']}{kept}"),
            kind="danger",
        )
    elif STATE["manifest"] is None:
        status = mo.callout(
            mo.md(
                "Set the controls above, then submit (**Create clips** or **Load assignment**). "
                "Nothing is planned or read until you do."
            ),
            kind="neutral",
        )
    elif STATE["kind"] == "builtin":
        status = mo.callout(
            mo.md(
                f"Built-in reviewed assignment `{STATE['source']}`, {len(STATE['rows'])} clips. "
                "Its saved train/val/test assignments are shown as-is (read-only view)."
            ),
            kind="success",
        )
    else:
        status = mo.callout(
            mo.md(
                f"DRAFT assignment from {STATE['source']}: {len(STATE['rows'])} clips. "
                "Nothing was written to disk; download the JSON to keep it. The built-in "
                f"reviewed assignment `{BUILTIN_PATH.name}` is separate, and freezing an index "
                "is an explicit later step."
            ),
            kind="warn",
        )

    mo.vstack(
        [
            mo.md(
                "# MMAUD clip authoring\n"
                "Create short-clip split assignments interactively, or re-open a saved one. "
                "Creating plans clips with an explicit button press and shows the analysis "
                "below; opening keeps an assignment's saved train/val/test split for all its "
                "recordings. No disk writes and no database build here."
            ),
            mode,
            create_form if mode.value == "create" else open_form,
            status,
            mo.ui.tabs(
                {
                    "Clips": mo.ui.table(clips_df),
                    "Split summary": split_summary_df,
                    "Track diagnostics": mo.vstack(
                        [
                            diag_by_split_df,
                            mo.md("Per recording and split:"),
                            diag_by_recording_df,
                        ]
                    ),
                    "3D tracks": mo.vstack(
                        [
                            recording_select,
                            mo.md(
                                "Tracks use each recording's relative Leica coordinates as "
                                "saved, with no cross-recording frame registration, so the "
                                "All-recordings overlay shows spread in recorded "
                                "coordinates, not one verified common world frame."
                            ),
                            track_figure,
                        ]
                    ),
                }
            ),
            download
            if STATE["manifest"] is not None
            else mo.md("No assignment loaded: nothing to download yet."),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
