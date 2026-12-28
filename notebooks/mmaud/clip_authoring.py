"""Author MMAUD short-clip split assignments interactively: configure, press
**Create clips** (explicit action; nothing is planned on edit), inspect the
analysis, download the draft JSON, and optionally save a copy into the central
assignments folder (**Save** is an explicit button press that never overwrites).
Or open a saved assignment (the built-in reviewed one or a centrally saved JSON
from the dropdown, or an uploaded earlier draft) without replanning. Saved
train/val/test assignments are kept as-is; only buildable V1 entries are
previewed, and additional recordings are marked as not indexed.

Creation offers recording groups V1, V2/V3, ALL, or a Custom multiselect of
individual recordings. Notebook authoring plans any group; the SQLite trainer
index remains V1-only.
Four planning strategies exist on the Create form: **Short clips** (the default
short-clip planner, where clip length and JSON clip overrides apply),
**Sections** (fixed per-split section counts that apply to every recording size,
with no forced 1/1/1 fallback for short recordings), **Sectioned short clips**
(sections are planned per split first, then each section is cut into fixed-length
short clips that inherit the section's split and never cross a section boundary;
section counts and clip length both apply), and **FDTI-50 repeats** (50
equal-count repeats per recording, contiguous 70/15/15 train/val/test within
each repeat, and audio windows allowed to cross split boundaries).
Uses `thesis.mmaud.clip_authoring.create_assignment` / `preview_assignment`.
Preview, download and save are available only after the V1 builder preflight
passes. Nothing is written to disk and no database is built here; freezing an
index is a separate explicit step. All interactive controls and the analysis
live in the single dashboard output of the last cell; earlier cells only compute
and keep their outputs suppressed. Each submission revalidates current inputs,
while render and tab changes stay outside the computation cell."""

import marimo

__generated_with = "0.25.2"
app = marimo.App()


@app.cell
def _():
    import hashlib
    import json
    from pathlib import Path

    import marimo as mo
    import numpy as np
    import pandas as pd
    import plotly.graph_objects as go

    from thesis.mmaud.clip_paths import CANONICAL_CLIP_MANIFEST
    from thesis.paths import MMAUD_DATA_DIR

    try:
        from thesis.mmaud.clip_authoring import (
            RECORDING_GROUPS,
            create_assignment,
            preview_assignment,
        )

        CLIP_AUTHORING_ERROR = ""
    except ImportError as exc:
        RECORDING_GROUPS = {}
        create_assignment = preview_assignment = None
        CLIP_AUTHORING_ERROR = f"thesis.mmaud.clip_authoring is not importable: {exc}"
    from thesis.mmaud import index_clips as _index_clips
    from thesis.mmaud.clipping import DISTRIBUTED_SECTIONS, NS_PER_S, SPLITS
    from thesis.mmaud.index import V1_SEQUENCES
    from thesis.mmaud.short_clips import ShortClipConfig

    # save/dropdown backend lands in the storage lane; degrade until then
    CLIP_ASSIGNMENTS_DIR = getattr(_index_clips, "CLIP_ASSIGNMENTS_DIR", None)
    save_clip_assignment = getattr(_index_clips, "save_clip_assignment", None)
    available_assignment_name = getattr(_index_clips, "available_assignment_name", None)

    return (
        CLIP_ASSIGNMENTS_DIR,
        CLIP_AUTHORING_ERROR,
        available_assignment_name,
        DISTRIBUTED_SECTIONS,
        MMAUD_DATA_DIR,
        NS_PER_S,
        Path,
        RECORDING_GROUPS,
        CANONICAL_CLIP_MANIFEST,
        SPLITS,
        ShortClipConfig,
        V1_SEQUENCES,
        create_assignment,
        go,
        hashlib,
        json,
        mo,
        np,
        pd,
        preview_assignment,
        save_clip_assignment,
    )


@app.cell
def _():
    SPLIT_COLORS = {"train": "#009E73", "val": "#E69F00", "test": "#0072B2"}
    return (SPLIT_COLORS,)


@app.cell
def _(ShortClipConfig, hashlib, json):
    def manifest_fingerprint(manifest) -> str:
        """SHA256 over canonical JSON; identifies the exact manifest a save form was built for."""
        if manifest is None:
            return ""
        blob = json.dumps(
            manifest,
            sort_keys=True,
            default=lambda obj: obj.item() if hasattr(obj, "item") else str(obj),
        )
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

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
        if values.get("strategy") == "fdti_50_repeats":
            split_fractions = {"train": 0.70, "val": 0.15, "test": 0.15}
        else:
            split_fractions = {
                "train": values["train_pct"] / 100.0,
                "val": values["val_pct"] / 100.0,
                "test": values["test_pct"] / 100.0,
            }
        config = ShortClipConfig(
            split_fractions=split_fractions,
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

    return (
        config_from_form,
        download_filename,
        manifest_fingerprint,
        read_manifest_bytes,
    )


@app.cell
def _(
    CLIP_AUTHORING_ERROR,
    MMAUD_DATA_DIR,
    RECORDING_GROUPS,
    SPLITS,
    Path,
    config_from_form,
    create_assignment,
    preview_assignment,
    read_manifest_bytes,
    reviewed_path,
):
    def compute_state(mode_value, create_values, open_values, data_root=None) -> dict:
        """Run Create or Load and validate the current derived inputs."""
        # an explicit None override must mean "default data root", not Path(None)
        data_root = MMAUD_DATA_DIR if data_root is None else data_root
        values = create_values if mode_value == "create" else open_values
        state = {
            "manifest": None,
            "rows": [],
            "timelines": {},
            "not_indexed": [],
            "buildable": False,
            "kind": "",
            "source": "",
            "error": "",
        }
        if values is None:
            state["source"] = "none"
        elif create_assignment is None or preview_assignment is None:
            state["error"] = CLIP_AUTHORING_ERROR
        else:
            kind = ""
            source = ""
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
                    elif strategy == "fdti_50_repeats":
                        manifest = create_assignment(
                            config,
                            recordings,
                            data_root=data_root,
                            fdti_repeats=True,
                        )
                        kind, source = (
                            "draft",
                            f"FDTI-50 repeats plan, {len(recordings)} recording(s)",
                        )
                    else:
                        manifest = create_assignment(config, recordings, data_root=data_root)
                        kind, source = "draft", f"form settings, {len(recordings)} recording(s)"
                else:
                    choice = open_values.get("source")
                    if choice == "upload":
                        uploaded = open_values.get("upload") or ()
                        if not uploaded:
                            raise ValueError(
                                "choose a previously created assignment JSON to upload"
                            )
                        data, name, kind = uploaded[0].contents, uploaded[0].name, "draft"
                    else:
                        # exact Path enumerated by the dropdown, never a user-typed string
                        path = Path(choice)
                        if not path.is_file():
                            raise FileNotFoundError(f"assignment not found at {path}")
                        data, name = path.read_bytes(), path.name
                        kind = (
                            "builtin"
                            if reviewed_path is not None
                            and path.resolve() == reviewed_path.resolve()
                            else "draft"
                        )
                    source = name
                    manifest = read_manifest_bytes(data, name)
                state["kind"], state["source"] = kind, source
                rows, timelines, not_indexed = preview_assignment(manifest, data_root=data_root)
                state.update(
                    manifest=manifest,
                    rows=rows,
                    timelines=timelines,
                    not_indexed=not_indexed,
                    buildable=True,
                )
            except Exception as exc:  # any input/data problem must show, not crash
                state["manifest"] = None
                state["rows"] = []
                state["timelines"] = {}
                state["not_indexed"] = []
                state["buildable"] = False
                state["error"] = f"{type(exc).__name__}: {exc}"
        return state

    return (compute_state,)


@app.cell
def _(mo):
    refresh_saved = mo.ui.button(
        label="Refresh saved list",
        tooltip="Re-scan the central assignments folder for the Open dropdown",
    )
    return (refresh_saved,)


@app.cell
def _(CLIP_ASSIGNMENTS_DIR, Path, CANONICAL_CLIP_MANIFEST, refresh_saved):
    reviewed_path = CANONICAL_CLIP_MANIFEST

    # dropdown label -> exact Path (or the "upload" sentinel); loading joins no user strings
    saved_options = {}
    if reviewed_path is not None and reviewed_path.is_file():
        saved_options[f"reviewed: {reviewed_path.name}"] = str(reviewed_path)
    if CLIP_ASSIGNMENTS_DIR is not None:
        folder = Path(CLIP_ASSIGNMENTS_DIR)
        if folder.is_dir():
            for path in sorted(folder.glob("*.json")):
                if reviewed_path is None or path.resolve() != reviewed_path.resolve():
                    saved_options[f"{path.name} (saved)"] = str(path)
    saved_options["Upload a JSON file"] = "upload"
    _ = refresh_saved.value  # re-enumerates this cell when the button is pressed
    return reviewed_path, saved_options


@app.cell
def _(DISTRIBUTED_SECTIONS, RECORDING_GROUPS, V1_SEQUENCES, mo, saved_options):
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

            **Planning**

            **Planning strategy**

            Choose one rule. Short clips cuts fixed-length clips using the split fractions and optional JSON overrides. Sections creates the requested per-split sections without short-clip subdivision. Sectioned short clips cuts fixed-length clips inside each section, preserving its split and boundaries. FDTI-50 repeats creates 50 equal-count repeats per recording, with contiguous 70/15/15 train/val/test splits within each repeat and audio windows allowed to cross split boundaries.

            {strategy}

            **Recordings**

            **Recording group**

            Choose a preset to plan all its recordings, or Custom to use the selection below. Notebook authoring supports every group; the SQLite trainer index remains V1-only.

            {group}

            **Custom recordings**

            Select one or more recordings. Used only when Recording group is Custom; ignored for preset groups.

            {recordings}

            **Section counts**

            **Train sections**

            Number of training sections per recording. Used only by Sections and Sectioned short clips. Short recordings are not forced to a 1/1/1 fallback.

            {train_sections}

            **Validation sections**

            Number of validation sections per recording. Used only by Sections and Sectioned short clips.

            {val_sections}

            **Test sections**

            Number of test sections per recording. Used only by Sections and Sectioned short clips.

            {test_sections}

            **Split fractions**

            **Train split (%)**

            Training percentage used only by Short clips, Sections, and Sectioned short clips. The three values must total 100. FDTI-50 repeats always uses 70%.

            {train_pct}

            **Validation split (%)**

            Validation percentage used only by Short clips, Sections, and Sectioned short clips. The three values must total 100. FDTI-50 repeats always uses 15%.

            {val_pct}

            **Test split (%)**

            Test percentage used only by Short clips, Sections, and Sectioned short clips. The three values must total 100. FDTI-50 repeats always uses 15%.

            {test_pct}

            **Clip timing**

            **Clip length (seconds)**

            Target duration for fixed-length clips. Used only by Short clips and Sectioned short clips.

            {clip_length_s}

            **Minimum unlike-split gap (seconds)**

            Minimum unassigned time between retained clips with different split labels. Used only by Short clips, Sections, and Sectioned short clips.

            {min_gap_s}

            **Context lookback (seconds)**

            Required lookback inside a clip before a ground-truth moment can be eligible. Used only by Short clips, Sections, and Sectioned short clips.

            {context_s}

            **Sensor eligibility**

            **RGB maximum frame age (ms)**

            Maximum age of the most recent RGB frame required at each eligible moment.

            {rgb_max_age_ms}

            **Audio window (ms)**

            Lookback window for audio packets at each eligible moment. FDTI-50 repeats allows this window to cross split boundaries.

            {audio_window_ms}

            **Minimum audio channels**

            Number of the four audio channels that must contain packets in the window; 0 disables the audio requirement.

            {min_audio_channels}

            **Maximum audio packet gap (seconds)**

            Largest tolerated packet gap within the audio window.

            {audio_max_gap_s}

            **Disable audio packet-gap limit**

            Set the maximum packet gap to None while retaining the audio window and channel requirement.

            {audio_gap_off}

            **LiDAR maximum cloud age (ms)**

            Maximum age of the most recent LiDAR cloud required at each eligible moment.

            {lidar_max_age_ms}

            **Minimum LiDAR sensors**

            Number of the two LiDAR sensors that must meet the age limit; 0 disables the LiDAR requirement.

            {min_lidar_sensors}

            **GT outages**

            **Hard GT outage step factor**

            A Leica gap is a hard outage when it exceeds this multiple of the median positive GT step.

            {gt_gap_factor}

            **Hard GT outage floor (seconds)**

            Minimum outage threshold. The effective threshold is the larger of this floor and the factor-based threshold.

            {gt_gap_min_s}

            **Overrides**

            **Clip overrides (JSON)**

            Optional object mapping a Short clips `clip_id` to `train`, `val`, `test`, or `drop`. Used only by Short clips.

            {overrides_json}
            """
        )
        .batch(
            strategy=mo.ui.radio(
                options={
                    "Short clips": "short_clips",
                    "Sections": "sections",
                    "Sectioned short clips": "sectioned_short_clips",
                    "FDTI-50 repeats": "fdti_50_repeats",
                },
                value="Short clips",
                inline=False,
            ),
            group=mo.ui.radio(
                options=["V1", "V2/V3", "ALL", "Custom"],
                value="V1",
                inline=False,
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
            audio_gap_off=mo.ui.checkbox(value=False, label="Disable audio packet-gap limit"),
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
            **Open a saved assignment** (saved train/val/test assignments are kept and nothing is replanned; preview covers buildable V1 entries and marks additional recordings as not indexed)

            Reviewed and centrally saved assignments come from the dropdown (loading only reads the file; press **Refresh saved list** after saving a new one). Pick **Upload a JSON file** for an earlier draft that was never saved centrally.

            {source}

            {upload}
            """
        )
        .batch(
            source=mo.ui.dropdown(
                options=saved_options,
                value=next(iter(saved_options)),
                label="Assignment",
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
def _(
    CLIP_ASSIGNMENTS_DIR,
    STATE,
    available_assignment_name,
    download_filename,
    manifest_fingerprint,
    mo,
    Path,
    refresh_saved,
):
    # rebuilt on every STATE change, so a submitted value can never outlive the
    # manifest it was entered for; save_fingerprint double-checks that pairing
    _ = STATE["source"], STATE["manifest"]
    buildable = STATE["buildable"]
    save_fingerprint = manifest_fingerprint(STATE["manifest"]) if buildable else ""
    _ = refresh_saved.value
    suggested_name = download_filename(STATE).removesuffix(".json") if buildable else ""
    if buildable and available_assignment_name is not None:
        suggested_name = available_assignment_name(
            suggested_name, directory=Path(CLIP_ASSIGNMENTS_DIR)
        )
    save_form = (
        mo.md(
            r"""
            Save a copy of the currently loaded assignment into the central assignments folder under a new name. This is an explicit write: it never overwrites an existing file and never touches the built-in reviewed assignment or the current trainer index.

            {name}
            """
        )
        .batch(
            name=mo.ui.text(
                label="File name (without .json)",
                value=suggested_name,
                full_width=True,
            )
        )
        .form(submit_button_label="Save to central assignments folder", bordered=True)
        if buildable
        else None
    )
    return save_form, save_fingerprint


@app.cell
def _(STATE, manifest_fingerprint, mo, save_clip_assignment, save_form, save_fingerprint):
    if (
        save_form is not None
        and save_form.value
        and STATE["buildable"]
        and save_clip_assignment is not None
        and STATE["manifest"] is not None
        and save_fingerprint == manifest_fingerprint(STATE["manifest"])
    ):
        try:
            saved_at = save_clip_assignment(
                str(save_form.value.get("name") or ""), STATE["manifest"]
            )
            save_status = mo.callout(
                mo.md(
                    f"Saved `{saved_at.name}` in the central assignments folder; nothing "
                    "existing was overwritten. Switch to Open mode and press **Refresh "
                    "saved list** to pick it from the dropdown."
                ),
                kind="success",
            )
        except Exception as exc:  # invalid name, no-overwrite conflict, backend problem
            save_status = mo.callout(
                mo.md(f"**Could not save**: {type(exc).__name__}: {exc}"),
                kind="danger",
            )
    else:
        save_status = mo.md("")
    return (save_status,)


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
def _(RECORDING_GROUPS, STATE, mo):
    track_recordings = sorted({row["recording"] for row in STATE["rows"]})
    # group options reuse the pooled rendering path with a RECORDING_GROUPS filter
    recording_select = mo.ui.dropdown(
        options=[
            "All recordings",
            *(f"All {group}" for group in ("V1", "V2/V3") if RECORDING_GROUPS.get(group)),
            *(track_recordings or ["(no clips loaded)"]),
        ],
        value=track_recordings[0] if track_recordings else "All recordings",
        label="Recording (3D relative Leica tracks)",
    )
    return (recording_select,)


@app.cell
def _(RECORDING_GROUPS, SPLIT_COLORS, STATE, go, mo, np, recording_select):
    value = recording_select.value
    if value.startswith("All ") and value[4:] in RECORDING_GROUPS and value != "All recordings":
        group_key = value[4:]
        in_group = set(RECORDING_GROUPS[group_key])
        selected_rows = [row for row in STATE["rows"] if row["recording"] in in_group]
    elif value == "All recordings":
        group_key = ""
        selected_rows = STATE["rows"]
    else:
        group_key = ""
        selected_rows = [row for row in STATE["rows"] if row["recording"] == value]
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
        n_scoped = len({row["recording"] for row in selected_rows})
        if value == "All recordings":
            scope = f"all recordings ({n_scoped})"
        elif group_key:
            scope = f"{group_key} group ({n_scoped})"
        else:
            scope = value
        track_figure.update_layout(
            title=(
                f"{scope}: relative Leica tracks colored by split; "
                "recordings are not registered to a common frame"
            ),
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
        _reason = (
            f"no clips for {value} in the loaded assignment"
            if value != "All recordings"
            else "no clips to draw: create or load an assignment first"
        )
        track_figure = mo.md(f"Nothing to draw: {_reason}.")
    return (track_figure,)


@app.cell
def _(NS_PER_S, SPLIT_COLORS, go):
    GAP_COLOR = "#CC79A7"
    OUTAGE_COLOR = "#404040"

    def timeline_figure(timelines: dict, rows: list) -> go.Figure:
        """One horizontal row per recording: split-colored clip bars over the subtle
        recording extent, unassigned unlike-split gaps as pink bands, and Leica
        outages as dark hatched bands on top (so a gap overlapping an outage stays
        readable). x is elapsed seconds from each recording's own extent start."""
        clips_by_recording = {}
        for row in rows:
            if row["recording"] in timelines:
                clips_by_recording.setdefault(row["recording"], []).append(row)
        recordings = sorted(timelines)
        extent = {"bases": [], "widths": [], "ys": [], "data": []}
        gaps = {"bases": [], "widths": [], "ys": [], "data": []}
        outages = {"bases": [], "widths": [], "ys": [], "data": []}
        clips = {split: {"bases": [], "widths": [], "ys": [], "data": []} for split in SPLIT_COLORS}

        def elapsed_ns(value, origin):
            return (int(value) - origin) / NS_PER_S

        for recording in recordings:
            timeline = timelines[recording]
            bounds = timeline.get("extent_ns")
            if not bounds:
                continue
            origin = int(bounds[0])

            duration_s = elapsed_ns(bounds[1], origin)
            extent["bases"].append(0.0)
            extent["widths"].append(duration_s)
            extent["ys"].append(recording)
            extent["data"].append([recording, duration_s])
            for key, bucket in (("outages_ns", outages), ("split_gaps_ns", gaps)):
                for start, end in timeline.get(key) or ():
                    base, top = elapsed_ns(start, origin), elapsed_ns(end, origin)
                    bucket["bases"].append(base)
                    bucket["widths"].append(max(top - base, 0.0))
                    bucket["ys"].append(recording)
                    bucket["data"].append([base, top])
            ordered = sorted(
                clips_by_recording.get(recording, ()), key=lambda item: int(item["start_ns"])
            )
            for row in ordered:
                split = row["split"]
                if split not in clips:
                    continue
                base, top = elapsed_ns(row["start_ns"], origin), elapsed_ns(row["end_ns"], origin)
                clips[split]["bases"].append(base)
                clips[split]["widths"].append(max(top - base, 0.0))
                clips[split]["ys"].append(recording)
                clips[split]["data"].append(
                    [recording, row["clip_id"], split, base, top, max(top - base, 0.0)]
                )

        figure = go.Figure()
        seen = set()

        def add_bars(name, bucket, color, opacity, pattern, thickness, hovertemplate):
            if not bucket["bases"]:
                return
            figure.add_trace(
                go.Bar(
                    base=bucket["bases"],
                    x=bucket["widths"],
                    y=bucket["ys"],
                    orientation="h",
                    offset=0,
                    width=thickness,
                    name=name,
                    legendgroup=name,
                    showlegend=name not in seen,
                    marker={
                        "color": color,
                        "opacity": opacity,
                        "line": {"width": 0.5, "color": "#ffffff"},
                        "pattern": {"shape": pattern},
                    },
                    customdata=bucket["data"],
                    hovertemplate=hovertemplate,
                )
            )
            seen.add(name)

        add_bars(
            "recording extent",
            extent,
            "#d9d9d9",
            1.0,
            "",
            0.9,
            "%{customdata[0]}<br>extent 0 to %{customdata[1]:.2f} s<extra></extra>",
        )
        for split in SPLIT_COLORS:
            add_bars(
                f"clip: {split}",
                clips[split],
                SPLIT_COLORS[split],
                1.0,
                "",
                0.62,
                "%{customdata[0]} / %{customdata[1]} (%{customdata[2]})"
                "<br>start %{customdata[3]:.2f} s, end %{customdata[4]:.2f} s"
                ", duration %{customdata[5]:.2f} s<extra></extra>",
            )
        add_bars(
            "unassigned gap (unlike splits)",
            gaps,
            GAP_COLOR,
            0.55,
            "/",
            0.8,
            "unassigned interval between unlike-split clips"
            "<br>start %{customdata[0]:.2f} s, end %{customdata[1]:.2f} s<extra></extra>",
        )
        add_bars(
            "Leica outage",
            outages,
            OUTAGE_COLOR,
            0.45,
            "x",
            0.95,
            "Leica GT outage (no valid labels)"
            "<br>start %{customdata[0]:.2f} s, end %{customdata[1]:.2f} s<extra></extra>",
        )
        figure.update_layout(
            barmode="overlay",
            height=min(660, 120 + 38 * max(len(recordings), 1)),
            xaxis={
                "title": {"text": "elapsed since recording extent start (s)"},
                "rangemode": "tozero",
            },
            yaxis={
                "categoryorder": "array",
                "categoryarray": recordings,
                "autorange": "reversed",
            },
            legend={"orientation": "h", "yanchor": "bottom", "y": 1.0, "x": 0},
            margin={"l": 10, "r": 10, "t": 40, "b": 10},
        )
        return figure

    return (timeline_figure,)


@app.cell
def _(STATE, mo, timeline_figure):
    if not STATE["buildable"]:
        timeline_view = mo.callout(
            mo.md("Create or load a buildable assignment to see its clip timeline."),
            kind="neutral",
        )
    elif not STATE["timelines"]:
        timeline_view = mo.callout(
            mo.md("No V1 timeline data is available for this assignment."),
            kind="warn",
        )
    else:
        timeline_view = mo.vstack(
            [
                mo.md(
                    "One row per recording; x is elapsed seconds from that recording's "
                    "extent start (subtle base bar). Bands between unlike-split clips are "
                    "actual unassigned intervals, **not** guaranteed safety buffers: they "
                    "can include unassigned fragments and overlap a Leica outage, which is "
                    "drawn on top as a dark hatched band."
                ),
                timeline_figure(STATE["timelines"], STATE["rows"]),
            ]
        )
    return (timeline_view,)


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
        disabled=not STATE["buildable"],
        label="Download assignment JSON",
    )
    return (download,)


@app.cell
def _(
    STATE,
    clips_df,
    create_form,
    diag_by_recording_df,
    diag_by_split_df,
    download,
    mode,
    mo,
    open_form,
    refresh_saved,
    reviewed_path,
    save_clip_assignment,
    save_form,
    save_status,
    recording_select,
    split_summary_df,
    timeline_view,
    track_figure,
):
    action = "create" if mode.value == "create" else "load"
    scope_note = ""
    if STATE["not_indexed"]:
        scope_note = (
            " Preview and V1 index builds exclude these additional recordings (not indexed): "
            f"{', '.join(STATE['not_indexed'])}. V1 subsets can be built with `--sequences` "
            "and `--db`; no V2/V3 index is required. Download/save keeps the full JSON."
        )
    if STATE["error"]:
        source = f" `{STATE['source']}`" if STATE["source"] else ""
        status = mo.callout(
            mo.md(
                f"**Cannot {action} a buildable assignment{source}**: {STATE['error']}<br>"
                "Fix the reported manifest or derived input and submit again. No preview, "
                "download, or save is available."
            ),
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
                f"Built-in reviewed assignment `{STATE['source']}`, "
                f"{len(STATE['rows'])} V1 clips. Its saved train/val/test assignments are "
                f"shown as-is (read-only view).{scope_note}"
            ),
            kind="warn" if scope_note else "success",
        )
    else:
        status = mo.callout(
            mo.md(
                f"Assignment from {STATE['source']}: {len(STATE['rows'])} V1 clips. "
                "Download it below, or give it a name to save a copy centrally. The reviewed "
                f"assignment `{reviewed_path.name}` is separate, and freezing an index "
                f"is an explicit later step.{scope_note}"
            ),
            kind="warn",
        )

    mode_area = create_form if mode.value == "create" else mo.vstack([open_form, refresh_saved])
    tail = [download] if STATE["buildable"] else []
    if STATE["buildable"]:
        tail.append(
            mo.vstack(
                [
                    save_form
                    if save_clip_assignment is not None
                    else mo.md(
                        "Central saving is unavailable: `save_clip_assignment` is not "
                        "importable from `thesis.mmaud.index_clips` yet; Download still works."
                    ),
                    save_status,
                ]
            )
        )

    preview_tabs = None
    if STATE["buildable"]:
        preview_tabs = mo.ui.tabs(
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
                            "All-recordings and group overlays show spread in recorded "
                            "coordinates, not one verified common world frame."
                        ),
                        track_figure,
                    ]
                ),
                "Timeline": timeline_view,
            }
        )
    mo.vstack(
        [
            mo.md(
                "# MMAUD clip authoring\n"
                "Create short-clip split assignments interactively, or re-open a saved one "
                "from the central assignments dropdown. Creating plans clips with an explicit "
                "button press and shows the analysis below; opening keeps saved splits and "
                "previews only buildable V1 entries. Saving a draft into the "
                "central assignments folder is a separate explicit button press that never "
                "overwrites an existing file. No other disk writes and no database build here."
            ),
            mode,
            mode_area,
            status,
            *([preview_tabs] if preview_tabs is not None else []),
            *tail,
        ]
    )
    return


if __name__ == "__main__":
    app.run()
