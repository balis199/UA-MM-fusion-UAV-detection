import marimo

__generated_with = "0.25.2"
app = marimo.App()


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _():
    from thesis.mmaud.data import disk_sequences
    from thesis.mmaud.replay import available_recordings, bag_info, sequence_bags
    from thesis.paths import MMAUD_DATA_DIR, join

    return (
        MMAUD_DATA_DIR,
        available_recordings,
        bag_info,
        disk_sequences,
        join,
        sequence_bags,
    )


@app.cell
def _(mo):
    mo.md(r"""
    # MMAUD rosbag replayer

    Recordings (`.rrd`) are built ahead of time with `scripts/mmaud/build_recording.py`
    (long-running, tqdm-tracked) and live at the expected location (`MMAUD_DATA_DIR/replay/`,
    or `outputs/mmaud/` when the external disk is absent). This app only lists what already
    exists there and opens it in the Rerun viewer.
    Playback (play/pause/next/prev frame) is the Rerun viewer's own timeline.
    """)
    return


@app.cell
def _(available_recordings, mo):
    import psutil

    recordings = available_recordings()
    rec_select = mo.ui.dropdown(
        options={p.name: str(p) for p in recordings},
        value=recordings[0].name if recordings else None,
        label="existing recording (.rrd)",
    )
    open_button = mo.ui.run_button(label="open in Rerun")
    build_button = mo.ui.run_button(label="build detail window")
    start_input = mo.ui.number(value=0.0, label="start (s)")
    duration_input = mo.ui.number(value=30.0, label="duration (s)")
    # viewer memory limit: 75% of physical RAM (T11); warn when the recording is bigger
    mem_limit_bytes = int(psutil.virtual_memory().total * 0.75)
    selected = next((p for p in recordings if p.name == rec_select.value), None)
    size_gb = selected.stat().st_size / 1e9 if selected else 0.0
    limit_gb = mem_limit_bytes / 1e9
    warn = (
        f" WARNING: {size_gb:.2f} GB > viewer limit {limit_gb:.1f} GB "
        "(75% of RAM); the viewer will drop the oldest data"
        if size_gb > limit_gb
        else ""
    )
    overview = [p for p in recordings if p.name.endswith("_overview.rrd")]
    detail = [p for p in recordings if not p.name.endswith("_overview.rrd")]
    mo.vstack(
        [
            mo.hstack([rec_select, open_button]),
            mo.md(f"selected: {size_gb:.2f} GB; viewer --memory-limit {limit_gb:.1f} GB{warn}"),
            mo.md(
                f"{len(overview)} overview + {len(detail)} detail recording(s) at the expected "
                "location(s)"
                if recordings
                else "no recordings yet: run scripts/mmaud/build_recording.py --sequence SEQ"
            ),
            mo.hstack([start_input, duration_input, build_button]),
            mo.md(
                "build detail window: needs O3 derived files "
                "(scripts/mmaud/extract_sequence.py --sequence SEQ)"
            ),
        ]
    )
    return (
        build_button,
        duration_input,
        mem_limit_bytes,
        open_button,
        rec_select,
        start_input,
    )


@app.cell
def _(mem_limit_bytes, open_button, rec_select):
    import subprocess

    if open_button.value and rec_select.value:
        # open the existing .rrd in the Rerun viewer (detached, like rr.spawn),
        # with an explicit memory limit so big recordings do not OOM the viewer
        subprocess.Popen(
            ["rerun", "--memory-limit", f"{mem_limit_bytes / 1e9:.1f}GB", rec_select.value]
        )
    return (subprocess,)


@app.cell
def _(build_button, duration_input, start_input):
    import time

    from thesis.mmaud.data import get_sequence
    from thesis.mmaud.record_derived import record_detail
    from thesis.paths import MMAUD_DATA_DIR

    if build_button.value:
        seq = get_sequence()
        out = (
            Path(MMAUD_DATA_DIR)
            / "replay"
            / f"{seq}_detail_{start_input.value:.0f}s_{duration_input.value:.0f}s.rrd"
        )
        t0 = time.perf_counter()
        record_detail(seq, start_input.value, duration_input.value, out)
        print(f"detail recording -> {out} in {time.perf_counter() - t0:.1f} s")
    return (Path,)


@app.cell
def _(MMAUD_DATA_DIR, bag_info, disk_sequences, join, mo, sequence_bags):
    seqs = disk_sequences()
    seq = seqs[0] if seqs else None
    if seq is None:
        _ = mo.md(f"no disk-ok sequences under `{MMAUD_DATA_DIR}`: connect D:\\MMAUD")
    else:
        bags = sequence_bags(seq)
        all_bags = bags["rosbag"] + bags["ground_truth"]
        topic_options = sorted(
            {t for b in all_bags for t in bag_info(join(MMAUD_DATA_DIR, b))["topics"]}
        )
        for bag, status in bags["skipped"]:
            print(f"SKIP {bag}: {status}")
        _ = mo.md(
            f"to build a recording, run e.g.:\n\n"
            f"```bash\nuv run python scripts/mmaud/build_recording.py --sequence {seq} "
            f"--image-scale 0.25 --point-stride 100\n```\n\n"
            f"**{seq}**: {len(all_bags)} bag(s) on disk, topics: {', '.join(topic_options)}"
        )


if __name__ == "__main__":
    app.run()
