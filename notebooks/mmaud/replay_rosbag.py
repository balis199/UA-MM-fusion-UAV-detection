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
    recordings = available_recordings()
    rec_select = mo.ui.dropdown(
        options={p.name: str(p) for p in recordings},
        value=recordings[0].name if recordings else None,
        label="existing recording (.rrd)",
    )
    open_button = mo.ui.run_button(label="open in Rerun")
    mo.vstack(
        [
            mo.hstack([rec_select, open_button]),
            mo.md(
                f"{len(recordings)} recording(s) found at the expected location(s)"
                if recordings
                else "no recordings yet: run scripts/mmaud/build_recording.py --sequence SEQ"
            ),
        ]
    )
    return open_button, rec_select


@app.cell
def _(open_button, rec_select):
    import subprocess

    if open_button.value and rec_select.value:
        # open the existing .rrd in the Rerun viewer (detached, like rr.spawn)
        subprocess.Popen(["rerun", rec_select.value])
    return (subprocess,)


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
