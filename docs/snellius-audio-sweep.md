# Run the MMAUD audio sweep on Snellius

The [Slurm array](../scripts/mmaud/train_audio_sweep.sbatch) runs ten experiments of ten epochs each, one at a time, at batch size 32. Sync the code with Git and use MobaXterm SFTP only for data and results.

## 1. Commit on Windows and sync Snellius

From the Windows repo on `Audio-models`, check that the staged files are the sweep launcher, its three new JSON configs, and this runbook. Leave unrelated work out of the commit.

```powershell
git diff --cached --name-only
git commit -m "Add Snellius audio sweep"
git push origin Audio-models
git rev-parse --short HEAD
```

After the push succeeds, note the commit hash. In your saved MobaXterm Snellius session, check the cluster checkout:

```bash
cd "$HOME/UA-MM-fusion-UAV-detection"
git status --short --branch
```

If there are local edits, inspect them before syncing. From a clean checkout:

```bash
git switch Audio-models &&
  git pull --ff-only origin Audio-models &&
  git rev-parse --short HEAD
```

Continue only if the hash matches the commit you pushed from Windows. You do not need to upload any scripts or configs.

## 2. Stage data with MobaXterm SFTP

Create the data directory and print the full path for the SFTP pane:

```bash
export MMAUD_DATA_DIR="${MMAUD_DATA_DIR:-/scratch-shared/$USER/MMAUD}"
mkdir -p "$MMAUD_DATA_DIR/indexes"
printf '%s\n' "$MMAUD_DATA_DIR"
```

In the data directory, keep the old and new SQLite files separate:

| Windows source | Destination under `MMAUD_DATA_DIR` |
|---|---|
| `D:\MMAUD\indexes\mmaud-sectioned-short-clips-v1.db` | `indexes/mmaud-sectioned-short-clips-v1.db` |
| `D:\MMAUD\index.db` | `indexes/short-clips-v1.db` |

If the verified old DB is already staged as `index.db` at the data root, copy it instead of transferring it again:

```bash
cp -n "$MMAUD_DATA_DIR/index.db" "$MMAUD_DATA_DIR/indexes/short-clips-v1.db"
```

Keep the 20 WAVs already staged for `Avata`, `M300`, `Mavic2`, `Mavic3`, and `Pham4` under their matching `derived/<sequence>/audio/` paths. Add any missing WAVs through SFTP. You do not need Parquet or raw bags for these runs.

## 3. Sync the Linux environment and check the staged files

```bash
srun -p rome -c 16 -t 00:20:00 "$HOME/.local/bin/uv" sync --python 3.13 --no-dev
bash -n scripts/mmaud/train_audio_sweep.sbatch
.venv/bin/python - <<'PY'
from pathlib import Path
from thesis.mmaud.audio_experiment_config import prepare_audio_index, read_audio_config

for name in ("audio-online.json", "tame-log-mel-old-split.json"):
    settings = read_audio_config(Path(name))["dataset"]
    print(prepare_audio_index(settings))
PY
find "$MMAUD_DATA_DIR/derived" -type f -name '*.wav' | wc -l
```

Both index checks should print a path without errors. The WAV count should be at least 20; check the five sequence folders if the files have not been used on the cluster before. Repeat the `export` in step 2 if you reconnect and use a nondefault data root.

## 4. Run the one-epoch pilots

Pilot AV-DTEC v2, AV-FDTI v2, and TAME on both splits. This checks CUDA and batch size 32, reads real training and validation examples, and measures wall time without committing to ten epochs.

```bash
pilot=$(sbatch --parsable --array=3-5,10%1 --time=00:45:00 scripts/mmaud/train_audio_sweep.sbatch 1)
pilot=${pilot%%;*}
printf 'Pilot array: %s\n' "$pilot"
squeue -j "$pilot"
sacct -j "$pilot" --format=JobID,State,Elapsed,ExitCode
```

Wait for the four tasks to report `COMPLETED` and `0:0`. If one fails, inspect `mmaud-audio-sweep-ARRAY_ID_TASK_ID.out` before submitting the sweep. If batch size 32 runs out of GPU memory, retry on a larger partition without changing the batch size.

## 5. Submit all ten runs

Estimate the per-task limit from ten times the slowest pilot's elapsed time, plus a margin. The launcher defaults to two hours per task. If you had to switch GPU partitions for the pilots, add the same `--partition` override here.

```bash
read -r -p 'Wall time per task (HH:MM:SS): ' walltime
job=$(sbatch --parsable --time="$walltime" scripts/mmaud/train_audio_sweep.sbatch)
job=${job%%;*}
printf 'Sweep array: %s\n' "$job"
```

## 6. Monitor and collect results

```bash
squeue -j "$job"
sacct -j "$job" --format=JobID,State,Elapsed,ExitCode
ls -1 "$HOME/mmaud-runs/sweep-$job"
```

Tail a task's log once the task starts, for example `tail -f "mmaud-audio-sweep-${job}_1.out"`. If you reconnect, set `job` to the array ID printed at submission. A completed run should have `config.json`, ten `metrics.jsonl` rows, and `best.pt`. Use SFTP to copy the results and resolved `uv.lock` back to Windows.

Compare best and epoch-10 validation mean 3D error, train/validation gap, per-axis error and bias, and elapsed time. The sectioned tasks should share the same train and validation hashes and counts (2,880/582). Old-split TAME should have 3,350/816. Compare the two TAME log-mel runs for split sensitivity; the older AV-DTEC v1 and AV-FDTI v1 CPU runs are historical context, not timing controls. Leave the test split untouched.
