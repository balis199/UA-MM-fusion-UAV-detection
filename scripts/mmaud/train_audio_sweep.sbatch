#!/bin/bash
#SBATCH --job-name=mmaud-audio-sweep
#SBATCH --partition=gpu_mig
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=9
#SBATCH --time=02:00:00
#SBATCH --array=1-10%1
#SBATCH --output=mmaud-audio-sweep-%A_%a.out

set -euo pipefail

if [[ $# -gt 1 ]]; then
    echo "usage: sbatch $0 [epochs]" >&2
    exit 2
fi
epochs="${1:-10}"
if [[ ! "$epochs" =~ ^[1-9][0-9]*$ ]]; then
    echo "epoch count must be a positive integer: $epochs" >&2
    exit 2
fi
export MMAUD_DATA_DIR="${MMAUD_DATA_DIR:-/scratch-shared/$USER/MMAUD}"

config="configs/mmaud/audio-online.json"
model_args=()
case "$SLURM_ARRAY_TASK_ID" in
    1) model_args=(--model av-dtec); label="av-dtec-v1-online-log-mel" ;;
    2) model_args=(--model av-fdti); label="av-fdti-v1-online-log-mel" ;;
    3) model_args=(--model av-dtec-v2); label="av-dtec-v2-online-min-max" ;;
    4) model_args=(--model av-fdti-v2); label="av-fdti-v2-online-min-max" ;;
    5) config="configs/mmaud/tame-log-mel.json"; label="tame-online-log-mel" ;;
    6) config="configs/mmaud/tame-original.json"; label="tame-online-min-max" ;;
    7) config="configs/mmaud/audio-dtec-v2-log-mel.json"; label="av-dtec-v2-online-log-mel" ;;
    8) config="configs/mmaud/audio-centered.json"; model_args=(--model av-dtec); label="av-dtec-v1-centered-log-mel" ;;
    9) config="configs/mmaud/audio-fdti-v2-log-mel.json"; label="av-fdti-v2-online-log-mel" ;;
    10) config="configs/mmaud/tame-log-mel-old-split.json"; label="tame-old-split-log-mel" ;;
    *) echo "unsupported array task: $SLURM_ARRAY_TASK_ID" >&2; exit 2 ;;
esac
printf -v task_id "%02d" "$SLURM_ARRAY_TASK_ID"
run_dir="$HOME/mmaud-runs/sweep-$SLURM_ARRAY_JOB_ID/$task_id-$label"

.venv/bin/python -u scripts/mmaud/train_audio.py \
    --config "$config" \
    --epochs "$epochs" \
    --batch-size 32 --num-workers 8 --seed 42 --lr 0.0001 --device cuda \
    "${model_args[@]}" \
    --run-dir "$run_dir"
