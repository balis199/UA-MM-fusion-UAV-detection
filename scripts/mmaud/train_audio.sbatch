#!/bin/bash
#SBATCH --job-name=mmaud-audio
#SBATCH --partition=gpu_mig
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=9
#SBATCH --time=00:20:00
#SBATCH --output=mmaud-audio-%j.out

set -euo pipefail

epochs="${1:?pass the epoch count}"
model="${2:-av-dtec}"
export MMAUD_DATA_DIR="${MMAUD_DATA_DIR:-/scratch-shared/$USER/MMAUD}"
test -r "$MMAUD_DATA_DIR/index.db" || {
    echo "Missing readable index: $MMAUD_DATA_DIR/index.db" >&2
    exit 1
}

.venv/bin/python -u scripts/mmaud/train_audio.py \
    --config configs/mmaud/audio-online.json \
    --epochs "$epochs" --model "$model" \
    --batch-size 32 --lr 0.0001 --seed 42 --device cuda --progress \
    --run-dir "$HOME/mmaud-runs/$model-online-$SLURM_JOB_ID"
