#!/bin/bash
#SBATCH --job-name=flowspec_manip_cal
#SBATCH --partition=compute
#SBATCH --gres=gpu:rtx_5090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
set -Eeuo pipefail
cd /cluster/home/yjy/FlowSpec
source scripts/env.sh
hostname
nvidia-smi
RUN="$1"
DEMO="$FLOWSPEC_DATA/artifacts/libero_demo"
VENV="$FLOWSPEC_DATA/environments/flowspec_libero_demo"
MODEL="$FLOWSPEC_DATA/checkpoints/smolvla_libero"
OUT="$RUN/manipulation_calibration"
mkdir -p "$OUT"
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$FLOWSPEC_HOME:${PYTHONPATH:-}"
for ARM in eager graph specialized max_autotune; do
    export TORCHINDUCTOR_CACHE_DIR="$OUT/cache_${ARM}_${SLURM_JOB_ID}"
    mkdir -p "$TORCHINDUCTOR_CACHE_DIR"
    if "$VENV/bin/python" "$DEMO/calibrate_manipulation.py" --run "$RUN" --policy "$MODEL" --output "$OUT" --arm "$ARM" > "$OUT/$ARM.log" 2>&1; then
        echo "$ARM completed"
    else
        echo "$ARM failed; inspect $OUT/$ARM.log" >&2
        [[ "$ARM" != eager ]] || exit 1
    fi
done
