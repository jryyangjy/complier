#!/bin/bash
#SBATCH --job-name=flowspec_gate_replay
#SBATCH --partition=compute
#SBATCH --nodelist=gpu5090
#SBATCH --gres=gpu:rtx_5090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
set -Eeuo pipefail
cd /cluster/home/yjy/FlowSpec
source scripts/env.sh
hostname; nvidia-smi
RUN="$1"
D="$FLOWSPEC_DATA/artifacts/libero_demo"
V="$FLOWSPEC_DATA/environments/flowspec_libero_demo/bin/python"
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$RUN/code:$FLOWSPEC_HOME/third_party/lerobot/src:${PYTHONPATH:-}"
export TORCHINDUCTOR_CACHE_DIR="$RUN/inductor_cache"
export FLOWSPEC_ARTIFACTS="$RUN/ir"
cd "$RUN/code"
if test "${2:-standard}" = task8; then
  R="$D/fp32_ten_20261215_48cceea"
  for CAST in 0 1; do
    export TORCHINDUCTOR_EMULATE_PRECISION_CASTS="$CAST"
    export TORCHINDUCTOR_CACHE_DIR="$RUN/cache_$CAST"
    "$V" benchmarks/vla_gate_replay.py --replay "$D/fp32_ten_20261215_48cceea/seed_45/task_0/eager/calibration" --plan "$RUN/control_plan.json" --proposals "$RUN/code/configs/libero_architecture_proposals.json" --policy "$FLOWSPEC_DATA/checkpoints/smolvla_libero" --sample "$R/seed_44/task_8/eager/calibration/chunk_005.pt" --sample "$R/seed_45/task_8/eager/calibration/chunk_003.pt" --sample "$R/seed_44/task_8/eager/calibration/chunk_004.pt" --arm full --output "$RUN/gate_replay_$CAST.json"
  done
else
  "$V" benchmarks/vla_gate_replay.py --replay "$D/fp32_ten_20261215_48cceea/seed_45/task_0/eager/calibration" --plan "$RUN/control_plan.json" --proposals "$RUN/code/configs/libero_architecture_proposals.json" --policy "$FLOWSPEC_DATA/checkpoints/smolvla_libero" --output "$RUN/gate_replay.json"
fi
