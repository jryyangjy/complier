#!/bin/bash
#SBATCH --job-name=flowspec_vla_stage
#SBATCH --partition=compute
#SBATCH --nodelist=gpu5090
#SBATCH --gres=gpu:rtx_5090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
set -Eeuo pipefail
cd /cluster/home/yjy/FlowSpec
source scripts/env.sh
hostname
nvidia-smi
RUN="$1"
D="$FLOWSPEC_DATA/artifacts/libero_demo"
V="$FLOWSPEC_DATA/environments/flowspec_libero_demo/bin/python"
export HF_HUB_OFFLINE=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONUNBUFFERED=1
export PYTHONPATH="$RUN/code:$FLOWSPEC_HOME/third_party/lerobot/src:${PYTHONPATH:-}"
export TORCHINDUCTOR_CACHE_DIR="$RUN/cache"
"$V" "$RUN/code/benchmarks/vla_solver_stage_sensitivity.py" --run "$D/run_20261215_080230" --policy "$FLOWSPEC_DATA/checkpoints/smolvla_libero" --output "$RUN/sensitivity.json"
