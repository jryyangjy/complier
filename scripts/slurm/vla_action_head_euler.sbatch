#!/bin/bash
#SBATCH --job-name=flowspec_action_euler
#SBATCH --partition=compute
#SBATCH --nodelist=gpu5090
#SBATCH --gres=gpu:rtx_5090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:45:00
set -Eeuo pipefail

cd /cluster/home/yjy/FlowSpec
source scripts/env.sh
hostname
nvidia-smi

RUN="$1"
D="$FLOWSPEC_DATA/artifacts/libero_demo"
V="$FLOWSPEC_DATA/environments/flowspec_libero_demo/bin/python"
mkdir -p "$RUN" "$RUN/inductor_cache" "$RUN/pin_cache" "$RUN/ir"
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$RUN/code:$FLOWSPEC_HOME/third_party/lerobot/src:${PYTHONPATH:-}"
export TORCHINDUCTOR_CACHE_DIR="$RUN/inductor_cache"
export FLOWSPEC_PIN_CACHE_BASE="$RUN/pin_cache"
export FLOWSPEC_ARTIFACTS="$RUN/ir"
cd "$RUN/code"

"$V" -m py_compile \
  ai_compiler/vla_action_euler.py \
  ai_compiler/plan.py \
  ai_compiler/compiler.py \
  ai_compiler/agentic.py \
  benchmarks/vla_action_head_euler.py \
  tests/test_vla_action_euler.py
bash -n scripts/slurm/vla_action_head_euler.sbatch
"$V" -m pytest -q \
  tests/test_vla_action_euler.py \
  tests/test_executed_horizon.py \
  tests/test_agentic_vla.py \
  tests/test_vla_passes.py

"$V" benchmarks/vla_action_head_euler.py \
  --replay "$D/fp32_ten_20261215_48cceea" \
  --extra-replay "$D/generalize_libero_object_20261215_8b2e3ea" \
  --extra-replay "$D/generalize_libero_goal_20261215_8b2e3ea" \
  --extra-replay "$D/generalize_libero_10_20261215_8b2e3ea" \
  --policy "$FLOWSPEC_DATA/checkpoints/smolvla_libero" \
  --plan "$RUN/code/configs/final_plans/B1.json" \
  --reps 2 \
  --tol 0.03 \
  --output "$RUN/action_head_euler_301.json"
