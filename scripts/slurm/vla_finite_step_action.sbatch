#!/bin/bash
#SBATCH --job-name=flowspec_finite_step
#SBATCH --partition=compute
#SBATCH --nodelist=gpu5090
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
D="$FLOWSPEC_DATA/artifacts/libero_demo"
V="$FLOWSPEC_DATA/environments/flowspec_libero_demo/bin/python"
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$RUN/code:$FLOWSPEC_HOME/third_party/lerobot/src:${PYTHONPATH:-}"
export TORCHINDUCTOR_CACHE_DIR="$RUN/inductor_cache"
export FLOWSPEC_ARTIFACTS="$RUN/ir"
cd "$RUN/code"

"$V" -m py_compile \
  ai_compiler/finite_step_action.py \
  ai_compiler/plan.py \
  ai_compiler/compiler.py \
  ai_compiler/ai_strategy.py \
  ai_compiler/architecture_plan_selftest.py \
  ai_compiler/request_action_region.py \
  benchmarks/vla_finite_step_action.py
bash -n scripts/slurm/vla_finite_step_action.sbatch
export FLOWSPEC_MANIPULATION_PLAN="$D/libero_ai_verified_candidate.json"
export FLOWSPEC_ARCH_PROPOSALS="$RUN/code/configs/libero_architecture_proposals.json"
"$V" -m ai_compiler.architecture_plan_selftest
"$V" -m ai_compiler.finite_step_action

"$V" benchmarks/vla_finite_step_action.py \
  --replay "$D/fp32_ten_20261215_48cceea" \
  --extra-replay "$D/generalize_libero_object_20261215_8b2e3ea" \
  --extra-replay "$D/generalize_libero_goal_20261215_8b2e3ea" \
  --extra-replay "$D/generalize_libero_10_20261215_8b2e3ea" \
  --diagnostic "$D/gate_diag_20261215_3fb4900/seed_45/task_0/fast_arch_plan/gate_diagnostic.pt" \
  --policy "$FLOWSPEC_DATA/checkpoints/smolvla_libero" \
  --plan "$RUN/exact_base_plan.json" \
  --all-recorded \
  --output "$RUN/finite_step_action_301.json"
