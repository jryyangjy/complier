#!/bin/bash
#SBATCH --job-name=flowspec_causal_isolate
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
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$RUN/code:$FLOWSPEC_HOME/third_party/lerobot/src:${PYTHONPATH:-}"
export TORCHINDUCTOR_CACHE_DIR="$RUN/inductor_cache"
export FLOWSPEC_ARTIFACTS="$RUN/ir"
cd "$RUN/code"
"$V" -m py_compile \
  ai_compiler/executed_horizon.py \
  ai_compiler/plan.py \
  ai_compiler/compiler.py \
  benchmarks/vla_causal_action_window.py
bash -n scripts/slurm/vla_causal_action_isolate.sbatch
"$V" -m ai_compiler.executed_horizon
"$V" benchmarks/vla_causal_action_window.py \
  --replay "$D/fp32_ten_20261215_48cceea" \
  --policy "$FLOWSPEC_DATA/checkpoints/smolvla_libero" \
  --plan configs/libero_exact_base_plan.json \
  --no-request-region \
  --horizons 10 \
  --tol 0.0001 \
  --output "$RUN/causal_action_isolate_24.json"
