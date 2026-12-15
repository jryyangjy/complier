#!/bin/bash
#SBATCH --job-name=flowspec_request_region
#SBATCH --partition=compute
#SBATCH --nodelist=gpu5090
#SBATCH --gres=gpu:rtx_5090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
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
"$V" "$RUN/code/benchmarks/vla_architecture_paired.py" --replay "$D/fp32_ten_20261215_48cceea" --plan "$RUN/control_plan.json" --proposals "$RUN/code/configs/libero_architecture_proposals.json" --policy "$FLOWSPEC_DATA/checkpoints/smolvla_libero" --steps 10 --request-region --diagnostic "$D/gate_diag_20261215_3fb4900/seed_45/task_0/fast_arch_plan/gate_diagnostic.pt" --output "$RUN/paired.json"
