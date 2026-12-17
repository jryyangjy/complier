#!/bin/bash
#SBATCH --job-name=fs_fsape_B1
#SBATCH --partition=compute
#SBATCH --nodelist=gpu5090
#SBATCH --gres=gpu:rtx_5090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/cluster/data/users/yjy/FlowSpec/logs/fsape_B1_%j.out
set -Eeuo pipefail
cd /cluster/home/yjy/FlowSpec
source scripts/env.sh
hostname
nvidia-smi
source /cluster/data/users/yjy/FlowSpec/environments/miniconda3/etc/profile.d/conda.sh
conda activate /cluster/data/users/yjy/FlowSpec/environments/flowspec
export PYTHONPATH="$PWD:$PWD/third_party/lerobot/src:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1

D="$FLOWSPEC_DATA/artifacts/libero_demo"
python benchmarks/vla_finite_step_action.py \
  --replay "$D/fp32_ten_20261215_48cceea" \
  --extra-replay "$D/generalize_libero_object_20261215_8b2e3ea" \
  --extra-replay "$D/generalize_libero_goal_20261215_8b2e3ea" \
  --extra-replay "$D/generalize_libero_10_20261215_8b2e3ea" \
  --diagnostic "$D/gate_diag_20261215_3fb4900/seed_45/task_0/fast_arch_plan/gate_diagnostic.pt" \
  --policy "$FLOWSPEC_DATA/checkpoints/smolvla_libero" \
  --plan configs/libero_stepwise_default.json \
  --all-recorded \
  --only-fsape \
  --fail-fast-baseline \
  --output results/vla_finite_step_action_libero_20261217.json
