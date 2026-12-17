#!/bin/bash
#SBATCH --job-name=fs_fsape_smoke
#SBATCH --partition=compute
#SBATCH --nodelist=gpu5090
#SBATCH --gres=gpu:rtx_5090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=00:10:00
#SBATCH --output=/cluster/data/users/yjy/FlowSpec/logs/fsape_smoke_%j.out
set -Eeuo pipefail
cd /cluster/home/yjy/FlowSpec
source scripts/env.sh
source /cluster/data/users/yjy/FlowSpec/environments/miniconda3/etc/profile.d/conda.sh
conda activate /cluster/data/users/yjy/FlowSpec/environments/flowspec
export PYTHONPATH="$PWD:$PWD/third_party/lerobot/src:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
D="$FLOWSPEC_DATA/artifacts/libero_demo"
python benchmarks/vla_finite_step_action.py \
  --replay "$D/fp32_ten_20261215_48cceea" \
  --policy "$FLOWSPEC_DATA/checkpoints/smolvla_libero" \
  --plan configs/libero_stepwise_default.json \
  --only-fsape \
  --max-samples 4 \
  --fail-fast-baseline \
  --output results/vla_finite_step_action_smoke_libero_20261217.json
