#!/bin/bash
#SBATCH --job-name=fs_agentic_vla
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --gres=gpu:rtx_5090:1
#SBATCH --time=04:00:00
#SBATCH --output=/cluster/data/users/yjy/FlowSpec/logs/agentic_vla_%j.out
set -euo pipefail
source /cluster/home/yjy/FlowSpec/scripts/env.sh
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
source /cluster/data/users/yjy/FlowSpec/environments/miniconda3/etc/profile.d/conda.sh
conda activate /cluster/data/users/yjy/FlowSpec/environments/flowspec
cd /cluster/home/yjy/FlowSpec
python benchmarks/agentic_vla.py \
  --batch "${VLA_BATCH:-1}" \
  --budget "${VLA_BUDGET:-8}" \
  --iters "${VLA_ITERS:-30}" \
  --warmup "${VLA_WARMUP:-5}" \
  --reps "${VLA_REPS:-5}" \
  --ckpt "${VLA_CKPT:-$FLOWSPEC_DATA/checkpoints/smolvla_base}" \
  --tag "${VLA_TAG:-}"
