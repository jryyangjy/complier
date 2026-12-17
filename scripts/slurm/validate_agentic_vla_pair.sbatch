#!/bin/bash
#SBATCH --job-name=fs_vla_pair
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --gres=gpu:rtx_5090:1
#SBATCH --time=03:00:00
#SBATCH --output=/cluster/data/users/yjy/FlowSpec/logs/paired_vla_%j.out
set -euo pipefail
export NVCC_PREPEND_FLAGS=""
source /cluster/home/yjy/FlowSpec/scripts/env.sh
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
source /cluster/data/users/yjy/FlowSpec/environments/miniconda3/etc/profile.d/conda.sh
conda activate /cluster/data/users/yjy/FlowSpec/environments/flowspec
cd /cluster/home/yjy/FlowSpec
python benchmarks/validate_agentic_vla_pair.py \
  --batch "${VLA_BATCH:-1}" \
  --result "${VLA_RESULT:?set VLA_RESULT to selected agentic result JSON}" \
  --pairs "${VLA_PAIRS:-5}" \
  --iters "${VLA_ITERS:-40}" \
  --warmup "${VLA_WARMUP:-8}" \
  --tag "${VLA_TAG:-}"
