#!/bin/bash
#SBATCH --job-name=fsp_cudag
#SBATCH --partition=compute
#SBATCH --gres=gpu:rtx_5090:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=/cluster/data/users/yjy/FlowSpec/logs/cudagraph_%j.out
source /cluster/home/yjy/FlowSpec/scripts/env.sh
export HF_HUB_OFFLINE=1; export TRANSFORMERS_OFFLINE=1
export TORCH_LOGS="cudagraphs"
echo "=== hostname $(hostname) ==="
source /cluster/data/users/yjy/FlowSpec/environments/miniconda3/etc/profile.d/conda.sh
conda activate /cluster/data/users/yjy/FlowSpec/environments/flowspec
cd /cluster/home/yjy/FlowSpec
python -u benchmarks/run_smolvla_cudagraph.py --warmup 5 --iters 40 \
  --out /cluster/data/users/yjy/FlowSpec/results/static_cache/cudagraph.json
