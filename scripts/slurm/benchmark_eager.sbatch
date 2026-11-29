#!/bin/bash
#SBATCH --job-name=fsp_bench_eager
#SBATCH --partition=compute
#SBATCH --gres=gpu:rtx_5090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=/cluster/data/users/yjy/FlowSpec/logs/bench_eager_%j.out
source /cluster/home/yjy/FlowSpec/scripts/env.sh
export HF_HUB_OFFLINE=1; export TRANSFORMERS_OFFLINE=1
echo "=== hostname $(hostname) ==="; nvidia-smi | head -12
source /cluster/data/users/yjy/FlowSpec/environments/miniconda3/etc/profile.d/conda.sh
conda activate /cluster/data/users/yjy/FlowSpec/environments/flowspec
python /cluster/home/yjy/FlowSpec/benchmarks/run_smolvla.py \
  --mode eager --warmup 10 --iters 50 \
  --out /cluster/data/users/yjy/FlowSpec/results/baseline/eager.json
