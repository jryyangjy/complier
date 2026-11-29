#!/bin/bash
#SBATCH --job-name=fsp_bench_compile
#SBATCH --partition=compute
#SBATCH --gres=gpu:rtx_5090:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=/cluster/data/users/yjy/FlowSpec/logs/bench_compile_%j.out
source /cluster/home/yjy/FlowSpec/scripts/env.sh
export HF_HUB_OFFLINE=1; export TRANSFORMERS_OFFLINE=1
export TORCHINDUCTOR_CACHE_DIR=/cluster/data/users/yjy/FlowSpec/cache/inductor
echo "=== hostname $(hostname) ==="; nvidia-smi | head -12
source /cluster/data/users/yjy/FlowSpec/environments/miniconda3/etc/profile.d/conda.sh
conda activate /cluster/data/users/yjy/FlowSpec/environments/flowspec
for MODE in compile inductor reduce-overhead; do
  echo "########## mode=$MODE ##########"
  python /cluster/home/yjy/FlowSpec/benchmarks/run_smolvla.py \
    --mode "$MODE" --warmup 5 --iters 30 \
    --out /cluster/data/users/yjy/FlowSpec/results/baseline/${MODE}.json
done
