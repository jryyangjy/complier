#!/bin/bash
#SBATCH --job-name=fsp_stc_bench
#SBATCH --partition=compute
#SBATCH --gres=gpu:rtx_5090:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=/cluster/data/users/yjy/FlowSpec/logs/static_bench_%j.out
source /cluster/home/yjy/FlowSpec/scripts/env.sh
export HF_HUB_OFFLINE=1; export TRANSFORMERS_OFFLINE=1
echo "=== hostname $(hostname) ==="
source /cluster/data/users/yjy/FlowSpec/environments/miniconda3/etc/profile.d/conda.sh
conda activate /cluster/data/users/yjy/FlowSpec/environments/flowspec
cd /cluster/home/yjy/FlowSpec
python benchmarks/run_smolvla_static.py --warmup 5 --iters 40 \
  --out /cluster/data/users/yjy/FlowSpec/results/static_cache/bench_catcache.json
