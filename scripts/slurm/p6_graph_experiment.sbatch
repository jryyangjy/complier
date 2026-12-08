#!/bin/bash
#SBATCH --job-name=fs_p6_graph
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --gres=gpu:rtx_5090:1
#SBATCH --time=02:00:00
#SBATCH --output=/cluster/data/users/yjy/FlowSpec/logs/p6_graph_%j.out
set -e
source /cluster/home/yjy/FlowSpec/scripts/env.sh
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
source /cluster/data/users/yjy/FlowSpec/environments/miniconda3/etc/profile.d/conda.sh
conda activate /cluster/data/users/yjy/FlowSpec/environments/flowspec
cd /cluster/home/yjy/FlowSpec
echo "code version: $(git rev-parse HEAD)"
# Phase VI Task 1.5 acceptance experiment. P6_MODE: default|reduce-overhead
MODE=${P6_MODE:-reduce-overhead}
SEEDS=${P6_SEEDS:-8}
TAG=${P6_TAG:-$MODE}
python benchmarks/p6_graph_experiment.py --seeds "$SEEDS" --mode "$MODE" \
    --iters 15 --warmup 3 --tag "$TAG"