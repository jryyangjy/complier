#!/bin/bash
#SBATCH --job-name=fs_irhoist
#SBATCH --partition=compute
#SBATCH --gres=gpu:rtx_5090:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --output=/cluster/data/users/yjy/FlowSpec/logs/irhoist_%j.out
source /cluster/home/yjy/FlowSpec/scripts/env.sh
export HF_HUB_OFFLINE=1; export TRANSFORMERS_OFFLINE=1
source /cluster/data/users/yjy/FlowSpec/environments/miniconda3/etc/profile.d/conda.sh
conda activate /cluster/data/users/yjy/FlowSpec/environments/flowspec
cd /cluster/home/yjy/FlowSpec
python benchmarks/run_smolvla_irhoist.py --out /cluster/data/users/yjy/FlowSpec/results/ir_hoist/bench.json --warmup 3 --iters 8 --static-graphs
