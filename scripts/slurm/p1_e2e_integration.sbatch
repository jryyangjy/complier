#!/bin/bash
#SBATCH --job-name=fs_p1_e2e
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --gres=gpu:rtx_5090:1
#SBATCH --time=00:40:00
#SBATCH --output=/cluster/data/users/yjy/FlowSpec/logs/p1_e2e_integration_%j.out
set -e
source /cluster/home/yjy/FlowSpec/scripts/env.sh
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
source /cluster/data/users/yjy/FlowSpec/environments/miniconda3/etc/profile.d/conda.sh
conda activate /cluster/data/users/yjy/FlowSpec/environments/flowspec
cd /cluster/home/yjy/FlowSpec
python benchmarks/p1_e2e_integration.py --iters 30 --reps 3 --out results/p1_e2e_integration.json