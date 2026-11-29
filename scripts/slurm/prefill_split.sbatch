#!/bin/bash
#SBATCH --job-name=fs_pf_split
#SBATCH --partition=compute
#SBATCH --gres=gpu:rtx_5090:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=/cluster/data/users/yjy/FlowSpec/logs/prefill_split_%j.out
source /cluster/home/yjy/FlowSpec/scripts/env.sh
export HF_HUB_OFFLINE=1; export TRANSFORMERS_OFFLINE=1
source /cluster/data/users/yjy/FlowSpec/environments/miniconda3/etc/profile.d/conda.sh
conda activate /cluster/data/users/yjy/FlowSpec/environments/flowspec
cd /cluster/home/yjy/FlowSpec
python benchmarks/run_smolvla_prefill_split.py --warmup 3 --iters 10
