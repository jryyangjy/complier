#!/bin/bash
#SBATCH --job-name=fs_probe_kv
#SBATCH --partition=compute
#SBATCH --gres=gpu:rtx_5090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=/cluster/data/users/yjy/FlowSpec/logs/probe_kv_%j.out
source /cluster/home/yjy/FlowSpec/scripts/env.sh
export HF_HUB_OFFLINE=1; export TRANSFORMERS_OFFLINE=1
source /cluster/data/users/yjy/FlowSpec/environments/miniconda3/etc/profile.d/conda.sh
conda activate /cluster/data/users/yjy/FlowSpec/environments/flowspec
cd /cluster/home/yjy/FlowSpec
python benchmarks/probe_kv_layers.py
