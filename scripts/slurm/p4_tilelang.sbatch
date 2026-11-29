#!/bin/bash
#SBATCH --job-name=fs_p4tl
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --gres=gpu:rtx_5090:1
#SBATCH --time=00:25:00
#SBATCH --output=/cluster/data/users/yjy/FlowSpec/logs/p4_tilelang_%j.out
set -e
source /cluster/home/yjy/FlowSpec/scripts/env.sh
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
source /cluster/data/users/yjy/FlowSpec/environments/miniconda3/etc/profile.d/conda.sh
conda activate /cluster/data/users/yjy/FlowSpec/environments/flowspec
cd /cluster/home/yjy/FlowSpec
python benchmarks/tilelang_gemm_smoke.py --out results/tilelang_gemm.json
