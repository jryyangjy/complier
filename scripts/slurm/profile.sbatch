#!/bin/bash
#SBATCH --job-name=fsp_profile
#SBATCH --partition=compute
#SBATCH --gres=gpu:rtx_5090:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=/cluster/data/users/yjy/FlowSpec/logs/profile_%j.out
source /cluster/home/yjy/FlowSpec/scripts/env.sh
export HF_HUB_OFFLINE=1; export TRANSFORMERS_OFFLINE=1
echo "=== hostname $(hostname) ==="
source /cluster/data/users/yjy/FlowSpec/environments/miniconda3/etc/profile.d/conda.sh
conda activate /cluster/data/users/yjy/FlowSpec/environments/flowspec
python /cluster/home/yjy/FlowSpec/benchmarks/profile_smolvla.py --mode eager \
  --out /cluster/data/users/yjy/FlowSpec/results/profiling/eager.json
