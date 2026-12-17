#!/bin/bash
#SBATCH --job-name=fs_vla_time_tune
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:rtx_5090:1
#SBATCH --time=00:20:00
#SBATCH --output=/cluster/data/users/yjy/FlowSpec/logs/vla_action_time_tune_%j.out
set -euo pipefail
export NVCC_PREPEND_FLAGS=""
source /cluster/home/yjy/FlowSpec/scripts/env.sh
source /cluster/data/users/yjy/FlowSpec/environments/miniconda3/etc/profile.d/conda.sh
conda activate /cluster/data/users/yjy/FlowSpec/environments/flowspec
cd /cluster/home/yjy/FlowSpec
python benchmarks/vla_action_time_tune.py --batch "${VLA_BATCH:-1}"
