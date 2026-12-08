#!/bin/bash
#SBATCH --job-name=fs_p2_test
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --gres=gpu:rtx_5090:1
#SBATCH --time=02:30:00
#SBATCH --output=/cluster/data/users/yjy/FlowSpec/logs/p2_test_%j.out
set -e
source /cluster/home/yjy/FlowSpec/scripts/env.sh
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
source /cluster/data/users/yjy/FlowSpec/environments/miniconda3/etc/profile.d/conda.sh
conda activate /cluster/data/users/yjy/FlowSpec/environments/flowspec
cd /cluster/home/yjy/FlowSpec
# Split per workload if needed: sbatch --export=P2_WORKLOAD=1/5 scripts/slurm/p2_test.sbatch
# Multi-rep protocol v2: sbatch --export=P2_REPS=3,P2_TAG=v2 scripts/slurm/p2_test.sbatch
WORKLOAD=${P2_WORKLOAD:-2/10,1/5,1/20}
REPS=${P2_REPS:-1}
TAG=${P2_TAG:-}
python benchmarks/p2_multilevel.py --phase test --workloads "$WORKLOAD" \
    --plans-dir configs/p2_plans --iters 30 --reps "$REPS" --tag "$TAG"