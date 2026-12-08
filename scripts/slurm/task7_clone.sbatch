#!/bin/bash
#SBATCH --job-name=fs_t7clone
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:rtx_5090:1
#SBATCH --time=00:15:00
#SBATCH --output=/cluster/data/users/yjy/FlowSpec/logs/task2_%j.out
set -e
source /cluster/home/yjy/FlowSpec/scripts/env.sh
source /cluster/data/users/yjy/FlowSpec/environments/miniconda3/etc/profile.d/conda.sh
conda activate /cluster/data/users/yjy/FlowSpec/environments/flowspec
cd /cluster/home/yjy/FlowSpec
echo "code version: $(git rev-parse HEAD)"
python benchmarks/task7_clone_microbench.py \
    --src "${T7MICRO_SRC:-results/task7_licmcombo_t7combo2.json}" \
    --tag "${T7MICRO_TAG:-t7clone}" \
    --reps "${T7MICRO_REPS:-200}"