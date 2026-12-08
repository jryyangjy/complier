#!/bin/bash
#SBATCH --job-name=fs_task2
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --gres=gpu:rtx_5090:1
#SBATCH --time=02:00:00
#SBATCH --output=/cluster/data/users/yjy/FlowSpec/logs/task2_%j.out
set -e
source /cluster/home/yjy/FlowSpec/scripts/env.sh
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
source /cluster/data/users/yjy/FlowSpec/environments/miniconda3/etc/profile.d/conda.sh
conda activate /cluster/data/users/yjy/FlowSpec/environments/flowspec
cd /cluster/home/yjy/FlowSpec
echo "code version: $(git rev-parse HEAD)"
# Phase VI Task 2 acceptance. TASK2_PHASE: context|accept
PHASE=${TASK2_PHASE:-context}
SEEDS=${TASK2_SEEDS:-8}
TAG=${TASK2_TAG:-$PHASE}
case "$PHASE" in
    task6probe)
        python benchmarks/task6_probe.py ;;
    accept|diag|micro|paired|task3|task4|task5|task6|task6pass|task7)
        # TASK7_VISION (if set in the submit environment) is read directly from
        # os.environ by the task7 phase; no CLI plumbing needed.
        python benchmarks/task2_kernel_schedule.py --phase "$PHASE" \
            --seeds "$SEEDS" --iters 15 --warmup 3 --tag "$TAG" \
            --rounds "${TASK2_ROUNDS:-3}" \
            --plans-dir "${TASK2_PLANS_DIR:-configs/task2_plans}" ;;
    *)
        python benchmarks/task2_kernel_schedule.py --phase context ;;
esac