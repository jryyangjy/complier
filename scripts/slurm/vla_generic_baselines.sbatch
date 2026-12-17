#!/bin/bash
#SBATCH --job-name=fs_vla_baselines
#SBATCH --partition=compute
#SBATCH --nodelist=gpu5090
#SBATCH --gres=gpu:rtx_5090:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=/cluster/data/users/yjy/FlowSpec/logs/vla_generic_baselines_%j.out
set -uo pipefail
cd /cluster/home/yjy/FlowSpec
source scripts/env.sh
hostname
nvidia-smi
source /cluster/data/users/yjy/FlowSpec/environments/miniconda3/etc/profile.d/conda.sh
conda activate /cluster/data/users/yjy/FlowSpec/environments/flowspec
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
python -c 'import torch; assert torch.cuda.is_available(); print("torch", torch.__version__, "cuda", torch.version.cuda, "cap", torch.cuda.get_device_capability(0))'

CKPT="$FLOWSPEC_DATA/checkpoints/smolvla_libero"
OUT="$FLOWSPEC_DATA/results/vla_generic_baselines_20261217"
mkdir -p "$OUT"

for batch in 1 2; do
  for mode in eager compile inductor reduce-overhead stepwise stepwise-reduce-overhead; do
    echo "=== BATCH=$batch MODE=$mode ==="
    python benchmarks/run_smolvla.py \
      --ckpt "$CKPT" \
      --batch "$batch" \
      --mode "$mode" \
      --seed 0 \
      --warmup 10 \
      --iters 200 \
      --out "$OUT/B${batch}_${mode}.json"
    rc=$?
    echo "=== BATCH=$batch MODE=$mode EXIT=$rc ==="
  done
done
