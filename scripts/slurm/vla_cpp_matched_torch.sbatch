#!/bin/bash
#SBATCH --job-name=fs_vlacpp_torch
#SBATCH --partition=compute
#SBATCH --nodelist=gpu5090
#SBATCH --gres=gpu:rtx_5090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/cluster/data/users/yjy/FlowSpec/logs/vla_cpp_torch_%j.out
set -uo pipefail
cd /cluster/home/yjy/FlowSpec
source scripts/env.sh
source /cluster/data/users/yjy/FlowSpec/environments/miniconda3/etc/profile.d/conda.sh
conda activate /cluster/data/users/yjy/FlowSpec/environments/flowspec
export PYTHONPATH="$PWD:$PWD/third_party/lerobot/src:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
CKPT="$FLOWSPEC_DATA/checkpoints/smolvla_libero"
OUT="$FLOWSPEC_DATA/results/vla_cpp_matched_torch_20261217_retry"
mkdir -p "$OUT"
python -c 'import torch; assert torch.cuda.is_available(); print("torch", torch.__version__, "cuda", torch.version.cuda, "device", torch.cuda.get_device_name(0))'
for mode in eager compile inductor reduce-overhead stepwise stepwise-reduce-overhead stepwise-max-autotune; do
  echo "=== MATCHED vla.cpp SHAPE MODE=$mode ==="
  python benchmarks/run_smolvla.py \
    --ckpt "$CKPT" \
    --batch 1 \
    --mode "$mode" \
    --seed 0 \
    --language-length 8 \
    --real-language-tokens 8 \
    --warmup 10 \
    --iters 100 \
    --out "$OUT/B1_${mode}.json"
  rc=$?
  echo "=== MATCHED MODE=$mode EXIT=$rc ==="
done
