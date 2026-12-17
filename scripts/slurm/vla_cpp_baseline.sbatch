#!/bin/bash
#SBATCH --job-name=fs_vla_cpp
#SBATCH --partition=compute
#SBATCH --nodelist=gpu5090
#SBATCH --gres=gpu:rtx_5090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=/cluster/data/users/yjy/FlowSpec/logs/vla_cpp_baseline_%j.out
set -Eeuo pipefail
cd /cluster/home/yjy/FlowSpec
source scripts/env.sh
hostname
nvidia-smi
source /cluster/data/users/yjy/FlowSpec/environments/miniconda3/etc/profile.d/conda.sh
conda activate /cluster/data/users/yjy/FlowSpec/tools/vla_cpp_env
export HF_HUB_OFFLINE=1
export LD_LIBRARY_PATH="/cluster/data/users/yjy/FlowSpec/tools/vla.cpp/build-cuda:/cluster/data/users/yjy/FlowSpec/tools/vla.cpp/build-cuda/bin:$CONDA_PREFIX/targets/x86_64-linux/lib:$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
python -c 'import torch; print("torch", torch.__version__, "cuda", torch.version.cuda)'
MODEL="$FLOWSPEC_DATA/checkpoints/vla_cpp/smolvla-libero.gguf"
BIN="/cluster/data/users/yjy/FlowSpec/tools/vla.cpp/build-cuda/vla-bench"
OUT="$FLOWSPEC_DATA/results/vla_cpp_rtx5090_20261217.log"
mkdir -p "$(dirname "$MODEL")" "$(dirname "$OUT")"
test -s "$MODEL"
test -x "$BIN"
{
  echo "device=$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)"
  echo "binary_commit=v0.4.0"
  sha256sum "$MODEL"
  for mode in default flash_attn; do
    for rep in 1 2 3; do
      echo "=== mode=$mode rep=$rep ==="
      if [[ "$mode" == "default" ]]; then
        "$BIN" --ckpt "$MODEL" --label "smolvla_${mode}_${rep}" --images 2 --size 512 --tokens 8 --warmup 3 --reps 20
      else
        "$BIN" --ckpt "$MODEL" --label "smolvla_${mode}_${rep}" --images 2 --size 512 --tokens 8 --warmup 3 --reps 20 --flash-attn --mm-prec default
      fi
    done
  done
} 2>&1 | tee "$OUT"
