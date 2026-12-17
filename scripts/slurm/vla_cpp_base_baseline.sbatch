#!/bin/bash
#SBATCH --job-name=fs_vla_cpp_base
#SBATCH --partition=compute
#SBATCH --nodelist=gpu5090
#SBATCH --gres=gpu:rtx_5090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=/cluster/data/users/yjy/FlowSpec/logs/vla_cpp_base_baseline_%j.out
set -Eeuo pipefail
export NVCC_PREPEND_FLAGS=""
cd /cluster/home/yjy/FlowSpec
source scripts/env.sh
hostname
nvidia-smi
source /cluster/data/users/yjy/FlowSpec/environments/miniconda3/etc/profile.d/conda.sh
conda activate /cluster/data/users/yjy/FlowSpec/tools/vla_cpp_env
export HF_HUB_OFFLINE=1
export LD_LIBRARY_PATH="/cluster/data/users/yjy/FlowSpec/tools/vla.cpp/build-cuda:/cluster/data/users/yjy/FlowSpec/tools/vla.cpp/build-cuda/bin:$CONDA_PREFIX/targets/x86_64-linux/lib:$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
BUILD="/cluster/data/users/yjy/FlowSpec/tools/vla.cpp/build-cuda"
MODEL="$FLOWSPEC_DATA/checkpoints/vla_cpp/smolvla-base-v1-mixed.gguf"
BIN="$BUILD/vla-bench"
CUDA_BACKEND="$BUILD/bin/libggml-cuda.so"
# vla.cpp's custom VLA hooks are exported by the CUDA backend; preload it so
# libvla_core.so resolves those extension symbols before plugin initialization.
export LD_PRELOAD="$CUDA_BACKEND${LD_PRELOAD:+:$LD_PRELOAD}"
OUT="$FLOWSPEC_DATA/results/vla_cpp_base_rtx5090_20261217_v1_mixed.log"
mkdir -p "$(dirname "$OUT")"
test -s "$MODEL"
test -x "$BIN"
test -s "$CUDA_BACKEND"
nm -D --defined-only "$CUDA_BACKEND" | grep -q ggml_cuda_ext_forward
nm -D --defined-only "$CUDA_BACKEND" | grep -q ggml_cuda_ext_fused_binbcast
{
  echo "device=$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)"
  echo "runtime=vla.cpp-v0.4.0"
  sha256sum "$MODEL"
  for mode in default flash_attn; do
    for rep in 1 2; do
      echo "=== checkpoint=smolvla_base mode=$mode rep=$rep ==="
      if [[ "$mode" == "default" ]]; then
        "$BIN" --ckpt "$MODEL" --label "smolvla_base_${mode}_${rep}" --images 3 --size 256 --tokens 8 --warmup 10 --reps 100
      else
        "$BIN" --ckpt "$MODEL" --label "smolvla_base_${mode}_${rep}" --images 3 --size 256 --tokens 8 --warmup 3 --reps 20 --flash-attn --mm-prec default
      fi
    done
  done
} 2>&1 | tee "$OUT"
