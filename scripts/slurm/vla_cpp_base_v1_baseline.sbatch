#!/bin/bash
#SBATCH --job-name=fs_vla_cpp_v1
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:rtx_5090:1
#SBATCH --time=00:45:00
#SBATCH --output=/cluster/data/users/yjy/FlowSpec/logs/vla_cpp_base_v1_%j.out
set -Eeuo pipefail
export NVCC_PREPEND_FLAGS=""
CODE_ROOT=/cluster/home/yjy/FlowSpec
source "$CODE_ROOT/scripts/env.sh"
source /cluster/data/users/yjy/FlowSpec/environments/miniconda3/etc/profile.d/conda.sh
conda activate /cluster/data/users/yjy/FlowSpec/tools/vla_cpp_env

BUILD=/cluster/data/users/yjy/FlowSpec/artifacts/external_vla_cpp/build-cuda-v1
MODEL="$FLOWSPEC_DATA/checkpoints/vla_cpp/smolvla-base-v1-mixed.gguf"
BIN="$BUILD/bin/vla-bench"
OUT="$FLOWSPEC_DATA/results/vla_cpp_v1_rtx5090_20261217.log"
CUDA_BACKEND="$(find "$BUILD" -name 'libggml-cuda.so' -type f | head -1)"
mkdir -p "$(dirname "$OUT")"
test -x "$BIN"
test -s "$MODEL"
test -n "$CUDA_BACKEND"
nm -D --defined-only "$CUDA_BACKEND" | grep -q ggml_cuda_ext_forward
export LD_LIBRARY_PATH="$BUILD/bin:$BUILD/lib:$(dirname "$CUDA_BACKEND"):$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
if ldd -r "$BIN" 2>&1 | grep -E "undefined symbol|not found"; then
  echo "vla.cpp v1.0.0 runtime has unresolved dynamic symbols" >&2
  exit 2
fi
{
  echo "runtime=vla.cpp-v1.0.0"
  echo "checkpoint=$MODEL"
  sha256sum "$MODEL"
  nvidia-smi
  "$BIN" --ckpt "$MODEL" --images 3 --size 256 --tokens 8 \
    --warmup 10 --reps 50 --label "vla.cpp-v1.0.0-smolvla_base-3x256-8tok"
} 2>&1 | tee "$OUT"
