#!/bin/bash
#SBATCH --job-name=fs_vlacpp_match
#SBATCH --partition=compute
#SBATCH --nodelist=gpu5090
#SBATCH --gres=gpu:rtx_5090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/cluster/data/users/yjy/FlowSpec/logs/vla_cpp_matched_%j.out
set -Eeuo pipefail
export NVCC_PREPEND_FLAGS=""
source /cluster/data/users/yjy/FlowSpec/environments/miniconda3/etc/profile.d/conda.sh
conda activate /cluster/data/users/yjy/FlowSpec/tools/vla_cpp_env
export PATH="$CONDA_PREFIX/bin:$PATH"
export LD_LIBRARY_PATH="/cluster/data/users/yjy/FlowSpec/tools/vla.cpp/build-cuda:/cluster/data/users/yjy/FlowSpec/tools/vla.cpp/build-cuda/bin:$CONDA_PREFIX/targets/x86_64-linux/lib:$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
BIN=/cluster/data/users/yjy/FlowSpec/tools/vla.cpp/build-cuda/vla-bench
CKPT=/cluster/data/users/yjy/FlowSpec/checkpoints/smolvla-libero.gguf
OUT=/cluster/data/users/yjy/FlowSpec/results/vla_cpp_matched_5090_20261217.txt
mkdir -p "$(dirname "$OUT")"
echo "=== HOST ==="
hostname
nvidia-smi
echo "=== CHECKPOINT ==="
stat -c '%n %s bytes' "$CKPT"
sha256sum "$CKPT"
echo "=== MATCHED FLOW SPEC INPUT: 2x256 RGB, 8 language tokens, 50 actions, 10 steps ==="
"$BIN" --ckpt "$CKPT" --label smolvla-libero-matched --images 2 --size 256 --tokens 8 --warmup 3 --reps 20 | tee "$OUT"
