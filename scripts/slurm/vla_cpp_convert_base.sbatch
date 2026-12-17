#!/bin/bash
#SBATCH --job-name=fs_vla_gguf
#SBATCH --partition=compute
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=/cluster/data/users/yjy/FlowSpec/logs/vla_cpp_convert_base_%j.out
set -Eeuo pipefail
export NVCC_PREPEND_FLAGS=""
cd /cluster/home/yjy/FlowSpec
source scripts/env.sh
hostname
source /cluster/data/users/yjy/FlowSpec/environments/miniconda3/etc/profile.d/conda.sh
conda activate /cluster/data/users/yjy/FlowSpec/environments/flowspec
export PYTHONUNBUFFERED=1
VLA_CPP_ROOT="/cluster/data/users/yjy/FlowSpec/tools/vla.cpp"
PATCH_FILE="/cluster/home/yjy/FlowSpec/patches/vla_cpp/allow_missing_observation_state_stats.patch"
if ! grep -q "pass-through identity" "$VLA_CPP_ROOT/scripts/gguf_blocks.py"; then
  patch -d "$VLA_CPP_ROOT" -p1 < "$PATCH_FILE"
fi
grep -q "pass-through identity" "$VLA_CPP_ROOT/scripts/gguf_blocks.py"
echo "Verified LeRobot missing-stat identity semantics patch: $VLA_CPP_ROOT/scripts/gguf_blocks.py"
export PYTHONPATH="/cluster/data/users/yjy/FlowSpec/tools/vla.cpp/scripts:/cluster/data/users/yjy/FlowSpec/tools/llama.cpp-src/gguf-py:${PYTHONPATH:-}"

CKPT="$FLOWSPEC_DATA/checkpoints/smolvla_base"
OUT="$FLOWSPEC_DATA/checkpoints/vla_cpp/smolvla-base-bf16.gguf"
mkdir -p "$(dirname "$OUT")"
test -s "$CKPT/model.safetensors"
python -c 'import torch, safetensors, transformers, gguf; print("torch", torch.__version__, "transformers", transformers.__version__, "gguf", getattr(gguf, "__version__", "installed"))'
python /cluster/data/users/yjy/FlowSpec/tools/vla.cpp/scripts/convert_smolvla_to_gguf.py \
  --ckpt "$CKPT" \
  --out "$OUT"
ls -lh "$OUT"
sha256sum "$OUT"
