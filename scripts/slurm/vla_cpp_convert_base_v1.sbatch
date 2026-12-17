#!/bin/bash
#SBATCH --job-name=fs_vla_gguf_v1
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --output=/cluster/data/users/yjy/FlowSpec/logs/vla_cpp_convert_base_v1_%j.out
set -Eeuo pipefail
export NVCC_PREPEND_FLAGS=""
CODE_ROOT=/cluster/home/yjy/FlowSpec
source "$CODE_ROOT/scripts/env.sh"
source /cluster/data/users/yjy/FlowSpec/environments/miniconda3/etc/profile.d/conda.sh
conda activate /cluster/data/users/yjy/FlowSpec/environments/flowspec

VLA_SRC=/cluster/data/users/yjy/FlowSpec/artifacts/external_vla_cpp/source
PATCH_FILE="$CODE_ROOT/patches/vla_cpp/allow_missing_observation_state_stats.patch"
CKPT="$FLOWSPEC_DATA/checkpoints/smolvla_base"
OUT="$FLOWSPEC_DATA/checkpoints/vla_cpp/smolvla-base-v1-mixed.gguf"
mkdir -p "$(dirname "$OUT")"
test -s "$CKPT/model.safetensors"
test -s "$CKPT/config.json"
if ! grep -q "pass-through identity" "$VLA_SRC/scripts/gguf_blocks.py"; then
  patch -d "$VLA_SRC" -p1 < "$PATCH_FILE"
fi
grep -q "pass-through identity" "$VLA_SRC/scripts/gguf_blocks.py"
rm -f "$OUT"
python "$VLA_SRC/scripts/convert_smolvla_to_gguf.py" --ckpt "$CKPT" --out "$OUT"
test -s "$OUT"
sha256sum "$OUT"
