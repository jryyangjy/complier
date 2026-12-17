#!/bin/bash
#SBATCH --job-name=flowspec_sota_match
#SBATCH --partition=compute
#SBATCH --nodelist=gpu5090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
set -Eeuo pipefail

cd /cluster/home/yjy/FlowSpec
source scripts/env.sh
hostname
nvidia-smi

RUN="$1"
TOOLS="$FLOWSPEC_DATA/artifacts/external_vla_cpp"
D="$FLOWSPEC_DATA/checkpoints/smolvla_libero"
V="$FLOWSPEC_DATA/environments/flowspec_libero_demo/bin/python"
VLA_CPP_BIN="$(find "$TOOLS/build-cuda-v1" -type f -name vla-bench -perm -111 | head -1)"
test -x "$VLA_CPP_BIN"
mkdir -p "$RUN" "$RUN/inductor_cache" "$RUN/pin_cache" "$RUN/ir"
test -s "$TOOLS/smolvla-libero.gguf"
export LD_LIBRARY_PATH="$TOOLS/build-cuda-v1:$TOOLS/build-cuda-v1/bin:${LD_LIBRARY_PATH:-}"

export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$RUN/code:$FLOWSPEC_HOME/third_party/lerobot/src:${PYTHONPATH:-}"
export TORCHINDUCTOR_CACHE_DIR="$RUN/inductor_cache"
export FLOWSPEC_PIN_CACHE_BASE="$RUN/pin_cache"
export FLOWSPEC_ARTIFACTS="$RUN/ir"
cd "$RUN/code"

"$V" -m py_compile benchmarks/vla_sota_matched.py
if [ ! -s "$RUN/vla_cpp_bench.txt" ]; then
  "$VLA_CPP_BIN" \
    --ckpt "$TOOLS/smolvla-libero.gguf" \
    --images 2 \
    --size 512 \
    --tokens 16 \
    --warmup 3 \
    --reps 30 \
    --label vla.cpp \
    > "$RUN/vla_cpp_bench.txt"
else
  echo "Reusing matched vla.cpp baseline: $RUN/vla_cpp_bench.txt"
fi
export FLOWSPEC_VLA_CPP_COMMIT="$(git -C "$TOOLS/source" rev-parse HEAD)"
export FLOWSPEC_VLA_CPP_BINARY_SHA256="$(sha256sum "$VLA_CPP_BIN" | cut -d ' ' -f1)"
export FLOWSPEC_VLA_CPP_GGUF_SHA256="$(sha256sum "$TOOLS/smolvla-libero.gguf" | cut -d ' ' -f1)"

"$V" benchmarks/vla_sota_matched.py \
  --policy "$D" \
  --plan "$RUN/code/configs/final_plans/B1.json" \
  --vla-cpp-output "$RUN/vla_cpp_bench.txt" \
  --reps 30 \
  --warmup 3 \
  --tol 0.03 \
  --output "$RUN/vla_sota_matched.json"
