#!/bin/bash
#SBATCH --job-name=flowspec_sota_match
#SBATCH --partition=compute
#SBATCH --nodelist=gpu5090
#SBATCH --gres=gpu:rtx_5090:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=04:00:00
set -Eeuo pipefail

cd /cluster/home/yjy/FlowSpec
source scripts/env.sh
hostname
nvidia-smi

RUN="${1:?run directory is required}"
TOOLS="$FLOWSPEC_DATA/artifacts/external_vla_cpp"
V="$FLOWSPEC_DATA/environments/flowspec_libero_demo/bin/python"
VLA_CPP_BIN="$(find "$TOOLS/build-cuda-v1" -type f -name vla-bench -perm -111 | head -1)"
test -x "$VLA_CPP_BIN"
test -s "$TOOLS/smolvla-libero.gguf"
mkdir -p "$RUN" "$RUN/inductor_cache_parent" "$RUN/pin_cache_parent" "$RUN/ir_parent"
export LD_LIBRARY_PATH="$TOOLS/build-cuda-v1:$TOOLS/build-cuda-v1/bin:${LD_LIBRARY_PATH:-}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1
export PYTHONPATH="$RUN/code:$FLOWSPEC_HOME/third_party/lerobot/src:${PYTHONPATH:-}"
export TORCHINDUCTOR_CACHE_DIR="$RUN/inductor_cache_parent"
export FLOWSPEC_PIN_CACHE_BASE="$RUN/pin_cache_parent"
export FLOWSPEC_ARTIFACTS="$RUN/ir_parent"

cd "$RUN/code"
"$V" -m py_compile \
  benchmarks/agentic_vla.py \
  benchmarks/agentic_vla_worker.py \
  benchmarks/p2_multilevel.py \
  benchmarks/vla_sota_matched.py \
  benchmarks/compare_vla_cpp.py \
  ai_compiler/agentic.py \
  ai_compiler/compiler.py
bash -n scripts/slurm/vla_sota_matched.sbatch
"$V" -m pytest -q -p no:cacheprovider \
  tests/test_agentic_vla.py \
  tests/test_agentic_vla_isolation.py \
  tests/test_vla_action_euler.py \
  tests/test_vla_passes.py \
  tests/test_vla_sota_matched.py \
  tests/test_compare_vla_cpp.py

: > "$RUN/vla_cpp_bench.txt"
for REP in 1 2 3; do
  echo "=== vla.cpp matched run $REP/3 ===" | tee -a "$RUN/vla_cpp_bench.txt"
  "$VLA_CPP_BIN" \
    --ckpt "$TOOLS/smolvla-libero.gguf" \
    --images 2 \
    --size 512 \
    --tokens 16 \
    --warmup "${VLA_WARMUP:-10}" \
    --reps "${VLA_ITERS:-50}" \
    --label vla.cpp \
    | tee -a "$RUN/vla_cpp_bench.txt"
done

export FLOWSPEC_VLA_CPP_COMMIT="$(git -C "$TOOLS/source" rev-parse HEAD)"
export FLOWSPEC_VLA_CPP_BINARY_SHA256="$(sha256sum "$VLA_CPP_BIN" | cut -d ' ' -f1)"
export FLOWSPEC_VLA_CPP_GGUF_SHA256="$(sha256sum "$TOOLS/smolvla-libero.gguf" | cut -d ' ' -f1)"

"$V" benchmarks/agentic_vla.py \
  --checkpoint "$FLOWSPEC_DATA/checkpoints/smolvla_libero" \
  --batch 1 \
  --budget "${VLA_BUDGET:-11}" \
  --iters "${VLA_ITERS:-50}" \
  --warmup "${VLA_WARMUP:-10}" \
  --reps "${VLA_REPS:-3}" \
  --seed 0 \
  --tag "sota_${SLURM_JOB_ID}" \
  --worker-timeout 3600 \
  --tol "${VLA_TOL:-0.03}"

"$V" benchmarks/compare_vla_cpp.py \
  --cpp-output "$RUN/vla_cpp_bench.txt" \
  --agentic-output "results/agentic_vla_sota_${SLURM_JOB_ID}.json" \
  --output "$RUN/vla_sota_matched.json" \
  --cpp-commit "$FLOWSPEC_VLA_CPP_COMMIT" \
  --cpp-binary-sha256 "$FLOWSPEC_VLA_CPP_BINARY_SHA256" \
  --gguf-sha256 "$FLOWSPEC_VLA_CPP_GGUF_SHA256"

cp "results/agentic_vla_sota_${SLURM_JOB_ID}.json" "$RUN/agentic_vla.json"
