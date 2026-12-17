#!/bin/bash
#SBATCH --job-name=fs_agentic_iso
#SBATCH --partition=compute
#SBATCH --nodelist=gpu5090
#SBATCH --gres=gpu:rtx_5090:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=/cluster/data/users/yjy/FlowSpec/logs/agentic_vla_isolated_%j.out
set -Eeuo pipefail

cd /cluster/home/yjy/FlowSpec
source scripts/env.sh
hostname
nvidia-smi

RUN="${1:?run directory is required}"
V="$FLOWSPEC_DATA/environments/flowspec_libero_demo/bin/python"
mkdir -p "$RUN" "$RUN/inductor_cache_parent" "$RUN/pin_cache_parent" "$RUN/ir_parent"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1
export PYTHONPATH="$RUN/code:$FLOWSPEC_HOME/third_party/lerobot/src:${PYTHONPATH:-}"
export TORCHINDUCTOR_CACHE_DIR="$RUN/inductor_cache_parent"
export FLOWSPEC_PIN_CACHE_BASE="$RUN/pin_cache_parent"
export FLOWSPEC_ARTIFACTS="$RUN/ir_parent"

cd "$RUN/code"
"$V" -m py_compile   benchmarks/agentic_vla.py   benchmarks/agentic_vla_worker.py   ai_compiler/agentic.py   ai_compiler/compiler.py
bash -n scripts/slurm/agentic_vla_isolated.sbatch
"$V" -m pytest -q -p no:cacheprovider   tests/test_agentic_vla.py   tests/test_agentic_vla_isolation.py   tests/test_vla_action_euler.py   tests/test_vla_passes.py \
  tests/test_vla_sota_matched.py

"$V" benchmarks/agentic_vla.py   --batch "${VLA_BATCH:-1}"   --budget "${VLA_BUDGET:-10}"   --iters "${VLA_ITERS:-30}"   --warmup "${VLA_WARMUP:-5}"   --reps "${VLA_REPS:-3}"   --tag "iso_${SLURM_JOB_ID}"   --worker-timeout "${VLA_WORKER_TIMEOUT:-3600}"   --tol "${VLA_TOL:-0.03}"

cp "results/agentic_vla_iso_${SLURM_JOB_ID}.json" "$RUN/agentic_vla_isolated.json"
