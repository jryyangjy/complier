#!/bin/bash
#SBATCH --job-name=flowspec_prefix_diag
#SBATCH --partition=compute
#SBATCH --nodelist=gpu5090
#SBATCH --gres=gpu:rtx_5090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
set -Eeuo pipefail
cd /cluster/home/yjy/FlowSpec
source scripts/env.sh
RUN="$1"
SAMPLE="$2"
V="$FLOWSPEC_DATA/environments/flowspec_libero_demo/bin/python"
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$RUN/code:$FLOWSPEC_HOME/third_party/lerobot/src:${PYTHONPATH:-}"
cd "$RUN/code"
"$V" -m py_compile ai_compiler/executed_horizon.py benchmarks/vla_causal_prefix_diagnostic.py
EXTRA=()
if [[ "${FLOWSPEC_ACTION_EXPERT_FP32:-0}" == "1" ]]; then
  EXTRA+=(--action-expert-fp32)
fi
if [[ "${FLOWSPEC_FP32_ATTENTION:-0}" == "1" ]]; then
  EXTRA+=(--fp32-attention)
fi
if [[ "${FLOWSPEC_NO_PROJECTION_PADDING:-0}" == "1" ]]; then
  EXTRA+=(--no-projection-padding)
fi
if [[ "${FLOWSPEC_ALL_PROJECTION_PADDING:-0}" == "1" ]]; then
  EXTRA+=(--all-projection-padding)
fi
if [[ "${FLOWSPEC_FP32_QKV:-0}" == "1" ]]; then
  EXTRA+=(--fp32-qkv)
fi
if [[ "${FLOWSPEC_FP32_QKV_ACCUM:-0}" == "1" ]]; then
  EXTRA+=(--fp32-qkv-accum)
fi
if [[ -n "${FLOWSPEC_FP32_QKV_LAYERS:-}" ]]; then
  EXTRA+=(--fp32-qkv-layers "${FLOWSPEC_FP32_QKV_LAYERS//:/,}")
fi
if [[ "${FLOWSPEC_SHAPE_PRESERVING_ATTENTION:-0}" == "1" ]]; then
  EXTRA+=(--shape-preserving-attention)
fi
"$V" benchmarks/vla_causal_prefix_diagnostic.py \
  --sample "$SAMPLE" \
  --policy "$FLOWSPEC_DATA/checkpoints/smolvla_libero" \
  --steps 10 \
  --compute-horizons "${FLOWSPEC_COMPUTE_HORIZONS:-10,12,16,20,32}" \
  "${EXTRA[@]}" \
  --output "$RUN/eager_prefix_diagnostic.json"
