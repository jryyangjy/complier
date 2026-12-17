#!/bin/bash
#SBATCH --job-name=flowspec_causal_slice
#SBATCH --partition=compute
#SBATCH --nodelist=gpu5090
#SBATCH --gres=gpu:rtx_5090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:15:00
set -Eeuo pipefail
cd /cluster/home/yjy/FlowSpec
source scripts/env.sh
hostname
nvidia-smi
RUN="$1"
D="$FLOWSPEC_DATA/artifacts/libero_demo"
V="$FLOWSPEC_DATA/environments/flowspec_libero_demo/bin/python"
mkdir -p "$RUN/inductor_cache" "$RUN/ir"
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$RUN/code:$FLOWSPEC_HOME/third_party/lerobot/src:${PYTHONPATH:-}"
export TORCHINDUCTOR_CACHE_DIR="$RUN/inductor_cache"
export FLOWSPEC_ARTIFACTS="$RUN/ir"
cd "$RUN/code"

"$V" -m py_compile \
  ai_compiler/executed_horizon.py \
  ai_compiler/request_action_region.py \
  ai_compiler/plan.py \
  ai_compiler/compiler.py \
  ai_compiler/exact_prefix_graph.py \
  ai_compiler/architecture_plan_selftest.py \
  benchmarks/vla_causal_action_window.py
bash -n scripts/slurm/vla_causal_action_window.sbatch
"$V" -m ai_compiler.executed_horizon
export FLOWSPEC_MANIPULATION_PLAN="$D/libero_ai_verified_candidate.json"
export FLOWSPEC_ARCH_PROPOSALS="$RUN/code/configs/libero_architecture_proposals.json"
"$V" -m ai_compiler.architecture_plan_selftest
"$V" - <<'PY'
import json, os
from ai_compiler.plan import CompilePlan
p=json.load(open(os.environ["FLOWSPEC_MANIPULATION_PLAN"]))
p["architecture"]={"executed_horizon":"causal_truncate","executed_horizon_steps":20,"action_qkv_fp32":True,"action_qkv_fp32_layers":[8,9,10,11,12,13,14,15]}
plan=CompilePlan.from_dict(p)
problems=plan.validate()
assert not problems, problems
assert plan.denoise.compile and plan.denoise.cudagraph
assert "per_request_licm" in plan.graph_passes
print("verified-best-plan + causal-horizon legality PASS", flush=True)
PY

QKV_LAYER_ARGS=()
if [[ -n "${FLOWSPEC_FP32_QKV_LAYERS:-}" ]]; then
  QKV_LAYER_ARGS+=(--fp32-qkv-layers "${FLOWSPEC_FP32_QKV_LAYERS//:/,}")
fi

"$V" benchmarks/vla_causal_action_window.py \
  --replay "$D/fp32_ten_20261215_48cceea" \
  --extra-replay "$D/generalize_libero_object_20261215_8b2e3ea" \
  --extra-replay "$D/generalize_libero_goal_20261215_8b2e3ea" \
  --extra-replay "$D/generalize_libero_10_20261215_8b2e3ea" \
  --policy "$FLOWSPEC_DATA/checkpoints/smolvla_libero" \
  --plan "$D/libero_ai_verified_candidate.json" \
  --no-request-region \
  --all-recorded \
  --exact-vlm-prefix \
  --grouped-preheader compiled \
  --horizons "${FLOWSPEC_HORIZONS:-10,16}" \
  --tol 0.03 \
  ${FLOWSPEC_ACTION_EXPERT_FP32:+--action-expert-fp32} \
  ${FLOWSPEC_FP32_ATTENTION:+--fp32-attention} \
  ${FLOWSPEC_FP32_QKV:+--fp32-qkv} \
  ${FLOWSPEC_FP32_QKV_ACCUM:+--fp32-qkv-accum} \
  "${QKV_LAYER_ARGS[@]}" \
  ${FLOWSPEC_PRESERVE_QKV_SHAPE:+--preserve-qkv-shape} \
  ${FLOWSPEC_PRESERVE_ATTENTION_SHAPE:+--preserve-attention-shape} \
  ${FLOWSPEC_INCLUDE_CROSS_STEP_CACHE:+--include-cross-step-cache} \
  ${FLOWSPEC_COMPARE_NATIVE_QKV:+--compare-native-qkv} \
  --output "$RUN/causal_action_window_301.json"
