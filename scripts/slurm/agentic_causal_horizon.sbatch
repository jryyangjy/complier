#!/bin/bash
#SBATCH --job-name=fs_vla_causal_h8
#SBATCH --partition=compute
#SBATCH --nodelist=gpu5090
#SBATCH --gres=gpu:rtx_5090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=00:45:00
#SBATCH --output=/cluster/data/users/yjy/FlowSpec/logs/causal_horizon_%j.out
set -Eeuo pipefail
cd /cluster/home/yjy/FlowSpec
source scripts/env.sh
source /cluster/data/users/yjy/FlowSpec/environments/miniconda3/etc/profile.d/conda.sh
conda activate /cluster/data/users/yjy/FlowSpec/environments/flowspec
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="/cluster/home/yjy/FlowSpec:/cluster/home/yjy/FlowSpec/third_party/lerobot/src:${PYTHONPATH:-}"
RUN=/cluster/data/users/yjy/FlowSpec/artifacts/libero_demo/agentic_causal_horizon_20261217_v1
mkdir -p "$RUN"
export TORCHINDUCTOR_CACHE_DIR="$RUN/inductor_cache"
export FLOWSPEC_ARTIFACTS="$RUN/ir"
python -m py_compile ai_compiler/executed_horizon.py ai_compiler/compiler.py benchmarks/vla_causal_action_window.py
python - <<'PY'
import json
from ai_compiler.plan import CompilePlan
p=json.load(open("/cluster/data/users/yjy/FlowSpec/artifacts/libero_demo/libero_ai_verified_candidate.json"))
p["architecture"]={"executed_horizon":"causal_truncate","executed_horizon_steps":10,"action_qkv_fp32":True,"action_qkv_fp32_layers":[8,9,10,11,12,13,14,15]}
x=CompilePlan.from_dict(p)
problems=x.validate()
assert not problems, problems
print("H8 QKV plan legality PASS")
PY
python benchmarks/vla_causal_action_window.py \
  --replay /cluster/data/users/yjy/FlowSpec/artifacts/libero_demo/fp32_ten_20261215_48cceea \
  --extra-replay /cluster/data/users/yjy/FlowSpec/artifacts/libero_demo/generalize_libero_object_20261215_8b2e3ea \
  --extra-replay /cluster/data/users/yjy/FlowSpec/artifacts/libero_demo/generalize_libero_goal_20261215_8b2e3ea \
  --extra-replay /cluster/data/users/yjy/FlowSpec/artifacts/libero_demo/generalize_libero_10_20261215_8b2e3ea \
  --policy /cluster/data/users/yjy/FlowSpec/checkpoints/smolvla_libero \
  --plan /cluster/data/users/yjy/FlowSpec/artifacts/libero_demo/libero_ai_verified_candidate.json \
  --no-request-region --all-recorded --exact-vlm-prefix --grouped-preheader compiled \
  --horizons 10,16 --tol 0.03 --fp32-qkv --fp32-qkv-layers 8,9,10,11,12,13,14,15 \
  --compare-native-qkv --output "$RUN/causal_action_window_300.json"
