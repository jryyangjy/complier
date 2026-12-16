#!/bin/bash
#SBATCH --job-name=flowspec_exact_vlm
#SBATCH --partition=compute
#SBATCH --nodelist=gpu5090
#SBATCH --gres=gpu:rtx_5090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
set -Eeuo pipefail
cd /cluster/home/yjy/FlowSpec
source scripts/env.sh
hostname
nvidia-smi
RUN="$1"
D="$FLOWSPEC_DATA/artifacts/libero_demo"
V="$FLOWSPEC_DATA/environments/flowspec_libero_demo/bin/python"
MODEL="$FLOWSPEC_DATA/checkpoints/smolvla_libero"
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$RUN/code:$FLOWSPEC_HOME/third_party/lerobot/src:${PYTHONPATH:-}"
export TORCHINDUCTOR_CACHE_DIR="$RUN/inductor_cache"
export FLOWSPEC_ARTIFACTS="$RUN/ir"
cd "$RUN/code"
"$V" - "$RUN/exact_base_plan.json" <<'PY'
import json,sys
from ai_compiler.plan import CompilePlan
p=CompilePlan.from_dict(json.loads(open(sys.argv[1]).read()))
errors=p.validate()
assert not errors, errors
print("EXACT_BASE_PLAN_VALID", p.execution_fingerprint(), flush=True)
PY
for ARM in native_control loop_exact request_hoist request_layout request_arena; do
  export TORCHINDUCTOR_CACHE_DIR="$RUN/cache_$ARM"
  export FLOWSPEC_ARTIFACTS="$RUN/ir_$ARM"
  mkdir -p "$FLOWSPEC_ARTIFACTS"
  "$V" "$RUN/code/benchmarks/vla_architecture_paired.py" \
    --replay "$D/fp32_ten_20261215_48cceea" \
    --plan "$RUN/exact_base_plan.json" \
    --proposals "$RUN/code/configs/libero_architecture_proposals.json" \
    --policy "$MODEL" --steps 10 --request-region \
    --diagnostic "$D/gate_diag_20261215_3fb4900/seed_45/task_0/fast_arch_plan/gate_diagnostic.pt" \
    --all-recorded \
    --extra-replay "$D/generalize_libero_object_20261215_8b2e3ea" \
    --extra-replay "$D/generalize_libero_goal_20261215_8b2e3ea" \
    --extra-replay "$D/generalize_libero_10_20261215_8b2e3ea" \
    --single-arm "$ARM" --output "$RUN/$ARM.json" \
    > "$RUN/$ARM.log" 2>&1
  echo "ARM_DONE=$ARM"
done
"$V" - "$RUN" <<'PY'
import json,sys
from pathlib import Path
r=Path(sys.argv[1])
summary={}
for arm in ("native_control","loop_exact","request_hoist","request_layout","request_arena"):
    d=json.loads((r/f"{arm}.json").read_text())
    b=d["blocks"][0]
    summary[arm]={"samples":len(d["samples"]),"full_pass":b["full_pass_count"],"horizon_pass":b["horizon_pass_count"],"full_max":max(x for x in b["errors"] if x is not None),"horizon_max":max(x for x in b["horizon_errors"] if x is not None),"bit_exact":b["bit_exact"],"p50_ms":b["p50_ms"],"p95_ms":b["p95_ms"],"rollback_max_abs":b["rollback_max_abs"],"gate_pass":b["gate_pass"]}
result={"status":"COMPLETED","arms":summary,"same_samples":len({len(json.loads((r/f"{a}.json").read_text())["samples"]) for a in summary})==1}
(r/"summary.json").write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2),flush=True)
PY
