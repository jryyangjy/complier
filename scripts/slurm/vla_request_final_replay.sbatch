#!/bin/bash
#SBATCH --job-name=flowspec_final_replay
#SBATCH --partition=compute
#SBATCH --nodelist=gpu5090
#SBATCH --gres=gpu:rtx_5090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
set -Eeuo pipefail
cd /cluster/home/yjy/FlowSpec
source scripts/env.sh
hostname; nvidia-smi
RUN="$1"
D="$FLOWSPEC_DATA/artifacts/libero_demo"
V="$FLOWSPEC_DATA/environments/flowspec_libero_demo/bin/python"
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$RUN/code:$FLOWSPEC_HOME/third_party/lerobot/src:${PYTHONPATH:-}"
export TORCHINDUCTOR_CACHE_DIR="$RUN/inductor_cache"
export FLOWSPEC_ARTIFACTS="$RUN/ir"
cd "$RUN/code"
if test "${2:-standard}" = precision; then
  ARMS=(baseline preserve_casts)
else
  ARMS=(native final_compiled final_exact)
fi
for LABEL in "${ARMS[@]}"; do
  ARM="$LABEL"
  if test "${2:-standard}" = precision; then
    ARM=final_compiled
    export TORCHINDUCTOR_EMULATE_PRECISION_CASTS=0
    if test "$LABEL" = preserve_casts; then export TORCHINDUCTOR_EMULATE_PRECISION_CASTS=1; fi
    export TORCHINDUCTOR_CACHE_DIR="$RUN/cache_$LABEL"
  fi
  "$V" "$RUN/code/benchmarks/vla_architecture_paired.py" --replay "$D/fp32_ten_20261215_48cceea" --plan "$RUN/control_plan.json" --proposals "$RUN/code/configs/libero_architecture_proposals.json" --policy "$FLOWSPEC_DATA/checkpoints/smolvla_libero" --steps 10 --request-region --diagnostic "$D/gate_diag_20261215_3fb4900/seed_45/task_0/fast_arch_plan/gate_diagnostic.pt" --all-recorded --extra-replay "$D/generalize_libero_object_20261215_8b2e3ea" --extra-replay "$D/generalize_libero_goal_20261215_8b2e3ea" --extra-replay "$D/generalize_libero_10_20261215_8b2e3ea" --single-arm "$ARM" --output "$RUN/$LABEL.json"
done
"$V" - "$RUN" "${2:-standard}" <<'PY'
import json,sys,statistics
from pathlib import Path
r=Path(sys.argv[1])
arms=("baseline","preserve_casts") if sys.argv[2]=="precision" else ("native","final_compiled","final_exact")
d={a:json.loads((r/f"{a}.json").read_text()) for a in arms}
assert all(v["status"]=="COMPLETED" for v in d.values())
assert all(v["samples"]==d[arms[0]]["samples"] for v in d.values())
n=len(d[arms[0]]["samples"])
rows={}
for a,v in d.items():
    b=v["blocks"][0]
    rows[a]={"samples":n,"full_pass":b["full_pass_count"],"horizon_pass":b["horizon_pass_count"],"full_max":max(b["errors"]),"horizon_max":max(b["horizon_errors"]),"bit_exact":b["bit_exact"],"p50_ms":b["p50_ms"],"rollback_max_abs":b["rollback_max_abs"]}
result={"status":"COMPLETED","arms":rows,"same_samples":True}
(r/"summary.json").write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
PY
