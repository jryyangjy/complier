#!/bin/bash
#SBATCH --job-name=flowspec_req_arena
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
for ROUND in 0 1 2 3; do
  if (( ROUND % 2 == 0 )); then ARMS=(request_layout request_arena); else ARMS=(request_arena request_layout); fi
  for ARM in "${ARMS[@]}"; do
    "$V" "$RUN/code/benchmarks/vla_architecture_paired.py" --replay "$D/fp32_ten_20261215_48cceea" --plan "$RUN/control_plan.json" --proposals "$RUN/code/configs/libero_architecture_proposals.json" --policy "$FLOWSPEC_DATA/checkpoints/smolvla_libero" --steps 10 --request-region --diagnostic "$D/gate_diag_20261215_3fb4900/seed_45/task_0/fast_arch_plan/gate_diagnostic.pt" --single-arm "$ARM" --output "$RUN/${ROUND}_${ARM}.json"
  done
done
"$V" - "$RUN" <<'PY'
import json,sys,statistics
from pathlib import Path
r=Path(sys.argv[1])
rows=[]
for n in range(4):
    a,b=[json.loads((r/f"{n}_{arm}.json").read_text())["blocks"][0] for arm in ("request_layout","request_arena")]
    assert a["bit_exact"] and b["bit_exact"]
    assert a["rollback_max_abs"]==b["rollback_max_abs"]==0
    rows.append({"round":n,"loop_ms":a["p50_ms"],"hoist_ms":b["p50_ms"],"reduction":1-b["p50_ms"]/a["p50_ms"],"samples":len(a["errors"]),"eliminated_projection_calls":b["regions"]["request_action_region"]["eliminated_projection_calls"]})
summary={"status":"COMPLETED","rounds":rows,"median_paired_reduction":statistics.median(x["reduction"] for x in rows),"wins":sum(x["reduction"]>0 for x in rows)}
(r/"summary.json").write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))
PY
