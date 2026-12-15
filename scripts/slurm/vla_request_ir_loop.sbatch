#!/bin/bash
#SBATCH --job-name=flowspec_ir_loop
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
for SEED in normal anomaly; do
  EXTRA=()
  if test "$SEED" = anomaly; then EXTRA=(--compile-on-diagnostic); fi
  for ARM in native_control native ir_step ir_loop; do
    if "$V" "$RUN/code/benchmarks/vla_architecture_paired.py" --replay "$D/fp32_ten_20261215_48cceea" --plan "$RUN/control_plan.json" --proposals "$RUN/code/configs/libero_architecture_proposals.json" --policy "$FLOWSPEC_DATA/checkpoints/smolvla_libero" --steps 10 --request-region --diagnostic "$D/gate_diag_20261215_3fb4900/seed_45/task_0/fast_arch_plan/gate_diagnostic.pt" --single-arm "$ARM" --output "$RUN/${SEED}_${ARM}.json" "${EXTRA[@]}"; then
        echo "$SEED $ARM completed"
    else
        echo "$SEED $ARM failed"
    fi
  done
done
"$V" - "$RUN" <<'PY'
import json,sys
from pathlib import Path
r=Path(sys.argv[1]); rows=[]
for seed in ("normal","anomaly"):
    for arm in ("native_control","native","ir_step","ir_loop"):
        f=r/f"{seed}_{arm}.json"
        if not f.exists(): rows.append({"seed":seed,"arm":arm,"status":"missing"}); continue
        d=json.loads(f.read_text()); b=d["blocks"][0]; es=b.get("errors",[])
        rows.append({"seed":seed,"arm":arm,"status":d.get("status","failed"),"p50_ms":b.get("p50_ms"),"max_error":max((e for e in es if e is not None),default=None),"anomaly_error":es[0 if seed=="anomaly" else -1] if es else None,"gate":b.get("gate_pass"),"failure":b.get("failure")})
(r/"summary.json").write_text(json.dumps(rows,indent=2)); print(json.dumps(rows,indent=2))
PY
