#!/bin/bash
#SBATCH --job-name=flowspec_prefill_repair
#SBATCH --partition=compute
#SBATCH --nodelist=gpu5090
#SBATCH --gres=gpu:rtx_5090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
set -Eeuo pipefail
cd /cluster/home/yjy/FlowSpec
source scripts/env.sh
RUN="$1"
D="$FLOWSPEC_DATA/artifacts/libero_demo"
V="$FLOWSPEC_DATA/environments/flowspec_libero_demo/bin/python"
MODEL="$FLOWSPEC_DATA/checkpoints/smolvla_libero"
export HF_HUB_OFFLINE=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONUNBUFFERED=1
export PYTHONPATH="$RUN/code:$FLOWSPEC_HOME/third_party/lerobot/src:${PYTHONPATH:-}"
cd "$RUN/code"
# Factorial attribution of the prefill gate failure: VLM, vision, camera batching.
# The same 10-step expert, graph passes, precision and cache are held fixed.
"$V" - "$RUN" <<'PY'
import copy,json,sys
from pathlib import Path
r=Path(sys.argv[1]); base=json.loads((r/"control_plan.json").read_text())
configs={
 "control":(False,"eager","off",False,"reduce-overhead"),
 "vision_only":(False,"eager","cg_consolidated",False,"reduce-overhead"),
 "vlm_only":(True,"prefill","off",False,"reduce-overhead"),
 "both_unbatched":(True,"prefill","cg_consolidated",False,"reduce-overhead"),
 "both_batched":(True,"prefill","cg_consolidated",True,"reduce-overhead"),
 "vision_inductor":(False,"eager","inductor",False,"default"),
 "both_inductor_vlm":(True,"prefill","cg_consolidated",False,"default"),
}
for name,(comp,scope,vision,batch,mode) in configs.items():
 p=copy.deepcopy(base)
 p["prefill"].update(compile=comp,scope=scope,vision=vision,mode=mode,kv_clone=True)
 p["vision_batch_cameras"]=batch
 (r/(name+".plan.json")).write_text(json.dumps(p,indent=2))
PY
export TORCHINDUCTOR_CACHE_DIR="$RUN/cache_eager"
"$V" "$RUN/code/benchmarks/vla_solver_specialization.py" --run "$D/run_20261215_080230" --policy "$MODEL" --output "$RUN/eager.json" --reference "$RUN/reference.pt" --plan "$RUN/control.plan.json" --arm eager > "$RUN/eager.log" 2>&1
for LABEL in control vision_only vlm_only both_unbatched both_batched vision_inductor both_inductor_vlm; do
 export TORCHINDUCTOR_CACHE_DIR="$RUN/cache_$LABEL"
 export FLOWSPEC_ARTIFACTS="$RUN/ir_$LABEL"
 mkdir -p "$FLOWSPEC_ARTIFACTS"
 "$V" "$RUN/code/benchmarks/vla_solver_specialization.py" --run "$D/run_20261215_080230" --policy "$MODEL" --output "$RUN/$LABEL.json" --reference "$RUN/reference.pt" --plan "$RUN/$LABEL.plan.json" --arm graph > "$RUN/$LABEL.log" 2>&1 || echo "arm failed: $LABEL"
done
"$V" - "$RUN" <<'PY'
import json,sys,pathlib,shutil
p=pathlib.Path(sys.argv[1])
eligible=[]
for f in sorted(p.glob("*.json")):
 d=json.loads(f.read_text())
 if d.get("arm")!="graph": continue
 print(f.name,{k:d.get(k) for k in ("status","gate_pass","p50_ms","obs_max_abs","error")},flush=True)
 if d.get("gate_pass") and d.get("p50_ms") is not None: eligible.append((d["p50_ms"],f.stem))
assert eligible,"No exact control passed"
ms,name=min(eligible)
shutil.copyfile(p/(name+".plan.json"),p/"winner.plan.json")
(p/"winner.json").write_text(json.dumps({"arm":name,"exact_p50_ms":ms},indent=2))
PY
# Reuse the frozen solver schedule selected in a prior independent job.
export TORCHINDUCTOR_CACHE_DIR="$RUN/cache_combined"
export FLOWSPEC_ARTIFACTS="$RUN/ir_combined"
mkdir -p "$FLOWSPEC_ARTIFACTS"
"$V" "$RUN/code/benchmarks/vla_solver_reuse.py" --run "$D/run_20261215_080230" --policy "$MODEL" --plan "$RUN/winner.plan.json" --output "$RUN/combined.json" --frozen "$RUN/frozen.json" --backend grouped > "$RUN/combined.log" 2>&1
