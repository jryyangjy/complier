#!/bin/bash
#SBATCH --job-name=flowspec_causal_rollout
#SBATCH --partition=compute
#SBATCH --nodelist=gpu5090
#SBATCH --gres=gpu:rtx_5090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
set -Eeuo pipefail
cd /cluster/home/yjy/FlowSpec
source scripts/env.sh
hostname
nvidia-smi
RUN="$1"
D="$FLOWSPEC_DATA/artifacts/libero_demo"
MODEL="$FLOWSPEC_DATA/checkpoints/smolvla_libero"
VENV="$FLOWSPEC_DATA/environments/flowspec_libero_demo"
export HF_HUB_OFFLINE=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONUNBUFFERED=1
export LIBERO_CONFIG_PATH="$D/libero_config"
export PYTHONPATH="$RUN/code:$FLOWSPEC_HOME/third_party/lerobot/src:${PYTHONPATH:-}"
export FLOWSPEC_MANIPULATION_PLAN="$RUN/control_plan.json"
export FLOWSPEC_SOLVER_FROZEN="$RUN/frozen.json"
export FLOWSPEC_ARCH_PROPOSALS="$RUN/code/configs/libero_architecture_proposals.json"
export FLOWSPEC_REQUIRE_MATCHED_FP32=1
cp "$D/libero_ai_verified_candidate.json" "$RUN/control_plan.json"
printf '{"schedules":{}}\n' > "$RUN/frozen.json"
cd "$RUN/code"

"$VENV/bin/python" -m py_compile \
  ai_compiler/executed_horizon.py \
  ai_compiler/compiler.py \
  ai_compiler/plan.py \
  benchmarks/libero_solver_rollout.py
bash -n scripts/slurm/libero_causal_horizon_rollout.sbatch

for SEED in 44; do
  export FLOWSPEC_SOLVER_SEED="$SEED" FLOWSPEC_DEMO_SUITE=libero_spatial
  for TASK in 0 1 2 3 4 5 6 7 8 9; do
    for ARM in best_plan fast_executed_horizon; do
      export FLOWSPEC_DEMO_TASK_ID="$TASK" FLOWSPEC_DEMO_ARM="$ARM"
      export FLOWSPEC_DEMO_OUTPUT="$RUN/seed_${SEED}/task_${TASK}/$ARM"
      export TORCHINDUCTOR_CACHE_DIR="$RUN/cache_${ARM}"
      mkdir -p "$FLOWSPEC_DEMO_OUTPUT" "$TORCHINDUCTOR_CACHE_DIR"
      if "$VENV/bin/python" "$RUN/code/benchmarks/libero_solver_rollout.py" \
        --policy.path="$MODEL" --policy.device=cuda \
        --env.type=libero --env.task=libero_spatial "--env.task_ids=[$TASK]" \
        --env.observation_height=256 --env.observation_width=256 \
        '--rename_map={"observation.images.image":"observation.images.camera1","observation.images.image2":"observation.images.camera2"}' \
        --eval.n_episodes=1 --eval.batch_size=1 --seed="$SEED" \
        --output_dir="$FLOWSPEC_DEMO_OUTPUT" \
        > "$FLOWSPEC_DEMO_OUTPUT/rollout.log" 2>&1; then
        echo 0 > "$FLOWSPEC_DEMO_OUTPUT/exit_status"
      else
        code=$?
        echo "$code" > "$FLOWSPEC_DEMO_OUTPUT/exit_status"
      fi
    done
  done
done

"$VENV/bin/python" - "$RUN" <<'PY'
import json, sys, statistics
from pathlib import Path
root=Path(sys.argv[1])
rows=[]
for task in range(10):
    base=root/"seed_44"/f"task_{task}"/"best_plan"/"flowspec_demo_metrics.json"
    cand=root/"seed_44"/f"task_{task}"/"fast_executed_horizon"/"flowspec_demo_metrics.json"
    if not base.exists() or not cand.exists():
        rows.append({"task":task,"status":"missing_metrics"})
        continue
    b=json.loads(base.read_text()); c=json.loads(cand.read_text())
    rows.append({
        "task":task,
        "baseline_success":b.get("rollout",{}).get("success"),
        "candidate_success":c.get("rollout",{}).get("success"),
        "success_match":b.get("rollout",{}).get("success")==c.get("rollout",{}).get("success"),
        "baseline_rollout_wall_s":b.get("rollout",{}).get("wall_s"),
        "candidate_rollout_wall_s":c.get("rollout",{}).get("wall_s"),
        "baseline_chunk_p50_ms":b.get("p50_ms"),
        "candidate_chunk_p50_ms":c.get("p50_ms"),
        "prefix_gate":c.get("first_observation_check"),
        "executed_horizon_gate":c.get("executed_horizon_check"),
        "baseline_exit":(base.parent/"exit_status").read_text().strip() if (base.parent/"exit_status").exists() else None,
        "candidate_exit":(cand.parent/"exit_status").read_text().strip() if (cand.parent/"exit_status").exists() else None,
    })
valid=[r for r in rows if r.get("status")!="missing_metrics"]
summary={
 "status":"COMPLETED" if len(valid)==10 else "INCOMPLETE",
 "seed":44,"suite":"libero_spatial",
 "episodes":len(valid),
 "baseline_successes":sum(r.get("baseline_success") is True for r in valid),
 "candidate_successes":sum(r.get("candidate_success") is True for r in valid),
 "success_matches":sum(r.get("success_match") is True for r in valid),
 "baseline_p50_ms":statistics.median([r["baseline_chunk_p50_ms"] for r in valid if r.get("baseline_chunk_p50_ms") is not None]) if any(r.get("baseline_chunk_p50_ms") is not None for r in valid) else None,
 "candidate_p50_ms":statistics.median([r["candidate_chunk_p50_ms"] for r in valid if r.get("candidate_chunk_p50_ms") is not None]) if any(r.get("candidate_chunk_p50_ms") is not None for r in valid) else None,
 "tasks":rows,
}
if summary["baseline_p50_ms"] and summary["candidate_p50_ms"]:
 summary["chunk_latency_speedup"]=summary["baseline_p50_ms"]/summary["candidate_p50_ms"]
(root/"paired_summary.json").write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2),flush=True)
PY
