#!/bin/bash
#SBATCH --job-name=flowspec_generalize
#SBATCH --partition=compute
#SBATCH --nodelist=gpu5090
#SBATCH --gres=gpu:rtx_5090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
set -Eeuo pipefail
cd /cluster/home/yjy/FlowSpec
source scripts/env.sh
hostname; nvidia-smi
DEMO="$FLOWSPEC_DATA/artifacts/libero_demo"
RUN="$1"
MODEL="$FLOWSPEC_DATA/checkpoints/smolvla_libero"
VENV="$FLOWSPEC_DATA/environments/flowspec_libero_demo"
export HF_HUB_OFFLINE=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONUNBUFFERED=1
export LIBERO_CONFIG_PATH="$DEMO/libero_config"
export PYTHONPATH="$RUN/code:$FLOWSPEC_HOME/third_party/lerobot/src:${PYTHONPATH:-}"
export FLOWSPEC_MANIPULATION_PLAN="$RUN/control_plan.json"
export FLOWSPEC_SOLVER_FROZEN="$RUN/frozen.json"
cd "$RUN/code"
"$VENV/bin/python" - "$RUN" <<'PY'
import json,sys
from pathlib import Path
r=Path(sys.argv[1])
d=json.loads((r/"matched_controls.json").read_text())
assert d["status"]=="COMPLETED"
(r/"frozen.json").write_text(json.dumps({"schedules":d["frozen_schedules"]},indent=2))
PY
test -s "$FLOWSPEC_SOLVER_FROZEN"
# Simulator-only diagnostics: do not equate a numerical gate failure
# with a failed robot task. Always retain the independent gate result.
export FLOWSPEC_DIAGNOSTIC_ALLOW_GATE_FAILURE=1
export FLOWSPEC_REQUIRE_MATCHED_FP32=1
export FLOWSPEC_ARCH_PROPOSALS="$RUN/code/configs/libero_architecture_proposals.json"
"$VENV/bin/python" -m ai_compiler.architecture_plan_selftest
case "${2:?suite}" in
 libero_spatial) ARMS=(eager_dp_cache fast_dp_cache_native fast_dp_cache_arch); SEEDS="44 45";;
 libero_object|libero_goal|libero_10) ARMS=(eager fast_native fast_arch_plan eager_one_step fast_one_step_arch_plan); SEEDS="46";;
 *) exit 2;;
esac
export FLOWSPEC_DEMO_SUITE="$2"
for SEED in $SEEDS; do
export FLOWSPEC_SOLVER_SEED="$SEED"
for TASK in 0 1 2 3 4 5 6 7 8 9; do
    for ARM in "${ARMS[@]}"; do
        # Stop an arm after a hard capture failure, rather than repeating a
        # deterministic infrastructure error for the rest of the suite.
        if test -f "$RUN/blocked_${ARM}"; then continue; fi
        export FLOWSPEC_DEMO_TASK_ID="$TASK" FLOWSPEC_DEMO_ARM="$ARM"
        export FLOWSPEC_DEMO_OUTPUT="$RUN/seed_${SEED}/task_${TASK}/$ARM"
        export TORCHINDUCTOR_CACHE_DIR="$RUN/cache_${ARM}"
        mkdir -p "$FLOWSPEC_DEMO_OUTPUT" "$TORCHINDUCTOR_CACHE_DIR"
        if "$VENV/bin/python" "$RUN/code/benchmarks/libero_solver_rollout.py" --policy.path="$MODEL" --policy.device=cuda \
          --env.type=libero --env.task="$FLOWSPEC_DEMO_SUITE" "--env.task_ids=[$TASK]" \
          --env.observation_height=256 --env.observation_width=256 \
          '--rename_map={"observation.images.image":"observation.images.camera1","observation.images.image2":"observation.images.camera2"}' \
          --eval.n_episodes=1 --eval.batch_size=1 --tf32=false --seed="$SEED" --output_dir="$FLOWSPEC_DEMO_OUTPUT" \
          > "$FLOWSPEC_DEMO_OUTPUT/rollout.log" 2>&1; then
            echo 0 > "$FLOWSPEC_DEMO_OUTPUT/exit_status"
        else
            echo $? > "$FLOWSPEC_DEMO_OUTPUT/exit_status"
            if grep -Eq "cudaErrorStreamCapture|operation not permitted when stream is capturing" "$FLOWSPEC_DEMO_OUTPUT/rollout.log"; then
                printf "%s\n" "$FLOWSPEC_DEMO_OUTPUT" > "$RUN/blocked_${ARM}"
            fi
        fi
    done
done

done
