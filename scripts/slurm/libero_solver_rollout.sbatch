#!/bin/bash
#SBATCH --job-name=flowspec_libero_solver
#SBATCH --partition=compute
#SBATCH --nodelist=gpu5090
#SBATCH --gres=gpu:rtx_5090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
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
test -s "$FLOWSPEC_SOLVER_FROZEN"
# Preserve existing two published comparisons and run independent, paired
# comparisons on two additional spatial tasks. Also measure fixed torch.compile
# arms on the previously published tasks, without replacing their recordings.
for TASK in 2 3 4; do
    ARMS=(exact fixed_matched specialized specialized_grouped)
    for ARM in "${ARMS[@]}"; do
        export FLOWSPEC_DEMO_TASK_ID="$TASK" FLOWSPEC_DEMO_ARM="$ARM"
        export FLOWSPEC_DEMO_OUTPUT="$RUN/task_${TASK}/$ARM"
        export TORCHINDUCTOR_CACHE_DIR="$RUN/cache_${TASK}_${ARM}"
        mkdir -p "$FLOWSPEC_DEMO_OUTPUT" "$TORCHINDUCTOR_CACHE_DIR"
        if "$VENV/bin/python" "$RUN/code/benchmarks/libero_solver_rollout.py" --policy.path="$MODEL" --policy.device=cuda \
          --env.type=libero --env.task=libero_spatial "--env.task_ids=[$TASK]" \
          --env.observation_height=256 --env.observation_width=256 \
          '--rename_map={"observation.images.image":"observation.images.camera1","observation.images.image2":"observation.images.camera2"}' \
          --eval.n_episodes=1 --eval.batch_size=1 --seed=42 --output_dir="$FLOWSPEC_DEMO_OUTPUT" \
          > "$FLOWSPEC_DEMO_OUTPUT/rollout.log" 2>&1; then
            echo 0 > "$FLOWSPEC_DEMO_OUTPUT/exit_status"
        else
            echo $? > "$FLOWSPEC_DEMO_OUTPUT/exit_status"
        fi
    done
done
