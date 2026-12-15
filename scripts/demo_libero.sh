#!/bin/bash
# Separate application-demo workflow. Do not modify the original benchmark env.
set -Eeuo pipefail
: "${FLOWSPEC_HOME:=/cluster/home/yjy/FlowSpec}"
source "$FLOWSPEC_HOME/scripts/env.sh"
BASE="$FLOWSPEC_DATA/environments/flowspec"
DEMO="$FLOWSPEC_DATA/artifacts/libero_demo"
VENV="$FLOWSPEC_DATA/environments/flowspec_libero_demo"
MODEL="$FLOWSPEC_DATA/checkpoints/smolvla_libero"
mkdir -p "$DEMO/logs"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HUB_DISABLE_XET=1
export HF_HUB_DISABLE_PROGRESS_BARS=1
export PYTHONUNBUFFERED=1
if [[ "${1:-}" == prepare ]]; then
    # login5090: CPU-only dependency and model staging.
    hostname
    if [[ ! -x "$VENV/bin/python" ]]; then
        "$BASE/bin/python" -m venv --system-site-packages "$VENV"
    fi
    printf '%s\n' 'torch==2.9.1+cu128' 'triton==3.5.1' 'transformers==5.22.2' > "$DEMO/constraints.txt"
    "$VENV/bin/python" -m pip install --no-input -c "$DEMO/constraints.txt" 'hf-libero==0.1.5' 'imageio[ffmpeg]'
    "$BASE/bin/hf" download lerobot/smolvla_libero --local-dir "$MODEL"
    "$BASE/bin/hf" download lerobot/libero-assets --repo-type dataset
    "$VENV/bin/python" -m pip freeze > "$DEMO/dependencies.txt"
    sha256sum "$MODEL/config.json" "$MODEL/model.safetensors" > "$DEMO/checkpoint.sha256"
    RUN="$DEMO/run_$(date +%Y%m%d_%H%M%S)"
    mkdir -p "$RUN"
    sbatch --parsable -p compute -w gpu5090 --gres=gpu:rtx_5090:1 --cpus-per-task=8 --mem=32G --time=02:00:00 --job-name=flowspec_libero_demo --output="$DEMO/logs/%x-%j.out" "$DEMO/demo_libero.sh" run "$RUN"
elif [[ "${1:-}" == run ]]; then
    RUN="$2"
    hostname
    nvidia-smi
    export HF_HUB_OFFLINE=1
    export MUJOCO_GL=egl
    export PYOPENGL_PLATFORM=egl
    export PYTHONPATH="$FLOWSPEC_HOME:${PYTHONPATH:-}"
    export TORCHINDUCTOR_CACHE_DIR="$RUN/inductor_cache"
    mkdir -p "$TORCHINDUCTOR_CACHE_DIR"
    # Three fixed task IDs, same seed/checkpoint and camera configuration in both arms.
    for TASK in 0 1 2; do
        for ARM in eager flowspec; do
            export FLOWSPEC_DEMO_TASK_ID="$TASK"
            export FLOWSPEC_DEMO_ARM="$ARM" FLOWSPEC_DEMO_OUTPUT="$RUN/task_${TASK}/$ARM"
            mkdir -p "$FLOWSPEC_DEMO_OUTPUT"
            if "$VENV/bin/python" "$DEMO/libero_rollout.py" --policy.path="$MODEL" --policy.device=cuda \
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
        "$VENV/bin/python" "$DEMO/render_comparison.py" "$RUN/task_${TASK}" || echo "Comparison unavailable for task $TASK"
    done
else
    echo 'Usage: demo_libero.sh prepare' >&2
    exit 2
fi
