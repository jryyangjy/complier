#!/bin/bash
#SBATCH --job-name=flowspec_libero_ai
#SBATCH --partition=compute
#SBATCH --nodelist=gpu5090
#SBATCH --gres=gpu:rtx_5090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
set -Eeuo pipefail
cd /cluster/home/yjy/FlowSpec
source scripts/env.sh
D="$FLOWSPEC_DATA/artifacts/libero_demo"
RUN="$1"
V="$FLOWSPEC_DATA/environments/flowspec_libero_demo/bin/python"
MODEL="$FLOWSPEC_DATA/checkpoints/smolvla_libero"
export HF_HUB_OFFLINE=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONUNBUFFERED=1 LIBERO_CONFIG_PATH="$D/libero_config"
export PYTHONPATH="$FLOWSPEC_HOME:${PYTHONPATH:-}"
export TORCHINDUCTOR_CACHE_DIR="$RUN/cache_cal"
mkdir -p "$RUN/calibration"
cp "$D/run_20261215_080230/manipulation_calibration/eager_reference.pt" "$RUN/calibration/"
"$V" "$D/calibrate_manipulation.py" --run "$D/run_20261215_080230" --policy "$MODEL" --output "$RUN/calibration" --arm ai --plan "$D/libero_ai_verified_candidate.json"
"$V" -c 'import json,sys; d=json.load(open(sys.argv[1])); assert d["gate_pass"]' "$RUN/calibration/ai.json"
for ARM in eager flowspec; do
 export FLOWSPEC_DEMO_TASK_ID=0 FLOWSPEC_DEMO_ARM="$ARM" FLOWSPEC_DEMO_OUTPUT="$RUN/task_0/$ARM"
 export FLOWSPEC_MANIPULATION_PLAN="$D/libero_ai_verified_candidate.json"
 export TORCHINDUCTOR_CACHE_DIR="$RUN/cache_$ARM"
 mkdir -p "$FLOWSPEC_DEMO_OUTPUT"
 if "$V" "$D/libero_rollout_extended.py" --policy.path="$MODEL" --policy.device=cuda --env.type=libero --env.task=libero_spatial '--env.task_ids=[0]' --env.observation_height=256 --env.observation_width=256 '--rename_map={"observation.images.image":"observation.images.camera1","observation.images.image2":"observation.images.camera2"}' --eval.n_episodes=1 --eval.batch_size=1 --seed=42 --output_dir="$FLOWSPEC_DEMO_OUTPUT" > "$FLOWSPEC_DEMO_OUTPUT/rollout.log" 2>&1; then echo 0 > "$FLOWSPEC_DEMO_OUTPUT/exit_status"; else echo $? > "$FLOWSPEC_DEMO_OUTPUT/exit_status"; fi
done
