#!/bin/bash
#SBATCH --job-name=flowspec_matched_controls
#SBATCH --partition=compute
#SBATCH --nodelist=gpu5090
#SBATCH --gres=gpu:rtx_5090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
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
"$V" -m ai_compiler.solver_reuse
for BACKEND in exact_prefix_controls; do
 export TORCHINDUCTOR_CACHE_DIR="$RUN/cache_$BACKEND"
 export FLOWSPEC_ARTIFACTS="$RUN/ir_$BACKEND"
 mkdir -p "$FLOWSPEC_ARTIFACTS"
 "$V" "$RUN/code/benchmarks/vla_solver_reuse.py" --run "$D/run_20261215_080230" --policy "$MODEL" --plan "$RUN/control_plan.json" --output "$RUN/$BACKEND.json" --frozen "$RUN/frozen.json" --backend "$BACKEND" > "$RUN/$BACKEND.log" 2>&1
done
