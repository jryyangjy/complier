#!/bin/bash
#SBATCH --job-name=flowspec_vla_pack
#SBATCH --partition=compute
#SBATCH --nodelist=gpu5090
#SBATCH --gres=gpu:rtx_5090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
set -Eeuo pipefail
cd /cluster/home/yjy/FlowSpec
source scripts/env.sh
hostname
nvidia-smi
RUN="$1"
D="$FLOWSPEC_DATA/artifacts/libero_demo"
V="$FLOWSPEC_DATA/environments/flowspec_libero_demo/bin/python"
MODEL="$FLOWSPEC_DATA/checkpoints/smolvla_libero"
export HF_HUB_OFFLINE=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONUNBUFFERED=1
export PYTHONPATH="$RUN/code:$FLOWSPEC_HOME/third_party/lerobot/src:${PYTHONPATH:-}"
export TORCHINDUCTOR_CACHE_DIR="$RUN/cache_selftest"
"$V" -m ai_compiler.prefix_compaction
"$V" -c 'import torch; assert torch.cuda.is_available() and "5090" in torch.cuda.get_device_name(0); print(torch.cuda.get_device_name(0),torch.cuda.get_device_capability(0))'
cd "$RUN/code"
# Same board, fresh independent processes/caches; alternating ordering.
for label in eager graph_1 compact_1 compact_2 graph_2; do
 arm="${label%%_*}"
 export TORCHINDUCTOR_CACHE_DIR="$RUN/cache_$label"
 export FLOWSPEC_ARTIFACTS="$RUN/ir_$label"
 mkdir -p "$FLOWSPEC_ARTIFACTS"
 "$V" "$RUN/code/benchmarks/vla_prefix_compaction.py" \
   --run "$D/run_20261215_080230" --policy "$MODEL" \
   --output "$RUN/$label.json" --reference "$RUN/reference.pt" \
   --plan "$RUN/control_plan.json" --arm "$arm" \
   > "$RUN/$label.log" 2>&1 || { echo "arm failed: $label"; if test "$label" = eager; then exit 1; fi; }
done
"$V" - "$RUN" <<'PY'
import json,sys,pathlib
p=pathlib.Path(sys.argv[1])
for f in sorted(p.glob("*.json")):
    d=json.loads(f.read_text())
    if "arm" in d:
        print(f.name,{k:d.get(k) for k in ("status","prefix_length","bucket","gate_pass","p50_ms","wall_p50_ms","error")})
PY
