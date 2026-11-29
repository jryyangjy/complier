#!/bin/bash
# Build the FlowSpec conda environment ON THE DATA DISK (login node has network).
# The compute node has no conda/internet, so the env must be pre-built here.
# Reproducible + idempotent. Usage:  bash scripts/build_env.sh
set -e
source /cluster/home/yjy/FlowSpec/scripts/env.sh
CONDA_BASE="$FLOWSPEC_DATA/environments/miniconda3"
ENV="$FLOWSPEC_DATA/environments/flowspec"
PYVER="${PYVER:-3.12}"   # LeRobot requires Python >= 3.12
TORCH_PIN="${TORCH_PIN:-torch==2.9.1 torchvision==0.24.1}"
PYTORCH_INDEX="https://download.pytorch.org/whl/cu128"
CF_MIRROR="https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge/"
PYBIN="$ENV/bin/python"

source "$CONDA_BASE/etc/profile.d/conda.sh"

if [ ! -x "$PYBIN" ]; then
  echo ">>> creating env at $ENV (python $PYVER) via conda-forge mirror"
  # NOTE: 'defaults' channel is Anaconda ToS-gated on this cluster -> use override-channels.
  conda create -y --override-channels -c "$CF_MIRROR" -p "$ENV" "python=$PYVER" pip git
fi

echo ">>> upgrading pip"
"$PYBIN" -m pip install --upgrade pip

if ! "$PYBIN" -c "import torch" 2>/dev/null; then
  echo ">>> installing $TORCH_PIN from $PYTORCH_INDEX"
  "$PYBIN" -m pip install "$TORCH_PIN" --index-url "$PYTORCH_INDEX"
fi

if ! "$PYBIN" -c "import lerobot" 2>/dev/null; then
  echo ">>> installing LeRobot (editable from vendored source)"
  "$PYBIN" -m pip install -e "$FLOWSPEC_CODE/third_party/lerobot"
fi

echo ">>> installed versions"
"$PYBIN" - <<'PY'
import sys
print("python", sys.version.split()[0])
for m in ("torch","triton","transformers","lerobot"):
    try:
        mod=__import__(m); print(m, getattr(mod,"__version__","?"))
    except Exception as e:
        print(m, "MISSING", str(e)[:80])
try:
    import torch; print("torch.cuda.built", torch.version.cuda)
except Exception: pass
PY
echo "ENV_BUILD_DONE"
