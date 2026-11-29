#!/bin/bash
#SBATCH --job-name=fsp_probe
#SBATCH --partition=compute
#SBATCH --gres=gpu:rtx_5090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --output=/cluster/data/users/yjy/FlowSpec/logs/probe_env_%j.out
#SBATCH --error=/cluster/data/users/yjy/FlowSpec/logs/probe_env_%j.err

set +e
source /cluster/home/yjy/FlowSpec/scripts/env.sh
echo "================ PROBE START ================"
echo "[$(date)] job=$SLURM_JOB_ID node=$(hostname)"
echo "---- nvidia-smi ----"
nvidia-smi 2>&1 | head -25
echo "---- module system ----"
type module 2>&1 | head -2
module avail 2>&1 | head -40
echo "---- PATH pythons ----"
for p in python3 python; do
  echo "-- $p -> $(command -v $p) $( $p --version 2>&1 ) --"
done
echo "---- conda ----"
type conda 2>&1 | head -2
conda env list 2>&1 | head -30
echo "---- find conda bases ----"
find /opt /usr/local /software /cluster/shared /cluster/users -maxdepth 3 -name conda -type f 2>/dev/null | head
echo "---- torch check across pythons ----"
for py in $(compgen -c | grep -E '^python[0-9.]*$' | sort -u); do
  echo "-- $py --"
  $py - <<'PYEOF' 2>&1 | head -8
import sys; print("py", sys.version.split()[0])
try:
    import torch; print("torch", torch.__version__, "cuda", torch.version.cuda, "avail", torch.cuda.is_available())
    if torch.cuda.is_available(): print("dev", torch.cuda.get_device_name(0), "cap", torch.cuda.get_device_capability(0))
except Exception as e: print("no torch:", type(e).__name__, str(e)[:80])
try:
    import triton; print("triton", triton.__version__)
except Exception as e: print("no triton", str(e)[:60])
try:
    import tilelang; print("tilelang", getattr(tilelang,"__version__","?"))
except Exception as e: print("no tilelang", str(e)[:60])
PYEOF
done
echo "---- compilers ----"
for c in gcc g++ cc; do echo "-- $c -> $(command -v $c) $( $c --version 2>&1 | head -1 ) --"; done
echo "---- nsight ----"
command -v nsys 2>&1; ls /opt/nvidia/nsight* /usr/local/cuda/bin/nsys 2>/dev/null | head
echo "---- cuda toolkit ----"
ls /usr/local/cuda* -d 2>/dev/null; nvcc --version 2>&1 | tail -3
echo "---- network ----"
timeout 8 bash -c 'curl -sI https://huggingface.co 2>&1 | head -3'
timeout 8 bash -c 'curl -sI https://github.com 2>&1 | head -3'
echo "---- disk ----"
df -h /cluster/data /cluster/home 2>&1 | tail -3
echo "================ PROBE END ================"
