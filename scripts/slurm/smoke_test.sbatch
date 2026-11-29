#!/bin/bash
#SBATCH --job-name=fsp_smoke
#SBATCH --partition=compute
#SBATCH --gres=gpu:rtx_5090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:40:00
#SBATCH --output=/cluster/data/users/yjy/FlowSpec/logs/smoke_test_%j.out
#SBATCH --error=/cluster/data/users/yjy/FlowSpec/logs/smoke_test_%j.err

set -e
source /cluster/home/yjy/FlowSpec/scripts/env.sh

# --- mandatory GPU verification ---
echo "=== hostname: $(hostname) ==="
nvidia-smi
source /cluster/data/users/yjy/FlowSpec/environments/miniconda3/etc/profile.d/conda.sh
conda activate /cluster/data/users/yjy/FlowSpec/environments/flowspec

python - <<'PY'
import sys, torch
print("python", sys.version.split()[0])
print("torch", torch.__version__, "cuda_built", torch.version.cuda)
assert torch.cuda.is_available(), "CUDA not available!"
d = torch.cuda.get_device_name(0)
cap = torch.cuda.get_device_capability(0)
mem = torch.cuda.get_device_properties(0).total_memory/1e9
print("device", d, "capability", cap, f"mem {mem:.1f}GB")
x = torch.randn(1024,1024, device="cuda"); y = (x@x).sum().item()
print("cuda matmul ok, sum", y)
try:
    import triton; print("triton", triton.__version__)
except Exception as e: print("no triton", str(e)[:80])
try:
    import lerobot; print("lerobot", getattr(lerobot,"__version__","?"))
except Exception as e: print("lerobot import err:", str(e)[:120])
PY
echo "SMOKE_DONE"
