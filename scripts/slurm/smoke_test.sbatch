#!/bin/bash
#SBATCH --job-name=fsp_smoke
#SBATCH --partition=compute
#SBATCH --gres=gpu:rtx_5090:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=/cluster/data/users/yjy/FlowSpec/logs/smoke_test_%j.out
#SBATCH --error=/cluster/data/users/yjy/FlowSpec/logs/smoke_test_%j.err

set -e
source /cluster/home/yjy/FlowSpec/scripts/env.sh
# Compute node has NO internet: load the SmolVLM2-500M VLM + tokenizer from the
# pre-downloaded shared HF cache (on the Data disk), offline.
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

PY=/cluster/data/users/yjy/FlowSpec/environments/flowspec/bin/python
echo "=== hostname: $(hostname) ==="
nvidia-smi
echo "=== python/torch ==="
"$PY" -c "import sys,torch;print(sys.version.split()[0],'torch',torch.__version__,'cuda',torch.cuda.is_available(),torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'n/a')"

echo "=== REAL SMOKE TEST: load SmolVLA + one inference ==="
cd /cluster/home/yjy/FlowSpec
"$PY" benchmarks/run_smolvla.py --mode eager --warmup 2 --iters 3 \
  --out /cluster/data/users/yjy/FlowSpec/results/baseline/smoke_eager.json
echo "SMOKE_DONE"
