#!/bin/bash
#SBATCH --job-name=fs_p1_tlfix3
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:rtx_5090:1
#SBATCH --time=00:40:00
#SBATCH --output=/cluster/data/users/yjy/FlowSpec/logs/p1_tldiag3_%j.out
set -x
source /cluster/home/yjy/FlowSpec/scripts/env.sh
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
source /cluster/data/users/yjy/FlowSpec/environments/miniconda3/etc/profile.d/conda.sh
conda activate /cluster/data/users/yjy/FlowSpec/environments/flowspec
cd /cluster/home/yjy/FlowSpec
# P1.2 retry: CUDA 12.9.86 nvcc (conda, separate prefix — flowspec env untouched)
export CUDA_HOME=/cluster/data/users/yjy/FlowSpec/environments/cuda129
export PATH="$CUDA_HOME/bin:$PATH"
nvcc --version | tail -1
ls /usr/local/ | grep -i cuda || true
/usr/local/cuda/bin/nvcc --version 2>/dev/null | tail -1 || true
# run 1: tilelang auto target (sm_120a) with the new nvcc
python benchmarks/tilelang_fix_probe.py --override-target none \
  --out results/tilelang_fix_probe_auto.json
# run 2: forced base sm_120
python benchmarks/tilelang_fix_probe.py --override-target sm_120 \
  --out results/tilelang_fix_probe_sm120.json