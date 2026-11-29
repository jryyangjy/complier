#!/bin/bash
# FlowSpec central environment configuration. Source from every experiment script.
#
# Design rule (project spec): large artifacts (weights, caches, traces, envs)
# live under the Data filesystem; code/configs live under Home.

# --- Root paths (cluster-confirmed) -------------------------------------------
export FLOWSPEC_HOME="${FLOWSPEC_HOME:-/cluster/home/yjy/FlowSpec}"
export FLOWSPEC_DATA="${FLOWSPEC_DATA:-/cluster/data/users/yjy/FlowSpec}"
export FLOWSPEC_CODE="$FLOWSPEC_HOME"
export FLOWSPEC_CHECKPOINTS="$FLOWSPEC_DATA/checkpoints"

# --- Cache / scratch redirection (keep Home clean) ----------------------------
export HF_HOME="$FLOWSPEC_DATA/cache/huggingface"
export HF_HUB_CACHE="$FLOWSPEC_DATA/cache/huggingface/hub"   # HF_HOME/hub (standard layout)
export HF_DATASETS_CACHE="$FLOWSPEC_DATA/datasets"
export HF_HUB_DOWNLOAD_TIMEOUT=60

export TORCH_HOME="$FLOWSPEC_DATA/cache/torch"
export TORCHINDUCTOR_CACHE_DIR="$FLOWSPEC_DATA/cache/inductor"
export TRITON_CACHE_DIR="$FLOWSPEC_DATA/cache/triton"

export PIP_CACHE_DIR="$FLOWSPEC_DATA/cache/pip"
export XDG_CACHE_HOME="$FLOWSPEC_DATA/cache"
export TMPDIR="$FLOWSPEC_DATA/cache/tmp"

# TileLang/TVMScript cache (verify exact name against chosen version).
export TILELANG_CACHE_DIR="$FLOWSPEC_DATA/cache/tilelang"

# --- Outputs -----------------------------------------------------------------
export FLOWSPEC_RESULTS="$FLOWSPEC_DATA/results"
export FLOWSPEC_PROFILING="$FLOWSPEC_DATA/profiling"
export FLOWSPEC_ARTIFACTS="$FLOWSPEC_DATA/artifacts"
export FLOWSPEC_LOGS="$FLOWSPEC_DATA/logs"

# --- Determinism / runtime ----------------------------------------------------
export CUDA_LAUNCH_BLOCKING="${CUDA_LAUNCH_BLOCKING:-0}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"

# --- Slurm (single RTX 5090 requested; cluster node has 8) --------------------
export FLOWSPEC_SLURM_PARTITION="${FLOWSPEC_SLURM_PARTITION:-compute}"
export FLOWSPEC_GRES="${FLOWSPEC_GRES:-gpu:rtx_5090:1}"

mkdir -p "$TMPDIR" 2>/dev/null || true
echo "[FlowSpec] code=$FLOWSPEC_CODE data=$FLOWSPEC_DATA" >&2
