# FlowSpec — Environment

Cluster-confirmed facts (probed 2026-11-29). Do not assume; re-verify if things break.

## Cluster
| Item | Value |
|---|---|
| Login node | `login5090` |
| User / HOME | `yjy` / `/cluster/home/yjy` (NFS, 126G free) |
| Data filesystem | `/cluster/data` (NFS, 5.0T free) |
| Project Data root | `/cluster/data/users/yjy/FlowSpec` |
| Project code root | `/cluster/home/yjy/FlowSpec` |
| Slurm partition | `compute` |
| GPU node | `gpu5090` (128 CPU, 550G RAM) |
| GPU GRES | `gpu:rtx_5090` (node has **8**; we request **1**) |
| Account / QOS | not required |

## GPU (compute node, from `nvidia-smi` probe, job 28188)
- Device: **NVIDIA GeForce RTX 5090**, 32607 MiB (~32 GB)
- Driver: **580.173.02**
- CUDA runtime reported by driver: **13.0**
- Architecture: Blackwell → **sm_100** (need a Blackwell-capable PyTorch/Triton build)
- Nsight Systems: `/usr/local/cuda/bin/nsys` (present)
- CUDA toolkit dir: `/usr/local/cuda` (`nvcc` not on default PATH)

## Login node software
- OS: Ubuntu 22.04
- `python3`: 3.10.12 (system, **no pip**)
- `gcc`/`g++`: 11.4.0
- **No** LFS `module` system. **No** system conda. **No** `nvidia-smi`.
- The old `~/build_env.sh` (`module load Anaconda3`) does **not** work on this cluster.

## Network (login node)
- `github.com`: reachable
- `pypi.org` + tuna mirror: reachable
- `huggingface.co`: **blocked** → use **`HF_ENDPOINT=https://hf-mirror.com`**
- compute node: internet appears restricted → do all downloads on login, stage on Data disk

## Python environment (self-built on Data disk)
- Base: Miniconda at `/cluster/data/users/yjy/FlowSpec/environments/miniconda3`
- Env name: **`flowspec`** (created under the same environments dir)
- Target stack: Python 3.11, PyTorch **2.9.x + cu128** (Blackwell/sm_100 support),
  LeRobot, Triton (bundled), TileLang.
- Activation from any slurm job:
  `source /cluster/data/users/yjy/FlowSpec/environments/miniconda3/etc/profile.d/conda.sh`
  `conda activate /cluster/data/users/yjy/FlowSpec/environments/flowspec`

## Versions actually used (env `flowspec`, confirmed 2026-11-29)
| Package | Version |
|---|---|
| Python | 3.12.16 (LeRobot 0.7.1 hard-requires >=3.12; 3.11 rejected) |
| torch | 2.9.1+cu128 |
| CUDA (torch build) | 12.8 |
| triton | 3.5.1 |
| lerobot | 0.7.1 (vendored @ `712d75a8`) |
| transformers | 5.22.2 |
| huggingface-hub | 2.5.0 |
| numpy | 2.2.6 |
| TileLang | _(not installed yet — Phase 9)_ |

Conda base: `miniconda3` (conda 26.9.4). Env built on login node via tuna
conda-forge (`--override-channels`; `defaults` is ToS-gated here), then used from
the compute node by absolute path.
