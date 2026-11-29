# FlowSpec — Progress / Continuity Log

> This is the single source of truth for "where are we". Update after every step.
> Any agent (human or AI) should be able to resume from here without other context.

## Status: Phase 0 (environment) — in progress

### Done
- [x] P0 Cluster recon: confirmed paths, Slurm partition `compute`, node `gpu5090`,
      GRES `gpu:rtx_5090` (8 on node, request 1), no account/qos. See docs/environment.md.
- [x] Slurm env probe (job **28188**): RTX 5090, driver 580.173.02, CUDA 13.0, ~32GB,
      sm_100. No conda/module on compute node. nsys present.
- [x] P1 Directory structure created (code in Home, data in Data).
- [x] `scripts/env.sh` (central path/env config), `.gitignore`, git init, `AGENTS.md`.
- [x] `docs/environment.md`, this log.
- [x] Network map: github+PyPI ok on login; huggingface.co blocked → use hf-mirror.
- [x] Miniconda installer downloaded to Data/environments (213MB).

### In progress
- [ ] Miniconda base install (Data/environments/miniconda3).
- [ ] LeRobot shallow clone → `third_party/lerobot` (NFS-slow).
- [ ] Create conda env `flowspec` (py3.11) + install torch cu128, lerobot, triton, tilelang.

### Not started
- [ ] P3 Download SmolVLA weights → Data/checkpoints (via hf-mirror).
- [ ] P4 Read SmolVLA source, build architecture/callgraph/tensor-shape docs.
- [ ] P5 Run official model via Slurm (smoke test).
- [ ] P6 Baselines B0–B4.  P7 Profiling.  P8 FX IR extraction.
- [ ] P9 TileLang validation.  P10 Compiler infra + first pass prototype.

### Current code state
- git repo initialized; no commits yet (commit after env build).
- LeRobot commit: _pending (clone in progress)_.

### Slurm jobs
| JobID | name | status | note |
|---|---|---|---|
| 28188 | fsp_probe | completed | environment probe |

### Next executable commands
```bash
# 1. finish/verify miniconda + build env (login node, has network)
source /cluster/data/users/yjy/FlowSpec/environments/miniconda3/etc/profile.d/conda.sh
conda env create -f /cluster/home/yjy/FlowSpec/environment-flowspec.yml   # TODO
# 2. download weights on login node
export HF_ENDPOINT=https://hf-mirror.com
huggingface-cli download lerobot/smolvla_base --local-dir /cluster/data/users/yjy/FlowSpec/checkpoints/smolvla_base
# 3. smoke test
sbatch /cluster/home/yjy/FlowSpec/scripts/slurm/smoke_test.sbatch         # TODO
```

### Failures / blockers
- `huggingface.co` blocked from cluster → must use `HF_ENDPOINT=https://hf-mirror.com`.
- write_file tool intermittently rejected long content this session → used shell heredocs.
