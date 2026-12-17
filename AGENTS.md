# FlowSpec — AGENTS.md

> Project: **FlowSpec** — AI-Assisted Multi-Level Specialized Compilation for
> Iterative VLA Inference (USTC Compiler Course H, final project).
> Target model: Hugging Face LeRobot **SmolVLA**. Hardware: **1× NVIDIA RTX 5090**.
>
> Read this file first. It is the contract for any AI coding agent continuing the work.

## 1. Research goal
Build an application-specific AI **compiler** (not a robot model) that exploits the
program structure of SmolVLA's *iterative flow-matching denoising* loop:
high-level IR specialization + cross-iteration optimization, hardware-aware kernel
lowering (TorchInductor / TileLang), and a comparison of rule-based vs AI-assisted
compilation strategies.

**HARD BOUNDARIES (do not cross):**
- Do **NOT** train or fine-tune any model. Inference / compilation / benchmarking only.
- The user has explicitly superseded the original one-shot-only boundary:
  build a **bounded, VLA-specific compile agent** that analyzes the instantiated
  SmolVLA graph, proposes legal compiler transformations, compiles/measures them,
  and uses a numerical/performance critic to choose the next experiment.
  Keep the compiler deterministic and every candidate reproducible. Do not
  build RSI, train a planner, or add a multi-agent search framework.
- Do **NOT** modify the original SmolVLA computation. Correctness must be preserved.
- Reuse mature frameworks (PyTorch, LeRobot, TorchInductor, TileLang) aggressively.

## 2. Directory contract (Home = code, Data = big artifacts)
- **Code** (git-tracked): `/cluster/home/yjy/FlowSpec`
  - `third_party/` (LeRobot, TileLang clones), `frontend/`, `compiler/passes/`,
    `backend/kernels/`, `ai_compiler/`, `runtime/`, `benchmarks/`, `tests/`,
    `scripts/` (+`scripts/slurm/`), `configs/`, `docs/`.
- **Data** (NOT git-tracked): `/cluster/data/users/yjy/FlowSpec`
  - `checkpoints/`, `cache/{huggingface,torch,inductor,triton,tilelang,pip,tmp}`,
    `environments/`, `datasets/`, `profiling/`, `artifacts/`, `results/baseline/`,
    `logs/`.
- **Never** put weights, caches, envs, or profiler traces in Home or in git.
- Always `source scripts/env.sh` in experiment scripts; do not hardcode paths.

## 3. Slurm contract
- Login node: `login5090` (no GPU, no `nvidia-smi`, no conda). GPU work ONLY via Slurm.
- Partition: `compute`. Node: `gpu5090`. GRES: `gpu:rtx_5090` (node has 8; **request 1**).
  No `--account`/`--qos` needed.
- Use `sbatch` for reproducible experiments; `srun` only for interactive debug.
- Every GPU script MUST first print `hostname` + `nvidia-smi` and confirm:
  real RTX 5090, `torch.cuda.is_available()`, device capability.
- Templates live in `scripts/slurm/`.

## 4. Baseline definitions (do not conflate)
- **B0** Eager: official SmolVLA inference path, `model.eval()`,
  `torch.inference_mode()`, batch=1, fixed seed/inputs/noise, official denoising steps.
- **B1** Official `torch.compile` entrypoint (as supported by the vendored LeRobot).
- **B2** TorchInductor default.
- **B3** TorchInductor `mode="reduce-overhead"`.
- **B4** Step-wise (compile one denoise step, loop the call).
Merge baselines that resolve to the same config; record real graph breaks.
Never change model semantics to make a compilation succeed.

## 5. Correctness & performance protocol
- Determinism: fixed seed, fixed input, fixed initial noise, default denoising steps.
- Check output shape + finite (no NaN/Inf).
- Separately report: cold-start compile time, warmup, steady-state latency
  (P50/P95/mean/std over 50–100 iters after ≥10 warmup), peak alloc/reserved memory,
  kernel launch count. Profiler runs are separate from benchmark runs.
- CUDA-event / synchronized timing on GPU. Do not fabricate numbers; mark unknowns
  as "unmeasured".

## 6. Repo hygiene
- `git init` done. Vendor LeRobot/TileLang under `third_party/` (not tracked).
- To deviate from the original model, use an **adapter layer / patch / research
  branch** — never edit the vendored baseline in place. Record diffs.
- `docs/progress.md` is the continuity log: what's done, what ran, real results,
  failures, current code state, Slurm job IDs, next executable commands.

## 7. Next research steps (see docs/implementation_plan.md)
Phase 0 env → 1 download → 2 source analysis → 3 optimization opportunities →
4 baselines → 5 profiling → 6 FX IR extraction → 7 TileLang → 8 compiler infra →
AI strategy interface.
