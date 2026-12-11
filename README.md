# FlowSpec

**FlowSpec: AI-Assisted Multi-Level Specialized Compilation for Iterative VLA
Inference** — USTC Compiler Course H final project.

We study an application-specific **AI compiler** for the iterative flow-matching
denoising loop of **SmolVLA** (Hugging Face LeRobot) on a single **NVIDIA RTX 5090**.
This is a *compiler* project, not a robot-model project: no training, no agentic loop.
Read **[AGENTS.md](AGENTS.md)** first.

## Status
**Phase VII — EXHAUSTIVE-hybrid B=1 deliverable** (§10.53–10.62). The definitive
deterministic system is `H_triton7`
(`results/autotune_pin_denoise_t25z26_hybrid.json`, policy `exhaustive_hybrid`,
workload B=1): captured under `TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_SEARCH_SPACE=
EXHAUSTIVE` (190–645 GEMM candidates/slot vs the default space's handful), with
per-slot selection that **KEEPS** the gate-safe triton→triton flips (tile-shape
changes, reduction properties preserved) and **REVERTS** the cuBLAS→triton M=50
flips back to cuBLAS (swapping the reduction library breaks the numerics gate),
with epilogue-fusion timings re-frozen under that selection. Task 25z28 capstone
(job 29864): **3 fresh-process replays bit-identical + ZERO runtime benchmarks +
never-relaxed gate PASS + cross-job reproducible** (obs-A hash 0bbe4907), and
steady-state GPU kernel time **median -1.497ms vs reduce-overhead, 5/5 wins** —
faster than the fusion-pinned t25z20 table's -1.007ms because EXHAUSTIVE finds
finer-tile Triton templates the default space misses. The M=50 denoise
cuBLAS→triton perf win (-16..-33% per slot, the low-occupancy wmma family) is
**GATE-BLOCKED with data**: task 25z27 (job 29862) measured all 6 flips
individually in perf-gain order — **0/6 is gate-safe** (large flips break obsF,
small flips break obsC; the binding constraint varies by slot and obsF is
non-additive across fusion re-freezes), so H_triton7 is the ceiling of
gate-safe EXHAUSTIVE hybrids at B=1. Earlier fusion-pinned deliverable
(`t25z20_fusion.json`, -1.007ms, 15+ bit-identical replays across 4 boards)
remains valid and gate-verified. **Next research phase**: reduction-preserving
M=50 GEMM optimization (TileLang/hand-tuned Triton matching cuBLAS accumulation
order; fusion-only optimization) — Inductor template swaps are exhausted.
See **[docs/progress.md](docs/progress.md)** (§10.53–10.62) for the exact,
current state and the next executable commands.

## Layout
```
FlowSpec/                  # code (git) — /cluster/home/yjy/FlowSpec
├── AGENTS.md              # project contract for any agent
├── scripts/               # env.sh (paths), build_env.sh, slurm/
├── benchmarks/            # run_smolvla.py (B0–B3 harness)
├── frontend/ compiler/ backend/ ai_compiler/ runtime/   # (stubs; see plan)
├── ai_compiler/strategy.py# one-shot strategy schema + legality validator
├── configs/               # strategy.schema.json + example
├── tests/                 # CPU-only unit tests (run on login node)
├── third_party/           # lerobot, tilelang (vendored, not tracked)
└── docs/                  # environment, architecture, callgraph, tensor_shapes,
                           # optimization_opportunities, baseline_report, progress
Data: /cluster/data/users/yjy/FlowSpec   # checkpoints, caches, envs, results, logs
```

## Quick start (after env is built)
```bash
source scripts/env.sh
# on a GPU node via slurm:
sbatch scripts/slurm/smoke_test.sbatch
sbatch scripts/slurm/benchmark_eager.sbatch
python benchmarks/run_smolvla.py --mode eager --iters 50 --warmup 10
```

## What we found (source-verified)
- SmolVLA = frozen SmolVLM2-500M VLM + narrower action expert, cross-attention coupled.
- Inference = one-time prefix prefill (fills KV cache) + a **10-step** Euler denoise loop.
- **Two confirmed, high-value, low-risk optimization targets**:
  1. Cross-attn **KV-projection hoisting** (160 → 16 GEMMs).
  2. **Temporal partial evaluation** in `embed_suffix`.
  Details + more: **[docs/optimization_opportunities.md](docs/optimization_opportunities.md)**.
