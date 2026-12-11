# FlowSpec

**FlowSpec: AI-Assisted Multi-Level Specialized Compilation for Iterative VLA
Inference** — USTC Compiler Course H final project.

We study an application-specific **AI compiler** for the iterative flow-matching
denoising loop of **SmolVLA** (Hugging Face LeRobot) on a single **NVIDIA RTX 5090**.
This is a *compiler* project, not a robot-model project: no training, no agentic loop.
Read **[AGENTS.md](AGENTS.md)** first.

## Status
**Phase VI — B=1 deliverable complete** (§10.53–10.56). A fusion-timing-pinned
max-autotune system (`CompilePlan.autotune_pin` axis +
`results/autotune_pin_denoise_t25z20_fusion.json`: 13 GEMM slots + 39 pointwise
slots + 4 frozen epilogue-fusion benchmark timings) reproduces its gate-passing
REF_A4 draw **bit-identically, 15+ times across 4 RTX 5090 boards × reseed ×
cache mode × the production plan path, with ZERO runtime benchmarks** — the
entire kernel+fusion selection is a deterministic function of the table.
Numerics gate PASS (obsC 0.034502 < 0.035014, never-relaxed rule). Steady-state
GPU kernel time **-1.007ms** vs the reduce-overhead baseline (reproduced on two
boards): the M=50 denoise GEMM family's low-occupancy cuBLASLt wmma kernels
(1246 launches) are replaced by Triton epilogue-fused templates (746 + 500
launches). Fusion-structure space search (task 25z23) is closed WITH DATA:
9 gate-checked perturbations of the 4 pinned fusion timings find no draw
beating REF_A4's margin (0.000512) — the table's structure is locally
optimal. EXHAUSTIVE GEMM search-space probe (task 25z24) concluded
**FLIPS_FOUND**: on the M=50 residual, 8/13 slots flip from cuBLAS to Triton
templates at -18%..-30.6% per call (BLOCK_M=16/N=16 fine tiles) — a real
perf win, but its numerics are un-gated. In flight: task 25z25 (job 29859),
the stage-2 adoption loop that rebuilds B=1 under EXHAUSTIVE with
capture→freeze-fusion→replay-pin per attempt, early-stops at the first
clean gate-PASS draw, and reports draw stability across retries.
See **[docs/progress.md](docs/progress.md)** (§10.53–10.58) for the exact,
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
