# FlowSpec

**FlowSpec: AI-Assisted Multi-Level Specialized Compilation for Iterative VLA
Inference** — USTC Compiler Course H final project.

We study an application-specific **AI compiler** for the iterative flow-matching
denoising loop of **SmolVLA** (Hugging Face LeRobot) on a single **NVIDIA RTX 5090**.
This is a *compiler* project, not a robot-model project: no training, no agentic loop.
Read **[AGENTS.md](AGENTS.md)** first.

## Status
**Phase VII complete — cross-slot budget reallocation adopted; new B=1 best**
(§10.53–10.68). The definitive deterministic system is now `t25z33_realloc`
(`results/autotune_pin_denoise_t25z33_realloc.json`, policy `budget_reallocation`,
workload B=1): the EXHAUSTIVE-hybrid `H_triton7` base **plus one funded M=50
cuBLAS→triton flip** — reverting slot a5 (time_mlp-in f32_50_32_720)
EXHAUSTIVE→DEFAULT frees error-budget headroom that funds the gate_up
(bf16_50_720_4096) flip, the first previously gate-blocked M=50 flip to pass
the **never-relaxed** numerics gate. Task 25z33 capstone (job 29899, board
GPU-806baa89): **2 fresh-process replays bit-identical (obs-A hash c6868ca4,
reproduced cross-job from the 29894 capture draw) + ZERO runtime benchmarks +
gate PASS (all 6 obs under ceiling, tightest C +0.000403) + paired steady-state
median -0.089ms vs H_triton7, 12/13 wins** (n=13 pre-registered, rule fixed).
Combined with H_triton7's -1.497ms vs reduce-overhead (task 25z28, job 29864:
3 replays bit-identical, 5/5 wins), the derived B=1 stack is ≈ -1.59ms vs
reduce-overhead (not directly paired-measured). Methodology findings folded
into the AI search space (§10.67–10.68): the gate is a **shared per-slot error
budget**; **FRZ is a benchmark draw** — gate-safety of a combo structure is
draw-contingent (same structure passed once, failed once on the same board),
so the adopted unit is the **verified frozen FULL table** (portable,
cross-job bit-identical), never a re-freeze; surgical slot edits are infeasible
(GEMM winner changes cascade into the pw decomposition: 12 pw misses break pin
cleanliness); additive error models do **not** predict combo gates (the
predicted obsF wall never materialized in 5 measurements — obsC/obsA bind).
Earlier deliverables remain valid and gate-verified: `H_triton7`
(`t25z26_hybrid.json`, -1.497ms) and the fusion-pinned `t25z20_fusion.json`
(-1.007ms, 15+ bit-identical replays across 4 boards). **Next research phase**:
g0 (down_proj, biggest-gain flip, additive net +0.358ms) funder-combo option
draws; then pivot candidates = B=2 workload table family / prefill+vision
regions / hand-written reduction-order-matching Triton kernels (TileLang still
broken on sm_120). See **[docs/progress.md](docs/progress.md)** (§10.53–10.68)
for the exact, current state and the next executable commands.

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
