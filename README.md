# FlowSpec

**FlowSpec: AI-Assisted Multi-Level Specialized Compilation for Iterative VLA
Inference** — USTC Compiler Course H final project.

We study an application-specific **AI compiler** for the iterative flow-matching
denoising loop of **SmolVLA** (Hugging Face LeRobot) on a single **NVIDIA RTX 5090**.
This is a *compiler* project, not a robot-model project: no training, no agentic loop.
Read **[AGENTS.md](AGENTS.md)** first.

## Status
**Phase VII — B=1 AND B=2 deliverables CONFIRMED; cache-robustness
saga closed end-to-end (§10.53–10.86)**. The B=2 pin-table
reproducibility mystery is closed: three INDEPENDENT contamination
mechanisms were identified and fixed — (1) a shared
`TORCHINDUCTOR_CACHE_DIR` feeds stale worker-side `.best_config`
entries (25z41_a: 13 prefill pw kernels silently leak, d83f→6733);
(2) the `autotune_local_cache=False` "leak kill" flag is ITSELF toxic
(25z43 factorial: flag+private-dir still diverged with 113 GEMM
partial-slot misses — the flag changes the inductor_meta baked into
template modules → PyCodeCache key → `TritonTemplateCaller.hash_key` →
table candidate hashes mismatch); (3) 25z45 probe (job 29925, §10.85):
an UNPINNED arm in the same process (the capstone's reduce-overhead
baseline) WRITES its own autotune decisions as 27 `.best_config` files;
the next pinned arm's compile workers read them at pw-module decoration
→ single-launcher CachingAutotuner → the parent atoc hook never fires
for the 12 prefill/VLM kernels whose modules are identical across the
two plans → 9597 drift in every paired-round hybrid arm (gate
correctly FAILed). Cudagraph trees and cuBLAS workspace exonerated;
H2 proved pinned runs are SELF-IDEMPOTENT (multi-request single-plan
serving is safe). **Fixes = private fresh inductor cache dir per pinned
process (startup) + atlc default + `AutotunePin.install()` neutralizes
all `.best_config` in the active cache dir** (for pinned runs those
entries can only harm: the table is the serving surface, pinned arms
write zero).

**Final B=2 confirmation (task25z46, job 29926, §10.86)**: with the
fix, ALL 5 paired-round hybrid arms are golden bitstream
(d83f056284da2262, zero misses, pw 2455/2455, GEMM 400/400, gate PASS
never-relaxed); the neutralization fired exactly 3× (the base-first
rounds) as pre-registered; **ROBUST_ADOPTED: median −0.94ms vs
reduce-overhead, 5/5 wins**; table
`autotune_pin_b2_t25z38_exh_h1.json` re-stamped with golden-bitstream
validation. Both halves of the frozen promotion rule are now satisfied
on the golden bitstream; B=2 stands alongside the B=1 H_triton7
deliverable (−1.497ms). Golden reproduced 7× across the campaign
(25z40/25z41-C/25z43-B/25z43-D/25z44-V/25z45-H1-H2/25z46-V+5×P).

The definitive deterministic system
for B=1 is `t25z33_realloc`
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
(-1.007ms, 15+ bit-identical replays across 4 boards). **The B=1 M=50
denoise GEMM flip/funder space then CLOSED with data** (§10.70–10.72): the
g0 down_proj option draw failed 0/4 draws across 3 structural variants
(C violated 3/4, F 1/4, no draw satisfied both ceilings — the flip's error
redistributes across C/F dimensions in a draw-unpredictable way; dual
funders do not help), completing the chain 25z25 direct-EXHAUSTIVE 3/3
FAIL → 25z27 greedy 0/6 → 25z29 non-argmin 0/6 → funded a5+g4 adopted →
g0 0/4. **Pivot in progress: B=2 workload table family** (§10.71–10.73) —
task 25z36 runs the B=1-proven EXHAUSTIVE adoption loop at B=2 (the 25z25
harness is now B-parameterized via `FLOWSPEC_BATCH`; B=2 envelope from
task25m_b2: C ceiling 0.033893 tighter, F ceiling 0.037088 looser than
B=1); the B=2 DEFAULT-space reference (13 slots, winner-only) exists for
the hybrid fallback. See **[docs/progress.md](docs/progress.md)**
(§10.53–10.83) for the exact, current state and the next executable
commands.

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
