# FlowSpec

**FlowSpec: AI-Assisted Multi-Level Specialized Compilation for Iterative VLA
Inference** — USTC Compiler Course H final project.

We study an application-specific **AI compiler** for the iterative flow-matching
denoising loop of **SmolVLA** (Hugging Face LeRobot) on a single **NVIDIA RTX 5090**.
This is a *compiler* project, not a robot-model project: no VLA training or
weight updates. The active extension adds a bounded, VLA-specific
compile-measure-critic agent; it changes compiler plans and generated kernels,
not the policy's learned parameters. Read **[AGENTS.md](AGENTS.md)** first.

## VLA-specific agentic compiler extension (2026-12-17)

SmolVLA is not just a VLM followed by a generic decoder. One observation is
encoded into a fixed visual-language prefix; a separate action expert then
runs a 10-step Euler flow-matching loop over a 50-action chunk. The same
timestep vector is broadcast over all 50 action tokens at a step, while the
action latent changes at every step. This repeated action-time path is the
primary compiler target.

### Core new compiler pass: finite-step action-time partial evaluation (FS-APE)

The compiler captures the policy's actual finite Euler schedule, verifies that
its 10 timestep values are unique, descending, and batch-shared, then
precomputes the timestep half of the first action-time projection for every
solver point. At runtime it keeps the original action-input projection and
action-dependent branch, adds the selected precomputed bias, and runs the
original SiLU/output projection.

- No model weights are changed.
- No action token or solver step is removed.
- The complete 50-action output chunk remains the correctness target.
- For the current H=720, C=50, S=10 configuration, the pass removes
  259.2M multiply-accumulates from the repeated shared-timestep branch per
  action chunk (operation-count estimate, not a latency claim).
- The isolated pass self-test is exact for BF16 and has FP32 max absolute
  error 1.79e-7. The first same-process B=1 screen (CUDA-event P50; host wall was not
  retained in that run) passed the full-chunk correctness gate (max abs 0.021184), but FS-APE alone improved P50 by only
  0.28%, inside the 0.5% near-tie band. The agent now tests FS-APE combined
  with the measured action-GEMM lowering; no standalone speedup claim is made.

### Supporting compiler mechanisms

- **Action-chunk small-M GEMM lowering** supplies measured kernels for the
  repeated B×C action-expert shapes. It is a supporting backend optimization,
  not the novelty claim.
- **Request-scoped cross-step expert K/V reuse** is the second VLA-specific
  candidate: the VLM prefix is fixed within one observation and consumed by
  cross-attention at every denoise step. It is gated on the instantiated
  cross-attention/cache structure and remains experimental until its
  full-request replay is stable.
- Generic prefill/vision compilation and the frozen per-batch FlowSpec plans
  remain the comparison substrate. Projection-collapse and one-kernel suffix
  fusion are secondary ablations, not the main contribution.

### Agentic compile loop

The bounded compiler agent inspects the instantiated model and exported FX
shapes, proposes only architecture-legal plans, invokes the deterministic
compiler, checks that the requested pass actually executed, enforces
max_abs_diff ≤ 0.03 over the full action chunk, measures end-to-end latency,
and selects the next candidate from observed results. Each completed round is
checkpointed so a later CUDA process failure cannot erase earlier evidence.
The agent changes compile plans/kernels, not the learned policy.

### Earlier paired internal evidence (not attributed to FS-APE)

| Batch size | Frozen FlowSpec plan | Previously selected VLA plan | Paired CUDA-event speedup |
|---|---:|---:|---:|
| 1 | 16.6085 ms | 16.1505 ms | 2.92% |
| 2 | 23.7245 ms | 22.4685 ms | 5.59% |

These gains are over our own frozen FlowSpec plans on the primary
`smolvla_base` checkpoint; they are not an external SOTA claim and are not
attributed to FS-APE. The separate `smolvla_libero` workload is used for
transfer validation and the vla.cpp external-runtime comparison. Baseline definitions, external
systems, VLA-vs-LLM/VLM distinctions, and the fair SOTA protocol are in
[docs/vla_baselines_and_sota.md](docs/vla_baselines_and_sota.md).

### Initial four-plan agentic screen (SmolVLA base, 2026-12-17)

| Batch | Frozen FlowSpec | Action GEMM + FS-APE | Host-wall gain |
|---|---:|---:|---:|
| B=1 | 16.720 ms | **16.338 ms** | 2.285% |
| B=2 | 23.790 ms | **22.781 ms** | 4.241% |

Five independent repeats of 50 timed inferences per candidate, fixed
input/noise, full 50-action output. Maximum full-chunk errors are 0.016608
(B=1) and 0.014856 (B=2), both below the 0.03 gate. FS-APE alone does not
improve latency; its combination with action-expert GEMM adds another
0.608% (B=1) and 0.689% (B=2) over GEMM alone. These are screening medians,
not ABBA/BAAB confidence intervals or external SOTA claims. The expanded five-plan search now adds the tuned action-time fused kernel (1.325×/3.187× isolated-kernel speedup for B=1/B=2); its full-policy results are pending. See
[the detailed experiment record](docs/vla_agentic_compiler.md) and
[the baseline protocol](docs/vla_baselines_and_sota.md).


## Current architecture-specialization study (2026-12-16)

**Completed final closed-loop comparison: 120 episodes (jobs 32372–32375).**
FlowSpec specializes the perception–action interface at request scope:
dependency-proven invariant K/V projections, explicit consumer inputs, and
whole-request action-region lowering. The two frozen opt-in alternatives
share the same AI CompilePlan and executor.

| LIBERO suite | Previous FlowSpec | Request IR | Paired reduction |
|---|---:|---:|---:|
| Spatial | 17.52 ms | **16.71 ms** | 4.65% |
| Object | 17.73 ms | **17.03 ms** | 3.96% |
| Goal | 17.34 ms | **16.62 ms** | 4.15% |
| Long | 18.08 ms | **17.24 ms** | 4.66% |

All 50 paired cases retain the task success state (45/50 successes each).
The first-observation executed-horizon gate passes 50/50; full-chunk gate
passes 49/50, with the shared historical outlier retained. The exact-layout
alternative has 20/20 bit-exact first-observation full chunks on Spatial,
18/20 successes and 28.00 ms median latency. Earlier controlled experiments
isolate 4.32% benefit of the exact consumer layout and ~15% benefit of
request IR versus the matched native region baseline.

See [complete evidence and reproduction](docs/request_region_evidence.md),
[frozen plans](configs/libero_architecture_proposals.json), and
[final closed-loop protocol](scripts/slurm/libero_request_final.sbatch).
The new work is cross-task-suite validation within SmolVLA; the frozen
single-Euler and DP-Cache transfer controls are mechanism comparisons, not
official published implementations. The historical course deliverable below
remains unchanged.

## Original course deliverable — FINALIZED (2026-12-13)

**Research phase CLOSED.** Frozen deliverables:
**[configs/final_plans/B1.json](configs/final_plans/B1.json)** (three-layer
stack: denoise-pin t25z33 lineage + vision ma t30b1 + prefill ma t33b1) and
**[configs/final_plans/B2.json](configs/final_plans/B2.json)** (two-layer:
denoise-pin t25z38 + vision ma t30b2).

**§5 v3 final method comparison (§10.112, jobs 31384/31385,
results/task26_p8_methodsv3_B{1,2}.json)** — 12 methods × 2 batches over the
SAME legal candidate space (incl. prefill_mode / prefill_vision / pin_table
axes):

- **B=1**: Eager 157.14ms → ai-full **16.83ms (9.34×)**; vs torch.compile
  reduce-overhead 30.38ms (**1.81×**). ai-full gate PASS, pin 834/834 hits,
  worst_obs = t33b1 golden (**6th cross-job bit-hash reproduction**).
- **B=2**: Eager 169.05ms → ai-full **22.91ms (7.38×)**; official
  torch.compile modes all gate-FAIL (3rd independent reproduction).
  ai-full gate PASS, pin 546/546.
- **AI one-shot = human-best at PLAN level** (ai-full plan field-identical
  to best_manual) with **zero GPU search budget**, vs random search's
  67–77 GPU-min yielding 0/10 measurable gate-passes and budgeted
  autotuning's 3/4 (B=1) / 0/4 (B=2). Single-layer AI arms insufficient /
  gate-FAIL (cross-layer coupling quantified). Timing diffs between the
  identical plans (−6.36ms B=1) are execution-state noise, NOT a perf win
  (honest reporting per §10.96).
- Final test suite: **147/147 PASS** (22 files, inline runner
  scripts/run_tests_inline.py).

**Deliverable docs**:
[docs/compiler_architecture.md](docs/compiler_architecture.md) (pipeline,
module I/O/algorithms/correctness, FlowSpec-vs-PyTorch/Inductor/Triton
split) · [docs/final_report.md](docs/final_report.md) (course-concept
organization, 3 core contributions, v3 data, honest limitations) ·
[docs/presentation_guide.md](docs/presentation_guide.md) (compiler concepts
from scratch, 11 mandated questions, 20 Q&As, demo flow) ·
**[docs/progress.md](docs/progress.md)** (full continuity log §10.1–10.112).

Future work (recorded, NOT to start): B=2 prefill layer (8e-6 margin),
pointwise freeze in build_table, pin-axis fp32 pairing tightening,
CSE/cast-elim benefit measurement, ViT kernel quality line.

### B=1 deliverable (FINAL numerics; fast-board perf claims)

- **System**: rules mechanisms (static cache + prefill reduce-overhead
  + denoise max-autotune + per-unit CUDA graphs + mark_step_begin +
  kv_clone off + TF32 fp32 + bf16 attention QK + cross-camera vision
  batching + LICM/fuse-shared-input passes) + gate-verified pin table
  **`results/autotune_pin_denoise_t25z33_realloc.json`** (policy
  `budget_reallocation`: EXHAUSTIVE-hybrid H_triton7 base + one funded
  M=50 cuBLAS→triton flip via cross-slot error-budget reallocation).
- **Numerics/determinism (VERIFIED end-to-end)**: golden
  `c6868ca4e929bd86` reproduced across 4 jobs (29894 capture → 29899
  capstone → 30044 full-protocol rerun: 3 fresh-process replays
  bit-identical, zero runtime benchmarks, 26 paired arms all gate PASS
  under the never-relaxed gate, §10.95).
- **Perf (authoritative, fast-board 806baa89)**: −1.497ms median 5/5
  vs reduce-overhead (H_triton7 base, task25z28) and −0.089ms 12/13
  over it (budget_reallocation, task25z33) → ≈ −1.59ms derived stack.
- **Post-denoise vision lever (§10.101–103, task29/30/31) — ADOPTED**:
  vision-region max-autotune (`cg_consolidated_ma`) wins but unpinned
  installs are gate-FAIL by selection stochasticity (4/5); the
  pin-captured table **`results/autotune_pin_vision_ma_t30b1.json`**
  (frozen-denoise augment of t25z33, 5 vision GEMM slots, task30 job
  30857: replays ×2 bit-identical, 546/546 hits, gate PASS) is
  **VISION_PIN_ROBUST_ADOPTED** by task31's in-job paired confirmation:
  **−1.237ms median 5/5** (board 40c915e4; task29 fast-board paired
  claim −1.076ms 5/5 corroborates), 10/10 gate PASS, both arms
  bit-identical across all installs, mapin bits a cross-job golden
  across 2 boards. B=1 stack: −1.59ms denoise-pin derivation + this
  −1.24ms vision layer.
- **Prefill-backbone layer — ADOPTED (§10.108–111, task32/33/34b)**:
  the prefill VLM backbone GEMMs were the last never-autotuned region
  (1.96ms @ B=1). Isolated probe −0.350ms median 5/5 (region −17%,
  triton kernels also LOWER obs errors); deterministic table
  **`results/autotune_pin_prefill_ma_t33b1.json`** (6 slots, all
  triton; task33 job 31368) paired-confirmed at **−0.272ms median**
  vs the verified deliverable (task34b job 31383, 10/10 gate PASS,
  5th golden reproduction). **B=1 three-layer stack: −1.59 (denoise)
  −1.24 (vision) −0.27 (prefill) ≈ −3.1ms derived.** Side finding
  (§10.110): table merges overwrite POINTWISE tuning entries — merged
  tables must be re-validated on themselves (all adopted tables are).
- **Known platform issue (documented, does not affect the deliverable
  claims above)**: a bimodal TIMING anomaly (identical bitstreams,
  1.7–1.9× gap, fast ~17-19ms vs slow ~31-36ms, intra-round flips)
  reproduced on 2 of 4 boards (cf366ddb t25z47 §10.88; cea0d2b9 t25z49
  §10.94-95); cudagraph instrumentation clean in all 26 arms (not a
  CG mechanism); probe on 3fe4797c did not reproduce (t25z48 §10.90).
  Contaminated reruns are stamped `perf_status=TIMING_CONTAMINATED`
  and their timing medians are NOT perf claims; clock-instrumented
  attribution rerun (t25z50, job 30292) in flight.

### B=2 deliverable (FINAL)

- Pin table **`results/autotune_pin_b2_t25z38_exh_h1.json`** (policy
  `exh_h1_constraint`): golden `d83f056284da2262` reproduced 5/5
  hybrid arms under the full robustness protocol; **−0.94ms median
  5/5 vs reduce-overhead** (task25z46, job 29926, §10.86).
- **Vision layer — ADOPTED (§10.104–105, task30/31 B=2)**:
  **`results/autotune_pin_vision_ma_t30b2.json`** (frozen-denoise
  augment of t25z38; job 30991, fast board): VISION_PIN_GATE_PASS on
  attempt 3/3 — the never-relaxed B=2 budget (thresholds all 0.03)
  correctly rejected 2 of 3 stochastic draws; the passing table is
  bit-identical (replays ×2, 546/546 hits) and a cross-job golden
  (job 31146, board 40c915e4). Paired confirmation
  **VISION_PIN_ROBUST_ADOPTED: −0.933ms median 5/5** (sub-1ms E2E
  diffs — adoption rests on 5/5 consistency + embed-region −0.8ms
  spread 0.03ms + pre-registered ≤−0.5ms threshold; 10/10 gate PASS).
  Gate margin THIN (obsB 0.029992 vs 0.03, 8e-6) — stamped as such.
  B=2 stack: −0.94ms denoise-pin + this −0.93ms vision layer.

### Cache-robustness protocol (prerequisite for any pin table)

Three INDEPENDENT contamination mechanisms were identified and fixed
(§10.82–10.86): (1) a shared `TORCHINDUCTOR_CACHE_DIR` feeds stale
worker-side `.best_config` entries (25z41_a: d83f→6733); (2) the
`autotune_local_cache=False` "leak kill" flag is ITSELF toxic (25z43
factorial: 113 GEMM partial-slot misses — the flag changes the
inductor_meta baked into template modules → candidate-hash mismatch);
(3) an UNPINNED arm in the same process WRITES its own autotune
decisions (25z45/46: unpinned-arm `.best_config` writes → decoration-time
worker reads → atoc bypass → 9597 drift). **Fixes = private fresh
inductor cache dir per pinned process (at startup, before worker
creation — enforced at the unified entry for plan-field pins) + atlc
default + `AutotunePin.install()` neutralizes all `.best_config` in
the active cache dir.** Tables stamped `meta.robustness` record the
protocol standing; `ai_strategy.pin_table_info()` surfaces it.

### Methodology findings (folded into the AI search space)

- The numerics gate acts as a **shared per-slot error budget**: reverting
  one KEEP slot EXHAUSTIVE→DEFAULT can fund a previously gate-blocked
  M=50 cuBLAS→triton flip (the `budget_reallocation` mechanism, task
  25z31/33). Standalone flips are 0/6 gate-safe (25z27 greedy; 25z29
  non-argmin templates also 0/6) — the direction was re-shaped, not
  closed; further funders (g0 down_proj) failed 0/4 draws (§10.70–72).
- **FRZ is a benchmark draw** — combo gate-safety is draw-contingent, so
  the adoptable unit is the **verified frozen FULL table**, never a
  re-freeze; surgical slot edits break pin cleanliness (GEMM winner
  changes cascade into the pointwise decomposition); additive per-slot
  error deltas do **not** predict combo gates (obsC/obsA bind, obsF
  never materialized in 5 measurements).
- Earlier gate-verified deliverables remain valid: `H_triton7`
  (`autotune_pin_denoise_t25z26_hybrid.json`, −1.497ms) and the
  fusion-pinned `t25z20_fusion.json` (−1.007ms, 15+ bit-identical
  replays across 4 boards).
- Phase VIII AI-context machinery: arm-scoped search spaces
  (§10.89), table candidate-legality pre-checks via capture
  provenance (§10.91), the verified mechanism registry
  (`ai_compiler/mechanisms.py`, §10.92), and GPU-side real profiling
  gather into the AI context (§10.93, job 30293 in flight).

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
- Inference = one-time prefix prefill (fills KV cache) + a **10-step** Euler denoise loop over a fixed action chunk.
- **Current VLA-specific compiler contributions**:
  1. **Finite-step action-time partial evaluation (FS-APE)**: precompute the shared timestep branch for the fixed Euler schedule without removing solver steps, actions, or changing weights.
  2. **Action-expert small-M GEMM lowering**: measured BF16 I/O / FP32-accumulation kernels for the repeated action-chunk shapes; no quantization.
  3. **Fused action-time projection + SiLU**: a tuned Triton candidate has 1.325×/3.187× isolated-kernel speedups for B=1/B=2; full-policy accuracy and latency evaluation is still pending.
  4. **Agentic plan selection**: measure each pass and their interactions under a full-action numerical gate.
- Cross-step expert K/V reuse remains experimental; it is not claimed as an adopted end-to-end speedup.
- Baselines, limitations, and external comparison protocol: **[docs/vla_baselines_and_sota.md](docs/vla_baselines_and_sota.md)**.
