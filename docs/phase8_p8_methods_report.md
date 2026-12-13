# Phase VIII §5 — 11-Method Compilation Strategy Comparison (P8)

Real measured results, RTX 5090 (gpu5090), torch 2.9.1+cu128, SmolVLA
denoising steps=10, batch B∈{1,2}, CUDA-event p50/p95 (iters=30,
warmup=5, fixed seeds), never-relaxed task25c gate (6 obs seeds A–F),
separate 1-iteration profiler loop for kernel launch counts, fresh
private Inductor cache per job. Isolation protocol: 5 AI prompts and
10 AI one-shot plans committed+pushed BEFORE any test eval; per-arm
git-hash audit in the results JSON.

- Harness: `benchmarks/task26_p8_methods.py`
- Results: `results/task26_p8_methods_B1.json` / `_B2.json`
  (first-run jobs 30435/30436 invalidated by a harness pin leak,
  §10.98; kept in git history with markers)
- Jobs: **30500 (B=1) / 30501 (B=2)** (clean rerun, ExitCode 0:0)

## 1. Headline table (p50 ms, gate, per-request kernel launches)

### B=1

| method | p50 | gate | launches | install s | peak MB |
|---|---:|---|---:|---:|---:|
| eager | 152.39 | pass | 29161 | 0 | 985.9 |
| torch.compile default | 57.41 | pass | 8760 | 0 | 1071.9 |
| torch.compile reduce-overhead | 29.90 | pass | 6098 | 0 | 985.9 |
| torch.compile stepwise (B2 baseline ref) | 30.02 | pass | 6108 | 0 | 985.9 |
| best manual (rules + pin table) | **18.20** | pass | 3664 | 20.6 | 1137.3 |
| AI: ai-graph | 28.39 | pass | 5214 | 14.1 | 1199.9 |
| AI: ai-region | 23.68 | **FAIL** (obsA 0.0310) | 4795 | 0 | 1131.1 |
| AI: ai-kernel | 29.74 | **FAIL** (obsF 0.0309) | 5775 | 0 | 995.9 |
| AI: ai-runtime | 30.12 | pass | 5218 | 0 | 995.9 |
| AI: **ai-full** | **18.31** | pass | **3459** | 24.3 | 1144.1 |
| random search best (rand_e0f3) | 19.22 | pass | 4021 | 13.7 | 1315.8 |
| budgeted search best | 29.98 | pass | 5440 | 0 | 1075.8 |

### B=2

| method | p50 | gate | launches | install s | peak MB |
|---|---:|---|---:|---:|---:|
| eager | 157.38 | pass | 30011 | 0 | 1031.9 |
| torch.compile default | 61.81 | **FAIL** (obsB 0.0489) | 9478 | 0 | 1110.8 |
| torch.compile reduce-overhead | 36.43 | **FAIL** (obsB 0.0489) | 6334 | 0 | 1026.7 |
| torch.compile stepwise | 36.40 | **FAIL** (obsB 0.0489) | 6327 | 0 | 1026.7 |
| best manual | **24.26** | pass | 3590 | 20.9 | 1222.4 |
| AI: ai-graph | 33.86 | **FAIL** | 5408 | 15.0 | 1246.0 |
| AI: ai-region | 30.22 | **FAIL** (obsB 0.0349) | 5031 | 0 | 1342.2 |
| AI: ai-kernel | 34.77 | **FAIL** (obsB 0.0541) | 5961 | 0 | 1152.0 |
| AI: ai-runtime | 35.80 | **FAIL** | 5444 | 0 | 1045.0 |
| AI: **ai-full** | **24.35** | pass | **3370** | 26.0 | 1231.5 |
| random search (best gate-pass: rand_95b8) | 40.89 | pass | 6185 | 0 | 1247.3 |
| budgeted search | 34.98–38.38 | all FAIL | — | 0 | — |

Best-Measured Reference (post-hoc oracle, reported separately, never
used for decisions): **best_manual in both batches**. rules_auto_select
(deterministic min-cost over the gate-passing measured non-AI pool,
latency scenario) independently picks **best_manual** in both batches.

## 2. Findings

### F1 — AI one-shot decision reaches the oracle within platform noise

ai-full vs best_manual: **+0.109 ms (B=1), +0.097 ms (B=2)** — inside
the execution-state variance band documented in §10.96 (sub-ms paired
diffs on this platform are execution-state dominated; bit-identical
reruns vary ±1 ms). ai-full achieves this with FEWER kernel launches
(3459 vs 3664; 3370 vs 3590) and at B=2 the two independently
authored plan files produce **bit-identical numerics** (max_abs 0.0260
both). The AI arm consumed **zero GPU search budget**: one prompt →
one plan (one-shot offline decision), vs random+budgeted campaigns of
~25–35 GPU-minutes per batch (§3 below).

### F2 — Cross-layer coupling is real and quantified (the §5 thesis)

No single-layer AI arm reproduces the deliverable win:

- ai-region (prefill/denoise/vision mechanisms): −6.3 ms at B=1 but
  **gate-FAIL** — without the numerics axes (fp32_precision lives in
  the ai-kernel scope; parse_plan pre-check legally forbids pairing a
  high-precision pin table with region scope) the error budget is
  exceeded (obsA 0.0310 > 0.03).
- ai-kernel: numerics-only axes, no speedup here (29.74) and gate-FAIL
  at B=1 (obsF 0.0309) — kernel-axis changes alone neither deliver
  the GEMM-table win nor stay in budget.
- ai-runtime: ≈ neutral this session (30.12 vs 30.02 baseline; the
  historical −0.64 ms was a tight-session measurement, §10.96 caveat
  applies).
- ai-graph: −1.6 ms, legal, but far below the stack.

Only **ai-full** — graph passes + region mechanisms + kernel numerics
axes + runtime axes + the gate-verified pin table — is simultaneously
fast, gate-passing, and launch-minimal. The legality coupling
(fp32_precision in ai-kernel scope vs pin table in ai-region scope)
is exactly the cross-layer coordination problem the AI compiler
resolves in one decision and the axis-scoped rule baselines cannot.

### F3 — B=2: the official torch.compile baselines FAIL the error budget

All three official baselines fail the B=2 gate in **two independent
jobs** (obsB 0.0424 first run / 0.0489 rerun vs budget 0.03), with
bit-identical obsB across the three baselines within each job (same
fp32 pipeline). Additionally, B=2 baseline numerics **differ across
jobs** (0.0424 vs 0.0489) — Inductor autotune selection stochasticity
at B=2 (M=100 shapes) makes the official path's numerics
job-dependent. Under the course's never-relaxed budget, the pin+
mechanism stack is not just a speed optimization at B=2 — it is what
makes the compiled system pass the correctness gate at all. The gate
was NOT relaxed; baselines are reported as measured.

### F4 — Random / budgeted search: honest failure modes

- 3 of 8 random plans crash at runtime with
  `cudaErrorStreamCaptureInvalidated` — reproduced across both jobs
  and both batches (cudagraph=true + denoise kv_clone=true corner:
  plan-axis-legal but capture-invalid). These are genuine search
  negatives, not harness artifacts (the §10.98 harness bugs are fixed
  and the previously-crashed max-autotune arms now compile).
- Random search's best gate-passing arm (rand_e0f3, B=1, 19.22 ms)
  still lands ~1.0 ms above the oracle, at the highest peak memory
  (1315.8 MB), and its B=2 counterpart fails the gate.
- Budgeted arms (3 axes, k=4) all stay gate-pass at B=1 but move
  latency ≤0.05 ms off baseline — their sampled axes did not touch
  the load-bearing settings (mode/cudagraph/pin/numerics).
- Stochastic methods are marked non-reproducible in the results
  (`seed=26` fixed for auditability, but outcomes depend on sampling);
  pinned/AI arms are deterministic (golden-hash verified elsewhere).

### F5 — Decision and GPU cost separation (per spec)

| strategy | GPU search cost (per batch) | one-shot decision cost | final p50 vs oracle |
|---|---|---|---|
| rules auto_select | 0 (cost model over measured pool) | 0 | 0 (picks oracle) |
| random search (k=8) | ~1213 s (B=1) / ~1653 s (B=2) | 0 | +1.0 ms (B=1); gate-FAIL (B=2) |
| budgeted search (k=4, 3 axes) | ~412 s / ~470 s | 0 | +11.8 ms (B=1); all FAIL (B=2) |
| AI one-shot (ai-full) | **0** | 1 prompt→plan (offline, committed) | +0.1 ms (both) |
| cold compile (any pinned arm) | 20–26 s fresh-cache install | — | — |

(Search-cost figures = measured per-method wall time in
`search_costs`; max-autotune arms dominate: 425–613 s each.)

### F6 — Launch-count hierarchy

eager ~29–30k → torch.compile ~6.1–6.3k → manual/AI-full stack
~3.4–3.7k (AI-full lowest in both batches). Fewer launches + cudagraph
replay = the launch-bound regime this project targets.

## 3. Reproducibility & protocol notes

- Gate: task25c.gate_check, never relaxed; envelopes from
  task25c_pin_probe_t25c.json (B=1) / task25m_b2_t25m.json (B=2).
- Isolation audit: every AI arm records its prompt/plan file git
  commits (plans last committed 4a25767, prompts 3dc70b4 — before
  eval); no plan was edited post-hoc. The §10.98 harness fix touched
  only measurement code, not decisions.
- Pin integrity (from executor report): B=1 best_manual lookups
  400/400 hits, misses 0; pw 2404/2404; ai-full identical class of
  stats (pin=Y recorded per pinned arm).
- Timing caveat (§10.96): sub-ms differences are within
  execution-state noise; all claims above ≥1 ms are directionally
  robust, F1's +0.1 ms is explicitly "within noise".
- Invalidated first run (§10.98): harness pin leak + prescreen
  staticmethod corruption; both fixed, 81/81 tests pass, rerun above.
## 4. Postscript — §5 v2 after the vision lever (§10.106, jobs 31365/31366, 2026-12-13)

After the vision-layer pin tables landed (§10.102–105) and were
surfaced to the AI context (d0b886a), the §5 protocol was re-run in
a reduced form (fixed 5 arms + AI 5 arms; search arms skipped, so
this is an AI-arm validation, NOT a comparable 11-method rerun; the
original record above is untouched, results in
`task26_p8_methodsv2_B{1,2}.json`):

- Prompts re-rendered from the updated context; ai-full plans
  (vision=cg_consolidated_ma + autotune_pin=autotune_pin_vision_ma_
  t30b{1,2}) committed BEFORE eval (421f9ae); eval's isolation audit
  confirms plan/prompt provenance.
- **AI::ai-full becomes the oracle in both batches**: B=1 17.072ms
  vs best_manual 18.363 (−1.291ms), B=2 23.008 vs 23.895 (−0.887ms);
  both gate PASS, pin 546/546 hits 0 misses, launches 3665→3577 /
  3591→3505.
- 6-obs values item-identical to the task30/31 records (3rd golden
  reproduction); deltas match task31's paired measurements
  (−1.237/−0.933). rules_auto_select still picks best_manual by
  design (non-AI pool only). B=2 official tc baselines still fail
  the gate (third independent reproduction).
- Caveat: board UUIDs unrecorded for these two jobs (task26 sbatch
  case lacked the mandated hostname/nvidia-smi prints — fixed in
  528a049); absolute p50s are session-dependent, the deltas and
  goldens are the load-bearing evidence.

The F1 conclusion ("AI one-shot reaches the oracle with zero GPU
search budget") is therefore reinforced: with a richer mechanism +
table context, the same one-shot AI now selects a configuration that
BEATS the previous deliverable oracle by ~1.3ms (B=1) / ~0.9ms (B=2).
