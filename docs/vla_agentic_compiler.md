# VLA-specific agentic compiler

## Target and compiler boundary

FlowSpec compiles the inference program of Hugging Face LeRobot SmolVLA on one
RTX 5090. It does not train or alter the policy weights. The agent is a
bounded compile-time controller: inspect the concrete VLA architecture, form
compiler candidates, execute them with the same deterministic compiler,
measure end-to-end latency, reject numerical failures, and choose the next
candidate from observed feedback.

The distinction from an LLM/VLM compiler is structural. The VLM computes a
multimodal prefix once per observation. SmolVLA then runs a continuous
flow-matching action expert repeatedly over a fixed-size action chunk. In the
current checkpoint the action chunk has 50 tokens, action width 32, expert
width 720, and 10 solver steps. The timestep embedding is shared across all
50 action tokens within one solver step; the action latent changes between
solver steps. This creates a stable action-token GEMM shape and a shared
timestep branch that ordinary sequence-length tuning does not capture.

## Agent observations and actions

analyze_vla() reads the instantiated model and reports:
- VLM/expert depth and hidden widths;
- action chunk, controller horizon, action dimension, and solver steps;
- camera count, image shapes, patch size, and vision tower shape;
- actual action-expert linear shapes;
- available denoise-region profile data.

The candidate generator is restricted to legal plans:
1. frozen strongest FlowSpec plan;
2. action-expert small-M GEMM lowering;
3. shared-timestep/action fusion;
4. causal action-prefix specialization only when the instantiated action
   suffix has a verified causal mask and the controller horizon is known;
5. cross-step expert K/V reuse only when the instantiated VLA has cross-attention
   expert layers and a request-scoped prefix cache;
6. optional camera-batched vision GEMM only when a measured artifact exists;
7. grouped-5 capture only after a single candidate has been measured;
8. action projection collapse;
9. projection-collapse x action-GEMM interaction, with grouped capture
   tested only if the combined candidate beats baseline;
10. AEEF with the action projection fused into the fixed-step Euler epilogue;
11. full-loop Euler capture without AEEF as a same-scope control;
12. full-loop AEEF, where the fused Triton epilogue is a graphable custom op
    captured inside the same CUDA graph as all solver steps.

The critic requires finite output and max_abs_diff <= 0.03, verifies that
the requested VLA compiler pass actually ran, and compares steady-state
end-to-end P50. Near ties within 0.5% prefer the simpler plan.

## VLA-specific lowering

### Action-chunk small-M GEMM

After torch.export and the shared-input fusion pass, the FX lowering replaces
only measured aten.linear nodes whose runtime shape is exactly M=B*C and
whose (N,K) shape has a measured winner. The Triton kernel uses BF16 inputs
and outputs with FP32 accumulation. It falls back to stock F.linear for
other shapes, dtypes, or action-token counts. The patch is applied to the
exported denoise graph, not to module forward before FakeTensor tracing.

### Shared-timestep/action fusion

The suffix path is [action_token, timestep] -> Linear -> SiLU. The timestep
is identical for all action tokens in a denoise step. The fused kernel avoids
the expanded [B,C,2H] concatenation and computes the action projection,
shared timestep contribution, and SiLU in one kernel.

### Causal action-prefix specialization

The action expert emits a causal 50-token chunk, but the LIBERO controller
consumes the first 10 actions before requesting a new observation. The first
H action outputs cannot depend on future tokens H..C-1. The compiler verifies
the instantiated suffix mask and tests three legal shapes: full-shape QKV and
attention as a numerical control; full-row QKV with compact H-query attention;
and compact H-row QKV plus attention with FP32 accumulation. All 10 solver
steps remain. Only work for action tokens that the controller will not execute
is removed. The numerical critic compares the complete consumed prefix against
the frozen compiled baseline.

### Cross-step expert K/V reuse

SmolVLA's VLM prefix is computed once for an observation and then consumed by
the action expert across all flow-matching denoise steps. In the alternating
cross-attention layers, the expert-side k_proj and v_proj operate on the same
prefix K/V every step; only the action queries change. The pass precomputes
those expert K/V projections once per request and reuses them in subsequent
cross-attention calls. For 8 cross-attention layers and 10 solver steps, this
reduces the repeated projection count from 160 to 16 per action chunk (144
projection calls avoided). The cache lives on that request's DynamicCache,
so a new observation cannot reuse stale context. The agent prunes the pass for
models without cross-attention expert layers or without use_cache=True.

The VLA-specific pass is kept separate from generic per-request LICM: the
expert K/V projections are consumed through the VLA cross-attention path and
are not represented as ordinary single-user linear chains in the denoise FX
graph. The cache candidate therefore retains shared-input fusion but removes
the unrelated generic LICM rewrite.

### Action-Head/Euler Epilogue Fusion (AEEF)

SmolVLA's denoise step ends with a linear action projection. The flow solver
immediately consumes that velocity in a residual update:

\[
v_k = W_a h_k + b_a, \qquad
x_{k+1} = x_k + \Delta t\,v_k.
\]

AEEF moves the projection to the solver boundary and evaluates the projection,
time-step scaling and residual add in one Triton GEMM epilogue. This removes
the materialized velocity and scaled-velocity tensors and avoids separate
pointwise update launches. It keeps every denoise step, every action token and
the original action weights.

Two execution scopes are evaluated independently:

- **Per-unit:** the denoise region is compiled as before; the fused epilogue
  runs directly after each denoise step.
- **Full-loop:** the compiler captures all dependent Euler steps in one graph.
  AEEF is registered as a torch.library custom op, so the Triton epilogue is
  captured inside that same graph instead of falling back to an eager launch.

The agent measures a full-loop baseline without AEEF before testing full-loop
AEEF. It requires a compiler report proving that the custom op was captured;
a candidate that merely installs the pass but misses graph capture is rejected.
The full 50-token action chunk is compared against the matching baseline, not
just the 10-token controller prefix. RTC, hard-prefix and nonuniform-schedule
paths are not rewritten.

### Action projection collapse

The adjacent affine maps in the action input path can be composed:
W_eff = W_time_action @ W_action and
b_eff = W_time_action @ b_action + b_time. This removes the intermediate
hidden-width action activation and its per-token hidden-to-hidden projection.
The shared timestep branch remains one projection per denoise step. The
transformation is accepted only under the same end-to-end numerical gate.

## Paired end-to-end validation (2026-12-17)

The agent's screening runs selected one VLA-specific plan per batch. These
selections were then checked in a separate alternating ABBA/BAAB paired
experiment: five pairs, 40 CUDA-event iterations per measurement, fixed model,
input and noise, with the frozen strongest FlowSpec plan as the control.

| Batch | Selected VLA plan | Baseline P50 | Candidate P50 | Paired speedup | 95% bootstrap CI |
|---|---|---:|---:|---:|---:|
| 1 | action-expert GEMM + action-projection collapse | 16.6085 ms | 16.1505 ms | 2.92% | [2.30%, 3.42%] |
| 2 | action-expert GEMM + grouped-5 denoising | 23.7245 ms | 22.4685 ms | 5.59% | [5.11%, 6.03%] |

Numerical gate: all candidate outputs finite; maximum absolute error was
0.017632 for B=1 and 0.014458 for B=2 (threshold 0.03). The candidate and
baseline execution fingerprints differ. The paired results are archived at
results/paired_vla_B1_projection_gemm_confirm.json and
results/paired_vla_B2_projection_gemm_confirm.json.

**Workload boundary:** the harness calls the actual SmolVLA weights and full
predict_action_chunk path, but run_smolvla.py builds its inputs from random
image pixels, random valid language token IDs, random robot state, and fixed
initial noise. The shapes come from the real checkpoint's feature specs; the
observations are not recorded LIBERO frames or simulator episodes. Therefore
the paired numbers above establish numerical behavior and steady-state
compiler latency on fixed-shape synthetic inputs, not task success and not
an external-SOTA win. The external 2026 comparison and fair reproduction
rules are in [2026 SOTA comparison](2026_sota_comparison.md).

The B=1 winning interaction composes the adjacent action-input and
action-time affine maps, removes the intermediate H-wide action activation,
then applies measured small-M GEMM schedules to the action expert. B=2's
agent selected the simpler action-expert GEMM plus grouped-5 capture; the
more complex projection-collapse interaction was inside the 0.5% near-tie
band and was not preferred. This is batch-aware plan selection, not a
single fixed pass stack.

These are statistically positive gains over the frozen FlowSpec internal
baseline. They are NOT yet a claim of beating every published external VLA
compiler or inference-acceleration SOTA; that requires matched hardware,
model checkpoint, action chunk, precision, and end-to-end protocol.

### Rejected or unconfirmed branches

- Camera-batched SigLIP GEMMs had strong isolated B=1 kernel results, but the
  end-to-end vision-only arm did not beat baseline and the combined arm did
  not add at least 0.5% over action GEMM. The agent therefore prunes vision
  GEMM from the current search.
- The action-suffix one-kernel Triton fusion and cross-step expert K/V cache
  remain experimental. The latter's generic LICM dependency was removed:
  its VLA runtime cache is now tested independently of generic LICM. The
  latest paired jobs hit a CUDA process segmentation fault after the baseline
  arm, before a candidate result was recorded; no performance claim is made.
- Earlier multi-candidate runs crashed after the baseline/action-GEMM arm.
  The search harness now launches every candidate in a fresh Python/CUDA
  process and gives each candidate separate Inductor, Pin Cache and IR
  directories. A frozen compiled-baseline output is handed to later workers,
  so every candidate is checked against the same B1 plan rather than against
  an unrelated eager output. This removes cross-candidate CUDA/graph state
  contamination; the matched 5090 run is still required to validate runtime
  behavior and performance.

## Current validation

- scripts/run_tests_inline.py: 180/180 tests passed after the VLA action GEMM
  FX lowering and the LICM-independent cross-step cache candidate change.
- Paired validation completed for both batch sizes in Slurm jobs 33066/33067.
- The selected plans and paired metrics are stored in the two
  paired_vla_*_projection_gemm_confirm.json artifacts.
- Cross-step cache follow-up jobs 33074/33075 did not reach candidate
  measurement because the CUDA process segfaulted after baseline measurement.


## 2026-12-18 compiler and evaluation update

### Causal action-prefix lowering

SmolVLA's action suffix uses a verified causal mask. If the controller consumes
only the first H actions of a C-token chunk, those first H outputs cannot
depend on future action tokens H..C-1. The agent now tests three increasingly
aggressive implementations while retaining all flow-matching solver steps:

1. **Shape-preserving prefix:** execute H action tokens, retain full-chunk QKV
   projection and attention reduction shapes as the numerical control.
2. **Compact attention:** retain full-row QKV projections, but shrink attention
   query work to H.
3. **Compact QKV + attention:** shrink both QKV projection rows and attention
   to H, using FP32 QKV accumulation and FP32 action attention before casting
   back to the model dtype.

The pass verifies the actual suffix mask is lower triangular, rejects RTC and
per-request horizon overrides, and restores every patched module on cleanup.
The agent's critic compares only the controller-consumed prefix for these
candidates, while full-chunk candidates retain full-chunk comparison. The
compact variants are measured candidates, not assumed wins.

### Isolated candidate execution and numerical reference

Each candidate now runs in a new process with independent CUDA, TorchInductor,
Pin Cache and IR state. The baseline worker saves the actual B1 compiled
output; all later candidates load that frozen tensor and compare their
consumed actions against it. The baseline itself is checked against eager
SmolVLA using the established 0.03 max-absolute-error gate. This prevents
baseline rounding drift from incorrectly rejecting all candidates under a
stricter 0.01 gate and prevents one candidate's CUDA Graph state from leaking
into another.

### Matched external runtime protocol

The B=1 agentic worker now uses the deterministic input recipe from
`vla.cpp/src/serving/vla-bench.cpp`: two 512x512 RGB views, token IDs 1..16,
the real 8-D state padded by the model to 32, a 50x32 initial-noise tensor,
and 10 Euler steps. State and noise are generated with float32 arithmetic to
match the C++ reference. The measured host wall time includes input refresh,
the policy call and CPU action handoff; CUDA-event latency is reported
separately. The vla.cpp arm runs three independent 30-repetition rounds, and
FlowSpec evaluates each candidate in three isolated 30-iteration repetitions.

The matched full-chunk SOTA comparison uses the frozen FlowSpec B1 plan and
the fastest numerically correct full-chunk agent candidate against a local
vla.cpp build using a GGUF conversion of the same SmolVLA checkpoint.
Controller-horizon candidates execute fewer action tokens, so they are
reported separately and excluded from the full-chunk SOTA claim. It records
the vla.cpp source
commit, binary SHA-256 and GGUF SHA-256. The run is queued on the RTX 5090;
no external-SOTA win is claimed until the measurements and correctness report
are complete.

### Latest code validation

At commit `a76db889d7726f04b424f5ba1ec0ea78dd2e7a1e`, the targeted VLA
compiler, candidate-ordering, isolation, action-Euler, pass, matched-runtime
and comparison tests passed: **50 passed, 2 skipped**. This is unit/regression validation, not a
latency result.
