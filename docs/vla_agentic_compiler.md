# VLA-specific agentic compiler

> Baseline selection, VLA/LLM/VLM distinctions, contribution boundary, and
> fair SOTA protocol: [`docs/vla_baselines_and_sota.md`](vla_baselines_and_sota.md).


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

The candidate generator is architecture-gated and deliberately has a
small primary search path:

1. **Frozen FlowSpec plan** — same-batch control.
2. **Action-chunk GEMM lowering** — supporting kernel optimization for the
   measured B×C action-expert shapes.
3. **FS-APE (primary new pass)** — partial-evaluate the shared timestep branch
   over the fixed Euler schedule; preserve all solver steps and the full action
   chunk.
4. **Cross-step expert K/V reuse (secondary candidate)** — reuse the fixed
   request prefix inside the repeated action-expert loop; only enabled when
   cross-attention layers and request-scoped caching are present.

The agent keeps grouped capture, camera GEMM, action-projection collapse, and
one-kernel suffix fusion as later ablations. They are not the main contribution
and are not promoted without an independent correctness and paired-latency win.

The critic requires finite output and max_abs_diff <= 0.03, verifies that
the requested VLA compiler pass actually ran, and selects by steady-state
host-wall P50. CUDA-event P50 is retained as a device-time diagnostic. Near
ties within 0.5% prefer the simpler plan.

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

### Finite-step action-time partial evaluation (FS-APE)

SmolVLA's action suffix has a fixed 50-token chunk and a 10-point Euler
flow-matching schedule. At each denoising step, the action latent changes, but
the timestep embedding is one vector shared by all action tokens. The first
action-time linear receives the concatenation of the action-dependent hidden
state and that shared timestep embedding.

FS-APE captures the actual solver timesteps from the policy request and checks
that they are unique, strictly descending, and shared across the batch. At
compile time it evaluates the timestep half of the first action-time linear
for every legal timestep and stores the resulting per-step bias table. At
runtime it keeps `action_in_proj` and the action-dependent half of the first
linear, adds the selected precomputed timestep contribution, then runs the
original SiLU and output projection. The rewrite is installed before denoise
FX capture, so the compiled denoise graph sees the specialized dataflow.

This is not solver-step reduction, action-chunk truncation, weight
quantization, or a model-weight rewrite. It preserves all ten solver
evaluations and all fifty output actions. The agent critic requires the full
action-chunk comparison, not only the controller-consumed prefix.

For the current `H=720, C=50, S=10` SmolVLA configuration, the pass removes
`S × C × H² = 259,200,000` runtime multiply-accumulates from the shared
timestep branch per action chunk. This is a theoretical operation-count
reduction for the action-suffix input linears, not an end-to-end speedup claim;
the latter is accepted only after the matched RTX 5090 replay.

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
  not add at least 0.5% over action GEMM. Vision GEMM is excluded from the
  focused default search.
- Projection collapse, one-kernel suffix fusion, grouped capture, and generic
  vision GEMM remain separate ablations. They are not part of the main
  contribution claim or the default agent search.
- Earlier cross-step K/V jobs segfaulted when generic LICM attempted to hoist
  projection chains. The pass was separated from generic LICM. The latest
  B=1 screening completed the cache candidate and passed full-chunk numerical
  validation (P50 17.006 ms vs 17.092 ms control), but the 0.50% change is
  within the near-tie band; no latency claim is made.
- A first attempt to reuse the frozen `smolvla_base` B1 plan on the separate
  `smolvla_libero` replay was rejected before attributing any candidate gain:
  the B1 control itself differed from the eager LIBERO reference by max-abs
  2.055 across the 24-sample screen. Action-GEMM and FS-APE results from that
  run are therefore invalid as compiler-pass measurements. This is a
  checkpoint-specific plan-transfer failure, not evidence against or for
  FS-APE. The LIBERO cross-check now uses the conservative
  `configs/libero_stepwise_default.json` control and gates it against eager
  before running FS-APE.
- The new 4-sample LIBERO smoke passed both the conservative-control and
  FS-APE full-chunk gates: control max-abs 0.009820, FS-APE max-abs 0.012125,
  candidate-vs-control max-abs 0.006908; all four samples passed. Its wall
  P50 was 53.54 ms for control and 54.53 ms for FS-APE, so this is a
  correctness cross-check only, not a latency win. The full all-recorded
  LIBERO FS-APE replay is queued as Slurm job 33243.


- The focused agentic B=1/B=2 screen completed baseline, action GEMM,
  FS-APE, and their interaction on `smolvla_base`. Artifacts:
  `results/agentic_vla_smolvla_base_B1_fsape_20261217.json` and
  `results/agentic_vla_smolvla_base_B2_fsape_20261217.json`. Per-round
  snapshots are written atomically, so later CUDA failure cannot erase
  completed candidate evidence.

## First FS-APE screening result (SmolVLA base, B=1)

A same-process agentic screening run on the primary `smolvla_base` checkpoint
used 5 repeated measurements per candidate, 30 timed iterations per
measurement, the same fixed input/noise, and full 50-action output comparison:

| Candidate | CUDA-event P50 | Max absolute output error | Decision |
|---|---:|---:|---|
| Frozen FlowSpec baseline | 17.092 ms | 0 | Control |
| Action-chunk GEMM | 16.841 ms | 0.017632 | Faster; retain as supporting kernel |
| FS-APE alone | 17.044 ms | 0.021184 | Correct, but only 0.28% faster; inside the 0.5% near-tie band |
| Cross-step expert K/V | 17.006 ms | 0.019267 | Correct, but no clear standalone latency win |

FS-APE passed the complete output gate and its compiler report confirmed the
10-point schedule table was installed. The first screening does **not** show
a meaningful end-to-end gain from FS-APE alone. The next agent search now
tests the interaction `action GEMM + FS-APE`, rather than presenting the
operation-count reduction as a speedup. Host-wall P50 was not retained by this first screen; subsequent runs use wall
P50 for agent selection and keep CUDA-event P50 as a device diagnostic. These
screening values are not paired ABBA/BAAB confidence-interval results and are
not an external SOTA claim.

## Focused agentic interaction screen (SmolVLA base, B1/B2, 2026-12-17)

The pruned agent evaluates exactly four plans per batch: frozen FlowSpec
baseline, action-expert GEMM, FS-APE, and action-GEMM + FS-APE. Each arm used
five independent measurements of 50 timed inferences, fixed input/noise, and
the complete 50-action output. Agent selection uses host-wall P50; CUDA-event
P50 remains a separate device diagnostic. The checkpoint is the primary
`smolvla_base` on RTX 5090.

| Batch | Candidate | Host-wall P50 | Speedup vs frozen baseline | Max abs output error |
|---|---|---:|---:|---:|
| B=1 | Frozen FlowSpec | 16.720 ms | — | 0.017616 |
| B=1 | Action GEMM | 16.438 ms | 1.687% | 0.020332 |
| B=1 | FS-APE alone | 16.737 ms | -0.102% | 0.019975 |
| B=1 | **Action GEMM + FS-APE** | **16.338 ms** | **2.285%** | **0.016608** |
| B=2 | Frozen FlowSpec | 23.790 ms | — | 0.013441 |
| B=2 | Action GEMM | 22.939 ms | 3.577% | 0.013515 |
| B=2 | FS-APE alone | 23.787 ms | 0.013% | 0.013966 |
| B=2 | **Action GEMM + FS-APE** | **22.781 ms** | **4.241%** | **0.014856** |

All candidate outputs have full shapes `[1, 50, 6]` and `[2, 50, 6]`;
all max-absolute errors are below the 0.03 full-chunk gate. FS-APE alone is
not a latency win. Its value appears in the interaction: it adds another
0.608% over Action GEMM for B=1 and 0.689% for B=2. The agent selected the
combined plan for both batches.

The action-GEMM backend patched 51 action-expert FX nodes at B=1 and 50 at
B=2, with BF16 input/output and FP32 accumulation; no quantization or weight
updates are used. The FS-APE compiler report verified all ten solver steps,
all fifty actions, and a per-chunk reduction of 259.2M runtime MACs in the
shared timestep branch.

These are five-repeat agentic screening medians, not ABBA/BAAB confidence
intervals. They establish a candidate worth paired confirmation, not external
SOTA. The previous paired 2.92%/5.59% result remains a separate older
interaction (projection-collapse/grouped capture) and must not be attributed
to FS-APE.

## Additional candidate under end-to-end evaluation: fused action-time kernel

The first isolated tuner was a synthetic BF16 microbenchmark. It is not a
valid tuning artifact for the actual `smolvla_base` checkpoint: inspection of
`model.safetensors` shows `model.action_in_proj` and
`model.action_time_mlp_in` weights/biases are FP32. The earlier BF16 tuner
files have been moved to
`results/archive/action_time_bf16_synthetic_20261217/`; their 1.325x/3.187x
microbenchmark ratios are not used or reported as model results.

The fused Triton kernel now supports the checkpoint's FP32 path. The action
projection uses `tf32x3` Tensor Core dot products, the shared timestep
projection accumulates in FP32, and the output remains FP32. The tuner now
loads the real action/time projection weights and bias from the checkpoint,
constructs action activations through the real `action_in_proj`, and uses a
sinusoidal timestep embedding. Each B=1/B=2 artifact records its dtype and is
gated at max absolute error 0.03 and mean absolute error 0.003. New real-weight tuning jobs 33320/33321 are queued. They use a 24-point
coarse tile search to fit a short Slurm backfill window.

The agentic compiler adds this as a fifth candidate only when the live
architecture facts prove the shared-timestep action path is eligible. The FX
rewrite requires exported proof of zero token stride, matching `[B,C,H]`
action/time shapes, tuned batch/hidden dimensions, bias shape, and equal
supported activation/weight/bias dtypes. It also requires a batch- and
dtype-matched tuning artifact. Unsupported paths remain exact PyTorch and
cannot be reported as a Triton dispatch.

The initial expanded searches 33255/33256 were stopped before completion
because they had started from a commit without runtime dtype/shape proof; their
partial outputs are archived. The subsequent 33294/33295 searches were
cancelled after the real checkpoint's FP32 weights were identified and the
BF16-only tuner was rejected. They are not evidence. The corrected FP32-tuned agentic searches 33327/33328 are dependency-gated on
both tuner jobs. Paired ABBA/BAAB confirmation 33329/33330 and the rebuilt
vla.cpp runtime baseline 33331 are dependency-gated on both agentic searches.


## Current validation

- scripts/run_tests_inline.py: 187/187 tests passed after pruning the default
  agent search to action GEMM, FS-APE, their interaction, and optional
  request-scoped cross-step K/V reuse.
- Paired validation completed for both batch sizes in Slurm jobs 33066/33067;
  those artifacts belong to the earlier projection-collapse/grouped-5
  interaction, not FS-APE.
- The first proposed ABBA/BAAB jobs 33230/33231 were cancelled after adding
  the tuned action-time fused candidate; paired confirmation will target the
  winner of the expanded five-plan search rather than prematurely validating
  the older FS-APE + action-GEMM plan.
- Cross-step cache follow-up jobs 33074/33075 did not reach candidate
  measurement because the CUDA process segfaulted after baseline measurement.
