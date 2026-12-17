# VLA-specific compiler contribution and evaluation

Status: causal action-prefix specialization, request-scoped cross-step expert K/V reuse, and action-head/Euler lowering are implemented as compiler candidates. Per-candidate CUDA process isolation and the matched vla.cpp RTX 5090 harness are in place. Targeted tests pass (50 passed, 2 skipped); the matched runtime job is queued. No external-SOTA claim is made before the measurements complete.

## 1. Thesis

FlowSpec is an AI-assisted compiler for Vision-Language-Action inference. Its VLA-specific compiler contributions exploit three execution invariants that a generic transformer compiler does not see as one unit: **causal action-prefix execution** (future action tokens cannot affect the controller-consumed prefix), **request-scoped cross-step expert K/V reuse** (the multimodal prefix is unchanged across flow-matching steps), and **Action-Head/Euler Epilogue Fusion (AEEF)** (the final action projection is consumed immediately by the Euler residual update). The compiler agent analyzes eligibility, proposes these rewrites and interactions, then accepts or rejects them using matched numerical checks and measured latency.

This is not a new robot policy, a quantization project, or a generic LLM compiler. The contribution is an execution-structure-aware compiler transformation for continuous action generation.

## 2. Why VLA is a different compilation target

| Property | Autoregressive LLM | VLM encoder/prefill | Flow-matching VLA |
|---|---|---|---|
| Input | Token sequence | Images and text | Multi-camera images, language and proprioception |
| Output | Next-token distribution | Representation or text | Continuous action chunk |
| Repeated computation | One step per generated token | Usually one-shot encoding | A finite Euler loop over a changing action latent |
| Loop-carried state | Growing token prefix/KV | Usually none | Action latent (x_k) |
| Stage-known data | Token position | Mostly static encoder inputs | Euler timestep (t_k) from a fixed finite schedule |
| Control consequence | Token quality/throughput | Representation quality | Numerical drift can change a robot action |

For SmolVLA, one observation is encoded into multimodal context; the action expert then predicts a velocity for a 50-token action chunk over 10 Euler steps. The action latent changes at every step, while the solver schedule is known and the final action projection has the same structure at each step.

## 3. Core VLA-specific compiler transformations

### 3.1 Causal action-prefix specialization

The action expert emits a causal 50-token chunk, but the LIBERO controller
consumes the first 10 actions before requesting a new observation. The
compiler verifies the actual action-suffix mask is lower triangular and
specializes execution to the consumed horizon. It tests a conservative
shape-preserving version, a compact-attention version, and a compact-QKV plus
attention version. The latter uses FP32 QKV accumulation and FP32 action
attention to control numerical drift. All flow-matching steps remain; only
causally irrelevant future action tokens are removed.

### 3.2 Request-scoped cross-step expert K/V reuse

The multimodal VLM prefix is constant for one observation, while the action
queries change at each solver step. In the alternating cross-attention expert
layers, the expert-side prefix K/V projections are therefore loop invariants.
The VLA pass computes them once per request and reuses them across the
flow-matching loop. It is separate from generic FX LICM and attaches the
cache to the request's DynamicCache so it cannot leak into a new observation.

### 3.3 Action-Head/Euler Epilogue Fusion (AEEF)

Let (h_k) be the action-expert hidden state at Euler stage (k), and let the
final action projection be (W_a,b_a). The ordinary implementation materializes
the projected velocity and then launches separate elementwise operations:

[
v_k = W_a h_k+b_a,\qquad
x_{k+1}=x_k+\Delta t_k v_k.
]

AEEF lowers the composition directly:

[
x_{k+1}=x_k+\Delta t_k(W_a h_k+b_a).
]

A Triton GEMM epilogue computes the projection and Euler update in one kernel.
It avoids materializing the velocity, scaled-velocity and updated-action
intermediates as separate tensors. The transformation is applied at the VLA
action-head/solver boundary, not indiscriminately to arbitrary linear layers.

AEEF also precomputes the uniform `NOISE_AT_ONE` timestep schedule once on
the target device. Each solver iteration uses a view of the shared schedule
instead of launching a separate `torch.full` operation for each timestep.

**Semantics preserved**
- All 10 Euler steps execute.
- All 50 action tokens and all action dimensions are retained by AEEF.
- No velocity reuse, solver-step skipping, weight update, GT input, or action
  approximation is introduced by AEEF.
- The full action chunk is checked against the unmodified path; installation
  is rolled back if the legality or numerical gate fails.
- RTC/debug-guidance and hard-prefix paths are excluded because their update
  semantics differ from the fixed Euler path.

**Legality conditions**
- SmolVLA's final `action_out_proj` is a linear projection with the expected
  expert-hidden and action dimensions.
- The active solver convention is `NOISE_AT_ONE` with a fixed finite Euler
  schedule.
- The model is in inference mode and RTC/debug guidance is inactive.
- The denoise execution scope is per-unit, so the installed solver wrapper
  and compiled action head have a well-defined lifetime.

## 4. Agentic compiler loop

The agent analyzes the instantiated VLA rather than treating it as an arbitrary transformer. It checks action chunk and controller horizon, causal mask, cross-attention expert layers, request-cache eligibility, action-head dimensions, solver convention, step count, RTC state and compile scope. It creates typed CompilePlan candidates only for transformations whose structural preconditions hold.

An optional `ai-vla` LLM proposal adapter is also wired into this loop. After the baseline is measured, the planner receives the VLA architecture facts, tensor shapes and baseline profile; `parse_plan` applies the `ai-vla` scope mask. The LLM can propose one VLA rewrite, but cannot execute code or bypass validation. The deterministic critic still owns correctness, measured latency and adoption. Without explicit planner configuration and credentials, the structural agent runs and reports that no LLM was used.

The deterministic compiler then:
1. validates the candidate's structural preconditions;
2. measures the frozen FlowSpec baseline;
3. evaluates causal-prefix, cross-step K/V and action-head/Euler candidates
   in isolated CUDA processes;
4. compares each candidate against the frozen compiled-baseline output;
5. verifies that the requested VLA pass actually ran and that CUDA Graph
   capture contains the intended custom operation;
6. measures steady-state latency and retains only numerically correct,
   faster candidates.

The agent is evaluated on its actual candidate decision, not merely on whether a manually authored plan can execute. The matched benchmark records the candidate evaluations and the selected plan.

## 5. Existing infrastructure versus contribution

| Component | Role | Claim |
|---|---|---|
| TorchInductor / CUDA Graph | Compiler/runtime substrate | Existing infrastructure |
| Per-request LICM and shared-input linear fusion | Strong generic compiler baseline | Not individually novel |
| Static camera-body graph | Supporting perception-path optimization | Not the main contribution |
| Request-local KV layout | Architecture-specific supporting optimization | Not the main contribution |
| **Causal action-prefix lowering** | **Remove causally irrelevant future action-token work** | **Primary VLA-specific compiler contribution** |
| **Cross-step expert K/V reuse** | **Hoist invariant prefix projections across the flow-matching loop** | **Primary VLA-specific compiler contribution** |
| AEEF | Action projection + Euler update fusion, with timestep-schedule hoisting | Secondary VLA-specific epilogue fusion |
| FS-APE / legacy affine-stage lowering | Separate ablation and prior candidate | Not the current headline method |
| Agentic CompilePlan search and measured accept/reject loop | System contribution | Must be demonstrated with actual agent evaluations |

## 6. Baselines and 2026 SOTA protocol

### Internal matched baselines

The primary increment is the fastest numerically correct VLA-aware plan versus the same frozen FlowSpec B1 plan. Causal-prefix lowering, cross-step K/V reuse and AEEF are measured independently and in legal combinations. Additional controls include eager SmolVLA and the official LeRobot/TorchInductor path. All arms must use the same checkpoint, device, observation tensors, initial noise, action chunk, solver steps, precision flags and timed API boundary.

### External 2026 systems

- **vla.cpp (2026)** is the direct same-policy runtime baseline. Its SmolVLA benchmark exposes the RTX 5090 configuration and deterministic synthetic input recipe. FlowSpec's matched harness reproduces the two 512×512 views, 16 language tokens, state, initial noise, 50×32 action chunk and 10-step solver, then compares wall-clock P50/P90 against a locally built vla.cpp runtime using a GGUF conversion of the same HF checkpoint.
- **FlashRT / FlashRT-PAI (2026)** are important high-performance VLA runtime/compiler references, but their published headline results use different policies and workloads. They are contextual SOTA, not a same-model result unless reproduced on the same SmolVLA checkpoint and input protocol.
- **FlashVLA (2026)** and **Reflex (ICML 2026)** are relevant VLA execution/serving baselines. Their reported gains must be labeled with their own model, hardware, precision, task and latency boundary.
- **ActionCache** and reduced-step methods change action-generation reuse or solver budget. They are useful algorithmic comparisons, but must not be described as semantics-preserving compiler transformations.

Published speedups from different GPUs, checkpoints, image sizes, view counts, precision modes or solver budgets must never be combined into a false same-condition ranking.

## 7. Evaluation gates

### Real-input replay
- Freeze the 301 recorded input/noise pairs and their hashes.
- Compare B1 per-unit, per-unit AEEF, full-loop baseline, and full-loop AEEF.
- Report full-action and executed-horizon errors separately.
- Report max absolute error, P50/P95 CUDA-event latency, wall latency, memory and setup/compile time.
- Require rollback to reproduce the original path exactly.
- Keep AEEF separate from FS-APE and other legacy candidates.

### Matched vla.cpp comparison
- Same RTX 5090, same SmolVLA HF checkpoint (converted to GGUF for vla.cpp), two 512×512 views, 16 tokens, same state/noise recipe, 50×32 chunk and 10 Euler steps.
- Report both runtimes' P50/P90 and the exact input/precision/runtime configuration.
- If output preprocessing or precision cannot be matched, disclose the difference and do not call it a strict apples-to-apples result.

### Closed-loop LIBERO
Offline latency is not sufficient. Evaluate task success and confidence intervals under the official checkpoint and fixed seeds. If AEEF changes closed-loop success, do not promote it solely because latency improves.

## 8. Claim discipline

The VLA-specific transformations and isolated candidate harness are implemented and regression-tested. The 2026-12-18 matched vla.cpp run is still queued, so no external-SOTA win is established yet. Do not claim global SOTA from the historical internal B1/B2 gains or from published results on different models. The headline claim must be the measured incremental gain of the best numerically correct VLA candidate over both the frozen FlowSpec B1 plan and the matched vla.cpp runtime; closed-loop task success remains a separate requirement.
