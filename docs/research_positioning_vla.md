# VLA-specific research positioning and defense plan

Status: research framing and executable prototype. The FS-APE pass is not a validated performance claim until the full 301-sample replay and closed-loop LIBERO evaluation complete.

## 1. Course-project thesis and system boundary

FlowSpec is an **Agentic AI compiler specialized for iterative VLA inference**.
It is a compiler-system project for the compiler course, not a new robot
policy, a VLA training method, or a generic CUDA-kernel collection.

The system pipeline is:

1. **VLA analyzer:** inspect the instantiated model, exported FX graph, action
   chunk, flow-matching schedule, shared timestep, cross-attention/cache
   structure, tensor shapes, and measured hardware bottlenecks.
2. **Planner / agent:** construct architecture-legal compiler plans, use
   measured mechanism history, and choose which candidate to evaluate next.
3. **Compiler executor:** lower graph, region, runtime, and kernel decisions
   through the deterministic compiler; unsupported specializations fall back.
4. **Critic:** verify that the requested pass actually executed, check the
   complete action chunk against the reference, measure end-to-end latency,
   and reject regressions.
5. **Feedback:** persist candidate evidence and use it to guide the next
   compile/measure/critique round.

The primary VLA-specific lowering is finite-step action-time partial
evaluation (FS-APE). Request-scoped cross-step expert K/V reuse is a second
VLA-specific pass; action-chunk GEMM lowering is supporting backend work.
The contribution is the VLA-aware agent/compiler/critic system and its
verified optimization decisions, not the existence of affine fusion or a
Triton kernel by itself.

**Implementation status must be described accurately:** `VLAAgenticCompiler`
currently performs architecture-aware closed-loop search over a bounded,
code-defined legal candidate set. The repository's `ai_strategy.py` provides
a separate one-shot LLM planning interface; it is not yet called from inside
the closed-loop agent. Therefore the current prototype is an autonomous
compiler agent with an AI-assisted planner interface, not yet an
LLM-in-the-loop system equivalent to AgentCompile. The 2026 comparison set
and fair head-to-head protocol are maintained in
[`docs/vla_baselines_and_sota.md`](vla_baselines_and_sota.md).

Do not describe FlowSpec as a new robot policy, a trained acceleration model,
or a general-purpose compiler SOTA. Do not claim to beat 2026 SOTA until the
same-device, same-workload external comparison and correctness gates pass.

## 2. Why VLA is not just LLM or VLM

| Property | Autoregressive LLM | VLM encoder/prefill | Flow-matching VLA (SmolVLA) |
|---|---|---|---|
| Input objects | Token IDs / embeddings | Image patches plus text | Multi-camera image patches, language tokens, proprioceptive state |
| Output object | Next-token distribution | Text or visual representation | Continuous action chunk, shape [batch, horizon, action_dim] |
| Main dependency | New token depends on previous tokens | Encoder/prefill is mostly one-shot | One observation conditions a finite Euler loop over a changing action latent |
| Iteration state | Growing token prefix and KV cache | Usually no continuous action solver | Fixed timestep index plus loop-carried action latent |
| Reuse opportunity | Prefix KV across autoregressive decoding | Reuse encoded image features | Within one action request, observation context is invariant while action latent changes; timestep is known from the finite solver schedule |
| Control consequence | Token quality / decoding throughput | Representation quality | Small numerical drift can change a gripper or robot trajectory |

The relevant SmolVLA execution is:

1. Encode the current camera images, instruction and robot state into a multimodal context.
2. Build the action expert's context KV for this request.
3. Initialize a continuous noisy action chunk.
4. Run the fixed Euler flow-matching solver. At step k, the action latent x_k changes, but t_k is a known member of the finite solver grid.
5. Return an action chunk; the robot executes the configured horizon and obtains a new observation.

The VLA-specific compiler problem is therefore not next-token decoding. It is how to compile a finite, repeated continuous-action solver with request-invariant multimodal context and stage-known time conditioning.

## 3. Core new method: FS-APE

**Finite-Step Action-Time Partial Evaluation (FS-APE)**

For the SmolVLA suffix embedding, let A be the action input projection, T the action/time input projection, and phi(t_k) the sinusoidal embedding of the fixed Euler stage:

    z_k = T([A(x_k), phi(t_k)])

Split T's weight into action and time columns:

    z_k = W_ta (W_a x_k + b_a) + W_tt phi(t_k) + b_t

Since t_k is fixed by the finite solver schedule, precompute:

    W_f = W_ta W_a
    b_k = W_tt phi(t_k) + W_ta b_a + b_t

Then each runtime stage evaluates:

    z_k = W_f x_k + b_k
    suffix_k = action_time_mlp_out(SiLU(z_k))

The lowering has four required properties:
- It uses the actual captured Euler schedule, not a guessed time grid.
- It uses the host-side solver stage index to select b_k; it does not launch a GPU argmin/gather to recover the stage from a floating-point timestep.
- It preserves all Euler steps and all action-expert evaluations. No approximate velocity reuse, skipped steps, token pruning, or weight updates.
- It checks each captured stage against the original suffix embedding before installation and rolls back all patches on failure.

This is a compiler lowering, not a claim that affine composition or constant folding are new in general. The research novelty is the VLA finite-horizon dependency analysis, the stage-indexed action-time representation, the legality conditions, and the measured gain on the actual action-generation path.

The previous `solver_affine.py` is the legacy prototype. It uses a runtime timestep-to-index lookup and is retained as a matched ablation. FS-APE is the CompilePlan-integrated version with static stage dispatch and a strict installation gate.

## 4. What is existing infrastructure versus our contribution

The distinction is important for the course defense: FlowSpec's main artifact
is the **agentic compiler system**, while FS-APE is its main VLA-specific
lowering used to demonstrate that the agent can exploit VLA semantics. The
compiler's multilevel plan, legality checks, critic, measured feedback, and
candidate-selection trace must be evaluated as system behavior. A faster
single kernel alone does not establish the agentic-compiler contribution.

## 4. What is existing infrastructure versus our contribution

| Component | Role in the paper | Novelty claim |
|---|---|---|
| TorchInductor / CUDA Graph | Compiler and runtime substrate | Existing framework |
| Per-request LICM / grouped preheader | Generic compiler baseline for invariant context projections | Not individually novel |
| Static camera-body graph | Supporting VLA perception-path optimization | Not individually novel |
| Request-local K/V consumer layout | Exactness-oriented interface lowering | Supporting architecture-specific engineering |
| DP-Cache-like velocity reuse | Related-work baseline / ablation | Not our invention |
| FP8 stage sensitivity | Hardware diagnostic; retain only if it passes speed and quality gates | Not a contribution unless a new safe schedule is demonstrated |
| **FS-APE** | **Main VLA-specific compiler contribution** | **Our proposed method** |
| One-shot AI CompilePlan | Strategy proposal; deterministic legality and execution | Separate system contribution, not autonomous search |

Do not show every experimental pass as a separate contribution. The main story is: VLA workload characterization -> FS-APE -> verified incremental gain.

## 5. Baseline hierarchy and SOTA protocol

### Matched baselines on RTX 5090

All comparisons must use the same SmolVLA checkpoint, two-camera observation protocol as configured by the benchmark, same LIBERO initial states, same input tensors, same initial noise, batch size 1, 10 Euler steps, FP32/TF32 flags, and timed API boundary.

- B0: official eager SmolVLA.
- B1: official LeRobot `torch.compile` entrypoint.
- B2: TorchInductor default and reduce-overhead.
- B3: per-step denoise compilation.
- B4: existing FlowSpec architecture plan without FS-APE.
- B5: B4 plus FS-APE.

The primary increment is B5 versus B4. B0-B3 establish the quality of the compiler baseline; they are not our claimed contribution.

### External related work

- EfficientVLA (NeurIPS 2025): language-layer pruning, task-aware visual-token selection, and temporal feature caching; reports 1.93x on CogACT / SIMPLER. Different model and benchmark.
- Characterizing VLA Models across XPUs (ICML 2026): DP-Cache reduces diffusion redundancy; V-AEFusion overlaps VLM and action-expert phases. Different optimization objective from exact finite-step lowering.
- Reflex (ICML 2026): partitions static, sliding and dynamic attention context for streaming flow-matching VLA inference, with asynchronous execution and numerical stabilization.
- FlashVLA (CoRL 2026): streaming/asynchronous action decoding; compare reaction latency and throughput, not only synchronous model-call latency.
- When One Step Is Enough (CoRL 2026): tests reducing Euler integration steps. Must be compared at matched one-step and ten-step budgets; it changes the solver budget, while FS-APE does not.
- OxyGen (NeurIPS 2026): cross-task KV sharing and cross-frame continuous batching under multi-task parallelism; primarily a serving/concurrency baseline.
- vla.cpp (2026): portable C++ VLA runtime with explicit SmolVLA and RTX 5090 support; valuable external runtime baseline, but match input resolution, view count, checkpoint/quantization and solver steps before quoting a direct comparison.

Published speedups from different GPUs, checkpoints, image sizes, view counts, and task protocols must be labeled as reported results, never combined into a false same-condition ranking. Do not claim global SOTA until the closest open implementations are reproduced under the matched protocol.

## 6. Required evaluation

### Offline paired numerical replay
- Freeze the 301 recorded chunks and their SHA256 hashes before candidate execution.
- Same process/device, identical checkpoint, inputs, noise, solver grid and TF32-disabled reference math.
- Report full-action and executed-horizon error separately.
- Report max absolute error, P50/P95 CUDA-event latency, wall latency, peak allocated/reserved memory, and setup/compile time.
- Require rollback output to be exactly equal to the original path.
- Keep the legacy affine lookup arm separate from FS-APE.

### Closed-loop LIBERO
- Evaluate Spatial, Object, Goal and 10-task suites with the official checkpoint and fixed seeds.
- Report expected/completed episodes, success rate and confidence interval; aborted or gate-failed episodes are not silently removed.
- A first-observation gate is not a substitute for full-horizon numerical checks or closed-loop success.
- If FS-APE changes success, do not promote it solely because offline latency improves.

### External baseline
Reproduce at least one close public implementation (vla.cpp or FlashVLA) on the same RTX 5090 workload before making a direct external SOTA claim. If the exact checkpoint or precision cannot be matched, present it only as contextual evidence.

## 7. Defense figures

### Figure 4: architecture difference
Show three side-by-side execution graphs:
- LLM: token-by-token autoregressive decode.
- VLM: image/text encoding and representation.
- SmolVLA: multimodal observation prefill -> fixed Euler loop over a continuous action chunk -> robot executes an action horizon.
Mark the exact static and dynamic tensors: observation context/KV, timestep t_k, action latent x_k, output action chunk.

### Figure 7: FlowSpec overview
Limit the main method diagram to:
1. VLA workload/IR analysis: identify request-invariant context and finite solver-stage constants.
2. FS-APE: compile a stage-indexed action affine table and lower the suffix embedding.
3. AI one-shot CompilePlan + deterministic legality, numerical gate and rollback.
Move generic LICM, camera graph, CUDA Graph and kernel options into a small supporting-baselines panel.

### Figure 12: incremental contribution
Use a waterfall or paired bars:
B0 eager -> best official compile baseline -> B4 FlowSpec without FS-APE -> B5 FlowSpec + FS-APE.
For every step show P50/P95 latency, max action error, full/horizon gate pass, peak memory, and closed-loop success. Highlight B5-B4 as the new-method increment. Do not use a single final speedup number without this decomposition.

## 8. Claim discipline

Until the 301-sample and closed-loop experiments finish, FS-APE is a candidate method, not a validated SOTA result. If its incremental speedup is within measurement noise, the method is not strong enough as the headline contribution and must be redesigned or demoted to an optimization detail.
