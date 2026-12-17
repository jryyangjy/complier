# VLA compiler: baselines, contribution boundary, and fair SOTA protocol

## Target workloads

The primary agentic compiler search is run on the `smolvla_base` checkpoint.
A second `smolvla_libero` checkpoint is used for cross-checking the same
compiler passes and for the external `vla.cpp` comparison. These are two
separate workloads; do not mix their latency rows.

| Field | Primary: `smolvla_base` | External cross-check: `smolvla_libero` |
|---|---|---|
| Checkpoint | `$FLOWSPEC_DATA/checkpoints/smolvla_base` | `$FLOWSPEC_DATA/checkpoints/smolvla_libero` |
| Cameras | 3 RGB views | 2 RGB views |
| Image tensors | 3 × 256 × 256 | 2 × 256 × 256 |
| Language | 48-token padded input, 8 active tokens | 48-token padded input, 8 active tokens |
| Robot state | 6 task dimensions, padded to 32 | 8 task dimensions, padded to 32 |
| Action output | 6 task dimensions | 7 task dimensions |
| Action latent | 32-wide internal padded representation | 32-wide internal padded representation |
| Action chunk | 50 actions | 50 actions |
| Flow matching | 10 Euler steps | 10 Euler steps |
| Batches | B=1 and B=2, reported separately | B=1 and B=2, reported separately |

Both checkpoints use the same 720-wide action expert and the same finite-step
action-time structure. The primary `smolvla_base` search is the source of the
existing FlowSpec paired results. The `smolvla_libero` replay is separately
validated against its own eager output and is the checkpoint represented by
the public vla.cpp GGUF conversion.

The timing boundary starts after image preprocessing and ends when the complete
action chunk is returned. Report both CUDA-event device latency and host wall
latency. Never compare a denoise-only number against a full observation-to-action
number.

The primary PyTorch workloads keep the policy's native 48-token padded language
tensor with 8 active tokens. For the external cross-runtime control, the
LeRobot `smolvla_libero` checkpoint's actual camera input tensors are
`[3,256,256]` (two cameras), so the matched C++ run overrides the GGUF
vision default with `--size 256` and uses 8 unpadded language tokens; its
PyTorch counterpart uses the same 256px images and an 8-token tensor. The GGUF
vision metadata declares `image_size=512`, but the runtime's `--size`
override is used to match the actual LeRobot policy input boundary. The
published 512px/16-token protocol remains a separate context-only result.
Keep this engine-comparison table separate from the native-policy B0–B4 table.




## Baseline hierarchy

The project contract already defines five PyTorch baselines. Use these exact
labels in the course report; do not confuse them with `configs/final_plans/B1.json`
and `B2.json`, where B1/B2 denote batch sizes:

| Label | Baseline definition |
|---|---|
| B0 | Official eager SmolVLA `predict_action_chunk` |
| B1 | Official LeRobot `torch.compile` entrypoint, using the checkpoint's configured compile mode |
| B2 | TorchInductor `mode="default"` |
| B3 | TorchInductor `mode="reduce-overhead"` (CUDA Graph path) |
| B4 | Step-wise compilation: compile one denoise step and loop over fixed solver steps; report default, reduce-overhead, and max-autotune modes separately |

The frozen FlowSpec B1/B2 plans are the strongest in-project compiled
deliverables for batch sizes one and two; call them **FlowSpec-Batch1** and
**FlowSpec-Batch2** in plots/tables to avoid colliding with baseline labels B1
and B2.


The paper must distinguish an internal ablation baseline from external systems. The following are the comparison set, not interchangeable labels.

| Baseline | Why it belongs | Fair comparison rule |
|---|---|---|
| PyTorch eager | Numerical reference and unoptimized runtime | Same checkpoint, tensors, initial noise, dtype, and output shape |
| PyTorch `torch.compile` + CUDA Graph | Strong generic compiler/runtime baseline | For SmolVLA compile the denoising step, not blindly the entire policy: its image-dependent token-selection mask makes the full-call shape dynamic and whole-call compilation can fall back to eager |
| PyTorch step-wise `max-autotune` denoise + CUDA Graph | Strong generic compiler configuration; tests kernel search as well as launch reduction | Compile exactly one denoise step, loop over all solver steps, and enforce the full-chunk output gate |
| Frozen FlowSpec B1/B2 plans | Strongest existing in-project compiler baseline; the incremental contribution must beat these plans | B1 and B2 are distinct frozen plans; no retuning the baseline while measuring the candidate |
| `vla.cpp` CUDA runtime | Direct external VLA-specific inference runtime; explicitly supports SmolVLA and publishes RTX 5090 measurements | Rebuild/re-measure on the same RTX 5090 and checkpoint family. The published RTX 5090 SmolVLA value (38.2 ms) is only a historical reference: its report says it was not re-measured by the maintainers and reports a minimum over five alternating rounds, not a p50 |
| ExecuTorch-TensorRT / ONNX-TensorRT / Torch-TensorRT | Strong production compiler/deployment baselines for LeRobot robot policies | Run on the same hardware if supported; otherwise report as cross-hardware context only. The published Jetson results are not RTX 5090 comparisons |
| FlashRT / fused low-bit VLA runtimes | Strong specialized-backend baselines in recent VLA systems work | Compare only with the same model, device, precision, and accuracy gate; a quantized or reduced-step result is a separate quality/latency point |
| VLA-Cache | NeurIPS 2025 VLA-specific temporal visual-token caching baseline | Evaluate on sequential observations/closed-loop episodes. It is not a valid single-request baseline because its reuse depends on the preceding frame |

### Public evidence and limits

[`docs/baseline_report.md`](baseline_report.md) is the same primary
`smolvla_base` workload: three 256×256 RGB views, eight active language tokens,
six state/action dimensions, a 50-action chunk, and 10 solver steps on RTX 5090.
It is therefore relevant same-checkpoint evidence, not a different-model
comparison. It records B0 eager at 151.3 ms, B2 Inductor-default at 42.56 ms,
Static+CUDA-Graph at 38.91 ms, and Static+compiled-prefill at 30.22 ms. The
older report used a different timing harness and did not retain the new
CUDA-event/host-wall pair for every arm, so rerun those baselines with
`benchmarks/run_smolvla.py` before putting them in the final paired table.
The `smolvla_libero` workload remains a separate cross-check and must not be
mixed with the base-checkpoint rows.


- [VLA-Triage / Where Is VLA Inference Time Spent?](https://arxiv.org/abs/2611.06710) evaluates eager, CUDA graphs, and `torch.compile` across seven VLAs and four GPU families. It specifically reports that whole-call `torch.compile` does not help SmolVLA because image-dependent token selection has a runtime-dependent shape; it compiles the denoising step instead. It also warns that gains measured against unfused attention can overstate gains over a production FlashAttention/SDPA path.
- [VLA-HWBench](https://arxiv.org/abs/2610.34717) benchmarks 18 VLA models and uses a seven-stage breakdown. Its common observation uses two 256×256 views; its Jetson/AMD results are methodology references, not same-device RTX 5090 results.
- [vla.cpp](https://github.com/VinRobotics/vla.cpp) is the external CUDA runtime baseline. Its [RTX 5090 report](https://github.com/VinRobotics/vla.cpp/blob/main/docs/benchmark/rtx-5090.md) publishes an engine-only SmolVLA row at two 512px views, 16 synthetic language tokens, 50 actions, and 10 flow steps (38.2 ms); the maintainers explicitly say that row was author-reported and not re-measured, so it is historical context only. We are rebuilding the official v1.0.0 source for SM120 rather than using the stale v0.4.0 binary. The v1.0.0 source and matching llama.cpp v1.0.0 source are staged; the CUDA extension hook is applied explicitly because our local `FETCHCONTENT_SOURCE_DIR_LLAMA` override bypasses FetchContent's patch step. Reproducible build: `scripts/build_vla_cpp_cuda_v1.sh`. The primary `smolvla_base` converter is queued as Slurm job 33341; it preserves the checkpoint's mixed BF16/FP32 tensor types and uses the verified LeRobot identity behavior only when both normalization statistics are absent. The matched v1.0.0 runner will use three 256px views, eight active language tokens, the checkpoint's 50-action chunk and 10 flow steps; the baseline is B=1 because `vla-bench` exposes a single-request path. The prior v0.4.0 run is excluded: its first binary had an unresolved `ggml_cuda_ext_forward` symbol, which was traced to the unpatched local llama.cpp source. The secondary `smolvla_libero` GGUF remains a separate cross-runtime control; its LeRobot inputs are two 256px views and eight active tokens, while the GGUF vision metadata declares a 512px default. Its file-level tensor inspection found 620 BF16 and 171 F32 GGUF tensors versus 474 BF16 and 26 F32 source safetensors tensors; no Q4/Q8 low-bit tensors were found. The transferred LIBERO GGUF is SHA-256 `6fb2d475c98b4c2cef3e27c4eff4e67b483740cbf983fff320a3b8a5e5f74fe8`; the Windows source file and server copy have matching SHA-256 hashes.
- [ExecuTorch-TensorRT](https://pytorch.org/blog/executorch-tensorrt-pytorch-robot-policies-at-nvidia-tensorrt-speed/) compares SmolVLA, π0.5, and GR00T across eager, `torch.compile`, Torch-TensorRT, ONNX-TensorRT, and ExecuTorch-TensorRT on Jetson Orin Nano and AGX Thor. This establishes a current deployment baseline family; its Jetson numbers must not be compared numerically with our RTX 5090 results.
- [VLA-Cache (NeurIPS 2025)](https://proceedings.neurips.cc/paper_files/paper/2025/hash/f062da1973ac9ac61fc6d44dd7fa309f-Abstract-Conference.html) reuses static visual-token K/V across adjacent observations and selectively recomputes task-relevant tokens. Its reported up-to-1.7× CUDA speedup is a temporal/closed-loop result, not an action-expert microbenchmark.

## 2026 SOTA map: separate compiler systems from policy acceleration

The current-year comparison set has two different layers. A VLA compiler must be
compared against compiler/runtime systems on a matched workload, while
algorithmic VLA accelerators are quality/latency reference points. Their
published headline speedups are not interchangeable.

| 2026 work | Main idea and published result | How FlowSpec should compare |
|---|---|---|
| [vla.cpp (arXiv:2606.08094)](https://arxiv.org/abs/2606.08094) | Portable C++ VLA runtime spanning seven architectures; its IMMA ladder GEMM reports 4.5x lower BitVLA per-step latency. | **Direct external runtime baseline** when the same SmolVLA checkpoint, precision, inputs, RTX 5090 and observation-to-action boundary are matched. Keep its published BitVLA number as context only. |
| [AgentCompile (arXiv:2606.07665)](https://arxiv.org/abs/2606.07665) | LLM-guided CUDA inference compiler: bounded compiler-derived candidates, LLM advice/kernel generation, correctness gates and measured admission; reports 2.23--6.98x over eager and 1.04--1.16x over vLLM across six transformer families. | **Direct compiler-agent design baseline**, not a same-model speed baseline. Compare planner autonomy, candidate legality, verifier coverage, measured selection, fallback behavior, search cost and portability. Its LLM-serving throughput must not be compared numerically with SmolVLA latency. |
| [CIRBench (ICML 2026)](https://proceedings.mlr.press/v306/yang26m.html) | 800 LLVM-IR tasks covering analysis, repair, refactor and transform, with verifier/equivalence/performance checks. | **Compiler evaluation methodology baseline**: report valid rewrite rate, semantic gate pass rate and performance after verification, not just generated plans or kernel speed. |
| [SP-VLA (ICLR 2026)](https://proceedings.iclr.cc/paper_files/paper/2026/file/4072543747a14bbed76284cf2c04b9e9-Paper-Conference.pdf) | Action-aware model scheduling plus spatial/semantic token pruning; reports 1.5x lossless acceleration on LIBERO, 2.4x on SIMPLER, and 2.5x end-to-end on real robot with about 1% accuracy drop. | **VLA algorithmic SOTA reference**. Compare only after matching the model/task and explicitly reporting any scheduler or token-pruning quality changes; it is not an accuracy-neutral compiler pass. |
| [AC2-VLA (IJCAI 2026)](https://ijcai.org/proceedings/2026/228) | Action-context-aware cognition reuse, token pruning and layer skipping; reports up to 1.79x speedup and 29.4% of dense FLOPs with comparable task success. | **VLA adaptive-computation SOTA reference**. Its action-conditioned sparsification and task-success tradeoff must be reported separately from exact compiler lowering. |
| [DP-Cache / V-AEFusion (ICML 2026)](https://proceedings.mlr.press/v306/zhou26e.html) | Reduces diffusion redundancy and overlaps VLM/action-expert execution asynchronously; reports up to 2.9x on GPUs and 6x on edge NPUs with marginal success degradation. | **Closest VLA systems/runtime reference** for reuse and asynchronous scheduling. Compare the cache/pipeline components and closed-loop success under a matched deployment; do not attribute their headline gains to a compiler pass. |
| [VLA-HWBench (arXiv:2610.34717)](https://arxiv.org/abs/2610.34717) | 18 VLA models, Jetson AGX Thor and AMD Ryzen AI Max+ PRO 395, seven-stage breakdown; fused 4-bit paths report 2.6--2.9x over PyTorch + `torch.compile` for `pi_0.5` and GR00T N1.7 on Jetson. | **Benchmark and profiling baseline**. Reuse its stage-level accounting and report CPU preprocessing, VLM, action expert and postprocessing. Jetson/AMD numbers are not RTX 5090 head-to-head results; low-bit paths are separate precision/quality points. |
| [VLA-Triage (arXiv:2611.06710)](https://arxiv.org/abs/2611.06710) | Measures seven VLAs across four GPU families and studies interactions among compilation, CUDA Graphs, token pruning and quantization. | **Compiler/optimization interaction baseline**. Match its per-stage and cross-device methodology; do not infer that a method composes additively from isolated gains. |
| [Beyond LLM Serving (arXiv:2610.05062)](https://arxiv.org/abs/2610.05062) | Characterizes batch-1 VLA workloads on an edge GPU server and two onboard SoCs, including 43,200 closed-loop episodes and stage-level profiling. | **Workload/SLO methodology baseline**. Report deadline misses and closed-loop behavior in addition to isolated inference latency. |

### Required comparison matrix for the course project

1. **Same-device compiler baseline (RTX 5090, same SmolVLA checkpoint):**
   eager; official LeRobot `torch.compile`; Inductor default; reduce-overhead /
   CUDA Graph; step-wise max-autotune; frozen strongest FlowSpec plan; and the
   Agentic FlowSpec plan. This is the primary quantitative table.
2. **Same-device external runtime:** `vla.cpp` on the same checkpoint family,
   input resolution/camera count, language length, action chunk, solver steps,
   tensor precision and observation-to-action timing boundary. Record loaded
   tensor types and conversion provenance. If exact matching is impossible,
   label it as a separate workload, not a win/loss.
3. **Agentic compiler comparison:** compare FlowSpec's planner/executor/critic
   against AgentCompile's bounded-candidate + LLM-guidance design. Use the same
   compiler task where possible; report candidate validity, numerical gate
   pass rate, accepted-plan speedup, search/compile cost, fallback correctness,
   and whether the planner adapts to prior measurements.
4. **VLA algorithmic SOTA comparison:** SP-VLA, AC2-VLA, DP-Cache/V-AEFusion
   are separate reference points. A direct numerical comparison requires a
   common model, benchmark episodes, hardware, action horizon and success
   metric. If their code does not support SmolVLA, report the published
   result in a related-work table and do not claim FlowSpec beats it.
5. **Correctness and control:** for semantics-preserving compiler passes,
   compare the full action chunk against the same eager reference. For any
   approximation (quantization, token pruning, layer skipping, fewer solver
   steps, velocity reuse), add LIBERO/SIMPLER or real-robot task success,
   action quality and control-deadline metrics. A max-absolute-error gate alone
   is not enough for approximate policy transformations.

### Current system gap that must remain explicit

The current `VLAAgenticCompiler` is an architecture-aware closed-loop
controller: it extracts VLA facts, builds legal candidates, invokes the
deterministic compiler, verifies that a pass ran, and selects using measured
latency and full-chunk numerical feedback. Its current candidate order is
code-defined; it does not call an LLM inside the closed loop. The repository's
`ai_strategy.py` is a separate one-shot LLM planning interface. Therefore,
do not describe the present implementation as an LLM-driven autonomous agent
until those two paths are integrated and evaluated. This distinction matters
when comparing with AgentCompile.

## What is specifically different about VLA execution

| LLM | VLM | SmolVLA |
|---|---|---|
| Autoregressive token-by-token decode; the next token depends on the previous token and grows the KV cache | Image/text fusion and usually one forward or a text-generation loop; no repeated robot action solver by default | One VLM prefix prefill, followed by a separate action expert that runs repeatedly over the same action chunk |
| Decode query is typically one/few new tokens | Visual token count is set by image resolution and patching | Action expert sees a fixed 50-token action chunk at every solver step |
| KV reuse is across generated text tokens | Visual features are generally tied to the current image | Prefix K/V is fixed for one observation and consumed by cross-attention at every action step |
| No flow-matching timestep branch | No robot action-time conditioning loop | One timestep embedding is shared across all 50 action tokens in a step; the action latent changes at each of the 10 Euler steps |
| Output is text tokens | Output is text or multimodal features | Output is a complete action chunk; the controller may execute only a prefix, but compiler correctness still requires the full chunk unless truncation is an explicitly separate transformation |

This gives two VLA-specific hot regions:

1. **Repeated action-time path.** The action latent changes every solver step, but the timestep embedding is shared across every token and comes from a finite, fixed Euler schedule. The compiler can pre-evaluate the timestep branch for each legal schedule point and select the corresponding bias table entry at runtime. This is the finite-step action partial-evaluation pass (FS-APE). It does not remove solver steps, alter weights, or truncate the action chunk.
2. **Observation-to-action prefix reuse.** The VLM prefix is computed once; its K/V is consumed repeatedly by the action expert. The expert-side prefix K/V projections can be request-scoped and reused across denoising steps, provided cache ownership and observation boundaries are enforced. This is separate from generic loop-invariant code motion.

The action-token GEMM lowering and generic graph/region compilation are supporting compiler mechanisms. They are not, by themselves, the novelty claim.

## Contribution boundary

The contribution is not “run several known optimizations on a VLA.” It is a VLA-aware agentic compiler that:

1. inspects the instantiated VLA and discovers the action-chunk, timestep, expert, cross-attention, cache, and controller structure;
2. derives legal compiler transformations from those structural facts (rather than a fixed hand-written pass list);
3. specializes the repeated action-time computation to the finite solver schedule (FS-APE), and exposes request-scoped cross-step prefix-K/V reuse as a distinct VLA pass;
4. evaluates each pass and its interactions through the same deterministic compiler, verifies that the intended pass actually executed, and rejects numerical or performance regressions;
5. selects a batch- and architecture-specific plan from measured evidence.

The main optimization focus is the repeated flow-matching action path and its cross-step prefix reuse. Generic vision/prefill compilation is retained as a frozen baseline layer; it is not presented as the new VLA contribution.

## Fair evaluation protocol

1. Freeze the checkpoint hash, source commit, CUDA/driver/PyTorch versions, GPU clocks/power mode, image shapes, language tokens, state, action chunk, solver steps, and numerical policy.
2. Replay identical recorded RGB/state/language tensors and identical initial action noise for every arm. Use B=1 and B=2 separately.
3. Keep the baseline plan frozen. Measure eager, generic compiled, frozen FlowSpec, each VLA-specific pass alone, and only then selected interactions.
4. Report at least 200 timed inferences per arm across repeated processes or paired alternating rounds. Report p50, p95, host wall time, peak memory, compile/setup time, and per-stage latency separately.
5. Require finite output, identical full output shape, and max absolute full-action-chunk error ≤ 0.03 against the reference. For a candidate that claims exact semantics, also report bit-exactness and the error distribution; do not accept a prefix-only check for FS-APE.
6. Report policy/task success separately for any optimization that changes precision, token count, action chunk, or solver-step count. Such results must not be mixed into the accuracy-neutral compiler table.
7. Claim “SOTA” only against a same-hardware, same-workload, same-precision, same-timing-boundary external baseline. Cross-device published numbers and single-process minimums are context, not proof.

## Current internal results (not an external SOTA claim)

### Earlier paired deliverable (separate compiler interaction)

The previously completed ABBA/BAAB experiment on `smolvla_base` measured
an older plan interaction (action-expert GEMM + projection collapse for B=1;
action-expert GEMM + grouped-5 denoising for B=2):

| Batch | Frozen FlowSpec baseline | Older selected plan | Paired CUDA-event speedup |
|---|---:|---:|---:|
| 1 | 16.6085 ms | 16.1505 ms | 2.92% |
| 2 | 23.7245 ms | 22.4685 ms | 5.59% |

These are valid paired internal results, but they are **not FS-APE results**.
Projection collapse and grouped-5 remain separate historical ablations and
are not part of the focused default agent search.

### Initial four-plan agentic screen: action GEMM + FS-APE

The new bounded search uses the primary `smolvla_base` checkpoint on RTX 5090.
Each candidate has five independent measurement rounds, 50 timed inferences
per round, fixed inputs/noise, and full 50-action comparison. The agent selects
on host-wall P50.

| Batch | Candidate | Host-wall P50 | Speedup vs frozen baseline | Max abs full-chunk error |
|---|---|---:|---:|---:|
| 1 | Frozen FlowSpec | 16.720 ms | — | 0.017616 |
| 1 | Action GEMM | 16.438 ms | 1.687% | 0.020332 |
| 1 | FS-APE alone | 16.737 ms | -0.102% | 0.019975 |
| 1 | **Action GEMM + FS-APE** | **16.338 ms** | **2.285%** | **0.016608** |
| 2 | Frozen FlowSpec | 23.790 ms | — | 0.013441 |
| 2 | Action GEMM | 22.939 ms | 3.577% | 0.013515 |
| 2 | FS-APE alone | 23.787 ms | 0.013% | 0.013966 |
| 2 | **Action GEMM + FS-APE** | **22.781 ms** | **4.241%** | **0.014856** |

The output shapes are `[1,50,6]` and `[2,50,6]`; every candidate passes
the 0.03 full-action-chunk gate. FS-APE alone has no meaningful standalone
latency win. Its interaction with Action GEMM adds 0.608% over Action GEMM
for B=1 and 0.689% for B=2. The FS-APE report confirms all ten solver steps
and all fifty actions remain present; no quantization or weight updates occur.
The pass removes 259.2M multiply-accumulates from the shared timestep branch
per action chunk, a measured operation-count reduction rather than a direct
end-to-end latency claim.

These are screening medians, not ABBA/BAAB confidence-interval results.
The combination is a promising internal result, not proof of external SOTA.
The expanded five-plan search now includes the tuned action-time fused
candidate; its full-policy result will determine which plan enters paired
confirmation and same-hardware external comparison.

### External baseline status

- `vla.cpp` has been built for RTX 5090 (SM120). The primary
  `smolvla_base` checkpoint conversion to GGUF and its three-camera/256px/
  eight-token C++ baseline are queued; this is the external comparison that
  matches the main agentic search.
  The base checkpoint's input normalizer has action statistics but no
  `observation.state` statistics, while its output unnormalizer has no action
  statistics. LeRobot's normalizer/unnormalizer passes a feature through
  unchanged when that processor has no statistics for it. The converter patch
  therefore preserves identity for state input and action output; it does not
  reuse the preprocessor's action-target statistics to unnormalize inference
  outputs. This semantics-preserving patch is versioned at
  `patches/vla_cpp/allow_missing_observation_state_stats.patch`. The secondary LIBERO 256px/8-token C++
  and PyTorch controls are prepared but deferred to prioritize paired
  confirmation. The published 512px/16-token reproduction is also deferred;
  38.2 ms remains author-reported context, not our measurement.
- The PyTorch B0-B4 runner now includes full-policy eager/compile/Inductor,
  step-wise default, reduce-overhead, and max-autotune modes. The full sweep is
  deferred until the paired FS-APE confirmation completes. Full-policy
  `torch.compile` can fail on SmolVLA's dynamic image-dependent token path;
  failures are recorded rather than silently omitted.
- The vla.cpp GGUF model card identifies `HuggingFaceVLA/smolvla_libero` as
  the source checkpoint, but does not declare its quantization variant. Do not
  call that run same-precision until the loaded tensor types are verified.

Claim “SOTA” only after a same-hardware, same-checkpoint, same-input-shape,
same-precision, same-timing-boundary comparison with an accuracy gate. The
published 38.2 ms vla.cpp value is author-reported and not re-measured; it is
context, not a result we can claim to beat.
