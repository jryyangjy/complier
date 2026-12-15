# FlowSpec: Architecture-specialized compilation for vision-language-action inference

Course: USTC Compiler Principles (H). Research consolidation, 2026-12-15.
This note separates verified program transformations, experimental evidence, and pending measurements. It is not a claim of universal SOTA.

## Problem and design

A flow-matching VLA such as SmolVLA has a multi-camera/language/state producer, a perception-to-action KV interface, and an action expert that consumes both request-invariant context and loop-carried action tensors. A conventional region compiler can optimize individual graphs without exposing the whole request lifetime. FlowSpec specializes the interface and partitions computation by dependency and capture legality.

1. **Request-lifetime IR:** make perception-derived context explicit in the action FX graph; distinguish request-invariant dependencies from iteration-varying action and timestep; move independent K/V projection chains into the request preheader. Batch independent equal-shape projections and fuse shared-input linears.
2. **Interface specialization:** use-def/liveness after code motion determines the raw KV interface. Relocate original metadata checks to the producer and remove dead raw inputs. Measured raw KV clone bytes 3,624,960 -> 1,812,480 (50%), not a claim of 50% total memory or total latency.
3. **Capture-legal multimodal lowering:** replace the deployed vision embedding's data-dependent boolean index assignment with an equivalent fixed-shape select; expose attention masks outside capture and capture patch/encoder/connector together. Check deployed original versus replacement with full and partial masks at zero tolerance. Keep current images and original weights. This is an application of known compiler primitives, not a claim to invent CUDA Graph, LICM, GQA, or select.
4. **AI-assisted optimization selection:** the AI proposes typed CompilePlan candidates; the deterministic executor checks legality, performs graph transforms, and measures candidates. AI is a search/planning layer, not the authority for semantic correctness. Report AI-vs-rules search evidence separately; the new hand-designed exploratory passes must not be described as autonomously invented by the planner.

## Related work and precise difference

- [When One Step Is Enough, CoRL 2026](https://onestepflow.github.io/): changes integration budget, compatible with our compilation. Reproduce its one-step mechanism using the same public SmolVLA checkpoint, not the entire paper benchmark. Compare one step with one step, ten with ten.
- [Characterizing VLA Models across XPUs, ICML 2026](https://proceedings.mlr.press/v306/zhou26e.html): DP-Cache reduces diffusion redundancy; V-AEFusion overlaps perception and action phases. Our core ten-step path retains all expert evaluations and uses fresh observation context. Fixed velocity reuse is a diagnostic control, not a faithful DP-Cache implementation.
- [Reflex, ICML 2026](https://proceedings.mlr.press/v306/guo26l.html): streaming inference and timestep-aware cache handling. Our focus is within-request compilation of explicit heterogeneous module interfaces, not streaming execution or a claim to invent KV caching.
- [FlashVLA, CoRL 2026](https://z-lab.ai/projects/flashvla/): streaming action decoding, including trained model variants. Public numbers and checkpoints are informative external references, not a same-checkpoint matched benchmark in this repository.

## Evaluation protocol

Real upstream LeRobot LIBERO Spatial evaluation, official model checkpoint, ten tasks, two seeds (44,45), one episode per seed/task/arm; action chunk latency P50 per episode then median across episodes, plus task success and first-observation numerical error. No training, no simulator GT inputs, same solver budget within a comparison. Report all attempts including aborted numerical checks. A first-observation gate is not proof of equivalence at every later observation.

All *new strict comparisons* explicitly disable TF32 for both eager and compiled execution and record both matmul and cuDNN flags. Historical runs used evaluator TF32 defaults while execute_plan set matmul highest; their timing and closed-loop data are useful preliminary observations but not the final matched-precision claim.

## Evidence as of this commit

Offline 12 recorded observations (tasks 0-2), same weights and noise, same full 10 steps, both matmul and cuDNN TF32 disabled:
- Job 32264: native VLM graph + native action compiler 24.170 ms; explicit interface 22.471; LICM/fusion 21.392; grouped 21.258 (12.05% reduction vs native), all gate pass.
- Job 32263: raw clone bytes 3,624,960 -> 1,812,480; 16 relocated checks, 32 -> 16 raw tensors; 2185 -> 2137 FX nodes; gate pass; no meaningful incremental latency advantage.
- Job 32305: grouped 21.189 -> static camera body 20.211 ms (4.62% reduction); all recorded observations pass, 192 vision replays, zero fallback. Whole-image/whole-camera capture arms failed and are not used.
- Job 32283: grouped-query layout tested, 20.965 ms offline; 32297 showed it was slower in closed loop than the prior best. Keep optional, not headline.

Historical closed-loop jobs 32287/32297: 120 completed compiled episodes, six arms, 20 per arm. 18/20 task successes for each arm. Native 22.362 ms vs best 19.968 ms (10.71%). 18/20 first-observation gates passed for each arm. This is descriptive evidence, not an equivalence test or proof of unchanged population success.
Historical 32298: eager one-step 17/20 successes, compiler 13/15 completed; five aborted same-step gates. On the 15 completed paired cases the success states agree exactly. Do not report 13/15 as a 20-episode SR or claim all cases passed.

Strict matched-precision jobs 32308 (60 episodes) and 32309 (100 episodes) are running at this snapshot, commit 48cceea.
- First full ten-step task/seed (0/44), all successful: eager 149.363 ms, native 23.360, native + static camera 20.231, self-designed action IR 19.948, complete FlowSpec 17.740. Both reference and compiler TF32 flags false. Complete vs native: 24.06% reduction; complete vs native with camera: 12.31%.
- First two one-step raw expert capture cases: same-step max abs 0, both successful, median 12.808 ms. Full coverage not yet established.
- Main final table should use the completed 32308/32309 matched-precision data when available, not selectively use this first episode.

## Reproducibility

Repository paths:
- ai_compiler/passes/per_request_licm.py
- ai_compiler/batched_preheader.py
- ai_compiler/exact_prefix_graph.py
- ai_compiler/vision_static.py
- ai_compiler/compiler.py
- ai_compiler/plan.py
- benchmarks/vla_solver_specialization.py
- benchmarks/libero_solver_rollout.py
- scripts/slurm/libero_matched_fp32.sbatch

Pinned strict experiment commit 48cceeab5fde0087a533bfd47e53b3f51fd50d56.
Server artifact roots under /cluster/data/users/yjy/FlowSpec/artifacts/libero_demo:
matched_native_20261215_a8e1101, cross_abi_guard_20261215_1259f92, static_camera_20261215_c6a637e,
exact_ir_rollout_20261215_5c81fc4, arch_rollout_20261215_dceb8bd, corl_matched_20261215_4eccc02,
fp32_one_20261215_48cceea, fp32_ten_20261215_48cceea.

## Defense answers (Chinese)

- 为什么 VLA 而不是一般 LLM？这里专门利用多相机/语言/状态感知主干与连续动作专家之间的异构接口，以及一次请求内静态观测、动态动作的依赖差异。通用 Pass 原理仍适用；创新是架构级依赖建模、变换组合和实测能力，不宣称单个经典 Pass 首创。
- 与已有工作差别？已有算法改变迭代预算或跨请求调度；主实验保留十次专家计算，只重组合法计算和数据接口；单步对照检验可组合性。
- 为什么不是套 torch.compile？相同原生区域编译底座，消融显式接口、跨迭代运算移动、投影批处理、视觉静态化。以同精度配对实验隔离贡献。
- AI 在哪里？AI 根据 IR/画像与约束提出优化计划；确定性编译器执行合法变换和实测筛选。架构专用 Pass 是方法核心，AI 搜索是独立系统贡献，不能把所有探索性 Pass 都归因于 AI。
- 如何保证正确？输入依赖分析、纯操作/元数据检查、真实观测数值验证与闭环成功率；失败项保留并回退或排除。不能用一个首帧门控代表全部状态。
- 如何回答 SOTA？有同权重 CoRL 单步机制对照，ICML/CoRL 其他方法进行技术差异比较；没有完成其同条件官方复现之前，不声称全面超越它们。
