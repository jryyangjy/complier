# 2026 VLA 编译与推理加速 SOTA 对照

更新时间：2026-12-17

## 1. 项目边界

FlowSpec 是 **USTC 编译原理课程 H 大作业**：面向 Vision-Language-Action（VLA）推理结构的 Agentic AI 专用编译系统。它优化模型的执行图、编译计划和 kernel，不训练新的 VLA policy，也不通过修改 action weights 来制造速度提升。

比较 2026 年 SOTA 时，必须把工作分成三类，不能把所有论文的 speedup 放进同一张榜单：

1. **编译器 / 推理运行时**：在相同模型、精度和输入下减少执行开销。这是 FlowSpec 的主要对照组。
2. **推理算法 / 控制调度**：减少 solver steps、复用历史动作、改变 action chunk 的执行方式。这些方法可能很强，但不等价于语义保持的编译优化。
3. **多任务 serving / 硬件协同**：优化多请求并发、跨帧 batching 或边缘硬件利用率。必须在对应 workload 下比较。

## 2. 2026 年最相关的工作

| 工作 | 2026 年结果 | 与 FlowSpec 的关系 | 公平比较限制 |
|---|---|---|---|
| **FlashRT-PAI**（arXiv 2610.24349，MLSys under review） | 在 RTX 5090 等平台评测 6 个 policy；匹配 16-bit 精度时，相比官方 compiled path 提升 1.3–3.7×。RTX 5090 上 π0.5 为 58.26→25.08 ms（2.32×），GR00T N1.7 为 32.01→18.85 ms（1.70×）。4-bit π0.5 报告 8.23 ms，但属于不同精度档。 | **最重要的系统级编译 / runtime SOTA**。其重点是深度 kernel fusion、launch overlap、pipeline execution contract、跨决策状态复用。 | 当前 FlashRT-PAI 论文评测包含 π0.5、GR00T N1.7 等，没有 SmolVLA。不能把它的 π0.5 latency 直接和我们的 SmolVLA 数字比较。 |
| **FlashRT**（开源 runtime） | RTX 5090、2-view π0.5：FP8 13.10 ms，NVFP4 8.75 ms；项目报告为固定 prompt 下的 observation-to-action median。 | 最强开源低延迟 runtime 之一，值得作为系统架构和 kernel 后端对照。 | 模型是 π0.5，不是当前 SmolVLA；NVFP4/FP8 不能与 BF16/FP16 混为同一精度榜单。 |
| **FlashVLA**（CoRL 2026） | SmolVLA：RTX 4090 上 19.7→10.1 ms（1.95×），同步 LIBERO success 保持 80.1%；π0.5 在 RTX 5090 上 2-view 为 37.0→20.3 ms、3-view 为 44.8→27.1 ms。 | **最重要的同类模型算法级对照**。它直接覆盖 SmolVLA，并优化 flow-matching action chunk 的 streaming decode。 | SmolVLA 结果在 RTX 4090；且方法修改 action expert / attention mask，并对 SmolVLA 做 20K-step fine-tuning。它不是不改模型的编译器 baseline。 |
| **vla.cpp**（arXiv 2606.08094） | 支持 SmolVLA；公开 RTX 5090 表中 SmolVLA 默认路径 min latency 为 38.2 ms，2 views、512 输入、50-action chunk、10 solver steps。 | **最接近当前模型的外部 runtime baseline**，应优先尝试同 checkpoint 对齐复现。 | 上游表格没有给该行 p50/p95；使用 GGUF smolvla-libero checkpoint、2×512 synthetic inputs，和当前 smolvla_base harness 的模型版本、视角/分辨率及计时边界尚未对齐。不能直接计算 speedup。 |
| **Reflex**（ICML 2026） | LIBERO / Kinetix 上报告 2.58× inference speedup 和 50 Hz stable streaming。 | 重要的 VLA 时间语义 / cache 设计参考：将 attention context 分为 static、sliding、dynamic 区域，并利用 timestep-invariance。 | 重点是 streaming inference 和缓存语义，不是单纯的 FX/Triton kernel 编译；其缓存必须区分 timestep-dependent 与 timestep-invariant 的张量。 |
| **Characterizing VLA Models across XPUs**（ICML 2026） | 提出 DP-Cache 与 V-AEFusion，报告最高 2.9× GPU、6× edge NPU speedup；指出 VLM backbone 与 Action Expert 具有不同的计算瓶颈。 | 重要的 profile / hardware co-design 基线。它说明 VLA 不能只用普通 LLM 的单一算子画像来指导编译。 | 跨硬件和模型汇总的最高值，不是当前 SmolVLA / RTX 5090 的直接配对结果。 |
| **OxyGen**（NeurIPS 2026） | π0.5 多任务并行场景最高 3.7×；报告 action frequency 19→71 Hz。 | 跨任务 KV sharing、跨帧 continuous batching 的 serving 参考。 | 优化的是多任务并行和语言/动作协同，不等价于 batch-1 单次 predict_action_chunk。 |
| **ActionCache**（arXiv 2607.06370） | RTX 5090 / VLABench 上，π0.5 action-head 最高 10.44×，GR00T N1.6 最高 40.17×。 | 很强的训练免除型 action-head 加速对照。 | 通过历史 action cache warm-start 并减少 NFE；它改变 action generation 的起点/solver 工作量，不是语义保持的编译优化。 |
| **When One Step Is Enough**（CoRL 2026） | 在 SmolVLA、π0.5 等模型上报告 1.6–4.8× action generation speedup。 | 重要的 flow-matching VLA 加速上界和 action quality 对照。 | 主要来自把 Euler integration 减至单步；这改变 solver steps，不应算作编译器在相同计算语义下的 speedup。 |
| **EfficientVLA**（NeurIPS 2025） | CogACT 上报告 1.93× inference speedup，SIMPLER success 下降 0.6 个百分点。 | 作为前一年训练免除型 VLA acceleration baseline 保留。 | 不是 2026 工作，且使用 CogACT，不是 SmolVLA。 |

### 主要来源

- FlashRT-PAI: https://arxiv.org/abs/2610.24349
- FlashRT RTX 5090 results: https://github.com/flashrt-project/FlashRT/blob/main/examples/blackwell/README.md
- FlashVLA: https://arxiv.org/abs/2608.27384
- vla.cpp: https://arxiv.org/abs/2606.08094
- vla.cpp RTX 5090 benchmark: https://github.com/VinRobotics/vla.cpp/blob/main/docs/benchmark/rtx-5090.md
- Reflex: https://proceedings.mlr.press/v306/guo26l.html
- Characterizing VLA across XPUs: https://proceedings.mlr.press/v306/zhou26e.html
- OxyGen: https://arxiv.org/abs/2603.14371
- ActionCache: https://arxiv.org/abs/2607.06370
- When One Step Is Enough: https://onestepflow.github.io/
- EfficientVLA: https://proceedings.neurips.cc/paper_files/paper/2025/hash/3a2ef31a1e45908901adc0ca853a8faf-Abstract-Conference.html

## 3. FlowSpec 当前结果能说明什么

当前仓库最新的独立配对验证：

| Batch | 冻结 FlowSpec 基线 | Agent 选中方案 | 配对提升 | 95% bootstrap CI |
|---|---:|---:|---:|---:|
| 1 | 16.6085 ms | 16.1505 ms | 2.92% | [2.30%, 3.42%] |
| 2 | 23.7245 ms | 22.4685 ms | 5.59% | [5.11%, 6.03%] |

两组均通过当前 max_abs_diff ≤ 0.03 数值门控；最大绝对误差分别为 0.017632 和 0.014458。候选方案分别是 action-expert GEMM + action-projection collapse，以及 action-expert GEMM + grouped-5 capture。

**重要的实验边界：** 上表是 2026-12-17 的历史配对结果。它使用真实 SmolVLA 权重和完整 predict_action_chunk 路径，但 image pixels、language token IDs、robot state 是随机生成的，noise 固定。因此它们是 fixed-shape compiler benchmark，不是录制的 LIBERO observation，也不是闭环任务成功率。2026-12-18 已单独建立与 vla.cpp 相同的确定性输入、host wall-time 边界和 checkpoint 的 RTX 5090 对照；该运行尚未产出结果，不能把历史配对数字当成外部 SOTA 胜利。

此外，VLAAgenticCompiler 现在支持两级提案：结构分析器生成有明确合法性条件的 VLA 候选；可选的 ai-vla LLM planner 在基线测量后提出一个受 scope 限制的 CompilePlan。ai_strategy.py 的 prompt / parse_plan 已接入闭环，LLM 不能执行代码或越过 CompilePlan.validate；deterministic critic 仍负责数值门控、实测延迟和最终采纳。无 OPENAI_API_KEY、FLOWSPEC_LLM_MODEL 或未显式设置 FLOWSPEC_AGENT_PLANNER=openai 时，系统明确退回结构化 agent，不声称使用了 LLM。当前已排队的 RTX 5090 matched run 使用结构化 agent；可选 LLM adapter 另有单元测试覆盖。

## 4. 公平的 SOTA 比较协议

### A. 同模型、同硬件的主比较

主表固定为 **SmolVLA 同一 checkpoint + RTX 5090 + 同一输入 shape**：

1. Official PyTorch eager。
2. Official torch.compile：default、reduce-overhead、max-autotune。
3. 冻结 FlowSpec 最强 CompilePlan。
4. FlowSpec VLA Agentic Compiler。
5. vla.cpp：先将 checkpoint、camera views、resolution、action width、precision、10-step solver 和计时边界完全对齐后再列入主表。

所有方法使用同一批 observations、同一语言指令、同一 robot state、同一初始 noise；不得为某个方法单独挑选输入或随机种子。

### B. 系统级 SOTA

FlashRT-PAI / FlashRT 当前没有在公开 benchmark 中提供同 checkpoint 的 SmolVLA 数字。若要做真正 head-to-head，应选择双方都支持的同一模型（例如 π0.5），在同一 RTX 5090、同 checkpoint、同输入和同精度下测：

- Official PyTorch compiled path；
- FlowSpec；
- FlashRT-PAI。

不能用“SmolVLA 的 FlowSpec latency”除以“π0.5 的 FlashRT latency”来计算 speedup。

### C. 算法级 SOTA 单独列

FlashVLA、Reflex、ActionCache、OxyGen、When One Step Is Enough 应单独报告，因为它们分别改变 streaming schedule、cache lifetime、action initialization、multi-task batching 或 solver NFE。它们需要同时报告：

- action latency / observation-to-action latency；
- action agreement（matched input + matched noise）；
- LIBERO / VLABench success；
- cold-start 和 steady-state latency；
- 是否 fine-tune、是否改变 solver steps、是否复用历史 action。

不能把减少 solver steps 或量化后的数字混进“同语义编译加速”主表。

### D. 统一报告指标

- P50 / P95 latency，CUDA-event 和 host wall time 分开；
- compile / graph-capture cold-start 与 steady-state 分开；
- peak VRAM；
- numerical agreement：max absolute error、MAE、cosine；
- 闭环任务 success（只在真实 benchmark episodes 上报告）；
- batch size、views、resolution、action chunk、action width、solver NFE、dtype、GPU driver / CUDA / PyTorch 版本。

## 5. 对课程项目的结论

2026 年最强的系统级对照应以 **FlashRT-PAI** 为主，**vla.cpp** 是当前最接近 SmolVLA 的公开 runtime 对照，**FlashVLA** 是同模型家族的重要算法级对照。

FlowSpec 当前已经证明相对自身冻结编译基线有 2.92% / 5.59% 的正向增量，但还没有完成同 checkpoint、同输入、同精度、同计时边界下的外部 SOTA 复现。因此现阶段不能写“超过 2026 SOTA”。正确的课程项目论证应是：构建 VLA-aware compiler/agent，解释它利用了哪些 VLA 数据流语义，并用公平对照证明其相对强基线的增量。


## 6. 2026-12-18 matched vla.cpp run

The new RTX 5090 harness uses the input recipe in
`vla.cpp/src/serving/vla-bench.cpp` rather than the older random-input
`run_smolvla.py` recipe:

- 2 camera views, each 512x512 RGB;
- language token IDs 1..16;
- 8-D LIBERO state, padded to the model's 32-D state width;
- 50-token action chunk, 32-D padded action width (7 real action dimensions);
- identical deterministic 50x32 initial noise and 10 Euler steps.

State/noise generation uses float32 arithmetic. FlowSpec host wall timing
includes per-call input refresh, policy execution and CPU action handoff;
CUDA-event latency is reported separately. vla.cpp is measured in three
independent 30-repetition rounds. Each FlowSpec candidate is measured in a
fresh process with three 30-iteration repetitions and independent compiler
caches. The baseline candidate's compiled output is frozen and reused as the
numerical reference for every later candidate.

The run also records the vla.cpp source commit, executable SHA-256 and GGUF
SHA-256. The 11-candidate agentic search evaluates the conservative causal action-prefix
candidate, two compact variants that shrink attention and QKV to the
controller-consumed horizon, the previously validated action-GEMM plus
action/time projection-collapse interaction, cross-step prefix K/V reuse,
and the AEEF controls. The correctness critic gates every adoption.

- Target repository commit: `a76db889d7726f04b424f5ba1ec0ea78dd2e7a1e`
- RTX 5090 Slurm job: `33746` (queued for priority at the time of this update)
- Regression tests before submission: **50 passed, 2 skipped**

No external-SOTA win is claimed until the job finishes and the matched
latency, numerical-error and compiler-pass reports are available.
