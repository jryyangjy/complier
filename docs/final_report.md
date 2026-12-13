# FlowSpec 最终报告：面向迭代 VLA 推理的多层专用 AI 辅助编译

> USTC《编译原理 H》课程大实验最终报告。
> 目标模型：LeRobot SmolVLA；硬件：1× NVIDIA RTX 5090（sm_120）。
> 代码：ai_compiler/（详见 docs/compiler_architecture.md）；
> 全部数据：results/*.json + docs/progress.md §10.1–10.111。
> 边界契约：不训练模型、不做 agentic 搜索、不改模型语义。

## 1. 问题与动机

SmolVLA 推理 = VLM 骨干 prefill（241-token 前缀）+ vision 编码 +
**10 步 flow-matching Euler denoise 循环**（每步 ~100 个 GEMM 节点）。
这个"迭代去噪"程序结构意味着：

1. 大量**跨迭代不变**的计算（prefix KV 投影等）被反复执行；
2. 每步的 kernel launch 开销占比高（单步 GPU 时间 ~0.8ms，小 kernel 多）;
3. 通用 `torch.compile` 的两个失效点：B=2 时官方各 mode 全部撞
   never-relaxed 数值门控（三个独立作业复现，§10.106）；autotune
   的随机选择在 B=1 也导致 4/5 安装 gate FAIL（§10.101, task29）。

**核心研究问题**：能否构造一个专用编译器，利用迭代结构做多层优化，
同时保持数值确定性，并让优化策略的生成成本（AI one-shot）远低于
在线搜索（GPU 小时级）？

## 2. 系统设计（按编译原理课程概念组织）

完整流水线图与模块 I/O 见 docs/compiler_architecture.md。摘要：

### 2.1 IR 与程序分析

前端把一次真实 denoise 调用导出为 FX 单步图（hook 捕获，
fx_ir/graph_capture.py）；use-def 分析（fx_ir/loop_structure.py）把
节点分为 LOOP-VAR / SIDE-EFFECT / INVARIANT / PER-ITER，并做
**双层不变量区分**（跨迭代不变 vs 跨请求不变）——后者保证请求相关
量（prefix 输入）不被错误常量化。

### 2.2 中端优化（图变换 pass）

| 变换 | 判据/算法 | 实测判定 |
|---|---|---|
| per_request LICM | 链级 use-def 检查 + prefix 源匹配，hoist 到 pre_gm | E2E 中性但消除每步冗余、扫清 CUDA Graph 障碍（诚实记录） |
| 共享输入线性融合 | 同输入 ≥2 linear → 权重 concat 单 GEMM + split | 进交付栈；census 证据（大量 tiny GEMM） |
| CSE | meta（dtype+shape）全同才合并 | 正确、E2E 收益未测出（future work） |
| 冗余 cast 消除 | meta 证明 no-op cast | 正确、同上 |
| static_cache | DynamicCache 突变 → 不可变前缀 | CUDA Graph 捕获前提（交付栈核心） |
| 跨迭代 KV hoisting | use-def 不变性 | **负结果**：图级正确、E2E 负/中性（注册表如实入库） |

### 2.3 区域编译

按计算语义划分三个区域并各配策略：prefill（VLM 骨干，max-autotune）、
vision（体区域捕获绕开 index_put_ 阻断，cg_consolidated_ma）、
denoise（per-unit CUDA Graph 粒度）。vision 整塔自动捕获失败
（Task 6）是"自动切分不足、需要语义化区域"的直接证据。

### 2.4 后端与目标代码生成

TorchInductor lowering + 模板 GEMM codegen，Triton 编译 955 候选/
形状。FlowSpec 的自研层是**钉扎协议**：capture 记录算法选择 →
replay 固化 → ladder 归因（gate FAIL 时按槽位 ATen 回退定位）。

### 2.5 运行时系统

CUDA Graph（per-unit replay）、static_cache、所有权协议
（ownership.py：跨捕获域张量捕获外 clone）、跨相机 vision 批处理、
bf16 QK（census 定位的 fp32 sgemm 热点消除）。

## 3. 三个核心贡献

### 贡献 1：面向迭代 VLA 推理的多层专用编译架构

**主张**：prefill / vision / denoise 三区域各有最优策略，按区域
编译 + 跨区域所有权协议，优于单一 torch.compile 配置。

**代码支撑**：compiler.py（_install_prefill_scope L636、
_install_vision_scope L118、execute_plan L984）、chunk_euler.py、
ownership.py、vision_batch.py。

**实验支撑**：B=1 三层栈实测派生 −1.59（denoise pin）−1.24
（vision，task31 job 30888）−0.27（prefill，task34b job 31383）
≈ −3.1ms；E2E 从 eager ~153ms 至 ~16.5ms 量级（≈9×）。B=2 两层
−0.94−0.93ms（job 31146）。官方 torch.compile 对照臂在 B=2 全数
门控 FAIL（§10.106）。

### 贡献 2：数值约束下的增量式确定性 Autotuning（Pin Table 协议）

**主张**：autotune 的实时随机选择与数值确定性根本冲突；capture/
replay/ladder 协议把选择固化为可验证的表，实现"既用满 955 候选
性能空间、又逐 bit 可复现"。

**代码支撑**：autotune_pin.py（1052 行）、pin_pipeline.py（524 行）、
task25c 门控、RobustSpec 盖章（gate_verified + workload meta）。

**实验支撑**：金标准位哈希链跨 5 个作业、2 块板卡复现；
task29 反例（无钉扎 4/5 gate FAIL）；§10.110 pointwise 覆盖发现
（合并表 last-write-wins 会覆盖 pointwise 条目 → 数值漂移 →
"合并表必须自验证"规则 + pointwise freeze future work）；
B=2 8e-6 薄裕度拒绝采纳案例（门控真的在咬人）。

### 贡献 3：One-shot AI 编译策略生成

**主张**：把"程序结构剖析 + 实测机制知识 + 已验证 pin 表清单"
作为上下文，AI 一次性产出合法 CompilePlan，达到人工最优水平，
在线搜索成本为零——与规则策略、随机搜索、预算 autotuning 同场
对比（同一合法候选空间）。

**代码支撑**：ai_strategy.py（585 行）、mechanisms.py（20 条注册表）、
strategy.py（one-shot JSON schema + REGISTERED_PASSES）、
plan.py（schema + validate）。

**实验支撑**：§5 v3 方法对比（task26，jobs 31384/31385，§10.112）：
AI one-shot 与人工最优**计划级完全一致**（plan 逐字段相同），
GPU 搜索预算为零（对照：随机搜索 67–77 GPU-min 且 0/10 可测臂
过门控；budgeted 7 GPU-min）。

## 4. 实验总结

### 4.1 §5 方法对比（v3 最终，jobs 31384/31385，§10.112）

协议：30 iters / 5 warmup，固定种子，never-relaxed 门控，私有
Inductor 缓存，AI 臂 prompt→plan→eval 隔离（计划先于评测提交）。
所有方法（AI/Rules/Search）访问同一合法候选空间（含 prefill_mode、
prefill_vision、pin_table 轴）。

**B=1**（eager p50=157.14ms）：

| 方法 | p50/p95 ms | Gate | Launches | Peak MB | Compile s | 备注 |
|---|---|---|---|---|---|---|
| Eager | 157.14/165.46 | PASS | 29161 | 986 | 0 | 基线 |
| TC Default | 61.99/80.74 | PASS | 8760 | 1072 | 0 | |
| TC Reduce-overhead | 30.38/30.63 | PASS | 6098 | 986 | 0 | |
| TC Stepwise | 30.24/30.31 | PASS | 6091 | 986 | 0 | |
| Best Manual（冻结三层栈） | 23.19/27.77 | PASS | 3540 | 1187 | 230 | 本轮处慢态区间（见下） |
| Random Search ×8 | 18.76–50.49 | 0/5 可测全 FAIL | — | — | — | 另 3 臂 ERR（2× pin-meta 护栏、1× capture） |
| Budgeted Autotuning ×4 | 30.20–33.49 | 3/4 PASS | ~5.6–5.9k | — | 0 | |
| AI ai-graph / region / kernel / runtime | 28.06/23.94/29.15/29.69 | PASS/FAIL/FAIL/PASS | — | — | ≤15 | 单层不足 |
| **AI ai-full** | **16.83/17.07** | **PASS** | 3343 | 1193 | 190 | = 冻结交付 |

**B=2**（eager p50=169.05ms）：

| 方法 | p50/p95 ms | Gate | Launches | Peak MB | Compile s | 备注 |
|---|---|---|---|---|---|---|
| Eager | 169.05/182.32 | PASS | 30009 | 1032 | 0 | |
| TC Default / RO / Stepwise | 62.91/35.88/49.92 | **全 FAIL**（0.045） | — | — | 0 | B=2 第 3 次独立复现 |
| Best Manual（冻结两层栈） | 23.34/24.21 | PASS | 3564 | 1237 | 123 | |
| Random Search ×8 | 22.16–60.58 | 0/5 可测全 FAIL | — | — | — | 另 3 臂 ERR |
| Budgeted ×4 | 35.25–37.26 | 0/4 PASS | — | — | 0 | |
| AI 单层 ×4 | 29.70–35.03 | 全 FAIL | — | — | ≤15 | |
| **AI ai-full** | **22.91/22.97** | **PASS** | 3367 | 1229 | 94 | = 冻结交付 |

**加速比**（直接实测）：B=1 ai-full vs Eager **9.34×**、vs TC
RO **1.81×**；B=2 vs Eager **7.38×**（TC 无 gate 合法对照）。

**GPU 搜索成本**：Random 67/77 GPU-min，Budgeted 7.0/7.4 GPU-min，
**AI 0**（one-shot；编译安装 190s/94s 非搜索成本）。

**确定性/重放**：ai-full 与 best_manual 计划逐字段相同；两者
worst_obs 与对应 pin 表金标准一致（B=1 0.034437=t33b1 第 6 次
跨作业复现；B=2 0.029992=t30b2）；pin 命中 834/834 与 546/546、
零 miss；rules_auto_select 本地重放复核一致。

**实测 vs 派生**：上表全部为直接实测；三层栈 −3.1ms 累计与各层
−1.59/−1.24/−0.27 为跨作业配对测量**派生**值（各层基线不同）。
**诚实声明**：B=1 best_manual 23.19 vs ai-full 16.83 的 6.36ms
差是**同一计划**下的执行状态噪声（§10.96 双峰），不构成 AI 性能
优势；AI 的结论是"计划级命中人工最优 + 零搜索成本"。

### 4.2 最终交付配置（冻结）

- **B=1**（configs/final_plans/B1.json）：三层栈 = denoise pin
  （t25z33 谱系）+ vision ma（t30b1）+ prefill ma（t33b1）；
  每层 ROBUST_ADOPTED 独立验证。
- **B=2**（configs/final_plans/B2.json）：两层栈 = denoise pin
  （t25z38）+ vision ma（t30b2）。
- 两配置均 validate() 干净、AI one-shot 独立命中同一方案
  （configs/task26_plans/ai-full_B{1,2}.json 与冻结计划一致）。

### 4.3 正确性与确定性

- never-relaxed 门控：6 固定观测，预算 max(0.03, envelope+0.005)；
- 位哈希确定性：金标准链 5 复现、跨板卡；
- 配对确认协议：多轮交替测量取中位数，对冲执行状态漂移。

## 5. 诚实的局限与 Future Work

1. **B=2 prefill 层未采纳**：配方已验证（task32/33/34b），但 t30b2
   裕度仅 8e-6，追加数值层风险大于收益（非结题必要条件）。
2. **pointwise freeze**：build_table 合并会覆盖 pointwise 调优条目
   （§10.110），需显式冻结选项。
3. **CSE / cast-elim 无实测 E2E 收益**：正确性完备、收益未测出，
   保留为机制不宣称加速。
4. **手写 Triton kernel 仅选择性 patch**：实测多数形状模板池更优。
5. **数值验证是门控近似而非形式化证明**：位哈希覆盖重放确定性，
   不覆盖"语义等价"的全空间。
6. **执行状态双峰**：sub-ms 级差异受 GPU 执行状态支配（两块板卡
   均观测到），故所有采纳判定要求 ≥ 噪声的裕度与多轮配对。

## 6. 交付物清单

- 代码：ai_compiler/（5506 行核心 + 1771 行 passes/fx_ir）
- 冻结配置：configs/final_plans/{B1,B2}.json
- Pin 表：results/autotune_pin_*.json（14 张，全部带验证元数据）
- 文档：compiler_architecture.md（本目录）、final_report.md、
  presentation_guide.md、progress.md（§10.1–10.111 完整日志）
- 实验：benchmarks/task26_p8_methods.py（12 方法对比 harness）+
  results/task26_p8_methodsv3_B{1,2}.json
- 测试：tests/（22 文件，最终运行结果见交付总结）