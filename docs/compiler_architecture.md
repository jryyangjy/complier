# FlowSpec 编译器架构

> 面向迭代 VLA 推理的多层专用编译系统（USTC 编译原理 H 大实验）。
> 目标模型：HuggingFace LeRobot **SmolVLA**（SmolVLM2-500M 视觉语言骨干 +
> flow-matching 动作专家）；硬件：NVIDIA RTX 5090（sm_120）。
> 本文档描述编译器的完整流程、每个模块的输入/输出/算法/正确性保障与代码位置。
> 全部结论有实测支撑（docs/progress.md §10.x 与 results/*.json）。

## 0. 为什么 FlowSpec 是一个编译器

FlowSpec 满足编译器的全部构成要素：

1. **前端**：把 Python/PyTorch 程序（SmolVLA 的 `predict_action_chunk`）
   表示为中间表示（FX Graph / torch.export 产物）；
2. **中端**：在 IR 上做与硬件无关的变换——循环不变量外提（LICM）、
   公共子表达式消除（CSE）、冗余 cast 消除、共享输入线性层水平融合——
   每个变换都有基于 use-def 分析的合法性检查；
3. **后端**：区域划分（region partition）→ 目标代码生成委托给
   TorchInductor/Triton，再由 FlowSpec 的 autotune 钉扎协议把不确定的
   kernel 选择固化成确定性的选择表；
4. **优化策略层**：一个 one-shot 的 AI 编译策略（读程序结构 + 硬件信息 +
   实测优化知识，产出 CompilePlan JSON），以及确定性规则策略作为对照；
5. **验证**：数值门控（never-relaxed error budget）+ 位级确定性重放，
   等价于编译器正确性测试。

关键设计边界（AGENTS.md 契约）：**不训练模型、不做 agentic 搜索循环、
不改模型语义**。AI 只产出一次性离线策略，确定性编译器执行之。

## 1. 流水线总览

```
SmolVLA Program (Python/PyTorch)
  │  torch.export / FX symbolic_trace + hook 捕获
  ▼
Frontend / FX IR            ai_compiler/fx_ir/graph_capture.py
  │  denoise_step 单步子图 + 每请求不变量上下文
  ▼
Program Analysis            ai_compiler/fx_ir/loop_structure.py
  │  use-def 分类：LOOP-VAR / SIDE-EFFECT / INVARIANT / PER-ITER
  ▼
AI Compilation Strategy     ai_compiler/ai_strategy.py（+ mechanisms.py 知识库）
  │  one-shot JSON 决策（prompt 上下文 = 校准剖析 + 机制注册表 + pin 表清单）
  ▼
CompilePlan（schema+合法性） ai_compiler/plan.py（CompilePlan.validate）
  │
  ▼
Pass Manager / 确定性编译器  ai_compiler/compiler.py execute_plan()
  │  ai_compiler/passes/*（per_request_licm、fuse_linears、cse、
  │    redundant_cast_elimination、static_cache、kv_hoisting…）
  ▼
Region Compilation          compiler.py _install_prefill_scope / _install_vision_scope
  │  prefill 区域（VLM 骨干 241-token 前缀）| vision 体（ViT+connector）
  │  | denoise 区域（10 步 Euler 循环，chunk_euler.py 粒度控制）
  ▼
Kernel Lowering & Autotuning  TorchInductor（图 lowering + 模板 GEMM 代码生成）
  │                            Triton（955 候选 kernel 池）
  │  确定性固化：ai_compiler/autotune_pin.py（Pin Table 捕获/重放协议）
  ▼
Runtime Optimization        passes/static_cache.py（KV 缓存函数化）、
  │                        ownership.py（跨捕获域张量所有权）、
  │                        vision_batch.py（跨相机批处理）、attention.py（bf16 QK）
  ▼
GPU Execution               torch.compile 产物 + CUDA Graph 重放
  ▼
Correctness Verification    task25c 门控（6 观测 obs A–F，never-relaxed
                             误差预算）+ 位哈希确定性重放 + RobustSpec 协议
```

## 2. 模块详解

### 2.1 前端 / FX IR（`ai_compiler/fx_ir/graph_capture.py`，125 行）

- **输入**：一次真实的 `predict_action_chunk` 调用（hook `denoise_step`）。
- **输出**：denoise 单步子图（torch.export 产物，回退 fx.symbolic_trace）
  + 捕获时的循环不变量上下文（prefix_pad_masks、prefix past_key_values）。
- **算法要点**：不手工重建张量（图像 resize/状态投影手工推导易错），
  而是在真实调用中捕获形状正确的子图。
- **语义保障**：捕获的是模型自己的执行路径；导出图与 eager 单步数值
  对齐后才进入后续变换。
- **实测**：导出图 100 个 GEMM 节点/步（Phase VI 结构解码，
  progress.md §10.24 区域）。

### 2.2 程序分析（`ai_compiler/fx_ir/loop_structure.py`，165 行）

- **输入**：导出 FX 图。
- **输出**：逐节点分类——LOOP-VAR（循环携带/动态输入 x_t、timestep）、
  SIDE-EFFECT（突变/不透明目标，保守视为不纯）、INVARIANT（传递依赖全为
  权重/常量且无副作用 → LICM 候选）、PER-ITER（其余）；并对每个不变量
  节点标注其"请求源"常量（prefix K/V 等）。
- **算法**：use-def 图遍历 + 传递闭包分类——这是教科书式的数据依赖分析，
  但针对"跨迭代不变 vs 跨请求不变"做了双层区分（对 LICM 正确性至关重要：
  循环不变但每请求变化的张量不能烘成常量，见 2.4）。

### 2.3 AI 编译策略（`ai_compiler/ai_strategy.py` 585 行 + `mechanisms.py` 363 行）

- **输入**：校准上下文——实测区域剖析（region 耗时分解）、硬件信息
  （RTX 5090 特征）、**机制注册表**（20 条：每条 = 机制 × 实测判定
  win/blocked/contract × 证据）、**pin 表清单**（14 张已验证表，含
  workload 与配对增益）。
- **输出**：一次性 CompilePlan JSON（无 agentic 循环）。
- **合法性**：`parse_plan` 按臂作用域（ai-graph/region/kernel/runtime/full）
  过滤字段，静默忽略越权键；`CompilePlan.validate()` 做硬约束
  （如 autotune_pin ⇒ denoise max-autotune + RobustSpec 完整性；
  kv_clone=False ⇒ mark_step_begin=True）；决策时刻还做表兼容性检查
  （`table_compatibility`）。
- **为什么有效**（§5 v3 实验结论）：AI 的信息类 = 程序结构 + 实测优化
  知识，使其 one-shot 即命中人工最优计划（与 best_manual 逐字段一致），
  而随机搜索花 67–77 GPU-min 仍 0/10 可测臂过门控；单层 AI 臂不足或
  门控 FAIL（跨层耦合被量化）。
- **实测**：§5 v3（task26，§10.112）——ai-full 双批 = 冻结交付、
  零 GPU 搜索预算、金标准位哈希复现。

### 2.4 中端优化 Pass（`ai_compiler/passes/`，共 ~1450 行）

| Pass | 文件 | 算法 | 实测判定 |
|---|---|---|---|
| per_request_licm | per_request_licm.py（392 行） | 真实 use-def 不变量分析 + 从 k/v_proj 匹配器播种 hoist 链，**要求链上每个节点**通过依赖检查（循环不变 + 纯 + 恰一个 prefix 源）；把 prefix 常量改写成显式张量输入，hoist 出的投影链移到每请求执行一次的 `pre_gm` | 进交付栈（graph_passes）；E2E 增益负/中性但消除每步冗余投影（liho_no_e2e_win 注册表条目，如实记录） |
| fuse_shared_input_linears | fuse_linears.py（185 行） | 共享同一输入节点的 ≥2 个 aten.linear 组 → 权重 concat 成单个大 GEMM + split_with_sizes 切回 | 进交付栈；消除大量 tiny GEMM 的发射/尾延迟（Task 18b kernel census 驱动） |
| cse | common_subexpression_elimination.py | 按 (op,target,结构参数) 分组，FakeTensor meta（dtype+shape）全同才合并；跳过不纯目标 | 注册但交付栈未启用（收益未测出） |
| redundant_cast_elimination | redundant_cast_elimination.py | `to(x,dtype=d)` 当 meta(x).dtype==d → 纯 no-op 消除；相邻对消 | 同上（严格保数值） |
| static_cache | static_cache.py | 把 LeRobot 的 DynamicCache 原地突变（cat 扩容 + 数据依赖裁剪）替换为**不可变前缀 + 显式张量**的 drop-in——这是 CUDA Graph 捕获成功的前提 | 交付栈核心（cache="static_cache"） |
| kv_hoisting | kv_hoisting.py / ir_kv_hoist.py / loop_invariant_hoisting.py | 跨注意力 KV 投影外提（10 步循环不变） | **负结果如实记录**：图级正确但 E2E 负/中性（注册表 blocked 条目） |

**正确性保障模式**（所有 pass 共用）：FakeTensor meta 上做类型/形状判定
（不运行即知 dtype）、纯度检查（副作用节点保守不动）、变换后图与 eager
单步数值对齐、门控在 E2E 层面兜底。

### 2.5 区域编译（`compiler.py` 的 `_install_prefill_scope`/`_install_vision_scope` + `chunk_euler.py`）

SmolVLA 推理天然分三个计算区域，各有不同的最优编译策略：

- **prefill 区域**（VLM 骨干，241-token 前缀，B=1 ~2ms）：
  `torch.compile(vlm_with_expert.forward, mode=plan.prefill.mode)`。
  mode ∈ {default, reduce-overhead, max-autotune}——max-autotune 让
  backbone GEMM 进 EXHAUSTIVE 调优池（task32 §10.108：区域 −17%）。
- **vision 体**（ViT encoder + post_layernorm + connector，B=1 ~5–6ms）：
  整塔捕获被 `aten.index_put_` 阻断（Task 6），故只融合纯张量数学的
  **体**（`_VisionBody`）；`cg_consolidated_ma` = 体区域 + max_autotune
  （task29 §10.101：−18% 区域耗时）。
- **denoise 区域**（10 步 Euler 循环，B=1 ~8ms）：
  `chunk_euler.py` 粒度控制——granularity=1 每步一个编译单元（10 次
  CUDA Graph 重放）/ grouped / full-loop（整循环一图）。交付栈用
  per-unit + cudagraph。

**跨区域数据依赖**由所有权策略处理（2.7）。**Graph break** 语义：区域
边界即显式编译边界，AI/规则策略按区域选 mode，而不是让 Dynamo 自动
切分——这是"专用编译"相对通用 `torch.compile` 的核心差异（§5：官方
tc 各 mode 在 B=2 全部撞误差预算）。

### 2.6 后端：Lowering、Kernel 生成与 Autotuning 钉扎

- **TorchInductor** 承担图 lowering 与模板 GEMM 代码生成（Triton 模板 +
  ATen/cuBLAS/cutlass 候选池）；**Triton** 提供 955 候选/形状的 kernel
  空间（EXHAUSTIVE 搜索空间，`TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_SEARCH_SPACE`）。
- **FlowSpec 自研：autotune 钉扎协议**（`autotune_pin.py` 1052 行 +
  `pin_pipeline.py` 524 行）。问题：autotune 按实时基准选 kernel →
  跨运行选择随机 → 数值/性能不可复现，且随机选择会撞数值门控
  （task29：4/5 安装 FAIL）。协议：
  - **capture 模式**：hook Inductor 的算法选择缓存（PersistentCache、
    AlgorithmSelectorCache.prescreen_choices、CachingAutotuner 等），
    种子表命中直接 SERVED（数值冻结），miss 走真实 benchmark 并记录事件；
    `build_table()` 合并 = 冻结槽位 ∪ 新事件（**注意：pointwise 调优
    条目也会被合并覆盖——§10.110 发现，合并表必须在自身上重验**）；
  - **pin（replay）模式**：按表回放选择 → 完全确定性；
  - **归因 ladder**：门控失败时按槽位强制 ATen 回退、按 worst-obs 比
    排序、升级到全 ATen rung（29550 教训：ladder 而非 one-shot）。
  - **实测**：三层表 t25z33→t30b1→t33b1（B=1）、t25z38→t30b2（B=2）；
    每层都通过 never-relaxed 门控 + 双安装位一致 + 配对确认；金标准
    位哈希跨作业跨板卡复现 5 次。
- **手写 Triton kernel 杠杆**（`triton_kernels.py`/`kernel_patch.py`，
  Phase V）：对热点 vision Linear 用 P1.3 调优的 Triton GEMM 打补丁
  （adapter，不改模型计算）——按实测判定选择性 patch（1356 配置扫描）。

### 2.7 运行时优化

- **static_cache**：见 2.4——CUDA Graph 捕获的前提。
- **所有权策略**（`ownership.py` 85 行）：捕获域内产生的张量是 cudagraph
  静态缓冲；被另一捕获域消费时必须在捕获外 eager clone（Task 4/4b
  发现的 "overwritten by subsequent run" 安全检查），kv_clone 轴显式
  建模这一边界。
- **跨相机批处理**（`vision_batch.py` 122 行）：多相机循环 → 一次
  stack 后单个 vision 体调用（区域重放次数减半）。
- **bf16 QK 注意力**（`attention.py` 144 行）：QK^T 的 fp32 上转是
  Task-23 census 定位的最大 fp32 sgemm 来源（160/176）；plan 轴
  attention_qk_dtype=bf16 消除之（数值影响在门控内实测）。
- **私有缓存卫生**（compiler.py `_ensure_private_inductor_cache`，
  25z48）：钉扎计划的编译在进程级私有 fresh Inductor 缓存目录中进行，
  杜绝跨作业缓存污染。

### 2.8 正确性验证体系

- **门控（never relaxed）**：6 个固定观测 obs A–F（固定种子输入），
  `obs_max_abs ≤ max(0.03, envelope+0.005)`，envelope 来自各 workload
  的 A0_base 实测（B=1 task25c / B=2 task25m）。任何优化不得放宽。
- **确定性**：6-obs 位哈希（`_bit_hash`）跨安装/跨作业/跨板卡比对；
  金标准链（同一表的重放位哈希必须一致）。
- **RobustSpec**：钉扎表的采纳需完整稳健性盖章（workload meta、
  板卡、配对确认、gate_verified 块）。
- **诚实协议**：所有测量分开报告 cold-start 编译时间 / warmup /
  稳态 P50/P95；配对交替测量对冲执行状态漂移（§10.96：sub-ms 差异
  受执行状态支配，≥1ms 方向稳健）；负结果如实入库（注册表 blocked
  条目、task34 首跑 INVALIDATED 等）。

## 3. FlowSpec 自研 vs 现有基础设施的职责边界

| 层 | FlowSpec 自研 | PyTorch / TorchInductor / Triton |
|---|---|---|
| 前端 | hook 捕获策略、单步子图导出编排 | dynamo / torch.export / FX |
| 分析 | use-def 双层不变量分类（跨迭代 vs 跨请求） | FX 图基础设施、FakeTensor meta |
| 中端 | 全部图变换 pass（LICM/融合/CSE/cast/static_cache） | — |
| 策略 | CompilePlan schema + 合法性 + AI one-shot 接口 + 机制注册表 | — |
| 区域 | 区域划分/粒度/所有权/跨相机批处理 | torch.compile 区域机制、cudagraph_trees |
| kernel | 钉扎协议（捕获/重放/归因 ladder）、选择性 Triton patch | Inductor lowering、模板 GEMM、Triton 编译、cuBLAS/cutlass |
| 验证 | 门控协议、位哈希、RobustSpec、配对 harness | torch 数值原语 |

## 4. 关键实测结果（摘要，§5 v3 最终，§10.112）

- B=1：eager 157.14ms → ai-full（= 冻结三层栈）16.83ms（**9.34×**）；
  相对 torch.compile reduce-overhead 30.38ms **1.81×**。三层 pin
  派生增益 −1.59（denoise）−1.24（vision）−0.27（prefill）≈ −3.1ms。
- B=2：eager 169.05ms → ai-full（= 冻结两层栈）22.91ms（**7.38×**）；
  官方 torch.compile 各 mode 在 B=2 全部 FAIL never-relaxed 门控
  （本次第 3 次独立复现）。pin 层派生增益 −0.94 −0.93ms。
- §5 方法对比：AI one-shot 与人工最优**计划级一致**、零 GPU 搜索
  预算；随机搜索 67–77 GPU-min 仍 0/10 可测臂过门控；单层 AI 臂
  不足/门控 FAIL（跨层耦合量化）。
- 完整数据：results/task26_p8_methodsv3_B{1,2}.json（最终）、
  docs/progress.md §10.1–10.111。