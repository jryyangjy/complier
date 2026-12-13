# FlowSpec 答辩指南

> 假设听众：深度学习 / GPU 背景很强，编译原理背景较弱。
> 策略：每个编译概念先给"教科书定义一句"，再用 FlowSpec 的真实代码/
> 数据举例。所有数字来自 results/*.json 与 docs/progress.md，无虚构。

---

## 第一部分：从零讲编译器概念（配 FlowSpec 实例）

### 1. IR（中间表示）是什么

**教科书**：编译器把源代码翻译成一种与具体硬件无关的中间语言（IR），
再在 IR 上做多轮变换，最后 lowering 到目标代码。IR 让"分析"与
"代码生成"解耦——所有优化都面对同一棵树，而不是直接面对上千行 C++。

**FlowSpec 实例**：我们用 PyTorch 的 FX（Python 函数级图 IR）+
torch.export。`ai_compiler/fx_ir/graph_capture.py` 用 hook 捕获
denoise 循环的单步导出图——100 个 GEMM 节点的子图（实测 Phase VI）。
之后所有 pass 都在这张图上做 use-def 遍历、节点替换、重连。
答辩一句话：**"我们的 IR 是 FX Graph，前端把 SmolVLA 的一次真实
denoise 调用导出为单步图，中端 pass 全部以图节点为单位读写。"**

### 2. 程序分析（use-def / 数据依赖）

**教科书**：use-def 分析把每个值（def）与使用它的节点（use）连成图；
不变量分析沿这张图传播属性，决定哪些计算可以移动或删除。

**FlowSpec 实例**：`fx_ir/loop_structure.py` 把每个节点分为四类——
LOOP-VAR（随迭代变化的 x_t、timestep）、SIDE-EFFECT（副作用节点，
保守视为不纯）、INVARIANT（传递依赖里只有权重/常量 → 可外提）、
PER-ITER（其余）。关键创新是**双层区分**：区分"跨迭代不变"和
"跨请求不变"——prefix KV 投影每请求只算一次，但**不能**烘成常量
（每个请求输入不同）。这就是为什么 LICM 之后还要一个显式的
`pre_gm`（每请求图）承载 hoist 出去的投影链。

### 3. 中端优化：LICM / CSE / 融合 / 死代码

- **LICM（循环不变量外提）**：循环里反复算但结果不变的东西，挪到循环外。
  FlowSpec 的 `passes/per_request_licm.py`：10 步 Euler 循环中，prefix
  attention 的 KV 投影每步都在重算，use-def 分析证明其输入是请求常量 →
  外提到 `pre_gm`。诚实结论（见 final_report）：E2E 时间收益中性，
  但它消除了每步冗余计算并为 CUDA Graph 捕获扫清动态 shape 障碍。
- **CSE（公共子表达式消除）**：同输入同算子的重复节点只算一次。
  `common_subexpression_elimination.py`，FakeTensor meta（dtype+shape
  完全一致）才合并——编译期不真跑，用 meta 张量推断。
- **水平融合（fusion）**：`fuse_linears.py` 把"共享同一输入"的多个
  linear 拼成一个大 GEMM（权重 concat，输出 split 切回）。**为何加速**：
  10 个小 GEMM = 10 次 kernel launch + 10 次尾延迟（kernel 只填满 GPU
  一部分 SM）；1 个大 GEMM = 1 次 launch，算术强度更高，SM 填满。
  这是"减少 launch 开销 + 提高单 kernel 效率"的教科书融合论证。
- **冗余 cast 消除**：`redundant_cast_elimination.py` 在 meta 上证明
  `x.to(torch.float32)` 当 x 已是 float32 时是 no-op，直接删除节点。

### 4. 区域编译（region compilation）

**教科书**：把程序按行为特征切成若干区域，每个区域选不同的编译
策略/目标代码生成方式（类比：热点函数用 -O3，冷代码用 -O0）。

**FlowSpec 实例**：SmolVLA 有三个天然区域，实测最优策略各不相同：

| 区域 | 耗时占比(B=1) | 特征 | 交付策略 |
|---|---|---|---|
| prefill（VLM 骨干 241-token 前缀） | ~2ms | 一次性、GEMM 主导 | max-autotune + CUDA Graph |
| vision（ViT+connector） | ~5-6ms | 批处理友好 | 体区域捕获 + max-autotune + CUDA Graph |
| denoise（10 步 Euler 循环） | ~8ms | 循环、每步重复 | per-unit CUDA Graph 重放 |

**与 torch.compile 自动切分的区别**：Dynamo 遇到动态 shape/不纯算子
就 graph break，切出来的是"编译器被迫的碎片"；FlowSpec 按**计算语义**
主动划分（`_install_vision_scope`/`_install_prefill_scope`/
`chunk_euler.py` 粒度轴），边界处用显式所有权协议交接张量。
vision 整塔捕获被 `aten.index_put_` 阻断（Task 6 实测）就是"自动
切分不够、必须人工区域化"的直接证据。

### 5. 后端：代码生成与 kernel 选择

**教科书**：后端把 IR  lowering 到目标代码。深度学习编译器里，
GEMM 不逐个手写，而是从模板池（tile size、stage、warp 数…）里
autotune 挑最快的——这就是"kernel schedule 与 codegen 的关系"：
schedule（BLOCK_M/N/K、num_warps 等配置）决定 codegen 出来的 kernel
长什么样，autotune 就是在 schedule 空间上搜索。

**FlowSpec 实例**：TorchInductor 做 lowering + 模板 GEMM 代码生成，
Triton 编译 schedule 候选（实测每个 GEMM 形状 955 个候选——
`TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_SEARCH_SPACE` 下的 EXHAUSTIVE 空间）。
FlowSpec 自研的部分不是 codegen，而是**让 codegen 的选择不随机**
（见下面 autotuning 数值波动与 pin table）。

### 6. Autotuning 的数值波动问题（本项目核心发现之一）

**现象（实测）**：autotune 按实时 benchmark 挑 kernel。两个后果：
① 不同运行挑不同 kernel → 数值和性能不可复现；② 某些快 kernel
数值路径不同，会撞误差预算——task29 实测 4/5 次安装因随机选择
gate FAIL。**这就是"为什么需要 pin table"：autotune 的随机性是
性能优化和数值确定性之间的直接冲突。**

### 7. Pin Table：数值约束下的确定性 autotuning（核心贡献 2）

**协议**（`autotune_pin.py`）：
1. **capture**：跑一次 max-autotune 编译，hook Inductor 的算法选择
   缓存，把"哪个形状选了哪个 kernel 配置"记成表；
2. **replay**：后续编译按表回放选择 → 每次生成完全相同的 kernel；
3. **验证**：门控（6 观测 never-relaxed 误差预算）+ 双安装位哈希一致 +
   跨作业复现（金标准哈希链复现 5 次、跨两块 GPU 板卡）；
4. **失败归因**：gate FAIL 时按槽位强制 ATen 回退（ladder），
   按最差观测排序逐个试，直到定位问题槽位——29550 的教训是
   "ladder 而非 one-shot 归因"。

**诚实的坑（§10.110 发现）**：合并新表时 last-write-wins 会把
**pointwise**（layer_norm 等）条目也覆盖——不同 XBLOCK 的 reduction
顺序不同 → 数值漂移。所以合并表必须在自身上重跑完整验证。这条
发现直接催生 future work"pointwise freeze"。

### 8. CUDA Graph（运行时）

**教科书**：把一串 kernel launch 录制成图，之后一次 `graph.replay()`
重放——省掉每次的 CPU 端 launch 开销（小 kernel 多的场景收益最大）。
限制：捕获期间的张量地址、shape、stream 语义必须固定，所以任何
动态分配（比如 LeRobot DynamicCache 的 cat 扩容）都会阻止捕获。

**FlowSpec 实例**：`passes/static_cache.py` 把 DynamicCache 的
原地突变替换为"不可变前缀 + 显式张量"——这是 CUDA Graph 捕获成功的
前提（Task 4 发现的 cudagraph 静态缓冲被后续 run 覆写问题 →
`ownership.py` 的所有权协议：跨捕获域消费的张量必须捕获外 clone）。
denoise 区域最终形态：每步一个编译单元，10 次 graph replay。

### 9. 正确性验证体系

门控协议（`task25c.gate_check`）：6 个固定观测（固定种子输入）
`obs_max_abs ≤ max(0.03, envelope+0.005)`，envelope 是 workload 的
基线实测（B=1 task25c / B=2 task25m），**从不放宽**。加位哈希
确定性重放 + RobustSpec 采纳协议（gate_verified + workload meta +
配对确认）。类比编译器测试：这是"优化不得改变可观察行为"的
形式化 + 数值松弛版。

---

## 第二部分：必答 11 问（精炼版答案）

**Q1 为什么 FlowSpec 是"编译器"而不只是调参脚本？**
它具备编译器全要素：FX IR 前端、use-def 程序分析、图变换中端
（LICM/CSE/融合/cast 消除）、区域划分 + kernel 选择固化（相当于
后端）、验证体系（正确性测试）。CompilePlan 是它自己的 IR-level
编译指令集（JSON schema + validate 合法性检查）。

**Q2 哪些阶段是自研，哪些用了现成框架？**
自研：IR 捕获编排、use-def 双层分析、全部图 pass、区域划分与所有权、
CompilePlan schema、autotune 钉扎协议、门控验证体系、AI 策略接口。
现成：PyTorch/dynamo/export（前端机制）、TorchInductor（lowering +
codegen）、Triton（kernel 编译）、cuBLAS/cutlass（候选池）。
边界表见 compiler_architecture.md §3。

**Q3 AI 在编译器里的角色？**
one-shot 离线策略生成器：读程序结构 + 实测剖析 + 20 条机制注册表 +
14 张已验证 pin 表，一次性产出 CompilePlan。**不是** agentic 搜索
循环（明确排除，AGENTS.md 边界）。确定性规则策略是同一接口的对照臂。

**Q4 IR 是什么？改了什么？**
FX Graph（torch.export 产物）。改动：LICM 把 prefix KV 投影链改写成
显式张量输入并移到 pre_gm；融合把 N 个 linear 节点替换为 1 个大
linear + split；static_cache 把 cache 突变节点替换为不可变前缀读。

**Q5 LICM 的合法性判据？**
节点外提当且仅当：传递 use-def 依赖中所有叶节点是权重/常量或
请求输入、链上无副作用节点、且每个节点恰好有一个 prefix 源
（per_request_licm.py 的匹配器播种 + 链级检查）。跨请求不变 ≠ 跨
迭代不变——双层区分保证不会把请求相关量烘死。

**Q6 fusion 为什么加速？**
减少 kernel launch 次数（10→1）+ 消除小 kernel 尾延迟（SM 填不满）
+ 提高单 kernel 算术强度。Task 18b 的 kernel census 是证据来源：
热点是大量 tiny GEMM 而非单个大算子。

**Q7 kernel schedule 和 codegen 的关系？**
schedule（BLOCK_M/N/K、num_warps、stages）是 codegen 的输入参数；
Inductor 模板按 schedule 生成具体 Triton kernel；autotune 在 955
候选/形状的 schedule 空间上实测搜索。FlowSpec 的钉扎把"搜索出的
schedule 选择"固化为表。

**Q8 autotuning 为什么带来数值波动？**
不同 schedule 的归约顺序/累加精度不同（如 BLOCK_K 决定累加分块）→
浮点不可结合 → 不同运行选不同 kernel 就有不同舍入。实测：task29
随机选择 4/5 gate FAIL；§10.110 pointwise XBLOCK 256x16 vs 32x32
的 reduction 顺序差异是另一个直接证据。

**Q9 pin table 如何保证确定性？**
回放模式下算法选择完全由表决定（无实时 benchmark）→ 每次编译产出
逐字节相同的 kernel 序列。验证：双安装位哈希一致 + 金标准哈希链
跨作业跨板卡复现 5 次。

**Q10 CUDA Graph 在这里解决什么？**
denoise 每步 ~100 个 GEMM + 大量 elementwise，单步 GPU 时间 ~0.8ms，
CPU launch 开销占比显著。per-unit 捕获 + 10 次 replay 把 launch
开销压到接近零；static_cache 改造是捕获可行的前提。

**Q11 正确性如何验证？**
never-relaxed 门控（6 固定观测，误差预算 max(0.03, envelope+0.005)）
+ 输出 shape/有限性检查 + 位哈希确定性 + RobustSpec 采纳协议。
所有优化（包括负结果）都在同一协议下判定。

---

## 第三部分：20 个预设问答

**Q1. 这不就是 torch.compile 套壳吗？**
不是。torch.compile 是 Dynamo 自动切图 + Inductor 自动 lowering；
FlowSpec 在其上加了：语义化区域划分（vision 整塔捕获被 index_put_
阻断，自动切分做不到）、use-def 图变换 pass、autotune 确定性钉扎
协议、never-relaxed 数值门控、CompilePlan 策略层。实测差异：官方
torch.compile 各 mode 在 B=2 全部撞误差预算，FlowSpec 冻结栈通过
门控且有 ~1.9ms pin 层增益（B=2 两层）。

**Q2. 为什么不用 Triton 手写所有 kernel？**
实测（Phase V，1356 配置扫描 + kernel_patch 判定）：手写 Triton
GEMM 只在少数形状赢 cuBLAS/Inductor 模板，且维护成本高。策略是
"模板池 + 钉扎"为主、选择性 patch 为辅——工程上正确的取舍。

**Q3. AI 会不会生成非法计划？**
会尝试，但被两层拦截：parse_plan 按臂作用域忽略越权键；
CompilePlan.validate() 硬约束（pin ⇒ max-autotune、kv_clone=False ⇒
mark_step_begin）；决策时刻还有 table_compatibility 检查。§5 实测
AI one-shot 零非法。

**Q4. 955 个候选是怎么来的？**
TorchInductor 在 max-autotune + EXHAUSTIVE 搜索空间配置下对每个
GEMM 形状枚举的模板组合（BLOCK_M/N/K × num_warps × stages ×
ACC_TYPE 等，含 ATen/cuBLAS/cutlass/Triton 模板）。日志实测每形状
benchmark ~26 秒。

**Q5. 门控为什么定 0.03？**
不是拍的：envelope 是 workload 基线实测（task25c/25m 的 A0_base），
预算 = max(0.03, envelope+0.005)——在基线噪声之上留余量，且
**从不放宽**。B=2 曾有一个 8e-6 的薄裕度案例（t30b2 prefill），
我们因此拒绝采纳该层——门控真的会咬人。

**Q6. 位哈希比对为什么比误差比较更强？**
误差比较允许舍入漂移；位哈希要求逐 bit 相同，证明"选择完全
确定性"而非"数值近似相同"。金标准链 5 次跨作业复现是最强证据。

**Q7. 性能数据可信吗？怎么对冲测量噪声？**
配对交替测量（cur vs new 交替多轮取中位数）、CUDA event 计时、
≥10 warmup、50–100 稳态迭代。实测教训（§10.96）：sub-ms 差异受
执行状态支配（双峰慢态在两块板卡都出现过），≥1ms 差异方向稳健。
所有报告区分实测与派生值（三层栈 −3.1ms 明确标"派生"）。

**Q8. 为什么 B=2 没有 prefill 层？**
配方已验证（task32/33/34b 全链路），但 B=2 的 t30b2 门控裕度只剩
8e-6，再加一层数值变换会威胁预算。按"门控永不放宽"原则记录为
future work，不作为结题必要条件。

**Q9. LICM 没带来 E2E 收益为什么还留着？**
两点：① 消除每步冗余投影（census 实测），为 CUDA Graph 静态化
扫清障碍；② 诚实记录（注册表 liho_no_e2e_win 条目）。编译器报告
里"正确但 E2E 中性"的优化是合法结论，不是失败。

**Q10. region.py 的 auto_select 是什么？**
一个成本模型选择器：对候选区域配置做 cold-compile + capture +
latency + memory 实测打分，在正确性门控内选最优。这是"编译器
autotuning"的区域内版本（与 kernel 级 autotune 正交）。

**Q11. static_cache 会不会改变模型语义？**
不改变可观察语义：DynamicCache 的语义是"past + 当前增量"，
改造后用不可变前缀 + 显式张量表达同一语义。门控 6 观测数值
验证兜底。这属于 AGENTS.md 允许的 adapter 层（不改 vendored 模型）。

**Q12. CUDA Graph 捕获失败怎么办？**
plan 有降级轴（cudagraph on/off、granularity per-unit/grouped/
full-loop、kv_clone）。static_cache + 所有权 clone 协议是让我们
在 denoise/vision 区域都捕获成功的关键；prefill 用 reduce-overhead/
max-autotune 的 cudagraph mode 委托 Inductor 处理。

**Q13. 为什么选 SmolVLA 而不是大模型？**
迭代 flow-matching 循环提供了清晰的循环结构（教学价值：LICM/
循环变换有真实抓手），且 B=1/B=2 两档 batch 能展示 workload
敏感性（B=2 连官方 torch.compile 都撞门控）。500M 骨干在单卡
5090 上迭代快，实验可复现。

**Q14. 冷启动编译成本如何？**
实测报告区分：cold-start compile time（max-autotune 安装数分钟级）、
warmup、稳态。钉扎表把"编译产物选择"固化，重放编译可缓存。
pin 表本身零搜索成本——这正是"AI/表 vs 在线搜索 1200–1650s"的
对比维度。

**Q15. 门控 FAIL 之后怎么定位是哪个 kernel 的锅？**
归因 ladder：按槽位强制 ATen 回退二分，按最差观测排序，全 ATen
rungs 兜底。29550 案例证明 one-shot 猜不可靠、ladder 才收敛。

**Q16. 多相机 vision 批处理为什么有效？**
B=1 下每个相机单独过一次 vision 体 = 多次小 kernel 序列；stack
成一次批处理调用后单 kernel 序列填 SM 更满、launch 次数减半。
实测进交付栈（vision_batch_cameras=true）。

**Q17. bf16 QK 为什么安全？**
Task-23 census 定位 fp32 sgemm 热点在 QK^T 的上转（160/176）；
bf16 QK 消除该上转，数值影响在门控预算内实测通过（B=1/B=2 冻结
栈都含此轴且 gate PASS）。风险边界：只在 attention 内部，不动
残差流精度（fp32_precision=high 保留）。

**Q18. 这套东西迁移到别的模型难吗？**
分层看：前端捕获 + use-def 分析 + 门控协议是 SmolVLA 专用度较低
的部分；区域划分（prefill/vision/denoise）是 flow-matching VLA 的
结构，对其他 VLA 类似，对其他模型需重做 Phase 2/3 剖析。CompilePlan
schema 与钉扎协议本身模型无关。

**Q19. 与相关工作的区别？**
相对 torch.compile/Inductor：多了区域语义化、确定性 pin 协议、
数值门控采纳、AI 策略层。相对 AutoTASO/Ansor 类搜索：我们不搜索
kernel 空间本身，而是在"策略空间"（plan 轴）上做一次决策，用
表固化 kernel 选择——搜索成本从 GPU 小时降到零（AI one-shot）。

**Q20. 项目的局限与 future work？**
诚实清单：① B=2 prefill 层未采纳（8e-6 裕度）；② build_table 的
pointwise 覆盖问题 → pointwise freeze 选项；③ CSE/cast-elim 无
实测收益（正确但中性）；④ 手写 Triton 仅选择性 patch；⑤ 门控是
数值近似等价而非形式化验证。每条都有代码/数据位置。

---

## 答辩演示动线（建议 10 分钟）

1. **1 分钟**：问题——SmolVLA 迭代 denoise 循环 = 每请求 10 步 ×
   ~100 GEMM，eager 153ms；官方 torch.compile 在 B=2 撞数值门控。
2. **2 分钟**：架构图（compiler_architecture.md §1 流水线图）+
   "为什么是编译器"（11 问 Q1）。
3. **3 分钟**：三个核心贡献各 1 分钟——多层区域编译（三区域表）、
   确定性 autotuning（pin 协议 + 位哈希链 5 复现 + §10.110 诚实坑）、
   AI one-shot 策略（§5 v3：零搜索预算达 oracle）。
4. **2 分钟**：正确性体系（门控 + 8e-6 拒绝采纳案例——证明门控
   真的在咬人）。
5. **2 分钟**：结果表（B=1 ~9.3×、B=2 数字）+ future work 诚实清单。