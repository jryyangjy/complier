# Phase VI 总结 — FlowSpec：AI-assisted Multi-Level Specialized Compiler

> 状态：**系统冻结于 git tag `phase6-frozen`**（commit ec232f6，Task 8 完成态）。
> 本文是 Phase VI 的交付总结；逐任务实验日志见 `docs/progress.md` §10.1-§10.16，
> 原始结果文件在 `results/`（git 强制追踪）与 `$FLOWSPEC_ARTIFACTS/`（IR/内核证据）。
> 所有数字均为真实测量（paired 协议，RTX 5090，B=1/s10 除非注明 B=2/s10）。

---

## 0. TL;DR

Phase VI 把 FlowSpec 从"编译配置调参"推进到**真正有效的多级编译优化 + 可复现的
AI 编译搜索**：

1. **三个真实的 E2E 性能赢**（全部 paired 协议、噪声对验证）：
   - Task 4b：prefill CUDA-graph + CG 外 KV clone = **−1.44ms（−4.9%）**；
   - Task 6：细粒度 vision 区域（ViT body 单独编译 + cg_consolidated）= **−3.73ms**；
   - Task 7：+ LICM 组合（licm_vis）= **−3.0 ~ −3.65ms**（两 job 一致），为全场最优臂。
2. **统一基准**（Task 9）：冻结系统 vs eager / 通用 torch.compile / FlowSpec 消融阶梯，
   单 job paired（§3）。
3. **AI 编译搜索实验**（Task 8）：leak-free 协议下，**AI feedback 臂在全部预算
   （1/4/8/16 次评估）最优或持平**，第 3 次评估即找到 oracle 最优候选；排序漂移与
   测量噪声首次定量。
4. **完整证据链**：TTIR/TTGIR/PTX（Triton 内核）、LICM FX IR（16 hoist 链）、
   index_put pass 前后 IR（bit-identical 验证）、边界所有权运行时账目（clone 开销
   0.627%）。
5. **高质量负结果**：full-loop CG、无 clone 的 prefill CG、scope=full 整区捕获、
   Triton 内核 lever、hoist（P2 轴）——全部以 paired 数据 + 机制归因关闭。

---

## 1. 冻结系统（phase6-frozen）

**最优配置 = Task 4b 基线 + LICM + vision=cg_consolidated**（Task 7 `licm_vis` 臂）：

| 层 | 配置 | 来源 |
|---|---|---|
| 图编译 | denoise_step per-unit CUDA graph（每步一图）+ static_cache | Task 1.5/3 |
| prefill | scope=prefill，mode=reduce-overhead（CG），**KV 在 CG 外 eager clone** | Task 4/4b |
| vision | ViT body（encoder/post_ln/connector）单独融合编译 + cg_consolidated；embeddings（index_put_/mask 预处理）留 eager | Task 6 |
| LICM | per_request_licm：16 条跨层 k/v 投影链外提到 per-request eager preheader，32 个 prefix 提升为显式输入 | Task 1.5/7 |
| 内核 | kernel_tier=default（cuBLAS）——**AI 数据驱动拒绝 Triton lever** | Task 2/5/6 |
| 边界所有权 | OwnershipRegistry 显式记录跨区张量/策略/字节/生命周期 | Task 7 |

job 内 paired 绝对水平（Task 7，B=1/s10，29202）：base ~26.5-27.9ms，
licm_vis ~23.4-24.0ms。**注意跨 job 绝对值不可比**（~20% 节点争用），可比的是
job 内 paired diff。

---

## 2. 最优基线演进（B=1/s10）

```
eager ~150-160ms
  → Phase II static_cache + torch.compile      30.22ms   (-81%)
  → Task 1.5 compiled_unopt (denoise per-unit CG)  28.4ms
  → Task 4b  + prefill CG + KV clone            28.0ms   (paired −1.438, −4.9%)
  → Task 6   + vision=cg_consolidated           paired −3.73ms (vs Task 4b base)
  → Task 7   + LICM (licm_vis)                  paired −3.0~−3.65ms (vs Task 4b base)
```

（演进各步的 paired 参照基线不同，不可直接相减；单 job 统一阶梯见 §3。）

---

## 3. 统一基准与消融阶梯（Task 9，job 29310，tag t9uni）

**协议**：单 job、单 policy、单批（B=1/s10）、5 轮旋转臂序 paired；8 臂；
正确性门 max_abs < 0.03（全臂通过，≤0.0248）。

**逐轮 p50（ms）**：

| 臂 | r0 | r1 | r2 | r3 | r4 | 中位 |
|---|---|---|---|---|---|---|
| eager | 150.2 | 156.2 | 157.3 | 156.8 | 157.8 | **156.8** |
| tc_default（通用 torch.compile） | 41.1 | 40.9 | 40.8 | 41.2 | 40.1 | **40.9** |
| tc_ro（通用 reduce-overhead） | ERR | ERR | ERR | ERR | ERR | **不可行** |
| fs_unopt（Task 1.5 compiled_unopt） | 28.5 | ERR | ERR | 29.7 | ERR | 29.1 |
| fs_base（Task 4b：prefill CG+clone） | 27.2 | 27.0 | 27.1 | 27.0 | ERR | **27.1** |
| fs_base_dup（噪声对） | 26.9 | 27.2 | 27.3 | 27.2 | 27.0 | 27.2 |
| fs_licm（+LICM） | 26.0 | 26.3 | 26.2 | 26.2 | 26.9 | **26.2** |
| **fs_ai（冻结最优：+LICM+vision）** | 23.6 | 23.8 | 23.6 | 23.6 | 24.6 | **23.6** |

**消融阶梯（同轮 paired 中位，job 29310）**：

| 阶梯 | Δ (ms) |
|---|---|
| 区域编译基线：fs_unopt − eager | **−124.45** |
| prefill CG + KV clone：fs_base − fs_unopt | **−1.98** |
| LICM：fs_licm − fs_base | **−0.87** |
| vision cg_consolidated：fs_ai − fs_licm | **−2.56** |
| **专业化总增益：fs_ai − fs_base** | **−3.51** |
| 通用编译：tc_default − eager | −115.60 |
| **专业化 vs 通用：fs_ai − tc_default** | **−17.21（−42%）** |
| 噪声底：fs_base_dup − fs_base | +0.19 |

**结论**：
1. **冻结系统 fs_ai = 23.6ms**：vs eager 156.8ms（**−85%**）、vs 通用
   torch.compile default 40.9ms（**−42%**）、vs 非 AI FlowSpec（Task 4b）27.1ms
   （**−3.5ms / −13%**）。消融阶梯与 Task 4b/6/7 的独立 paired 测量一致
   （−1.98 vs −1.44 量级、−0.87 vs −0.5~−1.4、−2.56 vs −2.1~−2.2、−3.51 vs
   −3.0~−3.65）——跨 job 复现。
2. **通用 torch.compile reduce-overhead（整函数）不可行**（5/5 轮
   `beginAllocateToPool: already recording to mempool_id`）——与 Task 4 同类的
   跨区张量/CG 状态冲突在通用编译器上同样无解；FlowSpec 的区域划分 + CG 外
   clone 是可行路径而非可选优化。
3. **harness 交互披露**：tc_ro 失败的 cudagraph capture 会污染紧随其后臂的
   mempool 状态（fs_unopt r1/r2/r4、fs_base r4 因此 ERR；r0/r3 正常）——
   错误均如实记录；fs_unopt/fs_base 的有效轮次（r0/r3、r0-r3）数据完整。
4. 边界所有权在冻结系统上复验：fs_ai KV 边界 clone_outside_capture
   （37 copies，4,935,680 B/请求），vision 边界 policy=none copies=0。

---

## 4. 逐任务结果（§10.1-§10.15 精要）

- **Task 0/1（§10.1-10.5）**：执行指纹 + 回滚（同 plan 单测散布标定）；
  per_request_licm 实现（vs_compiled 逐位恒等 0.0）；compiled_unopt 28.4ms 当时最快。
  教训（后由 Task 3 paired 协议修正）：顺序臂结论被 ~1-3ms 漂移夸大。
- **Task 2（§10.6-10.8）**：KernelSchedule 真实执行 + TTIR/TTGIR/PTX 证据链；
  Triton 内核 lever **净负 +2.0-2.5ms**（12/12 paired 全正，噪声底 0.117ms），
  机制 = 72 次 Triton launch 的 CPU dispatch。AI one-shot 决策 24/24 采纳
  patch source=schedule_ops（决策透明可审计）。
- **Task 3（§10.9）**：**full-loop CG 证伪**（+1.243ms，5/5 全正）；LICM×full-loop
  硬失败（cudagraph_trees 跨区张量安全拦截，无静默错误）；LICM×per-unit 修正为
  −0.680ms（顺序臂的"慢 3.4ms"是漂移假象）。
- **Task 4（§10.10）**：prefill CG **15/15 硬失败**——CG 输出 KV 成静态缓冲后流入
  denoise CG 区，触发 cudagraph_trees "output overwritten" 检查。关键教训：
  "不可行"要再追问"修复是否在自有代码内"。
- **Task 4b（§10.11）**：CG 外 eager clone KV → **Phase VI 首个真实赢 −1.438ms
  （−4.9%）**，噪声对 −1.414 确认；数值逐位透明（vs_eager 五臂一致 0.023503）。
- **Task 5（§10.12）**：scope=full（整 embed_prefix 捕获）15/15 失败——Inductor
  生成码 `aten.index_put_` 不兼容流捕获。但用户指出未证明 ViT 内部纯张量区不能
  独立编译 → Task 6。
- **Task 6（§10.13）**：**细粒度 vision 区域划分取胜**——vis_cgc −3.73ms（~60×
  噪声底）。机制分解：Inductor 融合 −1.18ms GPU（kernel_gpu_ms 20.42→19.24）+
  CG 捕获 −2.77ms E2E。内核 lever 终局关闭（vis_cgc_ai − vis_cgc = +0.17ms 全轮
  同号：Triton launch 即使被捕获进图仍输 GPU 时间）。functionalize_index_put pass
  修复（where.self 参数序 + inserting_before 图序 + broadcast 合法性），真实权重
  bf16 bit-identical（index_put_ 1→0），为未来整区捕获储备能力。
- **Task 7（§10.14）**：LICM 复验取胜（−0.5~−1.4ms，跨 job 中位均负）；
  **licm_vis = 全场最优臂**（−3.0~−3.65ms）；边界所有权显式化（所有臂×轮完整
  记录）；clone 开销 microbench **0.168ms/请求 = 基线的 0.627%**（32×D2D，
  4.71MiB/请求，有效带宽 29.4GB/s，小张量 launch-bound）——成本-收益账目闭合。
- **Task 8（§10.15）**：见 §5。
- **Task 9**：见 §3 + 本文。

---

## 5. AI 编译搜索实验（Task 8 重点）

**问题**：旧 p3_search.py 把 grid_best 写进 AI 反馈（泄漏）——AI "搜索"实为
抄答案。重写为 leak-free：FORBIDDEN_KEYS + 递归审计；校准（B=1/s10）仅作
TRANSFER PRIOR；ORACLE 评估者专用；反馈只含 AI 自己评估过的目标候选；
**AI 轮次创作由全新子代理完成（只读 prompt 文件，结构性隔离 oracle 接触）**。

**设置**：目标 B=2/s10（未知空间），P2 24 候选（graph×region×kernel），
预算 1/4/8/16 同轨迹 readoff；5 臂 + oracle。

**Oracle**：最优 = no_hoist__prefill_perunit__default **36.414ms**（3-rep 中位）。
**排序漂移实锤**：校准最优 full_perunit__triton（B=1 30.46ms）在 B=2 仅第 4
（38.056）；目标 top-4 跨度 1.6ms（扁平）。区域结构迁移（hoist 惩罚 57-65ms、
eager_all 灾难 164-203ms 均复现），内核效应不迁移（fullloop 家族翻转）。

**搜索效率曲线（gap_to_oracle_ms，readoff best-so-far − oracle 中位）**：

| 臂 | B1 | B4 | B8 | B16 | 搜索墙钟 |
|---|---|---|---|---|---|
| random (seed 0) | +32.09 | +1.44 | +1.44 | +0.001 | 204s |
| profile_guided | +1.35 | +0.36 | +0.36 | +0.36 | 225s |
| coordinate | +128.4 | −0.12 | −0.12 | −0.12 | 82s |
| AI one-shot（纯先验 plan） | +0.82 | — | — | — | 11s |
| **AI feedback（2 轮 16 评估）** | **−0.02** | **−1.02** | **−1.02** | **−1.02** | ~95s |

**结论**：
1. AI feedback **全预算最优/持平**，第 3 次评估找到 oracle 候选（35.39ms）。
   负 gap 在跨 job 噪声带（~1ms）内——应读作"不劣于 oracle"。
2. coordinate 非 AI 臂中最高效（3 评估收敛）但 B1 灾难（首轴从 eager_all 扫起）
   且无联合移动；profile_guided 最稳健但受先验 top-1 漂移限制（天花板 +0.36）；
   random 依赖种子（B16 +0.001 是 eval#10 抽中 oracle 候选的运气）。
3. **AI one-shot = "信任校准最优"的代价**：+0.82ms（~2.2%）——纯先验单次决策在
   漂移空间里系统性偏 1-2%，目标反馈迭代把这部分赚回并反超。
4. **噪声首次定量**：同候选重测 +0.65/+0.94ms；跨 job 散布 ~1ms；job 内 paired
   仍是金标准。hoist 剪枝在目标上验证（4 探针 57-62ms）。

---

## 6. 内核与 IR 证据链

| 证据 | 位置 | 内容 |
|---|---|---|
| TTIR/TTGIR/PTX | `$FLOWSPEC_ARTIFACTS/task2_kernels/vision_mlp_{up,down}/kernel.{ttir,ttgir,ptx}` + schedule.json | Triton GEMM 完整 lowering 链；tile 与 schedule 匹配验证（_verify_evidence） |
| LICM FX IR | `$FLOWSPEC_ARTIFACTS/fx_ir/task1/denoise_step_{before,after_hoist}.py` + licm_meta_hoist.json | 16 hoist 链外提、32 prefix 显式输入、legality=True、0 rejected |
| index_put pass IR | `$FLOWSPEC_ARTIFACTS/task6/index_put_{before,after}.py` + 两份 report JSON | x[bool_mask]=y[bool_mask] → where(m,y,x)；真实模块 bit-identical |
| denoise 图 | `$FLOWSPEC_ARTIFACTS/fx_ir/denoise_step_graph.py` + ops.csv | Task 1.5 图导出 |
| 内核 GPU 时间 | Task 6 traces（results/task6_vision_t6exp.json） | kernel_gpu_ms 20.42→19.24（融合机制） |

**Triton lever 关闭的完整论证**：Task 2（E2E +2.0-2.5ms，机制=launch dispatch）→
Task 5（整区捕获被 index_put_ 堵，无法在 CG 下直接测）→ Task 6（vision CG 下
vis_cgc_ai − vis_cgc = +0.17ms 全轮同号：**即使 dispatch 被捕获消除，Triton GEMM
的 GPU 时间仍高于 cuBLAS**）。内核决策 = cuBLAS（kernel_tier=default），AI 数据
驱动拒绝 Triton。

---

## 7. 边界所有权抽象（Task 7）

Task 4b 的 KV clone 原本是隐式 compile-mode 门控。Task 7 将其抽象为显式
OwnershipRegistry（ai_compiler/ownership.py）：每个跨区边界张量记录
**身份/生产消费区/策略（none | clone_outside_capture | mark_step_begin）/理由/
运行时 copies/bytes/shape_dtype**。实测：

- KV 边界（prefill CG → denoise CG）：policy=clone_outside_capture，
  32 tensors × (1,5,241,64) bf16 = **4.71MiB/请求**，microbench 成本
  **0.168ms/请求（0.627%）**——相对其使能的 −1.4ms CG 收益，成本可忽略；
- vision 融合区边界：policy=none，copies=0（单融合区无跨区 CG 输出链，
  输出仅被 eager assembly 消费）——**融合区域天然落在零成本档**。

---

## 8. 方法论（协议贡献）

1. **paired 协议**：轮内旋转臂序 + 行为 identical 噪声对（base_dup）+ 仅 job 内
   paired diff 可比（跨 job 绝对值有 ~20% 节点争用）。Task 3 之前所有顺序臂结论
   （含"LICM 慢 3.4ms"“kernel 回退 4.4-6.8ms"）都被漂移夸大/修正。
2. **噪声标定**：噪声对散布 0.013-0.116ms（job 内）；同候选重测 +0.65-0.94ms
   （跨 job）；任何 <0.5ms 的跨 job 结论不可信。
3. **leak-free AI 搜索**：禁运键 + 递归审计 + 先验/目标反馈分离 + oracle
   评估者专用 + 子代理创作隔离。
4. **证据链文化**：每个内核决策落 TTIR/TTGIR/PTX；每个图变换落前后 IR；
   每个失败落具体异常与机制归因（cudagraph_trees 安全检查、流捕获失效）。
5. **正确性门**：max_abs < 0.03 公开门（与 P2/Task 1.5 一致）；stale/reuse 审计
   （请求 2-4 零重编）。

---

## 9. 负结果及其价值

| 负结果 | 数据 | 价值 |
|---|---|---|
| full-loop CG | +1.243ms 5/5 全正 | per-unit（每步一图）确认为正确粒度 |
| 无 clone 的 prefill CG | 15/15 硬失败 | 发现跨区张量生命周期问题 → Task 4b 修复 = 最大单点赢 |
| scope=full 整区捕获 | index_put_ 流捕获失效 15/15 | 催生 Task 6 细粒度划分 + index_put pass（能力储备） |
| Triton 内核 lever | +0.17 ~ +2.5ms（三实验闭环） | 内核决策锁定 cuBLAS；GPU-time > dispatch 的论证 |
| hoist（P2 轴） | 校准 −19~−98ms；B=2 探针 57-62ms | launch-bound 模型上循环外提有害的跨 workload 规律 |
| LICM×full-loop | cudagraph_trees 硬拦截 | 组合优化需静态缓冲 preheader 设计（未测） |

---

## 10. 未来工作

1. **mark_step_begin 策略**：边界所有权三档中唯一未实现的备选（cudagraph_trees
   错误文本建议）；可对比 clone_outside_capture 的 per-call 开销。
2. **LICM×full-loop 静态缓冲 preheader**：Task 3 拦截的组合优化设计。
3. **whole-embed_prefix 捕获**：index_put pass 已清除 blocker，可重试 Task 5 路径
   （与 Task 6 融合区对比）。
4. **M-scaling 交叉点**：Task 2 转正假设 (b)——更大 batch 下 Triton/内核决策
   是否翻转（B=2 上 prefill_perunit 内核效应已现漂移）。
5. **AI 搜索扩展**：更大空间（region 组合 × kernel × pass）、多 workload 迁移
   （B=1/s5、B=1/s20、B=2/s5）、feedback 轮次预算曲线（当前仅 16）。
6. **denoise 侧区域优化**：~24ms E2E vs GPU ~19-20ms 的剩余非内核开销剖析。

---

*生成：2026-12-08，Qwen Code（Phase VI Task 9 交付）。冻结点 phase6-frozen = ec232f6。*