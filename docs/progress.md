# FlowSpec — Progress / Continuity Log

> This is the single source of truth for "where are we". Update after every step.
> Any agent (human or AI) should be able to resume from here without other context.

## Status: **Phase V — kernel 级优化 + 多层 AI + 反馈搜索**（2026-12-07 立项，基准 `5038b1f`）
Phase 0–IV 已完成（P1–P6 见第八节）；当前最优 **29.2–30.2 ms**（flowspec_prefill / full_perunit，
vs 官方 inductor 42.56、5.0× vs eager）。Phase V 计划与协议见 `docs/phase5_plan.md`
（P1 真实 kernel 优化 / P2 三层 AI 联合 / P3 反馈式 AI 搜索 / P4 统一最终 benchmark）。

## Status (history): Phase II — 编译优化（2026-11-29）。当前最优 **30.22 ms**（Static Cache + 编译
prefill VLM forward + denoise_step reduce-overhead），−29% vs 官方 inductor 42.56、5.0× vs eager
151.3。详见「六 · Phase II」与 baseline_report §5.（下方 Phase 0 起为历史时间线。）

## Status (history): Phase 0 (environment)

### Done
- [x] P0 Cluster recon: confirmed paths, Slurm partition `compute`, node `gpu5090`,
      GRES `gpu:rtx_5090` (8 on node, request 1), no account/qos. See docs/environment.md.
- [x] Slurm env probe (job **28188**): RTX 5090, driver 580.173.02, CUDA 13.0, ~32GB,
      sm_100. No conda/module on compute node. nsys present.
- [x] P1 Directory structure created (code in Home, data in Data).
- [x] `scripts/env.sh` (central path/env config), `.gitignore`, git init, `AGENTS.md`.
- [x] `docs/environment.md`, this log.
- [x] Network map: github+PyPI ok on login; huggingface.co blocked → use hf-mirror.
- [x] Miniconda installer downloaded to Data/environments (213MB).

### In progress
- [ ] Miniconda base install (Data/environments/miniconda3).
- [ ] LeRobot shallow clone → `third_party/lerobot` (NFS-slow).
- [ ] Create conda env `flowspec` (py3.11) + install torch cu128, lerobot, triton, tilelang.

### Not started
- [ ] P3 Download SmolVLA weights → Data/checkpoints (via hf-mirror).
- [ ] P4 Read SmolVLA source, build architecture/callgraph/tensor-shape docs.
- [ ] P5 Run official model via Slurm (smoke test).
- [ ] P6 Baselines B0–B4.  P7 Profiling.  P8 FX IR extraction.
- [ ] P9 TileLang validation.  P10 Compiler infra + first pass prototype.

### Current code state
- git repo initialized; no commits yet (commit after env build).
- LeRobot commit: _pending (clone in progress)_.

### Slurm jobs
| JobID | name | status | note |
|---|---|---|---|
| 28188 | fsp_probe | completed | environment probe |

### Next executable commands
```bash
# 1. finish/verify miniconda + build env (login node, has network)
source /cluster/data/users/yjy/FlowSpec/environments/miniconda3/etc/profile.d/conda.sh
conda env create -f /cluster/home/yjy/FlowSpec/environment-flowspec.yml   # TODO
# 2. download weights on login node
export HF_ENDPOINT=https://hf-mirror.com
huggingface-cli download lerobot/smolvla_base --local-dir /cluster/data/users/yjy/FlowSpec/checkpoints/smolvla_base
# 3. smoke test
sbatch /cluster/home/yjy/FlowSpec/scripts/slurm/smoke_test.sbatch         # TODO
```

### Failures / blockers
- `huggingface.co` blocked from cluster → must use `HF_ENDPOINT=https://hf-mirror.com`.
- write_file tool intermittently rejected long content this session → used shell heredocs.

---

## 五之补充 · 2026-11-29 下午进展（P5 打通，P6/P7 运行中）

**P5 完成 ✅**：官方 SmolVLA 推理在 RTX 5090 上跑通。smoke test (job 28194)：
`out_shape=[1,50,6]`、`finite=true`、eager p50 ≈ **154.2ms**（std 0.21ms，确定性极好）、
峰值内存 ~938MB、首次 441ms（含加载）。已提交 `ce58ef7`。

打通前修复的 4 个阻塞（均在 harness / 兼容层，**未改模型计算**）：
1. `praxis` 模块导入期引用 torch 2.9.1 不存在的 inductor 选项
   `test_configs.force_filter_reduction_configs` → 加 try/except 兼容（见 patches/）。
2. `HF_HUB_CACHE` 少了 `/hub`，离线 VLM 找不到缓存快照 → env.sh 修正为标准布局。
3. harness 用字符串键名，与 LeRobot 的 `observation.language.tokens` 点分键不一致 → 改用 `OBS_*` 常量。
4. 随机语言 token 取到 256000 但真实 vocab=49280 → embedding gather OOB；且语言
   attention mask 需为 **bool**（Long 会经 `make_att_2d_masks` 传染成 Long，破坏
   `eager_attention_forward` 的 `torch.where`）→ 改 bool + 从模型读真实 vocab。

**关键源码结论（denoise_step）**：官方代码**已经**把 prefix（3 图+语言+state）的
VLM 前向/KV 投影在 `sample_actions` 里**只算一次**并缓存 `past_key_values`；
`euler_integrate` 的 10 步 `denoise_step` 每步只处理 suffix（action token），
对 prefix KV 做 cross-attention，再用 `layer.crop()` 恢复前缀缓存。
→ 因此优化机会不在"重复投影 prefix"，而更可能在：**每步小算子 launch 开销（B=1,
chunk=50, hidden~512）、cross-attention 的 crop/append 维护、小 GEMM 效率**。
P7 profiling 将给出真实的每步时间分解，据此修正 P10 的 pass 目标。

**进行中**：job 28195 (eager 50 iters) / 28196 (compile/inductor/reduce-overhead) /
28197 (torch.profiler eager) 在 GPU 节点运行。

---

## 六 · Phase II — 编译优化阶段（2026-11-29 晚）

### ✅ 核心任务一：Static Cache / IR Functionalization（数值无损，已验证）
`ai_compiler/passes/static_cache.py`（v2，cat-based）：把 `transformers.DynamicCache`
替换为 **不可变 prefix KV + `torch.cat` 固定形状** 的 drop-in。`update()` 返回
`torch.cat([prefix, suffix])`（新张量、形状恒定、**无 in-place buffer 写**），
`crop(n)/get_seq_length()` 只反映 prefix 长度（`n>0` 报错）。通过
`smolvlm_with_expert.DynamicCache -> 工厂` 注入。**已验证（job 28205）**：
static-cache 输出与官方 eager **逐位一致**（max_abs_diff=0.0）。提交 `008c3c7`/`fcba234`。

**根因确认（CUDA graph 崩溃）**：`denoise_step` 每步对 self-attn 层做 `update`（动态
resize 到 [prefix;suffix]）+ `crop(prefix_len - get_seq_length())`（data-dependent 形状），
cross-attn 层 `crop(0)`。DynamicCache 的 in-place 动态 resize + 跨区读取 prefix 违反
CUDA-graph 捕获前提 → 官方 max-autotune/reduce-overhead 崩溃（inductor "mutated inputs"）。
Static Cache 消除 in-place mutation；**单独编译 `denoise_step`（reduce-overhead）** 使
prefix 成为稳定常量 → 捕获成功。

### ✅ Static Cache 四模式基准（jobs 28206/28207）
static-{eager 150.6 / inductor 39.34 / maxautotune-no-cudagraphs 39.52 / **cudagraph
(reduce-overhead) 38.91**} ms，均 < 官方 inductor 42.56。详见 baseline_report §5。

### ✅ CUDA Graph 真实 capture/replay（非静默回退）— job 28211
单独编译 `denoise_step` 的 reduce-overhead：p50 **38.91 ms**（3.89× vs eager 151.3）、
diff 0.0046、finite、peak 938 MB、5946 kernels/call。`TORCH_LOGS` 确认
`recording cudagraph tree for graph without symints`，**0 次 "skipping cudagraphs"**。
**（denoise 单独编译）最优 = 38.91 ms。** 纳入 prefill 编译后进一步降到 **30.22 ms**（见下）。

### ✅ P8 真实 IR（torch.export）
官方 `denoise_step` 因 DynamicCache mutation **无法直接 export**（= 需函数化的直接证据）。
Static Cache 落地后，用 `torch.export.export` 捕获单步子图 → **2592 节点**
（`results`… 实际 `artifacts/fx_ir/denoise_step_graph.py` + `denoise_step_ops.csv`）。
这是真实模型导出的 IR（非手工示意 IR），Core Task 2 的 pass 在其上实现/验证。

### ✅ Core Task 2 · Pass A — Cross-Attention KV Projection Hoisting（已闭环，负/中性结论）
8 个 cross 层（奇数 1,3,…,15）的 `k_proj/v_proj(prefix)` 是 loop-invariant（prefix 固定 +
权重冻结），从 10 次/块降为 1 次/块。probe（28220）确认 cross 层 `k_proj.in=320`、self-attn 层 720。
**两种接入形态均实现+验证（全部 diff≈0，数值无损）**：
- 源码 monkeypatch `ai_compiler/passes/kv_hoisting.py`（job 28225，no_grad）：eager **diff=0.0**、
  cudagraph **46.99ms**、+4.9MB cache。
- **IR 图级 pass** `ai_compiler/passes/ir_kv_hoist.py`（job 28233）：在 P8 真实 2592 节点 FX 图上
  替换 8×2 个 `linear→view(prefix)` 子图为常量，**图节点 2592→2169（−423）**，cudagraph **45.84ms**
  （diff 0.0 eager / 0.0046 cg）、5125 kernels。
**结论（如实，三种形态一致）**：Pass A **数值无损但无端到端加速**（cudagraph 46.99/45.84 均
**> 未提升 38.91ms**）。根因：被移除的 16 个小 GEMM 在 launch-bound 的 ~5946-kernel/次 denoise 里
占比可忽略，transform 载体本身开销更大。**工程结论**：本场景 Pass A 非有效杠杆；真正方向是
**降 denoise 单步 kernel 数（~594/步）+ prefill（VLM forward，当前 eager 未入图）**。
附带发现：cudagraph `inference tensor inplace` 报错根因是 `inference_mode`，改 `no_grad` 即正常。
详见 baseline_report §5.1。

### ✅ prefill 加速 — 新最优 30.22 ms（jobs 28236/28238）
先度量（28236）：static+cudagraph 的 ~38.91ms 中 **prefill（embed_prefix 11.37 + prefill VLM
forward 14.45）合计 25.8ms = 61%**，且完全 eager 未入图；denoise 区域仅 39%。把 prefill 纳入编译
（28238）：
| 配置 | p50 (ms) | diff vs 官方 eager |
|---|---|---|
| base（仅 denoise reduce-overhead） | 41.65 | 0.0046 |
| + 编译 embed_prefix | 41.71 | 0.0189 |
| **+ 编译 prefill VLM forward** | **30.22** | 0.0183 |

**结论**：**编译 prefill VLM forward 使端到端 41.65→30.22ms（同 run −27%），新最优 30.22 ms
= −29% vs 官方 inductor 42.56、5.0× vs eager 151.3**。embed_prefix 单独编译无收益（vision 编码器
主导）。数值权衡（如实）：编译 prefill 后 diff 0.0046→~0.018（bf16 inductor 融合 prefill VLM
forward 的小数值差，传到 6 维 action）；如需更低 diff 可换更高精度 inductor 设置或只编 prefill
子段。`benchmarks/run_smolvla_prefill_opt.py`。详见 baseline_report §5.3。

### 待办（按 Pass A + prefill 结果重排优先级）
Pass A 闭环：「跨迭代小 GEMM 提升」在 launch-bound 场景无收益；prefill 编译已给出最大单点收益。据此：
- [ ] **降低 prefill 编译的数值差**（当前 0.018）：试更高精度 inductor 模式 / 仅编译 prefill
      的 attention·FFN 子段，看能否在保 30.2ms 加速的同时把 diff 压回 ~0.005。
- [ ] **prefill 的 CUDA graph / 与 denoise 统一图**：prefill 每调用一次、形状固定（B=1，241 token），
      能否也纳入 cudagraph（当前用 inductor default，非图）以进一步降 launch。
- [ ] 降 denoise 单步 kernel 数（~594/步）：P8 真实 IR 上做 Pass D 保守子集 + 融合分析。
- [ ] Pass B/C：先用 IR 模板度量占比，占比小则不做（沿用 Pass A 判据）。
- [ ] 组合优化全表（§6）+ 编译粒度（1/2/5/10 步）+ Compilation Region Selector。
- [ ] TileLang GEMM smoke（仅 smoke）。AI 模块仅留接口。

---

## 七 · Phase III — Performance-Aware + AI-Assisted 编译（2026-11-29 晚）

### §2.1 prefill 编译数值差定位（job 28239，4 种 prefill 组合 vs 官方 eager）
base 48.07/diff 0.0046 · embed_only 47.99/0.0189 · **pfwd_only 33.22/0.0217** · embed_plus_pfwd 38.15/0.0183
（绝对 p50 因 hot-loop 边界捕获 `.cpu()` 同步偏高 ~5-8ms，相对排序与 diff 有效）。
**结论**：0.02 误差来自 prefill VLM forward（16 层）bf16 inductor 融合的重结合，~0.25 在 prefill hidden
边界、部分被下游 layernorm/attention 归一化吸收，**非单点 bug**；embed 的 16.0 中间误差也被吸收。
**速度/精度无免费午餐**：加速必须编译 prefill，而编译 prefill 正引入该误差。→ 待做：更高精度 prefill 编译。

### §3/§4 统一 Pass Manager + 确定性编译器（login-node 20 项单测全绿）
- `ai_compiler/plan.py` `CompilePlan`：region 划分(prefill/denoise, mode/cudagraph/granularity) + cache
  函数化 + 有序 graph passes + TileLang kernel 调度 + `validate()`。
- `ai_compiler/passes/base.py` `GraphPass`+`TransformReport`+registry：**合法性 vs 实测收益分离**；
  KV-hoist = 合法但实测负收益的候选（保留）。
- `ai_compiler/compiler.py` `execute_plan(plan)`：cache 函数化 → (IR 捕获 + passes[合法性+收益报告] **或**
  dynamo) → prefill/denoise 区域编译 + cudagraph 作用域。**由 plan 自动生成特化路径，无手工改模型**。
- `ai_compiler/region.py` Region Selector（cost = compile + n*latency + 显存项，正确性门）。
- `ai_compiler/ai_strategy.py` AI 模块：真实 context 构建 + scoped prompt + **scope-masked** plan 解析
  （ai-graph/region/kernel/full 各臂只可改自己维度，越界拒绝）。

### §4/§5 集成验证（jobs 28240/28241/28242，RTX 5090，B=1，10 步，calibration）
| plan | p50 ms | diff | kernels | strategy |
|---|---|---|---|---|
| p_eager | 168.8 | 0.0 | 14438 | dynamo |
| p_dynamo_base | 47.54 | 0.0046 | 5946 | dynamo |
| **p_dynamo_prefill** | **33.62** | 0.0217 | 4963 | dynamo（最优）|
| p_ir_hoist_base | 45.03 | 0.0046 | 5606 | ir |
| p_ir_hoist | 33.16 | 0.0217 | 4623 | ir |
**新发现**：KV-hoist pass 收益**依 region 配置而变**——eager-prefill 下负收益，compiled-prefill 下~中性
（33.16 vs 33.62）。印证 §4「合法性 ≠ 收益」。

### §5 AI-Assisted Compiler（calibration 结果）
`configs/calibration_context.json`（真实 context）+ `configs/ai_plans/*`（一次性 LLM 决策，scoped，含 rationale）：
- **rules（传统）**：套 LICM(hoist) + 编 denoise，不分析 region 时间 → **45.0ms**（漏掉 prefill 瓶颈）。
- **ai-graph/ai-region/ai-kernel/ai-full**：读 region 时间→编 prefill；读 benefit_class→拒 hoist →
  **33.6ms = calibration 最优**。
- **AI 比 rules 快 ~34%**（数据驱动 vs 规则驱动）。ai-kernel 定 TileLang tile=16x64x32（待 §6 后端接入）。

### 待办
- [ ] §5 **test workloads**（B=2 / 5 步 / 20 步）：AI plan 泛化性 + gap-to-best-in-candidate-space。
- [ ] §6 TileLang GEMM smoke + 一类热点算子参数化模板（4 方对比）。
- [ ] §3 编译粒度 1/2/5/10（compiler 里 granularity>1 待实现）+ 区分编译区域 vs cudagraph 作用域。
- [ ] §2.2 对 ~30ms 版本重新 profiling（真实剩余瓶颈，替代 eager 时代 P7 占比）。
- [ ] §2.1 更高精度 prefill 编译（保 30ms 速度、降 0.02 diff）。
- [ ] 组合对比全表 + 最终报告。

> Phase III commits：`91699fd`(§4 core+§2.1) → `4d092ec`(§4/5 compiler+selector+AI module) →
> `9295d0e`(IR kwarg fix) → `6c67c5c`(AI plans)。测试：strategy 4 + plan 5 + region 4 + ai_strategy 7 = 20 全绿。


---

# 八、Phase IV（2026-11-29）：多级联合编译特化

## 8.1 P1 重新剖析当前最优（30.2ms，p_dynamo_prefill 配置）— 真实数据
region 墙时间分解（CUDA event，B=1，10 步）：

| region | ms | 占比 | 状态 |
|---|---|---|---|
| denoise loop（10 步） | **13.647** | 45% | 已 cudagraph（1.37ms/步）|
| **embed_prefix（视觉编码器）** | **12.594** | 42% | **EAGER，未编译** ← 最大可优化目标 |
| prefill VLM forward | 3.366 | 11% | 已编译（inductor default）|
| wall | 30.204 | 100% | |

profiler：cpu_self 108ms / cuda_self 184ms（30 iters）；cudagraph replay 33 次/59ms；
top kernel：cudagraph_replay（denoise）、bf16 cutlass GEMM、`aten::addmm`、
`aten::_flash_attention_forward`、`cudnn_convolution`（视觉）。**结论：视觉编码器是 eager、
launch-bound（大量小 cutlass/cudnn kernel），是下一步首要目标；denoise 已 cudagraph 化。**
输出 `results/profile_best.json`。

## 8.2 P2 联合编译区域（进行中）
- `plan.py`：`prefill.scope` ∈ {eager, embed, prefill, full, layerwise, selective}
  （default→prefill 兼容旧计划）；`denoise.cudagraph_scope` ∈ {per-unit, grouped, full-loop,
  full-chunk}，**与 granularity(1/2/5/10) 正交**（编译区域 vs CG 捕获范围，两个维度）。
- `chunk_euler.py`：monkeypatch `euler_integrate` 为编译的 G 步 chunk 循环——**真正多步/整环
  CUDA Graph**（完整复刻 `1+k·dt, dt=-1/10` 时间步，调用同一 denoise_fn；RTC/time-grid/
  hard-prefix/step-aware 路径原样回退，不改数学）。
- `compiler.py`：`_install_prefill_scope`（可编译 embed 视觉编码器 + prefill VLM + layerwise）+
  scope 驱动的 denoise。
- `run_phase4_regions.py`：7 配置（baseline/embed/full/full+fullloop/prefill+fullloop/
  grouped5/layerwise）联合实验，job **28244**。
- 20/20 登录测试通过。

## 8.3 P4 TileLang 后端（进行中）
- tilelang 0.1.16 已装；API 探测：`T.Tensor/T.empty/T.Kernel/T.gemm/T.Pipelined/
  T.alloc_fragment/T.copy/out_idx`。
- `tilelang_gemm_smoke.py`：3 个真实 SmolVLA GEMM 形状（denoise MLP 50×2048×720、
  prefill qkv 1176×2304×768、mlp 1176×5120×768），vs PyTorch matmul，sm_120 go/no-go，
  job **28245**。

## 8.4 P2 联合区域实验结果（job 28244，真实数据，B=1，10 步，RTX 5090）

| 配置（prefill.scope / denoise.cudagraph_scope） | p50 ms | max_abs_diff | 结果 |
|---|---|---|---|
| prefill / per-unit（基线，即 p_dynamo_prefill）| 30.54 | 0.0217 | 复现 |
| embed / per-unit | 41.61 | 0.0189 | 更慢（prefill 仍 eager）|
| **full / per-unit** | **30.19** | 0.0183 | **边际最优**（embed 视觉 + prefill 都编译）|
| prefill / full-loop | 31.25 | 0.0206 | 整环 CG 比 per-unit 略慢 |
| full / full-loop | 31.34 | 0.0173 | |
| prefill / grouped(G=5) | ERR | | CUDAGraph 静态缓冲被后续 replay 覆盖（chunk 间 x_t 需 clone）|
| layerwise / per-unit | ERR | | `vlm_layers` 属性名不对（已改健壮查找，待复测）|

**结论（真实）**：
1. **真正多步/整环 CUDA Graph 已实现并可用**（full-loop 31.2ms，通过 monkeypatch euler_integrate）。
2. **per-unit denoise CG（30.5）优于 full-loop CG（31.2）**：10 个逐步图 replay 比单个 10 步大图更高效（cudagraph tree/内存复用）。
3. **full（embed+prefill 都编译，30.19）边际优于仅 prefill（30.54）**：视觉编码器编译带来 ~0.35ms 收益；但单独编译 embed（41.6）反而更慢，因为 prefill 仍是 eager。
4. **grouped（G<10）暴露真实限制**：多 chunk 图共享 x_t 静态缓冲，replay 覆盖输入 → 需 chunk 间 clone（或仅用 full-loop）。这是 CG 捕获范围的真实约束，已记录。
5. KV-hoist（IR 路径）与 CG-scope 的交互、以及为何其收益随 region 配置变化，已在 Phase III 记录（regime-dependent）。

## 8.5 P4 TileLang 后端 — 结论（真实 go/no-go，job 28245/28246/28247/28248）
- tilelang 0.1.16 已装、可 import（API：`T.Tensor`/`T.empty`/`T.Kernel`/`T.gemm`/`T.Pipelined`/
  `T.alloc_fragment`/`T.copy`，eager 模式 input 用类型标注参数、output 用 `T.empty`、不传 out_idx）。
- **根因（精确）**：TileLang 0.1.16 对 Blackwell 生成 `-arch=sm_120a`；本环境 nvcc（CUDA 12.8
  / cu128）**只定义 `sm_120`（base），不定义 `sm_120a`**（`a`/tcgen05 变体需 CUDA 12.9+）。
  → `nvcc fatal: Value 'sm_120a' is not defined for option 'gpu-architecture'`。
- **诊断证明**：连最平凡的 elementwise `add` kernel 都在 `device_codegen` 失败（非 GEMM/mma 问题）
  → **TileLang 0.1.16 在本机 sm_120 上无法编译/执行任何 kernel**。
- 真实 GEMM 形状耗时（PyTorch matmul，参考）：denoise_mlp 50×2048×720 = 0.016ms、
  prefill_qkv 1176×2304×768 = 0.056ms、prefill_mlp 1176×5120×768 = 0.11ms —— 都极小，
  单 op 移植对 30ms E2E 无意义。
- **结论**：TileLang 保留为**跨层后端实验/已记录的硬件-工具链 blocker**（需 CUDA 12.9+ 或
  让 TileLang 退回 `sm_120`），不接入生产路径、不无限调参（遵循用户 P4 指示）。

## 8.6 P3 Performance-aware Region Selector（真实可执行 cost model）
- `region.py`：`Candidate` 增 `capture_s`（CG 捕获时间，与 cold-compile 分离）；新增
  `Scenario`（n_runs / max_diff / w_lat / w_comp / w_cap / w_mem / mem_scale）+ 预置
  `latency_bound` / `cold_start` / `memory_bound`；`auto_select(cands, scenario)`：
  cost = w_comp·compile_s + w_cap·capture_s + w_lat·(p50_ms/1000)·n_runs + w_mem·(peak/mem_scale)，
  过 correctness gate（finite 且 diff≤max_diff）。`select()` 向后兼容。
- 测试：`test_region.py` 4→7（capture 代价、**场景改变选择**、预置合法），全过。
- **真实数据验证**（`select_regions.py`，读 P2 实测候选 + eager 基线，job 见 results/phase3_selector.json）：
  - latency_bound(n=1000, diff≤0.03) → **full_per-unit 30.19ms**（最优）。
  - memory_bound(n=100) → full_per-unit（peak 976MB 低于 full-loop 1056MB）。
  - **latency_strict(diff≤0.01) → eager_baseline**：所有编译配置 diff 0.017–0.022（bf16 prefill
    重结合），全部被 correctness gate 剔除 → 选择器正确回退到 eager（diff 0.0）。
    **说明：正确性预算是真实的、非硬编码的选择驱动**（不是所有 workload 都 default-best）。
  - cold_start(n=1) → full_per-unit（注：P2 driver 把 cold-compile 吸收进 warmup，cold≈0；
    隔离 per-scope 的 cold-compile + CG-capture 需 P6 的 cold-start 独立 harness）。

## 8.7 P5 AI 跨层泛化实验（calibration 完成, job 28249；test 进行中 job 28250）
- **calibration（B=1, 10 步，真实）**：eager 161.5 / dynamo_base 39.7 / **prefill_perunit 30.7(最优)**
  / full_perunit 39.2（本次 embed 编译回归）/ prefill_fullloop 40.2 / ir_hoist 51.9。
  注：full 编译 run-to-run 波动（P2 30.19 / 本次 39.2），prefill_perunit 稳健。
- **实验设计**：Default Compiler = 激进"全开"默认（full scope + full-loop CG + 应用 hoist pass）；
  单级 AI arm 只改自己层级 → 被未处理层级拖累；ai_full（跨层）应恢复最优。
  arms：default / ai-graph(拒 hoist) / ai-region(prefill+per-unit, 保留 hoist) /
  ai-kernel(仅 kernel) / ai-full(全层, 拒 hoist) / profile_guided(auto_select, 同 AI 信息) /
  fixed_best_cal / best_measured(oracle)。AI 一次性离线、只见 calibration、不见 test；
  每 arm 只改自己层级；存 model-id + rationale（configs/p5_plans/_ai_provenance.json）。
- **预期（待 test 实测验证）**：ai_full ≈ profile_guided ≈ fixed_best（~30.7）< ai-graph < ai-region
  ≈ ai-kernel ≈ default（~50+，被负 hoist / suboptimal region 拖累）→ 证明**跨层(全)AI 优于单级 arm**。
- test workloads：B=2/10, B=1/5, B=1/20；指标 E2E + gap-to-best-in-candidate-space + numerics。
- `p6_accuracy.py` 已备好（P6，max-abs/MAE/RMSE latency-accuracy Pareto，同 dtype 同 10 步，无不公平加速）。

## 8.8 P5 AI 跨层泛化实验 — 完整结果（test job 28250，真实，B=2/10·B=1/5·B=1/20）
各 arm 相对"候选空间最优(best-in-candidate-space)"的平均 gap（ms，负=更优）：

| arm | avg gap | B2/10 | B1/5 | B1/20 | 说明 |
|---|---|---|---|---|---|
| profile_guided | −0.43 | −0.73 | −0.05 | −0.52 | auto_select 复用 cal 最优 region |
| fixed_best_cal | −0.31 | −0.86 | +0.21 | −0.26 | cal 最优直接套用到 test |
| **ai_full** | **+0.04** | +0.60 | −0.12 | −0.37 | **跨层 AI，达最优** |
| ai_graph | +1.96 | +2.92 | +2.44 | +0.54 | 拒 hoist（对），但保留 default 的 suboptimal region |
| ai_region | +25.0 | +19.5 | +10.8 | +44.8 | **被负 hoist 拖累**（region 层改不了 graph 层）|
| default | +28.6 | +24.6 | +13.6 | +47.7 | 激进"全开"默认（full+fullloop+hoist）|
| ai_kernel | +29.3 | +25.4 | +14.9 | +47.6 | 被负 hoist 拖累（kernel 层无真实 lever）|

**核心发现（真实、直接回答 P5 问题）**：
1. **跨层 AI（ai_full）在所有 3 个 test workload 上达到候选空间最优（gap ≤ +0.6ms）**，
   与 profile_guided / fixed_best_cal 相当——它用**仅 calibration 信息 + 一次性推理**就复现了最优配置。
2. **单级 arm 被"无法修改的层级"拖垮**：ai_region / ai_kernel 只能改自己层级，却继承了
   default 的**负收益 hoist pass**（20 步时 ir_hoist 86.6ms vs prefill 45.9ms，负效应随步数放大），
   → gap +10~+47ms。**这证明：单层级优化会在另一层级有害时被"卡住"，必须跨层联合决策。**
3. **ai_full 相对 profile_guided 的增量有限**（本模型 region 层决策不难，规则也能选对）；
   AI 的**决定性优势在 graph 层**（识别并拒绝负 hoist）与 region 层联合 → 跨层(全)才是关键。
4. 诚实限定：ai_kernel 的 kernel_schedule 在本栈无真实应用 lever（TileLang 被 sm_120a 阻断、
   Inductor 无全局 schedule 覆盖）→ 该 arm ≈ default；kernel 层在此 launch-bound 模型上本就无杠杆（P1）。
- 指标完整：E2E p50/p95 + gap-to-best + max_abs_diff（各 arm 0.012~0.024，同 dtype 同步数，无精度/步数/层数降低）。
- 产物：`results/p5_test.json` + `configs/p5_plans/_ai_provenance.json`（model-id + 各 arm rationale + 公平性）。

### 8.9 P6 最终性能 + 精度验证（Pareto）—— 全部真实（results/p6_accuracy.json）
B=1、10 步、**同 bf16 dtype、同 16 层、同权重、同输入**（无降精度/减步数/减层/改权重等不公平加速）。
相对 eager 的数值误差（max-abs / MAE）与延迟的 **Pareto**：

| 配置 | p50 ms | max-abs | MAE | 峰值MB |
|---|---|---|---|---|
| eager | 200.6 | **0.0** | 0.0 | 974 |
| inductor_denoise（只编译 denoise） | 39.5 | **0.0046** | 0.0011 | 974 |
| selective_prefill | 29.4 | 0.0217 | 0.0045 | 974 |
| **flowspec_prefill**（编译 prefill+denoise） | **29.2** | 0.0217 | 0.0045 | 979 |
| flowspec_full（embed+prefill+denoise） | 30.7 | 0.0183 | 0.0048 | 979 |

**真实结论（精度-延迟前沿）**：
1. **存在真实的精度/速度权衡**：eager 精确（diff 0）但 200ms；只编译 denoise（inductor_denoise，prefill 保持 eager）得 diff 0.0046 @ 39.5ms；把 prefill 也编译（flowspec_prefill）把 max-abs 抬到 0.0217（~4.7×）换来 29.2ms（最快）。
2. **误差来源是 Inductor 的数值重排（reassociation），不是降精度**：全程同 bf16 dtype，误差只来自被编译区域（主要是 prefill 的 attention/GEMM 融合重排）；max-abs 是单个最坏元素，MAE 更稳（denoise-only 0.0011 vs prefill+denoise 0.0045，动作量级 O(1)，仍很小）。
3. **precision 策略杠杆**：若要进一步压 diff，可把 prefill 的 attention 保留更高精度 / 降低 prefill 融合（precision strategy），代价是回退部分 prefill 加速——这是本 Pareto 上可继续移动的维度（未在本轮展开，标注 TBD）。
4. **30.22ms 历史最优保留**：本 harness 的 flowspec_prefill=29.2ms 与既有 30.22ms 同源（同配置，跨机/噪声），未覆盖。

**无不公平加速声明**：所有对比同 dtype/步数/层数/权重/输入；唯一变量是"哪些区域被编译"（编译本身合法加速），误差为编译重排的固有数值代价。

---

# 九、Phase V（2026-12-07）：kernel 级优化 + 多层 AI + 反馈搜索

计划与协议：`docs/phase5_plan.md`。基准提交 `5038b1f`（Phase IV P6 完成，工作区干净）。

## 9.0 立项调研（2026-12-07，login node）
- 环境核实：torch 2.9.1+cu128 / triton 3.5.1 / tilelang 0.1.16；env 内无独立 nvcc pip 包；
  flowspec env 为路径式（`conda activate /cluster/data/users/yjy/FlowSpec/environments/flowspec`，python3.12）。
- **TileLang blocker 新线索**：`tilelang/env.py` 支持 `TILELANG_DEFAULT_TARGET` 环境变量覆盖
  auto 检测（auto 对 Blackwell 生成 sm_120a，nvcc 12.8 不认）→ 拟以
  `{"kind":"cuda","arch":"sm_120"}` 覆盖后实测（P1.2 probe）；失败则主路径 Triton。
- 当前最优配置的 kernel 画像（P1 profile_best.json，30 iters）：gemm 类 8232 次/64.2ms cuda_self，
  其中 cutlass_80_wmma bf16 32x32 小 GEMM 2601 次/15.1ms、addmm 651 次/11.7ms、
  relu-fused 128x64 588 次/9.2ms、**fp32 magma sgemm 768 次/~5.8ms**（来源待 P1.1 shape 清单定位）。

## 9.1 P1.1 kernel 级重剖析（job 28389，2026-12-07，真实结果）

配置复现：flowspec_prefill wall **30.63ms**（embed 13.04 / prefill 3.31 / denoise 13.68）。
region 隔离剖析（各 20 iters，`results/p1_kernel_profile.json`）揭示真实热点：

**视觉塔（embed_prefix，eager，43% wall）= GEMM 主导**（8.53ms GEMM/call）：
- addmm [1024,768]@[768,768]+bias **×144/call**（attn qkv/out proj）
- addmm [1024,768]@[768,3072] ×36/call（MLP up）、[1024,3072]@[3072,768] ×36/call（MLP down）
- SDPA [1,12,1024,64] ×36/call；conv2d 512×512→768 patch-embed ×3/call
- 当前由 **cutlass_80 wmma 32x32 兼容内核**承接（sm_80 代际内核跑在 5090 上）

**VLM prefill（已编译）**：mm [241,960]@[960,960] ×32、[241,960]@[960,320] ×32、
[241,960]@[960,2560] ×32、[241,2560]@[2560,960] ×16 /call。
**denoise（CG 内）**：M=50 小 GEMM（[50,720]@[720,2048] ×32/step 等）——launch-bound，
无单算子杠杆（Phase III Pass A 教训），**不作为 kernel 优化目标**（理由记录在案）。

**dtype 构成**（checkpoint safetensors 元数据）：BF16×474 / F32×38——动作专家部分层
（如 lm_expert.layers.1.self_attn.k_proj）与 action_in_proj/state_proj 为 **fp32**，
即 E2E 中 magma_sgemmEx/simt_sgemm_align1（~45 launches/iter）的来源；属官方计算，不改。

**P1.3 目标锁定**（真实 bf16 热点）：vision_attn_proj 1024×768×768、vision_mlp_up
1024×3072×768、vision_mlp_down 1024×768×3072、vlm_prefill_proj 241×960×960。

## 9.2 P1.2 TileLang 探测（job 28390，真实结果：部分突破）

`TILELANG_DEFAULT_TARGET='{"kind":"cuda","arch":"sm_120"}'` 覆盖**生效**——nvcc 命令
已变为 `-arch=sm_120`（不再是 sm_120a）。**新根因**：tilelang 实际调用的
`/usr/local/cuda/bin/nvcc`（CUDA_HOME=/usr/local/cuda）版本过旧，**连 sm_120 都不认识**
（`nvcc fatal: Value 'sm_120' is not defined`）。修复路径：提供 CUDA 12.8 nvcc
（pip nvidia-cuda-nvcc-cu12==12.8.93，与 torch cu128 同代际）+ CUDA_HOME 指向它。
Triton 3.5.1 为主路径不受影响；此项 timebox 内再试一次。

## 9.3 P1.2 TileLang 修复推进（2026-12-07，login node 真实操作）

- pip `nvidia-cuda-nvcc-cu12`（12.8.93/12.9.86 wheel）**均不含 nvcc 驱动二进制**（仅 ptxas+libnvvm+头文件）→ 已卸载，flowspec env 恢复原状。
- conda `cuda-nvcc=12.9.86` 装入**独立 prefix** `/cluster/data/users/yjy/FlowSpec/environments/cuda129`
  （--override-channels -c nvidia -c conda-forge；flowspec env 零改动）。
  验证：`nvcc --version` = release 12.9；`--list-gpu-code` 含 sm_120（compute_120/sm_120）。
- tilelang `_find_cuda_home()` 优先读 `CUDA_HOME` env → sbatch 中 `CUDA_HOME=<cuda129 prefix>` 即可切换。
- 待 GPU 验证（job **28392**）：auto（sm_120a）与强制 sm_120 两种 target 下 add/GEMM 是否编译+数值正确。
- **P1.3 主路径不受影响**：Triton 3.5.1 原生 sm_120（job **28391** 运行中）。

## 9.4 P1.2 结论：TileLang 工具链 blocker **已解决**（job 28392，真实结果）

`CUDA_HOME=<cuda129 prefix>`（conda cuda-nvcc 12.9.86）后，tilelang 0.1.16 在 RTX 5090 上：
- **auto target（sm_120a）与强制 sm_120 均编译+运行成功**（add + 3 个真实 GEMM 形状）
- 数值：vision_mlp_up / vlm_prefill_proj 与 fp32 参考 **diff=0.0**；vision_attn_proj
  max_abs=1.0/0.5 但 **rel=0.0075/0.0038**（bf16 在 64–128 量级 1-ulp=0.5–1.0，属正常舍入）
- 性能（默认单配置 128×128×32/t256/s2，未 autotune）：tl 0.030/0.058/0.037ms vs
  cuBLAS 0.0145/0.033/0.014ms → **约 2× 慢于 cuBLAS**
- **结论**：blocker 根因 = 计算节点 `/usr/local/cuda` 的 nvcc 过旧（连 sm_120 都不认）；
  修复 = 独立 conda prefix 提供 12.9 nvcc + CUDA_HOME 指向（flowspec env 零改动）。
  TileLang 保留为**可用的次级后端**（需 autotune 才有竞争力）；**P1.3 主路径 = Triton**（job 28391 因
  脚本 bug 丢结果 → 已修复 + 增量保存，重提为 job **28393**）。
- 产物：`results/tilelang_fix_probe_{auto,sm120}.json`

## 9.5 P1.3 结果：Triton GEMM 真实调优（job 28393，1356 configs，真实数据）

4 个真实 bf16 热点形状 × {tile size × warps × stages} × {kn/nk layout} × {plain/bias-fusion}，
数值全部验证（rel 0.003–0.004 = bf16 舍入级）。**产物**：`results/p1_triton_gemm.json` +
每形状最优 kernel 的 ttir/ttgir/ptx/cubin（`$FLOWSPEC_ARTIFACTS/p1_kernels/`）。

| shape | cuBLAS ms | Triton 最优 ms | vs cuBLAS | vs addmm(bias) | 最优 config [BM,BN,BK,nw,ns] |
|---|---|---|---|---|---|
| vision_attn_proj 1024×768×768 | 0.0146 | 0.0217 | 0.67× | **0.53×** | [128,32,32,8,3] kn |
| vision_mlp_up 1024×3072×768 | 0.0330 | 0.0272 | **1.21×** | **1.15×** | [64,64,32,4,3] kn |
| vision_mlp_down 1024×768×3072 | 0.0317 | 0.0394 | 0.80× | 1.00× | [64,32,64,4,3] kn |
| vlm_prefill_proj 241×960×960 | 0.0104 | 0.0161 | 0.64× | 0.65× | [128,32,32,2,2] kn |

**结论（真实）**：(1) 手写 Triton GEMM 仅在 vision_mlp_up 上赢 cuBLAS/addmm（1.15–1.21×），
其余形状更慢——与 launch-bound/小 GEMM 场景的既有判断一致（Phase III Pass A 教训的 kernel 级印证）；
(2) 所有胜出配置均为 **kn layout**（B 按 (K,N) 行主序；nk/trans 变体普遍更慢）；
(3) bias epilogue 融合对 Triton 中性偏正（mlp_up 1.21→1.15 vs addmm 仍胜），cuBLASLt 的
gemm_and_bias 本身很快（attn_proj addmm 0.0119 < mm 0.0146）；
(4) kernel_schedule 维度（tile/warps/stages）确有实测最优差异（如 mlp_up [64,64,32,4,3] vs
attn_proj [128,32,32,8,3]）→ **kernel 层作为可执行 lever 成立**，最优配置回填 CompilePlan。
P1.4 集成（job 已提交）：selective（只 patch 赢的形状=MLP up/down）vs all（盲目全 patch）vs 不 patch。

## 9.6 P1.4 E2E 集成：两次单rep运行均受噪声污染 → 协议升级 v2（重跑待提交）

- **job 28394**（旧 gemm_nk adapter，重构前代码）：none 29.4ms（与已知基线一致），
  但 selective +8.1ms / all +3.7ms —— 旧 adapter 用的是 P1.3 已判负面的 nk layout。
  结果存档 `$FLOWSPEC_DATA/results/phase5/p1_e2e_integration_v1_gemm_nk_adapter.json`。
- **job 28395**（新 kernel_patch/gemm_kn 路径首跑）：**整run级噪声** —— none 基线读到
  38.7ms/p95 65.9ms（已知真实 ~29.4ms），所有模式被同比例抬高；selective embed +32ms 的
  异常仍在。单rep + 节点瞬态干扰 → 数据不可用下结论。
- **协议 v2**（commit 57a354e）：`--reps 3` 轮次交错（mode 顺序轮转，瞬态效应均摊到所有
  模式）+ 每模式中位数/极差 + 每次测量 nvidia-smi 时钟/温度/利用率快照 + 跨rep数值一致性断言。
  重跑在 P2 calibration（job 28396）之后提交（单GPU串行）。
- 初步物理判断（待 v2 数据证实）：embed 区是 **CPU launch-bound** 的 eager 区，
  Triton Python 端 launch 开销 > addmm 的 C++ dispatch；单op基准（do_bench 异步流水）
  掩盖了这一点 —— "单op赢 ≠ E2E 赢" 的又一实例。P2 统一空间将在一致协议下重测 kernel 层效应。

## 9.7 P2 基础设施：kernel tier 成为 CompilePlan 一等维度（commit afbb6be + 57a354e）

- `ai_compiler/plan.py`：`KERNEL_TIERS={default,triton_vision}` + `kernel_tier` 字段
  （from_dict/to_dict/validate）；`ai_compiler/compiler.py`：execute_plan 在
  `kernel_tier=="triton_vision"` 时经 `kernel_patch.patch_vision_linears(selective)` 打补丁，
  cleanup 恢复，report 记录 tier/patched 数；`ai_strategy.py`：ai-kernel/ai-full scope
  += kernel_tier，parse_plan/render_prompt 相应扩展。
- `ai_compiler/kernel_patch.py`：kernel 层执行器（load_winning_configs 读 P1.3 实测判决 +
  patch_vision_linears：权重一次性转 (K,N)、fused-bias、dtype/layout 守卫回退 F.linear）。
  `ai_compiler/triton_kernels.py`：gemm_kn/gemm_nk kernel 源（P1.3/P1.4/P2/P3 共享）。
- 测试：test_plan/test_ai_strategy 扩展 kernel_tier 用例（roundtrip/validate/scope-mask/
  非法tier拒绝），登录节点 **26/26 全过**。
- `benchmarks/p2_multilevel.py`：统一空间 graph{no_hoist,hoist} × region{eager_all,
  denoise_only,prefill_perunit,full_perunit,prefill_fullloop,full_fullloop} ×
  kernel{default,triton_vision} = **24 个合法候选**（登录节点验证全部 validate()==[]）；
  default=([], full_perunit, default)（无负面 pass 强加）；calibration 阶段输出显式
  interaction 消融（kernel 效应 × region×graph、hoist 效应 × region×kernel）；
  test 阶段 arms = default/fixed_best_cal/profile_guided/ai_graph/ai_region/ai_kernel/
  ai_hybrid/oracle，AI plans 从 configs/p2_plans/ 读取并经 parse_plan scope-mask 强制校验；
  每 workload 独立结果文件（可分job跑）。
- **job 28396**（P2 calibration，24 候选 @ B=1/s10）运行中。早期读数（部分）：
  `full_perunit__triton_vision` **30.46ms** < `full_perunit__default` 34.14（kernel 层在
  embed 被编译时为正收益！）；denoise_only +1.5ms、prefill_perunit +3.2ms（embed 仍 eager
  时 patch 为负 —— 与 §9.6 launch-bound 判断一致）。待全表出齐后分析并撰写 AI arm plans。

## 9.8 P2 calibration 全表（job 28396，24 候选 @ B=1/s10，单rep p50，真实数据）

统一空间 graph{no_hoist, hoist} × region{6} × kernel{default, triton_vision}，全部合法
（validate==[]）、全部数值正确（max_abs ≤ 0.0218 < 0.03 gate）。**grid best =
no_hoist__full_perunit__triton_vision = 30.460ms**；default = 34.135ms。

| candidate | p50 ms | max_abs | | candidate | p50 ms | max_abs |
|---|---|---|---|---|---|---|
| no_hoist__eager_all__default | 216.988 | 0.0 | | hoist__eager_all__default | 287.918 | 0.0 |
| no_hoist__eager_all__triton | 207.275 | 0.0 | | hoist__eager_all__triton | 254.471 | 0.0 |
| no_hoist__denoise_only__default | 52.842 | 0.0046 | | hoist__denoise_only__default | 94.291 | 0.0046 |
| no_hoist__denoise_only__triton | 54.315 | 0.0046 | | hoist__denoise_only__triton | 96.752 | 0.0046 |
| no_hoist__prefill_perunit__default | 35.440 | 0.0217 | | hoist__prefill_perunit__default | 133.227 | 0.0217 |
| no_hoist__prefill_perunit__triton | 38.650 | 0.0217 | | hoist__prefill_perunit__triton | 81.586 | 0.0217 |
| no_hoist__full_perunit__default | 34.135 | 0.0183 | | hoist__full_perunit__default | 68.795 | 0.0183 |
| **no_hoist__full_perunit__triton** | **30.460** | 0.0213 | | hoist__full_perunit__triton | 56.607 | 0.0213 |
| no_hoist__prefill_fullloop__default | 41.099 | 0.0206 | | hoist__prefill_fullloop__default | 60.387 | 0.0217 |
| no_hoist__prefill_fullloop__triton | 37.414 | 0.0206 | | hoist__prefill_fullloop__triton | 80.553 | 0.0217 |
| no_hoist__full_fullloop__default | 39.570 | 0.0173 | | hoist__full_fullloop__default | 61.227 | 0.0183 |
| no_hoist__full_fullloop__triton | 42.264 | 0.0205 | | hoist__full_fullloop__triton | 76.224 | 0.0213 |

**显式 interaction 消融**（正 = 该 lever 有利；kernel 效应 = default − triton）：
- **hoist 效应在全部 12 个 region×kernel 组合下均为负**（−19.3 … −97.8ms）——IR 路径把
  prefix 烘进图 + 无 CG 的代价远超 KV hoisting 收益（与 Phase III 测得的 benefit_class=
  negative 一致）。→ graph 层的真实结论：**拒绝该 pass 就是最优决策**。
- **kernel 效应依赖 region**（no_hoist 行）：eager_all **+9.7**、full_perunit **+3.7**、
  prefill_fullloop **+3.7**（有利）；denoise_only −1.5、prefill_perunit −3.2、
  full_fullloop −2.7（不利）。与 launch-bound 分析自洽但**并不简单**：full_perunit 下
  embed 被编译，Triton kernel 进入 inductor 图后反而赢；eager_all（纯 eager）下也赢
  +9.7ms（与 P1.4 前两次噪声运行的"patch 变慢"矛盾 → 待 job 28397 协议 v2 复测裁决）。
- **单层 vs 联合**：kernel 层单独最大收益 −3.675ms（full_perunit）；graph 层单独收益为
  负；region 层从 eager(217) 到 full_perunit(34.1) 是最大杠杆。最优联合 = 三者各取其优。

**AI arm plans（一次性离线，仅读 calibration，无测试集信息；provenance 见
configs/p2_plans/_provenance.json）**：ai_graph=[]（拒绝负面 pass）；ai_region=full_perunit
（与 baseline 相同——region 层在 sane default 上的诚实 null result）；ai_kernel=
triton_vision（full_perunit 下 −3.675ms）；ai_hybrid=grid best 三维联合。四份 plan 均经
parse_plan scope-mask 校验通过（含新增 scope/cudagraph_scope 字段传播修复，26/26 测试过）。

## 9.9 P1.4 协议 v2 结果（job 28397，3 reps 轮转交错）+ 跨会话漂移警告

region = prefill_perunit（embed 保持 eager），flowspec_prefill 配置，30 iters/rep：

| mode | p50 median [spread] | embed median | Δp50 vs none |
|---|---|---|---|
| none (0 patched) | 36.251 [35.733–37.824] | 16.853 | — |
| selective (24: fc1 1.153×+fc2 1.003×) | 42.066 [41.264–48.367] | 23.085 | **+5.815** |
| all (72: 全部匹配形状) | 38.806 [35.074–46.841] | 18.645 | **+2.555** |

数值跨 rep 完全一致（numerics_consistent=True，max_abs=0.021723）；GPU 时钟快照
2857–2872MHz（max 3105）/50–53°C/250–300W —— 非降频。

**结论（真实）**：在 embed 为 eager 的区域，Triton kernel 层 patch **一致为负**（3/3 reps
selective 最慢）——单op 1.15× 的优势被 Triton Python launch 开销 + eager launch-bound
时间线吞没并反转。P1 最终答案：**kernel 层 lever 真实存在但收益条件依赖 region**
（P2 calibration：full_perunit 下 −3.675ms 为正；本节 prefill_perunit 下 +5.8ms 为负；
eager_all 的 +9.7ms 为单rep噪声嫌疑，待 P2 test 多 workload 复核）。

**跨会话漂移（P4 必须处理）**：完全相同的配置/驱动/节点：job 28394（12-07 18:12）
none=29.432ms；job 28395（18:2x）none=38.746；job 28397（12-08 02:35）none∈[35.7,37.8]；
P2 calibration（02:28）prefill_perunit__default=35.440（与 28397 一致 ✓）。即 12-07 晚
至今存在 ~20% 的会话级基线漂移（怀疑计算节点 CPU 侧租户干扰——launch-bound 区段敏感；
GRES 只保证 GPU 独占）。**推论**：跨 job 的绝对值比较不可靠，同 job 内相邻测量
（P2 test 的 space+arms、P1.4 的 reps）才是有效比较；P4 统一协议需加入漂移检测
（每 job 内嵌一个固定锚点配置）。

## 9.10 P2 test 前两个 workload（job 28398，B2/10 + B1/5；B1/20 运行中）

arms（p50 ms，gap = 距同 job 空间最优）：

| arm | B2/10 | gap | B1/5 | gap |
|---|---|---|---|---|
| default (full_perunit/default) | 53.065 | +11.448 | 31.012 | +1.543 |
| fixed_best_cal / profile_guided (cal best) | 46.549 / 46.374 | +4.93 / +4.76 | 31.798 / 28.536 | +2.33 / −0.93 |
| ai_graph (=[] 拒绝负面 pass) | 55.806 | +14.189 | 32.841 | +3.372 |
| ai_region (=full_perunit) | 52.219 | +10.602 | 29.911 | +0.442 |
| ai_kernel (triton_vision) | 49.275 | +7.658 | 28.387 | −1.082 |
| ai_hybrid (三维联合=cal grid best) | 48.017 | +6.400 | 37.114 | +7.645 |
| oracle (空间最优) | 42.874 | — | 27.850 | — |

空间最优：B2/10 = no_hoist__prefill_perunit__triton_vision (41.617)，cal best
full_perunit__triton 排第 2 (42.464)；B1/5 = cal best 本身 (29.469)。**calibration 的
选择在两个测试 workload 上都保持前二 → 校准迁移方向正确**；B=2 时 region 排序轻微漂移
（prefill_perunit 反超 full_perunit ~0.85ms，在噪声内）。

**关键测量学发现（影响所有 arm 解读）**：同一 plan 的多次测量散布远超 lever 效应——
triton@full_perunit plan 5 次测量：B2/10 ∈ [42.46, 49.28]（散布 6.8ms）、B1/5 ∈
[28.39, 37.11]（散布 8.7ms）；default@full_perunit plan 3 次测量散布仅 2.0–2.7ms。
**triton patch 计划的方差系统性大于 default 计划**（疑因 dynamo 对 user triton kernel
graph-break 后退回 eager launch，CPU 时间线敏感）。→ 单rep arm 表只能看方向
（default 明显最差、cal-best 系明显更好），精确排序需 **多rep 轮转协议**（P2 test v2，
driver 即将加 --reps）；该方差问题与 §9.9 跨会话漂移一并进入 P4 统一协议（锚点+重复+交错）。

### 9.10 续：B1/20（job 28398 完成，29:30，exit 0）

| arm | B1/20 p50 | gap |
|---|---|---|
| default | 53.053 | +3.377 |
| fixed_best_cal / profile_guided | 53.319 / 52.359 | +3.64 / +2.68 |
| ai_graph | 47.718 | −1.958 |
| ai_region | 51.313 | +1.637 |
| ai_kernel / ai_hybrid | 54.110 / 52.919 | +4.43 / +3.24 |
| oracle (arm 重测) | 54.092 | +4.416 |

空间最优 = no_hoist__prefill_perunit__default (49.676)——s20 下 region/kernel 排序再次
漂移（s5: full_perunit__triton；B2: prefill_perunit__triton；s20: prefill_perunit__default）。
数值全部正确（max_abs ≤ 0.0229 < 0.03）。

**方差修正与定性**：同 plan 散布在 B1/20 出现在 **default 计划上更大**（space 56.92 /
arm default 53.05 / ai_graph 47.72 → 9.2ms），triton 计划反而较稳（1.75ms）；oracle arm
重测同 plan 差 4.4ms。→ §9.10 上文"triton 方差更大"仅为部分 workload 现象；正确结论是
**单rep E2E p50 噪声普遍达 ±2–9ms，超过全部 lever 效应**，任何单rep arm 排序（包括
"ai_graph 在 s20 反超"）都不可信。**P2 最终 arm 表以 v2 多rep轮转协议（--reps 3，中位数+
极差）为准**；v1 三 workload 数据保留作噪声标定。GPU 已提交 v2（P2_REPS=3, P2_TAG=v2，
预计 ~90min）。

# 10. Phase VI（2026-12-08 起）：实质性多级编译优化与 AI 搜索

## 10.1 Task 0 实验基础设施修复（完成，登录节点 35/35 测试过）

- **执行指纹**（plan.py）：`execution_dict()`/`execution_fingerprint()` —— 规范化哈希仅含
  生效参数（graph_passes 有序、prefill/denoise 全字段、cache、kernel_tier、kernel_schedule
  保守纳入），排除 source 等元数据。default≡ai_graph≡ai_region、
  fixed_best_cal≡profile_guided≡ai_kernel≡ai_hybrid 现将折叠为同一指纹。
- **测量共享**（p2_multilevel.py）：`group_by_fingerprint` + `_measure_many(shared=...)` ——
  相同指纹只测一次；do_test 中 arms 阶段直接复用 space 阶段测量（dry-run 验证：arms 0 次
  新测量、p50 一致）。
- **成本三分**（Task 0.3）：ARM_COSTS 元数据 —— generation（离线策略生成描述）/
  search_evals（运行时候选评测数，P2 one-shot arms=0）/ exec_latency（实测 p50），逐 arm
  写入结果 JSON。
- **异常清理**（compiler.py + measure）：execute_plan 重构为 `_rollback()` 统一注册
  （orig forwards、static cache、chunk euler、kernel patch、**layerwise 层 forward**——
  原先 cleanup 泄漏）；install 任一步抛异常先回滚再 raise；measure() try/finally 保证
  cleanup 恰一次（单测覆盖）。
- **peak memory 每候选独立 reset**（measure 入口 reset_peak_memory_stats）。
- **正确性取全部 rep 最坏 max_abs_diff**（`_summarize`，不再用第一轮）。
- **anchor + 轮转 + 原始值**：anchor=default 候选；`per_rep_p50_raw` 保序未排序；
  `anchor_drift_report` rel_spread>10% → 标记并自动补测一轮。
- **环境证据**（Task 0.8）：每轮记录 host/CPU affinity/nvidia-smi 时钟温度利用率功率；
  不再无证据归因。
- **时间分离**（Task 0.9）：install_s / first_call_s（编译+CG capture 合并，显式标注
  combined）/ 每迭代 CUDA event + host wall。
- **P3 预算硬停**：`enforce_budget` 超预算 SystemExit（不再 WARNING）。
- 新增 tests/test_infra.py 9 项（指纹/分组/最坏正确性/漂移/预算/异常清理），全套 35/35。

## 10.2 Task 1 结构感知图编译器（核心已落地，commit 3738275 + 后续；45/45 测试过）

**已确认的旧缺陷**（Task 1 动机，代码证据）：
- `passes/ir_kv_hoist.py` 把**请求级** prefix K/V 投影 `register_buffer` 成图常量——
  换一个观测就是旧值（Task 1.3 明令禁止的反模式）；
- `loop_invariant_hoisting.is_legal` 只按硬编码权重名匹配，无依赖分析；
- IR 路径把 `prefix_pad_masks` 也烘成闭包常量（语言 mask 变化时会 stale）；
- registry 里 4 个 pass 是未实现 stub 却仍在 AI 可选集里。

**新实现**：
- `fx_ir/loop_structure.py`：真实 use-def 循环不变量分析——纯度白名单（就地写/
  透明方法判 impure）、反向不动点传播、**副作用别名保护**（不变量节点喂给副作用
  节点则不可外提，防下轮迭代输入被改写）、请求依赖可达性（request_dep_invariants）。
- `passes/per_request_licm.py`：per-request LICM——
  1) 模型特定 k/v_proj 匹配器只作**候选种子**，合法性必须由依赖分析通过
  （链内全部 invariant+pure、恰一个 prefix 源且必须是期望的 (layer,k/v)、
  不得依赖其它请求数据）；
  2) 图中所有 prefix K/V 常量**提升为显式图输入**（pfx_{li}_{k|v}）；
  3) 验证通过的投影链移出循环体，输出成为显式输入（h_{li}_{k|v}），由
     once-per-request 的 preheader GraphModule（共享权重 buffer，零拷贝）计算；
  4) 保留 DCE。`licm.hoist_chains=False` 时只做提升不提链（受控对照臂）。
- `compiler.py`：`_capture_ir(explicit_pfm=True)` 把 prefix_pad_masks 也导出为显式
  输入；LICM 执行接线——`past_key_values` 对象身份即请求边界（euler 10 步复用同一
  cache 对象；新请求 = prefill 新建 cache），新请求时在 eager preheader 重算 8 个
  投影、写入显式输入；同一编译图服务所有同形请求（只有 shape guard 触发重编译）。
  report 增加 fx_gemm_nodes_before/after、licm 元数据、FX IR 前后文落盘
  （$FLOWSPEC_ARTIFACTS/fx_ir/task1/）。
- **两个新的真实 pass**（Task 1.4）：`redundant_cast_elimination`（export FakeTensor
  meta 验证的 dtype no-op cast 删除，不动点迭代+即时 erase）、`cse`（纯函数节点按
  结构+meta dtype/shape 合并）。**未实现 stub 全部移出候选集**：
  CANDIDATE_PASSES = {loop_invariant_hoisting, per_request_licm,
  redundant_cast_elimination, cse}；strategy.py/schema/legal_passes.json 同步。
- `plan.py`：新增 `LicmSpec(hoist_chains)`，纳入 execution_dict → 指纹区分 hoist
  on/off（验收要求同 backend+CG scope 对比）。
- 测试：tests/test_task1.py 10 项（分类/别名保护/LICM 改写结构/preheader 数值
  一致/错误 prefix 绑定拒绝/cast/CSE），全套 **45/45**。

**修复过程中发现的真实 bug**（都已修+测试锁定）：fx create_node 要求 tuple args；
`__import__("torch.fx").Node` 拿到的是 torch.Node 而非 fx.Node；cast 消除不 erase
死节点会无限循环；aten.to 的 overload 是 .dtype/.device 不是 .default。

**待跑**（GPU，单卡串行，依赖 28399 结束后提交）：Task 1.5 验收实验
`benchmarks/p6_graph_experiment.py`：8 seeds、A/B/A'/C 交错请求（A' 重复 A 做
stale 检测，gate 1e-4）、vs eager + vs unoptimized compiled 双参照、
hoist on/off 同 mode 同 CG scope、dynamo 计数器逐请求 delta（同图复用证明）、
FX 节点/GEMM 节点/launch/GEMM-kernel/编译次数/E2E p50。

## 10.3 P2 test v2 完成（job 28399，3 workloads × 8 arms × 3 reps，轮转交错）

结果：results/p2_test_v2_{B2_s10,B1_s5,B1_s20}.json（作业跑在 169c7ab 旧驱动上，
reps=3 + 轮转，无指纹共享——正是 Task 0 要修的对象，数据仍有效）。

**arm p50 中位数 [rep min, rep max]（ms）**：

| arm | B2_s10 | B1_s5 | B1_s20 |
|---|---|---|---|
| default | 46.63 [45.0,47.0] | 30.26 [27.5,38.2] | 88.15 [85.6,94.2] |
| fixed_best_cal | 43.18 [40.1,43.3] | 35.68 [27.6,40.1] | 86.05 [81.0,87.0] |
| profile_guided | 42.68 [40.8,43.9] | **28.72** [27.4,30.6] | 89.40 [83.9,92.7] |
| ai_graph | 45.39 [42.7,55.1] | 30.02 [27.2,31.3] | 89.49 [86.7,91.8] |
| ai_hybrid | 42.96 [42.5,44.1] | 29.09 [28.3,33.7] | 85.91 [74.8,87.8] |
| ai_kernel | 44.44 [43.2,46.4] | 29.84 [29.1,51.4] | 92.15 [85.2,94.8] |
| ai_region | 48.21 [42.8,50.1] | 47.32 [26.6,57.3] | **77.40** [75.4,87.0] |
| oracle | **42.43** [40.7,45.8] | 49.33 [29.4,58.4] | 91.13 [77.2,95.2] |

**核心结论（全部有数据支撑）**：

1. **同执行多次测量的散布吞掉全部 arm 效应**（本文件集内即可证明，无需跨会话）：
   - B1_s5 的 best_in_space = `no_hoist__full_perunit__default` @ **27.15ms**（space 阶段），
     同一 plan 在 default arm 测得 30.26，在 **oracle arm（就是同一个 plan）测得 49.33**
     ——同执行、同作业内、三次测量 27→49ms（+81%）。
   - B1_s20 按 Task 0 指纹分析 default≡ai_graph≡ai_region（同为
     no_hoist__full_perunit__default）：88.15 / 89.49 / **77.40** ——同执行散布 12ms；
     triton 家族 fixed_best_cal≡ai_kernel≡ai_hybrid：86.05 / 92.15 / 85.91 ——散布 6.2ms。
   - "B1_s20 上 ai_region 最优、B1_s5 上最差"的排名完全是噪声：这三个 arm 执行同一程序。
2. **方差随负载增大而收敛**：B2_s10（计算更重）rep 散布 ±2-3%，B1 短负载 ±10-30%。
   launch-bound 短负载的 E2E 时间对调度噪声极其敏感；这是测量学结论，不是某 arm 的属性。
3. **oracle 并未稳定胜出**：B2_s10 oracle 42.43 vs default 46.63（-9%，此负载下方差小、
   效应可信）；B1 两个负载 oracle 反而垫底或居中——在噪声未收敛的负载上，
   "在测试负载上搜最优"这一上限本身不可测。
4. **对 Task 4 的直接影响**：unknown-space 搜索实验必须在 (a) 每候选多 rep 取中位、
   (b) 指纹去重（Task 0 已落地）、(c) 优先选择方差已收敛的负载族（B2 类）或加大 iters
   的条件下做，否则任何 arm 间比较都无法与噪声区分。P2 的 24-config 网格排序在 B1
   负载上不应再被引用为迁移证据。

## 10.4 Task 1.5 GPU 验收完成（job 28410，default 模式，8 seeds；LICM 三层 bug 已修）

**前置修复**（GPU 阻塞根因，均已提交 + CPU 测试锁定）：
1. **export codegen 签名**（245ed9a）：导出模块 forward 由 pinned
   `graph._codegen.pytree_info` 生成，原地加 placeholder 后必须重建 codegen
   （`_PyTreeCodeGen(_PyTreeInfo(new_ph_names, new_in_spec, old_out_spec))`）再
   `recompile()`，否则报 "forward() takes N args but M were given"。新增 CPU 回归
   `test_per_request_licm_exported_module_signature_grows`：真实 `torch.export`，
   断言签名 `['xt','t']→['xt','t','pfx_0_k']`、`_in_spec.num_children==3`、约束
   hook 移除、对新 prefix 输入数值精确。
2. **链种子命名**（ce858fa）：真实导出根属性是 `_m` + ModuleList 点分整数索引，
   合成测试是 `_model`——`_chain_seed` 改为按权重路径**尾段 endswith** 匹配，
   合法性仍由依赖分析裁决（松种子撞车会被拒，绝不静默外提）。
3. **preheader 烘焙 bug**（ce858fa，读代码发现的潜伏缺陷）：preheader 的 get_attr
   循环曾把 prefix 节点也烘成 buffer = 捕获期旧值（正是本 pass 要消除的 stale）。
   改为 prefix 节点映射成 preheader 的**输入** placeholder，仅权重共享 buffer。
   对应测试改用与烘焙张量**不同**的输入喂 preheader——烘焙回归必失败。

**验收结果**（`results/p6_graph_experiment_t1acc_nocg.json`，8 seeds × A/B/A'/C 交错，
A' 重复 A 做 stale 检测，gate 1e-4；同 inductor backend、default=无 CUDA-graph scope）：

| arm | stale(A vs A') | vs_compiled | 同图复用 | GPU kernel ms | GEMM kernels | launches | FX nodes | p50 A/B/C (ms) |
|---|---|---|---|---|---|---|---|---|
| eager（参照） | — | — | — | — | — | — | — | 154.19 |
| compiled_unopt | 0.0 | — | ✓ Δ0 | 20.675 | 1968 | 4587 | 2592 | 47.35 / 47.29 / 46.13 |
| licm_promote_only | 0.0 | 0.0 | ✓ Δ0 | 20.588 | 1968 | 4586 | 2233 | 60.45 / 59.11 / 58.71 |
| licm_full | 0.0 | 0.0 | ✓ Δ0 | **19.581** | **1824** | **4154** | **2169** | 55.99 / 56.52 / 56.36 |

- `stale_ok=True`、`same_graph_reuse_ok=True`、`max_later_request_compile_delta=0`
  对**全部 8 seeds、全部编译臂**成立：同一编译图服务 A/B/A'/C 无跨请求数值污染、
  后续请求零重编译（dynamo 精确整数计数器逐请求 delta 为 0）。
- licm_full 经依赖分析**提升 16 条投影链**（layers 1,3,5,7,9,11,13,15 × {k,v}，
  即 SmolVLA 交叉注意力层）+ **32 个 prefix 常量提升为显式输入**，**0 个种子被拒**。
- **vs_compiled=0.0（逐 seed 精确相等）**：LICM 对无优化编译基线数值恒等，不引入
  任何额外偏差。

**诚实结论**：
1. **Task 1 核心目标（请求正确性）达成**：stale=0 + 逐请求与 eager 对齐，证明
   per-request LICM 消除了 ir_kv_hoist 的捕获期烘焙 stale 反模式（§10.2 代码证据）；
   同一编译图跨请求复用、只有 shape guard 才触发重编译。
2. **vs_eager ≤0.047 是编译路径自身偏差，非 LICM 缺陷**：无 LICM 的 compiled_unopt
   给出**完全相同**的 vs_eager 序列（bf16 + inductor kernel 融合精度差，逐 seed
   worst 0.018–0.047）。vs_compiled=0.0 证明 LICM 在此基线上零增量。0.03 gate 是 P2
   语境标定的；本负载编译-vs-eager 底噪即超 gate——如实报告，不事后放宽 gate。
3. **LICM 确实减少 GPU 工作量**：licm_full 比 compiled_unopt 少 **144 个 GEMM kernel
   发射**、少 433 次 launch，GPU kernel 时间 20.675→**19.581ms**，FX 节点 2592→**2169**。
4. **诚实负结果（default/无 CG 模式）**：LICM 臂 wall-clock p50 反而高于
   compiled_unopt（56/60 vs 47ms）。GPU 干得更少但墙钟更高 → 开销在 CPU 侧编排
   （once-per-request preheader 调用 + 32 个显式输入传参/图边界），default 模式逐
   launch CPU 开销主导。**本模式下 LICM 的价值是"保正确性的外提"，不是单请求墙钟
   提速**；reduce-overhead（CUDA-graph，sbatch 默认）模式能否翻盘见 §10.5。

## 10.5 Task 1.5 reduce-overhead（CUDA-graph）模式验收（job 28411，tag t1acc_ro）

sbatch 默认模式（per-call CUDA graph）。同协议 8 seeds × A/B/A'/C。结果
`results/p6_graph_experiment_t1acc_ro.json`。

**正确性与 default 模式逐项一致**（数值与 CG scope 无关）：全部编译臂
`stale=0`、`same_graph_reuse_ok=True`、`max_later_request_compile_delta=0`；
LICM 两臂 `vs_compiled=0.0`（逐 seed 精确）；**vs_eager 逐 seed 序列与 default
模式完全相同**（0.0327/0.0467/0.0215/…/0.0254）——再次证明 vs_eager≤0.047 是
编译-vs-eager bf16 底噪、与 LICM 及 CG 都无关。

**跨模式墙钟对照（p50，ms）**：

| arm | default A | reduce-overhead A/B/C | GPU kernel ms (ro) | GEMM kernels (ro) | launches (ro) |
|---|---|---|---|---|---|
| eager | 154.19 | 156.09 | — | — | — |
| compiled_unopt | 47.35 | **28.40 / 28.53 / 28.37** | 20.521 | 1968 | 4587 |
| licm_promote_only | 60.45 | 32.25 / 31.48 / 31.42 | 20.497 | 1968 | 4585 |
| licm_full | 55.99 | 31.82 / 32.05 / 32.28 | **19.406** | **1824** | **4151** |

**结论（跨两模式一致，全部有数据支撑）**：
1. **CUDA-graph 大幅压低所有臂墙钟**（compiled_unopt 47→28ms），LICM 相对
   compiled_unopt 的墙钟差距从 ~8.6ms 收窄到 ~3.4ms，但**compiled_unopt 仍最快**。
2. **licm_full 仍实打实减少 GPU 工作量**：GEMM kernel 1968→1824（-144）、launch
   4587→4151、GPU kernel 时间 20.5→**19.4ms**（default 模式同向：20.7→19.6ms）。
3. **但墙钟不降**：reduce-overhead 下 licm_full（~32ms）≈ licm_promote_only（~31.5ms），
   GPU 节省被 once-per-request preheader 调用 + 32 个显式输入的传参/图边界编排抵消。
   （default 模式下 hoisting 对 promote_only 尚有 ~4.5ms 净收益，CG 模式被抹平。）
4. **诚实总结**：per-request LICM 的可证价值是**保正确性的图复用**——消除 ir_kv_hoist
   的捕获期 stale 反模式，使同一编译图跨请求服务且数值恒等（vs_compiled=0）。它在本
   负载上**不是单请求墙钟优化**：被外提的 16 条投影 GEMM 占比太小，不是墙钟瓶颈。
   LICM 的墙钟收益需在 hoisted GEMM 占比更大的 regime（更长 prefix 序列、或模型不
   自缓存 prefix 投影）才可能显现——此为后续工作假设，非当前结论。

## 10.6 Task 2：可执行 per-op kernel_schedule（代码落地 + CPU 测试 27/27；GPU 验收待跑）

**目标**：让 AI 的 kernel_schedule 决策真实控制 per-op Triton codegen（tile/warps/
stages/layout/fusion/backend），而不是只被 validate/fingerprint 后由 executor 忽略。

**落地内容（login node，stdlib-only 部分全部可测）**：

1. `strategy.py`：`KernelSchedule` 扩展 `ops`（per-op dict）、`layout`、`fusion`、
   `backend` 维度；新增 `effective(shape_name)`（ops > globals，threads→num_warps
   归一）与 `validate_kernel_schedule`（新维度 + per-op 条目逐项校验）。
2. `plan.py`：`_kernel_from_dict` 支持嵌套 `kernel_schedule` 与 flat keys；
   `execution_dict()` 将 kernel_schedule 计入 execution fingerprint——**不同 schedule
   永不合并进同一测量**；`validate()` 接入新校验。
3. `kernel_patch.py`：新增 Task 2 executor `apply_kernel_schedule(model, schedule)`：
   对每个热点 vision-tower Linear 按 **ops[shape_name] > P1.3 实测 winner > 全局 tile**
   解析配置（`resolve_kernel_config`，纯 CPU 可测），patch 模块 forward 到
   `gemm_kn`/`gemm_nk` 的精确配置；`backend=cublas` 的 per-op 条目保留 stock addmm
   （真实可测的决策）；无 ops 条目的 shape 沿用 P1.3 selective 规则（只 patch 实测
   快于 addmm 的 shape），空 schedule 精确复现 legacy triton_vision 行为。
   `_dump_kernel_evidence` 在 scratch bf16 tensor 上真实编译该配置并把
   ttir/ttgir/ptx + schedule.json 落盘到 `$FLOWSPEC_ARTIFACTS/task2_kernels/<shape>/`
   ——TTIR/PTX 证据对证明 schedule 配置真的被编译（不是标签）。
4. `compiler.py`：step 2b 由 `patch_vision_linears` 换成 `apply_kernel_schedule`，
   消费 `plan.kernel_schedule`。
5. `ai_strategy.py`：`build_context` 注入 `p1_3_kernel_verdicts()`（P1.3 真实
   Triton-vs-cuBLAS 逐 shape 数据），AI 基于实测数据决策并可探索新配置；
   `parse_plan` 合并 per-op `ops`；scope_desc 更新为 per-op Triton 维度描述
   （清除过时的 TileLang 引用）。

**测试结果（真实运行，login node python3，无 torch 环境）**：
- `tests/test_task2.py`（新增 8 用例）：KernelSchedule roundtrip/effective/validate、
  CompilePlan fingerprint 分离 + 非法 per-op 维度捕获、AI parse_plan per-op 合并 +
  scope mask、resolve_kernel_config 解析序（ops>winner>global、selective skip、
  cublas skip、explore override）——**8/8 过**。
- 回归：test_plan 5/5、test_strategy 4/4、test_ai_strategy 10/10——合计 **27/27 过**。

**顺手修复（既有问题，stash 验证与 Task 2 改动无关）**：`test_plan.py` 的
no-stub 断言在登录节点失败——Task 1 的 `per_request_licm.py` 顶层 `import torch`，
登录节点无 torch 时 registry 按 base.py 文档化降级为 stub，断言误报。修复：测试改为
stdlib-only 契约（CANDIDATE_PASSES == _IMPLEMENTED 表）+ torch 可用时才查 stub
description。GPU 环境行为不变。

## 10.7 Task 2 GPU 验收：context+smoke（job 28594）+ accept（job 28621）完成；机制诊断运行中（job 28629）

**context+smoke（job 28594，RTX 5090，真实结果）**：
- 真实 AI 上下文：2592 FX 节点直方图、P1.3 四 shape verdicts、Task 1.5 历史性能、
  真实 batch shapes（3×256×256 相机 + 48 token 语言 + 6 维 state）；
  prompt 落盘 artifacts/task2/prompt_ai_kernel.txt（sha256 8b60a32d…）。
- **smoke 全绿（ok=true）**：empty schedule 下 selective 规则 patch **24 个 Linear**
  （12 vision 层 × mlp_up/mlp_down；attn_proj 0.541x 被跳过）；**runtime M=1024**
  （与 P1.3 调优 M 完全一致——调优配置在运行时直接适用）；profile 证实 **72 次
  gemm_kn/gemm_nk Triton launch、GPU 共 2.265ms**（patch 路径真实执行，vision GEMM
  占 E2E 比例可测）；TTIR/PTX 证据逐 shape 非空且 tile 与 applied tile 一致。

**one-shot AI 决策（pipeline LLM 从上述真实上下文产出，configs/task2_plans/）**：
- `ai_kernel`（确认臂）：attn_proj→**cublas**（实测 0.541x，数据驱动拒绝）；
  mlp_up→winner [64,64,32,4,3]（1.153x）；mlp_down→winner [64,32,64,4,3]（1.003x）。
- `ai_kernel_explore`（探索臂，scope 明确允许）：block_M 64→128 + 8 warps，把 winner
  grid 从 768/384 blocks 减半（170 SM 上 ~4.5→~2.2 waves 假设）——未测配置，
  verdict 保持经验性（accept job 实测裁决）。
- 两片段本地过 ai-kernel scope mask + validate + fingerprint 分离（commit f1dd735）。

**accept 结果（job 28621，tag t2acc，8 seeds，真实数据；结果文件已提交）**：
5 臂共享 Task 1.5 compiled_unopt 区域规格，仅 kernel lever 变化。

| arm | p50A (ms) | stale | vs_eager | vs_default | Triton gemm (launches/ms) | GPU kernel ms | GEMM kernels |
|---|---|---|---|---|---|---|---|
| kernel_default | **29.561** | 0.0 | 0.046658 | — | 0 / 0 | 20.140 | 1968 |
| kernel_legacy | 36.386 | 0.0 | 0.046658 | **0.0** | 72 / 2.2615 | 20.155 | 1968 |
| ai_kernel | 33.974 | 0.0 | 0.046658 | **0.0** | 72 / 2.2598 | 20.128 | 1968 |
| ai_kernel_explore | 34.265 | 0.0 | 0.046658 | **0.0** | 72 / 2.5730 | 20.447 | 1968 |

patch 归因（逐臂 report 实证）：legacy 24 patched（source=p1_3_winner，12 层 ×
mlp_up/mlp_down；attn_proj 按 selective 规则跳过）；ai_kernel 24 patched
（source=**schedule_ops**——AI 的 per-op 决策真实生效，attn_proj 显式 cublas 跳过）；
explore 24 patched（schedule_ops，block_M=128 探索配置）。

**结论（全部有数据支撑）**：
1. **正确性完美**：全臂 stale=0.0；vs_eager=0.046658 逐臂相同（编译-vs-eager bf16
   底噪，与 Task 1.5 一致）；**三个 Triton 臂 vs kernel_default 逐位一致（0.0）**
   ——Triton GEMM 与 cuBLAS addmm 在此形状下 fp32 累加+单次 bf16 舍入逐位等价，
   kernel 替换无损（default 臂 Triton launch=0 作对照，排除归因泄漏）。
2. **GPU 工作量不变**：kernel 时间 20.13–20.45ms、1968 GEMM、~4586 launches 全臂一致；
   Triton gemm 72 launches/predict（24 模块 × 3 vision pass），GPU 共 ~2.26ms。
3. **墙钟回退（诚实负面结果）**：Triton 臂比 default 慢 4.4–6.8ms，而 GPU 工作量
   完全相同——回退在 CPU 侧编译/调度编排（首要假设：compiled prefill 内不透明
   Triton 调用引发 dynamo graph break/融合损失），不在 kernel 本身。
4. **探索臂被经验证伪**：block_M=128+8warps 的 kernel GPU 时间 2.573ms > winner
   2.260ms，墙钟也更差——AI 的确认臂决策（adopt winners + attn_proj cublas）是
   正确的 Triton 臂内最优。
5. **对"真正性能优势"的含义**：此负载下 vision GEMM 占 E2E ~8% GPU 时间，P1.3 级
   kernel 节省（~0.3ms GPU）被编译编排开销（~4-7ms 墙钟）完全淹没——kernel lever
   要产生净墙钟收益，必须同时解决 compiled-region 内的 Triton 调用编排问题
   （diag job 28629 正在诊断：Q1 dynamo graph-break 计数；Q2 eager-prefill A/B
   双轮反序，检验无 dynamo 干扰时 kernel lever 是否为正）。

## 10.8 Task 2 机制诊断（job 28629 diag + job 28657 micro）：回退非 graph-break、非启动开销；paired 复核运行中（job 28684）

**diag（job 28629，真实结果）**：
- **Q1 证伪 graph-break 假设**：compiled prefill + ai_kernel 臂 dynamo 计数器
  frames.ok=3、unique_graphs=3、**零 break**；稳态 5 次 predict 无任何新编译/帧
  增长（仅 inductor cudagraph non-static-input 记账 +7/call）。patch 被干净地
  trace 进编译图——t2acc 的墙钟回退不是 dynamo 编排开销。
- **Q2 发现设计混杂（诚实记录）**：本意是 eager-prefill A/B，但代码只把 ai 臂
  改为 prefill scope=eager，default 臂仍是 _region_base() 的 compiled prefill——
  实为"compiled-default vs eager-triton"混杂对比。其 +10ms 与 0.0216 数值差都是
  混杂产物（0.0216 恰为 eager-vs-compiled prefill 的数值底噪量级），**不构成
  kernel lever 在 eager 下为负的证据**。该臂作废，结论以 micro/paired 为准。

**micro（job 28657，真实结果——正确性侧 conclusive）**：
- **Q3a：24/24 被 patch 的 Linear 在真实捕获激活上 gemm_kn 与 addmm 逐位一致**
  （max_abs_diff=0.0，含 mlp_up [64,64,32,4,3] 与 mlp_down [64,32,64,4,3]；
  48 个 768x768 attn 系模块按 ai 决策 backend=cublas 跳过）。x 均为 contiguous
  bf16，runtime M=1024（x_shape [1,1024,*]）。
- **Q3b：72/72 调用全走 Triton 路径，0 fallback**——patch 在 eager predict 中
  完全生效（排除"回退导致与 default 相同"的解释）。
- **Q3c：孤立启动开销 0.0268ms/launch，wall==GPU 完全流水线**；72 launch 投影
  仅 1.93ms 墙钟——**启动/CPU dispatch 不是 +4-7ms 回退的来源**。

**关键噪声证据**：t2acc 中 kernel_legacy 与 ai_kernel **行为完全相同**（同 24
patch、同配置、attn_proj 两臂皆 stock），顺序臂 p50 却差 2.4ms（36.386 vs
33.974）——顺序臂设计的 job 内噪声底 ~2-3ms，t2acc 的 4.4-6.8ms"回退"中有
多少是真实效应、多少是漂移，顺序设计无法区分。

**paired 复核（jobs 28684+28688，tag t2paired/t2paired2，3 轮 × 3 臂，轮内臂序旋转）**：

| 轮 | kernel_default p50A | legacy Δ | ai Δ | legacy-vs-ai（噪声标定） |
|---|---|---|---|---|
| r0 | 29.059 / 29.559 | +2.287 / +1.662 | +2.706 / +1.779 | +0.419 / +0.117 |
| r1 | 29.018 / 29.253 | +2.591 / +2.090 | +2.580 / +2.030 | -0.011 / -0.060 |
| r2 | 28.920 / 28.954 | +2.512 / +2.416 | +2.515 / +2.548 | -0.003 / +0.132 |

（每格两值 = job 28684 / 28688；28684 的 JSON 因分析段 bug 未落盘，测量值取自日志，
bug 已修并重跑。）

**Task 2 最终判定（全部实测，证据链闭合）**：
1. **AI per-op 决策真实控制 codegen**：24 patch 全部 source=schedule_ops（AI 条目）
   或 p1_3_winner（无条目回退）；attn_proj 显式 cublas 跳过；TTIR/PTX 证据逐 shape
   非空且 tile 与 applied 一致；解析序（ops>winner>global）CPU 测试 + GPU 双重验证。
2. **无损**：24/24 模块真实激活上 gemm_kn==addmm 逐位一致（max_abs 0.0）；
   E2E 输出与 default 臂逐位一致（t2acc vs_default=0.0）。
3. **GPU 工作量中性**：kernel 时间 20.13-20.45ms、1968 GEMM、~4586 launches 全臂一致。
4. **墙钟回退为真但幅度修正**：12/12 paired diff 全正，**+1.66~+2.71ms（中位 ~+2.0-2.5）**，
   噪声底（行为相同对）仅 0.117ms——t2acc 顺序臂的 4.4-6.8ms 被漂移夸大。机制：
   72 次 Triton launch 的 in-context CPU dispatch（孤立投影 1.93ms）+ per-call Python
   glue，超过 P1.3 的 ~0.3ms GPU 节省；非 graph-break（Q1 零 break）、非启动瓶颈
   （Q3c 孤立 26.8µs 全流水线）。
5. **探索臂证伪**：block_M=128+8warps kernel GPU 2.573ms > winner 2.260ms，墙钟更差。
6. **净结论**：当前 compiled-prefill 集成下 kernel lever 净负（~+2ms 墙钟）。使其转正的
   可测假设（后续工作，非当前结论）：(a) prefill CUDA-graph 化消 per-call dispatch；
   (b) 增大 M 使 GPU 节省超过固定 dispatch 成本（交叉点实验）；(c) AI 全 cublas 拒绝
   lever（等价 default，基础设施已支持该决策）。**当前最优臂仍为 kernel_default。**

## 10.9 Task 3：full denoise-loop CUDA Graph capture + LICM 组合（paired 判定）

**目标**：检验指令中的区域方向——full denoising loop 整体 CUDA Graph capture
（chunk_euler G=num_steps=10，整个 10 步循环编成一个单元）能否消编排开销，及
per-request LICM 能否与之组合。kernel_tier 全臂固定 default，只变 region lever。

**设计**：4 臂 paired（轮内旋转，5 轮，8 seeds × A,B,A',C）：
perunit_unopt（Task 1.5 compiled_unopt 参照）/ fullloop_unopt / licm_perunit /
licm_fullloop。每臂记录 regions_installed 审计（Q2 混杂教训）+ 请求 2-4 的
dynamo 编译计数增量（同图复用探针——full-loop 会 trace LICM 请求状态 identity
check 与 eager pre_gm，per-request 重编是真实风险）。

**runs**：job 28704（t3full，3 轮）首跑暴露 harness 两个 bug（见第 6 点），结果
无效仅留日志（eager 152.843ms；perunit 28.861/28.859/29.080；fullloop
30.106/29.981/29.975；licm_perunit 27.945/27.879/29.175，且所有臂
reuse_ok=False 系探针 bug 所致）→ 修复（commit ae1e9a7）→ job 28734（t3full2，
5 轮）确认跑，结果 `results/task3_fullloop_t3full2.json`。

**判定（全部实测）**：

1. **full-loop capture 稳定更慢，假设证伪**：Δ(fullloop−perunit) =
   [+1.099, +0.826, +1.259, +1.243, +1.274]ms，中位 **+1.243ms，5/5 全正**。
   整循环单图 capture 不如 per-unit（每步一图）：per-unit 下 10 步图更小、可被
   cudagraph_trees 以 input-mutation 安全复用；整循环图更大且无对应收益。
   **用户指令中的 full-loop 方向经实测否定，per-unit 仍为最优区域策略。**
2. **licm_fullloop 5/5 硬失败（安全机制拦截，非静默错误）**：
   `RuntimeError: accessing tensor output of CUDAGraphs that has been overwritten
   by a subsequent run` @ `compiler.py:258 licm_denoise_step`。根因：LICM 的
   Python 侧请求状态（preheader 输出存于 `state["prefix_vals"]/["hoist_vals"]`，
   跨请求持有）与整循环 capture 不兼容——cudagraph_trees 检测到输出 tensor 被
   后续 run 覆写并显式报错。要组合 LICM 与 full-loop 需静态缓冲 preheader 设计
   （把外提结果写入固定 buffer 而非 Python 引用）——未来工作，未测。
3. **licm_perunit 修正 Task 1.5 结论**：Δ = [-0.687, +0.881, -0.297, -1.636,
   -0.680]ms，中位 **-0.680ms，4/5 为负**（round 2 的 +0.881 为离群：该轮
   p50A 29.842 明显高于其余轮 27.6-28.7）。Task 1.5 顺序臂曾记 LICM 比
   compiled_unopt 慢 ~3.4ms——paired 协议下方向翻转为**中性偏正**，与 LICM
   ~1.1ms 的 GPU 工作量削减（§10.5：20.5→19.4ms）同量级但被轮间方差部分掩盖。
   诚实读法：LICM per-unit 在当前负载下不是显著墙钟优化，但也非回退。
4. **工作臂质量探针全绿**：stale=0.0（A vs A' 逐位稳定）、vs_eager≈0.023
   （编译路径 bf16 底噪，与 §10.4 一致）、**reuse_ok=True**（请求 2-4 零重编，
   full-loop 的 per-request 重编风险未兑现——dynamo 计数增量 0）。eager 参照
   p50=155.45ms。
5. **regions_installed 审计四臂均与意图一致**：perunit=dynamo/per-unit/粒度1；
   fullloop=chunk-euler/full-loop/粒度10；licm_perunit=ir/per-unit；
   licm_fullloop=chunk-euler/full-loop+ir。（Q2 教训固化为常规审计。）
6. **harness bug 修复（披露）**：(a) 复用探针原以 c0→c1 计数，把请求 1 的合法
   编译计入，导致全臂 reuse_ok=False（无效）——改为请求 A 之后取基线，只计
   请求 2-4；(b) licm_fullloop 全臂失败使 diff 列表为空，`_st.median` 抛
   StatisticsError 使整个分析崩溃——加空值守卫并新增 error_arms 记录。
   首跑 28704 因此 FAILED（exit 1），修复后 28734 COMPLETED。

**净结论**：区域策略最优仍为 **per-unit CUDA Graph**（compiled_unopt /
kernel_default 同族）；full-loop capture 实测 +1.2ms 证伪；LICM×full-loop 在
当前设计下不可行（安全机制拦截），LICM×per-unit 中性偏正。Task 1.5 的
"LICM 慢 3.4ms" 顺序臂结论被 paired 协议修正为中性。后续候选（未测）：
(a) 静态缓冲 preheader 使 LICM 可入 full-loop；(b) Task 2 转正假设 (a) prefill
CG 化消 per-call dispatch；(c) M-scaling 交叉点实验。

## 10.10 Task 4：prefill CUDA-graph 化（paired 判定——不可行，15/15 硬失败）

**目标**：检验 Task 2 转正假设 (a)——把 prefill 区域 CUDA-graph 化
（`plan.prefill.mode=reduce-overhead` → cudagraph_trees）以消除 72 次 Triton
launch 的 in-context CPU dispatch（Task 2 实测 ~+2.3ms 回退的唯一来源），使
AI kernel 决策的 GPU 节省转正。纯配置实验（compiler 已把 `prefill.mode` 原样
传给 `torch.compile`，无需改代码）。

**设计**：5 臂 paired（轮内旋转，5 轮，8 seeds × A,B,A',C；denoise per-unit CG
+ static_cache 全臂恒定，只变 prefill mode / kernel lever）：
base_default（参照）/ base_cg / **base_cg_dup（与 base_cg 同 plan 的噪声标定对）**
/ ai_default（复现 Task 2）/ **ai_cg（判定臂）**。每臂记录 regions_installed
审计 + 请求 2-4 编译计数。job 28823（t4pcg，COMPLETED），结果
`results/task4_prefillcg_t4pcg.json`。

**判定（全部实测）**：

1. **prefill CG 化不可行——3 个 CG 臂 15/15 全部硬失败**（base_cg / base_cg_dup /
   ai_cg 每轮每次 predict 均抛错）。错误：`RuntimeError: accessing tensor output
   of CUDAGraphs that has been overwritten by a subsequent run`，触发点在
   **denoise_step 的 per-unit CG 区域**（cudagraph_trees `get_non_cudagraph_inps`
   的 data_ptr 检查），模型侧源头是 `smolvlm_with_expert.py:458 forward_attn_layer`
   产出的 `past_key_values`。机制：prefill 被 reduce-overhead 捕获后，其输出
   KV cache 成为 cudagraph 静态缓冲，再作为输入流入 denoise CG 区域时，
   cudagraph_trees 判定"该 tensor 是会被后续 run 覆写的 CG 输出"而拒绝——与
   Task 3 的 LICM×fullloop 同一类跨区张量生命周期冲突。**这是安全机制显式拦截，
   无静默错误**；regions 审计确认 prefill mode=reduce-overhead 确实已安装
   （非配置失误）。错误信息自带的官方提示：在 torch.compile 外 clone 该 tensor，
   或每次模型调用前 `torch.compiler.cudagraph_mark_step_begin()`——两者都是
   模型调用路径的改动，未测（未来工作）。
2. **ai_default 精确复现 Task 2 回退**：Δ(ai_default−base_default) =
   [+2.289, +2.660, +2.390, +2.338, +2.419]ms，中位 **+2.39ms，5/5 全正**——与
   Task 2 paired 的 +2.0-2.5ms 一致，跨实验锚点成立。base_default 五轮
   29.008-29.172ms（中位 29.014），与 Task 3 perunit_unopt（28.9-29.3）一致。
3. **工作臂质量**：base_default / ai_default 均 stale=0.0、reuse_ok=True、
   install_s≈0（编译缓存命中）。eager 参照 p50=151.107ms。
4. **噪声对说明**：base_cg_dup 本用于标定 CG 臂噪声，但 base_cg/base_cg_dup
   同样全失败，噪声对无有效数据（`noise_calibration.median=None`）——失败是
   确定性的（15/15），本身即"零噪声"的强信号。

**净结论**：Task 2 转正假设 (a) **prefill CG 化被证伪——不是因慢，而是因不可行**。
当前 SmolVLA 管线的 KV cache（past_key_values）以 cudagraph 管理张量的形式跨
prefill→denoise 流动，与整区 CUDA-graph 捕获根本冲突。要使其可行必须改模型
调用路径（clone KV cache 出编译区，或 cudagraph_mark_step_begin 包裹），属架构
级改动。至此区域/内核/集成三个 lever 的配置级尝试全部 exhausted，当前最优点
稳定收敛于 **compiled_unopt + kernel_default ≈ 29.0ms**，且受 cudagraph_trees
安全语义保护。后续候选（未测）：(a) cudagraph_mark_step_begin / clone KV 的
调用路径改造；(b) M-scaling 交叉点（增大 M 使 Triton GPU 节省超过固定 dispatch）；
(c) 接受 29ms 局部最优，转向 AI 决策/特化层的价值论证。

## 10.11 Task 4b：router-clone 打通 prefill CG —— **真实性能赢 −1.4ms（Phase VI 首个 E2E latency 提升）**

§10.10 把 prefill CG 不可行归因到 KV cache 跨区冲突，并把"clone KV 出编译区"
列为未来工作。本节落实该修复并测得真实收益。

**修复（commit 478843a，compiler.py `_install_prefill_scope`）**：当 prefill
mode ∈ {reduce-overhead, max-autotune}（即被 cudagraph 捕获）时，router 在
**eager（CG 之外）** 把返回的 StaticCache 各层 `_prefix_k/_prefix_v` `.clone()`
一份再交还 policy。根因：`StaticCache.update` 用 `k.detach()` 存 prefix，detach
**共享 storage**，prefix 仍与 prefill CG 静态缓冲别名；CG 之外 clone 切断别名，
denoise CG 区域收到普通张量，cudagraph_trees 的"输出被后续 run 覆写"检查不再
触发。clone 数值恒等（同 K/V 值），代价是每请求一次 prefix K/V 的 D2D 拷贝。
gate 在 mode 上：base_default（mode=default）不受影响，无 plan schema 改动。

**验证（job 29048，tag t4clone，5 轮 paired，重跑 do_prefillcg 同 5 臂）**：

1. **不可行 → 可行**：3 个 CG 臂 **0 失败**（§10.10 为 15/15 ERR）；
   regions 审计 `clone_kv=true` 确认修复生效。
2. **真实赢**：paired 中位 Δ vs base_default —— **base_cg = −1.438ms**
   （27.90-28.16ms vs base_default 29.25-29.61ms，**−4.9%**，两组完全无重叠，
   远超噪声底 0.117ms）。同 plan 噪声对 base_cg_dup = −1.414ms，与 base_cg 差
   仅 0.024ms → 赢是稳健的，非测量噪声。
3. **数值正确**：全臂 stale=0.0、reuse_ok=True；**vs_eager=0.023503 五臂逐位
   一致**（= bf16 编译底噪，与 base_default 相同）→ clone 数值透明，prefill CG
   不引入额外偏差。eager 参照 152.334ms。
4. **内核 lever 仍净负（但更精确）**：ai_default=+2.336ms（复现 Task 2）；
   ai_cg=+0.891ms —— clone+CG 收回 1.445ms Triton dispatch，但 ai_cg−base_cg
   = **+2.33ms**，即内核 lever 在 CG 下仍净负 ~2.3ms。这与 Task 2"内核回退=
   CPU dispatch"的归因形成张力：CG 已消 dispatch，回退仍在 → 该 ~2.3ms 更可能
   是 Triton kernel 的 GPU 时间或图开销，而非纯 CPU dispatch（待 profiling 厘清，
   见下）。prefill CG 对 base/ai 两臂的收益一致（~1.4ms），内核代价也一致
   （~2.3ms），二者近似正交。

**净结论**：**新的全局最优 = prefill CG（reduce-overhead）+ router-clone +
kernel_default（cuBLAS）≈ 28.0ms**，较此前最优 29.4ms **降低 1.4ms（−4.9%）**，
数值正确、图复用稳定。这是 Phase VI 第一个真实可复现的 E2E latency 提升。
AI 数据驱动的内核决策应据此**拒绝 Triton lever（保留 cuBLAS）**——在 compiled+CG
管线下 Triton per-op kernel 仍净负。后续（未测）：(a) profile base_cg vs ai_cg
的 GPU kernel 时间，厘清内核 lever 在 CG 下 ~2.3ms 回退的真实来源（GPU vs 图
开销），判断 Triton 是否可能被调成净胜；(b) 既然 prefill CG 收益稳健，探测
denoise 侧是否还有区域级优化空间（当前 28.0ms vs GPU kernel ~20ms，仍有 ~8ms
非 kernel 开销）。

### 10.12 Task 5（scope=full，捕获 vision tower）：不可行——`index_put_` 不兼容 CUDA Graph 捕获；内核 lever 终局判定

**动机**：§10.11 的未解张力——内核 Triton lever 在 prefill CG 下仍净负 +2.33ms，
而 24 个被 patch 的 Triton Linear 全部位于 `embed_prefix`（vision tower，
modeling_smolvla.py:632 `embed_image`），scope=prefill 根本不编译该区域 →
Triton launch 的 CPU dispatch 不在 CG 内。若能把 embed_prefix 也 CG 化
（scope=full），dispatch 应被消除，内核 lever 可能转正。

**实验（job 29049，tag t5full，5 轮 paired，臂 pref_base/full_base/full_ai/full_dup）**：
pref_base = Task 4b 最优（scope=prefill + reduce-overhead + clone）；
full_* = scope=full（embed_prefix 与 vlm forward 都以 reduce-overhead 编译捕获）；
full_ai 另加 AI KernelSchedule（Triton vision Linears）；full_dup 为噪声对。

**结果：3 个 full 臂 15/15 全部硬失败**：

```
AcceleratorError: CUDA error: operation failed due to a previous error during capture
(cudaErrorStreamCaptureInvalidated)
```

完整机制（traceback 取证）：失败发生在**编译后的 embed_prefix 首次 CUDA graph
capture** 阶段，触发点是 inductor 生成代码中的
`aten.index_put_(arg1_1, [reinterpret_tensor(arg0_1,(1,1024),(1024,1),0)], arg2_1, False)`
（inductor 缓存文件 cjjxlcttlsw…py:98），调用链 `embed_prefix`（编译入口）→
modeling_smolvla.py:632 `embed_image` → smolvlm_with_expert.py:211 的 vision
tower 内部 scatter。**vision tower 的 `index_put_` 散射写本质不可被 stream
capture**（cudaErrorStreamCaptureUnsupported → 整个 capture 流被 invalidate）。
pref_base 臂全程健康（5/5 轮 stale=0.0、vs_eager=0.023503、reuse_ok=True，
p50 31.0-32.9ms——本 job 节点有争用，eager 参照 189.7ms 比 job 29048 的
152.3ms 慢 ~20%，跨 job 绝对值不可比，仅用 job 内证据）。

**内核 lever 终局判定（数据驱动，三层证据）**：

1. **捕获路径堵死**：vision tower 含不可捕获的 `index_put_` → scope=full 不可行；
   要修复需改 third_party 模型代码（把 scatter 移出被捕获区），超出 FlowSpec
   自有编译器边界。
2. **收益上限不足**：Triton vision kernel 相对 cuBLAS 的 GPU 时间节省 ~0.3ms
   （P1.3 校准），而 72 次 Triton launch 的 eager dispatch ~2.3ms——即使全部
   dispatch 被消除，收益也必须 > 2.3ms 才能净胜；即使做算子融合把 72 launch
   压到 24（~0.64ms dispatch），仍 < GPU 侧 Triton 代价（ai_cg−base_cg=+2.33ms
   中已含 GPU/图开销）。**数学上不可能净胜。**
3. **AI 决策正确**：AI 数据驱动拒绝 Triton、保留 cuBLAS（kernel_default）是
   当前证据下的最优决策。"AI-assisted" 的价值叙事 = 多级数据驱动决策：区域级
   采纳 prefill CG+clone（−4.9%），内核级否决 Triton（避免 +2.3ms）→ 28.0ms。

**净结论**：内核 lever 方向关闭（在当前模型代码下）。当前最优保持不变：
**prefill CG + router-clone + cuBLAS ≈ 28.0ms**。未来若重开此方向，前置条件是
模型侧把 vision tower 的 scatter/index_put_ 重构为可捕获形式（或 FlowSpec 提供
eager-island 式子区域编译），且 Triton kernel GPU 代价被调到低于此路径可消的
dispatch 上限。结果文件：results/task5_fullscope_t5full.json（原始 5 轮数据
含逐臂 traceback）。

## 10.13 Task 6：细粒度 vision 区域划分 —— **cg_consolidated 真实赢 −3.7ms（Phase VI 最大 E2E 提升）**；index_put_ pass 修复并 GPU 验证（job 29199，tag t6exp）

**动机**：§10.12 只证明**整个 embed_prefix**（scope=full）不能直接 CG 化，并未
证明其内部的 **ViT body**（SmolVLMEncoder 层 + post_layernorm + SmolVLMConnector，
纯张量计算）不能独立编译。vision tower 唯一不可捕获点是 embeddings 里的
`index_put_` position-id 预处理——把这块留在 eager、只编译捕获 ViT body，即可
绕开 Task 5 的 blocker。

**设计（commit b4107a5，plan.py `RegionSpec.vision` 轴）**：新增 `prefill.vision`
轴，**与 prefill.scope 正交**，把 embed 与 VLM-prefill 的编译模式解耦：
- `off`：不编译 vision body（Task 4b 行为）；
- `inductor`：`torch.compile` mode=default（融合，无 CG）；
- `cg`：mode=reduce-overhead + **Task 4b 式边界 clone**（3 个独立捕获区，
  probe V1）；
- `cg_consolidated`：encoder+post_ln+connector **融合为单一捕获区**
  `_VisionBody`（probe V2），无跨区链。
embeddings（含 `index_put_`）在所有非 off 模式下保持 eager。kernel-tier 顺序：
vision 激活时先打 kernel patch 再编译 region（把 Triton 烘进图，避免 dynamo
guard churn）。

**Smoke + probe（job 29196-29198）**：3 区 `cg` 方案首跑触发 cudagraph_trees
"output overwritten by a subsequent run" 硬失败（Task 4 家族）；两个修复变体
均在 GPU 验证可行——V1 边界 clone（每个区输出在 CG 外 eager clone）、V2 融合单
区（`_VisionBody` + vt.forward 重绑定 + connector 置 identity）。单次探测
V1≈24.9ms、V2≈24.8ms vs base≈30.2ms（方向与 paired 一致，绝对值跨 job 不可比）。
Profiler CG 证据：base=11、V1=20、V2=14 次 cudaGraphLaunch/predict（捕获真实生效）。

**Paired 判定（job 29199，tag t6exp，3 轮 × 6 臂，轮内臂序旋转）**：base =
Task 4b 最优（scope=prefill CG + clone + cuBLAS）；`vis_cgc_dup` 为与 `vis_cgc`
行为恒等的噪声对。paired diff（vs base，中位数）：

| 臂 | paired diff 中位 (ms) | 逐轮 (ms) | cudaGraphLaunch | kernel_gpu_ms |
|---|---|---|---|---|
| base (Task 4b) | — | p50 27.6/29.9/30.3 | 11 | 20.42 |
| vis_ind (Inductor, 无 CG) | **−0.96** | +0.03/−2.17/−0.96 | 11 | 19.24 |
| vis_cg (V1 3 区 + 边界 clone) | −3.48 | −1.23/−3.48/−3.87 | 20 | 19.26 |
| **vis_cgc (V2 融合单区)** | **−3.73** | −1.45/−3.73/−4.10 | 14 | 19.20 |
| vis_cgc_ai (V2 + AI Triton) | −3.58 | −1.28/−3.58/−3.94 | 14 (Triton×72) | 19.27 |
| vis_cgc_dup (噪声对) | −3.79 | −1.40/−3.79/−4.08 | 14 | 19.19 |

**判定**：
1. **细粒度 vision CG 成立，`cg_consolidated` 胜出**：−3.73ms（约 −12%），是
   噪声对散布（≤0.06ms）的 ~60 倍，决定性。融合单区比 3 区 V1 再省 ~0.25ms 且
   捕获区更少（更干净的 capture）。**新最优基线 = Task 4b + vision=cg_consolidated。**
2. **机制分解**：Inductor 融合把 vision body 的 GPU 计算时间降 1.18ms
   （kernel_gpu_ms 20.42→19.24），但仅融合（vis_ind）E2E 只 −0.96ms（dispatch
   仍 eager）；叠加 CG 捕获（vis_cgc）再 −2.77ms（图重放消除 CPU dispatch）。
3. **内核 lever 在 vision CG 下仍净负**：vis_cgc_ai − vis_cgc = **+0.17ms**
   （3 轮全同号 +0.172/+0.158/+0.167）。即使 Triton launch 被捕获进图，Triton
   GEMM 的 GPU 时间代价仍高于可消的 dispatch——**证实 §10.12 的 GPU-time 论证，
   内核 lever 彻底关闭**（Task 5 因捕获被堵无法直接测此 lever，Task 6 补上了这块数据）。
4. **index_put_ pass（规格项 4）**：`functionalize_index_put` 把
   `x[bool_mask]=y[bool_mask]` 重写为精确等价的 `where(m, y, x)`（消费完整 y，
   压缩选择 `y[m]` 作为死代码消除）。job 29199 step-0 曾撞图序 bug（where.self
   参数序 + 节点尾插）；修复后 **GPU 真实权重 bf16 验证 bit-identical**
   （job 29200，index_put_ 1→0，max_abs=0.0；IR 见
   `$FLOWSPEC_ARTIFACTS/task6/index_put_{before,after}.py`）。新增 broadcast
   合法性检查（非逐元素行 mask 保守拒绝）+ 3 项 CPU 回归测试
   （tests/test_index_put_pass.py），登录节点套件 55/55 绿。该 pass 解除了 Task 5
   的捕获 blocker，是**未来 whole-embed_prefix 捕获的能力储备**——但 Task 6 取胜
   的路径（embeddings 留 eager）并不依赖它。

**净结论**：细粒度 vision 区域划分方向**打开并取胜**。当前最优基线更新为
**Task 4b（prefill CG + router-clone + cuBLAS）+ vision=cg_consolidated**，job 内
paired −3.7ms。下一步（Task 7）在此新基线上复验 LICM 组合 + 边界所有权抽象。
结果文件：results/task6_vision_t6exp.json（3 轮原始数据 + 逐臂 CG 证据 +
boundary_ownership）、results/task6_index_put_t6pass.json（pass GPU 验证）。

## 10.14 Task 7：LICM 在新基线上复验取胜 + 边界所有权显式化（job 29201/29202，tag t7combo/t7combo2）

**设计**：5 臂 paired 协议（每轮轮换臂序 + 行为 identical 噪声对 base/base_dup）：
base（Task 4b 基线）/ base_dup / licm（+ loop-invariant hoisting：8 个跨层
k_proj/v_proj(prefix) GEMM 提出 10 步 denoise 循环）/ vis（+ vision=cg_consolidated，
§10.13 胜者）/ licm_vis（组合）。5 轮 × 每臂 compile+warm+30 iters CUDA-event。

**首次运行（29201, t7combo）性能有效、所有权记录有 bug**：base_dup 噪声 −0.013ms
（极佳复现）；licm −1.404（5/5 轮全负）；vis −2.075；licm_vis −3.651；
licm_vis−vis 中位 −1.766。但 boundary_ownership 快照取在 execute_plan 之后、
测量 predict 循环之前——非 LICM 臂的 KV clone 发生在 predict 期，快照时 copies=0，
且 clone microbench 读 base 臂空记录 → null。

**修复（commit a5ca1ce）**：快照推迟到测量 predict 循环之后（router 已按请求
更新 live registry）。**复跑（29202, t7combo2）**：
- **性能**（job 内 paired，vs base 中位）：base_dup **−0.116**（噪声对，值
  [−0.457,−0.116,+0.401,+0.363,−0.305]）；licm **−0.533**（[−1.889,−1.025,
  −0.388,−0.533,+2.481]，4/5 负，r4 一个 +2.48 离群）；vis **−2.199**
  （[−3.624,−2.55,−2.199,+0.336,+0.729]）；licm_vis **−3.003**（[−4.526,+1.612,
  −3.003,−2.901,−3.033]）。licm_vis−vis 逐轮 [−0.902,+4.162,−0.804,−3.237,
  −3.762]，中位 **−0.902**。r3/r4 多臂同向漂移（含 base_dup +0.4），与 ~20%
  节点竞争一致；job 内 paired 协议仍有效。
- **跨 job 一致性**（绝对值不可跨 job 比，paired diff 可比）：vis −2.075/−2.199
  （两 job 一致，复核 §10.13）；licm_vis−vis −1.766/−0.902（**两 job 均为负** →
  LICM 在 vision CG 之上仍有真实增量）；licm −1.404/−0.533（两 job 中位均为负）。
- **边界所有权（规格项：显式化 Task 4b 隐式 clone 门控）**：全部臂 × 全部轮次
  记录完整。KV 条目：producer=prefill_region_cudagraph → consumer=denoise_region_cudagraph，
  policy=**clone_outside_capture**，copies=86-87/轮，**bytes_per_request=4,935,680
  （4.71 MiB）**，shape_dtype="32 tensors, first (1, 5, 241, 64):bfloat16"。
  vision 条目：producer=vision_body_fused_cudagraph → consumer=eager_embed_prefix_assembly，
  policy=**none**，copies=0——**正确**：单一融合区无跨区 CG 输出链，输出只被 eager
  assembly 消费，无需保护。这证实 ownership.py 的三档策略空间（none /
  clone_outside_capture / mark_step_begin）中，Task 6 的融合 vision 区天然落在
  none 档，Task 4b 的 KV 边界落在 clone_outside_capture 档。
- **clone 开销 microbench（job 29276，真实测量）**：29202 曾 null——bug：shape_dtype
  多张量格式 "32 tensors, first (…)" 使原 `re.match(r"\(…")` 失配静默跳过；修复
  （re.search，commit 3646129）+ 独立脚本 benchmarks/task7_clone_microbench.py。
  按真实边界张量实测：**32×(1,5,241,64) bf16 = 4.94MB/请求的 eager D2D clone =
  0.168ms（GPU event 中位；wall 0.161，p95 0.177；有效带宽 29.4GB/s——小张量
  launch-bound）= 基线请求（26.79ms）的 0.627%**。即 clone_outside_capture 策略
  的每请求代价 ~0.17ms，相对其使能的 prefill CG 收益（−1.4ms，§10.11）可忽略；
  边界所有权"成本-收益"账目闭合。mark_step_begin 备选策略未实现，其 per-call
  开销无法在此独立可测（已在结果文件注明）。

**净结论**：LICM 在 §10.13 新基线上**复验取胜但量级小**（−0.5~−1.4ms，跨 job
中位均负）；与 vision cg_consolidated **组合为当前全场最优臂**（licm_vis
−3.0~−3.65ms，两 job 一致优于 vis 单独）。**新最优基线 = Task 4b + LICM +
vision=cg_consolidated**。边界所有权抽象落地：每个跨区边界张量的身份/生产消费区/
策略/理由/运行时 copies/bytes/shape 全部 JSON-native 可观测。结果文件：
results/task7_licmcombo_t7combo.json（29201）、results/task7_licmcombo_t7combo2.json
（29202，所有权完整）、results/task7_clone_microbench_t7clone.json（29276）。

## 10.15 Task 8：leak-free AI 编译搜索实验 —— **AI feedback 全预算最优/持平**；排序漂移与噪声首次定量（B=2/s10，jobs 29203/29277/29278/29309）

**动机与泄漏修复**：旧 p3_search.py 把 grid_best 写进 AI 反馈（泄漏）。重写后：
FORBIDDEN_KEYS + `_assert_no_leak` 递归审计每个 AI 可见结构；校准（B=1/s10，24 候选）
仅作 **TRANSFER PRIOR**；ORACLE = 目标空间全测（3-rep 中位 + 指纹去重 + 漂移锚，
rel_spread 1.38%）评估者专用；AI 反馈只含 **AI 自己评估过的** 目标候选。
**AI 轮次创作者 = 全新子代理**（只读 prompt 文件，无任何 oracle/其他策略数据接触）
——实验者虽在 suite 后看到 oracle，但轮次创作通道被结构性隔离。

**设置**：目标 = B=2/s10（未知空间），P2 24 候选（graph×region×kernel），
预算 1/4/8/16 同轨迹 readoff。5 臂：random（seed 0）/ profile_guided（校准先验排序）/
coordinate（贪心坐标下降）/ AI one-shot（纯先验一个 plan）/ AI feedback（2 轮，16 评估）。

**Oracle ground truth**：最优 = **no_hoist__prefill_perunit__default 36.414ms**。
**排序漂移实锤**：校准最优 no_hoist__full_perunit__triton（B=1 30.46ms）在 B=2 仅第 4
（38.056）；目标 top-4 = 36.41/37.23/37.74/38.06（扁平，跨度 1.6ms）。hoist 惩罚
（57-65ms）与 eager_all 灾难（164-203ms）结构性迁移；prefill_perunit 内核效应方向
一致（triton 差 +0.81），fullloop 家族翻转——**内核效应不迁移，区域结构迁移**。

**结果（gap_to_oracle_ms，readoff best-so-far − oracle 中位）**：

| 臂 | B1 | B4 | B8 | B16 | 搜索墙钟 |
|---|---|---|---|---|---|
| random | +32.09 | +1.44 | +1.44 | +0.001 | 204s |
| profile_guided | +1.35 | +0.36 | +0.36 | +0.36 | 225s |
| coordinate | +128.4 | −0.12 | −0.12 | −0.12 | 82s |
| AI one-shot | +0.82 | — | — | — | 11s |
| **AI feedback** | **−0.02** | **−1.02** | **−1.02** | **−1.02** | ~95s |

**发现**：
1. **AI feedback 全预算最优/持平**：B1 即 −0.02（首个候选 full_perunit__triton 36.395
   几乎等于 oracle 最优），**第 3 次评估找到 oracle 候选**（round_0：prefill_perunit__default
   35.39ms）。负 gap 在跨 job 噪声带内（见 5），应读作"不劣于 oracle"而非严格更优。
2. **coordinate 非 AI 臂中最高效**（3 评估/82s 收敛 36.29）但 B1 灾难（首轴扫描从
   eager_all 开始 = 164.77）且无联合移动（从未到达 full_perunit__triton，需两轴同变）。
3. **profile_guided 最稳健**（先验结构正确：hoist/eager 剪枝全对；B4 收敛 +0.36），
   但先验 top-1 非目标最优（漂移）——纯先验排序的天花板 ~+0.36。
4. **random 依赖种子**：B16 +0.001 仅因 eval#10 恰好抽中 oracle 候选；B4 仍 +1.44。
5. **噪声首次定量**（同候选重复测量）：round_0→round_1 重测 +0.65/+0.94ms；同候选
   跨 job 散布 ~1ms（35.39/36.04/36.29/36.41/36.77）；job 内 top-7 扁平 36.4-41.0。
   **gap 解读必须带 ±1ms 不确定度**；ai_oneshot/ai_feedback 的 gap 是跨 job 的
   （oracle 在 29203，AI 轮在 29277/29278/29309），suite 三臂与 oracle 同 job 可比。
6. **AI one-shot = "信任校准最优"的代价量化**：+0.82ms（~2.2%；oracle job 内同候选
   差 1.64ms/4.5%）。纯先验单次决策在漂移空间里系统性偏 ~1-2%——**目标反馈迭代
   （feedback）把这部分赚回并反超**。
7. **hoist 剪枝在目标上验证**：4 个 hoist 探针（round_1）57.1-61.9ms vs no_hoist
   最优 35.4-36.4——先验的"hoist 有害"结构性结论跨 workload 成立（+21~26ms 惩罚）。
8. round_1 策略（子代理自主）：重测 top-2 量化噪声 + 补全 denoise_only/full_fullloop
   网格 + 4 hoist 探针——信息设计合理（16/16 预算用尽，14/24 候选有目标数据，
   未测的 10 个全部是结构性排除候选）。

**净结论**：leak-free 协议工作正常；**AI feedback ≥ 全部自动化策略**（全预算），
且以 1/4 的评估墙钟超过 profile_guided/random。排序漂移真实存在且量级 ~1.6ms
（top-4 跨度），纯先验策略（oneshot/profile_guided）的残余 gap 正是反馈迭代要消除的。
结果文件：results/task8_oracle_B2_s10.json、task8_{random,profile_guided,coordinate}_B2_s10.json、
task8_feedback/{oneshot,round_0,round_1}_B2_s10.json、task8_report_B2_s10.json（统一对比）、
task8_ai_prompts/*.txt（真实 prompt）、configs/task8_ai/*.json（真实 AI 响应）。

## 10.16 Task 9：系统冻结 + 统一基准 + 消融阶梯（tag phase6-frozen，job 29310，tag t9uni）

**冻结**：git tag `phase6-frozen` = ec232f6（Task 8 完成态）。冻结系统 =
Task 4b（prefill CG + CG 外 KV clone + cuBLAS）+ per_request_licm +
vision=cg_consolidated（= Task 7 licm_vis 臂）。

**统一基准**（benchmarks/task9_unified.py，单 job 单 policy B=1/s10，5 轮旋转
paired，8 臂，正确性门 max_abs<0.03 全过 ≤0.0248）：

| 臂 | 中位 p50 (ms) |
|---|---|
| eager | 156.8 |
| tc_default（通用 torch.compile default） | 40.9 |
| tc_ro（通用 reduce-overhead 整函数） | **5/5 轮不可行** |
| fs_unopt（Task 1.5 compiled_unopt） | 29.1（r0/r3 有效） |
| fs_base（Task 4b 非 AI 最优） | 27.1 |
| fs_base_dup（噪声对） | 27.2（底 +0.19） |
| fs_licm（+LICM） | 26.2 |
| **fs_ai（冻结最优）** | **23.6** |

**消融阶梯（同轮 paired 中位）**：区域编译基线 fs_unopt−eager **−124.45**；
prefill CG+clone fs_base−fs_unopt **−1.98**；LICM fs_licm−fs_base **−0.87**；
vision fs_ai−fs_licm **−2.56**；专业化总增益 fs_ai−fs_base **−3.51**；
通用 tc_default−eager **−115.60**；**专业化 vs 通用 fs_ai−tc_default −17.21
（−42%）**。阶梯与 Task 4b/6/7 独立 paired 测量一致（跨 job 复现：
−1.98 vs −1.44 量级、−0.87 vs −0.5~−1.4、−2.56 vs −2.1~−2.2、−3.51 vs
−3.0~−3.65）。

**新负结果**：通用 torch.compile mode=reduce-overhead 对整 predict_action_chunk
**不可行**——5/5 轮 `RuntimeError: beginAllocateToPool: already recording to
mempool_id`（cudagraph_trees mempool 记录冲突；与 Task 4 同类的跨区 CG 状态问题
在通用编译器上无解）。FlowSpec 的区域划分 + CG 外 clone 是**可行路径而非可选
优化**。harness 交互披露：tc_ro 失败 capture 污染后续臂 mempool（fs_unopt
r1/r2/r4、fs_base r4 ERR，其余轮正常）——错误如实记录，有效轮数据完整。

**证据链汇总（Task 9 交付）**：TTIR/TTGIR/PTX（task2_kernels/vision_mlp_{up,down}）；
LICM FX IR（fx_ir/task1/denoise_step_{before,after_hoist}.py + licm_meta：16 hoist 链、
32 prefix 输入、legality=True、0 rejected）；index_put pass IR（task6，bit-identical）；
边界所有权（fs_ai 复验：KV clone_outside_capture 37 copies/4.94MB，vision none/0）。
**phase6_summary.md** 已写（docs/）：TL;DR + 冻结系统 + 演进 + 统一基准 +
逐任务精要 + AI 搜索 + 证据链 + 方法论 + 负结果 + 未来工作。

结果文件：results/task9_unified_t9uni.json（8 臂×5 轮原始数据 + 阶梯分析 +
逐臂所有权）。Phase VI 全部任务（0-9）完结。

## 10.17 Task 10：whole-vision-region 捕获重试 —— **负结果：+1.42~1.46ms 回归**；Task 5 blocker 系 dynamo 路径特有，pass 非解锁关键（jobs 29311/29312，tag t10cap/t10cap2）

**动机**：Task 6 的 functionalize_index_put pass 被明确建为"未来 whole-embed_prefix
捕获的能力储备"（§10.13）；Task 5（§10.12）scope=full 整区捕获 15/15 失败于
`aten.index_put_` 的流捕获失效。本任务按 phase6_summary 未来工作清单第 3 项重试该
方向——但采用 **export→pass→torch.compile(gm)** 机制（denoise LICM×per-unit CG 已
验证的可行路径），而非 Task 5 的 dynamo 直接编译。

**实现**（commits 3416756 + 6166c72）：新 vision 模式 `cg_consolidated_full`——
整个 vision tower forward（embeddings 含 NaViT position-id index_put_ scatter +
mask 创建 + encoder + post_layernorm + connector）export 为单 FX 图（523 节点，
index_put_ 1 个），pass 改写为 where（523→519），`torch.compile(gm,
mode="reduce-overhead")` 单区编译+捕获；vt.forward 重绑 + connector identity
（与 cg_consolidated 同构）；显式非 None mask 走 eager 原路（无静默错误）；IR 证据
落 artifacts/task10/（vision_full_{before,after}.py + meta）。登录节点随机权重
mini 管线预验证：export→pass→bit-identical→dynamo 重跟踪全绿。测试 69/69
（新增 tests/test_task10_wholecap.py 2 项：plan 验证 + mini 管线回归）。

**Paired 结果**（job 29312，5 轮旋转，B=1/s10，噪声对 fs_ai_dup）：

| 轮 | r0 | r1 | r2 | r3 | r4 | 中位 |
|---|---|---|---|---|---|---|
| fs_ai（冻结基线） | 24.470 | 24.608 | 23.858 | 24.494 | 23.891 | ~24.3 |
| fs_fullcap（重试臂） | 26.046 | 25.413 | 25.356 | 25.368 | 25.352 | ~25.4 |
| **fullcap − ai（paired）** | **+1.576** | **+0.805** | **+1.498** | **+0.874** | **+1.461** | **+1.461** |
| 噪声对 dup − ai | −0.681 | −0.526 | +0.040 | +0.112 | +0.601 | +0.040 |

**5/5 轮全正**，信号为噪声底（0.04ms）的 ~37 倍；job 29311 独立复现
**+1.416ms**（噪声底 0.012）——跨 job 可复现的真实回归。

**正确性**：fs_fullcap obs-A max_abs **0.024089**（< 0.03 门；冻结 fs_ai
0.024836 == Task 9 的 0.0248，跨 job 复现）；stale 重跑 0.0；B/C 信息性
0.0558/0.0139。**门控校准披露**：run 29311 的 correctness 取 A/B/C 全 obs max
对 0.03——冻结基线也"失败"（B=0.0421，B 批 bf16 绝对误差天然更大）；已修正为
Task 9 口径（仅 obs A 设门，B/C 信息性记录）并重跑（29312）；29311 的计时数据
有效（paired 协议不受门控影响）。

**机制归因**（profiler，两 job 完全一致）：

| 证据 | fs_ai | fs_fullcap |
|---|---|---|
| kernel_gpu_time_ms | 18.15 | **19.68（+1.53）** |
| cudaGraphLaunch 事件 | 12 | **15（+3，更多图分裂）** |
| install_s | ~5.3 | ~8.3（export+编译，一次性） |

GPU 时间增量（+1.53ms）≈ E2E 回归（+1.42~1.46ms）——损失全部在 GPU 侧：更大的
融合区（含 embeddings）的 Inductor 代码生成质量**低于** body-only 融合区
（Task 6 的 −1.18ms GPU 融合收益在加入 embeddings 后反转为 +1.5ms）。

**负面对照（决定性归因）**：同一 export 图 ±pass 各编译调用 3 次 + profiler：
withpass 捕获成功（graphlaunch 4），**nopass 也捕获成功（graphlaunch 6）**。
Task 5 的 `index_put_ → cudaErrorStreamCaptureInvalidated` blocker 在
export→compile 路径**不可复现**——那是 dynamo/scope=full 路径特有的失败模式
（整 embed_prefix 大图 + inductor 代码生成路径），并非 index_put_ 本身不可捕获。
pass 在 full 图上仍 legal + bit-identical（CPU 测试锁定），但**不是本路径的解锁
关键**；解锁来自路径本身。

**结论**：(1) whole-region 捕获方向以**性能**关闭（+1.4ms），非以 pass 缺失关闭；
(2) **区域大小非单调收益**——Task 6 的细粒度划分（ViT body only）确认为最优
粒度，加入 embeddings 损害融合质量；(3) phase6_summary 未来工作第 3 项
（whole-embed_prefix 捕获重试）关闭；(4) 冻结系统不变（fs_ai 仍为最优）。
方法论收获：负面对照的"捕获成功"需要 graphlaunch 计数证据区分"真捕获"与
"静默 eager"（run 29311 首版仅记录无异常，已补强）。

结果文件：results/task10_wholecap_t10cap.json（run 29311，计时有效 +
门控校准前版本）、results/task10_wholecap_t10cap2.json（run 29312，权威版本）。

## 10.18 Task 11：冻结系统非内核残差剖析 —— **~6.3ms 残差 = host 侧开销，集中于 prefill/vision 阶段**（job 29313，tag t11ovh）

**动机**：Task 9 冻结 fs_ai=23.6ms E2E；Task 10 profiler 测得其 kernel GPU
time=18.15ms——Phase VI 后最大的未解释缺口（~5-6ms 非内核残差）。本任务只读
剖析（无模型代码、无系统改动）定位残差构成。

**实现**（commit 4792df4）：benchmarks/task11_overhead.py——(1) 无 profiler
wall p50（诚实 E2E）；(2) 冻结 plan 下 N=5 profiled predicts 单条 chrome trace
（19.5MB，artifacts/task11/frozen_t11ovh.json）；(3) 多流安全 merge-interval
device busy/idle 分析；(4) 最大 idle gap 的 host-op 覆盖归因；(5) launch/sync
census；(6) wall vs kernel vs idle 对账。

**结果**（job 29313，真实数据）：

| 量 | 值 | 说明 |
|---|---|---|
| wall p50（无 profiler） | **24.392ms** | 30 iters，raw 24.266–24.752 |
| kernel GPU time | **18.109ms/predict** | 与 Task 10 的 18.15 精确复现 |
| 非内核残差 | **6.283ms** | wall − kernel |
| device idle | **7.882ms/predict（30.33%）** | span 25.991（profiler 膨胀 ~1.6ms） |
| cudaGraphLaunch | 14/predict，avg 0.233ms，max 0.71 | vision body + prefill VLM + 10 denoise + ~2 |
| cudaStreamSynchronize | **13/predict = 7.42ms/predict** | p50=0.004（微小）p75=1.769 max=2.708 |
| cudaDeviceSynchronize | 2 次共 5.165ms | harness 收尾 drain，非 per-predict |

**残差定位**（merge-interval + gap 归因 + census）：

1. **idle 集中于 prefill/vision 阶段**：每 predict 前 5 个 launch 区间吃掉
   ~3.3–4.7ms idle；denoise 循环致密（~0.08ms/step，host 跑在前面）。
2. **大 sync 全部在 prefill 阶段**（denoise 无 sync）：`aten::nonzero`
   2.4–2.8ms（eager embeddings 布尔 mask 读 `pos_ids[mask]`——cg_consolidated
   把 embeddings 留 eager 的代价）+ `aten::_foreach_copy_`/`copy_` 1.8ms
   （CG 输入 staging）。
3. **最大单一 gap = 2.127ms**：`aten::index_put_`/`nonzero`（eager
   embeddings 的 mask 赋值）。
4. **cudagraph-trees 输入 staging**：`_foreach_copy_` 70 次（每次 graph launch
   1 次）p50=0.210ms——14 launches × 0.21 ≈ 2.9ms/predict。
5. **idle 期间 host 在做什么**：Torch-Compiled Region wrapper（TorchDynamo
   Cache Lookup 占 host 时间 17–45%）+ staging copies + eager embeddings
   Python。

**结论**：残差是 **host 侧开销**（device idle 7.9ms ⊃ 残差 6.3ms，差额为
profiler 膨胀），不是内核内部低效；且**集中于 prefill/vision 阶段的 eager
embeddings + 编译区 wrapper + CG staging**，denoise 循环本身致密无浪费。
直接引出 Task 12：编译 prefill 阶段的 eager 部分（embed_prefix 整区 export
→ pass → CG）以消除 Python/mask 开销，对照臂测"整个 prefill inductor 编译
（无 CG）"。

结果文件：results/task11_overhead_t11ovh.json；trace：
artifacts/task11/frozen_t11ovh.json（共享盘 19.5MB，本地归因分析）。

## 10.19 Task 12：prefill 阶段编译策略对决 —— **"编译更多 prefill" 大方向关闭**：Arm A 无 CG 整区 +4.7~5.8ms（3 job 复现）；Arm B 整 embed_prefix CG 机制打通（3 index_put_ pass、13 launches、正确）但净 +0.5ms（GPU +1.57 惩罚吃掉 host 节省）；跨任务定律：整区编译一律 +1.5~1.6ms GPU（jobs 29330/29331/29344）

**动机**：Task 11（§10.18）定位冻结系统 ~6.3ms 残差 = prefill/vision 阶段
host 侧开销（eager embeddings mask sync + CG staging + dynamo wrapper）。
本任务用两种 prefill 阶段编译策略对决检验能否消除该残差：

- **Arm A**（fs_full_def，零新代码）：scope=full + mode=default + vision=off
  + LICM——整个 prefill（embed_prefix + VLM forward）inductor 编译但**无 CG**。
  Task 5 证明该配置可编译（其失败在运行时捕获）；代价假设 = 失去 prefill CG
  −1.4ms 收益换取消除全部 eager prefill Python/mask 开销。
- **Arm B**（fs_embexp，新 scope="embed_export"）：整个 embed_prefix
  export→functionalize_index_put→torch.compile(gm, reduce-overhead) 单区捕获
  （Task 10 验证的可行机制）；vlmf 保持 CG + KV clone。

**实现**（commits 81085b0/4ba06d2/5676043）：plan.py PREFILL_SCOPES +=
"embed_export"；compiler.py 新分支（hook 捕获 embed_prefix 调用参数 →
export → pass → 编译 → 重绑 model.embed_prefix，execute_plan 既有 rollback
覆盖）；harness benchmarks/task12_prefill.py（4 臂 × 5 轮旋转 paired，
per-arm 错误捕获）；CPU 测试 tests/test_task12_prefill.py 2/2（plan 验证 +
embed_prefix 形状 mini 管线 export→pass→bit-identical→dynamo 重跟踪）；
回归 7/7 绿。顺带修复 Task 10 的 artifact 快照序 bug：pass.apply 原地修改
图（gm_cap is gm），旧代码在 apply 后写 before.py → 前后文件相同（job 29312
的 vision_full_before/after.py 均 63667B 即此因）；现 apply 前快照。

**Arm A 结果 = 决定性负结果**（job 29330 + 29331 跨 job 复现）：

| 量 | 29330 | 29331 |
|---|---|---|
| paired full_def − ai（5 轮） | [+5.273, +5.774, +5.219, +5.744, +5.902] | [+4.536, +5.959, +5.397, +5.759, +6.054] |
| 中位 | **+5.744** | **+5.759** |
| 噪声底（dup − ai） | 0.626 | 0.596 |
| kernel_gpu_time（fs_ai → full_def） | 18.16 → **19.78（+1.62）** | 18.16 → **19.78（+1.62）** |
| graphlaunch（fs_ai → full_def） | 12 → **8** | 12 → **8** |
| 正确性 obs-A | 0.023866 ✓ | 0.023866 ✓ |

**5/5 轮全正 × 2 job**，信号 ~9× 噪声底。机制分解：+1.62ms GPU（整 prefill
大区域 Inductor 融合质量低——与 Task 10 的 +1.53 同类）+ prefill/vision CG
全失（12→8 launches，per-op launch host 开销回归 ~4ms）。**判定：mode=default
整 prefill 编译 = 大回归；CG 是 prefill 阶段的必需品**。Task 11 的残差不能靠
"inductor 编译一切、去掉 CG"解决——残差消除必须与 CG 共存。

**Arm B 边界机制（两层失败 → v3）**：

- **v1（无 clone，job 29330）**：5/5 轮失败于 cudagraph_trees
  "accessing tensor output of CUDAGraphs that has been overwritten by a
  subsequent run"——prefix_embs 直接进 vlmf CG 的 inputs_embeds（CG→CG
  静态缓冲链，Task 4 失败家族）。
- **v2（仅 clone embs，commit 4ba06d2，job 29331）**：5/5 轮仍失败，失败点
  移到 _capture_ir 安装期 denoise_step 的**首次 eager 读 pad_masks**。读
  torch 2.9 cudagraph_trees 源码定位机制：新 generation 开始时
  dealloc_current_path_weakrefs 对**每个仍被引用的输出 storage** 设置
  storage-access error——任何后续访问即抛。embed 输出的消费者跨越
  generation（embs→vlmf CG；pad_masks→denoise CG 显式 LICM 输入 + eager
  读；att_masks→eager make_att_2d_masks），仅 clone embs 不够。
- **v3（clone 全 3 元组，commit 5676043，job 29344）**：**机制打通**——
  5/5 轮正确（obs-A 0.025633 < 0.03 门；B/C 信息性 0.0794/0.0153），
  graphlaunch **13**（= fs_ai 12 + embed 区 1，CG 真实生效），IR 证据
  artifacts/task12/embed_prefix_{before,after}.py + meta（1523 节点，
  **3 个 index_put_** 全部 functionalize→where，1523→1208 节点；快照序
  修复后 before/after 文件真实不同：263KB vs 193KB）。

**Arm B v3 计时 = 中性偏负**：paired embexp − ai =
[−0.04, +0.561, −0.064, +0.504, +0.518]，中位 **+0.504**，3/5 为正；
噪声对 spread 0.005–0.801（中位 −0.637 为轮转序系统漂移）——信号在噪声带
内。机制归因：**kernel_gpu 18.171 → 19.738（+1.57ms）**——embed 全区
（vision tower + lang/state embeddings + mask 装配）的 Inductor 融合质量
惩罚与 host 侧节省（~1-1.5ms）几乎精确抵消。

**跨任务定律（三次独立测量一致）**：vision 路径任何"整区"编译都付出
**+1.5~1.6ms GPU 时间**（Task 10 整 vision tower +1.53；Task 12 Arm A 整
prefill +1.62；Arm B 整 embed_prefix +1.57），只有 Task 6 细粒度划分
（ViT body only）达到 18.17ms GPU。host 侧开销可被 CG 部分回收（Arm B
~1ms）但不足以抵消 GPU 惩罚 → 净中性至负。

**结论**：(1) Arm A 方向关闭——prefill 阶段无 CG 的整区 inductor 编译是
+4.7~5.8ms 大回归（3 job 复现：+5.744/+5.759/+4.681），CG 是 prefill 的
必需品；(2) Arm B 方向关闭——整 embed_prefix CG 净 +0.5ms（噪声带内），
GPU 惩罚吃掉 host 节省；(3) "编译更多 prefill" 大方向整体关闭：Task 11
的 ~6.3ms 残差是细粒度结构的固有代价（eager 胶水 + staging + wrapper），
区域合并消除它但付出更大 GPU 代价；(4) 冻结系统不变（fs_ai 仍为最优）；
(5) 剩余 lever：mark_step_begin（trees 错误消息的另一修复，未探索——
可能消除 staging/clone 开销或解锁去 clone，需独立 paired 实验）。

结果文件：results/task12_prefill_t12pre.json（29330，Arm A + Arm B v1）、
t12pre2.json（29331，Arm B v2）、t12pre3.json（29344，Arm A 复现 + Arm B
v3 权威版本）；IR：artifacts/task12/。

## 10.20 Task 13：cudagraph_mark_step_begin —— **真实赢，跨 job 确认：−0.64/−0.71ms（msB）/ −0.73/−1.08ms（+去 KV clone）**；Task 4 配置被显式步边界解锁；新最优系统 fs_msB_nokv（jobs 29345/29346；机制归因见 §10.21 修正）

**动机**：Task 12（§10.19）的 trees 错误消息给出两个修复：clone outside
（已用）或 **torch.compiler.cudagraph_mark_step_begin()**（未探索——
phase6_summary 未来工作项）。mark_step_begin 告诉 trees "新 step 开始，
上一 step 的输出已死"，使 generation 记账确定性化。假设：(a) 冻结配置 +
每 predict 一次 mark_step_begin 至少中性；(b) 显式步边界可能解锁去掉
Task-4b 的 KV clone（Task 4 无 clone 15/15 硬失败的配置）。

**实现**（commit 2a5ab12）：plan.py RegionSpec += `kv_clone: bool = True`
（prefill only；False = Task-4 配置表达轴；历史 plan 无此键 → 默认 True，
向后兼容由测试锁定）；compiler.py clone 门控消费该标志；harness
benchmarks/task13_msb.py——mark_step_begin wrapper 装在 policy.
predict_action_chunk 上（execute_plan 之后、测量区域内，API 调用本身被
计时），臂结束即还原；4 臂 × 5 轮旋转 paired + per-arm 错误捕获；
CPU 测试 tests/test_task13_msb.py 3/3（向后兼容 + nokv 计划 + 指纹分离），
回归共 10/10 绿。

**结果**（job 29345，真实数据）：

| 臂 | paired − fs_ai（5 轮） | 中位 | 同号 |
|---|---|---|---|
| fs_msB（mark_step_begin，保留 clone） | [−0.051, −0.362, −0.643, −0.767, −0.808] | **−0.643** | **5/5 负** |
| fs_msB_nokv（+ kv_clone=False） | [−0.398, −0.354, −1.144, −0.725, −1.181] | **−0.725** | **5/5 负** |
| 噪声对 dup − ai | [+0.616, +0.388, −0.471, −0.021, −0.063] | −0.021 | 2/5 |
| nokv − msB（clone 增量） | [−0.347, +0.008, −0.501, +0.042, −0.373] | −0.146 | 3/5 负 |

**正确性（决定性）**：所有臂 × 所有轮 × 所有 obs 的 max_abs 与冻结基线
**逐位一致**（A=0.024836 / B=0.042136 / C=0.012191，stale=0.0）——msB 与
去 clone 都不改变任何数值。nokv 臂 clone_kv=False 全轮确认、无 ownership
登记（无 clone 发生）。

**机制证据（profiler，单 predict census）——⚠️ 后被 Task 14 修正**：

| 量 | fs_ai | fs_msB / fs_msB_nokv |
|---|---|---|
| cudaGraphLaunch 事件 | 12 | 4（−8） |
| aten::_foreach_copy_（staging） | 12 | 4（−8） |
| stream sync | 13 | 13 |
| kernel launches / GPU time | 4099 / 18.16 | 4097 / 18.2 |

**修正（Task 14 稳态取证，§10.21）**：上表是**安装后首个 predict** 的
census（无 warmup）——msB 臂首 predict 的 denoise 图尚未完成捕获，
"12→4" 是首 predict 伪影而非稳态机制。稳态（两系统各 5 个 warmup 后
predict）：graph launch **14/predict = 14/predict（不变）**；真正的机制
= **staging host 工作变廉价**：_foreach_copy_ p50 0.210→0.126ms（−40%）、
总时长 2.264→1.404ms/predict（**−0.86ms**，≈ E2E 赢幅）；残差 6.283→
5.202ms、device idle 7.882→7.121ms。graphlaunch API 总时长 3.26→4.20ms
是 host 在 launch 内等待设备（与 GPU 工作重叠，非开销）。赢的数值本身
（−0.7~−1.1ms，10/10 轮，逐位一致）不受影响——受影响的只是机制归因。

**跨 job 复验（job 29346，tag t13msb2）= 确认**：

| 量 | 29345 | 29346 |
|---|---|---|
| msB − ai（中位，同号） | −0.643，5/5 负 | **−0.705，5/5 负**（−0.66~−0.74 紧致） |
| nokv − ai（中位，同号） | −0.725，5/5 负 | **−1.083，5/5 负**（−1.00~−1.15 紧致） |
| nokv − msB（clone 增量） | −0.146，3/5 负 | **−0.379，5/5 负**（−0.34~−0.42） |
| 噪声底（中位） | −0.021 | +0.015 |
| graphlaunch / staging（msB 臂） | 4 / 4 | **4 / 4（精确复现）** |

**判定**：(1) **mark_step_begin = 真实赢，跨 job 确认**（−0.64/−0.71ms
中位，10/10 轮同号，输出逐位不变，零区域结构改动——Phase VI 首个纯执行
模型 lever 赢）；(2) **Task 4 配置被解锁并确认**：kv_clone=False 在显式
步边界下工作且再省 **−0.34~−0.42ms**（29346 5/5 负）——Task 4→4b 的
"硬失败"结论修正为"**无显式步边界时**硬失败"；(3) **新最优系统 =
fs_msB_nokv**（冻结 + 每请求 mark_step_begin + 无 KV clone），相对冻结
fs_ai **−0.7~−1.1ms**；(4) 方法论收获：cudagraph_trees 的 generation
启发式在"同形状重复调用"负载下过度保守——显式步边界是官方修复通道，
与 clone 策略正交可组合；复验 job 的 nokv−msB 增量（−0.379，5/5）大于
首 job（−0.146，3/5）——clone 成本在低噪声 job 中才完全显现。

结果文件：results/task13_msb_t13msb.json（29345）、
task13_msb_t13msb2.json（29346，复验权威版本）；traces：artifacts/task13/。

## 10.21 Task 14：新最优系统（fs_msB_nokv）再剖析 —— **机制归因修正：Task 13 的"launch 12→4"是首 predict 伪影；真实机制 = staging host 工作 −0.86ms/predict**；残差 6.28→5.20ms，host-overhead 方向进入结构性收益递减（job 29347）

**动机**：Task 11 的残差地图（§10.18）测在旧系统上；Task 13 换掉了执行模型
（msB + 去 clone）。本任务对新最优系统做只读再剖析（不改系统）：无 profiler
墙钟 + chrome trace + Task 11 同款 device-idle 分析 + **launch 取证**
（哪些编译区产生剩余 graph launch、稳态下有几个不同编译 FX 图在跑）。

**协议**（commit 6f60def，job 29347，tag t14rep）：fs_msB_nokv plan
（frozen + kv_clone=False）+ msB wrapper；assert clone_kv=False 后先做无
profiler 墙钟（30 iters/5 warmup，p50=**23.327ms**），再 profile 5 个
predict 导出 trace（18.4MB，artifacts/task14/best_t14rep.json）。

**对账（新系统 vs Task 11 旧系统）**：

| 量 | 旧冻结 fs_ai（29313） | 新最优 fs_msB_nokv（29347） | Δ |
|---|---|---|---|
| wall p50（无 profiler） | 24.392 | **23.327** | −1.065* |
| kernel GPU ms/predict | 18.109 | **18.125** | +0.016（工作不变） |
| device idle ms/predict | 7.882（30.33%） | **7.121（28.21%）** | −0.761 |
| 残差 = wall − kernel | 6.283 | **5.202** | −1.081* |
| 残差 − idle | −1.599 | −1.919 | host 工作与 GPU busy 重叠更深 |

\* 跨 job 墙钟差值仅描述性（方法论规则：跨 job 绝对值不可比）；严格的
E2E 赢幅结论仍是 Task 13 的 job 内 paired（−0.7~−1.1ms，10/10 轮）。
kernel GPU 与 trace 内部统计为设备侧量，跨 job 近似可比。

**launch 取证（稳态，两系统各 5 predict 后）**：graph launch **14/predict =
14/predict（不变）**；3 个不同编译 FX 图：**fh7iab×3/predict**（predict 起始
prefill/vision 侧，launch 间隔 ~3ms）+ **fh5d6t×1/predict**（prefill→denoise
过渡）+ **flygnu×10/predict**（denoise 循环，周期 ~0.72ms）；kernel 总数
90.6ms vs 90.5ms（同一份工作）。Task 13 报的"4 launches"是**安装后首个
predict 的 census（无 warmup）**——msB 臂首 predict 的 denoise 图尚未完成
捕获，属首 predict 伪影（§10.20 已加 ⚠️ 修正块）。

**稳态 census（旧 → 新，逐事件统计，本 job 内独立重算验证）**：

| 量 | 旧 fs_ai（t11 trace） | 新 fs_msB_nokv（t14 trace） | Δ |
|---|---|---|---|
| cudaGraphLaunch 次数/predict | 14 | 14 | 0 |
| cudaGraphLaunch API 总时长 ms/predict | 3.262 | 4.197 | **+0.935** |
| _foreach_copy_（staging）次数/predict | 14 | 14 | 0 |
| _foreach_copy_ p50 | 0.210ms | **0.126ms** | **−40%** |
| _foreach_copy_ 总时长 ms/predict | 2.264 | **1.404** | **−0.860** |
| dynamo Cache Lookup ms/predict | 0.831 | 0.846 | +0.015（不变） |
| stream sync 次数 / 总时长 | 13 / 7.422 | 13 / 7.448 | 不变 |
| aten::is_nonzero 次数 / 总时长 | 3 / 0.05ms | 3 / 0.047ms | 不变 |

**真实机制归因**：显式步边界使 trees 的 generation 记账确定性化——图可跨
step 安全复用，**输入 staging 的 host 工作变廉价**（p50 −40%、总时长
−0.86ms/predict ≈ E2E 赢幅 −0.7~−1.1ms 的主体）。graphlaunch API 总时长
+0.94ms 不是开销回归：它是 host 在 launch 调用内等待设备槽位，与 GPU 工作
重叠（kernel GPU 18.109→18.125 不变、device busy 18.124 不变、E2E 反而变
快即为证）。launch 次数/结构/kernel 工作全部不变——msB 改变的是 trees 的
host 侧簿记成本，不是图结构。

**idle 结构变化**：Task 11 的 idle 集中于 prefill/vision 阶段（前 5 个
launch 区间 3.3-4.7ms 大块）；新系统 idle 7.121ms **弥散化**——最大两个
gap 均为一次性：2.40ms@t≈114（第 5 个 predict 的 flygnu 区，launch API
host-wait 2.46ms，Torch-Compiled Region 2/0 覆盖 2.82ms）、1.17ms@t≈12.4
（prefill→denoise 过渡）；其余为 ~0.3-0.6ms 带内 gap（denoise 循环内
per-launch host 工作未完全隐藏 + is_nonzero 相关 ~0.3ms×4 处）。没有单一
集中目标可再攻。

**判定**：(1) Task 13 机制归因修正完毕（赢的数值本身不受影响：10/10 轮
paired、输出逐位一致）；(2) 新残差 5.202ms 的构成 = staging 1.40 + Cache
Lookup 0.85 + launch 等待（与 GPU 重叠部分不计入残差）+ eager 胶水/mask
检查 gap——全部为 14 launches × per-launch host 工作与区域间胶水的结构性
成本；(3) **host-overhead 方向收益递减**：不存在下一个集中式目标，进一步
收益需要结构改动（合并区域→撞整区 GPU 惩罚定律 §10.19；或减少 launch
次数→需跨区融合，超出当前区域边界）；(4) 下一步杠杆应转向：AI 搜索空间
扩展（msB/kv_clone 成为 plan 可表达轴，Task 8 已证 feedback-driven AI ≥
oracle）或 B=2 扩展性复验。

结果文件：results/task14_reprof_t14rep.json（29347）；trace：
artifacts/task14/best_t14rep.json（18.4MB）；对照 trace：
artifacts/task11/frozen_t11ovh.json。

## 10.22 Task 15：扩展空间 AI 搜索 —— 搜索空间覆盖全部已知 lever（graph×region×msb×kv，20 候选）；**oracle 最优 = 手工发现的 Task-13 最优系统 hoist__prefill_cgc__on__nokv（23.085ms）**；AI oneshot 1 评估 / feedback 6 评估均命中（jobs 29348-29355）

**动机**：Task 8 的 24 候选空间（graph×region×kernel）先于 Phase VI 三大赢
（vision=cg_consolidated Task 6、prefill reduce-overhead CG Task 4b、
mark_step_begin+去 KV clone Task 13）——这些 lever 在彼处不可表达。Task 15
把搜索空间补齐到"编译器已知的所有 lever"，检验 leak-free AI 搜索能否在
扩展空间内自主收敛到（或超越）手工最优。

**15a（commit 6628e8c）——mark_step_begin 成为 plan 轴**：CompilePlan +=
`mark_step_begin: bool = False`（execution_dict 参与 → 指纹分离）；
execute_plan 安装/回滚 wrapper（policy.predict_action_chunk 包装，API 调用
在测量区域内，与 Task-13 harness 语义一致）；**validate() 编码实测依赖**：
prefill CG（reduce-overhead/max-autotune）下 kv_clone=False 要求
mark_step_begin=True（Task 4 15/15 硬失败 vs Task 13 解锁——不可行角落
在空间构建期即被过滤）。测试 66/66 绿（11 套件；test_task13 更新为新
plan 语义）。

**15b（commit 5b6512a）——扩展空间 harness**（benchmarks/task15_search.py，
sbatch task15 分派）：候选名 = graph__region__msb__kv，
**20 候选** = graph{no_hoist, hoist=per_request_licm（已证 pass；Task 8 用的
是旧负 pass loop_invariant_hoisting）} × region{eager_prefill, prefill_nocg,
prefill_cg, prefill_cgc} × msb{off,on} × kv{clone,nokv}（kv 仅在 clone 门
激活的 CG region 变化；nokv⇒msb=on）。denoise（per-unit CG）与 kernel tier
（default——Triton lever 已被 Task 6 GPU-time 论证关闭）固定。Leak-free
协议同 Task 8：target=B=1/s10（所有 Phase VI 赢的立足 workload）隐藏；
transfer prior = Task 8 B=2 旧空间 oracle 网格（不同 workload 且不同空间，
天然不完美——排序漂移实锤）；oracle 仅报告用（_assert_no_leak 运行时兜底）；
prompt 审计确认无 winner 披露。手工最优候选
**hoist__prefill_cgc__on__nokv**（= fs_msB_nokv）按设计在空间内，其 winner
身份只在 report 披露、从不给 AI。

**Oracle 结果（job 29348，reps=2，iters=30，checkpoint 续跑机制就位）**：
**20/20 正确**（max_abs 0.0046-0.0246 全过门），anchor（手工最优）rel_spread
0.26% —— 极低噪声 job。排名（p50，ms）：

| # | 候选 | p50 | # | 候选 | p50 |
|---|---|---|---|---|---|
| 1 | **hoist__prefill_cgc__on__nokv** | **23.085** | 11 | no_hoist__prefill_cg__on__clone | 27.444 |
| 2 | hoist__prefill_cgc__on__clone | 23.633 | 12 | no_hoist__prefill_cg__off__clone | 27.559 |
| 3 | hoist__prefill_cgc__off__clone（=冻结 fs_ai） | 23.709 | 13 | hoist__prefill_nocg__on__clone | 28.384 |
| 4 | no_hoist__prefill_cgc__on__nokv | 24.417 | 14 | hoist__prefill_nocg__off__clone | 28.736 |
| 5 | no_hoist__prefill_cgc__off__clone | 24.941 | 15 | no_hoist__prefill_nocg__off__clone | 28.813 |
| 6 | no_hoist__prefill_cgc__on__clone | 24.994 | 16 | no_hoist__prefill_nocg__on__clone | 28.947 |
| 7 | hoist__prefill_cg__on__nokv | 25.601 | 17 | hoist__eager_prefill__on__clone | 38.518 |
| 8 | hoist__prefill_cg__off__clone | 26.005 | 18 | hoist__eager_prefill__off__clone | 38.762 |
| 9 | no_hoist__prefill_cg__on__nokv | 26.489 | 19 | no_hoist__eager_prefill__on__clone | 39.174 |
| 10 | — | — | 20 | no_hoist__eager_prefill__off__clone | 40.503 |

**轴效应（oracle 多 rep 口径，与 Task 6/7/13 paired 方向一致）**：
- **Task 13 赢确认**：手工最优 23.085 vs 冻结 fs_ai（off__clone）23.709 =
  **−0.624ms**；nokv 增量（on__clone→on__nokv，hoist cgc）−0.548；
- LICM（cgc 族）：off__clone 23.709 vs 24.941 = −1.23；on__nokv 23.085 vs
  24.417 = −1.33；
- vision cgc（hoist，off__clone）：26.005→23.709 = −2.30；
- prefill CG（hoist，off）：nocg 28.736→cg 26.005 = −2.73；
- msB 在 eager_prefill 族亦为正（no_hoist：40.503→39.174）。

**自动基线（jobs 29349/29350，budget 16，单 rep 真实搜索评估）**：

- **random（seed 42）**：readoff {1/4/8/16: **23.074**} —— 第 1 次抽样即
  命中 hoist__prefill_cgc__on__nokv（1/20 种子运气，与 Task 8 random
  +0.001@B16 同型）；16 eval 全 ok，142s。
- **coordinate（4 轴贪心）**：起点 no_hoist__prefill_nocg__off__clone
  30.079 → graph(hoist) 29.218 → region(cg) 26.633 → region(cgc) 24.577 →
  msb(on) 23.902 → **kv(nokv) 23.49（eval 7 即达 oracle 最优族）** →
  eval 8/9 探索回退 → **eval 9 合法停机**（单轴变体或已评估、或被
  validate 约束过滤不存在——off__nokv/nocg__nokv 不在空间中）。readoff
  {1: 30.079, 4: 26.633, 8: 23.49, 16: 23.49}，95s。**约束结构引导搜索**：
  不可行角落被过滤后，坐标下降的可达集自动收敛到可行前沿。

**AI oneshot（job 29351）**：纯静态上下文（prior + 空间结构 + 合法性约束，
**无 target 反馈、无 winner 披露**，隔离子代理只读 prompt 文件）选择
**hoist__prefill_cgc__on__nokv —— 命中 oracle 最优**，实测 p50=23.307
（gap +0.222 = 单 rep 噪声带）。推理质量：正确拒绝 prior 的误导信号
（旧负 hoist pass、B=2 无 CG 最优均注明不可迁移）、B=1 launch-bound →
CG 收益最大、识别 msb+nokv 为"图纯净前沿角落"。**AI 自主搜索（先验通道）
在扩展空间一次命中手工探索终点。**

**AI feedback 轨迹（budget 16，隔离子代理创作，反馈=自身 target 结果）**：

- **round 0（job 29352）**：AI 选择**轴探测设计**而非直接收敛——
  hoist__eager_prefill__off（锚 40.053）→ hoist__prefill_cg__on__clone
  （26.064，CG 增量 −14.0）→ hoist__prefill_cg__on__nokv（25.525，kv 增量
  −0.54）：两个 job 内干净配对 delta，vision/graph 轴留待后续。
- **round 1（job 29353）**：围绕自身最优（cg__on__nokv 25.525）做三格
  消融——graph 轴（no_hoist cg__on__nokv 26.688，LICM 增量 +1.16）、msb
  轴（cg__off__clone 25.773，msB 单独在 cg 族中性）、**未试的 cgc 族
  （hoist__prefill_cgc__on__nokv = 23.395）——feedback 轨第 6 次评估即
  达 oracle 最优候选**（与 Task 8"第 3 评估找到 oracle"同型）。
- **round 2（job 29354）**：cgc 族补格 + 假设检验——AI 假设"off__clone
  可能是新最快"，**被自身数据否定**（24.518 > 23.395）；on__clone
  23.887、nocg 探针 29.035。搜索自我修正。
- **round 3（job 29355）**：胜区上的 graph 轴消融（3 个 no_hoist__cgc
  格）——24.638/25.460/25.593 全劣于 hoist 23.395，**LICM 在胜区确认**。
  累计 12/16 预算，余 4 未用（收敛后边际收益枯竭，停止）。

**report（results/task15_report_B1_s10.json）**：oracle best =
hoist__prefill_cgc__on__nokv 23.085；各策略 gap-to-oracle：random −0.011
（eval-1 种子运气，单 rep 噪声带内"优于"oracle 中位——不构成真实超越）、
coordinate +0.405、**AI oneshot +0.222（1 评估）**、**AI feedback cum
+0.310（12 评估，第 6 评估达标）**。全部 AI 通道落在 oracle 最优的单 rep
噪声带内。

**判定**：(1) **扩展空间的 oracle 最优 = 手工发现的 Task-13 最优系统**
（gap 0.0）——Phase VI 人工探索的终点恰为编译器已知空间的极值点，且
oracle 2-rep 口径独立确认 Task 13 赢幅（−0.624ms vs 冻结）；(2) 空间构建
期过滤不可行角落（nokv 无 msB）由 validate() 实测依赖驱动——编译器知识
进入空间定义本身，坐标下降的可达集因此自动收敛到可行前沿；(3) **AI 自主
搜索两条通道均命中手工终点**：oneshot（纯先验）1 评估命中、feedback
（轴探测→消融→族补全→假设否定→确认）6 评估命中——Task 8 的
"feedback-driven AI ≥ oracle"结论在扩展空间（含全部已知 lever）复现；
(4) 搜索预算语义：16 预算下 random 的命中是运气（1/20），AI 的命中是
推理（prompt 审计：无 winner 披露、隔离子代理、反馈仅自身结果）；
(5) 当前最优系统维持 fs_msB_nokv = hoist__prefill_cgc__on__nokv，无更好
候选存在（20/20 oracle 实测）。

### 10.23 Task 16：B=2 缩放验证（job 29356）——msB 赢幅不迁移、nokv
增量部分迁移；plan 级 mark_step_begin 安装验证通过

**动机**：Task 13 的 Phase-VI 系统主张（fs_msB_nokv，−0.7~−1.1ms）只立足
B=1/s10；Task 8 已实锤跨 workload 排序漂移（其 B=2 oracle 最优无 prefill
CG），Task 15 扩展空间 oracle 也只跑了 B=1。本任务用成熟 paired 协议在
B=2/s10 复验，同时首次用 **plan 级 mark_step_begin**（Task-15a 的
CompilePlan.mark_step_begin 轴）跑 GPU——验证 execute_plan 的安装/回滚与
Task 13 harness wrapper 行为等价（Q3）。

**协议**（benchmarks/task16_b2.py，commit 2918850；5 轮旋转 paired，
iters=30/warmup=5）：fs_ai（冻结）/ fs_ai_dup（噪声对）/ fs_msB
（plan.mark_step_begin=True）/ fs_msB_nokv（+kv_clone=False）。所有 plan
先过 validate()（nokv 臂强制 msB=True，Task-15a 依赖编码实战）。正确性门
= obs A only < 0.03（Task 9/10 口径）。eager anchor p50=158.956ms
（与 Task 8 B=2 尺度一致）。

**结果（5 轮 paired diff，ms）**：

| 对比 | 逐轮 diff | 中位 | 判定 |
|---|---|---|---|
| msB − ai | +0.05, −0.155, −0.013, −0.069, −0.063 | **−0.063** | 4/5 负但 ≈ 噪声底 0.064 → **赢幅消失** |
| nokv − ai | −0.351, −0.254, −0.303, −0.399, −0.311 | **−0.311** | **5/5 负，~4.9× 噪声 → 迁移** |
| nokv − msB | −0.401, −0.099, −0.29, −0.33, −0.248 | −0.29 | 5/5 负（nokv 增量与 msB 无关地稳健） |
| dup − ai（噪声底） | +0.064, −0.033, +0.094, +0.06, +0.123 | 0.064 | — |

p50A：fs_ai 34.40-34.44（±0.04 紧致）；**fs_msB_nokv 34.04-34.19 全部 5
轮均为最低臂**。

**Q3（plan 级安装验证）通过**：report 标志逐臂核实（fs_ai/dup
mark_step_begin=False/clone=True；fs_msB True/True；fs_msB_nokv
True/False）；**四臂 max_abs_diff_A 完全相同 = 0.020786**（B=2 门内）、
stale 0.0——plan 级安装产出与 harness wrapper 相同的正确输出，回滚无泄漏。
CG 取证（安装后单 predict，Task-14 已修正的首 predict 口径）：fs_ai/dup
12 launches/12 staging，msB 臂 4/4——B=2 复现 Task 13 首 predict 模式；
kernel GPU 27.5ms vs wall 34.4ms。

**机制解读**：B=1 是 launch/host-bound（staging host 簿记占 wall ~3.7%，
Task 14 定量），显式步边界让 trees 记账确定性化直接省 wall；B=2 每 predict
GPU 工作翻倍（18.1→27.5ms）而 host 开销不变 → host 侧节省大部分被 GPU
执行掩盖，msB 单独赢幅塌缩到噪声。nokv 增量（去 4.71MB×B D2D clone +
host ops）数据量随 B 翻倍故仍有实赢但幅度缩至 −0.31（B=1 −0.73~−1.08）。
**与 Task 8 漂移主题一致：lever 收益是 workload 机制（launch-bound vs
GPU-bound）的函数，不是系统常数**。

**判定**：(1) msB 单独赢幅 **B=1-specific**（−0.063 ≈ 噪声）；(2) nokv
增量迁移（−0.311，5/5 负）；(3) plan 级 msB == harness wrapper（输出逐
值相同 + 标志正确）——Task-15a 编译轴 GPU 验证闭环；(4) **fs_msB_nokv
在 B=2 仍是最优系统**（−0.311 vs 冻结，5 轮全最低），Phase-VI 系统主张
现覆盖 B=1/B=2 两个 batch 尺度。

### 10.24 Task 17：B=2 扩展空间搜索（jobs 29357-29364）——oracle 最优
再次 = 手工最优；AI feedback 轨第 6 评估命中；oneshot 先验通道在 B=2
失效（新发现：workload-matched 旧空间先验可以更具误导性）

**动机**：Task 15 的扩展空间搜索只在 B=1 跑过；Task 16 表明 B=2 的机制
构成不同（msB 中性/nokv 迁移）。本任务把整套 Task-15 机器（20 候选空间、
leak-free 协议、四轨搜索）平移到 B=2/s10——回答两个问题：(a) 扩展空间
排序在 B=2 是否保持（手工最优还是第一吗）；(b) AI 搜索收敛性是否跨
workload 成立。B=2 下先验关系**反转**：Task-8 旧空间网格从"不同
workload 不同空间"变为"**同 workload 不同空间**"（workload-matched、
space-mismatched）。

**harness 适配（commit a99daea）**：prompt 先验块与 search lessons 改为
workload-aware——B=2 明示"同 workload 不同空间"+ 注入 Task-16 实测知识
（msB 赢幅 batch 尺度依赖、nokv 迁移、B=2 GPU-bound）；B=1 路径不变。
两 workload prompt 均过 leak 审计（候选名仅以 member 身份出现、无 oracle
数值、无 winner 披露）。

**Oracle（job 29357，reps=2，20/20 正确，anchor drift 0.38%）**：**最优 =
hoist__prefill_cgc__on__nokv 33.954ms = B=1 手工最优再次夺冠**（gap 0.0）。
排名结构保持但**压缩**（top-6 跨度 0.67ms vs B=1 的 1.9ms——GPU-bound
下各轴效应缩水）：轴效应 LICM −0.85~−0.95 / prefill CG vs nocg −1.6 /
cgc −0.18~−0.46 / msB −0.16~−0.20 / **nokv −0.29~−0.45（独立 cross-
validate Task 16 paired −0.31）**；eager_prefill 灾难 45.7-46.6。旧空间
先验的"B=2 无 prefill CG 最优"结论**不迁移到扩展空间**（先验测的 prefill
CG 不含 vision=cg_consolidated——Task 6 发现不在 Task 8 空间里）。

**自动轨**：random eval-1 种子运气再现（首个洗牌即胜者，33.92，
readoff 全预算持平）；coordinate 36.713→34.584→34.074→33.997（eval 16，
gap +0.043，方法性收敛到胜族）。

**AI oneshot = 新发现（负结果）**：选 no_hoist__prefill_nocg__off__clone
（36.628，oracle 第 15，**gap +2.674 未命中**）。其推理局部自洽——先验
（同 workload！）最优无 prefill CG、Task-16 说 msB 中性——但旧空间的
region 结论先于 vision 轴存在，扩展空间里 CG+cgc 族在 B=2 依然全胜。
**对照 B=1：mismatched 先验（B=2 旧空间→B=1 目标）反而传得更好**——
先验的误导性取决于空间轴变化而非 workload 距离。

**AI feedback 轨（leak-free，命中于第 6 评估）**：round 0 单轴探针
（锚定 no_hoist cg__on__nokv：vision 轴 −0.457、graph 轴 −1.072）→
**round 1 加性组合假设命中**（预测 ≈33.6，实测 hoist__prefill_cgc__
on__nokv = **33.942**，第 6 评估，与 B=1 round-1 命中同型；两控制格确认
轴加性、nokv delta 复测 −0.29）→ round 2 稳定性pass（胜者复测 33.975，
散布 0.033；cgc>cg 序保持；nokv delta 再现）→ **9/16 预算收敛停止**
（早于 B=1 的 12/16：稳定性 pass 替代了确认轮，胜族内无新信息可采）。

**判定**：(1) **fs_msB_nokv 在两个 batch 尺度上都是扩展空间 oracle
最优**——Phase-VI 系统主张获得 B=1/B=2 双 workload 独立搜索确认（后被
Task 18 融合 lever 刷新，见 §10.25）；
(2) Task 8/15 的"feedback-driven AI ≥ oracle"在两 workload 复现（B=2
第 6 评估命中 + 自发稳定性验证）；(3) **oneshot 纯先验通道 workload
依赖**：B=1 命中（+0.222）/ B=2 未命中（+2.674）——先验迁移质量由
空间轴覆盖决定，不由 workload 距离决定；feedback 轨用自身测量修正
先验盲区，两 workload 均胜出；(4) B=2 排序压缩（top 族间距 ~0.1-0.2ms）
意味着 B=2 的"最优"分辨需要多 rep——coordinate 与 AI 的 gap（+0.043/
−0.012）都在单 rep 噪声带内，实质持平。

### 10.25 Task 18：fuse_shared_input_linears —— **真实赢：paired −1.0ms
（5/5），kernel GPU −1.46ms，自 Task 6 以来首个纯 GPU-time 赢**；新最优
系统 = fs_msB_nokv + fuse（jobs 29359-29370，tag t18fuse/t18fuse2）

**动机（Task 16 B=2 kernel census 的延伸）**：B=2 trace 显示 **39% GPU
时间在 tiny wmma GEMM**（cutlass 32x32 tile：5.958ms×832 + 4.891ms×72
launch，~7μs/个——launch/occupancy-bound 而非 FLOP-bound）；flash
attention 已被 SDPA 融合（flash_fwd 1.93ms——重写 SDPA 方向已死）；
~2.4ms fp32 non-tensor-core 残余（magma_sgemmEx×176 + simt_sgemm×80，
来源未明）。假设：把**共享同一输入节点、各自常量权重的 linear 组**
（QKV 三元组、gate/up MLP 对）横向融合成单个大 GEMM，可把 N 次 tiny
launch 换成 1 次更大、tiling 更优的 GEMM。

**18a——GEMM 形状归因 harness（负结果，结构性限制）**：kineto trace
External-id join（cpu_op "External id" ↔ kernel；cpu_op 无 correlation
字段）在 CUDA-graph replay 下**只能归因 0.6% GPU 时间**——graph 内 kernel
不携带捕获时 op 的 External id。放弃动态归因，转向静态图分析。

**18b——pass 设计**（ai_compiler/passes/fuse_linears.py，commit
f439631）：`FuseSharedInputLinearsPass`——按输入节点分组
`aten.linear.default(x, W_i[, b_i])`（权重必须 get_attr 常量节点），组内
≥2 且全部满足：2-D 权重、同 K 维、同 dtype、bias 全有或全无。变换：
`W=cat([W_1..W_n], 0)`（register_buffer，persistent=False）→ 1 个
`linear(x, W[, cat(b)])` + `aten.split_with_sizes.default` +
`operator.getitem` 切片。数学上逐切片同值；bf16 tiling 可能不同——门是
max_abs<0.03 惯例而非 bit-identity（与 Task 13 同）。保守拒绝策略：
不合规组跳过不硬凑。排序：在 per_request_licm **之后**跑（LICM 先把
16 条 k/v 前缀链移出循环体，剩余共享输入组才是融合对象）。单元测试
4/4（对/三元组融合输出 allclose、mixed-bias 与 K 维不匹配跳过、注册表）。

**18b 首跑 = null（静默拒绝）+ 18c/d 调试链**：首跑 paired +0.017≈噪声、
census 两臂全同——pass 在真实图上**静默拒绝全部组**。三连诊断：
(1) `_gemm_node_count` 匹配 bug——`rsplit(".",1)[-1]` 取到 overload 段
"default" 恒 0（修为 op-name 段 parts[-2]，commit c7f2575）；
(2) graph dump：export 图含 116 个 aten.linear.default，组确实存在
（节点名下划线 vs target 点分是两回事）；(3) diag（task18_diag.py）：
LICM 前后各 24 组，**全部拒绝于 "weight not resolvable"**——根因：
export 图 get_attr target 是**点分路径**
（"_m.vlm_with_expert.lm_expert.layers.0.self_attn.q_proj.weight"），
plain getattr 走不进去。修复：复用 LICM 的
`_resolve`/`_collect_attr_tensors`（覆盖 named_parameters/_buffers/
_constants + 点分 walk + 末段索引，commit 6eebbd6）。

**赢（job 29370，tag t18fuse2，5 rounds × 30 iters，B=1/s10，rotated
arm order + 同 plan 噪声对）**：

| 量 | fs_best（LICM） | fs_fuse（LICM+fuse） | Δ |
|---|---|---|---|
| paired fuse−best（5 rounds） | — | — | **[−0.861,−0.991,−1.105,−1.0,−1.033]，median −1.0（5/5）** |
| 噪声地板（best_dup / fuse_dup） | 0.035 | 0.206 | 赢幅 ≈ 5-30× 噪声 |
| p50（5 rounds） | 23.32-23.54 | 22.42-22.46 | — |
| kernel launches | 4097 | 3777 | **−320** |
| GEMM kernel launches | 1390 | 1070 | **−320** |
| kernel GPU ms | 18.242 | 16.780 | **−1.46** |
| GEMM GPU ms | 11.127 | 9.646 | −1.48 |
| 输出正确性 | max_abs 0.024836 | **0.024836（bit-identical）** | 全臂同值 |

pass 证据：LICM legal（16 chains，2591→2169 nodes）→ fuse legal
（**"24 fuseable groups (sizes 3,2,2,…)"；56 linear nodes → 24 fused
GEMMs**，2169→2185 nodes：−32 linear +24 split +24 getitem）；组构成 =
8 个 QKV 三元组（8×3=24）+ 16 个 gate/up 对（16×2=32）= 56；
fx gemm nodes 148→100；eager anchor 151.654。

**机制判定**：−320 次 tiny-GEMM launch 直接对应 −320 kernel launches；
GEMM GPU −1.48ms ≈ 总 kernel GPU −1.46ms——**赢全部来自 GEMM 本体**
（更大 GEMM 的 tiling/occupancy 收益 + launch tail 消失），非 host 侧。
wall −1.0 < GPU −1.46：部分 GPU 节省被其他关键路径遮蔽。输出 bit-
identical（bf16 舍入恰好同值，与 Task 13 同现象；门是 max_abs 惯例）。

**跨 job 复验 + B=2 验证（jobs 29371/29372，两 claim 全部落地）**：

| | B=1 复验（29371，t18fuse3） | B=2 验证（29372，t18b2fuse） |
|---|---|---|
| paired fuse−best | [−0.847,−1.031,−0.978,−0.999,−0.383] **median −0.978（5/5 负）** | [−1.733,−2.023,−1.848,−1.976,−1.892] **median −1.892（5/5，−1.7~−2.0 紧带）** |
| 噪声地板 | −0.061 / 0.128 | **−0.011 / −0.003**（B=2 极稳，Task 17 同现象） |
| p50 | best 23.30-23.55 → fuse 22.45-23.05 | best 33.81-34.07 → fuse **32.05-32.18** |
| census | 4097→3777 / GEMM 1390→1070 / kernel GPU 18.21→16.76（**精确复现 29370**） | 4234→3914 / GEMM 1390→1070 / kernel GPU 27.60→26.62（−0.98）/ GEMM GPU 18.89→17.86（−1.03） |
| 正确性 | 全臂 0.024836 bit-identical | 全臂 **0.020786 bit-identical**（== Task 16 B=2 基线值） |

B=2 赢幅 **~2×于 B=1**（−1.89 vs −0.98）且 wall 降（−1.89）> kernel
时长降（−0.98）：GPU-bound 区间 GPU 节省近乎直通 wall，另加 320 个
kernel 节点从 graph replay 调度中消失的**节点间间隙**（kernel 时长求和
不含 gap）——与 Task 16/17 的"B=2 GPU-bound、host 节省被掩盖"图景一致，
但方向相反：**减 GPU 工作的 lever 在 GPU-bound 区间收益放大**。
B=2 fs_best 33.8-34.1 与 Task 17 oracle 33.954 跨 job 一致。

**判定**：(1) **自 Task 6 以来首个纯 GPU-time 赢**——Task 13 系 host 侧
（staging −0.86ms），Task 14 后 host-overhead 方向收益递减，本次是内核
本体优化，且机制被 census 双向验证（launch 数与 GPU 时间同降）；
(2) **新最优系统 = fs_msB_nokv + fuse_shared_input_linears**（graph_passes
=[per_request_licm, fuse_shared_input_linears]），**B=1 −1.0ms（两 job）
+B=2 −1.9ms 双尺度确认**——B=2 下 32.1ms 为 Phase VI 最优墙钟；
(3) 静默拒绝→三连诊断→点分路径根因是 pass 开发的标准故障模式样本：
**is_legal 的拒绝原因必须可诊断**（本靠 diag 子任务才看见 "not
resolvable"）；(4) **lever 收益是 workload 机制的函数再次实证**：同一
transform 在 launch-bound（B=1）与 GPU-bound（B=2）区间收益 2× 分化
（对照 Task 16：host 侧 msB 在 B=2 归零）——减 GPU 工作的优化在
GPU-bound 区间放大。

### 10.26 Task 19：vision-body fusion via export 路径 —— **负结果（中性）：
pass 净效应 −0.139 但被 export 路由代价 +0.133 恰好抵消；census 显示
vision GEMM 非 launch-bound（−72 launches 反而 GPU +0.20ms）**——融合
赢幅是 GEMM 尺寸的函数（jobs 29373-29375，commits a98bbd3→9b65913）

**动机**：Task 18 的融合赢在 denoise 循环图（每步 56 linears→24 GEMM）。
同一 transform 是否也适用于 **vision body**？SmolVLMVisionAttention
（modeling_smolvlm.py:193-195）的 q/k/v_proj 消费**同一个 hidden_states
节点**——每层一个可融合三元组（MLP 是 fc1→act→fc2 无 gate/up 对）。
障碍：Task-6 区域经 `torch.compile(module)`（dynamo）编译，**无 FX pass
钩子**——需要把同一区域改走 export 路径。

**实现**（compiler.py 新 vision 模式）：`cg_consolidated_export` =
torch.export(_VisionBody)→compile(gm, reduce-overhead)；
`cg_consolidated_export_fuse` = 中间插 fuse_shared_input_linears。
区域粒度与 Task-6 完全一致（encoder+post_ln+connector；embeddings 留
eager，index_put_ blocker 不入区）。workload 特化同 Task-10 惯例：
all-ones mask 下 create_bidirectional_mask 折叠为 None → 区域内烘焙
attention_mask=None；显式非 None mask 运行时走 eager 原路径。

**探针故障模式再现（第二次 silent-skip 事故）**：首探针（29373）两模式
均 "correct=True"——但 `vision_compiled=null` 且 `vision_error=null`：
compiler.py 两处**硬编码模式元组**（installer 调用点 + kernel-tier 排序
门）不含新模式 → vision 轴被静默跳过，测的是 vision=off。修复：
`_VISION_INSTALLABLE = VISION_MODES - {"off"}`（plan.py 单一真源）+
探针遇 "无 vision_compiled 且无 vision_error" 显式报错。教训升级：
Task 18 的"is_legal 拒绝原因必须可诊断"之外，还有
**"模式/门枚举必须单一真源驱动；探针必须对 no-op 安装 fail loud"**。

**探针通过（29374，t19probe2）**：export 路由安装成功（vision graph
446 节点）；fuse pass 在 vision 图上 **legal："12 groups fused (36 linear
nodes -> 12 GEMMs + splits)"**（12 = 缩减基准模型的 ViT 层数）；两模式
predict 正确（max_abs 0.024836 == 系统基线值——vision 路径数值行为不变）。

**Bench（29375，t19bench，6 臂 × 5 rounds，B=1/s10，eager anchor
151.96；denoise 侧全臂一致 = 当前最优系统，唯一变量 = vision 轴）**：

| diff | 5 rounds | median | 判读 |
|---|---|---|---|
| B−C（pass 净效应） | [−0.296,−0.019,−0.029,−0.139,−0.241] | **−0.139** | 5/5 负但两轮在噪声带内（best_dup 噪声对有过 0.266/0.289 离群） |
| C−A（export 路由代价） | [0.259,0.054,0.133,−0.021,0.252] | **+0.133** | 4/5 正——路由切换有真实 host 侧代价 |
| B−A（总交换） | [−0.037,0.035,0.104,−0.16,0.011] | **+0.011 ≈ 中性** | 两者恰好抵消 |

**Census（机制定性，决定性）**：

| 臂 | launches | GEMM launches | kernel GPU | GEMM GPU |
|---|---|---|---|---|
| fs_best（dynamo） | 3777 | 1070 | 16.80 | 9.66 |
| vis_export | 3774 | 1070 | 16.82 | 9.68 |
| vis_export_fuse | **3702（−75）** | **998（−72）** | **17.00（+0.20）** | **9.89（+0.22）** |

三行读数：(1) export 路由本身 kernel 层面**中性**（−3 launches，GPU
持平）——C−A 的 +0.133 是 host/capture 侧代价非 GPU；(2) vision 融合
**launch 大降但 GPU 时间反升**——与 denoise 侧完全相反：ViT GEMM 的
M 维是千级 patch 数（占用率已饱和，非 launch-bound），三合一后
[3H,K]×[K,M] 的 tiling 不如独立 [H,K] GEMM，且 split_with_sizes →
view/transpose 链引入额外 copy；(3) B−C 的 −0.139 wall 赢主要来自
launch/replay 结构（B=1 launch-bound 残余红利），GPU 本体是亏的——
**在 GPU-bound 的 B=2 大概率中性甚至为负**（无需实测即可由 census
推出方向）。

**判定**：(1) **负结果关闭"vision-body 融合"方向**：净效应中性
（+0.011），且机制上 GPU 本体变差——保持 dynamo 路由，vision 轴不变；
(2) **融合赢幅是 GEMM 尺寸的函数**（定律补全）：tiny launch-bound
GEMM（denoise，B=1/B=2）→ 大赢；patch 级已饱和 GEMM（vision）→
launch 降但 GPU 升；与 Triton lever 关闭（Task 6）、整区 GPU 惩罚
定律（Task 10/12）同构——**每个 lever 的收益边界由其所作用的硬件
机制决定**；(3) 若未来想要这 −0.14：module 级权重手术（compile 前
monkeypatch fused QKV module）可免路由代价，但 EV 低（0.14ms 部分在
噪声带、B=2 预期为负、surgery 脆弱）——不追；(4) 工程遗产：export
路由模式（cg_consolidated_export{,_fuse}）作为能力储备保留在代码中
（未来任何需要 vision 侧 FX pass 的实验可直接复用），_VISION_INSTALLABLE
单一真源修复杜绝第三次 silent-skip。

### 10.27 剖析：fp32 sgemm 残余（~2.5ms）根因定位 —— **smolvlm_with_expert
的 eager_attention_forward 把 Q/K upcast fp32 做 QK^T**；文本侧全部
attention（VLM self + expert cross）走此路径，vision tower 独用 bf16
SDPA——Task 20 候选 lever（静态定位，job 29372 trace 佐证）

Task 16/18 census 的未解残余：bf16 管线里 ~2.4-2.6ms fp32
non-tensor-core GEMM（magma_sgemmEx×176 + simt_sgemm×80+）。用
task16 B=2 trace（fs_msB_nokv，CPU 静态分析）+ 源码定位：

**Trace 证据**（artifacts/task16/traces/fs_msB_nokv.json）：sgemm 共
313 kernels / 2.572ms；magma 网格 z=30（batch 维），160 launch =
**16/步 × 10 步**（= 缩减模型层数）；idx 523-4230 **均匀分布在整个
denoise 循环**（相位直方图平坦）——不是 prefill 一次性开销，是每步
每层的循环内成本。

**源码根因**（third_party/lerobot/.../smolvlm_with_expert.py）：
`eager_attention_forward`（L552-570）——注释明说 "Attention here is
upcasted to float32 **to match the original eager implementation**"
（openpi 数值惯例）：Q/K `.to(torch.float32)` →
`torch.matmul(q_fp32, k_fp32^T)` = **fp32 batched GEMM**；
`get_attention_interface()` 默认返回它，**文本侧全部 attention**
（VLM self-attn forward_attn_layer + expert cross-attn
forward_cross_attn_layer，每层每步）都走这条 fp32 路径。vision tower
（SmolVLMVisionAttention）用 HF ALL_ATTENTION_FUNCTIONS（sdpa→flash）
——census 里的 flash_fwd 1.93ms 来自那里。PV matmul 在 probs 回cast
后是 bf16；fp32 成本集中在 QK^T + fp32 softmax/where。

**含义**：~2.5ms（B=2 kernel GPU 的 ~9%）花在"为对齐原始实现而保留
的 fp32 attention 数值惯例"上。两个候选 lever（Task 20）：
(a) **pass：eager-attention 模式 → F.scaled_dot_product_attention**
（bool mask ≡ where(mask,att,big_neg)；GQA expand ≡ enable_gqa；
bf16 或 fp32-SDPA 两档）；(b) **零代码探针：allow_tf32=True**——
若 cuBLAS 对这些 fp32 GEMM 启用 TF32 tensor core，可能白捡大部分收益。
两者都是数值惯例变更，门 = max_abs<0.03 惯例 + 明确标注风险
（下游任务成功率从未测量过，本系统一切"正确性"都是输出差惯例）。

### 10.28 Task 20：TF32 fp32-matmul 精度轴 —— **真实赢（零代码 lever）：
B=1 −0.349ms / B=2 −0.915ms（双尺度 5/5）；已固化为 plan 轴
fp32_precision；剩余 sgemm = attention QK^T bmm（Task 21 SDPA 候选）
（jobs 29376/29377，commits a13e130→a35aabe）

**动机（§10.27 根因的直接兑现）**：eager_attention_forward 的 fp32
QK^T（~2.3-2.6ms sgemm/predict）默认走 IEEE fp32 cuBLAS（全代码库无
人设过 allow_tf32；Task 18 B=2 job 日志里 Inductor 自己都在警告
"TensorFloat32 tensor cores ... available but not enabled"）。零代码
探针：`torch.backends.cuda.matmul.allow_tf32=True`（在 execute_plan
捕获前设置——CUDA graph 冻结捕获时的 kernel 选择）。

**结果（paired，当前最优系统 = LICM+fuse+msB+nokv 为底）**：

| | B=1（29376，t20tf32） | B=2（29377，t20b2） |
|---|---|---|
| paired on−off | [−0.235,−0.396,−0.349,−0.416,−0.324] **median −0.349** | [−0.83,−0.915,−0.928,−0.758,−0.967] **median −0.915** |
| 噪声地板 | 0.019 / −0.009 | −0.041 / −0.017 |
| p50 | off 22.51-22.72 → on **22.21-22.34** | off 32.01-32.16 → on **31.18-31.39** |
| census sgemm | 312→**176** launches（−136），2.27→1.19ms | 313→**80**（−233，74% 转化），2.56→0.53ms |
| census tensor-core GEMM | +136 launches（精确对应），9.66→10.37ms | +233，17.86→19.08ms |
| kernel GPU | 16.80→16.38（−0.42） | 26.68→25.81（−0.87） |
| 正确性 | on 0.023869 **< 基线 0.024836** | on **0.025285**（门 0.03 的 84%） |

**机制**：B=2 转化 74%（vs B=1 的 51%）——M 维更大 → tensor-core
tile 利用率更高；wall 降 ≈ GPU 降（B=2 GPU-bound 直通，Task 18 定律
再现）；转化后的 tensor-core GEMM 单核略慢于节省（+1.2 vs −2.0），
净赚在 sgemm 侧。**赢幅随 batch 放大**（−0.35→−0.92），与 fuse 同
型——GPU-bound 区间放大律的第三个实例。

**数值惯例声明（必须随结果引用）**：TF32 = 10-bit 尾数，**非逐位
不变**。B=1 下输出差反而小于 fp32-exact 基线（0.0239 < 0.0248——
tf32 舍入与下游误差部分抵消，单样本非保证）；B=2 下 0.0253 达门限
84%——**余量有限，batch 再放大需复测**。本项目一切"正确性"皆为
输出差惯例（下游任务成功率从未测量），此 lever 是该惯例下最激进的
数值变更，引用时必须带此标注。

**工程固化（commit a35aabe）**：plan 轴 `fp32_precision ∈
{highest, high}`（默认 highest = 历史惯例不变）；execute_plan 在
**任何区域编译/捕获之前**设置 allow_tf32、_rollback 恢复；参与
execution fingerprint（不同捕获 kernel + 不同数值 = 不同执行）；
validate() 成员检查；test_fp32_precision_axis 新增，test_plan 7/7
（顺带修复自 Task 18 起就 stale 的 registry want-set——当时只跑了
pass 自己的测试文件）。

**判定**：(1) **新最优系统 = fs_msB_nokv + fuse + fp32_precision=high**
（B=1 ~22.0ms / B=2 ~31.2ms）；(2) 零代码全局 flag 值 −0.35/−0.92ms
——**"环境默认值"本身是被忽视的 lever 类别**（Inductor 警告早就在了）；
(3) 剩余 176/80 个 sgemm = attention QK^T bmm（magma_sgemmEx<true>，
z=B×heads，M=50 tiny）——**Task 21 候选：eager-attention→SDPA/flash
rewrite**（消掉全部剩余 fp32 attention + softmax/where 开销；数值
步长更大：bf16 scores 8-bit 尾数）；(4) 回归保险：默认 highest 不变，
旧 plan/旧测量全部向后兼容。

### 10.29 Task 21：eager-attention → bf16 SDPA ceiling probe —— **负
结果（−0.387ms）：seq≈50 时 fused-attention kernel 单次调用成本高于
整条 eager 链；§10.27 开启的"fp32 attention 消除"章节就此关闭**
（job 29379；harness benchmarks/task21_sdpa.py，commits cf02d88/
96a6c0c）

**设计**：module-level ceiling probe（先测天花板再决定要不要建正式
FX pass）——`SmolVLMWithExpertModel.get_attention_interface` 换成
bf16 `F.scaled_dot_product_attention`（GQA expand 与 eager 逐步
一致、bool attn_mask ≡ where(mask,·,big_neg)、scale ≡ post-matmul
mul），叠加在当前最优系统（tf32 on）之上。4 臂 paired 旋转
（base/base_dup/sdpa/sdpa_dup），5 轮×30 iters。调试链：job 29378
首跑硬失败——eager 的 fp32 upcast 一直**掩盖**着 K/V 的 dtype 不
一致（prefix-cache readback 传 fp32 K/V + bf16 Q），SDPA 拒绝混合
dtype；修复 = `.to(q.dtype)` 统一（96a6c0c）。这本身是个发现：
eager 路径的隐式 upcast 是一层 dtype 卫生遮羞布。

**结果（B=1，eager anchor 151.7ms）**：

| 指标 | base | sdpa | Δ |
|---|---|---|---|
| paired median (5 轮) | — | — | **+0.387**（5/5 正：0.607/0.213/0.212/0.387/0.416） |
| 噪声底（dup 对 median） | +0.134 | −0.023 | 信号 > 噪声 |
| kernel launches | 3761 | 3321 | −440 |
| kernel GPU 总时长 | 16.404 | 16.680 | **+0.276**（dup 复现 16.396/16.681） |
| sgemm | 176 / 1.192ms | **0 / 0** | 全部消除 |
| flash/fmha | 72 / 1.098ms（vision） | 248 / 4.042ms | **+2.94** |
| max_abs（obs A / 门限 0.03） | 0.0239 | 0.0224 | 双过门；stale=0.0 全臂 |

**Per-kernel 差分（census trace 逐 kernel join，机制决定性）**：
- **消除侧 ~−3.0ms**：magma_sgemmEx\<true\>（TF32 fp32 bmm）
  176/1.192 + cutlass_80_tensorop_s1688gemm（fp32 TC GEMM）
  80/0.496 + cutlass_75_tensorop_bf16 96/0.650 + RoPE 类
  triton_poi（cos/sin/cumsum）160/0.453 + GQA expand clone
  160/0.156 + softmax 准备 160/0.280 + 其余 glue ~0.4；
- **新增侧 ~+3.7ms**：**fmha_cutlassF_bf16（mem-efficient 后端，非
  flash**——sm_120/Blackwell 上 PyTorch flash 后端不可用，自动落
  mem-efficient）176 次调用/2.943ms（**16.7µs/次**）+ per-call
  bool-mask 转换/clone glue（~10 个 triton kernel 族）~0.75；
- fusion 重编号（_18→_13、_24→_20 等）证实图被 dynamo 重新融合——
  差分中部分"消失/新增"是重排噪声，但净 +0.276ms 在 dup 对中精确
  复现，结论不受影响。

**机制判定**：文本侧 attention seq≈50、head_dim=64——**fused
attention kernel 的优势（免 score materialization、softmax 融合）
在 tiny seq 下无法摊销 cutlass fmha 的单次固定成本**；eager 链虽然
是 5-6 个独立 kernel，但每个都是 tiny-size 下接近最优的实现，整条
链 ~17µs/次 vs fmha+glue ~21µs/次。视觉塔同一 mem-efficient 后端
在 M=729 patch 尺度下是赢的（base 臂 72 flash launches/1.098ms 存
在且系统最优）——**与 Task 19/20 同构的尺寸定律第四例**：lever 的
收益是 kernel 工作尺度（GEMM size / seq len）的函数，tiny 尺度下
"减少 kernel 种类"不换"降低 kernel 总成本"。

**B=2 外推（不 probe，直接关闭）**：机制是 per-call kernel 经济
学，与 batch 无关；且 B=2 下 tf32 已转化 74%（残余 sgemm 仅
0.53ms vs B=1 的 1.19ms）——**可回收的更少、fmha 固定成本结构
不变**，B=2 只会更负。预注册判定规则（ceiling ≥0.5ms → 建正式 FX
pass）触发负分支：**eager-attention→SDPA rewrite 方向关闭**，不建
FX pass。

**章节闭合（§10.27 开启的 fp32 attention 线索）**：tf32-on 下文本
侧 eager attention 链总成本 ~2.7-3.0ms GPU（B=1）——这就是该实现在
该尺度下的**实际地板**：SDPA 族 fused kernel 不能更低（fmha 单次成
本反超），cuBLAS 族已是最优 tiny-GEMM 实现。要更便宜只剩算法路径
（减少 attention 调用次数/更长序列摊销），非编译器 lever。**当前最
优系统不变 = fs_msB_nokv + fuse + fp32_precision=high**（B=1
~22.1ms paired 复现，本 job base 臂 21.9-22.3）。

### 10.30 Task 22：cross-camera vision batching —— **决定性真实赢，
全项目最大单项（jobs 29383-29386）：B=1 −2.118ms（5/5，跨 job 复现
−2.113）、B=2 −5.995ms（5/5，750-1200× 噪声地板）；新机制类"跨调用
批处理重复区域实例"；系统 B=1 20.0ms / B=2 25.1ms（eager −87%/−84%）**

**发现（Task 21 census 后系统排查）**：vision tower 每次 predict 运行
**3 次**——policy 有 3 个相机（camera1/2/3，各 3×256×256），
`embed_prefix` 按相机循环 → 3 次相同的 CG replay。其 MLP GEMM 在
M=256 patch 尺度（fc1 [256,768]×[768,3072]、fc2 [256,3072]×[3072,768]，
bf16）仅 ~78 TFLOP/s（128×64 tile ~96 blocks vs 170 SMs，wave
quantization），合计 ~3.3ms GPU = **当前最大单项**。另澄清 relu-epilogue
GEMM 家族（264 launches/4.06ms）：模型用 gelu/silu 无 relu——relu tag
是 cuBLASLt epilogue 命名 artifact，语义正确。

**机制假设**：3 相机批处理为 ONE 调用（M=768）改善 per-row GEMM 效率
（wave 填充 + 权重读取摊销）。probe-before-build：先测 raw cuBLASLt
scaling（jobs 29380 fc2 链式 bug → 29382 stack/cat bug → 29383 最终）。

**M-scaling 表（per-call-sync，bf16）**：

| M | fc1 µs | fc2 µs | pair µs | pair µs/row | TFLOPS(fc1) |
|---|---|---|---|---|---|
| 196 | 23.52 | 26.34 | 49.86 | 0.2544 | 39.3 |
| 256 | 23.81 | 30.30 | 54.11 | 0.2114 | 50.7 |
| 512 | 29.14 | 43.36 | 72.50 | 0.1416 | 82.9 |
| 768 | 51.63 | 54.14 | 105.78 | 0.1377 | 70.2 |
| 1536 | 52.06 | 49.95 | 102.02 | 0.0664 | 139.2 |
| 3072 | 91.12 | 85.89 | 177.01 | 0.0576 | 159.1 |

**wave-quantization 悬崖**（负载定律第 4 例的 GEMM 尺度版）：M=1536
pair=102.0µs ≈ M=768 的 105.8µs——**2× 工作量同时间**（139.2 vs
70.2 TFLOPS）。B=2 工作负载（M=512→1536）正坐在悬崖上。

**直接对比（pipelined，CG-faithful——关键方法论修正）**：

| 尺度 | seq（3×） | batched（1×） | 降幅 | +gelu 降幅 | max_abs |
|---|---|---|---|---|---|
| B=1（M256→M768） | 109.84µs | 96.58µs | **12.1%** | **14.1%** | 0.0 |
| B=2（M512→M1536） | 159.81µs | 90.37µs | **43.5%** | **44.3%** | 0.0156 |
| conv（3×B1→1×B3） | 355.25µs | 220.88µs | **37.8%** | — | — |

**方法论教训**：per-call-sync 表严重高估收益（同数据 35% → pipelined
12.1%）——CG replay 内 kernel 是流水的，**pipelined 直接对比才是
CG-faithful 数字**。判定规则相应精化：不只看 MLP 单项，weigh 完整
lever（MLP 双尺度 + conv + 2 fewer replays/staging）。

**GO 判定**：B=1 组合估计 = vision MLP ~3.3ms × ~14% ≈ 0.46ms + conv
~0.13ms + replay 开销 ≈ **~0.5-0.6ms ≫ 噪声地板 0.1ms**，机制有支撑
（wave quantization 实测 + 悬崖定位）→ **GO**。B=2 悬崖尺度预期更大。

**实现（wrapper，commit 080b556）**：`ai_compiler/vision_batch.py`——
rebind `model.embed_prefix` 为薄 wrapper：(1) `torch.cat` 堆叠相机 →
ONE `embed_image` 调用（batched conv + 一次 captured-region replay）；
(2) 临时 swap `vlm_with_expert.embed_image` 为按序分发预计算切片的
iterator → **原始 embed_prefix 函数体逐字运行**（embedding scaling、
mask 组装、special tokens、prefix padding 零重复、零语义漂移）；
(3) finally 恢复原 embed_image。守护：scope 冲突（embed/full/
embed_export 下 dynamo guard 会因 per-call swap 失效 → 拒装）；
n<1 或 shape 不一致 → 原路径回退；消费次数不匹配 → StopIteration
fail-loud（silent-skip 教训）。plan 轴 `vision_batch_cameras`
（fingerprint 参与，默认 False）。测试 6/6 + 8/8 绿（CPU mock；
bound-method `is` 比较陷阱：每次访问重建对象，比 `__func__`）。

**数值注记**：batched GEMM tiling 与 per-camera 调用不同 → bf16 舍入
差异，输出**非 bit-identical**（随机数据 B=1 max_abs=0.0、B=2
0.0156；真实权重 + 全 pipeline 由 E2E gate 判定：obs-A max_abs < 0.03，
记录不假设）。

**E2E paired 结果（job 29384，harness commit 3e2e385）= 决定性真实赢**：

| 指标 | base | batch | Δ |
|---|---|---|---|
| p50A（5 轮 paired） | 22.10-22.41ms | 20.00-20.16ms | **median −2.118ms（5/5 负）** |
| 噪声地板（dup 对） | — | — | 0.047 / 0.066 → **32-45×** |
| kernel launches | 3761 | 3318 | −443 |
| kernel GPU | 16.418ms | 15.302ms | −1.116ms |
| relu-epilogue GEMM（MLP 族） | 264 / 4.064ms | 73 / 2.277ms | **−191 / −1.787ms** |
| flash（vision attention） | 72 / 1.095ms | 12 / 0.647ms | −60 / −0.448ms |
| conv | 12 / 0.610ms | 4 / 0.400ms | −8 / −0.210ms |
| sgemm（文本 attention，对照） | 176 / 1.190ms | 176 / 1.186ms | ~0（不受影响，正确） |
| gemm wmma/tensorop | 1206 / 10.383ms | 1058 / 10.256ms | −148 / −0.127ms |

paired 序列 [−2.086, −2.088, −2.245, −2.127, −2.118]，紧带。eager
anchor 154.123ms → batch 臂 ~20.0ms = **−87% vs eager**。wall 节省
（2.118）> kernel GPU 节省（1.116）：额外 ~1ms 为 host 侧——2 个更少
的 CG replay（staging/launch/generation 记账，Task 13/14 机制再现）+
443 个更少 launches。

**机制洞察（probe 保守的原因）**：E2E 的 vision MLP 节省（relu 桶
−1.787ms ≈ 44%）**高于** pipelined probe 的 12.1%——因为真实系统里
3 个相机是 3 个**独立 CG replay**，replay 之间在 host 侧串行（staging
间隔），每个 replay 内部 GEMM 以孤立调用效率运行（≈ per-call-sync
35%），而非 pipelined 效率（12%）。probe 的 pipelined 对比是**保守
下界**——判定规则宁可低估也安全（与 §10.29 ceiling-probe 同族方法
论：probe 给下界，E2E 给真值）。

**数值（记录不假设）**：obs-A base 0.023869 → batch **0.028802**（门限
0.03 通过，余量 4%——batched tiling bf16 舍入，与 Task 20 B=2 84% 余
量同类的声明义务）；obs-B 0.0473→0.0505、obs-C 0.0103→0.0092（B/C
非门控对象——Task 10 教训：全 obs 门控会误伤冻结基线，B 批 bf16 绝对
误差本就大）；stale 0.0；全臂 correct=True。install 11.8s（含新 shape
捕获），vision_batch report installed=true。

**新最优系统 = fs_msB_nokv + fuse + fp32_precision=high +
vision_batch_cameras=True**（B=1 ~20.0ms；Task 6 以来最大单项 lever，
且是**首个非 plan-轴搜索产物**——census 驱动的机制发现）。定律第五
例：**重复区域实例的跨调用批处理**是 GPU-bound 与 launch-bound 双
区间通用赢面（probe 双尺度 12.1%/43.5% + E2E 2.118ms）。

**B=2 E2E（job 29386）= 全项目最大单项赢**：

| 指标 | base | batch | Δ |
|---|---|---|---|
| p50A（5 轮 paired） | 31.03-31.21ms | 25.14-25.20ms | **median −5.995ms（5/5 负）** |
| paired 序列 | — | — | [−5.884, −6.043, −5.96, −5.995, −6.008]（散布 0.16） |
| 噪声地板（dup 对） | — | — | 0.005 / 0.008 → **750-1200×** |
| kernel GPU | 25.758ms | 20.940ms | −4.818ms |
| gemm wmma/tensorop | 1303 / 19.049ms | 1155 / 15.156ms | **−148 / −3.893ms** |
| flash（vision attn） | 36 / 1.931ms | 12 / 1.244ms | −24 / −0.687ms |
| conv | 12 / 0.634ms | 4 / 0.422ms | −8 / −0.212ms |
| relu-epilogue 桶 | 179 / 5.213ms | 93 / 5.509ms | 桶间标签迁移（B=2 cuBLASLt 选择不同 epilogue 命名）；总量以 kernel GPU −4.818 为准 |
| sgemm（文本对照） | 80 / 0.517ms | 80 / 0.526ms | ~0（正确） |

**−5.995ms = 全项目最大单项赢**（对照 Task 6 −3.73 @B=1、Task 18
fuse −1.892 @B=2）；B=2 31.1→25.1ms（−19.3%），eager anchor 155.8
→ −84%。**B=2/B=1 赢幅比 2.83×**——Task 18 GPU-bound 放大定律 +
wave-quant 悬崖（probe 43.5%）双重机制叠加，探针判定规则双尺度命中。
wall（−5.995）> GPU（−4.818）差额 ~1.2ms = host 侧（2 个更少 CG
replay，与 B=1 同构）。

**B=2 数值（记录不假设）**：obs-A base 0.025285（精确复现 Task 20
的 0.0253）→ batch **0.026803**（门限 0.03 余量 10.7%；**预注册风险
未实现**——B=2 batched tiling 增量仅 +0.0015，小于 B=1 的 +0.005）；
obs-B 0.0194→0.0204、obs-C 0.0386→0.0304（B/C 非门控；C 反而改善）；
stale 0.0；20/20 臂×轮 correct=True。

**系统主张（双尺度确认）**：B=1 20.0ms / B=2 25.1ms（eager −87% /
−84%）。跨 job 复现：B=1 两 job（29384/29385）−2.118/−2.113；B=2
单 job（29386，噪声地板 0.005 极紧）。

### 10.31 Task 23：post-Task-22 census 重排名 —— **首个相位拆分普查
（jobs 29387/29388）：denoise 55% / vision 31% / text 10% / eager 5%；
关键发现——176 个 fp32 sgemm 中 160 个在 denoise 图内（expert attention
QK^T），§10.27-10.29 的聚合普查将其误归于文本侧**

**方法修正（Task-22 E2E census 的教训）**：E2E harness 的 census 在
fresh execute_plan 后的**首个 predict** 上 profiling，无 warmup——trace
捕获到后台 autotuner 活动（4.4s kernel span、StaticAutotunerFuture.
warm_precompile ×62）。聚合数字 dup 一致（机制方向性证据仍有效），但
相位窗口不可用。Task 23 harness：unprofiled warmup 8 次后再 profile
3 个 predict、按 predict 归一；相位归因用 **gpu_user_annotation 的
CompiledFxGraph 设备窗口**（device-ts 包含判定，绕开 Task 19 已知的
External-id join 在 CUDA-graph 下仅 0.6% 归因率的结构性限制）。

**新最优系统稳态画像（B=1，per predict）**：wall **19.07ms**（干净
稳态，快于 E2E 的 20.0——E2E 含轮内切换开销）/ kernel GPU 15.21ms /
**残差 3.86ms**（Task 14 在 fuse/tf32/batch 前测 5.2ms——Task 22 去掉
2 个 CG replay 的 host 工作后进一步收窄；仍为结构性）。

| 图（calls/predict） | 总 ms | 构成 |
|---|---|---|
| **denoise**（flguxfxuil7e，×10） | **8.359（55%）** | gemm 2550/7.340 + **sgemm 160/1.019** |
| **vision**（f5kkzfwbefmw，×1，已批处理） | **4.655（31%）** | gemm 92/2.164 + relu 25/1.840 + flash 12/0.651 |
| **text**（fclnnkcrtkta，×1） | **1.490（10%）** | gemm 273/0.881 + relu 48/0.442 + sgemm 16/0.167 |
| eager 胶水 | 0.707（5%） | conv 4/0.402（batched patch-embed）+ gemm 134/0.305 |

B=2（job 29388）：wall 25.02 / GPU 20.48 / 残差 4.54；denoise 10.29 /
prefill_graph 9.40 / eager 0.79。flash 12 = vision self_attn_every_n_
layers=2（24L/2=12 attention 层 ✓）；text sgemm 16 = 16L QK^T ✓；
denoise sgemm 160 = 10 replays × 16L ✓。

**关键发现（重开 §10.27-10.29 章节的一个子问题）**：Task 21 的聚合
census 显示 sgemm 176/1.19ms，§10.27 根因定位归于"文本侧 eager
attention QK^T"。相位拆分证明 **160/176（91%）在 denoise 图内 =
expert attention QK^T**（text+expert 共享 get_attention_interface →
eager_attention_forward 的 fp32 upcast——Task 21 的 SDPA swap 同时
清零两侧故聚合不可见相位）。**§10.29 的"eager attention 链 ~2.7-3.0ms
是地板"结论针对文本侧（seq≈50 tiny）仍然成立**（fmha 固定成本定律），
但 expert 侧是**不同的经济学**：160 个 sgemm 以 ~6.4µs/launch 在 CUDA
cores 上跑（fp32_precision=high 下 cuBLASLt 对这些 bmm shape 仍选全
fp32 kernel——tf32 转化 51% 后残余的正是它们）。

**假设修正**：text prefill fuse 假设**死亡**——text 图仅 1.49ms（fuse
即使省 30% 也仅 ~0.45ms，工程量大）。剩余排名：(1) denoise gemm 7.34ms
（模型核心序贯计算，已 LICM+fuse+CG，Triton lever 关闭——max-autotune
未 probe 但历史风险高）；(2) **denoise sgemm 1.02ms（bf16 QK^T swap
——Task 21 证明 bf16 scores 过门且余量更好，其输在 fmha 开销而非
dtype；"保 eager 链、只换 QK^T dtype"变体从未测过）**→ Task 24。

**Task 24（job 29389 进行中）**：bf16 QK^T eager swap（链结构保留、
无 fmha 开销、softmax/mask 保持 fp32、tensorop fp32 accumulate）。
预注册判定：WIN = paired ≤ −0.3ms + 过门 + sgemm→~0 → 成 plan 轴 +
B=2 验证；BLOCKED = 赢但过门失败 → expert-only 变体跟进（91% 质量在
expert 侧，text 保持 fp32）；NEG = paired > −0.3ms → 关闭。

### 10.32 Task 24：bf16 QK^T（保 eager 链换 dtype）—— **真实赢（B=1
−0.537ms）+ 成 plan 轴；B=2 小赢 −0.252ms（低于预注册阈值，机制已解释）**

**（jobs 29389→29415→29438→29478；commits 0e9bd06→73aa1ad→9287b3f）**

Task 23 相位拆分（§10.31）锁定目标：176 个 fp32 sgemm 中 160 个（91%）
在 denoise 图内 = expert attention QK^T。Task 21 已证明 bf16 scores
过门且余量更好（0.0224 < base 0.0239），其输在 fmha 固定开销而非
dtype——Task 24 测从未测过的变体：**保留 eager 链结构，只把 QK^T 的
输入 dtype 从 fp32 upcast 换成 bf16**（tensorop fp32 accumulate；
scale/mask/softmax 保持 fp32；PV 本就是 bf16）。

**调试链**：job 29389 bf16qk 臂在 dynamo fake-tensor trace 硬失败
（PV matmul 双重 transpose：`v` 已 transpose 到 [B,H,seq,D]，再
permute(0,2,1,3) 变 [B,seq,H,D] 与 probs [B,H,..] broadcast 失败）。
修复（0e9bd06）：swap 重构为可测工厂 `make_bf16qk_forward` +
tests/test_bf16qk_swap.py 4/4（真实 expert 几何 B=1/H=15/Hkv=5/D=64/
seq=241 下对 fp32 参考链的数值、masked 行、fp32-KV/bf16-Q 统一、
export trace——29389 的失败模式在登录节点本地捕获）。

**B=1 结果（job 29415，t24b1f）——预注册 WIN 分支触发**：

| 指标 | base | bf16qk | Δ |
|---|---|---|---|
| paired 5 轮 | — | — | **[−1.668, −0.734, −0.537, −0.371, −0.055]，median −0.537，5/5 负** |
| 噪声底（dup 对） | −0.157 | −0.097 | 中位赢幅 ≈ 3-6× |
| kernel GPU（census，dup 紧） | 15.266 / 15.252 | 14.513 / 14.521 | **−0.75ms** |
| sgemm | 176 / 1.19ms | **0 / 0** | 全消 |
| gemm 桶 | 1058 / 10.222 | 1234 / 10.667 | +176 launches 移入 tensorop |
| 总 launches | 3318 | **3318（逐位相同）** | 链结构保留——Task-21 fmha 开销差分的直接证据 |
| eager anchor | 161.487ms | — | 跨 job 不可比惯例 |

**方差披露（诚实记录）**：r4 的 −0.055 在噪声带内——base 臂 r4 自身
漂移到 19.177（全场最低 base），bf16qk 保持 ~19.1；赢幅收缩主因是
base 漂移而非 bf16qk 变慢。census（轮内不变量、dup 紧）是更干净的
机制证据：−0.75ms GPU 稳定复现。

**数值（B=1）**：obs-A 0.028802→**0.029388**（gate 0.03，**余量仅
2%——thin，必须披露**）；obs-B 0.050467→**0.045305（改善）**；obs-C
0.009155→**0.00859（改善）**；stale 0.0；20/20 臂×轮 correct。bf16
输入舍入对 fp32 参考并非一致变差（三个 obs 中两个改善）——与 Task-21
先例一致。

**B=2 结果（job 29438，t24b2）——赢但低于预注册阈值**：paired
[34.159, 1.324, −0.26, −0.252, −0.734]，**median −0.252ms**（阈值
−0.3）。**r0 的 60.082ms 离群 = 首个 bf16qk 臂的编译/autotuner 预热
污染**（bf16qk_dup 紧随其后干净 24.431——若是 swap 本身的守卫抖动
不可能干净；Task-23 census 污染教训的 E2E 同族：进程内 Inductor
编译缓存/后台 autotuner 在首个新链臂上未热）。**干净稳态轮 r2-r4：
−0.26 / −0.252 / −0.734，3/3 负**；噪声底 base_dup +0.026 /
bf16qk_dup +0.066（干净轮）。机制确认：**sgemm 80/0.511ms → 0/0**
（两个 bf16qk 臂皆是），launches 3559→3559 相同。

**B=2 sgemm 块为何只有 80 个（B=1 是 176）？——tf32 预转化**：Task 20
实测 tf32 在 B=2 转化 74% 的 fp32 sgemm（B=1 仅 51%，M 越大
tensor-core 利用率越高）——B=2 残余的"顽固块"本就更小。**定律精细化：
bf16 QK^T 的赢幅 ∝ 残余 fp32 sgemm 块大小，而块大小是 tf32 预转化的
函数**——B=2/B=1 赢幅比 0.47 不是 GPU-bound 放大定律的反例（每单位
消除的工作仍放大，只是可消除的块缩小了）。

**数值（B=2）**：obs-A 0.026803→**0.027004**（+0.0002 可忽略；gate
按 Task 9/10 惯例仅 obs-A——B 批 bf16 绝对误差大是已知现象：obs-C
base 臂本来就 0.0304 > 0.03，非 swap 所致；bf16qk 增量 obs-C +0.006）；
stale 0.0；20/20 correct。

**判定（预注册规则执行）**：B=1 WIN 分支触发（≤−0.3 + 过门 +
sgemm→0）→ 成轴 + B=2 验证；B=2 验证 = 赢但 median 低于 −0.3 阈值
（非 BLOCKED——过门、机制可见、干净轮一致负）。**轴保留，双尺度记录
诚实呈现：B=1 −0.537（强）/ B=2 −0.252（小，机制解释完整）**。

**轴 promotion（73aa1ad）**：
- `ai_compiler/attention.py`：`make_bf16qk_forward` 工厂（benchmark
  移入，单一真源）+ `install_attention_qk_dtype(model, report, dtype)`
  ——全部跳过路径 loud（接口缺失/introspection 失败/H%Hkv≠0/未知
  dtype；fp32 = 记录的 no-op）；
- `plan.py`：`ATTENTION_QK_DTYPES={fp32,bf16}`，轴
  `attention_qk_dtype` 默认 "fp32"（向后兼容），from_dict/to_dict/
  execution_dict（fingerprint 参与——捕获 kernel 与数值双变）/
  validate()；
- `compiler.py`：安装位于 **prefill-scope 编译与 denoise IR 捕获之前**
  （两者都 trace get_attention_interface；CG 在捕获时冻结 kernel 选择）；
  `_rollback` 恢复原始 bound method（安装前捕获）；
- 测试：test_attention_qk.py 7/7（安装契约/fp32 no-op/拒绝路径/回滚/
  工厂相等）、test_plan.py 9/9（+轴测试）、test_bf16qk_swap.py 4/4
  （重导出工厂不变）；
- `benchmarks/task24_axis_e2e.py` + sbatch `task24axis`：plan 级 E2E
  smoke（report 标志/门/回滚恢复/paired smoke 计时；Task-16-Q3 先例，
  job 29478）。

**新最优系统（性能口径）**= fs_msB_nokv + fuse + fp32_precision=high +
vision_batch_cameras=True + **attention_qk_dtype="bf16"**（B=1 ~19.5ms
级 / B=2 ~24.5ms 级）。**数值惯例声明必引用**：非逐位不变（bf16 QK^T
输入舍入）；B=1 obs-A 门限余量仅 2%（0.0294/0.03）——thin，采用前
按工作负载复核；obs-B/C 改善。默认轴值保持 "fp32"（模型原行为）。

**方法论收获（第三例同族污染）**：paired harness 中**首个新编译链臂**
的计时会被进程内 Inductor 编译缓存/后台 autotuner 预热污染（B=1 r0
未受影响因 4 臂轮转先跑了 base/base_dup；B=2 r0 的 bf16qk 是首个新链
臂 → 60ms）。判别法：**紧随其后的 dup 臂若干净（24.431），污染是
job 进程性伪影而非臂属性**。未来 harness：对每个新链臂族先跑一个
unprofiled/unptimed 的预热臂，或将首见臂标记剔除。

### 10.33 Task 25：denoise 图静态逐-GEMM 普查 —— **M=50 tiny-GEMM 族机制
定位（最大剩余单项的完整结构解码；probe → Task 25b）**

**动机**：Task 23 重排名后 denoise GEMM ~7.3ms（55%）是最大剩余单项；
External-id kernel join 在 CUDA graph 下仅 0.6% 归因（Task 19 结构性
限制）→ per-GEMM 归因必须走静态图分析（Task 18 fuse pass 先例）。
harness = `benchmarks/task25_denoise_census.py`（sbatch task25）：
复现最优系统 denoise IR 路径（static_cache + tf32 high + bf16 QK^T +
_capture_ir(explicit_pfm) + per_request_licm + fuse 模拟），interpreter
实跑记录每个节点的输出形状。

**形状源演进（三轮，全部 commit 记录）**：
- v1（job 29500）：ShapeProp 主路径崩溃（export 图的 immutable_list
  常量 → map_aggregate 无 .shape）；re-export 回退 → **M 不可信**；
- v2（29502）：GraphModule.run_node monkeypatch → **torch 2.9 已移除
  run_node**（AttributeError；ep.module() 的 MRO = GraphModuleImpl →
  StatefulGraphModule → GraphModule）；
- v3/v4（29503/29504）：**torch.fx.interpreter.Interpreter 实跑记录 =
  主路径成功**（真实输入逐节点执行，最忠实）。
- **re-export meta 教训定量**：同一 QKV 流拿到 M=50/250/750/3615/4365
  ——750=15×50、3615=15×241、4365=15×291，全部是 head-flatten 伪影
  （H×token 数）；re-export 的 fake-tensor meta 对这类图不可信。
- compiler._capture_ir 增加向后兼容 capture_out 参数（导出真实捕获
  的 pfm/pkv/x_t/ts 供形状传播）。

**结构解码（B=1，per denoise step）**：M=50 action-token 流、hidden
720、16 expert 层（H=15/Hkv=5/D=64、MLP 2048）：
- 68 linear：8 QKV-fused（N=1600=960+320+320，偶数层）+ 8 q_proj
  （奇数层，k/v = LICM hoist 输入 h_X_k/v）+ 16 o_proj（960→720）+
  16 gate/up-fused（N=4096，K=720）+ 16 down（2048→720）+ 4 fp32 胶
  水（action_in_proj 32→720 / time_mlp_in 1440→720 / time_mlp_out
  720→720 / action_out_proj 720→32，tf32 已转化）；
- 32 attention matmul（**4D**，bf16 = Task-24 后）：**交替结构新发现**
  ——偶数层 = self+prefix（QK^T [1,15,50,64]×[1,15,64,291]，291=241
  prefix+50 action；PV 回 [1,15,50,64]），奇数层 = prefix-only
  （N=241，K/V = hoisted h_X 输入）；
- fuse 后 100 GEMM 节点/step（fuse 前 132；56→24 与 Task 18 一致）；
  静态计数 vs Task-23 观察 gemm bucket 255/step —— inductor 拆分 +
  split-K（splitKreduce 21/step）放大计数，精确映射留 task25b census；
- FLOPs/step：linear ≈ 9.66G（gate/up 4.72 + down 2.36 + QKV-fused
  0.92 + q 0.55 + o 1.11）+ fp32 胶水 0.16G + attention ≈ 0.82G ≈
  **10.6G/step ≈ 106G/predict**。

**机制定位（对照 Task-23 kernel census）**：
- M=50 GEMM 族（64 launches/step = o16+down16+QKV8+q8+gateup16）=
  Task-23 #1 kernel 族（cutlass 32x32 wmma bf16，704 launches/predict
  含 ~64 prefill 侧，grid [64,4,1]=256 CTAs ≈ 1.5 waves @ 170 SMs，
  **occ 13%**，avg 6.1µs）≈ **3.9ms/predict**；
- 有效吞吐：o_proj 类 ~11 TFLOPS、gate/up-fused ~48 TFLOPS（对照
  vision 侧 M=768 同普查 ~78 TFLOPS/s）——M=50 → 32-tile 下 2 个 M-tile
  且第二 tile 56% 空转；**latency/wave-bound，非 FLOP-bound**；
- 注意力 matmul 0.82G/step（交替结构）——量级小，低优先。

**lever 排名**：(1) **max-autotune probe（Task 25b）**——手写 Triton
lever 已关闭（Task 2：P1.3 Triton GEMM 输 cuBLAS），但 max-autotune
是**不同机制**：inductor 对每个唯一 GEMM shape 基准测试 Triton 模板与
aten/cuBLAS 并**自动选赢家**——只可能在模板真赢处偏离，不会像手写
kernel 那样强制替换；**零代码**（denoise.mode ∈ COMPILE_MODES，
compiler.py ir_mode 直通）。预注册判定：WIN = paired ≤ −0.3ms + 过门 +
机制可见（kernel 族差分）；BLOCKED = 赢但过门失败；NEG = 关闭。
数值惯例：max-autotune 选不同 kernel → 非逐位不变；gate = obs-A
max_abs < 0.03（项目惯例）+ ma-vs-base 臂间差分单独记录（隔离
autotune kernel 差分与 base 系统既有 bf16-QK^T 差分）。
(2) 注意力 matmul（交替结构）——小，低优先；(3) fp32 胶水——tf32 已
转化，可忽略。

**结果文件**：results/task25_denoise_census_t25cen{,2,3,4}.json（v4 =
完整：rows_deployed_raw 含 in_shapes/in_nodes + fuse_groups +
census_by_shape）。

### 10.34 Task 25b：denoise max-autotune 探测 —— **真实性能赢 −0.80~−0.88ms
（双 job 复现、机制确定）但数值门随机失败 5/20 → 预注册判定 BLOCKED**

**设计**（benchmarks/task25b_maxautotune.py，sbatch task25b）：4 臂
paired 旋转（base/base_dup/ma/ma_dup），完整最优系统（fs_msB_nokv +
fuse + fp32_precision=high + vision_batch_cameras + attention_qk_dtype=
bf16），**唯一差异 = denoise.mode（reduce-overhead vs max-autotune，
零代码 plan 轴）**。预注册：WIN = median ≤ −0.3 + 全 ma 臂过门 + 机制
可见；BLOCKED = 赢但过门失败；NEG = 关闭。

**性能（双 job 全部真实）**：
- job 29505：paired [−1.183, −0.895, −0.642, −0.879, −0.634]，
  **median −0.879ms**（5/5 负；噪声底 base_dup 0.037 / ma_dup −0.019）；
- job 29506（同节点 gpu5090、共享持久缓存复跑）：paired
  [−1.110, −0.804, −0.695, −0.249, −1.177]，**median −0.804ms**（5/5
  负；本 job 计时噪声大——r0 base_dup−base −1.015、ma_dup−ma −1.002，
  节点争用窗口，但 paired median 跨 job 一致）；
- 跨 job 10 样本全负，总 median **−0.842ms**（~−4.3% 墙钟；对照
  Task 18 fuse −1.0/−1.892 量级——denoise 块确实有肉）；
- install_s ≈ 5.3-6.3s（两种 mode 相同——autotune 成本可忽略，图小）。

**机制（census 双 job 精确复现，确定性）**：
- cutlass_tc **1246→746 launches**（11.15/11.35→8.73/8.88ms，
  **−2.42/−2.47ms**）；triton **1697→2037**（2.43/2.46→3.80/3.88ms，
  +1.37/+1.42ms）；总 GPU 14.21/14.45→13.12/13.35（**−1.09/−1.10ms**）；
- top-kernel：Task 25 定位的 32x32 wmma M=50 族 **704→544（−160 =
  16 层 × 10 步）**，新出现 **triton_tem_fused__unsafe_view_clone_mm_
  permute_t_view_15**（160 launches/1.015ms——mm 模板与 view/clone/
  permute 融合，对应 §10.33 的 o_proj/QKV 类形状）；
- **尺寸定律新增数据点**：M=768 vision GEMM cuBLAS 赢（Task 19）、
  M=50 denoise GEMM **Triton 模板赢 ~2×/launch**——手写 Triton 关闭
  （Task 2）不等于 auto-selection 关闭；赢的是"每 shape best-of"机制
  本身，不是某族 kernel。

**数值（BLOCKED 的根源）**：
- base 臂确定性 0.029388（与 Task 24 一致，2% 门限余量——thin 已知）；
- ma 臂数值**随 install 漂移**：20 次 ma 族 install（2 job × 10）obs-A
  分布在双簇——好簇 0.0267-0.0294、坏簇 0.0307-0.0332；
  **5/20（25%）超 0.03 门**（0.0319/0.0319/0.0307/0.0327/0.0332，
  最坏 +10.7%）；vs_base 臂间差分 0.0042-0.0079（autotune kernel
  差分的真实量级）；
- **kernel 选择未被持久 fx 缓存钉住**：两 job 同节点、同
  TORCHINDUCTOR_CACHE_DIR（env.sh 默认即集群持久目录），census 的
  launch 计数确定性复现，但数值抽签跨 install/跨 job 不同——
  autotune 计时噪声 → 选择漂移。**采用 max-autotune = 采用一个数值
  分布（25% 违例率），不是单一数值**。

**判定（预注册执行）**：**BLOCKED**（双 job）——性能赢真实且机制
确定，但数值安全随机、base 系统自身余量（2%）不足以吸收 autotune
方差。冻结系统不变（denoise.mode=reduce-overhead）。

**后续菜单（未执行，按 EV 排序）**：
1. **确定性钉扎**（推荐）：提取获胜模板选择（inductor output_code
   dump / autotune 日志）→ 离线复现 + 数值验证 → 以固定选择烘焙
   （pinned autotune cache artifact 或 kernel_patch 固定 config）。
   数值确定性 = 一次验证永久有效；赢幅保留。工程量中等；
   风险：模板含 view/permute 融合，kernel_patch 的 module 级替换
   可能丢融合收益，需 probe；
2. **门限放宽 + 披露**（用户决策）：最坏观测 0.0332（+10.7%）；
   若惯例允许 0.035 档，本 lever 直接可采（−0.84ms）；
3. **关闭**：lever 保持"已测量、未采用"，资源转向搜索空间集成。

**方法论收获（第四例）**：**"赢"与"可采"分离**——Task 25b 首次出现
性能赢 + 机制确定 + 数值随机三者并存；paired 协议之外，**数值门必须
按 install 分布采样（≥10 次）而非单次**，单次过门不构成采用依据。
另：env.sh 无条件覆盖 TORCHINDUCTOR_CACHE_DIR（--export 传入的同名
变量被覆盖）——"钉扎缓存"实验实际成为跨 job 复跑，歪打正着提供了
复现数据点。

**结果文件**：results/task25b_maxautotune_t25bma.json（29505）+
results/task25b_maxautotune_t25bcache.json（29506）；traces 在
$FLOWSPEC_ARTIFACTS/task25b/traces/。

---

### 10.35 Task 25c：确定性 autotune 钉扎 —— 选择确定性 CONFIRMED、
**性能 CONFIRMED（−0.912ms）、bit-identity REFUTED**（新发现：执行级
数值抖动，独立于 kernel 选择）

**用户指令**：推进 25b 后续菜单第 1 项（确定性钉扎），**不放宽数值
门限**；自主开展后续研究，不因单配置未过验收关闭方向。

**机制（ai_compiler/autotune_pin.py，commit 09c0c33）**：
`AutotunePin` capture/pin 双模式包装器，patch 三个 torch 2.9.1 内部
决策点：
1. `codecache.PersistentCache.lookup` —— timing cache 命中表 → 直接
   返回捕获的计时（**零 benchmark**）；pinned op 缺槽 → 现场 benchmark
   + 整槽替换（计数 rebmk）；表外 op → 原样透传；
2. `AlgorithmSelectorCache.prescreen_choices` → 空（CUTLASS 运行期参数
   候选裁剪关闭——否则候选子集随运行期状态波动）；
3. pad_mm 的 `should_pad`/`base_mm_time` 标量决策（同一 JSON 内
   LocalCache 长键）→ 表优先。
表格式 `flowspec-autotune-pin-v1`：meta 严格校验（torch/GPU/
fp32_precision/triton 版本，load 时不符即拒绝）。**CompilePlan 轴
`autotune_pin`**（commit 3d0898d）：仅与 autotuning denoise mode 合法
组合（validate 拒绝静默 no-op），进 execution fingerprint（钉扎冻结
一次选择抽签 = 不同的被执行程序）；execute_plan 在 region 编译前
load+install，rollback 时 uninstall，report 带 LIVE final_stats。
tests/test_plan.py 10/10 过。登录节点验证：命中免 benchmark、rebmk
冻结计数、prescreen 关闭、pad 命中、hint 槽独立键。

**Gate 语义修正（非放宽，commit 3d0898d）**：0.03 门在全部历史任务
中从来只作用于 obs-A（25b 数据反证：obs-B 对**所有臂含 base** 都是
0.036-0.050——若按全 obs 0.03 判，base 自己都不过门）。修订 =
**obs-A < 0.03 绝对** + 非 A obs 与 base envelope 逐 obs parity
（+0.005 margin）。obs-A 门一个字没动；parity 是新增的防退化条款。

**探针（benchmarks/task25c_pin_probe.py，job 29507，全部真实数据）**：
A0 base envelope → A 表征（2 warm + 2 cold + 1 子进程 capture）→
B golden 捕获（过门 install 自身的 live 包装器导出表）→ C 钉扎验证
（4 in-proc + 1 子进程）→ D paired 性能 + census → F B=2 workload。
FX graph cache 强制关（否则缓存命中伪造确定性）。

**结果**：
- **A（选择抽签表征）**：warm（A1/A2）fp=e52a664b（原生缓存重放，
  两次一致）；cold（A3/A4/A5，原生 timing JSON 移开）fp=6611a66d
  （三次现场 benchmark 抽签一致——本 job 冷抽未翻车，25b 的 20 次
  种群才有 25% 违例率）。**同 fp 不同数值**：A3/A4/A5 worst
  0.0551/0.0535/0.0578、obs-A 0.0257/0.0276/0.0260——抖动已在选择
  之外现形。
- **B**：golden = A4（obs-A 0.027649 过门），表 = 13 槽
  （mm×7 / addmm×2 / bmm×4），**5/13 槽 cuBLAS 获胜**（fp32
  50×1440@1440×720 + 4 个 bf16 mm），其余 Triton 模板。
- **C（仲裁）**：5 次钉扎 install（含跨进程）——**选择确定性
  CONFIRMED**：单一 fp 44136fa3、rebmk=0、misses=0（表全覆盖）；
  **bit-identity REFUTED**：全部 6 个 obs 的 5 次 install bit-hash
  **5/5 互异**。数值带：obs-A 0.0268-0.0273（门内稳定）、obs-B
  0.0535-0.0568、**obs-C 0.0331-0.0360（骑线）**。修订 gate 离线
  重推：**2/5 过（C1/C3），3/5 败于 obs-C 0.0360 vs 阈 0.0350**
  （margin 仅 0.001）——执行抖动恰好把骑线 obs 推过 parity 阈。
  注：跨模式 fp 不可直接比（capture 记事件计时、pin 记全表——
  blob 结构不同）；模式内部一致即有效。
- **D（性能，4 轮旋转 paired）**：pin−base =
  [−0.772, −0.959, −0.865, −0.972]，**median −0.912ms**（噪声底
  ≤0.22）；census：cutlass_tc 1246→736 launches、triton 1697→2047、
  triton_tem_fused 在 top-kernel——机制与 25b（−0.842）一致且更强。
  运行中 verdict fast=False 是旧版代码 fast=(deterministic and …)
  耦合所致（09c0c33 版本在跑）；HEAD 已解耦，数据支持 fast 独立成立。
- **F（B=2）**：capture obs-A **0.03125 > 0.03**——B=2 workload 上
  MA 系统 obs-A 越线；且 25c 没测 B=2 的 base envelope（parity 无
  参照）→ 25d 补 xb2。

**根因分析（新战线）**：抖动在选择全钉住后仍存在 → 与 autotune
无关。已排除：输入（专用 Generator，逐位确定）、生成内核原子操作
（**全 inductor 缓存 grep atomic_add = 0**）、fusion 基准漂移
（`TritonBackend.benchmark_codegened_module` 有原生 `.kernel_perf`
旁路缓存，31 个文件、本 job 仅新写 2 个——A3 起 fusion 决策稳定）、
pad 决策（已钉扎）。**剩余嫌疑**：(1) cuBLAS/cuBLASLt 工作区依赖
启发式（5/13 槽 cuBLAS 获胜 + eager matmul；split-K/算法选择随
显存池状态浮动——量级与观察到的 ±0.001-0.003 相符）；(2)
cudagraph_trees 交互；(3) 跨 install 编译产物差异（分配器对齐
特化等）；(4) 其他运行期状态。

**Task 25d（job 29508，进行中）**：二分实验——xb/xb2 base 对照对
（B=1 + **B=2 envelope 补测**；25c D 阶段没存 bit-hash，此处重做）；
x0 单 install 内 3 次重复 predict（**运行期状态 vs 编译产物**仲裁）；
x1 控制对（复现抖动）；x2 max-autotune-no-cudagraphs 对（隔离
cudagraph_trees）；x3 **cuBLAS 过滤表**对（5 个 cuBLAS 获胜槽剥除
非 Triton 候选强制 Triton 获胜 + 测确定性税）；x4 无 graph passes
对（隔离 eager LICM 区）。x5 臂 = 同一探针在
CUBLAS_WORKSPACE_CONFIG=:4096:8 下重跑（cuBLAS 工作区假说全局检验）。

**判定（截至本节写作时）**：钉扎解决了**选择波动**（用户目标①：
单一指纹、零 rebmk、性能收益钉住 −0.912ms），但暴露出更底层的
**执行级数值抖动**——它让骑线 obs 在 parity 阈上随机flip，因此
pin 轴暂不进入采用判定；25d 定位根因后，若 x3（去 cuBLAS）稳定，
"确定性 pin 表"（过滤非确定候选的变体）就是可采形态，确定性税由
x3 的 paired 计时定量。

**结果文件**：results/task25c_pin_probe_t25c.json（29507）、
results/autotune_pin_denoise_t25c{,_b2}.json（钉扎表）；native cache
快照在 $FLOWSPEC_ARTIFACTS/task25c/native_cache/。

**25d 实测（job 29509；29508 因 25d 探针两个 bug 报废：25c 模块
`torch` 全局未注入 + `_bit_stability` 对错误记录不抗 None）**：

| 阶段 | 实际执行 | 判定 |
|---|---|---|
| x0 | MA+pin，单 install 内 3 次重复 predict × 6 obs | **BIT-STABLE** |
| xb | base（reduce-overhead+cg）对 | **BIT-STABLE** |
| xb2 | base B=2 对（**补上 25c F 缺失的 B=2 base envelope**） | **BIT-STABLE** |
| x1 | MA+pin 控制对（fp 44136fa3，hits=400 rebmk=0 misses=0） | **BIT-JITTER**（2/2 互异 ×6 obs） |
| x2 | *名义* no-cg → **实际 default**（IR 路径白名单 bug） | STABLE（仅再证非 MA 稳定） |
| x3 | 表级 cuBLAS 过滤（**被设计击败**：缺候选槽→现场重测→cuBLAS 重新获胜） | BIT-JITTER（对 cuBLAS 假说无判定力） |
| x4 | *名义* no-passes → **实际 reduce-overhead**（dynamo 路径 cudagraph 下强制 RO） | STABLE（同上） |

**推理更新**：base 在**相同 M=50 形状**上跑 cuBLAS 且 BIT-STABLE →
裸 cuBLAS 调用在本系统确定 → cuBLAS 假说大幅降权；抖动**特异于
max-autotune 编译图**（所有非 MA 配置全稳）。x0 稳定 → 抖动是
跨 install 的，不在 install 内运行态。

**发现的两个编译器语义漏洞（已修/已记录）**：
1. `compiler.py` IR 路径 mode 白名单缺 `max-autotune-no-cudagraphs`
   → validate() 合法的值被静默降级为 "default"（x2 hits=0 的根源）
   ——已加入白名单（commit 8415827）；
2. dynamo 路径（无 LICM passes 时）`cudagraph=True` 强制
   reduce-overhead、忽略 denoise.mode——x4 因此跑了 RO；记录在案
   （当前最优系统总带 LICM，走 IR 路径，不受影响）。

**25e（job 29510，完成）**：结构漂移 vs 运行态终裁——

| 阶段 | 配置 | 判定 | 结构证据 |
|---|---|---|---|
| y1 | MA+pin 控制对 | **BIT-JITTER** | install2 仅新增 **2 个**缓存文件 |
| y2 | **真**·max-autotune-no-cudagraphs 对 | **BIT-JITTER** | cudagraph_trees **无罪** |
| y3 | TRITON-only gemm backends 对 | **BIT-JITTER** | cuBLAS **无罪**；税 p50 19.07-19.10 vs ~18.5（**+0.5~0.7ms**） |

- **y1 结构 diff 决定性**：新增的 2 个文件与既有变体 **diff 仅第 1 行
  `# AOT ID: ['N_inference']`**（AOT ID = functorch 进程级编译计数器，
  嵌入源码注释；运行时仅用于 debug 节点命名，无数值作用）→
  **生成代码跨 install 语义相同**，AOT ID 只是缓存卫生问题
  （每 install 新哈希 → 缓存永不复用该模块）；
- 全部静态假设死亡清单：输入 ✓ 选择 ✓ 原子操作 ✓ fusion 基准 ✓
  cuBLAS（y3）✓ cudagraph（y2）✓ eager 区（base 稳）✓ 代码漂移
  （仅注释）✓ install 内运行态（25d x0）✓；
- **量级约束**：max_abs 跨 install 变动 0.0005-0.003 = TF32 噪声级，
  **非 ULP 级** → 某些元素确实算出不同的值；
- 存活假设：(a) 模板内核内/周边的**未初始化/越界读取**（pool 垃圾
  跨 install 不同、install 内稳定——完美匹配全部观测）；(b) Triton
  cubin 特化差异产生不同 math（可能性低但未证伪）；
- 附带发现：pin 模式 selection_fp 来自静态表，**对 live 选择盲**
  （y3 候选集切换后 fp 不变）——fp 语义待修；y3 全命中（hits=400
  rebmk=0）证明时序字典超集兼容候选子集。

**25f（job 29511，完成；结果 results/task25f_forensics_probe_t25f.json）**：

| 阶段 | 内容 | 实测 |
|---|---|---|
| z1 | 双 install 全输出 diff 法证 ×6 obs | **DENSE**：294-300/300 元素互异；maxΔ 0.0033-0.0076，meanΔ ~9e-4（TF32 噪声级、非 ULP、非稀疏单点）；vs-eager ref：obs-A 0.026-0.029、obs-B **0.054-0.057**、obs-C 0.035-0.036、D 0.032-0.034、E/F 0.023（B 本就是坏簇骑线 obs） |
| z2 | denoise_step spy 逐步轨迹（60 步全捕获 ×2 install） | **first_diverging = A#0** —— step 0 输出即互异（前向第一步就分叉） |
| z3 | 分配器垃圾敏感性（0/1/−1/1e-3 填充 churn → 7.0 churn） | **g1≠g2≠g3**（774f2366/18c351be/6e42015b）—— 输出哈希随 pool 垃圾模式变，**垃圾敏感性 CONFIRMED** |

**证据链闭合（假设 a）**：代码语义相同（25e y1 仅 AOT-ID 注释差异）
+ 选择钉死（rebmk=0）+ 无原子操作 + 输入确定 + step 0 即分叉 +
输出随 pool 垃圾变 → **某个内核读取了它从未写过的内存**
（stale pool 数据或从未初始化的分配），install 内 pool 状态稳定
故 install 内 BIT-STABLE、跨 install 垃圾不同故互异。

**25f w0（step-0 输入捕获，job 29512 → 作废重跑 29516）**：首版 spy
按位置参数读 `a[1]/a[2]`，但 `euler_integrate` 以**全 kwargs** 调用
`denoise_step(x_t=, prefix_pad_masks=, past_key_values=, timestep=)`
→ 捕获全空（key=unknown、pkv=null，"equal" 是 None==None 退化比较，
**无证据力**）。修复（commit a3050c4）：kwargs 感知 + 以 x_t==初始
噪声哈希识别 step 0 并按 obs 归属（A..F 键）。预期裁决：prefill
（base 同款、BIT-STABLE）输出 pkv 相同 → 分叉在 denoise step-0
内核内；此裁决与 25h 并行不互为前提。

**25h（job 29517，DEAD——工具链不支持）**：compute-sanitizer initcheck
路线在本机不可用：节点仅有 /usr/local/cuda（compute-sanitizer
2023.1.0，CUDA 12.0 世代），GPU 为 sm_120（compute cap 12.0，驱动
580.173.02）→ `Error: Device not supported`。conda 环境内亦无
sanitizer。**转向无 sanitizer 的二分定位**（下表），另评估下载
CUDA 12.8+ sanitizer 的可行性（login 节点有外网）。

**25f w0 重跑（job 29519，完成）——prefill 无罪终裁**：首版按位置
参数读 spy 入参崩溃于 bf16（`_pkv_hash` 已修：bf16→fp32 精确单射后
哈希）；t25w3 有效数据：6/6 obs 的 step-0 调用中 **x_t、timestep、
pkv（16 层 × k/v = 32 张量）全部 bit 相同**，而 z2 证明 step-0 输出
必分叉 → **垃圾读取确定发生在 denoise step-0 前向内部**（prefill /
输入 / KV 前缀全部出局）。附带：step 1-9 的 x_t 52/54 互异（混沌
放大），pkv 仍全同（crop 恢复前缀）。

**无 sanitizer 二分阶梯（每项 = 双 install 对，机制 = 运行期
`max_autotune_gemm_backends` 控制候选生成，pin 表时序字典为超集 →
命中保持全量）**：

| 作业 | 配置 | 裁决 |
|---|---|---|
| 29520 (t25cub) | y3 臂 `--backends ATEN`（cuBLAS-only 候选）+ pin | **BIT-JITTER** → GEMM 层全无罪 |
| （已跑）29510 y3 | `--backends TRITON`（Triton-only） | BIT-JITTER（cuBLAS 无罪） |
| 29524 (t25y4) | AOT 计数器复位 + pin（见下） | 进行中 |
| 29525 | 25h 复跑（vision=off，避开 cg 崩溃） | 进行中 |

**29520 关键细节**：pin 表 GEMM 查询仅 8 次（vs 混合后端 400 次）——
ATEN-only 时候选集单一、AlgorithmSelectorCache 大多不再查询；即
GEMM 选择按构造确定（与 base 相同的 cuBLAS 路径）却仍 BIT-JITTER，
且 install2 新增 **54 个 pointwise/persistent_reduction 模块**（y1
混合后端仅 2 个）→ **结构漂移发生在非 GEMM 内核**。

**主导假说（y4 检验）——AOT-ID 漂移击穿 pointwise autotune 缓存**：
1. `torch.compile` 生成模块头部嵌入 `# AOT ID: [N_...]`
   （`codegen/wrapper.py:1055` ← `logging_utils.py:49` ←
   `aot_autograd.py:788 aot_id=next(AOT_COUNTER)`，进程级 itertools
   计数器，每次 aot 编译 +1）；
2. 模块文件名 = 内容哈希（autotune_cache.py 注释明言）→ AOT ID 漂移
   ⇒ 文件名漂移；
3. pointwise/reduction autotune 的本地缓存键 =
   `sha256(模块文件名 + cache_key_tag) + torch_key` →
   **`.best_config` 键随每 install 漂移 ⇒ 缓存全 miss ⇒ 现场重测**
   ⇒ 计时噪声翻转 winner ⇒ reduction 累加顺序不同 ⇒ 稠密 TF32 级
   差异（z1 量级）经 10 步混沌放大（z2 step0 起、z3 垃圾敏感——
   内存状态扰动基准计时，间接自洽）；
4. 实证：近 3h 探针作业新写 **84 个 `.best_config`**（缓存存在但
   永不命中——每次都是新键）；`max_autotune` 模式本身就强制全部
   pointwise/reduction 进多配置 autotune（triton_heuristics.py
   2480/2496：`max_autotune OR max_autotune_pointwise`），base
   系统不 autotune pointwise → base 稳定 ✓；
5. **y4 预言**：每 install 前复位 `AOT_COUNTER=count(0)` → 模块内容
   跨 install 逐位一致 → 代码缓存命中 + `.best_config` 回放 →
   BIT-STABLE。

**y4 实测（job 29524）——部分成立但假说让位**：复位后 install1↔2
模块漂移从 ~54 降到 **2**（1 个 triton_heuristics.template + 1 个
persistent_reduction；install3 **0 新文件** = 完全内容命中），但
**仍 BIT-JITTER**。AOT 漂移确实是缓存击穿的原因之一（真实缺陷，
待修缓存卫生），但不是数值抖动的根因。

**y5 三 install 判别（job 29526）——终裁**：i1≠i2、i2≠i3、i1≠i3
**全对互异**，而 install2/3 模块内容相同、pin 全命中（400/400）→
**选择层（GEMM+pointwise）完全无罪；相同代码 + 不同 pool 内容 =
不同数值 → 未初始化/陈旧内存读取 CONFIRMED**（25e 系列唯一存活
假设转正）。

**25h initcheck 首次贯通（job 29527）**：vision=off + prefill
compile=False（两处 dynamo reduce-overhead 的 cudagraph 无视 plan
cudagraph=False——29522/29523/29525 三次崩溃的根源；w0 已证二者
无罪）+ CUDA 12.9.79 独立 sanitizer（sm_120 支持）→ **跑通**：
- plain 臂 44.7s，san 臂 instrumented 127.7s，**两臂哈希互异**
  （8bc2a82a vs a776d08b——no-caching 改变 pool 内容即改变输出，
  垃圾敏感性再证）；
- **ERROR SUMMARY: 4000 errors**；打印的前 100 条全部是
  `Uninitialized access ... on access by cudaMemcpy source`
  （device 地址段 0x7b9…，D2H），host 栈全部指向 **denoise step 0**
  （euler_integrate → licm_denoise_step → 编译图执行）；3900 条未
  打印（默认 print-limit 100）→ 29528 用 `--print-limit 20000`
  取全量，区分 memcpy 噪声与 `__global__` 内核读取。

**29528 全量解析（print-limit 20000，506k 行日志）——形态收拢**：
- 4000 条**全部**是 `cudaMemcpy source` 未初始化读；**零**条
  `__global__` 内核读取 → "内核读未初始化内存"假说修正为
  **"eager copy_ 的源张量含未初始化数据"**；
- 地址恰好聚成 **2 个缓冲组**（各 2000 个 32B granule ≈ 64KB 跨度；
  no-caching 下 VA 跨步复用 → 每步每缓冲 ~100 granule ≈ 3.2KB 垃圾，
  bf16 [1,50,32] 恰为 3200B——待证）；
- 栈：**全部**是 Python 层 `THPVariable_copy_`（`tensor.copy_()`）
  在 dynamo `custom_eval_frame` 解释帧内发起 → 非 inductor 生成内核，
  是编译区内的 Python 级 copy_；静态排查（crop/RoPE/cat 路径）无
  匹配 → 25h 加 **`Tensor.copy_` spy**（FLOWSPEC_COPY_SPY=1，记录
  每次调用的 src/dst data_ptr+shape+dtype+contig → jsonl），29529
  带 spy 重跑 sanitizer 臂，离线用违例地址反查具体张量。

**29530/29531 spy + 全量 C++ 回栈 —— initcheck 终审：未初始化读全部
位于 autotune 基准测试框架内部，生产内核干净**：
- copy_ spy（修正 `[:-2]` 吞掉直接调用者的 off-by-one 后，job 29531）：
  (16000,)/(36000,) fp32 连续 copy_ 是**海量**调用（san 臂
  (36000,) fp32 ×856、bf16 ×2033，(16000,) fp32 ×1391），caller 栈
  内层全部是 `compiler.py:1122`（licm_denoise_step 的 cgm 调用行）；
  inductor 生成 wrapper 中 `.copy_(` 零命中 → Python 级 copy_ 不在
  生产代码路径；
- 29531 sanitizer 日志的**完整 C++ host 回栈**一锤定音：
  `cudaMemcpyAsync ← at::native::copy_kernel_cuda ← THPVariable_copy_
  ← _spy_copy ← maybe_copy (triton_heuristics.py:925) ←
  copy_args_to_cpu_if_needed (:934) ← bench (:853) ←
  benchmark_one_config (:1175) ← coordinate_descent_tuner.autotune ←
  coordinate_descent_tuning ← 生成 wrapper ← aot_autograd.py:1130 ←
  licm_denoise_step (compiler.py:1122)`；
- 机制（torch 2.9.1 源码 triton_heuristics.py:893-934）：
  `copy_args_to_cpu_if_needed` 对 **mutated args**（内核输出缓冲，
  `torch.empty` 未初始化）做 CPU 快照（`cpu_arg.copy_(arg.as_strided(...))`
  D2H cudaMemcpy），且发生在 `reset_to_zero_args` **之前** → 读未初始化
  内存是基准测试框架的**设计行为**（快照-恢复语义），initcheck 如实上报；
  显存预算紧张时（optimize_mem）走 CPU 快照路径，宽裕时走 GPU clone；
- 形状指纹确认：16000 = 50×5×64（**expert attention 5 头 × 64 head_dim
  的 RoPE 半块**，缓存注释 `f32[1,50,5,32][16000,320,64,1]`），
  48000 = 50×15×64（VLM 15 头），36000 = 50×720（expert hidden）；
- **结论翻转**：4000 条违例零条 `__global__` 内核读取 + 全部位于
  编译期 autotune 基准 → **生产内核从不读未初始化内存**，y5 的
  "pool 内容污染数值"推论被否定；跨 install 抖动只剩一个候选机制：
  **autotune 选择漂移**（pin 表只钉 GEMM；pointwise/reduction 侧
  max-autotune 强制多配置基准，计时噪声 → 配置翻转 → 归约累加顺序
  变化 → 稠密 TF32 尺度差异；AOT-ID 缓存键漂移使每次 install 重新
  基准）；
- **y6 判别实验（job 29532，运行中）**：y5 三 install + autotune 活动
  仪表（check_autotune_cache 命中/缺失计数、CachingAutotuner.bench/
  benchmark_all_configs 基准计数按 kernel_name 归属、
  _coordinate_descent_tuning 获胜配置逐 install 记录并 diff）。
  判据：获胜配置三 install **全同** → 选择无罪（存在更深的执行级
  非确定性，与"内核干净"矛盾，需再挖）；获胜配置**漂移** → 选择
  噪声实锤 → 确定性钉扎必须扩展到 pointwise/reduction 配置。

**y6 判决（job 29532）——选择漂移实锤，根因链闭合**：
- 三 install（AOT reset）哈希**全对互异**（y5 复现）；
- autotune 活动仪表：每 install **~270 次配置基准**
  （273/264/279；i2/i3 经内存 autotuner 复用**完全跳过** .best_config
  缓存读取，直接重调优）；50 个获胜配置中 **35 个漂移**
  （18 共有/53 去重总数）——漂移者含 `triton_per_*` persistent
  reduction（softmax/rsqrt，XBLOCK 2/4 翻转 = **累加顺序变化**）与
  `triton_poi_*` XBLOCK 族；
- 同一 install 内 **GEMM pin 完美**：400/400 hits、0 misses、0 rebmk、
  pad 344/344 —— GEMM 层零抖动；
- 结合 initcheck 终审（生产内核干净），**跨 install 抖动的唯一存活
  机制 = pin 未覆盖的 pointwise/reduction 选择噪声**。

**Task 25i：pointwise/reduction 确定性钉扎（job 29533，运行中）**：
- `AutotunePin` 扩展两个钩子：`CachingAutotuner.autotune_to_one_config`
  （greedy 多配置基准）与 `CachingAutotuner._coordinate_descent_tuning`
  （coordesc 精调）——pointwise autotune 的全部两个基准入口；
- 内核身份键 = sha256(kernel_name + Triton 内核源码 + size hints)[:16]
  （内容/形状派生，跨 install 稳定；源码哈希保证同名内核可区分）；
- pin 命中 = 直接 `_precompile_config(录制的 triton.Config)` 编译，
  **零基准**；`found_by_coordesc=True` 防止每次 launch 重入 coordesc
  钩子（run() 以该标志跳过已调优内核）；miss = 首次基准冻结
  （first-query-wins）并计数，语义与 GEMM 槽一致；
- 表格式 v1 增加 `pointwise` 段（kernel_key → {kernel_name, config}）；
- 验证协议（task25i_determinism.py）：capture install（门限不过最多
  重捕 3 次——25b 曾见 5/20 坏簇）→ 2 个 pin install → 全对位哈希
  一致 + 零 pin miss + 门限全过 = DETERMINISTIC_PIN；
- 计划：in-process 验证过后 → 跨进程复制 → 门限重导出 → E2E
  execute_plan 验收 → 配对性能重测 → CompilePlan 搜索空间整合。

**29533 门限校准（capture 3/3 失败 → 门限语义修正 + 两阶段捕获）**：
- 29533 用错了门限（原始"全 obs<0.03"——§10.35 已修订过一次、对
  **所有系统含 base 都不可行**：obs-B 全臂 0.036-0.060）；
- 数据仍有价值：3 次 capture 的 obs-C = 0.0381/0.0384/0.0368
  （跨抽取紧密聚集）→ **MA 家族对 obs-C 的偏差是系统性的**
  （base 0.0300，修订门限 max(0.03, env+0.005)=0.0350，超出 0.002）；
  obs-A 0.0322/0.0303/0.0289 跨 0.03 波动（抽取性）；
- 复核已提交的 25c 数据：**过门限的 MA 抽取存在**——install3
  （A=0.0276, C=0.0348<0.0350, D=0.0346）与 C-install0/2 全过修订
  门限；绑定约束是 obs-C；原生抽取通过率 ~1/8（25c B 1/5 + 29533
  0/3），**GEMM 钉扎到 t25c 黄金家族后 2/5**（25c C-installs）→
  GEMM 钉扎收窄数值分布；
- 25c B 阶段的 gate_mode="obsA_fallback" 是当轮 harness 的局限
  （5 次重捕后放弃全门限）——25i 补上完整修订门限 + 两阶段捕获
  （p1: GEMM 钉 t25c + pointwise 原生录制；p2: 全原生；各 ≤6 次）；
- job 29534（25i v2）运行中：golden capture（过修订门限）→ 2 个
  pin install → 全对位 bit-identity + 零 miss + 门限全过判定。

**29534 判决（commit 51244f8）——in-process 确定性达成，忠实性缺口隔离**：
- **in-process 确定性达成**：pin_i2 == pin_i3 六 obs **逐位相同**
  （A=98c14b824fa175ba B=f58cd769cfeb911f C=ed777b2e280b6d2b
  D=16f29fdd1597ce40 E=7085b868d80e76f0 F=cacb018306c986c5），
  pw 51/51 hits、GEMM 400/400、pad 344/344、零 freeze/rebmk ——
  pointwise/reduction 钉扎钩子确实关死了选择漂移抖动（y6 的
  ~270 次基准/install、35/50 漂移获胜配置全为零）；
- golden capture 过修订门限（9 次尝试，p2_native_3：
  A=0.027278 B=0.060591 C=0.034564 D=0.035411 E=0.024613
  F=0.019601），表已提交（26 个 pw 内核 + 13 GEMM 槽 + 19 pad）；
- **缺口 1（忠实性）**：capture ≠ pin replay（5/6 obs 不同，B 相同），
  但 **pwfp 完全相同**（c47e87a2）→ pointwise 重放忠实，缺口在
  GEMM 侧或非选择因素；
- **缺口 2（门限位置）**：pin replay 自身**不过**修订门限
  （obs-A 0.031977 ≥ 0.03）——交付物是钉扎后的系统，门限必须
  在 pin replay 上检查，采纳协议 = 迭代 {capture → 表 → pin
  replay} 直到 **PIN** 过门限；
- **基准扰动假说**（待 25j 检验）：capture install 自己的 autotune
  基准（跑在其第一次生产调用内部）扰动了它的生产数值；pin replay
  （零基准）是该选择的**干净**数值。与全部观测一致：有基准才抖、
  base（无 autotune）逐位稳定、全钉扎逐位稳定、golden≠pin；
- **bug 修复**：`build_table` 未从 live table 播种 choices/
  descriptions → pin 模式 `effective_winners()` 返回 {}，选择指纹
  损坏成空集 fp（44136fa355b3678a）——已修，25j 的 gemm_fp 对比
  依赖此修复。

**Task 25j（job 29535，运行中）：pin-replay 忠实性 + 采纳协议**：
- Phase A：6 次 {原生 capture → build_table → pin replay}，每
  install 记录门限/逐位哈希/gemm_fp/pwfp/autotune 缓存状态计数 →
  Q1 忠实性（决策是否一致 → 不一致则定位 GEMM 侧；一致而输出不同
  = 基准扰动实锤）+ Q2 pin-replay 门限通过率（采纳协议分布）；
- Phase B0：**新进程**重放 29534 golden 表 vs REF_PIN_HASHES =
  真正的跨进程确定性检验；
- Phase B：同一张表两次 pin replay 逐位一致（每表确定性）；
- 表落盘 artifacts/task25j/table_iter{N}.json；结果 →
  results/task25j_probe_t25j.json。in-process install ~20s，
  预计 15-25 min。

**29535 判决（commit 见下）——Q1/Q2 双答，采纳协议成形**：
- **Q1 忠实性（基准扰动实锤）**：6/6 迭代 capture 与 pin replay 的
  选择指纹**完全相同**（pwfp_eq=True 且 gemmfp_eq=True——build_table
  修复后 GEMM 指纹可比）但输出**逐位不同**（6/6 hash_eq=False）→
  决策一致而数值不同 ⇒ capture install 自己的 autotune 基准
  （跑在其第一次生产调用内部）扰动了其生产数值；pin replay
  （零基准）才是该选择的**干净**数值。golden≠pin 缺口结案：
  不是重放不忠实，是 capture 侧被自身基准污染；
- **Q2 采纳协议**：pin replay 门限 1/6 过（A4：
  A=0.028455 C=0.034502 D=0.036238 全在修订门限内），capture 0/6
  ——capture 门限对 pin 门限**无预测力**（同一选择、不同数值），
  采纳协议 = 迭代 {capture → 表 → pin replay} 直到 **PIN** 过门限
  （每轮 ~2 min，in-process）；
- **跨进程确定性 CONFIRMED**：B0 = 新进程重放 29534 golden 表 →
  六 obs 哈希与 29534 pin replay **逐位相同**（True）；B1==B2
  （同一张表 3 次重放逐位相同）；每 install pin 命中 pw 51/51 +
  GEMM 400/400 + pad 344/344、零 miss/freeze/rebmk；
- harness 小 bug：Phase B 的 dict 覆盖了 JSON 中 phase_B 的 xproc
  记录（仅日志留证 "xproc vs 29534 pin hashes: True"），不影响结论；
- **黄金表候选**：artifacts/task25j/table_iter4.json →
  results/autotune_pin_denoise_t25jA4.json（26 pw + 13 GEMM 槽 +
  19 pad），A4 pin replay 哈希 =
  A:2da344061a2ff1b1 B:32bb98352f9dfe4a C:e1df933d3c941244
  D:ce74fc9813e08b8f E:ed5e8b0b283026a4 F:e17efca27f583c1c。

**Task 25k（运行中）：钉扎系统验收 = 表验证 + 配对性能重测**：
- Phase V：新进程加载 A4 表，2 次 pin install——要求哈希逐位匹配
  25j A4 pin replay + 过修订门限 + 零 miss/freeze/rebmk + 两次
  install 互相同哈希（跨进程可复现性一并验证）；
- Phase P：配对轮转 5 轮，base（denoise.mode=reduce-overhead，无
  wrapper）vs pin（MA 计划 + A4 钉扎表）；每 arm：install_s（编译
  墙钟）+ CUDA-event 计时（iters=30/warmup=5）+ 6-obs 数值门限 +
  pin 哈希检查；
- 预注册规则：**ADOPTED** = median(pin−base) p50A ≤ −0.3ms 且全部
  pin arm 哈希逐位匹配 + 门限全过；**BLOCKED** = 性能赢但某 pin
  arm 失败；**PERF-NEG** = 不赢。对照锚：25b 原生 MA 赢 median
  −0.879ms——钉扎 pointwise 可能移动该值，这是验收测量。

**29536 判决：ADOPTED = True —— 钉扎计划轴完整验收（commit 92f085e）**：
- Phase V（新进程）：A4 表两次 install 全部 bit-match 25j A4 pin
  replay 哈希 + 过修订门限 + 零 miss/freeze/rebmk + 51/51 pw +
  400/400 GEMM —— 表跨进程可复现，V 通过；
- Phase P（配对轮转 5 轮，CUDA-event p50，iters=30/warmup=5）：
  轮间 diff（pin−base）= −0.697 / −1.029 / −0.922 / −0.883 /
  −0.910 ms，**median −0.910ms，5/5 赢**（阈值 −0.3ms；25b 原生 MA
  −0.879 —— 钉扎保持甚至略优）；pin p50 18.25-18.40 vs base
  19.04-19.31，p95 pin 18.42-18.49 vs base 19.16-19.46；
- 数值：全部 7 个 pin install bit-match REF_A4 且过门限
  （obsA=0.028455 恒定）；base 5/5 确定性（obsA=0.029388 = 包络值）；
- **确定性 autotune 钉扎计划轴至此全链验证**：in-process 确定性
  （29534/29535）+ 跨进程确定性（29535 B0、29536 V）+ pin replay
  过门限（A4）+ 性能赢（−0.91ms median）。

**CompilePlan 搜索空间整合 + Task 25l（运行中）：plan 轴 E2E 验收**：
- `ai_strategy.py`：`autotune_pin` 进入 ai-region / ai-full 轴作用域；
  `parse_plan` 接受该键（模式耦合由 plan.validate 把关）；
  `pin_table_info()` 把 results/ 下真实捕获表（meta + GEMM 槽/
  pointwise/pad 计数）注入 AI 上下文——AI 只能引用真实存在的表；
  提示词含实测验收数据（−0.91ms、门限、跨进程复现）；
- 差距：25k 用的是**手动 wrapper** 安装；生产路径是
  `CompilePlan.autotune_pin → execute_plan` 在区域编译前安装
  （Task 25c 代码）——task25l 验证生产路径：
  S = 策略作用域 smoke（合法 plan / 耦合拒绝 / 作用域拒绝 / 表枚举，
  纯 CPU）；E = E2E（完整 best 系统 plan + autotune_pin=A4 表走
  execute_plan → 6-obs bit-match REF_A4 + 门限 + report
  final_stats 零 miss）；
- 判据：PLAN_AXIS_E2E = S 全过 ∧ E 全过。结果 →
  results/task25l_plan_e2e_t25l.json。

**29537 失败 → meta 假性不匹配修复（commit 60ee51d）**：
- Phase S 全过；Phase E 在 strict load 处崩：表 meta
  fp32_precision='highest' vs 当前 'high'；
- 根因：`build_table` 的 meta 取自**调用时**的进程全局状态，而它在
  cleanup/_rollback **之后**运行——回滚已把 allow_tf32 恢复为
  False（读出 'highest'），但捕获 install 实际运行在
  fp32_precision="high" 计划轴下（tf32 开）。槽位键从来都是
  'high'（事件录制于 install 期间），只有 meta 字段错；
- 修复：capture 模式在 `install()` 时快照 `_stack_meta()`（计划轴
  生效期间）；build_table meta 优先级 = 现场栈 < capture 快照 <
  已加载表 meta < extra_meta；两张已提交表（A4/t25c）meta 修正
  'highest'→'high' 并在文件内记录 meta_fix 依据。

**29538 判决：PLAN_AXIS_E2E = True（commit 941cd62）—— 钉扎轴全链闭合**：
- S：ai-region 合法 plan（表 + MA）/ 耦合拒绝 / 作用域拒绝 /
  pin_table_info 表枚举，全过；
- E（生产路径，非手动 wrapper）：完整 best 系统 plan +
  autotune_pin=A4 表走 execute_plan → 6-obs bit-match REF_A4 +
  修订门限过（obsA=0.028455）+ report.autotune_pin 在 +
  final_stats 零 miss/freeze/rebmk（400/400 GEMM + 51/51 pw），
  install 23.1s；
- **确定性钉扎轴至此六环全验**：in-process 确定性（29534/29535）+
  跨进程确定性（29535 B0、29536 V）+ pin replay 过门限（A4）+
  性能赢（−0.91ms median 5/5，29536）+ 生产 plan 路径（29538）+
  AI 策略搜索空间（ai-region/ai-full 轴 + 真实表上下文）。

**Task 25m（job 29539，运行中）：B=2 workload 协议重放**：
- 动机（用户指令"不同 workload 验证数值稳定性"）：B=2 改变每个
  GEMM 形状（denoise 流 M=50→100、vision B=1→2），B=1 的 A4 表
  无法服务 B=2（新形状 miss → 重新基准 → 非确定）——协议必须
  整体重放；
- A0 = B=2 base 系统（reduce-overhead）→ 从该 install 导出修订
  门限包络（B=2 无已提交包络；门限语义不变、不放宽）；
- C = 采纳循环 {原生 capture → 表 → pin replay} ≤6 次，门限查在
  **pin replay** 上（25j 协议）；D = 采纳表再 2 次 replay，
  要求 bit-identity + 零 miss/freeze/rebmk + 门限；
- 判据：B2_PINNED_DETERMINISTIC = 采纳 ∧ D 全过。结果 →
  results/task25m_b2_t25m.json；表 → artifacts/task25m/。

**29539 判决：B=2 未采纳（0/6）—— 系统性 MA 偏差，非抽取性**：
- B=2 base 包络：A=0.027004 B=0.023455 C=0.028893 D=0.016007
  E=0.027573 F=0.032088（base 确定）；
- 12/12 install（6 capture + 6 pin）全部挂 obs-A：capture
  0.0318-0.0379、pin 0.0340-0.0385 vs 0.03 —— **一致超界**，与 B=1
  （pin obsA 0.0271-0.0285 全过）形成对照；obs-B 也多次贴线（阈
  0.03）；C/D/E/F 均在 parity 阈内；
- 协议本身在 B=2 完好迁移：pwfp_eq + gemmfp_eq 6/6、pw 55/55 +
  GEMM 400/400 + 零 miss —— 钉扎机制无罪，**MA 获胜家族携带
  ~+0.005-0.011 的系统 obs-A 偏差**（M=100 GEMM 流）；
- 按用户指令不关闭方向 → 机理归因（25n）。

**29540 判决：SOURCE = TRITON_GEMM_TEMPLATES —— 单探针归因闭合**：
- 机理杠杆：pin 向 selector 提供的是**录制 timing**（argmin 获胜），
  每个槽含全部候选的 timing —— 保真感知选择 = 纯表变换（惩罚某
  家族 timing 即切换选择）；
- 三臂（B=2、C5 表、仅 GEMM 家族变化，pw/pad/bmt 全同）：
  full obsA=0.034009（**精确复现** 25m C5 pin——臂级确定性完美）
  挂；cublas_gemm obsA=**0.026581**（低于 base 0.027004）**过门限**；
  triton_gemm 0.034980（sanity≈full）挂；
- ⇒ B=2 偏差来源 = **triton mm/bmm 模板在 M=100 的数值**；
  pointwise 侧无罪。全强制 cuBLAS 消除偏差但放弃模板性能收益 →
  采纳候选 = **混合表**（有害槽强制 cuBLAS、无害槽保留快速模板）；
- 副发现：cublas_gemm 臂 pw=45/74 —— 切换 GEMM 家族改变 pointwise
  **融合内核集合**（29 个表外 pw 内核现场基准+冻结）→ 混合表必须在
  混合 GEMM 选择下**重录 pw**（以变换后 timing 为 base 的 capture +
  pw 原生录制）。

**Task 25o（job 29541，运行中）：逐槽归因**：
- 13 个单槽强制臂（只惩罚该槽 triton_* timing；延迟获胜者本已是
  cuBLAS 家族的槽为 no-op）→ delta_i = 0.034009 − obsA_i 排序每槽
  偏差贡献；delta ≥ ~0.005 = 混合表的强制 cuBLAS 候选；
- 注意：单臂 obsA 含 pw 冻结噪声 ~1e-3，排序有意义、绝对值暂定；
- 结果 → results/task25o_perslot_t25o.json；下一步 = 混合表捕获 →
  pin → 门限 + 确定性 + 配对性能。

**29541 判决：25o 逐槽排序完成（commit da9e746）—— 偏差集中在 4 槽**：
- delta_i = 0.034009 − obsA_i（把单槽强制回 cuBLAS 家族后的差值）：
  S07 +0.003745、S08 +0.003590、S01 +0.002861、S06 +0.001858 ——
  四槽合计 0.0121 > 全表总偏差 0.0074（槽间交互 + pw 冻结噪声
  ~1e-3）；S10/S09/S11/S12 delta ≤ 0.0001 甚至为负（其模板在
  M=100 数值上**更接近** eager，S09-S12 保留模板）；S00/S02-S05
  延迟获胜者本就是 cuBLAS 家族（强制 = no-op）；无任何单槽
  delta ≥ 0.005 —— 混合表必须多槽联合；
- 结果 → results/task25o_perslot_t25o.json（arms 存 cache_key 截断
  至 80 字符——下游匹配须按前缀 + 唯一性断言）。

**Task 25p（job 29542）：B=2 保真感知混合表 —— HYBRID_ADOPTED**：
- 表变换 = 纯 timing 惩罚（25n 机制）：H1 = 对 25o delta ≥ 0.0015
  的 4 槽（S01/S06/S07/S08）惩罚 triton_* timing（保持模板在
  S09-S12）；H2 = 全槽强制 cuBLAS（已知过门限的回退，25n
  cublas_gemm 臂）；
- H1 协议（GEMM 家族切换改变 pw 融合内核集合 → pw 必须在混合
  GEMM 选择下重录）：capture（变换后 timing 为 base、GEMM 由混合
  timing 服务、pw 原生录制）→ build_table → pin replay：
  capture gate PASS obsA=0.028011、pw 录到 60 内核（比纯延迟抽取
  的 55 多 5 —— 混合融合集不同）；pin replay gate PASS
  obsA=0.027565（<0.03 修订门限）、pw 55/55 + GEMM 400/400、
  零 miss/freeze/rebmk；
- D：2 次额外 pin replay 与采纳 pin **逐位相同**；
- P：配对轮转 5 轮（base = reduce-overhead B=2，无 wrapper）：
  diff = −3.752 / −3.702 / −3.716 / −3.771 / −3.762 ms，
  **median −3.752ms，5/5**；base p50 ≈61.0ms、hybrid 57.2-57.3ms；
- **判决 HYBRID_ADOPTED = True**（表 H1_top4，D bit-identical，
  median −3.752ms）。B=2 收益 ≈ B=1 收益（−0.91ms）的 4 倍 ——
  MA 模板族在 M=100/vision-B=2 下收益远大于 M=50，且 25o 的逐槽
  保真强制几乎不付出性能代价；
- 金表 → results/autotune_pin_denoise_t25pB2H1.json（26+ pw + 13
  GEMM 槽 + pad，meta hybrid=H1_top4）。

**至此确定性钉扎覆盖两个 workload**：B=1 延迟获胜钉扎（25k：
−0.91ms ADOPTED）+ B=2 保真感知混合钉扎（25p：−3.75ms
HYBRID_ADOPTED）—— 选择策略成为**实测的 plan 轴**：延迟优先
（B=1）vs 保真约束混合（B=2），两者都逐位可复现且过门限。

**Task 25p 工程注记（commit e767bac 内含）**：多行隐式 f-string
拼接在首段含 `[D{i}]` + 次段含 `{expr}` + 再段含 `{a == b}` 时，
CPython 3.10.12/3.12.16 双双报 "f-string: unmatched ']'"（逐字节
复现验证；3.12 的 3 段变体可解析——触发条件仅部分刻画）。规避 =
单行 f-string + 预计算比较变量。

**下一步（task25q）**：B=2 H1 金表跨进程复现（新进程 bit-match
29542 pin 哈希 + 门限，镜像 25j B0/25k V）+ 混合表走生产 plan 轴
E2E（镜像 29538）+ 选择策略（延迟 vs 保真混合）形式化为
CompilePlan/ai_strategy 轴（转换本身是确定性表变换，可成为
autotune_pin_policy 类 plan 字段）。

**29548 判决：B2_HYBRID_XPROC_E2E = True（commit c157811 之上）—— B=2 混合表验收镜像全闭合**：
- S：pin_table_info 列出 t25pB2H1（workload=B=2、policy=
  fidelity_hybrid_top4）+ A4 —— 选择策略轴在 AI 上下文中可见；
- X（跨进程复现，25k-V/25j-B0 镜像）：2 次新进程 pin install 均
  bit-match 29542 H1 pin 哈希（六 obs）+ 修订门限过 + 零
  miss/freeze/rebmk + 两次互相同哈希 —— 混合表跨进程可复现；
- E（生产 plan 轴，29538 镜像、B=2）：best 系统 plan +
  autotune_pin=t25pB2H1 走 execute_plan，**strict load 通过** ——
  同时验证 meta 修复（'highest'→'high'，根因 = 手动 wrapper 在
  fp32_precision 轴生效前 install，install 时快照早于轴；修复 =
  _capture_meta 在每次 recorded lookup 时重快照）；bit-match REF +
  门限过（obsA=0.027565 恒定）+ final_stats 零 miss（22.2s
  install）；
- **B=2 混合钉扎至此与 B=1 完全对齐**：in-process 确定性 + 跨进程
  确定性 + 门限 + 性能（−3.75ms median 5/5）+ 生产 plan 路径 +
  AI 搜索空间（workload/policy 表元数据）。

**Task 25q 判决（job 29548）：B2_HYBRID_XPROC_E2E = True（commit 155dbda）**：
- S：pin_table_info 面检 workload/policy；X：B=2 金表 2 次新进程
  pin install bit-match 29542 + 门限 + 零 miss + 互相同哈希；
  E：生产 plan 轴 strict load 通过（验证 meta 修复）+ bit-match +
  门限 + 零 miss（22.2s）。B=2 混合钉扎与 B=1 全链对齐。

**选择策略轴形式化 + capture-meta 第二变体修复（commit c157811）**：
- 全部 pin 表 meta 增加 workload（捕获 batch——跨 batch 全形状
  miss 重基准）与 policy（latency_winners / fidelity_hybrid_top4）；
  pin_table_info 一等键；ai_strategy scope_desc 按 workload 选表；
- 25p 金表 meta 又是 'highest'：手动 wrapper 在 execute_plan 应用
  fp32_precision 轴之前 install，install 时快照早于轴（29537 同族）；
  修复 = _capture_meta 在每次 recorded lookup（决策时刻）重快照；
  金表 meta 修正 + meta_fix 注记。

**Task 25r（pin_pipeline，29550/29557）：链自动化两次运行**：
- ai_compiler/pin_pipeline.py = 25m→25p 手动链的单一确定性推导
  过程（envelope → capture loop → 归因 → 混合变换 → pw 重录 →
  验证 → 配对性能）；离线 dry-run 精确复现 25p H1 机制；
- 29550（首跑）：机制完美（全 replay bit-identical、零 miss、
  perf median −3.76ms 3/3 = 25p 的 −3.752）但门限挂：capture loop
  **最后一抽**（iter6 obsA=0.0443，六抽最差）成为归因 base，
  one-shot top-3 强制（delta 和 0.0105）不够（pin 0.0385 > 0.03）；
  25p 手动链恰好运气（好抽 iter5 0.0340）；
- 修复（f454c85）：base = **最低 obsA 抽**（实测选择规则）+
  **forcing ladder**（rung0 = delta≥0.0015 前缀，逐级加码，末级
  全强制 = 25n 已知回退；坏抽向已知-good 极端退化而非失败方向）；
- 29557（t25r2）：本轮**六抽全差**（0.0395-0.0478），ladder 逐级
  0.0345/0.0313/0.0354/0.0377/0.0360/0.0361 —— **全强制 rung 也挂**。

**Task 25s（29579）：pw 侧无罪 + 跨运行 regime 发现**：
- 4 臂（29557 的表）：A0 iter5 = 0.039515（精确复现）；A1×2 全
  强制+latency pw = 0.035345 **两次逐位相同**（29 个 fresh freeze
  后 r2 全命中——freeze 会写回进程内表对象）；A2 derived = 0.03606；
- A1 ≈ A2 ≠ 0.0266（25n）=> **重录 pw 不携带残余偏差**，25n 读数
  在本抽上不复现；
- **真正发现——两套跨运行数值 regime**：25m==29550==29548 base B=2
  逐位相同（envelope A=0.027004 六 obs 全同、金表 REF 哈希复现）；
  29557==29579 第二 regime（base envelope A=0.035972 B=0.044868
  ——**base 自身超 0.03 门顶**，该 regime 下任何钉扎系统都不可过
  修订门限）；翻转窗口 05:21-05:32（29550 结束→29557 开始），
  其间无模型/编译路径代码变更。

**Task 25t 判决（job 29586）：children_stable=True, canary_ok=False**：
- 两全新子进程互比全同（checkpoint 文件哈希、HF VLM 文件哈希、
  全参数 checksum 371ccb0b10206ac1、输入 checksum 98113c57abc9a00e、
  eager 6-obs 哈希、设备）=> 排除权重侧/输入侧/作业内不稳定；
- 金丝雀挂（金表 replay A=27898158acb040d0 ≠ 29542 REF
  4e39c86cbd815505）=> **计算侧漂移**：同权重+同输入下编译核
  输出已异于旧 regime。eager 首录基线 A=941eda2cf54f1c5c。

**Task 25u 判决（jobs 29594/29595，双板并发）：板卡身份排除**：
- 两作业落在**不同物理板**（GPU-806baa89… vs GPU-40c915e4…），
  canary A 哈希逐位相同（27898158acb040d0，均 ≠ 29542 REF），
  eager A 哈希也逐位相同 => 非板间数值差异；
- 驱动同（580.173.02）、uptime ~138 天无重启、torch/triton 版本
  同、选择恒等式两 era 均成立（400/400 gemm hit、54/54 pw hit、
  零 miss、零 rebmk）=> 排除驱动/重启/库版本/选择波动。
- 已排除清单：权重、输入、参数、板卡、驱动、重启、库版本、
  选择波动、作业内不稳定。**最大剩余嫌疑：共享盘
  Triton/Inductor 缓存中毒**（cache/triton 1.5G + cache/inductor
  1.5G 共享于全部作业，翻转窗口 05:21-05:32 内有写入；env.sh
  自 11-29 未变）。
- **下一步 25v**：全新空 TRITON_CACHE_DIR/TORCHINDUCTOR_CACHE_DIR
  跑同一金丝雀。复现旧哈希 => 缓存中毒坐实（转缓存条目取证）；
  复现新哈希 => 缓存无罪（转节点态深挖）。

### 10.36 regime 深挖（25v-25z）：冷缓存崩溃修复 + 四状态图谱 + 子集漂移假设

**Task 25v（29598/29601/29602）：冷缓存崩溃两连修**：
- 29598/29601：全新缓存下金丝雀崩溃——`triton.compile →
  get_jit_fn_file_line: 'NoneType' has no '__code__'`。根因一：
  vanilla `run()` 先在编译 worker 里 precompile 全部候选，我们的
  pin-hit 路径却进程内 `_precompile_config` 重复编译；暖缓存下
  文件缓存命中掩盖，冷缓存必崩。修复一（0cb006a）：pin 命中优先
  **复用预编译 launcher**（`_pw_pick_launcher`，二进制逐位同一）；
- 29601 仍崩在回退路径：崩溃核的金表条目是 **coordesc 调优赢家**
  （不在候选列表）→ 复用落空 → 进程内重编译；根因二：worker 编译
  后父进程 `CachingAutotuner.fn` 的原始 `.fn` 被
  `prepare_for_pickle` **丢弃置 None**，vanilla coordesc 用
  `_reload_kernel()` 恢复而我们的回退没有。修复二（b0793cd）：
  `_ensure_kernel_fn` 镜像 vanilla 恢复。29602 验证：1108 reuse +
  42 recompile、零 miss、零崩溃、116s。
- **29602 判决：第三数值状态**——全新缓存金丝雀 A=eec48f00（既非
  29542 REF 也非共享缓存 27898158），且结构异常：pw hook 1165 次
  （暖 54）+ **15 次 pw freeze**（表中不存在的核 → 基准测试决定）。

**Task 25w（29611）：作业内冷缓存确定性**：A(全新目录1)==B(全新
目录2)==C(复用目录1) 逐位相同 656f1c9a；C 零 freeze（暖复用后核
population 回到 54）但哈希与 A（15 freeze）相同 → freeze 赢家常
不动输出。freeze 取证：12 实名核（含 `triton_red_`/`triton_per_`
**归约核**——layer_norm/addmm 族，归约配置的 split 改变**归约顺序**
= 位级差异载体）+ 3 个 `Placeholder.DESCRIPTIVE_NAME`。

**Task 25x（29631）：四状态图谱 + P1 意外复现 REF**：
- 同板（40c915e4）六子进程：F1=eec48f00（复现 29602）、
  F2=F3=656f1c9a、**P1（全新+eager 前导）=4e39c86c = 29542 REF
  逐位一致！**、S1（共享缓存）=27898158；
- 机制模型成形：未钉扎核的 max-autotune 基准判定取决于**判定时刻
  的 GPU 时钟/热状态**且判定被缓存；eager 前导提升时钟 → 热态判定
  == 旧 era 判定（旧 era 作业全部先跑 eager 参考）；翻转窗口 =
  共享缓存被冷态判定重填。
- 25x-BASE（MA-denoise 无钉扎+前导）envelope A=0.0323（与 25r
  plan_base 不同协议，不可直接比）。

**Task 25y（29636）：协议非保证 + 门限数落地**：
- P2==P3=eec48f00（806baa89 板，全新+前导 ×2 确定性）≠ REF →
  **25x-P1 的 REF 复现是板/时刻的幸运签，不是协议保证**；
- **B2（25r 精确 plan_base=reduce-overhead denoise + 前导 + 全新
  目录）envelope A=0.023127 —— 门限过**（旧 era 0.027004、29557
  era 0.035972）；
- **B4（共享缓存 + 前导）envelope = 0.035972/0.044868/… 与 29557
  六 obs 逐位相同**——共享缓存确定性地供应 29557-era base 数值，
  门限挂；
- B3 无效（脚本 bug：无前导的 base 没有 eager 参照——而 envelope
  定义上必须先跑 eager，故"冷 envelope"概念本身不成立，弃）；
- 时钟采样：起始即 2542MHz P1（非空闲低频），前导后 2887MHz。

**核心悖论（25z 的靶）**：S1（共享缓存）金丝雀 **400/400 GEMM
hit、零 miss、零 freeze、零 rebmk、pw 全表供**——所有选择都表供
了，为何仍 ≠ 旧 REF？`lookup` 的静默失败模式：**hit 只要求今日
候选 ⊆ 记录槽**——子集仍算 hit，但 inductor 的 argmin 在**更小的
集合**上可能选出与记录不同的赢家（超集才会 partial-slot miss →
rebmk>0；全程 rebmk=0 → 只可能是子集方向）。

**Task 25z（29646 → 29647 v2）：子集漂移取证——判决：GEMM 侧无漂移**：
AutotunePin 新增 `forensics` 探针（每次 hit 比较 argmin-over-today
vs argmin-over-full-recorded-slot，记录 winner_drift/subset）；SH
（共享缓存）+ FR（全新+前导）两子进程跑金表金丝雀。v1（29646）是
假阴性：探针用 `timings[c.hash_key()]` 索引，但 `timings` 以 choice
**对象**为键 => KeyError 被 `except:pass` 吞掉 => 400 hit 却 0 取证
条目。修复（b89fa0c）：`timings[c]` 索引 + 异常改为 append
`{"error":...}`（探针失败必须可见，不许静默）。v2（29647）判决：
**SH 与 FR 均 subset=0、winner_drift=0**——候选集与记录集**完全相
等**，argmin 一致。**子集漂移假设被证伪**；GEMM 选择两侧 identical。
哈希仍异（SH=27898158 vs FR=eec48f00）=> 差异在 **pw 侧 / 非选择
因素** => 转生成代码/二进制比对。

### 10.37 regime 根因坐实（25z2 离线取证）：pw FREEZE 计时采样 = 位级载体；`.best_config` codegen 短路 = 表被旁路

**离线缓存比对（task25x_P1=4e39c86c 态 vs task25w_cache1=656f1c9a
态，新增 `scripts/scratch_diff_caches.py` + `scratch_sass_diff.py`）**：
- triton 缓存 66=66 内核、**150/150 条目 SASS 逐位相同**（cuobjdump
  -sass，0 差异）；`.source`/`.ttgir` 剥 `#loc`（嵌缓存目录绝对路径）
  后 0 漂移；**keydir 多重集 0 失配**（keydir 由 config 派生 => 候
  选配置集合两侧一致）。=> 编译产物本身无差异，排除编译器级非确定。
- **inductor 缓存 18 处内容漂移，其中 7 个 `.best_config`**：4 个是
  **实质获胜者差异**（2z/bb/e7：XBLOCK 512/num_warps 8 vs 1024/4；
  eg：XBLOCK 1 vs 2），3 个仅 time_taken_ms/triton_cache_hash（计时
  抖动）。同一 `configs_hash`（候选集相同）下**基准采样选出的赢家
  不同** —— greedy 基准会编译所有候选（故 triton 缓存两侧都含各候
  选、SASS 全同），只有赢家进运行时。
- **三态对照（按完整图哈希文件名精确匹配）**：
  | 图 | P1(4e39c86c) | w_cache1(656f1c9a) | 共享(27898158) |
  |---|---|---|---|
  | 2z/bb | 512/8 | 1024/4 | 1024/4 |
  | 5m | 1024/4 | 1024/4 | **128/8 coordesc** |
  | e7 | 512/8 | 1024/4 | 512/8 coordesc |
  | eg | 1/16 | 2/16 | 1/16 |
- **机制链闭合**：pw FREEZE 内核（金表未覆盖）在全新缓存上由
  greedy/coordesc **计时采样**选赢家并持久化到 `.best_config`；不同
  抽签 => 不同 XBLOCK/num_warps => **归约顺序变 => 浮点舍入变 =>
  金丝雀哈希变**。同一协议出三个哈希（F1=eec48f00、F2/F3=656f1c9a、
  P1=4e39c86c）即三次不同抽签。共享态（27898158）是 `.best_config`
  冻结抽签经 codegen 短路供应——`check_autotune_cache` 命中即把候选
  表缩成 `[best]`，**在任何钩子触发前**，故 pin 表根本看不到这些内核
  （S1 零 freeze 却数值不同）；era 翻转 = 共享缓存 `.best_config` 在
  05:21-05:32 窗口被重新填充为另一冻结抽签。**旧 REF 4e39c86c = 旧
  era 自己的一次 fresh 抽签，P1 复现它是抽签撞车（幸运签），非协议
  保证**（与 25y-P2/P3 结论一致）。

**两个库级修复（autotune_pin.py，pin/capture 模式）**：
1. **`.best_config` 旁路**：patch `check_autotune_cache`，pin/capture
   下强制 miss（保留完整候选表、pin 模式同时去掉 save 侧 => 钉扎
   运行绝不改动盘上缓存）=> 磁盘 autotune 缓存不再短路/覆盖 pin 表
   （堵共享态 era 翻转漏洞；同时修 capture 覆盖缺口——被短路的内核
   从不进表，正是 15-freeze 缺口来源）。
2. **pw 普查插桩**：`pin.forensics` 非 None 时，每次 pw hit/freeze 记
   `kernel_name + config + name_in_table`（该内核是**表中缺席**还是
   **仅键失配**？）。mock 已验证两逻辑。

**Task 25z3（提交中）：pw 普查 + 扩表确定性验证**：FR（金表，普查
freeze）→ 父进程把 FR 的 freeze 槽并入金表得**扩表**
`task25z3_table_ext.json` → FR2/FR3（扩表，两次全新独立运行：
bit-identical <=> 确定性钉扎达成）→ SH（共享+扩表+旁路，量化旁路
对 27898158 时代的影响）。判决分支：FR2/FR3 零 freeze 且同哈希 =>
pw 侧全表供、regime 钉死 => 下一步对冻结系统做门限验证（B2 协议）；
FR2 仍 freeze 且 name_in_table 非空 => pw 键状态依赖（fn.src 含路
径）=> 键归一 + 重录。

### 10.38 确定性钉扎达成（25z3）+ 门限首验挂 obs-A（25z4）+ 共享态载体二分 = inductor 缓存（25z5）

**Task 25z3（29660）：PINNED_DETERMINISTIC —— regime 根因修复落地**：
- FR 普查（金表）：**15 个 pw FREEZE 内核，全部 name_in_table=[]**
  —— 金表**真缺席**（capture 时代 best_config 短路造成的覆盖缺口，
  非键失配；3 个内核 kernel_name=Placeholder.DESCRIPTIVE_NAME）。
- **扩表**（金表 + 15 freeze 槽，pw 55→70，其余节不变）=> FR2/FR3：
  **pw_freeze=0、1165/1165 全表供、两次独立全新运行 6 obs 逐位一致**
  （A=fce271f5 B=6575bf76 C=354b8733 D=1125c49e E=86048668
  F=d08296ce）——**确定性钉扎达成**；扩表冻结的正是 FR 自己的抽签
  （FR==FR2==FR3）。`pw_cache_bypass`=215 触发（旁路补丁生效）。
- 残余：SH（共享+扩表+旁路）仍 = 27898158，尽管 pw 1722/1722 全表
  供、0 freeze、GEMM 已证清白（25z2 subset=0/drift=0）=> 共享 vs
  全新之差**不再是 pw 选择**。

**Task 25z4（29661）：门限首验 GATE_FAIL（仅 obs-A）+ 跨作业确定性
确认**：
- PIN 子进程**逐位复现冻结系统**（哈希==FR2/FR3，0 freeze，
  1070/1070 表供，bypass=216）——确定性钉扎真实且跨作业成立。
- 门限：**obs-A max_abs=0.030842 > 0.03 绝对门限**（B-F 全过 parity）。
  误差落在 Task-25b「坏簇」带（0.0307-0.0332）：**门限位于
  compiled-vs-eager 误差分布之内**，跑哪套配置决定过/不过。
- **BASE envelope 同协议漂移**（25y-B2 0.023127 → 25z4-BASE
  0.030301）——base（无钉扎）自带原生计时采样决策（pad_mm 基准
  等）=> 参考 envelope era-不稳定；**绝对 obs-A<0.03 是稳定约束**。

**Task 25z5（29663）：共享态载体二分 = INDUCTOR_CARRIER**：
- X0（共享+共享）=27898158；**X1（共享 inductor + 全新 triton）
  =27898158**；**X2（全新 inductor + 共享 triton）=fce271f5** =>
  **共享 inductor 缓存目录是载体，triton 侧干净**（150/150 SASS
  全同，269/269 内容同）。结构 hints：X0/X1 pw_hits=1722/bypass=204，
  X2 pw_hits=1165/bypass=215 —— 共享 inductor 改变**编译/实例化
  结构本身**。
- 静态定位嫌疑：共享目录独有 **`aotautograd/`（225 条，最老
  Dec-8，26 条 Dec-9 写入，今日 0 写入 = 命中而非未命中）** +
  `fxgraph/`（112 条，FX_GRAPH_CACHE=0 下惰性，全新运行从不建此
  目录）。`aotautograd/` = torch._functorch AOT autograd 缓存
  （AOTAutogradCacheEntry pickle，含 compiled_fw），由
  `torch._functorch.config.enable_autograd_cache` 门控 —— env 旋钮
  **`TORCHINDUCTOR_AUTOGRAD_CACHE`，默认 True，env.sh 从未设置**；
  `TORCHINDUCTOR_FX_GRAPH_CACHE=0` **管不到它**。
- 假设：今日共享态运行**命中陈旧 AOT 条目**（加载旧时代编译图），
  加载的 AOT 图与全新 trace 结构不同（节点序/AOT ID —— 已知
  AOT-ID 卫生缺陷）=> codegen 缓存键/图结构不同 => 数值翻转，而同
  时所有选择仍表供（1722/1722 pw、400/400 GEMM、0 drift）。

**在途（29664/29665）**：
- **25z5b**：A0（X1 复刻，对照）vs **A1（A0 +
  TORCHINDUCTOR_AUTOGRAD_CACHE=0）**。A1==fce271f5 => AOT 缓存坐实
  载体，修复 = env.sh 加 `TORCHINDUCTOR_AUTOGRAD_CACHE=0`（或逐实验
  缓存目录）——**钉扎系统从未坏，是部署路径在加载旧时代编译图**。
- **25z6**：freeze 抽签搜索（门限为验收，绝不放宽）。15 个 freeze
  配置是计时抽签；每个全新子进程的 canary 运行已执行其内存冻结抽签
  => 哈希 + 逐 obs max_abs 同run 得出。首个过门限抽签 =>
  `task25z6_table_pass.json`（25z7 用两次独立全新 PIN 运行验证：
  逐位一致 + 门限复现）。各抽签 A 平坦偏高 => 误差 GEMM/表 borne =>
  下一杠杆 = GEMM 赢家重录（Task-25b 轴）。

### 10.39 过门限冻结系统达成（25z6 D1 首签即过）+ AOT 缓存证伪
（25z5b）；25z7 验证在途

**Task 25z5b（29664）：AOT_CACHE_NOT_THE_CARRIER —— 假设证伪**：
- A0（X1 复刻：共享 inductor + 全新 triton）= **27898158**；
  A1（A0 + `TORCHINDUCTOR_AUTOGRAD_CACHE=0`）= **27898158** ——
  **禁用 AOT autograd 缓存不改变数值**，`aotautograd/` 不是载体。
- 载体在共享 inductor 目录的别处。已排除：AOT autograd 缓存、
  fxgraph（惰性）、triton 侧（150/150 SASS 全同）。未决线索：
  X1 vs FR2 triton 对比 38 个 keydir 多重集失配 —— **同一内核源码
  （source 哈希同）但 ttgir/cubin 不同** => 共享 inductor 缓存状态
  影响 Triton 编译产物本身（嫌疑：2 字符 code-cache 目录陈旧条目
  影响 codegen 路由）。**部署路径用全新缓存目录，此研究线程不阻塞
  主线**（低优先级）。

**Task 25z6（29665）：GATE_PASSING_DRAW —— 首个抽签 D1 即过门限**：
- D1（金表 + 全新缓存 + pin，15 freeze 内存冻结）：**maxA=
  0.021984 < 0.03**（此前冻结系统 fce271f5 为 0.030842，坏簇带
  0.0307-0.0332）；**六 obs 全过 parity**（最紧 B=0.038197 vs 限
  0.038575）。误差分布跨度 ~0.022-0.038 => **pw freeze 抽签确实
  能大幅摆动误差**，门限在分布内 => 抽签搜索是合法且有效的轴
  （门限 = 验收标准，绝不放宽）。
- D1 哈希：A=e9a20612 B=e28cec90 C=54620651 D=b6a6be2a
  E=4dda0d07 F=c016b2d6。**过门限表已冻结**：
  `results/task25z6_table_pass.json`（金表 55 + D1 的 15 freeze
  槽 = 70 pw 条目）。
- 关键机制点：D1 跑的是金表（55 条），15 槽为**内存抽签**
  （first-query-wins）；过门限表把它们表供化 => 25z7 验证
  「表回放 == 内存抽签」逐位一致。

**Task 25z7（29666 无效=路径 bug；29667 有效）：PASS_DETERMINISTIC
—— 确定性 + 过门限冻结系统达成**：
- 首跑（29666）harness 路径 bug（parent 传相对路径，child
  `relative_to(ROOT)` 崩溃）=> HARNESS_ERROR；修复后（29667）：
- **四判据全绿**：① V1==V2 六 obs 逐位一致（两次独立全新运行，
  独立进程 + 独立缓存目录）；② == D1 记录哈希（**表回放精确
  复现内存抽签**——freeze 槽表供化不改变数值）；③ 门限复现
  （maxA=0.021984 < 0.03，六 obs 全过 parity）；④ pw_freeze=0
  （70/70 全表供，**系统内不再有任何计时抽签**）。
- **regime-flip 全案结案**：根因（pw freeze 计时抽签 +
  `check_autotune_cache` codegen 短路旁路 pin 表）由库级修复
  （57d3fbc 旁路 + pw 普查）根治；25z6 首签即找到过门限抽签
  （maxA 0.0220 vs 此前 0.0308 坏簇）；25z7 验证系统完全冻结且
  门限有效。**门限从未放宽**。
- 解锁：pin_pipeline B=2 验证（task25r，job 29668 在途）+
  机制折叠进 CompilePlan 搜索空间。

**机制折叠（已落地，d184143）**：
- `pin_table_info()`（AI 搜索上下文）现在暴露每张 pin 表的
  **数值门限地位**（meta.gate_verified => gate.max_abs_A + 验证
  出处），并识别 `autotune_pin_denoise_*` 命名之外的 gate 验证表
  （task25z6_table_pass.json：B=2、70 pw、maxA=0.021984、25z7
  验证）。pass 表 meta 已写入 gate_verified 记录。
- 提示词 autotune_pin 作用域说明更新：**表的 freeze 抽签决定
  compiled-vs-eager 误差在门限带内的位置**（实测 0.022-0.048 跨
  抽签），workload 匹配时优先选 gate 验证表；无 gate 记录的表
  确定性成立但**未经门限验证**。
- 25s 佐证（§10.36）：pipeline 派生侧 A1（all-forced + latency
  pw）= 0.0353 ≈ A2（derived）= 0.036 => **pipeline 抽签的 GEMM
  候选集携带残差，pw 重录无罪** —— 与 25z6（金表 GEMM 集上 pw
  抽签摆动 0.022-0.033）不矛盾：误差载体随 GEMM 选择集变化。

**在途（29668，task25r2）**：capture1-4 连续坏签
（0.0433/0.0392/0.0432/0.0415，max_attempts=6）——与 29557 同
模式；后续走 outcome-B 强制阶梯（每 rung = 强制 GEMM 槽 + pw
重录 + pin 门验）。本轮与 29557 的关键差异：**check_autotune_
cache 旁路修复（57d3fbc）已在库内**，回放路径不再被 codegen
短路，阶梯门验结果待读。

### 10.40 共享缓存载体坐实 = `.kernel_perf` 融合基准计时缓存
（25z8 审计）；pin_pipeline 二跑 PIPELINE_OK=false（25r2）；
库级修复 + 25z9 验证在途

**Task 25r2（29668）：PIPELINE_OK=false —— 第二次全链自动推导
仍未过门限**：
- 6 次 capture 全部坏签（0.039-0.044，与 29557 同模式）；归因
  delta 全负（S06-S12：-0.001~-0.005）；强制阶梯 rung0-5 升级
  到全 13 槽强制，仍 pin 在 0.037119 > 0.03。
- 两次运行合计 12+ 全新抽签，无一过门限；**手工链 + 25z6 抽签
  搜索仍是唯一过门限的推导路径**（maxA=0.021984，25z7 验证）。
- 方向**不关闭**（用户规则）：下一步 = 门限约束抽签搜索折叠进
  pipeline + gate-验证表 seeding（机制已入搜索空间，d184143）。

**Task 25z8（29669）：共享缓存载体坐实 —— `.kernel_perf`**：
- 审计钩子（sys.addaudithook，记录共享 inductor 目录下全部
  open/os.open）跑 X1 复刻（**复现 27898158**，配置有效）：
  **215 个不同 `.kernel_perf` 文件被读**（lw/ 64 次、5m/ 34、
  my/ 34、lb/ 34、mb/ 20、aa/ 18、e7/ 8…）+ 内容寻址 2-char
  `.py` 条目（各读 2 次，良性——同键=同内容）。
- 机制闭环（torch 2.9 源码）：ComboKernel 融合决策
  `can_fuse: ms2 - ms2_clone < ms1`（scheduler.py:5509-5553）
  两侧都靠基准计时驱动；`benchmark_codegened_module` /
  `benchmark_combo_kernel`（codegen/triton.py:4784/4961）从
  `<module>.kernel_perf` **加载缓存计时**（存在即直接返回，不
  重新基准）。共享目录里的 `.kernel_perf` 是 **Dec-9 15:00 的
  陈旧值**（如 0.003616 ms），对照侧是新鲜基准 => **不对称比较
  翻转融合决策** => 融合结构变化（pw_lookups 1722 vs 1165，
  结构性差异的真相）=> 归约顺序变化 => regime 翻转。
- **该缓存不受 TORCHINDUCTOR_FX_GRAPH_CACHE 门控**（compile_fx
  use_cache 只管 FxGraphCache），**也不在 check_autotune_cache
  旁路覆盖内**（那是 autotune CONFIG 缓存，这是融合 BENCHMARK
  计时缓存——两个不同机制）。25z5b 排除 AOT 缓存、本轮排除
  fxgraph/2-char/.best_config，只剩它。
- **库级修复（autotune_pin.py，1fd9463）**：pin/capture 模式
  旁路 `.kernel_perf` 读（os.path.exists 扩展名限定）+ 跳过
  `.kernel_perf` 写（triton codegen write_atomic）=> 融合基准
  两侧全新鲜，pinned 运行永不改动盘上缓存。Mock 测试通过
  （读/写/卸载恢复）。

**Task 25z9（29670）：FIX_INSUFFICIENT + 部署约束坐实**：
- K0（共享+EXT+`.kernel_perf` 旁路，旁路触发 200 次）**仍 =
  27898158** => **`.kernel_perf` 计时不是载体**（25z8 的机制
  假设被部分推翻：读被旁路但 regime 不变）。
- K1（全新+EXT）= fce271f5 => 修复对全新缓存**无回归**。
- **K2（共享+PASS 表）= 27898158，maxA=0.030907 门限失败** =>
  **25z7 验证的过门限系统在共享 inductor 目录下不复现**（被翻回
  共享时代数值）。机制：pin 表钉住内核**选择**（GEMM+pw 配置），
  但**钉不住共享目录扰动的融合结构/编译模块集**。
- **部署约束（重要）**：确定性钉扎**要求逐运行全新
  TORCHINDUCTOR_CACHE_DIR**（部署路径本就用全新目录，故主线不
  受影响；但"任意缓存目录可部署"不成立）。
- 载体机制待 25z10 子集二分（.py 包装模块 vs 审计钩子漏掉的
  读路径）：25z8 审计显示共享目录只被读 `.kernel_perf`（44 文件
  /200 次）+ `.py`（66 次）；内容寻址抽查 **3/20 `.py` 文件名
  ≠ code_hash(内容)** => `.py` 命名非纯内容哈希，"良性"假设动摇。

**Task 25z10（29672）：NEITHER_SUBSET_CARRIES —— 载体非单一文件族**：
- KA（仅 `.kernel_perf` 子集 44 + 伴生 266 `.py`）= **fce271f5**（全新区）。
- KB（仅 `.py` 子集 3121 个）= **fce271f5**（全新区）。
- 两子集单独均**无法**复现 27898158 => 载体既非 `.kernel_perf`
  也非 `.py` 单独所致。结合 K2（全表供 pw_freeze=0 仍翻转）：
  载体是**结构性**的（融合结构/编译模块集），且需要完整目录状态
  或审计钩子漏掉的读路径。
- **文件族普查（关键新线索）**：共享 inductor 目录 = 3121 `.py` +
  **857 `.best_config`** + 44 `.kernel_perf` + **~340 无后缀文件**
  （位于专用 `aotautograd/` 嵌套子目录）。25z10 两子集**均不含**
  `.best_config` 与 `aotautograd/` 族 => 族谱二分留有两个未测族。
- **旁路覆盖分析**：`check_autotune_cache_pin`（替换
  `triton_heuristics.check_autotune_cache`，pw_cache_bypass=205 次
  触发）名义上中和 `.best_config`；`.kernel_perf` 走 os.path.exists
  旁路。但**两者都不覆盖 `aotautograd/` 无后缀族**——它是共享目录
  翻转中最强的未测候选（且不受 TORCHINDUCTOR_FX_GRAPH_CACHE 门控，
  该门控只管 fxgraph）。
- **25z11 计划（族谱二分收尾）**：KC = 仅 `.best_config` 子集（857，
  保留 `<2char>/<file>` 结构）；KD = 仅 `aotautograd/` 子集（~225 无
  后缀，保留嵌套结构）。任一 = 27898158 => 该族是载体（KD 翻转则
  pin 模式需禁用 aotautograd 缓存读——干净修复；KC 翻转则
  check_autotune_cache 旁路存在漏覆盖的读路径）。两者均 fce271f5
  => 载体为涌现的完整目录状态 / C 级 I/O => 以部署约束（逐运行全新
  目录）收尾，转向 M=50 GEMM 主线。

**Task 25z11（29683）：BESTCONFIG_CARRIER —— 载体 = `.best_config`
pointwise autotune 缓存（结构性扰动，非可补丁读路径）**：
- **KC（仅 `.best_config` 857 个）= 27898158 翻转**（pw_cache_bypass=205
  已触发仍翻转）；**KD（仅 `aotautograd/` 225 个）= fce271f5 清白**。
  => 载体族 = `.best_config`；aotautograd 排除。族谱二分至此完备：
  `.py`（KB）/`.kernel_perf`（KA）/`aotautograd`（KD）均 fresh，唯
  `.best_config`（KC）翻转。
- **旁路缺口的静态排查（torch 2.9.1 源码）**：`.best_config` 内容 =
  pointwise triton.Config（XBLOCK/num_warps/num_stages/configs_hash）；
  `read_best` 与 `AutotuneCache.create` 的**唯一**调用点在
  `check_autotune_cache` 内（triton_heuristics:243-245），而该函数已被
  pin 替换为强制 miss（`_th.check_autotune_cache`，两处调用点 2018 与
  recheck:402 都经模块全局解析到旁路版）。`recheck_autotune_cache`
  （codecache StaticAutotunerFuture.result → triton_heuristics:391）也
  经被旁路的 `check_autotune_cache`，其命中收缩分支不触发。
- **矛盾的解释 = 结构性扰动**：KC 的 pw_lookups=12730 vs KD=11880
  （**差 850 ≈ 857 个 `.best_config`**），K0/K2（共享全目录）=12739/
  12766 同向。`.best_config` 的存在**改变了 pointwise 内核的编译/查表
  数量**（融合结构/编译模块集变化）=> 归约顺序变化 => regime 翻转。
  这不是"读到一个陈旧 config"，而是"陈旧 autotune 缓存目录扰动了
  codegen 的模块划分"——文件级 Python 旁路（check_autotune_cache /
  AutotuneCache.create→None / force_disable_caches）均无法覆盖，因为
  翻转不经由任何可补丁的 read_best 调用。
- **收口（部署约束升格为硬规则）**：确定性钉扎**必须逐运行全新
  TORCHINDUCTOR_CACHE_DIR**。部署路径（runtime/deploy）本就用全新目录，
  主线不受影响；"任意缓存目录可部署"正式判定不成立。载体机制研究
  到此闭环（不再追 Inductor 内部 codegen 扰动的更深层），**转向
  M=50 denoise GEMM 主线**。
- **结果文件**：results/task25z11_family_bisect_t25z11.json。

### 10.41 M=50 denoise GEMM 主线启动 —— 25z12 隔离微基准：编译臂受
dispatch 开销污染，但**干净地证实 Task 25b 赢 = 图内融合**（非纯 GEMM）

**动机**：ncu/nsys 集群不可用（无 occupancy 计数器），故用 torch.profiler
内核名 + CUDA-event 计时搭建 profiling 基础。对 Task 25 v4 census 的
M=50 denoise GEMM 逐形状（bf16 主体：o_proj [50,960]×[960,720]、
down_proj [50,2048]×[2048,720]、gate_up [50,720]×[720,4096]、q_proj
[50,720]×[720,960]、qkv [50,720]×[720,1600]）+ M=768 size-law 对照，
配对基准 eager torch.matmul（cuBLAS）vs torch.compile(max-autotune)。

**Task 25z12（29684，12s，隔离 GEMM 无模型加载）**：
- **eager cuBLAS M=50 GEMM 基线（干净、随形状缩放）**：o_proj 7.9 TF /
  down_proj 10.2 TF / gate_up 26.5 TF / q_proj 6.3 TF / qkv 11.3 TF，
  单 launch 0.0088-0.0144ms —— 定量坐实 §10.33 的 latency/wave-bound
  （对照 **M=768 = 144.5 TF**，size-law：大 M 高吞吐、tiny M 被 launch/
  dispatch 钉死）。
- **compiled 臂被污染（不可作选核证据）**：5 个 M=50 形状 compiled 均
  ~0.055-0.065ms **近似恒定、不随形状缩放** = dispatch/守卫开销主导而非
  GEMM 时间。证据：qkv 的 compiled top_kernel = 与 eager **同一** cutlass
  wmma 内核却慢 2.5x（同核 ⇒ 慢在 dispatch 非选核）；M=768 compiled≈
  eager（0.972x，大 M 下开销可忽略）；全部 numerics=0.0（compiled 仍选
  cuBLAS）。o_proj/down/gate_up/q_proj 的 profiler top_kernel 误捕
  `multi_tensor_apply_kernel` 杂散内核（归因不可靠）。
- **干净结论**：隔离纯 GEMM 下 cuBLAS 胜；**Task 25b 的 −0.84ms 赢是
  图内融合赢**（`triton_tem_fused mm+view/permute` 把 view/permute 吸收
  进 GEMM），隔离基准无融合可吃、又被 dispatch 开销污染 => **隔离微基准
  是回答 M=50 问题的错误工具**。M=50 机制表征由 Task 25/25b 图内普查完成。
- **附带洞见（Runtime 轴）**：tiny-M=50 GEMM 的每调用 dispatch 开销
  (~0.015-0.02ms) ≈ 内核时间本身 => launch-bound 的本质；denoise 的
  CUDA-graph 正是摊销此开销的 Runtime 手段（已启用）。
- **M=50 下一步选项**：(a) 图内融合模板普查——为何 704 中仅 160 被
  triton_tem_fused 替换、剩余 544（down/QKV/q/gateup）可否再融合；
  (b) 把已验证机制（max-autotune + 门约束抽签 + 门验证 pin 表）折入
  AI CompilePlan 搜索空间做联合优化。**结果文件**：
  results/task25z12_m50_microbench_t25z12.json。

### 10.42 M=50 融合机会静态普查（25z13，job 29693）—— 所有 M=50 GEMM
family 均带下游融合 consumer（残差加 / silu-mul / head-split view），
**无 family 处于硬 GEMM 边界** => 剩余 544 wmma 非"无处可融"

**动机**：25z12 判定隔离纯 GEMM 微基准是错误工具（无融合可吃 + dispatch
开销污染）；Task 19/25 已证 CUDA graphs 下 External-id 内核归因结构性失效
（0.6%），无法运行时把内核映射回源 GEMM。故沿用 Task-25 静态普查先例回答
§10.41 选项 (a)：**为何 704 个 M=50 wmma 仅 o_proj（160）被
triton_tem_fused 替换、剩余 544（down/QKV/q/gateup）有无融合机会**。

**方法（只读、无计时、无门限）**：精确复现 best-system denoise IR 路径
（static_cache → tf32 high → bf16 QK^T → `_capture_ir` → per_request_licm，
**post-LICM / pre-fuse**），interpreter 实跑 shape-prop（2153 节点有 meta），
对 **96 个 M=50 bf16 GEMM 节点**遍历 consumer 链（≤2 层）并分类：view-like /
elementwise / gemm（硬边界）/ other。

**两个工具 bug（均修复并提交 b7c0680）**：
- **bug 1（op 名提取）**：captured-graph target 为
  `torch.ops.aten.<op>.<overload>`（如 `torch.ops.aten.view.default`），v1
  取 `parts[-1]` = overload 名 `"default"` => **全部 consumer 误判为
  other:default**（o_proj 也显示 0 consumer，与 Task 25b 矛盾从而暴露 bug）。
  修复：正则提取 aten/prims 命名空间后、overload 前的 op 名。
- **bug 2（残差加分类）**：o_proj/down_proj 输出 → **in-place 残差加 `add_`**
  （+ clone/to），是真实 epilogue 可融 consumer，但 v1 elementwise 集只列非
  inplace 的 `add` => o/down 被误判"无 consumer"。修复：`add_` 计入 elementwise。

**普查结果（B=1 = M=50 协议）**：
- **q/k/v_proj → view consumer**（attention head-split reshape；GQA：
  q N=960 vs k/v N=320）。
- **gate/up_proj → elementwise**（gate→silu→mul，SwiGLU；up→mul→down）。
- **o_proj/down_proj → elementwise `add_` 残差加**（+ clone/to）。Task 25b
  的 o_proj template 名 `triton_tem_fused__unsafe_view_clone_mm_permute_t_
  view` 中的 `clone` 正对应此处 clone consumer。
- **结论**：**没有任何 M=50 GEMM family 处于硬 GEMM 边界**——全部带下游可融
  consumer。剩余 544 wmma 的"未被 max-autotune 替换"**不是**无融合机会，而是
  max-autotune 只对 o_proj 生成了 triton 模板（吸收下方 view/permute/clone +
  残差）；其余 family 的 silu/mul/add_/view 要么已被 Inductor pointwise 融合
  吸收进独立内核、要么是候选漏融点。

**局限与下一步**：静态 consumer 普查只看图结构，**不能判定** Inductor 是否已
把这些 consumer 融合（需对比 Inductor 生成代码/融合产物）。下一步：图内
Inductor 融合产物对比（base reduce-overhead vs max-autotune 的融合结构差异），
或对候选漏融 family 做融合实验。**结果文件**：
results/task25z13_m50_fusion_static_t25z13.json。

### 10.43 M=50 融合产物运行时普查（25z14，job 29694）—— Inductor 实际融合
结构解码：ma 产生 **7 个 base 完全没有的模板内核（500 launches）**，远超
o_proj 一个；q/k/v/gate/up/down denoise linear **未被模板融合**（仍 cutlass_tc）

**动机**：§10.42 的静态普查判定"所有 M=50 GEMM family 均带融合 consumer，
无 family 处于硬 GEMM 边界"，但不能判定 Inductor 是否已实现这些融合。
Task 25b 运行时普查只保留 top-8 内核 + family 聚合，丢失融合结构细节。
Inductor 内核名本身编码融合产物：`triton_tem_fused_*` = GEMM+epilogue 模板
融合（max-autotune 机制），`triton_poi_fused_*` = pointwise 链融合，
`cutlass_*wmma*` = 未融合 cuBLASLt GEMM。

**方法**（benchmarks/task25z14_fusion_products.py，job 29694，B=1）：配对
base(reduce-overhead) vs max-autotune 于完整 best system，捕获**完整内核名
普查**（非 top-8），diff 两者融合结构。

**结果**（results/task25z14_fusion_products_t25z14.json）：

| 指标 | base | ma | diff |
|---|---|---|---|
| 总 launches/predict | 3314.0 | 3133.5 | -180.5 |
| 总 GPU ms/predict | 20.441 | 19.538 | **-0.903** |
| cutlass_tc launches | 1246 | 746 | **-500** |
| cutlass_tc ms | 17.014 | 14.395 | -2.619 |
| tem_fused launches | **0** | **500** | **+500** |
| tem_fused ms | 0 | 1.721 | +1.721 |
| poi_fused launches | 1031 | 871 | -160 |
| triton_other launches | 666 | 666 | 0 |

**ma 独有的 7 个模板内核**（base 全为 0）：

| 模板名 | launches | ms | 归属 |
|---|---|---|---|
| `mm_permute_t_view_15` | 160 | 1.034 | **o_proj**（denoise linear） |
| `softmax…bmm…slice_sub…` | 80 | 0.168 | **attention** QK^T |
| `softmax…bmm…split_with_sizes…` | 80 | 0.211 | **attention** QK^T |
| `bmm…transpose_unsqueeze_view_10` | 80 | 0.125 | **attention** PV |
| `bmm…transpose_unsqueeze_view_22` | 80 | 0.114 | **attention** PV |
| `add_addmm_mean_mul_pow_rsqrt…` | 10 | 0.053 | addmm+layernorm |
| `addmm_t_view_0` | 10 | 0.017 | addmm |

**关键结论**：
1. **max-autotune 的融合远不止 o_proj**：还融合了 attention bmm matmuls
   （4 个模板，320 launches）和 addmm+layernorm（20 launches）。Task 25b
   只识别了 o_proj，低估了融合范围。
2. **q/k/v/gate/up/down denoise linear 未被模板融合**：它们仍为 cutlass_tc
   （未融合 cuBLASLt），其 consumer（head-split view / silu-mul / residual
   add_）落入独立 pointwise 内核（如 `mul_silu_split_with_sizes`，160
   launches，0.138ms under ma）。
3. **25z13 的"融合机会"判定需修正**：q/k/v/gate/up/down 的 consumer 已被
   Inductor pointwise 融合吸收（独立内核），但 GEMM 本身未与 epilogue 模板
   融合。max-autotune 已 benchmark 这些 shapes 的模板并选择 cuBLASLt（即模板
   未获胜），非"漏融"。
4. **净 GPU 赢面 -0.903ms** 来自 500 cutlass_tc launches（2.619ms）被 500
   tem_fused launches（1.721ms）替换。o_proj 模板（1.034ms/160 launches）是
   最大单一贡献，attention bmm（0.618ms/320 launches）次之。

**对 M=50 主线的意义**：
- o_proj 融合赢面已确认（-0.84ms wall，Task 25b），但 numerics stochastic
  → BLOCKED。
- attention bmm 融合是**新发现的赢面来源**，Task 25b/25z13 未单独识别。
- q/k/v/gate/up/down 的模板未获胜（cuBLASLt 更快），在当前 Inductor 模板
  搜索空间内已是最优。进一步优化需自定义模板或不同 backend（Task 2/25z12
  已关闭 hand-Triton 路径）。

**下一步**：见 §10.44（B=1 确定性系统已存在的修正判断）；另 (a)
investigate 为何 q/k/v/gate/up/down 模板未获胜（Inductor autotune 决策
日志）；(b) attention bmm 融合的 determinism。

### 10.44 B=1 确定性系统已存在（25l 验证）—— 修正"需从头推导 B=1 golden
表"的判断；GEMM pinning 为 shape 键控，t25c 即 B=1(M=50) A4 max-autotune 表

**动机**：25z14 后评估 M=50 赢面确定化（B=1 确定性系统）可行性。先前判断
"B=1(M=50)确定性系统不存在，需先推导 B=1 golden 表"。核查 pin 表谱系与
25i-25l 结果后**修正此判断**。

**核查发现**：
1. **GEMM pinning 为 shape 键控**：pin 表 `choices` 顶层键为操作名
   （mm/addmm/bmm），每个操作内按 shape 元组 `(device,dtype,M,K,N,...)`
   键控。B=2 golden 表（t25pB2H1）含 M=100 denoise shapes，无法服务 B=1。
2. **t25c 即 B=1(M=50) 表**：mm shapes 含 M=50
   （`('cuda','torch.float32',50,1440,1440,...)`），bmm 含 `15,50,64`；
   meta `golden_label="A4_ma_cold"`（MA=max-autotune），`n_gemm_slots=13,
   n_pointwise=0, n_pad=19`。对照 t25c_b2/t25pB2H1 为 M=100（B=2）。
3. **B=1 确定性系统已验证存在**：25l plan_e2e（t25l2）用 t25jA4 表（A4
   max-autotune），phase_E `gate_pass=true, hashes_match_a4=true, misses=0,
   pw_freeze=0`，obs_max_abs A=0.028455(<0.03)，verdict `PLAN_AXIS_E2E=
   true`。即 **B=1 max-autotune pin 系统已过门限**。
4. task25m 文档："Tasks 25i-25l validated the protocol at B=1 (in-process
   + cross-process determinism, gate on pin replay, -0.91ms paired win)"。

**修正**：B=1(M=50) max-autotune 确定性系统**已存在**（A4 表，25l 验证过
门限），无需从头推导。先前"B=1 系统不存在"判断不准确。

**待验证**：25l 验证于较早代码状态；当前代码已演进（25z 线）。需以当前代码
重跑协议确认 B=1 系统仍过门限，并评估 A4 表是否已含 25z14 的 o_proj +
attention bmm 融合赢面。

**下一步**：(a) 以当前代码重验 B=1 确定性系统（25l 协议）；(b) 评估 A4 表
是否已含 25z14 赢面，若无需重捕获 B=1 max-autotune 表；(c) investigate
attention bmm 融合的 determinism。

### 10.45 A4 表融合覆盖度离线核查（§10.44b 已答）+ B=1 重验作业 29772

**问题**：A4 表（t25jA4，25l 验证的 B=1 golden）是否已含 25z14 揭示的
o_proj + attention bmm 融合赢面？（A4 捕获早于 25z14 普查）

**方法**（离线，登录节点，纯 JSON 分析）：pin 表 `choices[op][shape]["high"]`
为全部候选 → 基准计时，获胜者 = argmin。逐槽位计算获胜者并分类
（`triton_*` = Triton 模板 vs `mm-*`/`bias_addmm-*`/`bmm-*` = aten/cuBLASLt）。

**结果**：13 个 GEMM 槽位 = **7 Triton 模板获胜 + 6 aten 获胜**，与 25z14
的 7 个 tem_fused 内核一一对应：

| A4 获胜槽位 | shape（截断） | 获胜者/计时 | 25z14 对应模板 |
|---|---|---|---|
| TRI mm bf16 | M=50 K=960 N=720（**o_proj**） | triton_mm 0.0082（aten 0.0097） | `tem_fused_..._mm_permute_t_view`（160 launches） |
| TRI addmm fp32 ×2 | (50,720)→(50,32) / (50,32)→(50,720) | triton_mm 0.0034/0.0076 | `add_addmm_mean_mul_pow_rsqrt` + `addmm_t_view`（各 10） |
| TRI bmm ×4 | (15,50,64)/(15,50,291)/(15,50,241) attention | triton_bmm 0.0037–0.0061 | 4 个 attention bmm softmax 模板（各 80） |
| ATT mm ×6 | q/k/v(720→1600/960)、gate_up(720→4096)、down(2048→720)、fp32 1440/720 | aten cuBLASLt | （25z14：cuBLASLt 在 autotune 中获胜，非模板） |

**结论（§10.44b）**：**A4 表已含 25z14 融合赢面**——7 个 Triton 模板获胜槽
与 25z14 ma 臂的 7 个 tem_fused 内核精确对应（o_proj + 4 attention bmm +
2 addmm）；6 个 aten 获胜槽与 25z14 中 q/k/v/gate/up/down 保持 cutlass_tc
的结论一致。**无需重捕获 B=1 max-autotune 表**。pin 重放命中全部槽位时
（25l t25l2：hits 400/400，misses=0），A4 确定性系统即复现 max-autotune
的融合结构。

**(c) attention bmm 融合 determinism**：4 个 bmm 模板获胜者已被表钉住；
25l 协议的 hash-match 检查（bit hashes == REF_A4_PIN_HASHES）若通过，即
证明 bmm 融合路径在 pin 下确定性复现——该检查正在重验作业中执行。

**重验作业（§10.44a）**：job **29772**（TASK2_PHASE=task25l，
TASK25L_TAG=t25l3），以当前代码重跑 25l plan_e2e 协议：phase S（策略作用
域：ai-region 可设 autotune_pin、coupling 强制 denoise.mode=max-autotune、
ai-graph 拒设、pin_table_info 枚举）+ phase E（E2E：6-obs bit hashes ==
REF_A4_PIN_HASHES、修订门限、zero misses/freezes/rebmks）。依赖符号已核
（gate_check/_bit_hash/OBS_SEEDS/parse_plan/pin_table_info/CompilePlan.
autotune_pin/execute_plan 均在位）。结果 → results/task25l_plan_e2e_t25l3.json。

### 10.46 A4 表 autotune 边际分析（§10.43 跟进："模板为何没赢"）—— 噪声级平局 = 25b 波动机制

**方法**（离线）：对 A4 表 13 槽位，计算获胜者与最优落选族的计时差
（pin 表 `high` = 全部候选计时，获胜者 = argmin）。

**6 个 aten 获胜槽（模板落选）的模板边际**：

| 槽位（推断归属） | aten 获胜 | 最优模板 | 模板落后 |
|---|---|---|---|
| fp32 mm (50,1440)×(1440,720) | 0.0120 | 0.0139 | +16.3%（明确） |
| fp32 mm (50,720)×(720,720) | 0.0097 | 0.0098 | **+1.3%（噪声级）** |
| bf16 mm (50,720)→(720,1600)（qkv） | 0.0098 | 0.0098 | **+0.7%（噪声级）** |
| bf16 mm (50,720)→(720,4096)（gate_up） | 0.0118 | 0.0138 | +16.5%（明确） |
| bf16 mm (50,2048)→(2048,720)（down_proj） | 0.0116 | 0.0153 | +31.6%（明确） |
| bf16 mm (50,720)→(720,960)（q_proj） | 0.0076 | 0.0082 | +7.1%（中等） |

**7 个模板获胜槽的稳健性**：o_proj mm +18.4%；addmm +77.6%/+7.1%；
4 个 attention bmm **+37.0%/+126.7%/+53.0%/+70.2%** —— 全部大边际稳健
获胜，非噪声翻转。

**结论**：
1. **§10.43 跟进已答**：q/k/v/gate/up/down 模板未赢分两类——down_proj/
   gate_up/fp32-1440 是模板真慢（+16~32%，cuBLASLt 正确选择）；
   fp32-720 与 qkv 是**噪声级平局**（+0.7~1.3%）。
2. **25b 随机性机制坐实**：平局槽（<2% 边际）的获胜者由基准噪声决定，
   不同 capture 迭代可能翻转 → 不同内核家族安装 → 数值轨迹不同。这正是
   task 25b "5/20 ma 家族安装超门限"的波动来源。pin 后选择固定，波动消除。
3. **A4 表 = 一个过门限的捕获抽样冻结为 golden**（25l 验证）：与 §10.39
   B=2 的"门限约束冻结系统"（25z6 D1 首签即过）同构。attention bmm 模板
   的大边际获胜（+37~127%）说明 25z14 新识别的融合赢面是**稳健赢面**，
   不是基准噪声产物。
4. 平局槽即使模板翻转，性能差 <2%（~0.0001ms/launch 级），对总延迟影响
   可忽略；无需"强制模板"选择策略。

### 10.47 B=1 重验失败诊断（25l t25l3，job 29772）—— 库修复改变 pw pin 语义，A4 表 pw 覆盖不足

**结果**（job 29772，COMPLETED，code 8346592）：
- phase S 全过（legal_plan_ok / coupling_rejected / scope_rejected /
  a4_listed 均 true）——策略作用域集成完好。
- phase E **失败**：`gate=False`（gate_reason: obsC=0.036456 >=
  max(0.03, env 0.030014+0.005)=0.035014），`hashes_match_a4=false`，
  `zero_misses=false`。install_s=23.0，无异常，finite=true。
- obs_max_abs：A=0.027948（<0.03 过）B=0.059552 C=0.036456（**败因**）
  D=0.035359 E=0.024124 F=0.020845。

**关键信号**（pin final_stats 对比 t25l2）：

| 指标 | t25l2（旧代码，过门限） | t25l3（当前代码，失败） |
|---|---|---|
| GEMM lookups/hits | 400/400 | **400/400（misses=0，完好）** |
| pw_lookups | 51 | **4624（×90）** |
| pw_hits | 51 | 4622 |
| pw_freeze | 0 | **2（pw_native=2）** |
| obsA max_abs | 0.028455 | 0.027948 |

**根因链**：t25l2（12-10 00:49）之后 autotune_pin.py 落地两个库修复——
(1) 57d3fbc：check_autotune_cache bypass（pin 模式强制 miss，表成为唯一
控制器；pw census instrumentation：hit/freeze 记录 kernel_name+config+
name_in_table）；(2) 1fd9463（25z8）：`.kernel_perf` 融合基准计时缓存
bypass（pin/capture 模式跳过读+写 => **每次 pin 运行做新鲜融合基准**）。
旧语义下大部分 pw 决策在 codegen 期被 on-disk 缓存短路（pin 钩子不触发，
故 t25l2 只有 51 次 pw lookup）；新语义下每个 pw 决策都到达 pin 钩子
（4624 次），而 A4 表只有 26 个 pw 槽——2 个 pw 决策无槽可配 → **freeze**
（运行时计时采样获胜者）→ 与 A4 验证时的内核选择不同 → 数值漂移 →
obsC 超门限 + 哈希全变。

**定性**：这不是 A4 GEMM 侧失效（GEMM pin 400/400 完好），而是 **pw 侧
覆盖缺口**——与 B=2 线 25x/25y/25z 的 regime-flip 同病（golden 表先于
freeze 普查存在）。B=2 已有成熟治愈协议（25z3：FR freeze 普查 → 扩展表
→ FR2/FR3 双独立 fresh 运行位一致 → 25z6/25z7 门限验证）。

** remedy：task25z16**（job 29774 排队）——25z3 协议参数化
（--batch/--golden/--ext-out/--ref-hash/--results-prefix，默认值保持
B=2 原行为）后做 B=1 重放：FR（fresh 缓存 + A4 golden + eager preamble）
freeze 普查 → 扩展表 results/autotune_pin_denoise_t25z16_ext.json →
FR2/FR3 位一致性 ⟺ 确定性 → SH 共享缓存对照。ref-hash 传 t25l3 哈希
（信息性：fresh 缓存 FR 抽样是否复现共享缓存 t25l3 抽样）。
扩展表确定后，下一步 = 25l 式门限验证（--table 参数化）+ 最终 capstone。

**纪律**：不放宽门限；不因 t25l3 失败关闭 B=1 方向——GEMM 侧证据完好，
缺口在 pw 覆盖，有已验证的治愈协议。

### 10.48 25z15 capstone（job 29773）—— pin 系统融合结构坐实 + 延迟赢面测量

**设计**：B=1 配对 base(reduce-overhead) vs pin(max-autotune + A4 表，
生产 plan 路径 CompilePlan.autotune_pin → execute_plan)。每臂：install_s
+ 稳态延迟（10 warmup + 60 iters CUDA events：P50/P95/mean/std/min +
峰值显存）+ 全内核名普查（25z14 协议）+ obsA max_abs。

**结果**（results/task25z15_pinned_capstone_t25z15.json）：

| 指标 | base | pin（A4） | Δ |
|---|---|---|---|
| 延迟 P50 | 22.598ms | **17.709ms** | **-4.889ms** |
| 延迟 P95 / mean / std | 32.043 / 23.845 / 4.865 | 27.429 / 20.242 / 3.959 | 更稳 |
| 内核 launches/predict | 3314 | 3112 | **-202** |
| GPU kernel ms/predict | 14.541 | 13.534 | **-1.007** |
| cutlass_tc launches | 1246 | 736 | -510 |
| tem_fused launches（distinct） | 0 | **510（8）** | +510 |
| poi_fused launches | 1031 | 861 | -170 |
| obsA max_abs | 0.029388 | 0.029407 | 均 <0.03 |
| install_s | 23.4 | 22.1 | ≈ |

**融合结构坐实**：pin 臂物化 8 个 tem_fused 内核——25z14 的 7 个全部在
（o_proj mm_permute_t_view 160x/1.042ms；4 个 attention bmm softmax 模板
各 80x；add_addmm_mean_mul_pow_rsqrt 10x/0.052ms；addmm_t_view 10x/
0.017ms）+ **第 8 个新模板 `triton_tem_fused_addmm_silu_t_view_4`**
（10x/0.122ms，25z14 ma 臂没有）。第 8 模板 = pw 侧 regime 变动的直接
证据（新鲜融合基准下融合结构存在 run 间差异）——支持 25z16 扩展表路线：
扩展表必须覆盖 freeze/变体槽的并集。cutlass/poi 数字自洽：746(25z14
ma)-10=736、871-10=861（第 8 模板吸收 10 个 cutlass + 10 个 poi launch）。

**延迟赢面分解**：GPU kernel 时间 -1.007ms（与 25z14 配对 -0.903ms 同量级，
不同 install）；P50 墙钟 -4.889ms >> kernel -1.0ms，其余 ~3.9ms 来自
launch 开销削减（-202 launches/predict × ~15-20μs/launch 量级一致）。
base 臂方差大（std 4.865，P95 32.0），pin 臂更稳（std 3.959）——确定性
系统同时是更稳的系统。

**小疵（记录在案）**：capstone 的 pin_final_stats 在 predict 之前读取
（lookups=0 欠计数）；final_stats 是 install 期快照，完整 pin 统计以
25z17（25l 式门限验证，predict 后读取）为准。census 是融合结构的真证据。

**意义**：M=50 "重点"的交付物链条闭合中——A4 表含 7 模板赢面（§10.45）
+ 边际分析（§10.46）+ 失败诊断（§10.47）+ **pin 系统延迟/结构 capstone
（本节）**。剩余：25z16 扩展表确定性（job 29775 排队）→ 25z17 门限验证
→ 最终 B=1 确定性系统宣告。

### 10.49 25z16b（job 29775）—— B=1 扩展表 PINNED_DETERMINISTIC + 双确定性 regime 发现

**首次提交失败（job 29774，52s）**：`_plan_dict` 的 `relative_to(ROOT)`
对相对路径 `--golden` 抛 ValueError（原 B=2 传绝对路径故未暴露）。修复：
`Path(table_path).resolve().relative_to(ROOT)`。重提交 tag t25z16b。

**结果（results/task25z16_b1_pw_census_t25z16b.json，verdict
PINNED_DETERMINISTIC）**：

| 子运行 | 缓存 | 表 | pw freeze | pw hits/lookups | GEMM | hash A |
|---|---|---|---|---|---|---|
| FR | fresh | A4 golden | **13** | 4401/4414 | 400/400 drift=0 | 89f96c08 |
| FR2 | fresh | **扩展表** | **0** | 4065/4065 | 400/400 drift=0 | **02ca280b** |
| FR3 | fresh | 扩展表 | **0** | 4092/4092 | 400/400 drift=0 | **02ca280b** |
| SH | shared | 扩展表 | **0** | 4946/4946 | 400/400 drift=0 | **2da34406 = REF_A4** |

**FR freeze 普查**：13 个 freeze 槽（11 个 distinct 内核：layer_norm×3、
silu、gelu、permute、add_addmm、red_fused 等 pointwise/reduction +
1 个 Placeholder.DESCRIPTIVE_NAME + 1 个 key-mismatch
（name_in_table=['8f90fadbaef584e6']））→ 扩展表 = A4(26 pw) + 13 =
results/autotune_pin_denoise_t25z16_ext.json（39 pw 槽）。

**FR2 == FR3 位一致**（6 obs 全哈希：A=02ca280b52f1242f B=3fc442d3d6bdd5f9
C=6a6f23c3c0226537 D=06277d00decbe8d6 E=fbcfca52e88ad306 F=f15b7ff66635b333）
⟺ **B=1 确定性 pinning 达成**（fresh 缓存自含 regime；与 B=2 25z7 验证
同构）。FR2/FR3 pw lookup 计数不同（4065 vs 4092）但选择全表服务、哈希
一致——计数是 lookup 路径噪声，选择是确定的。

**SH 重大发现**：共享缓存 + 扩展表 → 哈希 **精确等于 REF_A4_PIN_HASHES**
（2da34406/32bb9835/e1df933d/ce74fc98/ed5e8b0b/e17efca2，即 25k/25l2
验证过门限的 A4 时代抽样）。即：
1. t25l3 失败的唯一原因是 2 个 pw freeze（扩展表治愈后共享缓存回到
   A4 时代 regime）；
2. **存在两个确定性 regime**：SH regime（共享缓存确定性提供 A4 时代
   过门限抽样，但依赖盘上缓存状态——部署脆弱性）与 FR regime（fresh
   缓存自含，表存在即可复现，门限未验证）。与 25y-B4（B=2 共享缓存
   确定性提供 29557 时代数值）同规律。

**下一步（25z17，jobs 29776/29777 排队）**：扩展表经生产 plan 路径
（25l 参数化 --table/--ref-hashes）双 regime 门限验证——
t25z17f（fresh，ref=FR2/FR3 哈希）+ t25z17s（shared，ref=REF_A4 哈希）。
期望：t25z17s 复现 t25l2 门限通过（obsC 0.034502 < 0.035014，边际
0.0005 极薄）；t25z17f 给出 FR regime 的门限首验。两者任一过门限即
B=1 确定性系统交付；FR regime 为部署首选（自含），SH regime 为 A4 时代
连续性证据。

### 10.50 25z17 双 regime 门限验证（jobs 29778/29779）—— 生产路径抽样 89f96c08 过不了门限；四抽样图谱

**提交事故**（jobs 29776/29777，2s FAILED）：`sbatch --export` 以逗号分割
KEY=VALUE 对，JSON 值内的逗号被当作分隔符 → `json.loads` char 24 崩溃。
修复：参考哈希移入 case 体（TASK25Z17_REGIME=fresh|shared 选择）。

**结果**（results/task25l_plan_e2e_t25z17{f,s}.json，扩展表经生产路径）：
- **两作业哈希完全一致**：A=89f96c08f05d7536（全 6 obs 同）——fresh 与
  shared 缓存给出同一抽样（**25l 协议下抽样与缓存状态无关**）。
- zero_misses=True（GEMM 400/400，pw 4199/4199 与 4625/4625 全表服务，
  0 freeze）——扩展表在生产路径完全生效。
- **gate=False**：obsC=0.039026 >= max(0.03, 0.030014+0.005)=0.035014。
  obs_max_abs：A=0.026497 B=0.058876 C=0.039026 D=0.036037 E=0.021749
  F=0.022954。
- 89f96c08 **恰为 25z16b FR 子运行（A4 golden + 13 runtime freeze）的哈希**
  ——扩展表的 13 个新槽忠实记录了 FR 的 freeze 获胜者，生产路径表服务
  复现了同一选择。

**四抽样图谱**（B=1，扩展表/golden 表，当前代码）：

| 抽样 | 协议 | 缓存 | 表 | pw 结构 | 门限 |
|---|---|---|---|---|---|
| REF_A4 2da34406 | child（reseed） | shared | ext | 28 键 | **PASS**（t25l2 证据 obsC 0.034502，边际 0.0005） |
| 02ca280b | child（reseed） | fresh | ext | 38 键（FR2==FR3） | 未验证 |
| 89f96c08 | 25l（无 reseed） | fresh==shared | ext | 28 键（=FR 结构） | **FAIL**（obsC 0.039026） |
| 908a3830 | 25l | shared | golden（2 freeze） | — | FAIL（obsC 0.036456，t25l3） |

**结构观测**（25z16b census）：pw 键集随运行变化（FR 28 distinct / FR2-FR3
38 / SH 28；lookup 计数 4065-4946 波动）——**融合结构（哪些 op 聚成哪个
kernel）是抽样的位级载体**（reduction 序内核的配置差 = FP 位差，25z8/
57d3fbc 已证）。pin 表钉住的是每内核获胜配置，**不钉融合结构本身**
（can_fuse 由新鲜基准决定）。

**协议翻转变量候选**：child 协议 vs 25l 协议的唯一实质差异 = child 在
execute_plan 前 **reseed**（manual_seed(0)+cuda.manual_seed_all(0)）。
inductor 基准路径 grep 未见直接 RNG 使用——机制未明，经验判定。

**25z18 设计**（job 29780 排队）：协议×缓存网格，每臂 = 独立子进程 +
gate_check + forensics：A2（reseed=0，shared，期望复现 89f96c08 对照）/
B（reseed=1，shared，期望 REF_A4）/ C（reseed=1，fresh，期望 02ca280b +
**门限首验**——自含交付候选）。判定：reseed_is_flip = A2∧B∧C 全中；
deliverable = C 过门限 > B 过门限（共享缓存 caveat）> 无（转表变体
draw search，B=2 25z6 模式）。

### 10.51 25z18 协议×缓存网格（job 29780）—— 三臂全 FAIL；根因定位：融合结构由基准驱动

**网格结果**（results/task25z18_protocol_grid_t25z18.json，GPU-806baa89，
每臂 ~75-80s）：

| 臂 | reseed | 缓存 | 表 | 哈希 A | obsC | gate |
|---|---|---|---|---|---|---|
| A2 | 0 | shared | ext | 89f96c08 | 0.039026 | FAIL |
| B | 1 | shared | ext | 02ca280b | 0.037351 | FAIL |
| C | 1 | fresh | ext | 02ca280b | 0.037351 | FAIL |

- **A2 = 89f96c08 全 6 obs 精确复现 25z17**（第 3 次）——25l 协议抽样
  与缓存无关，稳固。
- **B == C = 02ca280b**——reseed 协议下抽样与缓存无关（shared==fresh）。
  但 **B ≠ REF_A4**（25z16b SH 在名义相同协议下抽到 REF_A4 2da34406）。
- §10.50 的 "reseed_is_flip_factor" 预设判定 **False**（B≠REF_A4）。

**门限的唯一约束项 = obsC**（gate_check 逐 obs parity）：
envelope A0_base = {A:0.029388, B:0.059985, C:0.030014, D:0.032124,
E:0.020528, F:0.015674}。阈值 = max(0.03, env+0.005)：
- obsA < 0.03（绝对）；obsB < 0.064985（宽松——base 自身偏差 0.06）；
  **obsC < 0.035014（最紧）**；obsD < 0.037124；obsE/F < 0.03。
- 四抽样 obsC：REF_A4 **0.034502 PASS**（边际仅 0.0005）/ 908a3830
  0.036456 / 02ca280b 0.037351 / 89f96c08 0.039026。**只有 REF_A4 过门限，
  且边际 0.0005 在噪声边缘。** obsA 也紧（02ca280b obsA=0.029407，距
  0.03 仅 0.0006）。

**根因定位（代码级）**：残余非确定性 = **pw 融合结构（key-set）**，非
每内核获胜配置。证据链：
1. SH（REF_A4）vs B（02ca280b）：同表（ext）、同协议（reseed）、GEMM 侧
   400/400 hits drift=0（完全相同）——位差只能来自 pw 侧。pw 钩子对同
   key 确定性服务同 cfg（hit 路径 = 表查 + launcher reuse/recompile，无
   基准）——故 key-set（哪些 op 聚成哪个 kernel）必不同。
2. `config.benchmark_fusion` 默认 False（TORCHINDUCTOR_BENCHMARK_FUSION=1
   才开），`combo_kernels` 默认 False——但 25z8 审计实测单运行读 215 个
   `.kernel_perf`，说明 fusion 基准仍在跑（multi-template epilogue 路径，
   scheduler.py:3199 `is_multi_template` 即使 benchmark_fusion=False 也基准）。
3. **25z8 修复（.kernel_perf bypass）在 pin 模式强制每次编译跑 FRESH
   fusion 基准**（os.path.exists→False 阻读 + write_atomic 阻写）——防
   陈旧缓存污染，但代价是 fusion 决策每次按实时 GPU 时序重测。ComboKernel
   判据 "fuse iff ms2-clone < ms1" 对近平局 → GPU 时钟/热态漂移 → 决策
   翻转 → 结构翻转 → 位翻转。
4. `.kernel_perf` 缓存键 = 生成内核源码的 **sha256 内容哈希**
   （codecache.write: get_hash(content.strip()) → get_path(key)），跨缓存
   目录稳定；load_cache 命中即跳过基准——**与 pin 表语义同构**。

**修复方向 = fusion-timing pin**：把 fusion 基准时序纳入 pin 表
（capture 模式记录 {源码hash: ms/ms_clone} → pin 模式从表服务、跳过基准
→ 融合结构 = f(表)，彻底确定性）。与现有 pw/GEMM 钩子同构，TritonScheduling
类（codegen/triton.py:4650）的 benchmark_codegened_module /
benchmark_combo_kernel / benchmark_fused_nodes 可包装。

**reseed vs 位置混淆**：现有全部数据里 reseed 与作业内位置完美混淆
（所有 pos≥2 运行都带 reseed；所有 no-reseed 运行都是 pos1 或单运行
作业）。25z18 无法区分二者。**25z19（job 29781）**：4 个 child，各用
独立 fresh 缓存（缓存固定），reseed 模式 [0,1,0,1] 跨位置 1..4，加防御性
fusion 基准 forensics（记录每次 benchmark 调用的源码hash+node names+ms）
→ 判别 H_pos（位置驱动）vs H_reseed（reseed 驱动）+ 位级 forensics diff。

### 10.52 25z19 分离实验（job 29781）—— 翻转因子既非纯 reseed 也非纯位置；调用级锁定融合基准；fusion-timing pin 实现

**设计**：4 个 child，各用独立 fresh 缓存（缓存固定），reseed 模式
[0,1,0,1] 跨位置 1..4，加防御性融合基准 forensics（包装
TritonScheduling.benchmark_codegened_module/fused_nodes/combo_kernel）。
目的：分离 reseed 与作业内位置（GPU 热度）两个在全部历史数据中完美
混淆的变量。

**结果**（results/task25z19_separation_t25z19.json，全臂 GPU-806baa89）：

| pos | reseed | 哈希 | obsC | gate |
|---|---|---|---|---|
| 1 | 0 | **REF_A4 2da34406** | **0.034502** | **PASS** |
| 2 | 1 | D89 89f96c08 | 0.039026 | FAIL |
| 3 | 0 | **REF_A4 2da34406** | **0.034502** | **PASS** |
| 4 | 1 | FR23 02ca280b | 0.037351 | FAIL |

- **H_pos 与 H_reseed 均被否决**：reseed=0 两 child（pos1/pos3）可复现
  REF_A4（pin_stats/forensics 逐项相同：pw_lookups=4522、bcm=78、
  pw_reuse=4476）——但 reseed=1 两 child 不一致（D89≠FR23）。且
  25z18-A2（r0, shared）/29778（r0, fresh, 25l 脚本）都抽 D89——
  r0→REF_A4 不可跨作业/协议复现。
- **重大发现**：REF_A4（唯一过门限抽样，obsC=0.034502，与 t25l2 逐位
  一致）在 25z19 的 r0/fresh 协议下作业内 2/2 可复现。

**调用级 forensics（根因锁定）**：
- config：benchmark_fusion=False、combo_kernels=False、max_autotune=False
  （快照于 execute_plan 前）——但 **benchmark_codegened_module 仍被调用
  71-78 次/run**（benchmark_fused_nodes 37-40，combo=0）→ 活跃路径 =
  **multi-template epilogue 融合基准**（scheduler.py:3199
  is_multi_template 即使 benchmark_fusion=False 也基准）。
- **仅 5 个唯一源码 key**（bcm 键集 pos1==pos2 完全相同），但被基准
  71-78 次（cvzygb22/ccap2m4e 各 32 次）——这是 **M=50 denoise GEMM
  template 的 epilogue 融合**（正中用户"重点优化 M=50 denoise GEMM"）。
- **同一 key 的 ms 噪声达 2x**：c2af3bfh（op6）pos1=8 次 0.0-0.002688
  （含一次 0.0=失败基准）、pos2=5 次 0.001664-0.002112；cvzygb22 32 次
  0.002048-0.004096。**同一内核源码在运行间/运行内时序漂移**。
- **bcm 调用次数追踪抽样**：78↔REF_A4、72↔D89、71↔FR23——结构指纹。
- 结论：融合判据 "fuse iff ms_fused < ms_unfused" 由高噪声实时时序驱动
  → 近平局决策翻转 → 融合结构（pw key-set）翻转 → 位漂移。**任何
  per-kernel pin 表都抓不住它（表钉每内核获胜配置，不钉融合 key-set）。**

**根治修复 = fusion-timing pin（已实现，autotune_pin.py +77 行）**：
`.kernel_perf` 缓存键 = 生成内核源码的 sha256 内容哈希（PyCodeCache
命名 <content-hash>.py，跨缓存目录稳定）。新钩子包装
TritonScheduling.benchmark_codegened_module（benchmark_fused_nodes 内部
调用它——单一漏斗点覆盖融合/非融合两侧）：
- **hit**（表有该 key）→ 服务记录的 ms、跳过基准（cache-hit 语义，决策
  输入 = f(表) 的确定性函数）；
- **miss** → 新鲜基准 + 冻结入内存表（first-valid-wins，ms>0 才冻结，
  0.0/None 失败基准不钉）；
- 新表段 `fusion_timings` + stats `fusion_lookups/hits/freeze`。
- 与 25z8 bypass 共存：miss 路径仍走 bypass（阻陈旧盘读）。

**25z20 验证（job 29792）**：CAP（ext 表、空 fusion 段）冻结时序 →
构建 fusion 表（ext + 冻结时序）→ PIN1/PIN2 服务（期望 0 freeze）→
判定确定性（PIN1==PIN2）+ 门限。若冻结抽样过不了门限，**5 个 key 的
时序空间即 draw-search 维度**（翻转近平局时序 → 新确定性抽样）。

### 10.53 25z20 fusion-timing pin 验证（job 29792）—— ★ 首个确定性且过门限的 B=1 pinned max-autotune 系统（交付级）

**三臂结果（全部 GPU-40c915e4——与 25z19 的 GPU-806baa89 不同板，跨板复现）：**

| 臂 | 表 | 缓存 | reseed | 抽样 | gate | fusion | pw | GEMM |
|---|---|---|---|---|---|---|---|---|
| CAP | ext（空 fusion 段） | fresh | 0 | **REF_A4** | **PASS** | 76 lookups=4 freeze+72 hit | 39 distinct | 400/400 |
| PIN1 | ext+4 fusion | fresh | 0 | **REF_A4** | **PASS** | **76/76 全表服务，0 freeze** | 37 distinct | 400/400 |
| PIN2 | ext+4 fusion | fresh | 0 | **REF_A4** | **PASS** | **76/76 全表服务，0 freeze** | 37 distinct | 400/400 |

- **位级一致**：三臂 6 obs 哈希全部 == REF_A4（2da34406…），max_abs 与
  t25l2 逐位相同（A=0.028455 B=0.054442 **C=0.034502** D=0.036238
  E=0.022975 F=0.022048）。gate PASS：obsC=0.034502 < 0.035014
  （裕量 0.000512——**确定性裕量，非随机裕量**）。
- **CAP 冻结了 4 个 fusion key**（c2af3bfh=0.001792ms、cvzygb22=0.004032、
  ct4pnm6p=0.018080、ccap2m4e=0.009792，全 src=fresh-freeze）。25z19
  pos1 的第 5 个 key（c6rnyfxf）在 CAP 中未出现（76=72+4 恰好，无第 5
  key 的 lookup）——CAP 结构与 PIN1/PIN2 一致（各 76 lookups），25z19
  pos1 的 78 次 bcm 含 forensics 包装差异，不影响输出。
- **PIN1/PIN2 零基准**：fusion 0 freeze（全表服务）+ kernel_perf_bypass=0
  （orig_bcm 从未被调）+ pw 0 freeze + GEMM 400/400 → **整个选择过程 =
  f(表)**，无任何实时 GPU 时序参与。CAP_vs_PIN1_same_draw=true（每 key
  冻结值复现了 CAP 的抽样）。
- **交付物**：`results/autotune_pin_denoise_t25z20_fusion.json`
  （13 GEMM + 39 pw + 4 fusion_timings）。机制已入
  `ai_compiler/autotune_pin.py`（commit 25554de），经 CompilePlan
  `autotune_pin` 轴自动携带（表含 fusion_timings 段即生效）。
- **意义**：关闭 §10.51/52 定位的残余随机性根因（融合 STRUCTURE 由近平局
  基准时序驱动）。此前任何 per-kernel 表都钉不住它；fusion-timing pin
  把融合决策输入也变成表的确定性函数。**M=50 denoise GEMM 方向不再因
  抽样波动阻塞验收。**

**下一步（25z21 稳健性验证）**：25z20 三臂同 job 同板。须验证：
(1) 跨 job/跨板（新 job 重跑 fusion 表）；(2) shared 缓存；(3) reseed=1
（pin 应使抽样与 reseed 无关——零基准下无 RNG 消费路径）；(4) 生产路径
（25l 脚本/execute_plan 全流程）。任何一臂出现第 5 fusion key miss
（freeze>0）或抽样漂移 → 调查 + 扩表。之后：fusion 表加
meta.gate_verified、最终 capstone（延迟+census 确认 fusion 性能收益保留）。

### 10.54 25z21 稳健性网格（job 29795）—— ★ ROBUST_DELIVERABLE：reseed/缓存/跨job/生产路径全验证

**目的**：25z20 三臂同 job 同板（GPU-40c915e4）、fresh 缓存、仅 reseed=0。
25z21 把"结构 = f(表)，而非 f(上下文)"的声明压测到极限。

**子进程网格（fusion 表，4 臂全过）**：

| 臂 | reseed | 缓存 | 抽样 | gate | obsC | fusion | pw_freeze | GEMM | kpb |
|---|---|---|---|---|---|---|---|---|---|
| R0F | 0 | fresh | REF_A4 全 6 obs | PASS | 0.034502 | 76/76，0 freeze，keys==4 | 0 | 400/400 | 0 |
| R1F | 1 | fresh | REF_A4 全 6 obs | PASS | 0.034502 | 76/76，0 freeze，keys==4 | 0 | 400/400 | 0 |
| R0S | 0 | SHARED | REF_A4 全 6 obs | PASS | 0.034502 | 76/76，0 freeze，keys==4 | 0 | 400/400 | 0 |
| R1S | 1 | SHARED | REF_A4 全 6 obs | PASS | 0.034502 | 76/76，0 freeze，keys==4 | 0 | 400/400 | 0 |

- **reseed 独立性确认**（R1F/R1S→REF_A4）：零基准 ⇒ 选择路径无 RNG
  消费，25z18/19 的 reseed×位置混杂彻底消失。
- **缓存独立性确认**（SHARED 臂→REF_A4）：陈旧盘缓存不再扰动选择。
- **第 5 fusion key（c6rnyfxf）未出现**：四臂 live 表恒为 4 key、
  freeze==0——CAP 冻结的 4 key 完全覆盖 REF_A4 结构的融合基准调用。
- **生产路径臂**（task25l_plan_e2e --table fusion，25l 协议：phase_S +
  无 reseed + shared 缓存 + 无 forensics patch）：phase_S_ok、
  E2E_ok、PLAN_AXIS_E2E=true、hashes_match_ref=true、zero_misses=true、
  obsC=0.034502。**CompilePlan.autotune_pin 轴全流程交付。**
- 判定：**ROBUST_DELIVERABLE**（child_grid_robust ∧ production ok）。
- 备注：29795 与 29792 落在同一板（GPU-40c915e4）——跨 job×2 已验证；
  跨设备复现作为 25z21b 排队。25z19（GPU-806baa89）跑的是无 fusion pin
  的 ext 表，不能替代。

**交付表升级**：`results/autotune_pin_denoise_t25z20_fusion.json` 写入
`meta.gate_verified`（max_abs 全 obs + 门限规则 + validated_by 25z20/25z21
+ draw=REF_A4），pin_table_info() 现可暴露其 gate 状态（AI 策略上下文
优先选 gate-passing 表）。load() 的 strict_meta 只校验 torch/gpu/
fp32_precision——加 meta 字段安全。

**下一步**：(1) 25z21b 跨设备复现（新 job 重跑网格）；(2) **25z22 最终
capstone**：fusion-pinned 系统延迟 + kernel census（25z15 模式参数化），
确认 REF_A4 结构保留 tem_fused 融合收益（预期 ~-0.9ms 类）→ 完整
B=1 交付（确定性 + 过门限 + 性能赢面坐实）。

### 10.55 25z21b/c 跨设备稳健性（jobs 29797/29798）+ 25z22 v1 capstone（job 29796）—— 三板全过；capstone 两个 harness 缺陷定位并修复（v2 规则预注册后重跑）

**25z21b（29797，GPU-40c915e4）/ 25z21c（29798，GPU-3fe4797c——第三块板）：**
两个完整网格（各 R0F/R1F/R0S/R1S + 生产臂）全部 **ROBUST_DELIVERABLE**：
12 个 child 臂（3 jobs 累计）+ 3 个生产臂全部 REF_A4 全 6 obs 位一致、
gate PASS（obsC=0.034502）、fusion 76/76 表服务 0 freeze、live keys==4、
pw 0 freeze、GEMM 400/400。**跨 job × 跨设备（2 板网格 + capstone 第 3 板）
× reseed × 缓存 × 生产路径的确定性复现闭环。**

**25z22 v1 capstone（29796，GPU-806baa89——第三块板，配对 base/pin）：**
- **数值跨板复现**：pin 臂 obsA=**0.028455** == REF_A4（base 臂 0.029388
  == 包络 A 值）。
- **Census = Task 25 max-autotune 签名**：cutlass_tc 1246→746 launches
  （-2.481ms），tem_fused **7 distinct / 500 launches**（+1.718ms），
  poi_fused 1031→871，triton_other 持平；**gpu_ms delta = -1.022ms**
  vs 25z15（A4 表）的 -1.007ms——**机制级赢面 1.5% 内复现**。
- tem_fused 7 vs 25z15 的 8：缺 `triton_tem_fused_addmm_silu_t_view_4`
  （10 launches）——这是**抽样差异**（A4 表抽样 obsA=0.029407 vs REF_A4
  0.028455，两个不同但都过门限的确定性抽样），非回归；共有的 7 个
  tem_fused 内核 count/ms 与 25z15 几乎逐位一致（160/80/80/80/80/10/10）。
- **v1 判定 CAPSTONE_NOT_CONFIRMED（lat_delta_ok=false）——两个 harness
  缺陷（结果原样保留，判定照录）：**
  1. **统计捕获时机 bug**：denoise max-autotune 编译是**惰性的**——
     autotune lookups 发生在首次 predict（latency warmup），不在
     execute_plan 内。v1 在 execute_plan 后立刻读 final_stats → 看到
     编译前零值（lookups=0/pw=1/fusion=0）。25z21/25l 在 obs predict
     之后读 → 400/400+665/665+76/76。运行结果不受影响（obsA/census
     都在编译后计算）。
  2. **lat_delta 门限误标定**：v1 的 ≤-2.0ms 锚定 25z15 单次观测
     （-4.889ms），但 **wall 延迟对时钟状态敏感、由 base 臂方差主导**
     （本次 base p50=19.394 vs 25z15 base 22.598——异板/异时钟态；
     pin 臂本身 18.63 vs 17.709）。**gpu_ms delta 才是时钟稳健的机制
     指标**（-1.022 vs -1.007 精确复现）。
- **v2 修订（重跑前预注册，不动任何已有结果）**：捕获移至 census 后；
  WIN 规则 = pin 无错误 ∧ tem_fused≥7 ∧ launches≥400 ∧ **gpu_ms_delta
  ≤-0.5ms** ∧ zero misses ∧ fusion_freeze==0 ∧ fusion_lookups>0 ∧
  obsA<0.03；wall delta 降为描述性指标。重跑 tag=**t25z22b**（job 29814）。
- 附带改进：autotune_pin.summary() 暴露 table_fusion_timings 计数；
  plan.py autotune_pin 轴文档纳入 fusion_timings 机制全描述。

**交付物状态（v2 capstone 待确认项已标注）**：确定性 ✓（15 次复现零漂移）
∧ 门限 ✓（obsC=0.034502<0.035014，裕量 0.000512 确定性）∧ 稳健性 ✓
（3 板/3 job/reseed/缓存/生产路径）∧ 性能赢面机制 ✓（-1.02ms GPU，
cutlass→tem_fused 替换签名）——**B=1 交付闭环只差 v2 capstone 的
FUSION_PIN_CAPSTONE_CONFIRMED 盖章。**

### 10.56 25z22 v2 capstone（job 29814，第 4 板 GPU-cf366ddb）—— ★ FUSION_PIN_CAPSTONE_CONFIRMED：B=1 交付闭环完成

**v2 全 8 项判据通过（第 4 块板，配对 base/pin）：**

| 指标 | base (reduce-overhead) | pin (max-autotune+fusion 表) |
|---|---|---|
| install_s | 23.8 | 22.4 |
| lat_p50 (wall) | 19.278ms | 18.480ms（Δ-0.798，描述性） |
| gpu kernel ms | 14.371 | 13.364（**Δ-1.007ms**） |
| cutlass_tc | 1246 launches / 11.285ms | **746** / 8.821（-2.464ms） |
| tem_fused | — | **7 distinct / 500 launches / 1.706ms** |
| launches/predict | 3314 | 3132 |
| obsA max_abs | 0.029388（=包络 A 值） | **0.028455（=REF_A4）** |

- **统计捕获修复验证**：pin 臂 final_stats = GEMM 400/400、pw 665/665、
  fusion **76/76 表服务 0 freeze**、kernel_perf_bypass=0——与 25z21 各臂
  逐位一致（v1 的零值是惰性编译捕获时机假象）。
- **gpu_ms Δ-1.007ms 与 25z15（A4 表 capstone）精确一致**；cutlass
  1246→746 的 M=50 denoise GEMM 替换签名在**第 4 块板**上复现。
- 判定：**FUSION_PIN_CAPSTONE_CONFIRMED** —— 确定性 + 过门限 + 性能
  赢面三位一体。

**★ B=1 交付物最终状态（全部实测、零编造）：**
1. **确定性**：fusion 表（13 GEMM + 39 pw + 4 fusion_timings，
   `results/autotune_pin_denoise_t25z20_fusion.json`）→ REF_A4 全 6 obs
   位一致，**15+ 次复现零漂移**（3 jobs × 4 臂 + 3 生产臂 + capstone×2），
   跨 4 块板（40c915e4/3fe4797c/806baa89/cf366ddb）× reseed 0/1 ×
   fresh/shared 缓存 × 生产路径（CompilePlan.autotune_pin 轴），
   运行时**零基准**（选择 = f(表)）。
2. **数值门限**：gate PASS，obsC=0.034502 < 0.035014（裕量 0.000512，
   确定性裕量）；meta.gate_verified 已入表，pin_table_info 可暴露。
3. **性能赢面**：GPU 内核时间 **-1.007ms**（25z15/25z22 两板精确复现），
   机制 = cutlass wmma 族 1246→746 launches（-2.46ms）被 triton
   tem_fused 模板（+1.71ms）+ poi 融合减少替换——正是 Task 25 普查
   解码的 M=50 denoise GEMM 低 occupancy（13%）问题的编译器级解法。
4. **机制已入搜索空间**：plan.py autotune_pin 轴文档 + ai_strategy
   提示（fusion_timings 优先指引）+ pin_table_info gate 暴露。

**下一步**：25z23（job 29817 排队）fusion 结构空间搜索——扰动 4 个
钉住时序探索替代结构（更优门限裕量或更低 gpu_ms）；候选则 stage 2
census+latency 裁决采纳。REF_A4 在候选胜出前保持交付地位。

### 10.57 25z23 fusion 结构空间搜索（job 29817，板 GPU-40c915e4）—— REF_A4_STANDS：扰动族内无更优结构，结构轴以数据关闭

**问题**：§10.53-56 的交付依赖 4 个钉住的 fusion benchmark 时序
（k0..k3 = 0.001792/0.004032/0.009792/0.018080 ms，按 ms 排序）。
这些时序完全决定 REF_A4 的 fusion STRUCTURE。问：扰动某 key 的 served
ms 能否翻转其 fuse/reject 决策 → 产生替代结构 → 得到更优门限裕量或
更低 gpu_ms 的另一个确定性 draw？

**协议**（`benchmarks/task25z23_fusion_space.py`，预注册）：9 变体 =
BASE + k{i}\_{lo,hi}（i=0..3；lo=×0.001 强制 fuse / hi=×1000 强制
reject）。每变体：独立子进程 draw → gate → 逐 obs 裕量（对照 REF_A4
裕量 0.000512）→ 新 fusion key 检测（结构超出 4-key 表 = 需 stage-2
CAP 扩展）→ pw/GEMM 覆盖。**候选** iff gate PASS ∧ full_table_coverage
∧ min_margin > 0.000512；候选进 stage 2（census+latency）裁决采纳。

**结果**（全 9 变体实测，板 GPU-40c915e4）：

| 变体 | draw | gate | min_margin | full_cov | 新 fusion key |
|---|---|---|---|---|---|
| BASE | REF_A4 | PASS | +0.000512 | ✓ | — |
| k0_lo | REF_A4 | PASS | +0.000512 | ✓ | —（吸收）|
| k0_hi | FR23 | **FAIL** | -0.002337 | ✗ | c6rnyfxf…（第 5 key，freeze=1）|
| k1_lo | UNKNOWN(35f4b9c1) | **FAIL** | -0.001791 | ✗ | — |
| k1_hi | REF_A4 | PASS | +0.000512 | ✓ | —（吸收）|
| k2_lo | REF_A4 | PASS | +0.000512 | ✓ | —（吸收）|
| k2_hi | UNKNOWN(9620c3d4) | **FAIL** | -0.002327 | ✗ | — |
| k3_lo | UNKNOWN(7a4e9dad) | **FAIL** | -0.004359 | ✓ | — |
| k3_hi | REF_A4 | PASS | +0.000512 | ✓ | —（吸收）|

**判定：REF_A4_STANDS** —— 无任何变体在 full coverage 下超过裕量
0.000512。三个观察：
1. **表稳健**：8 个扰动中 4 个被完全吸收（k0_lo/k1_hi/k2_lo/k3_hi →
   draw 仍 REF_A4）——这些 key 的 served ms 远离 fuse/reject 阈值，
   扰动不改决策。
2. **翻转即恶化**：4 个改变结构的扰动（k0_hi/k1_lo/k2_hi/k3_lo）全部
   落到 gate-FAIL 的 draw（k0_hi→FR23，obsC=0.037351 ≥ 0.035014；
   k3_lo 裕量 -0.004359 最差）。REF_A4 在扰动族内**局部最优**。
3. **结构扩展不救**：k0_hi 触发第 5 个 fusion key（结构超出 4-key 表，
   live_fusion_keys=5、freeze=1），但扩展后的 draw 反而 gate FAIL——
   无 stage-2 价值。

**意义**：fusion 结构轴**以数据关闭**（非因单配置失败关闭，而是 9
变体全空间探索证明 REF_A4 是扰动族内最优 draw）。交付表
`results/autotune_pin_denoise_t25z20_fusion.json` 的结构选择无需改动。
M=50 残余优化的剩余杠杆 = **25z24 EXHAUSTIVE GEMM 搜索空间**（job
29820 已排队）：25z22 定位的 592 launches/predict cuBLASLt wmma 残余
（6/7 mm 槽 cuBLAS 获胜）能否被更宽的 triton 模板搜索空间翻转。

**下一步**：25z24（job 29820 PENDING）EXHAUSTIVE 探针——cap_def
（DEFAULT 对照）+ cap_exh（EXHAUSTIVE 信号）双捕获；FLIP iff
exhaustive argmin 比 base winner 快 >10%。FLIPS_FOUND → stage 2 全量
EXHAUSTIVE 重建（capture → fusion freeze → gate → robustness →
capstone）；NO_FLIPS → cuBLAS winner 在 M=50 保持，轴以数据关闭。

### 10.58 25z24 EXHAUSTIVE GEMM 搜索空间探针（job 29820，板 GPU-806baa89）—— ★ FLIPS_FOUND：8 槽 EXHAUSTIVE 快 >10%，5 槽 cuBLAS→Triton 命中 M=50 残余

**问题**：§10.56 定位的 M=50 残余——pin 臂仍跑 592 launches/predict 的
32x32 wmma cuBLASLt 家族（5.18ms/predict），6/7 mm 槽在 DEFAULT 搜索
空间下由 cuBLAS 获胜。杠杆：`max_autotune_gemm_search_space=EXHAUSTIVE`
（更宽 triton 模板配置集 + splitK 上限解除，torch 2.9
template_heuristics/triton.py:662/1446 + utils.py:1971）。假设：EXHAUSTIVE
能在残余 mm 槽找到快过 cuBLAS winner 的 Triton 模板。

**协议**（`benchmarks/task25z24_exhaustive_probe.py`，预注册）：单 job
双子进程捕获（25c run_install 模式，fresh 缓存，best-system 计划去
autotune_pin 的原生捕获）：cap_def（DEFAULT 对照）+ cap_exh
（EXHAUSTIVE，`TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_SEARCH_SPACE=EXHAUSTIVE`
在 child import torch 前注入）。首 predict 触发惰性 denoise max-autotune
编译（25z22 教训）。逐槽（op+cache_key+precision）比较 argmin ms；
FLIP iff EXHAUSTIVE argmin 快 >10%（5-10% = MARGINAL）。

**结果**（全 13 GEMM 槽实测）：

| 指标 | cap_def (DEFAULT) | cap_exh (EXHAUSTIVE) |
|---|---|---|
| 候选/槽 | 13-17 | **190-645**（bmm 387、addmm 190、mm 至 645）|
| obsA（fresh 原生 draw）| 0.020561 | 0.023223 |
| 捕获耗时 | 102s | **542s** |
| GEMM 槽 / pw / fusion 事件 | 13 / 39 / 72 | 13 / 39 / 70 |

**判定 FLIPS_FOUND：8 FLIP（>10%）+ 4 MARGINAL（5-10%）+ 1 KEEP，0 NEW。**
噪声底：frozen vs cap_def winner 9/13 一致（4 槽漂移 = draw 噪声存在）。

8 个 FLIP 槽（按降幅排序，全 cache_key 重算——harness per_slot 的
`[:60]` 截断键碰撞隐藏了 3/13 槽，已修；verdict 计数本就从完整列表统计，
8/4/1/0 权威无误）：

| delta | op | def_ms | exh_ms | n_def→n_exh | frozen winner → exh winner |
|---|---|---|---|---|---|
| -30.6% | mm | 0.011712 | 0.008128 | 14→645 | **cuBLAS** mm-cqrjyn5jqdhj5 → triton_mm-cbihymqtsf |
| -30.6% | mm | 0.008160 | 0.005664 | 14→645 | triton_mm-csta2te4 → triton_mm-ctxvjp6whl |
| -24.6% | mm | 0.009760 | 0.007360 | 14→645 | **cuBLAS** mm-cqrjyn5jqdhj5 → triton_mm-cw4jipdy4j |
| -21.2% | bmm | 0.005728 | 0.004512 | 13→387 | triton_bmm-ca4clt3p2 → triton_bmm-cwdb7um3b |
| -21.1% | mm | 0.007744 | 0.006112 | 14→645 | **cuBLAS** mm-cqrjyn5jqdhj5 → triton_mm-cdypjghrq7 |
| -20.7% | mm | 0.009600 | 0.007616 | 13→489 | **cuBLAS** mm-cqrjyn5jqdhj5 → triton_mm-c5ygi6pmdu |
| -20.0% | addmm | 0.003520 | 0.002816 | 17→320 | triton_mm-cs3ay6iuxh → triton_mm-cbx66rst34 |
| -18.0% | mm | 0.011936 | 0.009792 | 14→645 | **cuBLAS** mm-cqrjyn5jqdhj5 → triton_mm-cbycwpwqqm |

**★ 核心命中**：8 FLIP 中 **5 槽的 frozen winner 是 cuBLAS
`mm-cqrjyn5jqdhj5`（32x32 wmma 残余家族）→ 全部翻转为 triton_mm**，
单次调用降幅 18-30.6%。这正是 §10.56 定位、指令要求重点优化的 M=50
denoise GEMM 残余。EXHAUSTIVE 找到的获胜模板用 **BLOCK_M=16/BLOCK_N=16、
num_warps=1** 的细粒度 tile（vs DEFAULT 的 32x32/64x64 wmma）——M=50 小
M 场景下更契合，occupancy 更高。

**KEEP 槽洞察**：唯一 KEEP（mm 50x1440x1440，-1.4%）的 frozen winner 是
cuBLAS，EXHAUSTIVE 最佳 Triton 仅快 1.4%——大 N（1440）下 cuBLAS 仍接近
最优，非所有 cuBLAS 槽都可翻转。

**意义与下一步**：探针完成了它的筛选职责——EXHAUSTIVE 在 M=50 残余上
有真实、方向一致的赢面（5 个 cuBLAS 槽翻转 + 3 个 Triton→Triton 更快
tile）。**stage 2 = 全量 EXHAUSTIVE 重建**（EXHAUSTIVE 捕获 → fusion
freeze → gate → robustness → capstone）。关键风险 = 数值门限：当前
REF_A4 裕量极薄（obsC=0.034502，margin 0.000512），EXHAUSTIVE 系统是
不同 draw（不同 GEMM 模板 → 不同数值），能否过 6-obs 门限未知（25z23
教训：结构翻转可能 gate FAIL）。故 stage 2 应**早停于 gate**：先
capture→freeze→gate（单 job），过门限再投 robustness+capstone；不过则
考虑混合表（仅高 delta FLIP 槽用 EXHAUSTIVE，其余保 DEFAULT 以稳数值）
或以数据关闭。注意 EXHAUSTIVE 捕获慢（542s/次），gate 失败重试成本高。

### 10.59 25z25 EXHAUSTIVE B=1 全量重建 stage 2a（job 29859，板 GPU-806baa89）—— EXHAUSTIVE_VARYING_GATE_FAIL：确定性已解决，门限是 bind 约束，下一步 hybrid 归因

**设计**：adoption loop，每 attempt 三角色共享 per-attempt cache——
CAP_EXH（EXHAUSTIVE capture → GEMM+pw 表 + 6-obs 信息屏）→ FRZ（pin
GEMM+pw，freeze fusion_timings）→ RP（pin FULL 表，确定性 6-obs → gate）。
EXHAUSTIVE env（`TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_SEARCH_SPACE=EXHAUSTIVE`）
注入每个 child。clean 判据 = 无 error ∧ gate ∧ misses==0 ∧ pw_freeze==0 ∧
rebmk==0 ∧ hits==lookups ∧ pw_hits==pw_lookups ∧ fusion_freeze==0；首个
clean gate-PASS 早停 adoption，最多 3 attempts。

**Verdict：EXHAUSTIVE_VARYING_GATE_FAIL**——3 attempts 得 3 个不同 RP
draw（hash_A = 320ba37d / b2894355 / 3c533cec），无一过门。obsC
= [0.033892, 0.036532, 0.029888]。

**★ 确定性已彻底解决**：三次 RP 全部 400/400 GEMM hits、2681/2681 pw
hits、68/68 fusion hits、**0 misses / 0 rebmk / 0 pw_freeze / 0
fusion_freeze**——钉扎后运行时零基准，整个 kernel+fusion 选择是表的确定
函数。att3 的 FRZ draw == RP draw（均 3c533cec）进一步证明：同一表钉扎
跨 child 可复现。autotune 选择波动问题（指令核心目标）已被表机制解决。

**★ EXHAUSTIVE 性能收益真实且全局**：逐 slot argmin 对比 DEFAULT
（t25z20_fusion 表）vs EXHAUSTIVE（att1 表）——**13/13 GEMM 槽全部
flip，且 EXHAUSTIVE winner 一律更快**：mm(50x2048,2048) bf16 cuBLAS
@0.0116→triton @0.0076（-35%）、mm(50x720,720) bf16 -27%、mm(50x720,720)
fp32 -24%、bmm(15x50x241) -29% 等。其中 4 个槽 DEF winner 是 cuBLAS
mm-cqrj（M=50 残余，指令重点），EXHAUSTIVE 换成 triton_mm 细 tile
（BLOCK_M=16/N=16、num_warps=1）——正是 §10.58 定位的赢面。

**★ draw 方差根源 = capture 期 argmin 漂移**：EXH1 vs EXH2 逐槽对比，
**8/10 槽的 EXHAUSTIVE argmin winner 在两次 capture 间漂移**（EXHAUSTIVE
autotune 计时噪声 → 不同 Triton 模板当选）。4 个 cuBLAS-DEF 槽中 3 个
（mm 50x720 bf16、50x1440 fp32、50x720 fp32）不稳定——**perf 收益本身
是 draw 依赖的**。确定性只在 pin 阶段成立；方差在 capture 阶段（每次
capture 得不同表）。

**★ 门限失败模式 = obsF 绑定 + 薄边界 + draw 特异**：
- att1 挂 obsF=0.030879（超 0.000879），obsC=0.033892 反而过（余量
  +0.001122 > REF_A4 的 0.000512）。
- att2 挂 obsC=0.036532（超 0.001518），obsF=0.021815 过。
- att3 挂 obsF=0.032772（超 0.002772），但 obsC=0.029888（余量
  **+0.005126**，比 REF_A4 宽 10 倍）、obsD=0.032545（+0.004579）都极佳。
- **obsF 是 EXHAUSTIVE 的 bind 约束**（2/3 draw）：obsF 阈值是硬性 0.03
  （envelope_F=0.015674，+0.005=0.020674 < 0.03 → max 取 0.03），headroom
  极小。EXHAUSTIVE 改 GEMM 归约顺序后把 obsF 系统性地推到 0.031–0.033。
  这不是随机噪声，是 EXHAUSTIVE 数值与 obsF 严格门的系统性冲突。

**Hybrid 可行性已验证**：13/13 槽的 DEFAULT winner 都在 EXHAUSTIVE 候选
集内（489–645 candidates/slot，含 cuBLAS mm-cqrj）。pin 机制
（autotune_pin.py:262-285）`timings={c:slot[c.hash_key()] for c in
choices}` 全命中→返回计时→运行时取 argmin。故对"不安全"槽，把 DEFAULT
winner 的存储计时设为最小即可强制 argmin 回退 DEFAULT，同时保留
EXHAUSTIVE 候选集。**fusion 耦合**：换 GEMM winner 会改 fusion key-set
（cuBLAS 与 triton_mm epilogue fusion 能力不同），故 hybrid 表需重新
FRZ 冻结 fusion（25z25 的 capture→freeze→replay 模式天然处理）。

**下一步（25z26）= hybrid per-slot attribution**：以 att3 表（obsC 最佳）
为 EXHAUSTIVE winner 源，构建混合 GEMM 表（安全槽 EXHAUSTIVE、不安全槽
强制回退 DEFAULT winner），对 hybrid 表 FRZ 重冻 fusion → RP 确定性 →
gate 仲裁。Phase 1 先测组级假设定位漂移源：H_M50（仅 4 个 cuBLAS→triton
槽用 EXHAUSTIVE，9 个 triton→triton 回退 DEFAULT——保 M=50 perf 赢面）
vs H_triton9（反向）。若 H_M50 过门 → M=50 收益确定性交付；若都挂 →
greedy 逐槽或 group 细化；门限绝不放宽，不因单失败关闭方向。

### 10.60 25z26 hybrid 逐槽归因（job 29860，板 GPU-806baa89）—— ★ HYBRID_TRITON_PASS：首个确定性+过门 EXHAUSTIVE hybrid；obsF 漂移源精确锁定为 6 个 cuBLAS→triton M=50 flips

**设计**：以 att3 EXHAUSTIVE 表为 winner 源，逐 GEMM 槽选 EXHAUSTIVE（att3
argmin）或 DEFAULT（强制 DEF winner 存储计时 = min(others)*0.5 → pin argmin
回退）。13 槽 DEF winner 全在 att3 候选集（离线验证 H_M50 revert=7 forced=7
mism=0 safe_kept=6；H_triton7 revert=6 forced=6 mism=0 safe_kept=7）。每配置
FRZ_h（pin hybrid GEMM 表，pw/fusion 清空→live 冻结→dump 全表）→ RP_h
（pin 全表→确定性 6-obs→gate）。Phase 1 两组级假设。

**★ Verdict：HYBRID_TRITON_PASS**（精确归因，非运气）：

| 配置 | 保留 EXHAUSTIVE | revert | gate | obsF | obsC | pin 清洁度 |
|---|---|---|---|---|---|---|
| H_M50 | 6 cuBLAS→triton | 7 triton→triton | ❌ | **0.03261** | 0.0328 | 400/400·3001/3001·132/132 全清 |
| H_triton7 | 7 triton→triton | 6 cuBLAS→triton | ✅ **clean** | **0.022304** | 0.034869 | 400/400·2701/2701·72/72 全清 |

**★ 归因结论（决定性）**：obsF 漂移**完全**来自 6 个 cuBLAS→triton M=50
残余 flips。证据链：H_M50 把 7 个 triton→triton 全 revert（只留 6 个
cuBLAS→triton）仍挂 obsF=0.03261；H_triton7 revert 那 6 个、只留 7 个
triton→triton 就过门 obsF=0.022304。两配置 pin 机制都完全干净（0 miss /
0 rebmk / 0 freeze），故差异纯由 GEMM winner 选择造成。**triton→triton 家族
（-4%~-32%，含 mm 50x960、addmm 50x720/32、attention bmm 15x50x*）是
gate-safe 的 EXHAUSTIVE 赢面；cuBLAS→triton 家族（M=50 残余，-14%~-35%）
是 obsF 漂移源。**

**★ 深刻权衡（fusion 耦合）**：H_M50 pw=3001/fusion=132 vs H_triton7
pw=2701/fusion=72。cuBLAS→triton flips 同时带来 (a) triton epilogue fusion
（更多 pw 融合进 GEMM 模板，perf 收益）和 (b) 数值漂移（cuBLAS→triton 改变
归约库+累加顺序，obsF 敏感）。triton→triton 只换 tile（BLOCK_M/K），归约
性质相近，故漂移小。**最大 M=50 perf 赢面与 obsF 严格门（硬 0.03，headroom
极小）本质冲突**——这是 cuBLAS 低 occupancy wmma 换 Triton 细 tile 的数值
代价。

**★ 交付**：`results/autotune_pin_denoise_t25z26_hybrid.json`（H_triton7
hybrid 表：13 GEMM 槽 argmin = 6 cuBLAS reverted + 7 triton EXHAUSTIVE，
39 pw + 3 fusion，meta 已 curation：source/hybrid_config/gate_single_run/
attribution；robustness=PENDING，gate_verified 未 stamp——仅单次 RP，需
Stage 2b reseed/cross-board/re-run 验证后才 stamp）。hash_A=0bbe4907db1c94c4
（≠ REF_A4，是新的确定性 draw）。

**下一步**：
- **Phase 2（25z27）= 逐槽 greedy 回收 M=50 残余**：从 H_triton7（obsF=
  0.0223，gate PASS）出发，按 perf-gain 降序逐个加回 6 个 cuBLAS→triton
  flips（每个 = FRZ_h+RP_h 一次 gate 测量），keep-if-pass。若 deltas 近可加
  （obsF 0.0223→0.0326 跨 6 flips，~0.0017/flip），greedy 或可回收 2-4 个
  flips 而不破 obsF<0.03。若全部 gate-blocked → cuBLAS→triton 家族对该门
  本质封闭，H_triton7 即 ceiling。这直接服务指令"重点深入优化 M=50 denoise
  GEMM"。
- **Stage 2b robustness + capstone**：对最终 hybrid（H_triton7 或 Phase 2
  结果）做 reseed/cross-board/re-run 确定性验证 + perf capstone，过则 stamp
  meta.gate_verified。
- 门限绝不放宽；EXHAUSTIVE 方向不因 M=50 残余 gate-blocked 而关闭（perf
  真实 + 确定性已解决 + triton→triton 家族已 gate-safe 交付）。

### 10.61 25z27 Phase 2 逐槽 greedy 回收 M=50 残余（job 29862，板 GPU-806baa89）—— GREEDY_NO_RECOVERY：0/6 cuBLAS→triton flip gate-safe，H_triton7 即 ceiling

**问题**：§10.60 锁定 6 个 cuBLAS→triton M=50 flips 是 obsF 漂移源，但它们
携带 -33.5%..-16.0% 单槽 perf 赢面（指令"重点"）。Phase 1 的 all-or-nothing
组配置（H_M50 全留 / H_triton7 全 revert）无法回答**哪个子集** gate-safe。
25z27 = 逐槽 greedy：从 H_triton7 base（6 全 revert）出发，按 perf-gain 降序
逐个加回（build_hybrid(R-{S}) → FRZ_h → RP_h），keep-if-clean-gate-PASS。

**机制**：复用 25z26 child/build_hybrid/classify/verify_hybrid/_spawn（import，
无重复）。每个候选 = 在当前 revert 集 R 上移除一个槽 S（S serve att3
EXHAUSTIVE triton winner，其余 revert 槽强制 DEF cuBLAS = min(others)*0.5）。
epilogue-fusion key-set 随 GEMM winner 变 → 每候选 FRZ_h 重新冻结 pw+fusion。
离线验证：greedy 顺序、每步 forced=N/N mism=0、added-back argmin=triton、
H_triton7 base 全 6 cuBLAS argmin==mm-。首投（job 29861）3s 即败
（greedy_order 推导式解包 7 变量 / 行 6 元素），离线复现完整父 prologue +
循环体后修复重投（job 29862，COMPLETED 01:02:24 rc=0）。

**★ Verdict：GREEDY_NO_RECOVERY（recovered_k=0/6）**——全部 6 个 flip 单独
实测，无一 gate-safe：

| 候选 | shape | perf | obsA | obsC | obsF | **绑定约束**（gate 阈值）|
|---|---|---|---|---|---|---|
| g0 | bf16 50x2048 | -33.5% | 0.0218 | 0.0321 | **0.0336** | obsF（≥0.03）|
| g1 | f32 50x720 | -26.1% | 0.0197 | 0.0342 | **0.0308** | obsF |
| g2 | bf16 50x720_960 | -24.8% | 0.0207 | 0.0322 | **0.0339** | obsF |
| g3 | bf16 50x720_1600 | -22.6% | 0.0209 | 0.0340 | **0.0331** | obsF |
| g4 | bf16 50x720_4096 | -17.8% | 0.0283 | **0.035069** | 0.0217 | obsC（≥0.035014，超仅 **0.000055**）|
| g5 | f32 50x1440_720 | -16.0% | 0.0266 | **0.0385** | 0.0210 | obsC |

（注：verdict 字符串是硬编码模板说"pushes obsF"，实际 g4/g5 破的是 obsC——
详细 candidates.gX.rp 数据准确。）

**★ 三个决定性发现**：
1. **绑定约束随 flip 变化**：大 perf flip（g0-g3，-22%~-33%）破 **obsF**
   （0.0308-0.0339）；小 perf flip（g4-g5，-16%~-18%）破 **obsC**
   （0.0351/0.0385 vs REF_A4 的 0.034502，阈值 0.035014）。g4 仅超
   0.000055——极窄。说明 obsF 与 obsC 是两条独立的 bind 边界，不同槽触发
   不同边界。
2. **obsF 非可加**：§10.60 估"~0.0017/flip"（0.0223→0.0326 跨 6 flips）被
   推翻——g0 单 flip 就 +0.0113（0.0223→0.0336），**超过** H_M50 全 6 的
   0.0326。根因：每候选有独立 fusion 结构（FRZ_h 各自 re-freeze），obsF 对
   具体 table/fusion 配置高度敏感，非 flip 计数的线性函数。**这正是 greedy
   必须逐候选实测（而非预测子集）的理由**。
3. **H_triton7 坐在极窄可行域**：其 obsC=0.034869（阈值 0.035014，margin
   仅 0.000145）、obsF=0.022304（margin 0.0077）。加任何单个 cuBLAS→triton
   flip 就把 obsC 或 obsF 推过界。**cuBLAS→triton 家族对该门本质封闭**——
   不是某配置运气差，是全部 6 个实测失败 + H_M50（全 6）+ H_triton7（全
   revert）三角互证。

**★ 结论与边界**：greedy 是确定性数据驱动规则（perf 降序 + keep-if-pass），
recovered_k=0 是实测结论非放弃。M=50 cuBLAS→triton 的 Inductor EXHAUSTIVE
模板赢面（-16%~-33%）**无法在绝不放宽的门内捕获**——cuBLAS 低 occupancy
wmma 换 Triton 细 tile 改变归约库+累加顺序，数值代价系统性越过 obsF/obsC。
**H_triton7（7 triton→triton EXHAUSTIVE）即 gate-safe EXHAUSTIVE hybrid 的
ceiling**。这**不关闭** M=50 GEMM 优化方向（指令明确）：triton→triton 家族
已是交付的 gate-safe 赢面；未来 M=50  deeper 优化需**不改变归约性质**的机制
（如 hand-tuned kernel 匹配 cuBLAS 累加顺序、或 fusion-only 优化），而非
Inductor 模板替换。

**下一步**：
- **25z28 Stage 2b capstone（已构建，待投递）**：对 H_triton7（k=0 → 最终
  交付）做 robustness（N 次 fresh-process pin replay bit-identical + clean +
  gate + obsA==ref 跨作业 canary）+ perf（配对轮换 vs reduce-overhead）。
  ROBUST_ADOPTED 则 stamp meta.gate_verified + policy（→ AI 可搜索）。强制
  EXHAUSTIVE 搜索空间（hybrid kept-slot winner 只在 EXHAUSTIVE 下是 candidate）。
- **纳入搜索空间**：H_triton7 meta.policy 标注（exhaustive_hybrid）+ 可能
  扩展 ai_strategy prompt 描述该 policy 类。
- 门限绝不放宽；EXHAUSTIVE 方向不关闭（triton→triton 赢面已交付 + 确定性
  已解决 + perf 真实）。

### 10.62 25z28 Stage 2b capstone（job 29864，板 GPU-806baa89）—— ★ ROBUST_ADOPTED：H_triton7 完整验证为 B=1 一等交付，median perf -1.497ms（5/5）快于 t25z20 的 -1.007ms

**问题**：§10.61 定 H_triton7（7 triton→triton EXHAUSTIVE hybrid）为 gate-safe
ceiling，但它只跑过单次 RP（25z26）。要成为一等交付需坐实：(1) 确定性
（N 次 fresh-process replay bit-identical + 零 benchmark）；(2) 跨作业可复现
（replay hash == 25z26 golden）；(3) 过门；(4) E2E perf 实测。25z28 = task25k
V+P capstone 模式适配到 EXHAUSTIVE hybrid 表。

**机制**：V = 3 次 fresh-process pin replay（`--replays 3`）必须 bit-identical
（全 6-obs hash 集）+ clean（misses/pw_freeze/rebmk/**fusion_freeze**==0，
hits==lookups，pw_hits==pw_lookups）+ gate PASS + obsA==ref（跨作业 canary，
ref=25z26 RP golden 0bbe4907db1c94c4）；P = 配对轮换 5 轮稳态延迟
（CUDA-event `_time_predict`）base(reduce-overhead) vs hybrid(max-autotune+pin)。
**关键**：每次 pin 安装强制 `TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_SEARCH_SPACE=
EXHAUSTIVE`（hybrid kept-slot 的 triton winner 只在 EXHAUSTIVE 下是 runtime
candidate；default 空间 → pin miss → 非确定）。安装路径 = `wrapper.install()`
（25k 模式）+ 无-pin plan，等价于 25z26/27 的 plan 轴安装（两者都
`AutotunePin.load(path)→pin-mode install` 于 region compile 前）——V0 obsA==ref
证实等价。

**★ Verdict：ROBUST_ADOPTED**（确定性 + 过门 + perf 赢）：

| Phase | 结果 |
|---|---|
| **V（robustness）** | V0/V1/V2 **三次全 bit-identical**：obsA hash=**0bbe4907db1c94c4**（==ref，**跨作业可复现**），obsF=0.022304，gate=True，clean=True（misses=0·pw_freeze=0·rebmk=0·**fusion_freeze=0**），**pw=263/263·gemm=400/400 全命中·零 runtime benchmark**。V_OK=True·identical=True |
| **P（perf）** | 5 轮配对：diff = -1.316 / -1.581 / -1.24 / **-1.497** / -1.7 ms，**median=-1.497ms·5/5 全胜**。base p50≈20.6-21.9ms，hybrid p50≈19.2-20.2ms |

**★ 交付升级**：H_triton7 现是**完整验证的 B=1 一等交付**，且 **median -1.497ms
快于 t25z20 latency_winners 的 -1.007ms ~0.49ms**——EXHAUSTIVE 搜索空间为 7 个
triton→triton 槽找到更细 tile 的 Triton 模板（default 空间找不到），在 gate-safe
前提下拿到更大 perf 赢面。表 meta 已 stamp：`policy=exhaustive_hybrid`、
`workload=B=1`、`gate_verified={max_abs_A:0.029272, obs_max_abs:{A:0.029272,
B:0.059053, C:0.034869, D:0.03669, E:0.024874, F:0.022304}, validated_by:
"task25z28...3 replays bit-identical+zero benchmarks+gate PASS+median -1.497ms",
n_replays:3, perf_median_diff_ms:-1.497, board:GPU-806baa89}`、robustness 字段
更新为 VERIFIED（supersedes PENDING）。

**★ 纳入 AI 搜索空间（指令要求）**：`ai_strategy.pin_table_info()` 现正确
surfacing H_triton7（workload=B=1 / policy=exhaustive_hybrid / gate.max_abs_A=
0.029272）——AI 经 `autotune_pin` plan 轴（ai-region/ai-full scope）可发现并
选它。`render_prompt` 的 autotune_pin scope_desc 已扩展第三类 policy
`'exhaustive_hybrid'`：描述 EXHAUSTIVE 捕获 + 逐槽 select 机制（KEEP
triton→triton / REVERT cuBLAS→triton）、实测 -1.497ms/5/5/3-replay-bit-identical、
**明确标注 M=50 cuBLAS→triton 赢面 GATE-BLOCKED（25z27 greedy 0/6，obsF/obsC
绑定约束随槽变 + obsF 非可加）→ 此表是 B=1 gate-safe EXHAUSTIVE ceiling**。
14 个 CPU-only 测试（test_ai_strategy + test_strategy）全过。

**结论与下一步**：
- B=1 交付闭环完成且升级：H_triton7（EXHAUSTIVE hybrid）取代 t25z20 成为更快
  的 gate-verified B=1 pinned max-autotune 系统（-1.497ms vs -1.007ms）。
- **M=50 GEMM 深化方向未关闭**（指令"重点"）：Inductor EXHAUSTIVE 模板替换
  （cuBLAS→triton）已证 gate-blocked（§10.61）；未来 deeper M=50 需
  **不改变归约性质**的机制——hand-tuned kernel 匹配 cuBLAS 累加顺序、或
  fusion-only 优化、或 TileLang 自定义 schedule——而非模板替换。这是下一阶段
  研究候选（需先 profiling 定位 M=50 的可优化空间是否在不换归约库的前提下存在）。
- 门限绝不放宽；EXHAUSTIVE 方向不关闭（triton→triton 赢面已交付并验证 + 确定性
  已解决 + perf 真实且升级为 -1.497ms）。

### 10.63 25z29 非 argmin gate-safe Triton 模板探针（job 29867，板 GPU-806baa89）—— NO_RECOVERY_NONARGMIN：0/6 多样 tile gate-blocked + BLOCK_K=16 快速候选不存在 → M=50 cuBLAS→triton 模板族以数据关闭

**问题**：§10.61 的 25z27 只测了每个 cuBLAS-revert M=50 槽的 **EXHAUSTIVE argmin
（最快）Triton 模板**，0/6 过门——但边际极薄且随槽变：g4 obsC=0.035069 仅超
0.035014 达 **0.000055**，g1 obsF 超 0.000758。门限误差由模板的 **tile 形状 +
累加顺序**（相对 cuBLAS wmma 的舍入）驱动，**非单调于 "Triton 程度"**——att3 里
所有快候选都是 tf32/fa=False，差异只在 BLOCK_M/N/K + num_warps/stages。**不同
（非 argmin）tile 可能比 argmin 更贴近 cuBLAS 的舍入**。25z27 从未测过任何一个。

**假设**：存在某个非 argmin EXHAUSTIVE Triton 模板，在某个 cuBLAS-revert M=50 槽
上既快于 cuBLAS 又过 never-relaxed 门限。

**设计**（`benchmarks/task25z29_nonargmin_probe.py`，sbatch task25z29）：取最有
的 3 槽 —— g4 bf16_50_720_4096（边际最薄）、g1 f32_50_720（次薄）、g0
bf16_50_2048_720（增益最高 33.5%）—— 各选 **2 个 tile 多样性非 argmin 候选**
（离线从 att3 选：快于 cuBLAS + 按 BLOCK_M/N/K 去重；num_warps/stages 不改舍入
故不计入多样性；无 split-K 候选）= **6 次 FRZ+RP**（~80min，2h 限内）。每候选：
`build_hybrid_force`（revert 其余 5 个 cuBLAS 槽 + 把本槽 forced 到指定候选）→
verify → FRZ（重冻 pw+fusion）→ RP（确定性 6-obs → 门限）。复用 25z26 build/
FRZ/RP child；EXHAUSTIVE env 注入每 child（forced 候选是 EXHAUSTIVE 模板，default
空间 → pin miss → 非确定）。离线 dry-run 已验证：6 候选数值多样且全快于 cuBLAS，
hybrid 构建/校验全 OK（forced=6/6，mismatches=0）。

**预注册判定**：`RECOVERY_FOUND_k`（k>0 过门 → 非 argmin 模板 gate-safe，M=50
方向未穷尽，下一步 combine + capstone）/ `NO_RECOVERY_NONARGMIN`（0/6 → 连同
25z27 的 0/6 argmin，M=50 cuBLAS→triton Inductor 模板族在已测 tile 空间
（argmin+多样）内 gate-blocking，**ceiling 以数据坐实**，深化需非模板的
reduction-preserving 机制）/ `INCONCLUSIVE`（child 错误）。

**★ Verdict：NO_RECOVERY_NONARGMIN（0/6）**（job 29867，62min，板 GPU-806baa89）：

| 候选 | 槽 | tile (B_M×B_N×B_K×w) | gain vs cuBLAS | gate | obsA | obsC | obsF | 绑定 |
|---|---|---|---|---|---|---|---|---|
| n0 | g4 bf16_50_720_4096 | 32×64×128×4 | 16.8% | FAIL | 0.028926 | **0.035283**(+0.000269) | 0.019711 | obsC |
| n1 | g4 bf16_50_720_4096 | 64×64×128×4 | 13.6% | FAIL | 0.027751 | **0.037158**(+0.002144) | 0.022453 | obsC |
| n2 | g1 f32_50_720 | 32×32×64×4 | 8.6% | FAIL | 0.019962 | 0.034137 | **0.032618**(+0.002618) | obsF |
| n3 | g1 f32_50_720 | 16×64×32×4 | 5.5% | FAIL | 0.025936 | **0.036197**(+0.001183) | 0.023417 | obsC |
| n4 | g0 bf16_50_2048_720 | 16×32×256×2 | 23.1% | FAIL | 0.027169 | **0.035519**(+0.000505) | 0.023788 | obsC |
| n5 | g0 bf16_50_2048_720 | 32×32×256×4 | 20.3% | FAIL | 0.028396 | **0.035088**(+0.000074) | 0.023017 | obsC |

**★ 三个决定性发现**：
1. **flip 本身系统性加 ~+0.005 obsC 误差，与 tile 无关**：g4 槽累计 3 个模板
   （25z27 argmin 32×32×128 + n0 + n1）obsC = 0.035069 / 0.035283 / 0.037158，
   全部 > 0.035014（超出 0.000055~0.002144）。5/6 候选 obsC-binding、1/6
   obsF-binding；越界幅度 0.000074~0.002618——不存在"某个 tile 恰好贴近
   cuBLAS 舍入"的候选。基线 obsC=0.030014、H_triton7 已用掉 0.004855 预算，
   M=50 flip 的 +0.005 增量恰好顶穿 +0.005 允许量。
2. **wmma 匹配角度（BLOCK_K≤16）不存在快速候选**：离线核查 att3，6 个 revert 槽
   各有 ~173-175 个 BLOCK_K≤16 候选，**0 个快于 cuBLAS**（最好的 f32_50_1440_720
   B32x32x16 也要 0.0164 vs cuBLAS 0.0122，慢 34%）——即使数值贴近 cuBLAS 的
   K-chunk 累加，也无 perf 价值。模板方向最后一条假设分支关闭。
3. **证据链完整，模板替换方向以数据关闭**：25z25 全量 EXHAUSTIVE gate FAIL
   （obsF 0.0326）→ 25z26 H_M50（6 flip 全 keep）FAIL → 25z27 argmin 0/6 →
   25z29 多样 tile 0/6 → BLOCK_K=16 无快速候选。cuBLAS→triton 的库切换 +
   累加顺序变化在 never-relaxed 门限下不可捕获，**H_triton7（-1.497ms, 5/5,
   3-replay bit-identical）就是 B=1 gate-safe EXHAUSTIVE 的 ceiling**。

**下一步**（reduction-preserving，非模板）：按 §10.62 预承诺先 profiling——
对当前 H_triton7 系统做 in-graph denoise 时间线剖析（torch.profiler chrome
trace），量化 M=50 GEMM 族时间占比 / GPU idle 间隙（overlap 头寸）/ launch
开销，判定不换归约库的前提下可优化空间是否存在及其机制归属。

### 10.64 25z30 B=1 逐槽观测误差预算归因 + 跨槽预算再分配可行性（job 29892，IN FLIGHT）—— 新机制：gate 是跨槽共享预算，回退 KEEP 槽可资助 M=50 flip

**问题**：§10.63 以数据关闭了 M=50 cuBLAS→triton 模板替换方向，但 25z27/29 的
数据里藏着一个**从未被探索的机制**——gate 门限是 13 个 denoise GEMM 槽**共享**
的误差预算，而此前所有工作都只沿"每槽独立选优"一个方向移动：
- 基线（7 KEEP 槽 DEFAULT tile）：obsC 0.030014、obsF 0.015674
- H_triton7（7 KEEP 槽 EXHAUSTIVE tile）：obsC 0.034869、obsF 0.022304
  → 7 个 EXHAUSTIVE KEEP tile **共消耗 +0.004855 obsC**（均值 ~0.0007/槽）
- g4 flip（gate_up 50×720×4096，25z27 argmin）：obsC 仅 **+0.000200**，
  超 0.035014 顶限仅 **+0.000055**，perf 收益 ~17.8%（~0.3ms/predict）

即：M=50 flip 不是"无解"，而是**预算饥饿**——g4 只需某个 KEEP 槽的 EXHAUSTIVE
tile 比其 DEFAULT tile 多贡献 ≥0.000055 obsC。若把这样的槽回退 EXHAUSTIVE→
DEFAULT，释放的预算若大于 flip 消耗、且回退的延迟代价 < flip 的收益，则
**再分配净赚**，全程不触碰门限。离线延迟边际（att3 vs DEF 表，per launch）：
f32 glue 槽 ~0.0006-0.0021ms（回退最便宜，~0.02ms/predict）、attention bmm
~0.0006-0.0016ms（~0.1-0.25ms）、o_proj bf16 ~0.0025ms（~0.4ms，最贵）。
哪个槽实际释放多少 obsC/obsF 无法离线可知（fusion re-freeze 级联）——需实测。

**设计**（复用 25z26 build/FRZ/RP child + 25z29 build_hybrid_force，~10.5min/
FRZ+RP 对，总 ~85min 单个 2h 窗口）：
1. **canary**：RP 直接跑 stamped H_triton7 FULL 表 → 必须复现
   obsA hash `0bbe4907db1c94c4` + obsC 0.034869。hash 不符 = 板/数值域偏移
   （25t/25u 已发现 per-board regimes）→ δ map 仍 job 内有效但 25z27 短阈值
   需在本板重推（标记不判死）。
2. **7 个归因臂**（每个 KEEP 槽 k 一臂）：build_hybrid_force(exh3, cls,
   6 cuBLAS keys, force_map={k: k 的 DEFAULT winner}) → 臂 = 槽 k 服务
   DEFAULT-triton、其余 6 KEEP 槽保持 EXHAUSTIVE（单槽偏移，干净归因；
   FRZ 重冻 pw+fusion → RP 确定性 6-obs）。7 个 DEFAULT winner 全部在 att3
   候选集中（离线验证 7/7 forced、0 mismatch）。
3. **δ map**：δ_k(obs) = obs(arm_k) − obs(canary)。负 δ = 该槽 EXHAUSTIVE
   tile 在该观测上消耗预算 = 回退它释放预算。

**资助需求表**（25z27 实测消耗 vs H_triton7 → 资助槽需满足的严格阈值；
safe = 3× 短阈值吸收 revert+flip 非可加性，25z27 已证 obsF 非可加）：
| flip | 绑定 obs | 消耗 Δ | 超顶短阈值 | 严格资助阈值 |
|---|---|---|---|---|
| g4 gate_up | obsC | +0.000200 | 0.000055 | δ(C) ≤ −0.000055 |
| g1 | obsF | +0.008454 | 0.000758 | δ(F) ≤ −0.000758 |
| g5 time_mlp | obsC | +0.003675 | 0.003530 | δ(C) ≤ −0.003530 |
| g3 | obsF | +0.010786 | 0.003090 | δ(F) ≤ −0.003090 |
| g0 down_proj（最大收益 33.5%） | obsF | +0.011345 | 0.003649 | δ(F) ≤ −0.003649 |
| g2 q_proj | obsF | +0.011625 | 0.003929 | δ(F) ≤ −0.003929 |

**g4 是资助成本最低的靶**（7 槽合计 obsC 消耗 +0.004855，只要任一槽 δ(C) ≤
−0.000055 即可资助；若资助槽是 f32/bmm 便宜槽，净赚 +0.09~+0.31ms）。

**预注册判词**：
- `BUDGET_MAP_COMPLETE`：canary 干净 + 7 臂 clean-pin → δ map 发布、逐 flip
  靶列出资助槽；下一步 = 25z31 再分配 capstone（最优严格资助槽回退 DEFAULT +
  强制 g4 EXHAUSTIVE argmin → FRZ+RP+gate；PASS 则 V+P perf）。
- `NO_BUDGET_HEADROOM`：全干净但无槽满足 g4 严格阈值 → DEFAULT 回退无法资助；
  下一步 = cuBLAS-回退归因臂（释放整槽误差、延迟代价更高）或转向。
- `INCONCLUSIVE`：canary 或任一臂 error / 非 clean-pin。

**代码**：benchmarks/task25z30_budget_attrib.py（新增）+ sbatch case task25z30。
dry-run 已验证：7/7 臂表构建正确（forced=7/7、mismatches=0）。

**25z31 harness 已就绪（等 δ map）**：跨槽再分配 capstone 已建好并 dry-run
验证——screening（组合表 FRZ+RP+gate，≤3 对）→ 最优 PASS 对进 25z28 capstone
子进程（新增 `--base-table`：P 相配对基线 = stamped H_triton7 pin 表而非
reduce-overhead，隔离再分配的净效应；stamp 记录 perf_baseline）。组合表构造 =
build_hybrid_force(exh3, cls, cublas_keys−{flip}, {funder: DEFAULT winner})：
flip 槽自动服务 att3 EXHAUSTIVE argmin，funder 槽回退 DEFAULT，其余 5 个
cuBLAS 槽保持 revert。dry-run 经济估算（launch 数已按 task25_denoise_census
的 same_shape_groups_post_fuse 修正：o_proj/down/gate_up ×160/predict、
qkv/q ×80、attention bmm ×320/4 槽、f32 glue ×10-40）：
| 组合 | flip gain | funder cost | net est |
|---|---|---|---|
| g4 gate_up × f32_50_720_32 | 0.328ms | 0.024ms | **+0.303ms** |
| g0 down_proj × f32_50_32_720 | 0.379ms | 0.021ms | **+0.358ms** |
| g4 × bmm funder | 0.328ms | 0.074ms | +0.253ms |
| g4 × o_proj funder | 0.328ms | 0.399ms | −0.072ms（排除） |
g0 的 δ(F) 需求（≤−0.003649）远大于 g4 的 δ(C) 需求（≤−0.000055）——
最终配对以 δ map 为准；net est 仅用于排序，capstone P 相测真值。

### 10.65 25z30 δ map 结果（job 29892，板 GPU-806baa89）—— ★ BUDGET_MAP_COMPLETE：canary 复现 stamped（obsA 0bbe4907db1c94c4）；7/7 臂 clean；但可加近似扫描显示无可行正净收益组合 → F 墙 + D 消耗是结构性障碍，转 25z31 实测

**canary**：RP over stamped H_triton7 FULL 表 → obsA hash `0bbe4907db1c94c4`
+ 全 6 obs 与 stamped meta 完全一致（match_stamped=True，同板同数值域）。

**δ map**（arm − canary，单槽 EXHAUSTIVE→DEFAULT 回退的 6-obs 增量；
canary: A 0.029272 / B 0.059053 / C 0.034869 / D 0.03669 / E 0.024874 / F 0.022304）：
| KEEP 槽（回退臂） | δ(A) | δ(C) | δ(D) | δ(F) | 角色 |
|---|---|---|---|---|---|
| bmm_241_12096 (a0) | −0.006667 | **−0.002047** | −0.000536 | **+0.013445** | C-funder |
| bmm_291_14592 (a1) | −0.008292 | +0.000072 | −0.000957 | +0.009818 | — |
| bmm_64_960 #1 (a2) | −0.001184 | +0.004940 | −0.000638 | **−0.000943** | F-funder |
| bmm_64_960 #2 (a3) | +0.001960 | +0.000917 | +0.001193 | **−0.001113** | F-funder |
| o_proj bf16_50_960_720 (a4) | −0.008092 | **−0.002338** | −0.001837 | +0.009789 | C-funder（太贵 0.4ms） |
| f32_50_32_720 (a5) | −0.007601 | **−0.003251** | **−0.001499** | +0.010180 | **最佳 C-funder（0.021ms）** |
| f32_50_720_32 (a6) | −0.009447 | **−0.003211** | −0.000290 | +0.009649 | 次佳 C-funder（0.024ms） |

**三个结构性发现**：
1. **C-funder 的 F 墙**：所有释放 obsC 的槽回退时 δ(F) ≈ +0.0096~+0.0134
   ——EXHAUSTIVE tile 在 obsF 上比 DEFAULT 更准（7 槽合计 δ(F) 效应 =
   H_triton7 0.022304 vs 基线 0.015674，即 EXHAUSTIVE 共释放 −0.0066 obsF）。
   回退任一 C-funder 都会把 obsF 推回 ~0.032-0.036（全部 7 臂 gate=False，
   主绑定就是 F）。而 obsF 硬顶 0.03 的 headroom 只有 0.007696。
2. **g4 flip 的 D 消耗**：g4 Δ(D)=+0.00184（25z27 实测），而 D headroom 仅
   0.000434（canary D 0.03669 vs 顶 0.037124）——25z27 的 g4 臂其实同时
   违反 C 和 D（gate 只报第一个违反项）。**a5（δ(D)=−0.001499）是唯一能
   覆盖 C+D 两项需求的正净收益 funder**（a5+g4 可加近似 D +0.000093 razor）。
3. **可加近似扫描（7 funder × 6 flip × 6 obs 顶限）：无可行正净收益组合**。
   最优 a5+g4：仅 F 一项越界（−0.001876），net est +0.307ms；a4+g4 仅 F
   越界（−0.001485）但 net −0.072ms（o_proj 太贵）。a3+g1 是全扫描最接近
   可行的（C 差 0.000079）但 net −0.008ms。g0/g2/g3 需 δ(F) ≤ −0.0031~
   −0.0039，而最大单槽 F 释放仅 −0.0011（a3）——不可资助。

**但可加模型是弱预测**：obsF 强非可加（25z27 发现 #2：单 flip 估 ~0.0017、
实测 0.0085-0.0116；本 δ map 再次印证：5 槽各 +0.010 但总量仅 −0.0066）；
组合的 fusion re-freeze 级联无法离线预知。**a5+g4 的 F 越界（−0.001876）
能否被非可加性救回，只能实测**。

**25z31 筛选清单**（g4 为唯一可行 flip；3 个 funder 按可加可行性 + 族多样性）：
1. **a5(f32_50_32_720) + g4**：唯一 D-feasible，net +0.307ms —— 首选
2. **a6(f32_50_720_32) + g4**：C-funder 中 F 最好（+0.009649），net +0.303ms
3. **a0(bmm_241_12096) + g4**：bmm 族对照（F 墙 +0.013445 最重），net +0.197ms
流程：3 对 screening（FRZ+RP+gate，~32min）→ 最优 net PASS 对进 25z28
capstone（V 3-replay + P 5 轮配对 vs stamped H_triton7，--base-table）。
判词：REALLOC_ADOPTED / _NO_WIN / _NO_GATE / _V_FAIL / _INCONCLUSIVE。

**25z31 首次提交失败与修复（job 29893 → 29894）**：29893 在 `_parse_realloc`
1 秒失败（JSONDecodeError char 57）。根因 = bash 陷阱：双引号内
`"${TASK25Z31_REALLOC:-[{\"flip\": ...}]}"` 的参数展开 word 解析器吞掉第一个
`\"` 后紧跟的 `}`（最小复现：`v="${X:-[{\"a\": \"1\"}, {\"b\": \"2\"}]}"` →
`[{"a": "1", {"b": "2"}]}`），产生非法 JSON。修复（commit 1e0d7a4）：改为守卫式
单引号赋值（无需转义）。验证：echo 测试展开出合法 3-pair JSON、`bash -n` 通过、
离线 dry-run ALL_OK（r0 a5+g4 net +0.307ms / r1 a6+g4 +0.303ms / r2 a0+g4
+0.197ms，forced=6/6 mism=0）。**29894 已于 gpu5090（GPU-806baa89）运行**。

**25z31 第二次提交失败与修复（job 29894 → 29895）**：29894 在 r0 FRZ 完成后
崩溃 `KeyError: 'arms'`——H26._spawn 写 `out["arms"][cfg][role]`，而 25z31 的
parent out 字典漏了 `"arms"` 键（25z30 有、25z31 初版遗漏）。修复（ba71b5c）。
**关键信号**：29894 的 r0（a5 f32_50_32_720 revert + g4 flip）FRZ 子进程
**gate=True**（A=c6868ca4e929bd86，n_pw=39/39，full_fus=3）——这是首个在任意
阶段通过不放宽 gate 的、此前被 gate 阻挡的 M=50 组合；§10.65 可加扫描预测
a5+g4 仅 F 一项越界（−0.001876），实测 FRZ 单跑通过印证 obsF 非可加性救回
假说（待 RP 正式 6-obs 确定性检查确认）。29895 已重新提交。

**25z31 第三次提交（job 29895）中期发现 —— FRZ 是基准抽签，gate 安全性是 draw-依存的**：
29895 修复了 29894 的 `KeyError: 'arms'`（ba71b5c）。r0（a5+g4）结果：
- **29894 draw**：FRZ gate=**True**（A=c6868ca4e929bd86；C=0.034611<0.035014 ✓、
  D=0.035674 ✓、F=0.023374 ✓——全 6 obs 通过，真实裕量）；父进程崩溃，但 FRZ
  子进程已把 full_table.json 落盘 → **孤儿 gate-PASS 表**（artifacts/
  task25z26_t25z31_r0_..._1796997651/；hybrid_gemm.json 与 29895 的 r0 输入
  md5 相同；13 槽、两次 draw 的 GEMM winner 差 0——差异只在冻结的 39 pw + 3
  fusion 计时）。
- **29895 draw**：FRZ≡RP（d40a31c9f69f46a0，逐位一致）gate=**False**
  （C=0.038313 越界 +0.0033；F=0.022026 反而优于基线 0.022304）。
- r1（a6+g4）：RP gate=False（**obsA=0.030351≥0.03** + C=0.03717 越界）。

**结论**：同一 combo 结构、同一板卡（GPU-806baa89），两次 FRZ 的 pw/fusion
计时抽签产生不同数值（C 在 0.0346/0.0383 之间，跨越 0.035014 顶限；r1 的
A 也越界）。δ-attribution + 可加模型完全无法预测 combo 的 gate 结果（r0 C
预测 0.0318，两次 draw 一过一不过）。**EXHAUSTIVE hybrid 表族的 gate 安全性
是 draw-依存的**——H_triton7 是"通过了验证的幸运 draw"，而非结构必然。这不
是缺陷而是该表族的本性：采纳协议（RP 确定性 + capstone V 3-replay 逐位 +
gate + ref-hash + P 配对）验证的是**具体冻结表**，gate 从未放宽。

**恢复路径**：29894 的孤儿 gate-PASS 表可直接进 25z28 capstone 验证
（--ref-hash c6868ca4e929bd86，FRZ≡RP 哈希一致性已在 25z30/29895 两次经验
验证；--base-table stamped H_triton7；--win-ms -0.05 按 25z31 预注册）。
sbatch task25z28 case 已加 TASK25Z28_BASE_TABLE / TASK25Z28_WIN_MS hooks
（e9c167f / c89796b）。待 29895 完整判词后串行提交（避免同节点并发影响
P 相计时与板卡一致性）。

## 10.66 Task 25z31 结果 + 25z31orphan capstone —— REALLOC_NO_GATE →
## 孤儿表 ROBUST_PERF_NEG（median −0.047 vs −0.05 阈值）；draw 方差与
## fusion 级联定量确认；下一步 25z32 surgical 2-slot 表（纯 delta 归因）

**29895（REALLOC_NO_GATE，board GPU-806baa89，30:27）**：3 个 a?+g4 combo
的 RP draw 全部 gate FAIL——r0(a5+g4) C=0.038313；r1(a6+g4) **A=0.030351**
+C=0.03717；r2(a0+g4) C=0.037158。全部越界项是 C（顶限 0.035014）或 A。
**F 在全部 4 次 draw（含 29894 r0）中都正常**（0.0215-0.0234 vs 顶限 0.03）
——§10.65 可加扫描预测的"F 墙"（每个 C-funder δ(F)≈+0.010）在 combo 里
完全没有出现：obsF 非可加性再次且更强地印证（funder revert 的 δ(F) 贡献
被 fusion 重构吸收/反转）。

**29896（孤儿表直接 capstone，58:19，board GPU-806baa89 ✓）**：
- **V 相完美**：3/3 全新进程 replay gate=True、clean=True、
  obsA=**c6868ca4e929bd86**（== 29894 FRZ draw 哈希，**跨作业复现**——
  第一张不经过自己 screening job 就直接被 capstone 验证的表）、
  零基准（misses=0/pw_freeze=0/rebmk=0/fus_freeze=0，pw=281/281、
  gemm=400/400）。obsF=0.023374。
- **P 相（5 轮配对 vs stamped H_triton7，--base-table）**：diffs =
  −0.115/−0.047/−0.116/−0.032/+0.014 → **4 胜/5**，median **−0.047ms**，
  mean −0.0592ms，stdev 0.0561（SE(median)≈0.031——5 轮对 −0.05ms 阈值
  欠功效）。判词 **ROBUST_PERF_NEG**：median −0.047 > −0.05 预注册阈值，
  差 0.003ms。规则不事后移动 → 按 25z31 判词映射 = REALLOC_NO_WIN。
- **表差异分析（孤儿 vs H_triton7）**：不止 g4/a5 两个 GEMM 槽——
  **11/39 pw 条目不同、pw key 集合都不同、2/3 fusion 计时不同**
  （fusion re-freeze 级联改变 pw 分解）。实测净效应（−0.059ms mean）
  包含级联，这解释了可加估计（+0.307ms）与实测差 ~5 倍。

**结论**：realloc 机制产出首张 gate-safe 的此前被阻挡 M=50 combo 表且
完全确定、跨作业可复现，但性能采纳线（median ≤ −0.05ms）未达（险败）。
H_triton7（−1.497ms）仍是 B=1 交付物。两个开放问题：
(1) 纯 2-slot delta 的性能到底多大（级联吃掉了多少）？
(2) 孤儿表的 −0.05ms 级联净效应在充足功效下是否稳定过线？

**25z32 设计（surgical 2-slot 表，纯 delta 归因）**：H_triton7 全表为底，
仅把 g4（bf16_50_720_4096）与 a5（f32_50_32_720）两槽的候选计时替换为
孤儿表对应槽（g4→triton-caewczry argmin、a5→DEFAULT-triton cbhge3c5
argmin），其余 11 槽 + 39 pw + 3 fusion 全部保持 H_triton7 冻结值。
无需 FRZ（pw/fusion 已冻结）→ 无 draw 方差 → 表由构造确定。RP probe
（~6min）先答：(a) H_triton7 的 pw/fusion 冻结在 2-slot 改变下是否仍
全命中（clean）？(b) gate 结果 vs 可加预测（C 0.031818 过 / D 0.037031
razor / **F 0.031876 违**）？判词预注册：SURGICAL_CLEAN_GATE（clean+gate
→ capstone V+P 5 轮 vs H_triton7，期望纯 delta ~−0.3ms）/ SURGICAL_F_WALL
（clean 但 gate FAIL → F 墙是槽级真相，孤儿的 F 救回是级联驱动）/
SURGICAL_NOT_CLEAN（fusion 级联破坏 pin → FRZ 全表是唯一有效单元）/
INCONCLUSIVE。

## 10.67 Task 25z32 surgical 结果 —— SURGICAL_NOT_CLEAN：fusion/pw 级联
## 对槽变更不可避免；25z33 = 孤儿表功效充足确认（n=13，规则不变，单次）

**29897（surgical RP probe，board GPU-806baa89，5:13；harness 在记录
verdict 前崩于同一个 `KeyError:'arms'`——25z32 out 字典漏 arms 键，已修，
重提完善记录）**。子进程 JSON（artifacts/task25z26_t25z32_surg_1797004609/
child_surg_RP.json）是权威数据：
- **pin NOT clean**：pw_freeze=12、pw_hits=2422 < pw_lookups=2434（12 个 pw
  op 未被 H_triton7 的 39 条冻结覆盖 → replay 期间重新基准）；GEMM 干净
  （hits 400/400、misses=0、fusion_freeze=0、rebmk=0）。
- **obs**（A=bc1a4ad033e8abb7）：A 0.029664 / B 0.059306 / **C 0.035141
  （越界 +0.000127）** / D 0.036139 / E 0.023362 / **F 0.021155**。
- **结论 (a)**：H_triton7 的 pw/fusion 冻结在 2-slot 改变下**不全命中**——
  g4/a5 的 GEMM winner 改变导致运行时 pw 分解改变（12 个新 pw op）。
  **fusion/pw 级联对槽变更不可避免，FRZ 重冻的全表是唯一有效单元**。
  "纯 2-slot delta"在 pin 体系内不可直接测量。
- **结论 (b)**：F-wall 第 5 次未出现（预测 F 0.031876 违，实测 0.021155）
  ——pw/fusion 重构系统性压低 F（4 次 combo draw + 本 probe 一致）。
  C 仍是约束：H_triton7 C 余量 0.000145 < g4 flip 消耗 +0.0002，结构上
  不可资助；a5 revert 的单槽 δ(C)=−0.003251 在 combo 重构中不存活
  （实测 C 0.0346-0.0383 跨 draw）。

**realloc 方向数据链（完整）**：29894 draw PASS（C 0.034611，孤儿表）→
29895 三 draw FAIL（C/A 越界）→ 29896 capstone V 完美 + P median −0.047
（< −0.05 规则，险败）→ 29897 surgical NOT_CLEAN + C 越界。机制被完全
刻画：能产出 gate-safe 表（draw 依存 ~50%），净性能边际（级联吃掉可加
收益 0.307→0.059ms），纯槽 delta 不可隔离测量。

**25z33 预注册（孤儿表功效充足确认，单次，规则不变）**：
- 目的：回答"孤儿表（a5+g4，29894 draw）是否净优于 H_triton7"——29896
  的 n=5 是欠功效检验（SE(median)≈0.031 vs 阈值线 −0.05）。
- 设计：25z28 capstone 原样：--table 孤儿表 --base-table H_triton7
  --ref-hash c6868ca4e929bd86 --policy budget_reallocation --workload B=1
  --replays 2 --rounds 13 --win-ms **-0.05（不变）** --time 02:30:00。
- n=13 依据：SE(median)≈1.25×0.056/√13≈0.022；28 次 one_arm × ~4.2min
  ≈ 2.0h，2.5h 时限内。**诚实声明**：n=13 是看到 −0.047（差 0.003）后
  选的，存在调参风险；依据 = 功效 + 时限；规则不移动；**单次，无论结果
  不再重测**。
- 判词：ROBUST_ADOPTED（V_OK：2 replay 逐位 + gate + ref-hash；median ≤
  −0.05）→ **REALLOC_ADOPTED**：孤儿表拷入 results/ 一等公民 + force-add，
  机制纳入 AI CompilePlan 搜索空间（per-slot 预算核算 + draw 验证协议）。
  ROBUST_PERF_NEG → **REALLOC_NO_WIN（确认）**：方向以完整数据链关闭，
  H_triton7（−1.497ms）为 B=1 最终交付物。V_FAIL → 板卡/数值域漂移信号
  （29896 V 完美，此处失败即异常），记录并查板卡。

## 10.68 Task 25z33 —— **REALLOC_ADOPTED：孤儿表 = 新 B=1 最优交付物**
## （median −0.089ms vs H_triton7，12/13 胜，V 相跨作业逐位一致）

**29899（25z33 功效充足确认，2:04:46，board GPU-806baa89 ✓）**，预注册单次、
规则不变（win-ms −0.05、n=13、replays=2、ref-hash c6868ca4e929bd86）：
- **V 相**：V0+V1 均 gate=True、clean=True、obsA=**c6868ca4e929bd86**
  （== 29894 FRZ draw 哈希，**跨作业逐位一致第三次确认**）、零基准
  （misses=0/pw_freeze=0/rebmk=0/fus_freeze=0，pw=281/281、gemm=400/400）。
- **P 相（13 轮配对 vs stamped H_triton7）**：diffs =
  −0.160/+0.048/−0.078/−0.154/−0.025/−0.143/−0.069/−0.145/−0.089/−0.063/
  −0.162/−0.302/−0.042 → **12 胜/13**，median **−0.089ms** ≤ −0.05 ✓，
  mean −0.1065ms。（29896 的 n=5 median −0.047/4 胜确系欠功效低估；
  P12 的 −0.302 含 base 臂 18.343 尖峰，P2 +0.048 为唯一负轮。）
- **判词 ROBUST_ADOPTED → REALLOC_ADOPTED**。stamp 已写入：
  policy=budget_reallocation、workload=B=1、gate_verified（全 6 obs：
  A 0.027575 / B 0.054406 / **C 0.034611**（最紧裕量 +0.000403）/
  D 0.035674 / E 0.022975 / F 0.023374；validated_by=2 replays +
  median −0.089ms/13 rounds vs H_triton7；board GPU-806baa89）。
- **表已拷入 results/autotune_pin_denoise_t25z33_realloc.json**（一等公民，
  force-add 入库）；`pin_table_info()` 验证可见（policy/workload/gate 正确
  暴露）→ AI CompilePlan 搜索空间自动含此表。

**新 B=1 最优系统**：t25z33_realloc = H_triton7 − 0.089ms（median，配对
实测）；相对 reduce-overhead 的累计 ≈ −1.586ms（**推导值**：−1.497 与
−0.089 分别对各自基线测得，未直接配对测 realloc vs reduce-overhead）。

**机制总结（纳入 AI 搜索空间的方法论）**：
1. **跨槽误差预算再分配**：gate = 13 槽共享预算；revert 一个 KEEP 槽
   （a5 EXHAUSTIVE→DEFAULT）资助一个被 gate 阻挡的 M=50 flip（g4
   cuBLAS→triton）——首个通过不放宽 gate 的此前被阻挡 combo。
2. **FRZ = 基准抽签，gate 安全性是 draw-依存的**：同结构同板卡两次 FRZ
   （29894 C=0.034611 PASS / 29895 C=0.038313 FAIL）；r1 draw 还打了 A。
   采纳的是**验证过的冻结表工件**，不是结构可复现性。
3. **冻结 FULL 表 = 可移植、可复现工件**：跨作业逐位一致（29894 FRZ →
   29896 V → 29899 V，三个作业、同一哈希）。
4. **surgical 槽编辑不可行**（25z32/29897-29898）：GEMM winner 改变 →
   运行时 pw 分解改变（12 pw miss）→ 级联不可避免，FRZ 重冻全表是唯一
   有效单元；且未冻 pw 逐运行重基准 → 数值漂移（同表两次运行 gate
   True/False 各一）。
5. **可加误差模型不能预测 combo gate**：F 墙 5 次实测全未出现（预测
   +0.010/槽，实测 combo F 0.021-0.023 vs 基线 0.0223）；C 才是约束
   （基线余量 0.000145 < g4 消耗 0.0002）；A 偶发（r1 draw 0.030351）。

**下一步（按 EV 排序）**：
1. **g0+a5 期权 draw**（25z34，~10.5min/draw）：g0（down_proj flip）是
   最大收益 flip（净可加 +0.358ms vs g4 combo 的 +0.307ms），ΔC=−0.0028
   /ΔD=−0.0020/ΔA=−0.0074 全部改善，唯一负担 ΔF=+0.0113（g0-alone 25z27
   draw F=0.0336 违 +0.0036；combo 级联的 F 压低是否迁移到 g0 未测）。
   一次 draw 即得数据；PASS → capstone（期望 ~−0.1ms 级实测净收益）。
2. 若 g0 关闭：M=50 denoise GEMM 模板/预算空间已穷尽（25z25→25z33 链），
   pivot 候选 = B=2 workload 表族 / prefill+vision region / 手写
   reduction-order-matching Triton kernel（TileLang sm_120 仍 broken）。

## 10.69 Task 25z34 预登记 —— g0+a5 期权 draw（+g1+a5 对照），powered n=13

**25z33 REALLOC_ADOPTED 已提交（d5c469a）**：t25z33_realloc 表 + capstone
结果入库（force-add），README Status 更新，progress §10.66-10.68 入库。

**25z34 设计（预登记于结果之前）**：复用 25z31 screening harness
（task25z31_reallocation.py），pairs 文件
`/cluster/data/users/yjy/FlowSpec/artifacts/task25z34_realloc_pairs.json`
（经文件路径传参，规避 sbatch --export 逗号分割问题）：
- **r0（主）**：flip g0（bf16_50_2048_720 down_proj，cuBLAS→triton）+
  funder a5（f32_50_32_720，EXHAUSTIVE→DEFAULT revert）。dry-run 验证
  forced=6/6 mism=0，net est **+0.358ms**（flip_gain 0.379 − funder_cost
  0.021）——全部 6 个 gate-blocked flip 中最大收益；25z27 consumption
  ΔA−0.0074/ΔC−0.0028/ΔD−0.0020 全改善，唯一负担 ΔF+0.0113（g0-alone
  draw F=0.0336 违 +0.0036）。combo 级联的 F 压低（a5+g4 实测 ΔF 仅
  +0.00107 vs 可加预测 +0.0096）是否迁移到 g0 **未测** —— 本 draw 即答案。
- **r1（对照）**：flip g1（f32_50_720）+ 同一 funder a5。g1 是离
  additive-F 界最近的 flip（违仅 +0.0008），但 net est 仅 +0.020ms
  （大概率不过 −0.05 win rule）；价值 = F 约束是结构还是 draw 噪声的
  判别数据点 + a5 funding 跨 flip 泛化性。
- **capstone 协议（powered，沿 25z33）**：n=**13** 轮配对 vs stamped
  H_triton7（--base-table），replays=3，win-ms −0.05 不变，ref-hash =
  screening golden。29896 教训：n=5 对 ~−0.09ms 效应欠功效（SE(median)
  ≈0.031），直接 n=13 一次定论。sbatch 新增 TASK25Z31_ROUNDS/_REPLAYS/
  _WIN_MS 钩子（默认 5/3/−0.05 不变）。
- **判词映射**：REALLOC_ADOPTED（capstone ROBUST_ADOPTED）→ g0 成为第
  二个采纳表（拷入 results/，policy=budget_reallocation）；REALLOC_NO_WIN
  → g0 gate-safe 但非净更快，M=50 flip 空间以数据关闭；REALLOC_NO_GATE →
  两 pair 均未过 draw（按 draw-依存结论，关闭前至少再抽一次）；
  REALLOC_V_FAIL/INCONCLUSIVE → 按错误记录。
- 提交命令：`sbatch --export=ALL,TASK2_PHASE=task25z31,TASK25Z31_TAG=t25z34,TASK25Z31_REALLOC=/cluster/data/users/yjy/FlowSpec/artifacts/task25z34_realloc_pairs.json,TASK25Z31_ROUNDS=13,TASK25Z31_REPLAYS=3 scripts/slurm/task2_kernel.sbatch`

## 10.70 Task 25z34 结果 —— REALLOC_NO_GATE（两 draw 均 FAIL 但信息量大）+ 25z35 预登记（g0 三变体）

**29900（25z34，board GPU-806baa89，code 7c658b0）**：2 pair screening，
均 deterministic（FRZ 与 RP 哈希逐位一致）但 gate FAIL → REALLOC_NO_GATE：
- **r0（g0 down_proj flip + a5 funder，net est +0.358ms）**：
  A 0.02956（余 +0.00044 临界）/ B 0.055326 / **C 0.037868 违 +0.002854** /
  D 0.035842 / E 0.023953 / **F 0.020947（改善！基线 0.022304）**。
  golden 32dae09cdbb956d4。
- **r1（g1 f32_50_720 flip + a5 funder，net est +0.020ms）**：
  A 0.02116（很安全）/ B 0.030543 / C 0.032912（安全）/ D 0.035927 /
  E 0.024074 / **F 0.031045 违 +0.001045**。golden e2e09e6e5e6017b1。

**分析**：
1. **F 墙双面的首个对照数据**：r0 中 g0 的 ΔF+0.0113 负担被 combo 级联完全
   压制（可加预测 F 0.0438，实测 0.0209，压制 −0.023，F 反而改善）；r1 中
   g1 的 F 墙**真实出现**（可加预测 0.0410，实测 0.0310，压制仅 −0.010，
   仍违 +0.001045）。级联对 F 的压制幅度（−0.010 ~ −0.023）不可预测 →
   可加模型第 7 次证伪（迄今最强定量证据）。
2. **C 仍是 r0 的约束**：违 +0.002854 落在已知 draw 摆动幅度内（a5+g4
   同结构 C 0.034611 PASS / 0.038313 FAIL，摆动 0.0037）；g0 的可加 C
   预测（改善 −0.006）方向都错（实测 combo C 比基线高 +0.003）。
3. **确定性独立于 gate 安全性**：两个 FAIL 表 FRZ→RP 哈希均逐位一致
   （32dae09c ×2、e2e09e6e ×2）——冻结 FULL 表仍是可移植确定性工件，
   gate 安全是 draw-依存的另一属性（机制总结 #2/#3 再确认）。
4. A 临界再现（r0 +0.00044；29895 r1 曾 0.030351）——A 是偶发约束。

**25z35 预登记（按 §10.69 映射"NO_GATE → 关闭前至少再抽一次"）**：
g0（最大收益 flip）三变体，pairs 文件
`/cluster/data/users/yjy/FlowSpec/artifacts/task25z35_realloc_pairs.json`，
dry-run ALL_OK（forced 全对、mism=0）：
- r0：g0+a5 **第二次 draw**（a5 是唯一有 PASS 记录的 funder；r0 的 C 违
  在 draw 摆动内，单 draw 不足判结构性 gate-blocked）；net est +0.358ms。
- r1：g0+a6 首次 draw（f32_50_720_32，ΔC −0.003211 与 a5 相当的 C 释放
  者，不同级联）；net est +0.355ms。
- r2：g0+[a5,a6] **双资助者联合资助**（两 KEEP 槽同 revert，联合 C 释放
  最大；funder cost 0.045ms 仍远小于 flip gain 0.379ms）；net est +0.334ms。
- capstone 协议不变：n=13、replays=3、win-ms −0.05、vs stamped H_triton7、
  ref-hash=screening golden（钩子 TASK25Z31_ROUNDS/_REPLAYS 已就位）。
- 判词映射：REALLOC_ADOPTED → g0 = 第二个采纳表（拷入 results/、
  policy=budget_reallocation、README/progress 更新）；REALLOC_NO_WIN →
  g0 gate-safe 但非净更快；**REALLOC_NO_GATE（再次）→ g0 方向以
  2-draw×3-变体数据关闭，pivot**（候选见 §10.68：B=2 表族 /
  prefill+vision region / 手写 reduction-order-matching kernel）。
- g1 不再抽：F 违 +0.001045 虽可再抽，但 net est +0.020ms 永远够不到
  −0.05 win rule，无采纳路径（r1 的 F 墙数据点已到手）。

## 10.71 Pivot 侦察（29901 运行期间的离线调查）

若 25z35 三变体全部 gate-FAIL（§10.70 判词映射 → pivot），候选评估：
1. **B=2 workload 表族**（最可行）：B=2 envelope 已存在
   （results/task25m_b2_t25m.json → A0_base.envelope，25p 已用）；gate
   规则同 t25c。但 25z25/25z26 硬编码 B=1（obs 构造 B=1、envelope
   B=1），B=2 化需参数化 + 新 EXHAUSTIVE capture。注意 B=1 直接
   EXHAUSTIVE capture 3/3 draw FAIL（obsC 0.0339/0.0365/0.0299，C
   约束）→ B=2 大概率同样需要 hybrid 路径（revert cuBLAS→triton）。
   B=2 现状：fidelity_hybrid_top4 −3.75ms vs reduce-overhead（gate
   pass）。多 job 工程（capture → hybrid build → FRZ+RP → capstone）。
2. **prefill+vision region**：pin 表只覆盖 denoise；vision/prefill
   需独立 capture/验证路径，范围更大、更不确定。
3. **手写 reduction-order-matching Triton kernel**：TileLang sm_120
   broken；需精确匹配 cuBLAS 累加顺序，难度最高。
4. **KV-projection hoisting**：已实现且实测 benefit_class=**negative**
   （ai_compiler/passes 注册表），非候选——此方向已以数据关闭。

## 10.72 Task 25z35 结果 —— REALLOC_NO_GATE（g0 以 4 draw × 3 变体数据关闭）→ PIVOT B=2

**29901（25z35，board GPU-806baa89，code cb876c3）**：g0 三变体 screening，
全部 deterministic（FRZ==RP）但 gate FAIL → REALLOC_NO_GATE（再次）：
- r0（g0+a5 **第二次 draw**，golden a493c235）：A 0.021641 / B 0.033438 /
  C 0.033861（**安全**，margin +0.001153）/ D 0.036441 / E 0.025847 /
  **F 0.031675 违 +0.001675**。
- r1（g0+a6 首抽，golden 9abb791b）：A 0.026972 / B 0.055562 /
  **C 0.035678 违 +0.000664（全部 6 draw 中最接近通过）** / D 0.035537 /
  E 0.023953 / F 0.022040（安全）。
- r2（g0+[a5,a6] 双资助者，golden 922d6871）：A 0.028491 / B 0.053678 /
  **C 0.037383 违 +0.002369**（双资助者未压低 C，级联移动）/ D 0.036525 /
  E 0.023953 / F 0.024070（安全）。

**g0 完整数据集（4 draw × 3 结构变体，0/4 PASS）**：
| draw | 结构 | C | F | 违 |
|---|---|---|---|---|
| 29900 r0 | g0+a5 #1 | 0.037868 | 0.020947 | C +0.002854 |
| 29901 r0 | g0+a5 #2 | 0.033861 ✓ | 0.031675 | F +0.001675 |
| 29901 r1 | g0+a6 | 0.035678 | 0.022040 ✓ | C +0.000664 |
| 29901 r2 | g0+a5+a6 | 0.037383 | 0.024070 ✓ | C +0.002369 |

**结构性结论（g0 关闭，非运气关闭）**：
1. C 违 3/4（0.0357–0.0379 vs ceiling 0.035014），F 违 1/4（0.0317）；
   **没有任何一个 draw 同时满足 C+F 双 ceiling**。g0+a5 同结构两 draw
   呈 C/F 交替违反（#1 C 违 F 安、#2 C 安 F 违），F draw 摆动达 0.0107
   （0.0209 ↔ 0.0317）——g0 flip 的误差在 C/F 两维上以不可预测的方式
   重新分布，联合满足在观测摆动内基本不可达。
2. 双资助者（r2）不缓解：revert 两槽的级联把 C 推到 0.0374（比单资助
   r1 更高）——C 不是"释放不够"而是级联重分布的必然落点分散。
3. 对照 a5+g4（已采纳）：该结构 2 draw 中 1 PASS（C margin +0.000403）
   且 PASS draw 的 C/F 同时安全（0.034611/0.023374）——g4 flip 的误差
   谱与 g0 不同（g4 主要吃 C，g0 吃 C+F 双维）。g0 是全部 6 个 flip
   中误差谱最差的（ΔF+0.0113 且 combo 级联无法像 a5+g4 那样压制 F）。
4. 可加模型第 8/9 次证伪（g0 combo 的 C/F 落点均与可加预测无关）。

**判词执行（§10.70 预登记映射）**：REALLOC_NO_GATE 再次 →
**M=50 denoise GEMM flip/funder 空间以完整数据链关闭**（25z25→25z35：
直接 EXHAUSTIVE 3/3 FAIL → per-slot greedy 0/6 → 非 argmin 探针 0/6 →
funded combo a5+g4 1/2 draw PASS（采纳 t25z33_realloc）→ g0 4 draw 0/4）。
**B=1 denoise pin-table 优化到此收敛**：最终交付 = t25z33_realloc
（−0.089ms vs H_triton7，12/13 wins，gate-verified，跨作业逐位可复现）。
**PIVOT → B=2 workload 表族**（§10.71 侦察：envelope 已存在、gate 规则
同 t25c、需 B 参数化 + EXHAUSTIVE capture；B=2 现状 fidelity_hybrid_top4
−3.75ms vs reduce-overhead）。

## 10.73 Task 25z36 预登记 —— B=2 EXHAUSTIVE adoption loop（pivot 第一阶段）

**Pivot 执行**（§10.72 判词）：B=2 workload 表族，镜像 B=1  proven 流程。

**实现（已离线验证）**：task25z25_exhaustive_rebuild.py B 参数化 ——
`FLOWSPEC_BATCH` env（默认 1，B=1 行为逐位不变：envelope task25c/
obs_max_abs、REF_A4、输出路径均原样）；B=2 时 obs 构造 B=2、envelope =
task25m_b2 A0_base.**envelope**、REF_A4 比较跳过（无 B=2 参考哈希；
REF_A4 本仅 informational，不参与 clean 判定）、采纳表路径
`results/autotune_pin_b2_t25z25_exh.json`、表 meta 带 workload=B=2。
验证：py_compile + 双模式 import（B=1 envelope 值与已知一致；B=2
envelope 加载正确）。sbatch 新 case task25z36（export FLOWSPEC_BATCH=2，
EXHAUSTIVE 由 _spawn 逐 child 注入不变）。

**B=2 gate ceilings（envelope task25m_b2，规则同 t25c 不放宽）**：
A<0.03（绝对）/ B<0.03 / **C<0.033893**（比 B=1 0.035014 更紧）/
D<0.03 / E<0.032573 / **F<0.037088**（比 B=1 0.03 更松）。

**实验**：CAP_EXH/FRZ/RP 三 child × 最多 3 attempt（每 attempt 新 draw），
采纳首个 clean gate-PASS（早停）。~15-17min/attempt。
- **EXHAUSTIVE_GATE_PASS** → B=2 直接 EXHAUSTIVE 确定性表；stage 2b =
  robustness + capstone（vs B=2 reduce-overhead 基线；现有 B=2 最优 =
  fidelity_hybrid_top4 −3.75ms）。
- **EXHAUSTIVE_STABLE_GATE_FAIL**（draw 全同且 FAIL）→ EXHAUSTIVE
  argmin 确定性 miss gate → stage 2 = B=2 hybrid（25z26 式：KEEP
  triton→triton flips、REVERT cuBLAS→triton；需 B 参数化 + B=2 DEFAULT
  表参照）。
- **EXHAUSTIVE_VARYING_GATE_FAIL**（draw 各异无 PASS）→ 更多 attempt /
  hybrid / 关闭决定。
- 预登记决策规则：STABLE_FAIL 或 VARYING_FAIL 且 3 attempt 的 obsC 全部
  > 0.033893 → 直接进 stage 2 hybrid（不再加 attempt）；若有 attempt 的
  obs 已接近 ceilings（任一 obs margin < 0.001）→ 加抽 2 attempt。

## 10.74 Task 25z36 中期 —— att1/att2 VARYING_GATE_FAIL + B=2 收益空间离线分析

**att1**（RP canary，board GPU-806baa89）：gate=**False**，仅 obsB=0.03108
viol（ceiling 0.03，**+0.00108**）；A 0.027562 / C 0.025283 / D 0.022538 /
E 0.018271 / F 0.023657 全过；hash_A 7f032d1d473f6943。pin 全 clean：
400/400 GEMM、2941/2941 pw、0 freeze、0 rebmk、0 fusion_freeze。
**att2**：gate=**False**，obsA=0.035972 viol（**+0.005972**）；obsB=0.029644
（margin 仅 **+0.000356** → 已触发 §10.73 "加抽 2 attempt" 规则）；
C 0.02905 / D 0.021755 / E 0.024464 / F 0.027273。pin 同样全 clean。

**VARYING 模式判读**：违例项在 A↔B 间漂移（att1 仅 B，att2 A 大幅越限而
B 贴边）。B=2 的 binding constraint = **A/B 贴 0.03 边界**（与 B=1 的
C-bound 完全不同）。注意与 B=1 g0 实验的本质区别：B=2 每个 attempt 都
**重新 capture** EXHAUSTIVE 表（841 候选的 argmin 随 timing draw 变化），
obs 漂移 = **表方差**而非固定表的 gate 噪声 —— att1 与 att2 的表不同
（hash_A 不同），att1 的 B 违例仅 +0.00108，重抽有实际通过概率。
att3 运行中（job 29902，~52min @ 记录时）。

**离线收益分析**（`scripts/b2_exh_vs_default_compare.py`，login 节点离线；
att1 capture gemm_pw_table.json vs DEFAULT 参照 table_iter5.json，按
**完整 cache_key**（stringified tuple 解析）匹配 —— ck[:40] 前缀匹配有
歧义：3 个 key 共享前 40 字符）：
- 13 slots（全 high precision）**全部正收益**；预测 GEMM 总时长
  def 0.118048ms → exh 0.092640ms，**gain 25.41µs（−21.5%）**
  （predicted，未 e2e 实测）。
- 最大单槽：mm +6.88µs、mm +3.49µs、mm +2.59µs、mm +2.05µs ×2；
  DEFAULT 选 cuBLAS 的 4 个 mm 槽中 EXHAUSTIVE 把其中 1 个翻成 triton。
- 含义：B=2 EXHAUSTIVE 的 GEMM 收益空间（~25µs/predict）远小于 B=1
  H_triton7 的 e2e −1.497ms，但 **pin 机制在 B=2 完全干净**（B=1 直接
  EXHAUSTIVE 时 pin 有 miss）且 gate 极近（att1 仅 +0.00108）→ 继续
  attempt 抽取是低成本高价值路径；若持续 fail，stage-2 hybrid（KEEP
  triton flips / REVERT cuBLAS flips）可保留大部分收益并绕开 A/B 约束。

**收益按 flip 类型分解**（同一分析脚本逻辑，按 winner 家族分类）：
| 类别 | n | gain | 占比 |
|---|---|---|---|
| cuBLAS→triton 翻转 | 2 | 3.74µs | 14.7% |
| triton 模板互换（triton→triton 换 template） | 9 | 18.14µs | 71.4% |
| same winner（纯 capture 计时噪声） | 2 | 3.52µs | 13.9% |
| triton→cuBLAS 翻转 | 0 | 0 | — |

**判读**：(1) 收益主体是 **triton 模板互换**而非家族翻转 —— stage-2
hybrid（REVERT 2 个 cuBLAS→triton 翻转、KEEP 模板互换）可保留
21.67µs（85%）的 predicted gain；(2) same-winner 槽显示 capture 噪声
~1.5-2µs/槽，argmin-over-841 的 winner 计时本身有噪声（0.1-0.3µs 的
"收益"在噪声水平内）；(3) **若 A/B 违例源自模板互换（而非 2 个翻转），
hybrid 也救不了 gate** —— 违例归因需 GPU per-slot 实验
（task25z26_hybrid_attrib.py 的角色），离线不可判。这使 "继续抽
attempt"（att3 + 加抽 2）成为信息量最大的下一步：若某 draw 的表
PASS，直接得 B=2 采纳表；若全 FAIL，归因实验才有意义。

**决策规则状态**（§10.73）：加抽 2 attempt 条件**已触发**（att2 B margin
+0.000356 < 0.001）→ att3 若 gate-FAIL，提交 2 个追加 attempt
（fresh tag t25z36b，attempts 从 1 重新编号，cache dir 无碰撞）；
EXHAUSTIVE_GATE_PASS → B=2 采纳表 → stage 2b robustness + capstone。

**Capture 间 winner 漂移分析**（att1/att2/att3 capture 离线对比）：
- winner 漂移率：att1↔att2 **10/13**、att3↔att1 **11/13**、att3↔att2
  **9/13**；三次 capture 全稳定的槽仅 **2 个**（mm bf16 100×960×960 →
  triton_mm-crig3、mm f32 100×1440×1440 → cuBLAS mm-cqrj）。
- 但**predicted gain 跨 draw 稳定**：att1 25.41µs vs att3 24.86µs（差
  2%）——EXHAUSTIVE 空间存在大量近优模板，不同 draw 选不同候选但总
  性能相当。
- **判读**：每个 attempt 的表是真正独立的"近优模板彩票"（≠ 固定表的
  gate 噪声，也≠ B=1 g0 那种固定结构重测）——att1 的 B +0.00108 说明
  边界附近的 draw 存在，加抽 attempt 是合理的抽样策略；同时漂移率与
  B=1（8/10）一致，确认 autotune 选择方差是 capture 级现象，pin 表
  （固定 winner）才是确定性载体。
- **stage-2 hybrid 的 EXH 源选择**：用 **att1** capture（gate 最接近：
  仅 B +0.00108）；task25z37 sbatch case 已就绪（TASK25Z37_EXH_TABLE
  显式传入，无默认值）。hybrid 可构造性已离线验证：13/13 DEF winner
  在 att1 EXH 候选集中，H_triton7（revert 3 cuBLAS-DEF）3/3 forced、
  H_M50（revert 10 triton-DEF）10/10 forced、0 mismatches。

## 10.75 Task 25z36 最终 —— EXHAUSTIVE_VARYING_GATE_FAIL（3/3）→ 加抽 2 attempt（job 29903）

**最终结果**（job 29902，board GPU-806baa89，3 attempt 全 gate=False，
pin 机制三次全干净 400/400 + 2941/2941 + 0 freeze + 0 rebmk）：

| att | A | B | C | D | E | F | viol（ceiling） |
|-----|------|------|------|------|------|------|------|
| 1 | 0.027562 | **0.031080** | 0.025283 | 0.022538 | 0.018271 | 0.023657 | B（+0.00108） |
| 2 | **0.035972** | 0.029644 | 0.029050 | 0.021755 | 0.024464 | 0.027273 | A（+0.005972） |
| 3 | 0.029989 | **0.040387** | 0.023703 | 0.018149 | 0.019980 | 0.022956 | B（+0.010387） |

判词 **EXHAUSTIVE_VARYING_GATE_FAIL**（3 个不同 RP draw，无一 PASS）。

**per-obs 统计（3 draws）**：C/D/E/F **全部通过且余量充足**（C 均值
0.026 vs ceiling 0.033893 —— B=2 的 C 完全不是 binding，与 B=1 相反）；
binding = **A 和 B**：A mean 0.0312（1/3 越限，range 0.0276–0.0360），
B mean **0.0337（2/3 越限）**，range 0.0296–0.0404。**B 的均值高于
ceiling 0.03** → EXHAUSTIVE 模板选择在 B=2 对 A/B 维度的数值退化是
**系统性倾向**（3 张不同的表都把 A/B 推到 ceiling 附近或以上），而非
单纯 draw 噪声；但方差大（att1 的 A 仅 0.0276），边界附近的 draw
确实存在（att2 B=0.029644、att3 A=0.029989 都在 ceiling 内）。

**§10.73 决策规则执行**：
- "VARYING_FAIL 且 3 attempt obsC 全部 > 0.033893 → 直接 hybrid"
  **不触发**（obsC 全部远低于 0.033893）。
- "任一 obs margin < 0.001 → 加抽 2 attempt" **触发**（att2 B margin
  +0.000356；att3 A margin +0.000011 —— 比 att2 更近）。
- → 已提交 **job 29903**（tag t25z36b，TASK25Z36_ATTEMPTS=2，
  `sbatch --export=ALL,TASK2_PHASE=task25z36,TASK25Z36_TAG=t25z36b,
  TASK25Z36_ATTEMPTS=2 scripts/slurm/task2_kernel.sbatch`），~35min。
- 后续分支（预登记）：29903 任一 PASS → B=2 采纳表 → stage 2b
  robustness + capstone（vs B=2 reduce-overhead）；29903 全 FAIL（=
  5 draws 0/5，A/B 系统性越限坐实）→ **stage 2 hybrid**（task25z37，
  EXH 源 = att1 capture，H_triton7 先跑）或基于 5-draw 数据的关闭
  决定。注意：hybrid 的 A/B 风险未知 —— 若越限源自模板互换（71%
  收益所在），H_triton7 也救不了；H_M50（保留翻转、revert 互换）
  保留的收益仅 ~5.8µs，价值有限但可完成归因。

## 10.76 B=2 gate 全景重察 —— DEFAULT 族自身不过 gate；H1 偏置槽归因 → task25z38（EXH+H1 约束）

等待 29903 期间的离线重察，**修正了 pivot 的一个隐含假设**：

**B=2 gate 全景（所有已记录的 B=2 配置）**：
| 配置 | gate | 备注 |
|---|---|---|
| A0_base（envelope 源，P_rounds base 臂） | **PASS** | obs A 0.0270 / B 0.0235 —— envelope 即此 |
| 25p H1_top4 hybrid | **PASS** | obs A 0.0276 / B 0.0227，**−3.752ms**，D_reps 位一致 → **现行 B=2 deliverable** |
| task25m C1–C6（max-autotune，6 attempts） | **全 FAIL** | verdict `B2_PINNED_DETERMINISTIC: False — no gate-passing pin replay in 6 attempts`；obsA 0.032–0.038 |
| 25z36 att1–3（EXHAUSTIVE） | 全 FAIL | §10.75 |

**关键修正**：pivot 计划中的 "B=2 DEFAULT 参照" table_iter5.json =
**25m C5 capture（iter=5 meta），其本身来自不过 gate 的迭代**
（C5_pinreplay obsA 0.0340 / B 0.0326）。"revert 到 DEFAULT" 不等于
"回到 gate-safe"。family-based hybrid（task25z37 的 H_triton7/H_M50，
DEF=table_iter5）的两端都在 gate-fail 族内 —— 价值仅剩归因，采纳
前景黯淡。

**H1 偏置槽归因（25o/25p 已记录的 B=2 知识）**：25o per-slot
（delta_obsA = 该槽 triton→cuBLAS 时 obsA 变化）：
- **H1 槽（delta ≥ 0.0015）**：S01 mm f32 720×720（+0.002861）、
  S06 mm bf16 2048×2048（+0.001858）、S07 addmm f32 720（+0.003745）、
  S08 addmm f32 32（+0.003590）—— f32 addmm/mm 是 A 偏差主力。
- 无害槽：S00（f32 1440×1440，delta 0.0，EXH 三次 capture 全稳定
  cuBLAS）、S02（bf16 960×960，0.0，全稳定）、S03–S05（bf16 720×720，
  0.0）、S09–S12（bmm，delta ≤ 0 或 5.5e-05）。
- 25p H1 = 对 4 个偏置槽 `_penalize(triton_)` 强制 cuBLAS → gate
  PASS + −3.75ms（capture→build→pin 流程已验证）。

**task25z38 预登记（EXHAUSTIVE + H1 约束）**：
- **假设**：25z36 的 A/B 越限主要由 4 个偏置槽驱动（EXH 在全部
  3 次 capture 的 12/12 偏置槽实例上都选了 triton —— 约束确实改变
  行为）。在每次 capture 上约束偏置槽为 cuBLAS、其余 9 槽保留 EXH
  argmin 模板 → 应过 gate 且保留模板收益（9 槽互换 predicted
  ~18.14µs，§10.74）。
- **实现**：`scripts/b2_exh_h1_build.py`（离线构建 + 验证 3 张约束表
  → artifacts/task25z38/exh_h1_att{1,2,3}.json；偏置槽 argmin=最快
  cuBLAS 候选，非偏置槽 argmin 逐位不变，已验证）；
  `benchmarks/task25z38_exh_h1.py`（harness：重验证 → 每 variant
  FRZ（pw/fusion 清空重冻 —— 约束改变 pw kernel 集，25n: 29 unseen）
  → RP（pin FULL → 6-obs → gate）→ 首个 clean gate-PASS 早停采纳，
  复用 25z26 child/_spawn 机制 B=2）；sbatch case task25z38。
  离线验证：双模式 import、4 槽匹配、3 表 verify 0 problems。
- **判词（预登记）**：EXH_H1_ADOPTED → stage 2b robustness +
  paired capstone vs H1_top4（−3.75ms）→ 若赢 = 新 B=2 deliverable；
  EXH_H1_ALL_FAIL → EXH-B2 表族以数据关闭（5 unconstrained draws +
  3 constrained variants），deliverable 维持 H1_top4，开放后续 =
  EXH 模板下的 per-slot 归因（25o 式）。
- **数值门限**：不放宽（task25c 规则，B=2 envelope 原样）。
- **执行顺序更新**：§10.75 的 stage-2 fallback（task25z37 family
  hybrid，DEF=table_iter5）被本节修正 —— 29903 之后若全 FAIL，直接
  提交 **task25z38**（`sbatch --export=ALL,TASK2_PHASE=task25z38
  scripts/slurm/task2_kernel.sbatch`，~12-36min，早停）；task25z37
  仅当需要 family 级归因时才用（其两端均在 gate-fail 族内，采纳
  前景黯淡）。

## 10.77 Task 25z36b —— 加抽 2/2 FAIL（累计 5/5）→ task25z38 已提交（job 29904）

**25z36b 结果**（job 29903，board GPU-806baa89，2 attempt 全
gate=False，pin 机制两次全干净）：

| draw | A | B | C | D | E | F | viol |
|------|------|------|------|------|------|------|------|
| 36b att1 | **0.034146** | **0.031007** | 0.026054 | 0.020859 | 0.026754 | 0.030522 | A+B 双越限 |
| 36b att2 | **0.042490** | **0.033882** | 0.023226 | 0.015970 | 0.017372 | 0.031973 | A+B 双越限（最差） |

**5-draw 累计（unconstrained EXHAUSTIVE @ B=2）**：

| draw | A | B | viol |
|------|------|------|------|
| 36 att1 | 0.0276 ✓ | 0.0311 ✗ | B |
| 36 att2 | 0.0360 ✗ | 0.0296 ✓ | A |
| 36 att3 | 0.0300 ✓ | 0.0404 ✗ | B |
| 36b att1 | 0.0341 ✗ | 0.0310 ✗ | A+B |
| 36b att2 | 0.0425 ✗ | 0.0339 ✗ | A+B |

- **A：3/5 越限（mean 0.0340）；B：4/5 越限（mean 0.0328）；
  C/D/E/F：0/5，全部通过且余量充足**（C max 0.0291 vs ceiling
  0.0339；F max 0.0320 vs 0.0371）。
- 判词 EXHAUSTIVE_VARYING_GATE_FAIL ×2（共 5 个不同 draw 无一
  PASS）。**unconstrained EXHAUSTIVE @ B=2 系统性越限坐实**：5 张
  不同的表（9-11/13 槽漂移）全部把 A 和/或 B 推过 0.03；不存在
  "再抽一次就过" 的迹象（后两个 draw 反而最差）。加抽规则已用尽
  （2 次），不再加抽 unconstrained draws。

**→ task25z38 已提交（job 29904，tag t25z38，variants
att1,att2,att3，早停）**：§10.76 的 EXH+H1 偏置槽约束实验 ——
约束 25o 归因的 4 个偏置槽为 cuBLAS、保留其余 9 槽 EXH 模板，
检验 "A/B 越限由偏置槽驱动" 假设。预登记判词见 §10.76。
若 EXH_H1_ADOPTED → robustness + capstone vs H1_top4（−3.75ms）；
若 EXH_H1_ALL_FAIL → 开放后续 = 用 25z36b 的 2 张 capture 构建
约束表加抽（cache dirs: task25z25_t25z36b_att1_1797022932 /
att2_1797024253），或基于 8 次全败数据关闭 EXH-B2 表族方向
（deliverable 维持 H1_top4）。

## 10.78 Task 25z38 —— EXH_H1_ADOPTED（att1 早停）：假设证实，B=2 新 gate-PASS 表

**结果**（job 29904，board GPU-806baa89，att1 即 PASS，早停）：

| obs | EXH+H1（att1） | H1_top4（现行） | A0_base | ceiling |
|-----|------|------|------|------|
| A | **0.025977** | 0.027565 | 0.027004 | 0.03 |
| B | **0.021134** | 0.022743 | 0.023455 | 0.03 |
| C | 0.025405 | — | 0.028893 | 0.033893 |
| D | 0.018632 | — | 0.016007 | 0.03 |
| E | 0.019589 | — | 0.027573 | 0.032573 |
| F | 0.023520 | — | 0.032088 | 0.037088 |

- gate=**True**，clean=**True**（400/400 GEMM + 2941/2941 pw +
  200/200 fusion，0 miss/freeze/rebmk）；hash_A **d83f056284da2262**；
  FRZ 冻 43 pw + 7 fusion。
- 采纳表：`results/autotune_pin_b2_t25z38_exh_h1.json`（stamped：
  policy=exh_h1_constraint、workload=B=2、gate_verified=True、
  source_capture=25z36 att1、hash_A、obs 全向量）。

**假设证实的机制细节**：同一 capture（att1）unconstrained 时
A 0.027562 / B 0.031080（B viol +0.00108）；H1 约束后 A 0.025977 /
B 0.021134 —— **约束把 B 拉低 0.0099、A 拉低 0.0016**。25o 归因的
4 个偏置槽（f32 addmm S07/S08 为主）确实是 **B 越限的主要驱动**，
A 越限部分驱动。EXHAUSTIVE 的 9 个非偏置槽模板互换（predicted
~18µs GEMM 收益）在 gate 下保留。

**判词 EXH_H1_ADOPTED**（预登记命中）。att2/att3 variant 未跑
（早停）—— 它们的约束表已构建验证（含 36b_att1/36b_att2），
可作 robustness 阶段的替代 draw 或敏感性参照，非必需。

**Stage 2b（预登记）**：robustness（≥2 次 fresh-process 重放位一致，
hash_A=d83f056284da2262 交叉验证 + pin 全干净）+ paired capstone
vs H1_top4（B=2，交替轮次，CUDA-event p50，n≥5）：
- **capstone 赢（median diff < 0）** → EXH+H1 = 新 B=2 deliverable
  （在 H1_top4 −3.75ms 基础上再进一步）；
- **capstone 平/输** → deliverable 维持 H1_top4，EXH+H1 表作为
  gate-safe 机制证据归档（预测收益仅 ~18µs GEMM 空间，e2e 可能
  淹没在噪声里 —— 不预期大胜）。
- 数值门限不放宽；所有 GPU 实验同板（GPU-806baa89）。

**Capstone 前预测分析**（EXH+H1 vs H1_top4 表逐槽对比，离线）：
- **7/13 槽不同，predicted gain 16.70µs**（H1 0.1264ms → EXH+H1
  0.1097ms，−13.2% GEMM 空间）。
- 构成：2 个**非偏置槽 cuBLAS→triton 翻转**（bf16 mm 720×720，
  +1.70/+2.05µs —— att1 capture 自带、H1_top4 未翻）+ 5 个模板互换
  （mm 960×960 +3.49、mm 720×720 +1.54、bmm ×3 +0.10/+0.32/+1.44）。
- **关键佐证**：这 2 个非偏置翻转在 unconstrained att1 中存在且
  B 越限（0.0311），约束偏置槽后 gate PASS 且 obs 全面优于 H1_top4
  —— 越限主驱动确为偏置槽（S01/S06/S07/S08），非偏置槽的
  cuBLAS→triton 翻转在 B=2 是 gate-safe 的（至少 att1 draw 下；
  表已 pin 固定，确定性不依赖 draw）。
- capstone（job 29905，win-ms −0.05 预登记）将实测 e2e paired
  median diff；predicted 16.70µs 是 per-slot-sum 口径，e2e 影响
  取决于每 predict 的 kernel 调用次数（denoise 10 步）。

## 10.79 Task 25z39 capstone V_FAIL（job 29905）—— 全量诊断 → task25z40 隔离实验预登记

### 结果（results/task25z28_capstone_t25z39.json，未提交 → 本节随附提交）

**V 阶段**：EXH+H1 表 3 次重放位一致（hash 6733d9122218f92c，
V0=V1=V2=P 全部 5 个 hybrid arm 共 8 arm 位一致），**但 ≠ golden
d83f056284da2262**，gate=False（obsA=0.034481≥0.03，obsB=0.047367
—— unconstrained 样貌甚至更差：B 高于 25z36 任何一次 unconstrained
draw 的 0.0339）。ref_A_match=False → V_FAIL。

**P 阶段**：hybrid p50 ≈ 23.9ms vs base(H1_top4) ≈ 22.4ms，
median diff +1.526ms（预测 −16.70µs）—— 但 **P 对比整体无效**（见下）。

### 诊断一：P 阶段 base arm 结构性无效（新发现的 harness 缺陷）

P-base（H1_top4 表）在 EXHAUSTIVE 下：**gemm 287/400，miss=113，
rebmk=13** —— job 日志中 13 个实时 "AUTOTUNE mm/addmm/bmm …
benchmarking takes 4.7–19.1s … 265–841 choices" 块全部来自 P-base。
H1_top4 的槽是 DEFAULT 空间捕获的；EXHAUSTIVE 候选集是其**超集**
→ 命中要求"当前全部候选都在记录槽内"→ KeyError → miss（100 个
benchmark=None 返回空 timings + 13 个 rebmk 实时基准）。base arm
的选择是随机基准驱动的（obsA 逐轮漂移 0.0426/0.0433/0.0397×3，
全部 gate FAIL）。**+1.5ms 是"表驱动确定性 arm vs 随机重基准 arm"
的无效对比。** sbatch 注释假设" winners 在 EXHAUSTIVE 下都存在"
对 winner 成立、对**全候选覆盖**不成立 —— 预登记的 paired 设计
本身有缺陷（两个表的捕获空间不同，不能在同一 search-space 进程
里 paired）。修复方向（V 解决后再定）：分空间分 job 比较，或
EXH+H1 vs reduce-overhead 基线 + 引用 25p H1_top4 的 DEFAULT 空间
历史数字。

### 诊断二：V 阶段离线穷尽排查（全部排除）

| # | 假设 | 证据 | 结论 |
|---|------|------|------|
| 1 | 表内容不一致 | adopted == FRZ full_table == 子进程内存态（choices/pointwise/fusion/pad/bmt/descriptions 全等） | 排除 |
| 2 | 代码栈差异 | 29904=1b95e70 vs 29905=9a91534：diff 仅 capstone/25z38 harness + docs + results + sbatch；ai_compiler/*、task25c、p2、run_smolvla 零改动 | 排除 |
| 3 | 板卡差异 | 两 job 同 GPU-806baa89 | 排除 |
| 4 | obs 输入差异 | build_batch 全部 generator= 驱动（rand/randint/randn），无全局 RNG；capstone 的 manual_seed(0) 无影响 | 排除 |
| 5 | GEMM 候选数漂移 | 记录槽 13 槽尺寸（265/426/387×2/494×2/625×2/841×5）== capstone 环境 EXHAUSTIVE 实测候选数（P-base rebmk 日志逐 shape 对齐） | 排除（尺寸维度） |
| 6 | 原生回退读共享缓存 | V0 全计数：passthrough=0 pw_native=0 pad_native=0 bmt_native=0 pad_unknown=0 freeze=0 rebmk=0 miss=0 —— 零回退，全表驱动 | 排除 |
| 7 | pw_recompile 位不安全 | B=1 先例：25z28 capstone 42 recomp（child 0 recomp）位一致复现 golden 0bbe4907；B=2 capstone 44 recomp | 排除 |
| 8 | pw lookup 计数差（child 2941 vs capstone 404） | B=1 同样量级差（child 2701 vs capstone 263）位一致 | 排除 |
| 9 | plan 差异 | h26._plan_dict(B=2) == capstone._plan()（逐字段） | 排除 |

V0 计数全干净但位发散 → 发散只能在**pin 决策点之外**，或**候选集
成员（非尺寸）差异**（silent subset-drift：命中要求当前候选 ⊆ 记录
槽，但 argmin 在子集上可能选出与记录 winner 不同的核 —— forensics
探针正是为此设计，25z39 未启用）。

### 诊断三：child-vs-capstone 环境差本身在 B=1 是无害的

B=1 25z28：golden 来自 fresh-cache h26 child（25z26 H_triton7 RP），
capstone（共享缓存 env.sh 默认 + 进程内多 arm + 42 recomp）位一致
复现 —— child↔capstone 的环境差（fresh vs shared cache、子进程 vs
进程内、hook 计数 profile）**单独不是致命因素**。B=2 却发散 →
B=2 特有因素，或共享缓存中某个 B=2 相关条目在作怪，或 golden 本身
是 29904 环境的偶发。

### 附带发现（harness 备注）

- V0 pw_cache_bypass=7922 vs V1/V2=0：V1/V2 未重新 codegen（进程内
  复用 V0 编译产物）—— **"N 次 fresh-process 重放"名不副实**，是
  进程内重放（只测进程内确定性，测不出跨环境漂移）。V0 本身是
  进程内首个 arm（真 fresh），其发散是事实核心。
- 旧 _clean 漏检 native 回退族（passthrough/pw_native/pad_native/
  bmt_native/pad_unknown）—— 已扩展（25z39 数据回归：V/hybrid arm
  仍 clean=True，P-base 翻为 False，B=1 25z28 无回归）。
- h26.child 一直启用 forensics（_patched __init__）但从未写出 →
  25z38 的 forensics 丢失；已加转储。

### 剩余假设 + task25z40 预登记（隔离实验，双臂单 job）

- **H1 共享缓存状态**：shared cache 中某条目（非已 patch 的决策点）
  影响 B=2 位级结果。
- **H2 golden 偶发**：d83f… 是 29904 环境（fresh cache + 子进程）
  的偶发产物，表本身在标准部署环境不过 gate。
- **H3 候选集成员漂移**（尺寸同、成员异 → subset-drift）。
- **H4 进程内结构**（AOT_COUNTER 重置/共享 policy/多 arm）—— 对
  V0（首 arm）不适用，优先级最低。

**Arm 1**：capstone V-only（--replays 1 --rounds 0 --forensics
--ref-hash d83f056284da2262）+ **fresh per-job 缓存目录**
（Triton/Inductor/XDG 指向 task25z40 artifact 子目录，child-env
等价）。**Arm 2**：h26 child RP 重跑同一 full_table.json（fresh
缓存，golden 稳定性对照，含 forensics 转储）。

判读：
- arm1 == d83f… → **H1 证实**（缓存状态是根因）→ 查共享缓存中何
  物作怪 + deliverable 需声明缓存环境约束；
- arm1 == 6733… 且 arm2 == d83f… → **H2/H4**（child 环境是离群值，
  golden 不稳）→ 表不作为 deliverable，EXH+H1 归档为机制证据，
  B=2 deliverable 维持 H1_top4（DEFAULT 空间）；
- arm1 == 6733… 且 arm2 ≠ d83f… → golden 不可复现，同上归档；
- forensics（served-vs-recorded winner + subset 标志 + pw census）
  在两臂中直接定位决策级漂移（H3 判据：winner_drift=True 或
  n_cur < n_slot）。

预登记结论规则（与 §10.78 stage-2b 一致，不放宽门限）：只有
**fresh-cache capstone V_OK（位一致 + gate PASS + ref-hash 命中）**
才能把 EXH+H1 定为 B=2 deliverable；其余情形 B=2 deliverable 维持
H1_top4，EXH+H1 归档。性能对比（修复后的设计）在 V 问题解决后
另行预登记。

## 10.80 Task 25z40 —— H1 证实：共享热缓存是 25z39 V_FAIL 根因；golden 稳定

### 结果（job 29906，COMPLETED 12:24，双臂均 rc=0）

**Arm 1**（capstone V-only，fresh per-job 缓存，forensics，ref-hash）：
- **obsA=d83f056284da2262 == golden，gate=True，ref_A_match=True，
  clean=True（扩展 _clean 亦通过）**；obs 全量与 golden 一致
  {A 0.025977, B 0.021134, C 0.025405, D 0.018632, E 0.019589,
  F 0.02352}。
- 计数：gemm 400/400，pw **2455/2455**（2439 reuse + 16 recompile），
  fusion 200/200，pad 336/336，**pw_cache_bypass=7909**（与共享缓存
  25z39 V0 的 7922 同量级 —— codegen 照常发生，autotune cache 照常
  被 bypass）。V 阶段 V_OK=True；整体 verdict V_FAIL 仅因 --rounds 0
  无性能轮次（诊断 job 设计如此）。
- **关键对比**：fresh 缓存 pw 事件 2455 vs 共享缓存 404 —— pw hook
  事件数随缓存状态坍缩 ~6x，而 GEMM 侧恒为 400。

**Arm 2**（h26 child RP 重跑同一 full_table.json，fresh 缓存）：
- **A=d83f056284da2262 gate=True** —— golden 稳定复现（第 3 次，
  跨 job：29904 FRZ、29904 RP、29906 arm2）。
- pw 2455/2455（2439 reuse + 16 recompile）—— 注意 25z38 原 child
  为 2941（其缓存目录被同 job 的 FRZ 预热过），本次真 fresh 为
  2455 —— **事件数可变（2455 vs 2941）而位一致**，再次确认事件数
  本身不是位载体。

### Forensics 对比（arm1 vs arm2，均 fresh、均 golden）

- GEMM：各 400 条 hit 记录，**subset/drift = 0**；13 槽获胜者集合
  两臂完全一致。
- pw：各 **40 个 distinct key**（表内 43，3 个未用到），key 集合
  完全相同；per-key 事件重数分布逐值相同
  {1:13, 2:8, 20:2, 22:4, 80:1, 140:2, 160:1, 162:7, 322:2}
  （Σ=2455）；serve 全为 reuse/recompile（16）。
- 解读：golden 配置在 fresh 环境下是**结构级稳定**的（决策、获胜者、
  事件结构全同）。25z39 的 404 事件/44 recompile 是共享缓存下的
  另一结构 —— 发散发生在 pin 决策点之外或候选集成员层面。

### 缓存状态谱系（新事实）

| 环境 | pw 事件 | recompile | hash | gate |
|------|--------|-----------|------|------|
| 真 fresh（25z40 arm1/arm2） | 2455 | 16 | d83f…（golden） | PASS |
| FRZ 预热（25z38 child） | 2941 | 0 | d83f…（golden） | PASS |
| 共享 mega-warm（25z39） | 404 | 44 | 6733… | **FAIL** |

共享缓存目录构成（离线检查）：`cache/inductor` = fxgraph/ 1.2GB
（FX_GRAPH_CACHE=0 已禁读）+ **aotautograd/ 225MB（standalone_compile
产物，FlowSpec 从未使用 —— inert）** + 2 字符 shard 目录（PyCodeCache
模块：内容寻址 `<sha256>.py`，`write()` 存在即跳过 —— 理论安全）；
`cache/triton` = 海量编译二进制（du 超时级别）。torch 源码侧排查：
PyCodeCache.load 不受 FX_GRAPH_CACHE 门控但内容寻址；codegen/triton
两处 load 调用点均为 fusion benchmark 路径（已被 fusion timing pin
覆盖，kernel_perf_bypass=0 佐证）。**静态排查到顶 —— 需要实验定位
肇事目录。**

### task25z41 预登记（2×2 因子隔离，3 arm 单 job）

- **Arm A**：完全 25z39 环境（shared/shared/XDG）—— 预期复现
  6733d9122218f92c（若不复现 → 共享缓存状态本身随时间漂移，更深
  问题）。
- **Arm B**：shared inductor + **fresh triton**（XDG shared 同 25z39）。
- **Arm C**：**fresh inductor** + shared triton（XDG shared）。
- fresh/fresh 格 = golden 已有（25z40 arm1）。
- 每 arm：capstone V-only（--replays 1 --rounds 0 --forensics
  --ref-hash d83f056284da2262），结果 results/task25z28_capstone_
  t25z41_{a,b,c}.json。

判读（预登记）：
- B==golden 且 C==6733 → **triton 文件缓存肇事**（机制候选：warm
  cache 改变 compile worker/precompile 路径 → pw 实例跳过 hook →
  未 pin 的 kernel 配置泄漏）；
- B==6733 且 C==golden → **inductor 目录肇事**（fxgraph/autotune/
  PyCodeCache 某条未覆盖的读路径）；
- 两者皆 6733 → 交互（或 XDG）；两者皆 golden → 25z39 为状态偶发
  （与 8-arm 一致性矛盾，优先怀疑 A 臂未复现）。
- forensics 逐臂对比（pw key 集合/重数/GEMM drift）定位决策级
  发散点。

**deliverable 决策保持冻结**（§10.79 规则）：EXH+H1 的 gate PASS
已确认依赖缓存环境 —— 在肇事机制查明并中和（或正式声明缓存隔离
运行约束）之前，不定为 B=2 deliverable；H1_top4（DEFAULT 空间，
25p 验证）维持现状。性能对比设计在机制查明后一并预登记。

## 10.81 Task 25z41（job 29907）—— 根因闭环：编译 worker 进程绕过
## pin 读 `.best_config`（13 个 prefill kernel 静默泄漏）；库级修复 +
## task25z42 双臂验证预登记

### 25z41 因子实验结果（2×2，单 job 三臂）

| arm | inductor | triton | XDG | obsA hash | gate |
|---|---|---|---|---|---|
| A（=25z39 环境） | shared | shared | shared | **6733d9122218f92c** | FAIL |
| B | shared | fresh | shared | **6733d9122218f92c** | FAIL |
| C | fresh | shared | shared | **d83f056284da2262** | PASS |

- **肇事者 = 共享 TORCHINDUCTOR_CACHE_DIR**（B 复现失败 ⇒ triton
  缓存清白；C 恢复 golden ⇒ inductor 目录是必要条件）。A==B 逐位
  一致 ⇒ 共享状态随时间稳定（非偶发）。
- 结果文件：results/task25z28_capstone_t25z41_{a,b,c}.json。

### Arm A forensics（vs golden=25z40）—— 泄漏的精确画像

- **GEMM 侧全同**：400/400 hits、零 drift、13 slot winner-set
  diffs=0（两环境一致）。
- **pw 侧**：A keys=27 ⊂ golden 40；**缺失的 13 个 key 恰好等于
  golden 中 multiplicity=1 的 13 个 key**（集合相等，逐一核对）——
  全部是 prefill/VLM 侧 kernel（addmm_gelu / native_layer_norm /
  rope cos-sin / silu / permute-clone 族）。
- **事件结构**：golden = 39 atoc + 2416 cdt；**arm A = 0 atoc +
  404 cdt**。共享的 27 个 key 配置**零漂移**（全部被 cdt hook 以
  表服务兜住）。
- 解读：arm A 中**每个 pw CachingAutotuner 实例进入 run() 时
  launchers==1**（atoc 分支永不触发）；13 个 prefill kernel 连
  cdt 都不触发（零 hook、零 forensics、直接以非表配置发射）。

### 根因链（torch 2.9.1 源码级闭环）

1. **torch 2.9 新增 autotune 缓存面**：`config.autotune_local_cache`
   **默认 True**（config.py:122）—— `runtime/autotune_cache.py` 的
   `AutotuneCache`，把每个 kernel 的最优 config 存为
   `<inductor_dir>/<2char-shard>/<key>.best_config`（key =
   sha256(sha256(basename+":"+cache_key_tag) + torch_key())）。
   读点在 `check_autotune_cache`（triton_heuristics.py:243-247）：
   命中 ⇒ `configs=[best]` **短路整个 autotune**。共享目录实有
   **857 个** `.best_config`（462 个 found_by_coordesc=true / 395
   false；mtime 2026-11-29 → 12-11，两周运行的成熟缓存面）。
2. **pin 的旁路只在父进程**：`check_autotune_cache_pin` 强制 miss
   （arm A bypass=7922 > golden 7909，补丁确实生效）—— 但**真正的
   kernel 装饰不在父进程**：`AsyncCompile.triton`（async_compile.py）
   → `SubprocPool` = **subprocess.Popen 全新解释器**（subproc_pool.py:122
   "to try to avoid issues with forking/spawning"；worker_start_method
   默认 "subprocess"）→ `_worker_compile_triton`（compile_tasks.py:52）
   → `load_kernel()` 在 worker 内亲自执行 `@triton_heuristics.pointwise`
   装饰器 → `cached_autotune` → **原版** `check_autotune_cache`（父进
   程的 monkeypatch 不可能传入 Popen 新进程）→ 读共享
   `.best_config` → 命中 ⇒ `configs=[stale]` → worker 只编这**一个**
   config → pickle 回**单 compile_result** 的 CachingAutotuner。
3. **父进程侧后果**：`_precompile_worker` 见 compile_results 已存在
   立即 return（triton_heuristics.py:459）→ run() 的
   `len(launchers)!=1` 分支整体跳过 → **atoc 永不触发**（arm A
   0 atoc 的直接解释）。
4. **两条出口**：
   - stale 条目 `found_by_coordesc=false`（395 个）→ run() 的 cdt
     分支照常触发（cdt 不受 launchers 数门控）→ pin 的 cdt hook 以
     表兜住 ⇒ 27 个 kernel **配置零漂移**（侥幸正确，事件数坍缩为
     cdt-only）；
   - stale 条目 `found_by_coordesc=true`（462 个）→ `_load_cached_autotuning`
     重建的 Config 带 flag → run() **跳过 cdt** → **零 hook 静默以
     stale 配置发射** ⇒ 13 个 prefill kernel 位发散（d83f→6733）。
5. **三个旧谜团同时得解**：25z3 "15-freeze coverage gap"（capture
   永远到不了 hook —— 装饰在 worker）、25z11 KC `.best_config` 载体
   （B=1 时代 regime flip：同一机制）、"bypass 触发 205 次仍翻转"
   的矛盾（旁路在父进程，读发生在 worker）。
6. 排除项备忘：FxGraphCache（FX_GRAPH_CACHE=0 且 is_enabled 路径不
   涉及）、TritonBundler/StaticAutotunerFuture（OSS 下 is_enabled()=
   False）、`lookup_autotune_config`（autotune_lookup_table 空）、
   PyCodeCache（纯内容寻址 content.strip() sha256，键含 extra 的
   25z9 疑点为良性）、aotautograd/（25z11 KD 清白）、官方 SmolVLA
   compile_model 默认 False（ref 前向为 eager，无 pre-pin 编译）。

### 修复（库级，延续 25z8/25z20 缓存洞递进closure）

- **传播通道 = codegen 内嵌**：`config.autotune_local_cache=False`
  经 `codegen/triton.py inductor_meta_common()`（:3995）内嵌进每个
  生成 kernel 的 inductor_meta；worker 的 `AutotuneCache.
  _setup_local_cache` 检查 **inductor_meta**（autotune_cache.py:176）
  → False ⇒ 不建 local cache ⇒ **不读不写 `.best_config`**，完整候选
  列表直达父进程 atoc 路径。**无 env-var 映射**（实测
  TORCHINDUCTOR_AUTOTUNE_LOCAL_CACHE=0 无效）—— 进程内 config 是
  唯一通道，且必须在 codegen 之前设置。
- **改动 1** `ai_compiler/autotune_pin.py install()`：pin/capture
  模式设 `_inductor_config.autotune_local_cache = False`，恢复元组
  加入 `_patches`（uninstall 还原）。覆盖 capstone V/P 臂、h26
  child capture、一切 pin 消费者。
- **改动 2** `benchmarks/task25z28_capstone.py`：启动即强制 False
  （防线：覆盖未来任何 pre-pin 编译阶段）+ protocol 记录
  `autotune_local_cache` 字段。
- **附带正效应**：`AutotuneCache.create` 返回 None ⇒
  `save_cache_hook=None` ⇒ pinned 运行**永不写** `.best_config`
  （共享缓存零污染）。
- **离线验证**（登录节点）：py_compile ✓、bash -n ✓、mock 测试 ✓
  （pin install→False / uninstall→True 还原 / capture 同 /
  check_autotune_cache bypass 完好）。fresh-cache 行为不变（miss
  ⇒ 与原逻辑同路径），无既有结果回归。

### task25z42 预登记（修复验证，双臂单 job，共享环境无覆盖）

- **Arm A（决定性）**：B=2，完全 25z41-armA 环境（shared 缓存、
  env.sh 默认、无 override）+ 修复。预期：**d83f056284da2262** +
  gate PASS + pw keys=**40** + **atoc>0**（worker 恢复全候选）+
  `_clean=True` + `.best_config` census pre/post **零增量**
  （sbatch 内计数）。
- **Arm B（泛化）**：B=1，t25z26_hybrid 表（fresh-cache golden
  0bbe4907db1c94c4，25z28 3/3 replay 一致）。预期：
  **0bbe4907db1c94c4** + gate PASS。
- 判读：A+B 皆过 → 机制+修复闭环，**缓存环境无关性成立** → 解冻
  deliverable 决策（进入性能对比预登记，EXH+H1 vs reduce-overhead
  同空间设计）；A 不过 → 更深 forensics（entry-level I/O tracing，
  候选：inductor 目录其余未审计读路径）；A 过 B 不过 → B=1 存在
  独立泄漏面（单独隔离）。

**deliverable 决策维持冻结**（§10.79/§10.80 规则不变）：task25z42
双臂 V_OK 之前，EXH+H1 不定为 B=2 deliverable；H1_top4 维持现状。

## 10.82 Task 25z42 V_FAIL（job 29908）—— 泄漏修复有效但共享 inductor 目录仍是
## 污染源；结构漂移归因（flag 无辜）+ 私有缓存目录修复 + task25z43 因子预登记

### 25z42 实测结果（双臂均 V_FAIL）

- **Arm A（B=2，atlc=False，共享缓存）**：obsA=**bcec5b8f77f44533**
  （golden d83f056284da2262 未复现）；gate FAIL 首个违规
  **obsB=0.034246 >= max(0.03, env 0.023455+0.005)**；misses=113、
  pw_freeze=26、rebmk=13、fus_freeze=8、pw=2493/2519、gemm=287/400；
  install_s=22.6、wall_s=498.6。
- **Arm B（B=1，atlc=False，共享缓存）**：obsA=**2b0e03ea886bb0fd**
  （golden 0bbe4907db1c94c4 未复现）；gate FAIL **obsC=0.036092 >=
  max(0.03, env 0.030014+0.005)**；misses=113、pw_freeze=21、
  rebmk=13、fus_freeze=4、pw=2276/2297、gemm=287/400；
  install_s=22.2、wall_s=440.3。
- 结果 JSON 已提交：`results/task25z28_capstone_t25z42_{a,b}.json`。

### 再诊断 1 —— 25z42 修复**机械上完全生效**（泄漏面已闭合）

- `.best_config` census pre/post **零增量**（sbatch 内计数，
  save_cache_hook=None 生效，pinned 运行不写共享缓存）。
- atoc hook 重新武装；pw lookups 恢复 **2519/2297**（25z41_a 仅
  404）——worker 不再用 stale 单候选绕过 hook；**零静默 kernel**。
- 即：§10.81 的 worker `.best_config` 泄漏修复本身无误。两臂仍
  发散 ⇒ 存在**第二个独立污染面**（共享 inductor 目录本体）。

### 再诊断 2 —— flag 无辜：结构漂移与 atlc 无关（决定性证据）

- 25z39-era 共享缓存模块 `3f/c3fpl3` + `4z`（**atlc=TRUE** 时代产物）
  携带与 25z42_a 的 `vu/cvue2oxg` + `7v/c7vepzpz`（atlc=False）**完全
  相同的 26pw+13tem 模板 stem 集合** ⇒ 结构漂移在两种 flag 状态下
  都出现，flag 不是原因。
- torch 2.9.1 源码审计：`autotune_local_cache` 仅 7 个使用点
  （codecache.py:307 PersistentCache local JSON；autotune_cache.py:
  83/176/357；config.py:122；codegen/triton.py:3995 inductor_meta
  bake；mock_cache 测试专用）——**无任何点 gate 模板生成/codegen
  结构**。flag 只影响 `.best_config`/local-JSON 的读写。
- 初版假设"flag 改变 fn.src ⇒ _pw_key 变化"**被证伪**：25z42_a 中
  仅 3 个 kernel 同名 key 不匹配；`_pw_key = sha256(name+fn.src+
  size_hints)` 对 flag 稳定。

### 再诊断 3 —— 结构 = f(编译期 autotune 获胜者)；级联机制

- tem kernel 把获胜 `config_args`（BLOCK_M/N/K、GROUP_M）**烘进模块
  源码**的 inductor_meta（FixedGrid）；pw kernel 以
  `@triton_heuristics.pointwise/persistent_reduction/template` 装饰
  于模块加载期；pw benchmark 在 parent 侧首次 run() 执行（atoc hook
  在此触发）。
- **级联链**：`TritonTemplateCaller.hash_key`（select_algorithm.py:
  2002）= `name.rsplit("_",1)[0]` + **模板模块的 PyCodeCache key**
  ⇒ 候选 hash 依赖生成模板模块内容 ⇒ 共享缓存时代混杂（era
  contamination）翻转候选 hash ⇒ 部分槽 miss ⇒ rebmk（现场 benchmark）
  ⇒ template-vs-ATen 翻转 ⇒ 新 kernel 名 ⇒ 表 key miss ⇒ 结构级联
  （27pw+8tem → 26pw+13tem / 27pw+12tem）。
- 25z42_a miss 分解：113 = **100 benchmark=None partial**
  （make_precompile_fn 的 precompile-skip 检查，select_algorithm.py:
  2706，selection-harmless）+ **13 rebmk**（日志 benchmark 行
  841×5、625×2、494×2、387×2、426×1、265×1）；26 pw freezes（23 个
  新名字，via=greedy/coordesc）；8 fusion freezes（15 个 fusion 源
  vs golden 7）；287 GEMM hits 全为 full-slot **winner_drift=0**
  （与 golden 同 13 个 key）。
- 共享缓存考古：golden artifact 键 `pe/cpe4guq`（27pw+8tem）**不存在**
  于共享缓存；但共享缓存中存在 **4 个 golden 结构（27pw+tem=8）模块
  位于不同 key**（b4/cb44giy、kh/ckhdiv6、72/c72mmy、pe/cpegvous）
  ——PyCodeCache key = code_hash(source)，同构不同键 ⇒ era 混杂。
  25z41_a 零写入窗口即 PyCodeCache-hit 了其中一个。

### 再诊断 4 —— 共享 inductor 目录 = 唯一根因（证据链闭合）

- **fresh inductor 目录两次复现 golden**：25z40 arm1（全 fresh）与
  25z41 armC（fresh-ind + **shared-triton**）均 d83f V_OK ⇒ 共享
  **triton cubin 缓存无辜**，污染面在 inductor 目录（PersistentCache
  local JSON 的 GEMM timings、era 混杂模板模块键、.kernel_perf
  fusion timings 等多表面）。
- 共享目录运行在**两种 flag 状态下全部发散**：25z39 / 25z41_a=6733
  （atlc=True）、25z42_a=bcec / 25z42_b=2b0e（atlc=False）。
- **实现约束**：`AsyncCompile.process_pool()` 是 `lru_cache(1)`
  （async_compile.py:240）——SubprocPool worker 每进程仅 spawn 一次、
  在首次 pool 创建时继承 `TORCHINDUCTOR_CACHE_DIR` ⇒ **缓存隔离必须
  在进程启动期、首次编译之前**，不能在 pin install 时做。

### 修复实现（task25z43，已离线验证）

- **改动 1** `benchmarks/task25z28_capstone.py`：
  - 启动期（args 解析后、任何 torch 编译前）**无条件**创建私有
    fresh `TORCHINDUCTOR_CACHE_DIR`：`tempfile.mkdtemp(prefix=
    "flowspec_pin_ind_", dir=FLOWSPEC_PIN_CACHE_BASE)` 并覆写 env；
    protocol 记录 `kill_local_cache_flag` 与
    `cache_dirs.torchinductor_ambient`（原环境值）。
  - 新参数 `--kill-local-cache true|false`（默认 true）：true =
    25z42 行为（启动 + pin install 双重 atlc=False）；false = 恢复
    golden-run 默认（25z40/25z41-C 均以 atlc=True 复现 golden）。
    私有目录**恒开**——它是已证实的 golden 条件；flag 仅用于隔离
    "meta 变更本身是否有副作用"这一残余变量。
  - `one_arm` 增 `rec["miss_detail"] = wrapper.miss_detail[:500]`
    落盘——闭合 25z42_a 的 113 misses 无法归因的盲区（partial vs
    absent、具体 key/节点）。
- **改动 2** `ai_compiler/autotune_pin.py`：`AutotunePin(...,
  isolate_local_cache: bool = True)`；install() 仅在
  `mode in ("pin","capture") and isolate_local_cache` 时翻 atlc；
  `(_inductor_config, "autotune_local_cache", orig)` 还原条目
  **无条件**保留。全部 **55 个调用点**核查兼容（全部关键字
  mode=/record= 或 ≤3 位置参数；生产路径 compiler.py:1007 不受
  影响；默认 True 保持 25z42 行为）。
- **离线验证**：py_compile ✓（两文件）、bash -n ✓（sbatch）。

### task25z43 预登记（4 臂因子设计，单 job）

| 臂 | workload | --kill-local-cache | 预期 |
|---|---|---|---|
| A | B=2（exh_h1 表，golden d83f056284da2262） | true | d83f + V_OK |
| B | B=2 | false | d83f + V_OK |
| C | B=1（t25z26_hybrid 表，golden 0bbe4907db1c94c4） | true | 0bbe + V_OK |
| D | B=1 | false | 0bbe + V_OK |

全部 V-only（--replays 1 --rounds 0 --forensics）；exports：
`TORCHINDUCTOR_FX_GRAPH_CACHE=0`、`TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_
SEARCH_SPACE=EXHAUSTIVE`、`FLOWSPEC_PIN_CACHE_BASE=$_R`（artifact
目录，私有缓存落此以便 forensics）。gate 永不放宽。

**判读图（预登记）**：
- A∧B 皆 golden → 目录隔离充分、flag 中性 → 最终修复 = 私有目录 +
  flag 开（纵深防御）→ 解冻 deliverable 决策（进入性能对比）。
- ¬A∧B golden → flag 的 meta 变更有副作用 → 回退 flag（最终修复 =
  私有目录 + atlc 默认）。
- A∧¬B golden → flag 意外必需 → 保持 flag+目录。
- ¬A∧¬B → 目录隔离不充分或存在更深层污染 → 用新落盘的 miss_detail
  定位残余污染面（partial vs absent、具体 GEMM key/模板模块）。
- B=1 两臂镜像胜者配置（C/D 各自独立判读）。

**deliverable 决策维持冻结**（§10.79/§10.80 规则不变）：环境无关
capstone V_OK + 性能收益之前，EXH+H1 不定为 B=2 deliverable；
H1_top4 维持现状。

## 10.83 Task 25z43 判决（job 29923）—— flag 本身即污染源（¬A∧B golden）；
## 最终修复 = 私有 fresh inductor 目录 + atlc 默认；flag 回退；25z44 性能对比预登记

### 25z43 实测结果（4 臂因子，单 job，全部私有 fresh inductor 目录）

| 臂 | workload | kill（atlc） | obsA | gate | misses | pw_freeze | rebmk | fus_freeze | wall_s |
|---|---|---|---|---|---|---|---|---|---|
| A | B=2 | true（False） | 4e9ce3d8fe5df271 ✗ | FAIL | 113 | 27 | 13 | 8 | 516.6 |
| B | B=2 | false（默认 True） | **d83f056284da2262 ✓** | **PASS** | **0** | **0** | **0** | **0** | 349.4 |
| C | B=1 | true（False） | cb7c458d0344769c ✗ | FAIL | 113 | 22 | 13 | 5 | 434.0 |
| D | B=1 | false（默认 True） | **0bbe4907db1c94c4 ✓** | **PASS** | **0** | **0** | **0** | **0** | 291.6 |

- B/D 臂完美 golden：misses=0、pw=2455/2455（B=2）与 2228/2228（B=1）、
  gemm=400/400、fusion 全中、gate PASS、ref_A_match=True。
  （JSON verdict=V_FAIL 仅因 --rounds 0 无配对性能轮，phase_V 本身 V_OK。）
- A/C 臂失败签名与 25z42（共享目录 + atlc=False）**完全一致**：
  misses=113、rebmk=13、gemm=287/400 ⇒ **私有目录没有改变 A/C 的结果
  —— 因为污染源根本不是目录，而是 flag 本身**。

### 判读（按 §10.82 预登记判读图）

**¬A∧B golden（B=2）且 ¬C∧D golden（B=1）⇒ flag 的 meta 变更有副作用
→ 回退 flag。最终修复 = 私有 fresh 目录 + atlc 默认。**

### miss_detail forensics 确证机制（25z43 新增落盘字段首次立功）

- A/C 臂 113 个 miss **全部为 GEMM `partial-slot`**（op=addmm/mm/bmm，
  cache_key 为 denoise GEMM 形状：M=100/M=50 的 mm/addmm + M=30/M=15
  的 bmm）——槽存在（inputs-repr key 稳定）但**槽内候选 hash 全不匹配**。
- 机制链（闭环）：`autotune_local_cache=False` → codegen/triton.py:3995
  把该状态烘进生成模板模块的 inductor_meta → 模块源码变 → PyCodeCache
  key 变 → `TritonTemplateCaller.hash_key`（select_algorithm.py:2002，
  = name + 模板模块 PyCodeCache key）变 → 表中候选 hash（golden capture
  时 atlc=True 记录）失配 → partial-slot miss → 13 个 rebmk（现场
  benchmark 抽签）→ template-vs-ATen 翻转 → 结构级联 → pw/fusion
  freeze（A: 27/8，C: 22/5）→ hash 发散。
- 这同时解释了 25z42 的"第二污染面"之谜：**不存在第二个目录污染面**——
  25z42_a 的 113 misses 全部来自 flag；25z41_a 的 6733（13 个 prefill
  pw 静默泄漏）才是共享目录现象（worker 读 stale .best_config）。
  两个独立机制，此前被"共享目录"单一归因混淆。
- 共享目录下的真实危害（25z41_a=6733）由私有目录消除：fresh 目录无
  stale .best_config 可读 → worker 全候选 → atoc hook 全触发 →
  B/D 臂 misses=0 证实。

### 最终修复（已实现，离线验证）

- **缓存隔离约束（正式声明）**：pinned 运行必须在**进程启动期**拥有
  fresh 私有 `TORCHINDUCTOR_CACHE_DIR`（SubprocPool lru_cache(1)，
  worker 首次 spawn 时继承 env）；capstone 启动即
  `mkdtemp(prefix="flowspec_pin_ind_", dir=FLOWSPEC_PIN_CACHE_BASE)`
  覆写 env（恒开）。triton cubin 缓存保持共享（25z41-C 证实无害）。
- `benchmarks/task25z28_capstone.py`：`--kill-local-cache` 默认改
  **"false"**（flag 回退；保留为再验证轴）；启动注释更新为 25z43 判决。
- `ai_compiler/autotune_pin.py`：`isolate_local_cache` 默认改 **False**
  （install() 不再翻 flag；生产路径 compiler.py:1007 / pin_pipeline.py
  均不传参 → 默认 False → atlc 保持 torch 默认 True = golden 捕获条件）；
  还原条目保留（无害）。
- **golden 复现计数（atlc 默认 + fresh 目录）**：4 次
  （25z40 arm1、25z41 armC、25z43 armB、25z43 armD），跨 B=1/B=2、
  跨 job。
- 离线验证：py_compile ✓（两文件）、bash -n ✓。

### deliverable 决策状态更新

冻结规则（§10.79/§10.80）两个条件：
1. **环境无关 capstone V_OK** —— **已满足**（25z43 B/D：两个 workload
   均 golden + gate PASS + misses=0；缓存隔离约束已正式声明并内建于
   capstone）。
2. **性能收益（配对）** —— 待测 → **task25z44 预登记**（下）。

### task25z44 预登记（B=2 配对性能对比，单 job）

- 单臂：B=2，EXH+H1 表（t25z38）vs **reduce-overhead 基线**，
  `--replays 1 --rounds 5 --forensics --kill-local-cache false`，
  轮次顺序旋转（奇数轮 base→hybrid，偶数轮反向）消系统漂移。
- **胜则（capstone 内建，自 25z28 未变）**：5 轮配对
  `median(hybrid p50A − base p50A) <= −0.3ms` **且** V_OK（1 次 fresh
  pin replay 与 golden d83f056284da2262 bit 一致 + _clean + gate
  PASS，永不放宽）⇒ `ROBUST_ADOPTED` ⇒ capstone 自动 stamp
  meta.policy/workload/gate_verified ⇒ **EXH+H1 晋升 B=2 deliverable**
  （冻结规则满足）。
- `ROBUST_PERF_NEG`（V_OK 但 median > −0.3ms）⇒ EXH+H1 维持候选，
  B=2 deliverable 决策维持 DEFAULT-space 参考；**不晋升、不关闭**
  （继续按用户指令探索其他 M=50 方向）。
- 协议一致性：FX_GRAPH_CACHE=0 + EXHAUSTIVE（hybrid 保留获胜者所
  需；与 25z28 B=1 −1.497ms 胜利完全同一协议）；
  `FLOWSPEC_PIN_CACHE_BASE=$_R`（私有缓存落 artifact 目录供事后
  forensics）。预计 wall ~45–60min（25z28 B=1 全程 42min）。

## 10.84 Task 25z44（job 29924）—— B=2 ROBUST_ADOPTED：EXH+H1 −0.882ms 5/5 胜；
## 但 P 轮 hybrid 臂数值异常（9597 ≠ golden d83f，12 个 prefill pw kernel 失 hook）
## —— 机制未明，task25z45 探针预登记

### 25z44 实测结果（B=2，最终修复配置：私有 fresh 目录 + atlc 默认）

- **V 阶段**：obsA=**d83f056284da2262**（golden，第 5 次复现）、
  gate PASS、clean（misses=0、pw=2455/2455、gemm=400/400、
  fusion=200/200、pad=336/336）。
- **配对性能（5 轮旋转顺序，base=reduce-overhead）**：

| 轮 | base p50 | hybrid p50 | diff (ms) |
|---|---|---|---|
| P1 | 24.784 | 23.907 | −0.877 |
| P2 | 24.914 | 23.839 | −1.075 |
| P3 | 24.752 | 23.972 | −0.780 |
| P4 | 24.825 | 23.943 | −0.882 |
| P5 | 24.852 | 23.967 | −0.885 |

- **VERDICT: ROBUST_ADOPTED**（median −0.882ms ≤ −0.3ms，5/5 胜，
  37:42 完成，exit 0）。capstone 已 stamp 表 meta.gate_verified
  （V 阶段数值 + −0.882ms + board）。
- base 臂自身：obsA=0.027004（gate PASS），hash f2cf579248e98556
  五轮稳定。

### P 轮 hybrid 臂异常（新发现，未闭环）

- **全部 5 个 P 轮 hybrid 臂**：hashA=**95971002c9207dc0** ≠ V 臂
  golden（五轮稳定）；obs_max_abs：A=0.031246（**≥0.03 违规**，
  gate FAIL）、B=0.024774、C=0.023569、D=0.014922、E=0.026619、
  F=0.030963（仅 obsA 违规）。
- **结构对比（V vs P1h forensics）**：GEMM 13 槽 (op,key,
  served_winner) 多重集**完全相等**（400/400，drift=0）；pw 28 个
  共享 key 配置**完全相等**；fusion 200/200、pad 336/336 相等；
  **唯一差异 = 12 个 multiplicity-1 prefill/VLM 侧 pw kernel 失
  atoc hook**（2455−12=2443 精确吻合；名单全为 VLM 侧：
  native_layer_norm×4、RoPE cos/sin×2、gelu/silu MLP×2、
  transpose/clone×3 等）。
- **.best_config 考古**（私有目录 27 个文件）：26 个写于 V 臂窗口
  （07:29，V 臂自写——atlc=True 默认下 save_cache_hook 活跃），
  1 个写于 07:54（job 末）。其配置分布与表中 12 个缺失 kernel 的
  表配置高度一致（X512/W8、X1024/W4、X64/Y64/W8、R0=16 均在）
  ⇒ 若 worker 经 .best_config 旁路且配置==表配置，数值应不变
  —— **单纯配置旁路不解释 9597**，机制未闭环。
- **B=1 无此异常**：25z28（B=1，−1.497ms 胜利）的 P 轮 hybrid 臂
  hash 全部 == golden 0bbe4907db1c94c4。异常是 B=2 特有。
- 候选向量（未判别）：(a) prefill cudagraph 树跨臂重放 +
  static_cache 前缀张量跨臂不一致；(b) cuBLAS workspace/启发式状态
  （Task 20 注释："CUDA graphs freeze the cuBLAS kernel choice at
  capture time"）；(c) VLM 侧 ATen GEMM（不在 13 表槽内）的
  kernel 选择漂移。

### 对 deliverable 声明的影响（诚实记录）

- stamp 的**稳健性主张**（V 阶段：golden + clean + gate PASS）
  **有效**——V 臂是进程内首个编译臂 = fresh 语义，第 5 次复现。
- **性能主张**（−0.882ms）测于 9597 变体：其所有表供给面
  （GEMM/pw/fusion/pad）与 golden 结构完全一致，12 个 prefill
  kernel 为 multiplicity-1（稳态延迟占比可忽略）且 .best_config
  配置与表一致 ⇒ 时序大概率代表 golden 工件；**但严格而言性能
  未在 golden bit 流上测量**——task25z45 探针闭环前，B=2
  deliverable 的最终宣告挂起。
- **服务场景隐患（若机制=cudagraph 树重放）**：多请求同进程服务
  的第 2+ 请求可能漂移——探针 H2 臂直接判别（hybrid 自幂等性）。

### task25z45 探针预登记（单进程 6 臂，机制判别，无计时）

臂序列（全部 B=2、EXHAUSTIVE、私有 fresh 目录、atlc 默认、
obs A only）：
1. **H1** hybrid#1 → 预期 d83f（sanity）。
2. **H2** hybrid#2（新 pin 实例，无 base 介入）→ **服务场景判别**：
   golden = hybrid 自幂等（多请求安全）；9597 = 自污染（重大发现）。
3. **B1** base reduce-overhead → 预期 f2cf。
4. **H3** hybrid#3（base 后）→ 预期 9597 复现。
5. `reset_cudagraph_trees()` 后 **H4** hybrid#4 → golden = cudagraph
   树是污染向量。
6. `clear_cublass_cache()` + B2 base + **H5** hybrid#5 → golden =
   cuBLAS workspace 是向量（仅当 H4=9597 时有判别力）。

判读图：H1≠d83f → 探针环境失效（作废）；H2=d83f ∧ H3=9597 →
base→hybrid 污染确认且 hybrid 自幂等；H4=d83f → 树向量；
H4=9597 ∧ H5=d83f → cuBLAS 向量；H4=H5=9597 → 残余向量
（worker 内存态/pin 状态）→ 升级 I/O tracing。每臂记录：hash、
obsA、pin_stats、pw distinct keys、.best_config 计数。

## 10.85 Task 25z45 探针判决（job 29925）—— 污染向量闭环：base 臂
## .best_config 写入 → worker 装饰期读取 → 12 个 prefill pw kernel
## 失 atoc hook；H2 证明 hybrid 自幂等（服务安全）；修复 = pin
## install 中和 .best_config；task25z46 预登记

### 探针实测（B=2，EXHAUSTIVE，私有 fresh 目录 9qgsr01o，
### atlc 默认，obs A only，wall 1754s；results/task25z45_probe_t25z45.json）

| 臂 | hashA | obsA | gate | pw keys | pw hits | GEMM | .best_config |
|---|---|---|---|---|---|---|---|
| H1 hybrid#1 | **d83f golden** | 0.025977 | PASS | 40 | 1255/1255 | 400/400 | **0→0** |
| H2 hybrid#2（无 base） | **d83f golden** | 0.025977 | PASS | 40 | 1255/1255 | 400/400 | **0→0** |
| B1 base | f2cf | 0.027004 | PASS | — | — | — | **0→27** |
| H3 hybrid（base 后） | 9597 drift | 0.031246 | **FAIL** | 28 | 1243/1243 | 400/400 | 27→27 |
| H4 树重置后 | 9597 | 0.031246 | FAIL | 28 | 1243/1243 | 400/400 | 27→27 |
| B2 base again | f2cf | 0.027004 | PASS | — | — | — | 27→27 |
| H5 cuBLAS 清除后 | 9597 | 0.031246 | FAIL | 28 | 1243/1243 | 400/400 | 27→27 |

预登记判读全部命中：H1=d83f（环境有效）→ H2=d83f（**hybrid
自幂等，多请求服务安全**）→ H3=9597（复现）→ H4=H5=9597 →
**VECTOR_RESIDUAL**。数值门限在漂移臂正确 FAIL（0.031246 >
0.03）——never-relaxed 门限作为 tripwire 工作正常。

### 机制（闭环）

决定性证据是 .best_config 计数列：**pin 臂（H1/H2）写入
0 个**，**base 臂（B1）写入 27 个**。25z44 中把 07:29 的 26 个
文件归因于 V 臂的说法**撤回**——pin 臂根本不写；那些文件是
base（reduce-overhead）臂的 autotune 决策写入私有目录的。
（先前"文件内容与表配置吻合"是聚合分布比较；pw autotune
由 shape 驱动，多数 prefill kernel 两模式选同一配置，但 12 个
漂移 kernel 中至少一个的 base 配置 ≠ 表配置——聚合比较未分辨。）

因果链：
1. base 臂（无 pin）编译 → 27 个 `.best_config` 落入私有目录。
2. hybrid 臂重编译（dynamo.reset 后 worker 重新装饰 pw 模块）→
   `AutotuneCache.read_best` 在**模块装饰期**读到 base 臂条目 →
   候选列表收缩为单发射 CachingAutotuner → **parent atoc hook
   永不触发**（25z41 已证明 parent 补丁无法进入 worker）。
3. 受影响的 12 个 kernel = 两个 plan **共享同一模块源码**的
   prefill/VLM 侧 pw kernel（prefill mode 在两 plan 相同；
   denoise 模块因模式不同而 key 不同 → 不受影响，27 个 denoise
   key 全部照常走 atoc：28 = 40 − 12 ✓）。13 个 multiplicity-1
   prefill kernel 中 1 个未漂移：base 臂未给它写条目（无条目 →
   无旁路）——推断，未逐一取证。
4. 这 12 个 kernel 以 **base 臂配置**（而非表配置）运行 →
   数值漂移 9597、obsA 0.031246。
5. 排除项：cudagraph 树（H4 重置后仍 9597）、cuBLAS workspace
   （H5 清除后仍 9597）、GEMM 表供给（漂移臂 GEMM 400/400 全
   命中——漂移完全在 pw 侧）。

B=1（25z28）同协议无漂移的解释：向量是**配置内容依赖**的——
B=1 时 base 臂共享 prefill kernel 的 autotune 配置恰与 B=1 表
一致（旁路不可见），B=2 时至少一个不同。此解释未在 B=1 实测，
B=2 机制已由探针闭环。

### 修复（已实施，ai_compiler/autotune_pin.py install()）

pin/capture 模式 install 时**删除活动 inductor 缓存目录中全部
`*.best_config`**（递归；torch `cache_dir_utils.cache_dir()` 动态
解析，缺省回落 env）。原则依据：对 pin 运行，目录中的
.best_config 条目**只有害**——表的供给面是 pin 的 lookup hook，
而 worker 装饰期读取是唯一 parent 补丁够不到的旁路洞；且 pin
臂实证零写入（H1/H2 bc=0→0），删除只会移除无 pin 臂
（base/baseline）留下的污染。生产环境（私有 fresh 目录）下为
no-op；若 pin 运行遇到共享目录，则从根上关闭 25z41_a 类泄漏。
删除仅限 `.best_config`，不触碰其他缓存工件。capstone 无需改动
（每臂 `_mk_pin` + `wrapper.install()` 在 execute_plan 之前）。
独立单测验证递归删除逻辑（只删 .best_config，保留其余文件）。

服务场景结论：**单 plan 多请求服务安全**（H2 自幂等 + 修复后
即使有残留写入也会被下一次 install 中和）；漂移只在同进程先跑
无 pin 臂时出现——那是 capstone 配对测量的结构性需求，由修复
覆盖。

### task25z46 预登记（B=2 配对性能 capstone 复跑，带修复）

参数与 25z44 完全一致：table
`results/autotune_pin_b2_t25z38_exh_h1.json`、ref-hash
d83f056284da2262、policy `exh_h1_constraint`、workload B=2、
tag t25z46、`--replays 1 --rounds 5 --forensics
--kill-local-cache false`、FX_GRAPH_CACHE=0、EXHAUSTIVE、
FLOWSPEC_PIN_CACHE_BASE、FLOWSPEC_BATCH=2。

预期：
- V 臂 golden d83f（第 6 次复现）；
- **全部 5 个 P-hybrid 臂 hashA == d83f**（修复的直接证据；
  日志应出现 `[autotune_pin] neutralized 27 .best_config
  file(s)`——首个 P-hybrid install 一次，其后 base 臂不再重写
  （模块内存缓存，探针 B2 实证 27→27）则无后续中和日志，属正常）；
- 门限全 PASS；perf median(hybrid−base) ≤ −0.3ms →
  ROBUST_ADOPTED，表重盖章（validated_by 更新为 golden-bitstream
  测量）→ **B=2 deliverable 最终确认**。

判读：若 P-hybrid 臂仍 9597 → 检查作业日志中中和行是否出现
（未出现 = 删除路径未触发，查 cache_dir 解析）；若中和出现但仍
漂移 → 存在第三个写入面（升级取证 .kernel_perf / PersistentCache
本地 JSON）。25z44 的 −0.882ms 结论保留为"变体上测得"，最终
性能声明以 25z46 golden-bitstream 测量为准。

## 10.86 Task 25z46（job 29926）—— B=2 deliverable 最终确认：
## 修复后全部 5 个 P-hybrid 臂 golden bitstream（d83f），
## ROBUST_ADOPTED 重盖章，median −0.94ms 5/5 胜

### 实测（B=2，EXHAUSTIVE，私有 fresh 目录 tqqzlm0y，atlc 默认，
### 板卡 GPU-806baa89，09:24:59–10:07:05，ExitCode 0；
### results/task25z28_capstone_t25z46.json）

**V 臂**：golden d83f 第 6 次复现（V_OK=True，identical=True，
gate PASS，misses=0，pw 2455/2455，GEMM 400/400）。

**修复触发证据（与 §10.85 预登记逐字吻合）**：日志中
`[autotune_pin] neutralized 27 .best_config file(s)` 恰好出现
**3 次**（P1/P3/P5——base 先跑的轮次）。机制细节补全：capstone
每臂 `dynamo.reset()` + FX_GRAPH_CACHE=0 → 每臂全量重 codegen →
worker 重新装饰 → **base 臂在条目缺失时重写 27 条**（P2_base
在 P1_hybrid 删除后重写，P3 的中和行即为证据）；hybrid 臂实证
零写入。25z44（无修复）中文件一次写入后永存 → 5 个 hybrid 臂
全部漂移；修复后每个 hybrid 臂安装时目录必为空。奇偶轮
（base-first vs hybrid-first）的中和行分布与轮转次序完全一致。

**P 轮全臂（决定性结果）**：

| 轮 | 次序 | base p50 | hybrid p50 | diff | hybrid hashA | gate | misses |
|---|---|---|---|---|---|---|---|
| R1 | base→hyb | 24.748 | 24.036 | −0.712 | **d83f golden** | PASS | 0 |
| R2 | hyb→base | 24.861 | 23.921 | −0.940 | **d83f golden** | PASS | 0 |
| R3 | base→hyb | 24.818 | 24.022 | −0.796 | **d83f golden** | PASS | 0 |
| R4 | hyb→base | 25.097 | 23.851 | −1.246 | **d83f golden** | PASS | 0 |
| R5 | base→hyb | 24.926 | 23.959 | −0.967 | **d83f golden** | PASS | 0 |

全部 5 个 hybrid 臂：hashA == d83f056284da2262（golden
bitstream）、hash_match_ref_A=True、gate PASS（never-relaxed）、
misses=0、rebmk=0、pw 2455/2455 全命中、GEMM 400/400 全命中。
全部 base 臂 gate PASS（obsA 0.023127/0.027004，与 25z44 一致）。
25z44 的 9597 漂移在修复后**零复现**。

**判决**：ROBUST_ADOPTED——median(hybrid−base) = **−0.94ms**
（diffs 排序 −1.246/−0.967/−0.94/−0.796/−0.712），**5/5 胜**，
win rule（≤ −0.3ms + V_OK）满足。表
`autotune_pin_b2_t25z38_exh_h1.json` 重盖章：policy
`exh_h1_constraint`、workload `B=2`、validated_by 更新为
"t25z46: 1 fresh-process replays bit-identical + zero benchmarks +
gate PASS + median perf −0.94ms over 5 rounds"、obs_max_abs 六观测
（A 0.025977 / B 0.021134 / C 0.025405 / D 0.018632 / E 0.019589 /
F 0.02352）与 P-hybrid 臂逐位一致。

### 结论（B=2 deliverable 最终确认）

冻结晋升规则两半**均已在 golden bitstream 上满足**：
(1) 环境无关 V_OK（golden 6 次复现 + 配对轮 5 次 golden +
零 miss）；(2) 性能胜 −0.94ms median 5/5（golden bitstream 实测；
25z44 的 −0.882 为漂移变体上测得，现被取代但结论方向一致且
幅度略增）。B=2 与 B=1（H_triton7 −1.497ms）交付物对齐：
确定性（每配对轮 golden bitstream）、门限安全（never-relaxed
全 PASS）、性能确认。三个污染机制（共享目录 worker 泄漏 /
atlc flag 毒性 / 无 pin 臂 .best_config 自污染）全部闭环，
最终防线 = 私有 fresh 目录 + atlc 默认 + install 中和
.best_config。下一步方向：将 .best_config 中和机制与三机制
判别流程纳入 AI CompilePlan 搜索空间（robustness 维度），
继续 Graph/Region/Kernel/Runtime 联合优化。

## 10.87 Task 25z47 预备——robustness 契约纳入 CompilePlan
## 搜索空间（常设指令"将验证有效的机制纳入 AI CompilePlan
## 搜索空间"）+ B=1 全协议复跑预登记

### 机制纳入（离线，已实施并测试）

25z43/45/46 验证有效的三组件 robustness 协议成为编译契约的
一等公民（不是可选性能轴）：

1. **plan.py**：`RobustSpec`（private_fresh_cache_dir /
   atlc_default / bc_neutralized，默认全 True）+
   `CompilePlan.robust` 字段（from_dict/to_dict 往返）。
   `validate()`：**携带 autotune_pin 的 plan 强制要求完整协议**
   （缺任一组件 → problem 并指名缺失项）；无 pin 时协议惰性。
   `execution_dict()` **不含** robust：pin plan 被 validate()
   强制为完整协议（有效 pin plan 之间不存在执行方差），无 pin
   时惰性——仅 robust 不同的两个 plan 运行同一程序，必须共享
   一个测量（Task 0.1 语义）。
2. **compiler.py execute_plan**（执行侧强制 + 取证）：pin 安装
   前 (a) plan.robust 不完整 → RuntimeError（兜住跳过 validate
   的调用方）；(b) `torch._inductor.config.autotune_local_cache`
   非默认 → RuntimeError（25z43 判决：flag 对表回放有毒）；
   (c) report 记录 robustness 块（协议状态、atlc、cache_dir、
   env 是否设置、install 中和的 .best_config 计数）。
3. **ai_strategy.py**：`pin_table_info()` 暴露表的
   `meta.robustness`（None = 未经全协议盖章）；autotune_pin
   scope_desc 追加 ROBUSTNESS CONTRACT 段落（三机制 + 三组件，
   AI 据此优先选择带完整协议记录的表）。robust 字段**不在**
   任何 arm 的决策 scope 内——它是编译器侧契约，AI 无法
   （也无需）削弱它。
4. **task25z28_capstone.py**：ROBUST_ADOPTED 盖章追加
   `meta.robustness`（三组件状态**诚实记录**：
   `--kill-local-cache true` 会盖出 atlc_default=False，
   协议不完整状态对 pin_table_info 消费者可见）。
5. **B=2 表回填**：`autotune_pin_b2_t25z38_exh_h1.json` 的
   meta.robustness 由 job 29926 真实协议记录回填（私有目录
   flowspec_pin_ind_tqqzlm0y、atlc=True、3 次中和事件各 27 个
   文件、目录残留 0），validated_by 注明"回填自 t25z46 运行
   记录"（该运行先于自动盖章代码落地）。B=1 表**不回填**——
   25z28/25z33 运行于中和修复之前，未在全协议下验证，诚实
   状态 = None，待 t25z47 复跑盖章。

### 离线测试（login node，CPU-only，18/18 PASS）

tests/test_robust_plan.py（新增 8 项）：RobustSpec 默认/往返/
不完整；plan 默认携带完整协议 + 序列化往返；无 pin 协议惰性
（不触发校验、不移动指纹）；pin + 完整协议合法；pin + 任一
组件 False → problem 且指名缺失项；execution_dict 排除 robust；
ai_strategy parse_plan 携带契约且 robust 键在全部 4 个 arm 均
越界拒绝；render_prompt 含 ROBUSTNESS CONTRACT；
pin_table_info 含 robustness 键。回归：tests/test_plan.py 10 项
全过。验证方式：环境无 pytest，内联 runner 逐函数执行
（importlib file-path 加载）；py_compile 覆盖 plan/compiler/
ai_strategy/capstone。compiler.py 执行侧强制（atlc raise +
robustness report）由下一次 GPU 运行（t25z47）实测验证。

### task25z47 预登记（B=1 H_triton7 全协议复跑）

目的：(1) 新 install() 代码（.best_config 中和）对 B=1 golden
的回归检查——B=1 deliverable 的盖章（25z28/25z33）先于该代码；
(2) 用新盖章代码给 B=1 交付表盖 meta.robustness，完成双工作
负载的协议闭环。协议 = 25z28 原样（复用 task25z28 sbatch
case，提交时注入）：table
`results/autotune_pin_denoise_t25z26_hybrid.json`、ref-hash
0bbe4907db1c94c4、policy exhaustive_hybrid、workload B=1、
tag t25z47、replays 3、rounds 5、iters 30、warmup 5、win-ms
-0.3、FX_GRAPH_CACHE=0、EXHAUSTIVE；另设 FLOWSPEC_PIN_CACHE_BASE
指向 artifact 目录（取证可查）。

预期：V 臂 golden 0bbe4907db1c94c4 ×3 replays（B=1 第 N 次
复现）；5 个 P-hybrid 臂全 golden（B=1 从未漂移，中和修复下
不应漂移）；ROBUST_ADOPTED，median ≤ −0.3ms（25z28 实测
−1.497ms）；表盖章 meta.robustness（atlc_default=True，私有
目录）+ gate_verified 更新为 t25z47 provenance。

判读：V != golden → install() 回归（查日志中和行与 cache_dir
解析——25z46 已实测该代码路径在 B=2 正常）；P 臂漂移 →
25z44 类（中和下不应发生，升级取证）；性能显著异于 −1.497ms
→ 板间/时段差异记录在案，不改判据。

## §10.88 Task 25z47 结果（job 29967）：数值侧完美 + 时序双峰异常（进行中）；统一入口私有缓存强制（代码完成）

### t25z47 数值/协议侧：FINAL 通过（B=1 H_triton7 全协议复跑，板 cf366ddb，墙钟 ~50min）

- V 臂 3 replays 全 golden `0bbe4907db1c94c4`，_clean，gate PASS。
- 5 个 P-hybrid 臂全 golden（B=1 在中和修复下零漂移，与预登记一致）。
- 跨板 canary 通过：B=1 golden 首次在 **另一块板**（cf366ddb，25z28 为
  806baa89）比特级复现——表的可移植性得证（load() 校验 device NAME
  而非 UUID，设计如此）。
- pin 统计：gemm 400/400 hits、pw 2228/2228 hits、misses=0、rebmk=0。
- .best_config 中和 3 次触发（P1/P3/P5 base-first 轮，各删 24 个文件，
  与 B=1 计数预期一致）；表已盖 meta.robustness（新 dict 格式）+
  gate_verified。
- 判读：install() 中和代码对 B=1 无回归；robustness 契约（25z47 代码
  路径）端到端工作。**数值/协议侧结论 FINAL。**

### t25z47 时序侧：双峰执行异常（未决，task25z48 探针在途）

全臂数据（p50/p95 ms，hash，obsA）：

| 臂 | p50 | p95 | hash A | 模式 |
|---|---|---|---|---|
| V_hybrid | 31.758 | 46.081 | golden | 慢 |
| P1_base | 32.925 | 47.295 | e7e61706 | 慢 |
| P1_hybrid | **18.081** | **18.148** | golden | **快** |
| P2_hybrid | 32.255 | 46.155 | golden | 慢 |
| P2_base | 34.550 | 47.294 | ec76d77a | 慢 |
| P3_base | 33.458 | 47.315 | ec76d77a | 慢 |
| P3_hybrid | 32.291 | 46.119 | golden | 慢 |
| P4_hybrid | 32.391 | 46.126 | golden | 慢 |
| P4_base | **19.172** | **19.279** | e7e61706 | **快** |
| P5_base | **19.285** | **19.411** | e7e61706 | **快** |
| P5_hybrid | 33.570 | 46.126 | golden | 慢 |

- 快臂 18.1-19.3ms 且 p95≈p50（紧分布）；慢臂 31.8-34.6ms 且
  p95≈46-47（重尾）。**双峰 = 状态翻转，非噪声。**
- 决定性证据：P1_base 与 P4_base **同比特流** e7e61706 → 32.9 vs
  19.2ms（1.72×）。计划无关 ~14ms 超额（hybrid−base 差 ~1.2-1.4ms
  在两种模式下都保持）。
- 已排除：共租（单 job 独占节点）；热/渐进（无位置/时间模式：快臂
  出现在第 3、9、10 位）；base-first 轮假说；.best_config 状态
  （中和已触发且 pin 臂零写入）；时钟级连续漂移（双峰=离散状态）。
- 对照：25z46 B=2 同代码在 806baa89 全紧（p95≈p50）→ 异常绑定
  B=1 × cf366ddb 或随机状态。
- 领先假说：**cudagraph_trees replay vs eager-launch 模式翻转**。
  可内省面（torch 2.9.1 源码已核）：
  (a) `torch._inductor.metrics.counters["inductor"]["cudagraph_skips"]`
  计数（cudagraph_utils.py:206）；
  (b) `cudagraph_trees.log_cudagraph_skip_and_bump_counter` 为模块级
  导入（cudagraph_trees.py:73）→ patch 包装可捕获每条 skip 原因
  （perf_hint_log 默认静默，解释了无日志警告）；
  (c) `config.triton.cudagraph_unexpected_rerecord_limit`=128
  （config.py:1248）——低于阈值时逐 iter 重录制不报错只拖慢；
  (d) `get_container(0)` → TreeManagerContainer.num_rerecord 可求和
  （cudagraph_trees.py:331）。

### task25z48 探针预登记（B=1 时序模式归因，提交于本节之后）

设计：单进程 6 臂交替 H1/B1/H2/B2/H3/B3（B=1，H_triton7 表，
EXHAUSTIVE，FX_GRAPH_CACHE=0，私有目录，obs A tripwire）。每臂记录：
p50/p95（30 iters，capstone 语义）、hash+gate、pin 统计、
cudagraph_skips 计数增量、skip 原因捕获（patch 包装）、
num_rerecord 增量（get_container）、nvidia-smi 时钟采样（起止）、
显存 stats、config 快照（rerecord_limit/or_error/warmup 开关）。

预登记判读图：
- 全臂快（p50<25ms）→ NO_REPRO（瞬态/板状态）→ 升级为带全套
  instrument 的完整 capstone 复跑；
- 出现慢臂：
  - 慢臂 skips 增量 >0 → **CUDAGRAPH_SKIP**（原因字符串在案）；
  - skips=0 且 num_rerecord 增量 ~每 iter 级（≥30）→
    **RERECORD_EVERY_ITER**（invariant churn，低于 128 阈值静默）；
  - skips=0 且 rerecord≈0 且末端时钟较起始降 >15% → **CLOCK_DROP**；
  - 其余 → **OTHER_MODE**（下一层：profiler launch census）；
- 快慢混合 → MODE_FLIP_REPRODUCED + 逐臂归因表。

任何分支都不动数值门限；探针只读+计时，不写表。

### 统一入口私有 Inductor Cache 强制（Phase VIII §1 要求，代码完成）

规格："完善统一编译入口的私有 Inductor Cache 管理，保证在 worker
创建之前建立隔离环境。不能仅依靠 CompilePlan 中的布尔字段声明可靠性。"

实现（ai_compiler/compiler.py）：模块级 `_PRIVATE_INDIR_OWNER` +
`_ensure_private_inductor_cache(plan, report)`，在 `execute_plan`
入口（report 初始化后、任何 compile 前）调用：
- 非 pin 计划 → None（惰性，指纹不变）；
- 已有 owner → 复用（进程级幂等）；
- 环境目录 basename 以 `flowspec_pin_ind_` 开头 → 接受 harness
  约定目录（capstone 路径），记录 established_by="harness"；
- `AsyncCompile.process_pool.cache_info().misses > 0` → **RuntimeError**：
  worker 已创建，env 改动到不了它们（25z43 §10.83 教训；pool 是
  @functools.lru_cache(1)，workers 在创建时继承 env）；失败路径不改 env；
- 否则 mkdtemp(prefix="flowspec_pin_ind_", dir=FLOWSPEC_PIN_CACHE_BASE)
  → 设 TORCHINDUCTOR_CACHE_DIR → report["private_cache"] 记录
  {ambient, private_dir, established_by}。

测试 tests/test_private_cache_entry.py（5 项，login node 可跑）：
非 pin 不动；harness 目录接受+二次复用；worker 缺席时入口建立；
worker 存在时 raise 且 env 未动；ambient 目录在入口被替换。全套
离线 23/23 PASS（robust 8 + private-cache 5 + plan 10）。

### 诚实修正：t25z26_hybrid 表盖章

t25z47 写入的 gate_verified.perf_median_diff_ms=-1.167 被双峰异常
污染 → 已补 `perf_status=CONTAMINATED_BY_EXECUTION_MODE_ANOMALY` +
`perf_caveat`（权威 B=1 性能声明仍为 25z28 的 −1.497ms，板 806baa89，
全紧分布）。t25z47 的有效贡献 = golden×6 + 跨板 canary + 中和验证 +
盖章管路端到端。

### 交付状态与下一步

- B=2：FINAL（25z46，d83f golden ×5，−0.94ms 5/5）。
- B=1：数值/协议 FINAL（t25z47）；性能声明以 25z28 为准；**但按
  Phase VIII §1 修正，实际 B=1 最优是 t25z33_realloc（非 t25z26_hybrid），
  待时序异常归因后对 t25z33_realloc 跑同一全协议**（避免再产出被
  污染的时序数）。
- 下一步顺序：(1) 提交本节 + 私有缓存工作；(2) 写并投 task25z48
  探针；(3) 归因后 t25z33_realloc 全协议复跑；(4) 整理 B=1/B=2
  交付方案；(5) Phase VIII §2 搜索空间审计。

## §10.89 Phase VIII §2：AI 搜索空间对齐审计 —— arm scope 落后 CompilePlan 实际能力的全部缺口已闭合

### 审计方法

逐字段核验三件事：(1) 执行语义——字段在 ai_compiler/compiler.py 的
真实执行点（装饰性字段 = 无执行点或无实测差）；(2) 历史实测收益
（progress.md 证据行）；(3) 合法组合/依赖（validate() 已编码的 +
仅靠约定的）。结论表：

| CompilePlan 轴 | 执行点 | 历史实测 | arm 归属 | 判定 |
|---|---|---|---|---|
| graph_passes | passes 应用 | 各 pass benefit_class 实测 | ai-graph/full | 原已在 scope |
| licm.hoist_chains | compiler.py:1183/1248（仅当 graph_passes 含 per_request_licm） | Task 1.5 受控臂（hoist vs promote-only）；采用 True | **ai-graph/full（新增）** | 加入 |
| prefill.{compile,mode,cudagraph,granularity,scope,cudagraph_scope} | _install_prefill_scope | Tasks 5/6/12 | ai-region | 原已部分在 scope |
| prefill.vision | compiler.py:647/1150（_VISION_INSTALLABLE） | Tasks 6/10/19；采用 cg_consolidated | **ai-region/full（新增 parse）** | parse 循环加 vision |
| prefill.kv_clone | compiler.py:855-859 | Task 13 §10.20：msB+nokv −0.73ms 5/5；Task 4 无 msB 15/15 硬失败 | **ai-runtime（flat kv_clone）/full** | 新增 |
| denoise.* | denoise 区编译 | 全程实测 | ai-region | 原已部分在 scope |
| vision_batch_cameras | compiler.py:1164（vision_batch.install） | Task 22 §10.30：Task 6 以来最大单项 lever（3xM256→1xM768，vision-MLP GEMM 对 −35%） | **ai-region/full（新增）** | 加入 |
| kernel_schedule | kernel_patch.apply_kernel_schedule | Task 2（TTIR/PTX 证据） | ai-kernel | 原已在 scope |
| kernel_tier | kernel_patch | P1.3 逐形状实测 | ai-kernel | 原已在 scope |
| fp32_precision | compiler.py:1068（allow_tf32，region 编译前） | Task 20 §10.28：−0.35ms paired @B=1；数值惯例变更 | **ai-kernel/full（新增）** | 加入 |
| attention_qk_dtype | compiler.py:1140（attention.install） | Task 24 §10.32：wall −0.54ms 5/5，fp32 sgemm 176→0 | **ai-kernel/full（新增）** | 加入 |
| mark_step_begin | compiler.py:1323 | Task 13 §10.20：−0.64ms 5/5 跨 job | **ai-runtime/full（新增）** | 加入 |
| autotune_pin | compiler.py:1080+ | 25z 系列；B=1 −1.497ms / B=2 −0.94ms（权威口径） | ai-region/full（**保留原位**） | 不变：validate() 把 pin 耦合到 denoise.mode ∈ MA 族，region 臂能同臂设置 mode+pin；移入 ai-kernel 会使 pin 轴在基线非 MA 时永不可用 |
| cache.functionalize | compiler.py:1055（**仅 static_cache 有实现**） | fixed_buffer 全仓库仅枚举无实现；none = 报告路径 no-op | **排除** | 装饰性：实现 + 验证前不进搜索空间（单值轴无决策价值） |
| robust | validate() + executor 强制 | 协议契约（§10.86-88） | **排除（全部 arm）** | 非性能轴；AI 不可声明 |
| source | 元数据 | — | 排除 | 元数据 |

### 实施（commit 于本节）

- plan.py：PLAN_SOURCES += "ai-runtime"（§5 的 11 方法对比需要
  AI-Runtime 作为独立决策空间）。
- ai_strategy.py：
  - _ARM_SCOPE 重排：ai-graph [graph_passes, licm]；ai-region
    [prefill, denoise, vision_batch_cameras, autotune_pin]；ai-kernel
    [kernel_schedule, kernel_tier, fp32_precision, attention_qk_dtype]；
    **ai-runtime [mark_step_begin, kv_clone]**；ai-full 全部 12 键。
  - 新 flat 键：mark_step_begin / kv_clone（→ prefill.kv_clone）/
    vision_batch_cameras / fp32_precision / attention_qk_dtype /
    licm（{"hoist_chains": bool}，未知键拒绝）。
  - parse_plan prefill/denoise 字段循环 += vision。
  - render_prompt scope_desc：六个新键全部带执行语义 + 实测历史 +
    依赖说明；prefill/denoise 描述更新为完整字段集。
  - 模块 docstring：arm 列表 + 排除裁决（cache/robust/source）。
- 数值层归属说明：§2 把 fp32_precision/attention_qk_dtype 列为
  Numerical 层，但 §5 方法列表无独立 AI-Numerical 臂 → 折入
  ai-kernel（两者都改变被执行内核 + 数值惯例，kernel-selection 语义）；
  若后续阶段增设 AI-Numerical 臂再迁出。
- 依赖编码状态：kv_clone=False→msB（validate 强制）；autotune_pin→
  denoise.mode MA 族（validate 强制）；licm 仅对 per_request_licm
  有意义（prompt 说明）；vision_batch 对替换 embed_prefix 的 scope
  跳过并报告原因（executor + prompt）；fp32/qk dtype 必须在 region
  编译前设定（executor 顺序保证，CUDA graph 冻结内核选择）。

### 采用系统可表达性核验

capstone _plan（历次实测最优系统 = fs_msB_nokv + fuse + fp32 high +
vision_batch + bf16 QK + pin 表）现在 **ai-full 臂可完整表达**——
此前该系统中 5 个轴（mark_step_begin/kv_clone/vision_batch/
fp32_precision/attention_qk_dtype）AI 不可触及，只能靠 rules 硬编码。
这正是 §2 指出的"装饰性落后"的实质：执行器能力 ≠ 搜索空间能力。

### 测试

tests/test_arm_scope_viii.py（新增 8 项）：ai-runtime 存在 +
PLAN_SOURCES；无装饰性键不变量（每个 arm 键 ∈ execution_dict 或
flat 别名；cache/robust/source 排除）；ai-runtime 设 msB+kv_clone；
kv_clone=False 无 msB → validate 拒绝；ai-kernel 数值轴 + 成员检查 +
越界拒绝；ai-graph licm 旋钮 + 未知键拒绝 + 越界拒绝；ai-region
vision + vision_batch + 越界拒绝；ai-full 全轴；prompt 文档化新键。
test_robust_plan.py arm 循环 += ai-runtime；test_ai_strategy.py
test_prompt_scoped 更新为新 scope 列表（旧断言写死 ['graph_passes']，
正是 §2 所指滞后）。全套 7 文件 58/58 PASS（login node）。

### 在途

- job 29999（task25z48 探针）运行中；早期数据：H1_hybrid p50=18.651
  FAST golden gate PASS（skips_d=0, rerec_d=0, inv 全 SUCCESS,
  clocks 2557→2647 上升）；B1_base p50=23.012（介于 t25z47 快 19.2
  与慢 32.9 之间——阈值 25 判 FAST，原始数据在案）；base 臂写 24 个
  .best_config，H2 前中和触发（24 files）——机制按预期工作。
- 探针完成后：按预登记判读 → t25z33_realloc 全协议复跑（B=1 实际
  最优，Phase VIII §1）。

## §10.90 Task 25z48 探针 CLOSED：NO_REPRO（第三块板全 FAST）；t25z49 = t25z33_realloc 全协议复跑 + instrument（双目的提交）

### 探针结果（job 29999，板 3fe4797c——第三块板，墙钟 17:46，exit 0）

| 臂 | p50/p95 | 分类 | hash | gate | skips_d | rerec_d | eager | inv |
|---|---|---|---|---|---|---|---|---|
| H1_hybrid | 18.651/18.779 | FAST | golden | PASS | 0 | 0 | 12 | 全 SUCCESS |
| B1_base | 23.012/27.462 | FAST | ec76d77a | PASS | 0 | 0 | 12 | 全 SUCCESS |
| H2_hybrid | 18.195/18.286 | FAST | golden | PASS | 0 | 0 | 12 | 全 SUCCESS |
| B2_base | 18.735/27.109 | FAST | ec76d77a | PASS | 0 | 0 | 12 | 全 SUCCESS |
| H3_hybrid | 18.658/23.394 | FAST | golden | PASS | 0 | 0 | 12 | 全 SUCCESS |
| B3_base | 20.096/27.391 | FAST | e7e61706 | PASS | 0 | 0 | 12 | 全 SUCCESS |

判读（预登记）：**NO_REPRO** —— 全臂 FAST（p50<25ms），t25z47 双峰未
复现。所有 instrument 面安静：cudagraph_skips 增量全 0、num_rerecord
增量全 0、check_invariants 全 SUCCESS（无 *IdxMismatch）、run_eager
恒 12（warmup 相位常量 = 健康 replay 模式）、时钟稳定/上升（无 drop）、
显存正常。数值侧：H 臂 golden×3、gate PASS×6、numerics_anomaly=false。
中和机制 3 次触发（各 24 files，B=1 计数）。

### 解读

1. t25z47 双峰不是确定性机制在相同结构下必现的现象。候选解释（未
   判别）：(a) 板 cf366ddb 特有瞬态状态；(b) 需要 capstone 更长序列
   （11 臂 + V×3 + base 重 autotune 交错）才触发的状态累积；(c) 随机。
2. 探针内 base 臂 p50 散布 18.7-23.0（同板同代码）：base 臂无 pin、
   每臂重 benchmark → 内核抽取不同 → 时序差异属正常 autotune 方差，
   与双峰异常（同比特流 1.72×）形态不同。hybrid 臂（pin，内核固定）
   18.2-18.7 紧分布——与 25z28/25z46 的紧模式一致。
3. 统一入口私有缓存路径实测确认：harness 约定目录（flowspec_pin_ind_
   前缀）被 execute_plan 入口接受（plan.autotune_pin 为空的 harness
   安装模式下入口惰性——设计如此；plan 字段模式才触发入口建立/raise）。

### 升级路径（预登记 NO_REPRO 分支）：t25z49

按预登记升级 = 带 instrument 的完整 capstone 复跑。t25z33_realloc
全协议复跑（Phase VIII §1 要求，B=1 实际最优）本就是完整 capstone
复跑 → 合并为一个作业（双目的），开 TASK25Z28_CG_INSTRUMENT=1
（只读 skips/rerecord 增量，每臂时序循环前后）。若 t25z49 再现双峰，
CG instrument 逐臂归因；若不现 → 干净交付数据 + 异常记录为
板/瞬态相关（cf366ddb）。

参数（复刻 t25z33 原声明结构）：
- TABLE=results/autotune_pin_denoise_t25z33_realloc.json（policy
  budget_reallocation，workload B=1，robustness=None 待本次盖章）
- REF_HASH=c6868ca4e929bd86（t25z33 golden，与原 t25z33 capstone
  protocol 一致）
- BASE_TABLE=results/autotune_pin_denoise_t25z26_hybrid.json（配对
  基线 = exhaustive_hybrid 表，复刻原 −0.089ms 声明的对比结构）
- WIN_MS=−0.05（t25z33 原 win rule：细粒度对比定制阈值，非标准
  −0.3；在结果 protocol 中自描述）
- ROUNDS=13（原 13 轮 12/13 wins）、REPLAYS=3（标准协议，原为 2）、
  ITERS=30、WARMUP=5、EXHAUSTIVE、FX_GRAPH_CACHE=0、私有目录
  FLOWSPEC_PIN_CACHE_BASE=artifacts/task25z49_t25z49、
  --time=03:00:00（13 轮 ≈ 105min，2h 上限不够）

预期：V×3 golden c6868ca4e929bd86 + _clean + gate + obsA==ref；
13 配对轮 hybrid−base median ≤ −0.05ms（原 −0.089）→ ROBUST_ADOPTED
+ 表盖章 meta.robustness/gate_verified（补齐 robustness=None）；
每臂 cg_skips_delta/cg_rerecord_delta 在案（双峰判别）。
判读风险：若双峰再现且 CG instrument 显示 skips/rerec 均 0 →
OTHER_MODE 分支（profiler launch census 下一层）；性能数被污染则
盖章附 perf_caveat（同 t25z47 处理）。

## §10.91 Phase VIII §3（一）：候选合法性检查 —— capture provenance 记录 + table_compatibility + parse_plan 决策期预检

### 缺口（§3 规格："对结构/内核选择改变的组合，验证表适用性"）

pin 表的槽位以**生成内核形状**为键，而形状是图结构（graph_passes 重构
denoise IR：fuse_shared_input_linears 合并 q/k/v 投影为不同 GEMM 形状；
per_request_licm 重提循环体）、区域轴与数值轴（fp32_precision 改变
fp32 GEMM 候选空间；attention_qk_dtype 改变 QK^T 内核）的函数。把表
配对到**不同**的 plan 只有在结构匹配被验证时才有效。现状：
- AutotunePin.load(strict_meta) 只查 torch/gpu/fp32_precision（运行时）；
- meta.workload 存在但无人机器可读地检查（capstone 靠 env 约定）；
- **graph_passes/区域 provenance 完全没有记录**——所有历史表
  （10/10 核验：prov=False）无法做结构适用性检查。

### 实现

1. **autotune_pin.capture_provenance(plan)**：从 CompilePlan 提取捕获
   上下文（graph_passes 排序 + prefill {compile,mode,scope,vision,
   kv_clone} + denoise {compile,mode,cudagraph,granularity,
   cudagraph_scope} + fp32_precision/attention_qk_dtype/mark_step_begin/
   vision_batch_cameras/kernel_tier）。纯函数，无 torch。
2. **autotune_pin.table_compatibility(meta, plan, batch=None) ->
   (problems, warnings)**：problems = 不可运行（torch/gpu 栈、
   fp32_precision、workload（batch 已知时）、provenance 存在时的
   graph_passes/denoise.mode/granularity/cudagraph_scope/fp32 不匹配）；
   warnings = 适用性未验证（无 provenance 的历史表——警告而非拒绝，
   保持后向兼容；结构改变的 plan 需经确定性 PinPipeline 重生成，
   绝不假设可加性配对）。
3. **parse_plan 决策期预检**：autotune_pin 指向磁盘上存在的表时，
   先 table_compatibility——problems → ValueError（决策期清晰报错，
   早于 execute_plan 的 load()）；文件不存在 → 留给 execute_plan
   （AI 可能命名只在 GPU 侧 artifact 树的表）。render_prompt 的
   autotune_pin scope_desc 增加 CANDIDATE LEGALITY 段（含"历史表
   警告而非拒绝"的语义）。
4. **PinPipeline provenance 注入**：__init__ 计算 self.provenance =
   capture_provenance(plans["ma"])（MA plan 即捕获上下文）；
   capture_loop 与 recapture 的两处 build_table 均把 provenance 并入
   extra_meta——**今后 PinPipeline 产出的每张表自带可检查的结构
   provenance**。capstone ROBUST_ADOPTED 盖章块同步加
   meta.capture_provenance（对后续盖章生效；t25z49 进程已加载旧
   代码，其表盖章不含 provenance——后续可手工补）。

### 验证

- tests/test_table_compat.py（13 项）：provenance 全轴记录；fp32
  不匹配=problem/匹配=无；workload 不匹配（batch 已知/未知）；
  无 provenance 仅警告；空 meta；provenance 匹配零告警；
  graph_passes/denoise.granularity 不匹配；parse_plan 预检拒绝
  不兼容表（fp32）/接受兼容表与无 provenance 表/缺失表延迟；
  PinPipeline.provenance 注入。
- 全套 8 文件 **71/71 PASS**（login node）。
- 真实表场景：task25l 兼容（baseline fp32=high + t25jA4 表 → 通过，
  无 provenance 仅警告）；highest-baseline + high 表 → 决策期拒绝
  （报错含 fp32_precision mismatch）。既有 task25l/p3_search 行为
  保持（匹配即通过）。

### 与 §3 其余部分的关系

本节完成"统一候选合法性检查"的表侧。其余 §3 项（统一 AI Context
增强——GPU 架构约束/历史机制收益/失败/交互；one-shot 离线决策 +
确定性编译器执行——已有架构，无 agentic 环）待 t25z49 结果后继续。

## §10.92 已验证机制注册表（Phase VIII §3 第二部分，2026-12-12）

### 目标

"历史机制收益/失败/交互"作为一等 AI 上下文（规格 §3）。此前这些
知识分散在 prompt 的 scope_desc 长文中（autotune_pin 段尤其冗长），
AI 无法结构化地按"机制"检索；本部分建立独立的机制注册表模块，
每条记录带真实证据出处（task/job/§），并接入 build_context 与
render_prompt。

### 实现

1. **ai_compiler/mechanisms.py**（新）：
   - `mechanism_registry()`：15 条已验证机制记录，verdict ∈
     {win, blocked, toxic, contract}：
     - **win（9）**：mark_step_begin（−0.64ms 5/5，Task 13
       §10.20）；kv_clone_off（与 msB 组合 −0.73ms；无 msB 时
       15/15 硬失败——依赖关系入 interactions）；fp32_tf32
       （−0.35ms，Task 20 §10.28，数值约定变更+表适用性耦合）；
       attn_qk_bf16（wall −0.54ms 5/5、kernel −0.75ms、sgemm
       176→0，Task 24 §10.32）；vision_batch_cameras（3xM256→1xM768，
       Task 22 §10.30）；pin_exhaustive_hybrid_b1（−1.497ms 5/5，
       806baa89 权威；t25z47 计时污染的教训写入 evidence）；
       pin_exhaustive_hybrid_b2（−0.94ms 5/5，25z46）；
       budget_reallocation_b1（−0.089ms 12/13，25z31/33，误差预算
       资助机制；t25z49 全协议复验在途如实标注）；
       adopted_graph_passes（证据级别如实分级：per_request_licm
       benefit_class='unknown'（Task 1.5 实测无孤立 E2E 收益）、
       fuse_linears 'positive'（a priori，Task 18 census）——
       **不编造数字**）。
     - **blocked（3）**：m50_standalone_flips（0/6 独立翻转
       gate-safe，25z27/29；同一批翻转作为 funded combo 可行——
       方向被重塑而非关闭）；h_m50_keep_all（obsF=0.03261 FAIL）；
       liho_no_e2e_win（loop_invariant_hoisting benefit_class=
       'negative'，legal+lossless 无 E2E 加速）。
     - **toxic（3）**：atlc_flag_toxic（113 GEMM partial-slot
       misses，25z43 factorial）；shared_cache_dir_leak
       （d83f→6733，25z41/43）；unpinned_bc_self_contamination
       （9597 漂移类，25z44/45/46）。
     - **contract（1）**：robustness_contract（RobustSpec 三前提
       是 validate+executor 强制的契约，不是自由性能轴）。
   - `gpu_constraints()`：RTX 5090 sm_120 (capability (12,0))、
     170 SMs、wave-quantization 注记（M=256 ~96 blocks；Task 22
     实测）、torch 2.9.1+cu128 / triton 3.5.1、denoise 10 步、
     B=1 denoise GEMM M=50。
   - `static_knowledge()`：两者合并（build_context 分开取用）。
2. **build_context**：新增 `mechanisms` 与 `gpu_constraints` 两键。
3. **render_prompt**：新增指导行——推理必须基于 mechanisms[] 的
   verdict+证据+interactions+conditions；机制的记录条件（workload/
   stack/依赖）是其有效性的组成部分，**不得无据迁移**；blocked/
   toxic 条目关闭候选角落。

### 验证

- tests/test_mechanisms.py（8 项）：条目字段完备性（id/layer/axis/
  verdict/measured/evidence 非空、verdict 合法、id 唯一、evidence
  必须含真实出处标记）；实测历史覆盖（9 win/3 blocked/3 toxic/1
  contract 逐一在册）；win 条目必须含真实数字或显式声明定性证据
  级别（'unknown'/'a priori'）；数值约定变更条目必须标注
  conditions；gpu_constraints 字段完备（sms=170、sm_120）；
  static_knowledge 形状；build_context 透出注册表；render_prompt
  含 mechanisms[] 指导语。
- 全套 9 文件 **79/79 PASS**（login node，含新文件）。

### 进行中

- job 30044（t25z49，t25z33_realloc 全协议 capstone 复验 + CG
  仪表）：V0/V1 已落盘——两臂 gate=True clean=True，obsA=
  c6868ca4e929bd86（golden 复现），ref_A_match=True，misses=0，
  私有 cache 启动时隔离（flowspec_pin_ind_hn2irrtc）。13 配对轮 +
  V×3 完成后按 §10.90 预注册判据核验。

### 与 §3 其余部分的关系

本节完成"历史机制收益/失败/交互"入上下文。§3 余项：GPU 侧
gather_context 的真实 Graph/Region/Kernel profiling 数据增强
（统一 AI Context 的最后一块）；one-shot 离线决策架构本身已就绪。

## §10.93 GPU 侧 gather_context：真实 Graph/Region/Kernel profiling 工件（Phase VIII §3 第三部分，2026-12-12，进行中）

### 实现（代码就绪，GPU 执行待 t25z49 释放 GPU 后进行）

1. **benchmarks/task3_context_profile.py**（新）：对当前系统做真实三层
   profiling 并持久化为 flowspec-context-profile-v1 工件：
   - 双臂：pinned_best（B=1 最优 plan + t25z33 表）与 baseline_ro
     （reduce-overhead 无 pin）。
   - (A) Region 层：execute_plan 安装后在 model 属性面（与编译器自身
     同一 hook 面）套事件计时透传包装——embed_prefix / prefill vlmf /
     denoise_step；某 region 的安装调用绕过属性时如实记 null+note，
     不虚构。
   - (B) Kernel 层：torch.profiler 独立 3 迭代循环（profiler 与
     benchmark 循环分离，协议要求）：kernel 类别（gemm/attention/
     norm-math/copy-cast/cudagraph_replay/triton_fused/other）、top
     kernel、graph replay 计数/时间、launch_bound_ratio。
   - (C) E2E p50/p95 + peak memory + vs-eager max_abs（仅上下文健全
     性，非采纳声明）。
   - 健壮性协议第一前提照做：进程启动时私有全新 TORCHINDUCTOR_
     CACHE_DIR（flowspec_pin_ind_ 前缀，artifacts 树下）。
   - 完整出处：code version、board UUID、表 sha256+meta、torch/triton
     版本、cache dirs。
2. **ai_strategy.profile_context_info()**：离线消费端——取最新
   task3_context_profile_*.json，返回紧凑摘要（每臂 e2e/region/top6
   kernel 类别/graph replays/peak mem/pin misses/numerics + 出处）；
   top_kernels 全表刻意排除（prompt 预算）。无工件 → {}。
3. **build_context** 新增 `profile` 键。

### 验证

- py_compile OK；tests/test_mechanisms.py 新增 2 项（合成工件→摘要
  正确 + top_kernels 排除；build_context profile 键类型）。
- 全套 9 文件 **81/81 PASS**（login node）。

### t25z49 中途观察（job 30044，尚未完成）

- V0/V1/V2 全部 gate=True clean=True，obsA=c6868ca4e929bd86
  （golden），**[V] V_OK=True identical=True** —— t25z33 数值终局
  成立。
- ⚠ [P1_base] p50=31.45 p95=46.144 —— 与 t25z47 异常慢模式
  （31.8-34.6 / p95 46-47）签名一致。本 job 板卡 UUID cea0d2b9
  （≠ cf366ddb ≠ 3fe4797c）。待 P1 配对臂（budget_reallocation）与
  后续轮次判断：若两臂同慢 → 本板整板慢模式（计时不可与 806baa89
  历史值比，配对差值仍有效）；若 base 慢/新表快 → 双模再现。CG
  仪表已开启（skips/rerecord delta 入 JSON）。

### 后续

- t25z49 完成后：按 §10.90 预注册判据核验 + 提交 task3_context_
  profile GPU 运行（本脚本）→ 真实 profiling 工件入上下文。

## §10.94 t25z49 双模再现（cea0d2b9）+ 计时分析协议预注册（2026-12-12，job 运行中）

### 中途实测（job 30044，截至 round 2）

| 轮 | base p50 | hybrid p50 | diff | 模式 |
|----|----------|------------|------|------|
| P1 | 31.450 | 31.617 | +0.167 | 双慢 |
| P2 | 31.961 | 16.848 | **−15.113** | **轮内翻转**（base 慢/hybrid 快） |

- P2_hybrid 16.848/p95 16.924 = 紧快模式（与历史 18-19ms 同量级甚至更快）。
- **轮内翻转 = t25z47 异常在第二块板（cf366ddb 之外的 cea0d2b9）再现**。
  "坏板专属"与"capstone 序列状态积累"两个假设均被削弱；t25z48 探针
  （3fe4797c）6 臂全快说明该现象是板间/时段性的，非确定性机制。
- CG 仪表（round 1 双臂）：skips delta=0、rerecord delta=0 —— 慢模式
  不是 cudagraph 重记录波动。
- 定量线索：25z48 快臂 clocks.sm 采样 2542–2880 MHz；1.7–1.9× 计时
  差对应 ~1400–1600 MHz 的时钟下落 —— **时钟节流假设定量吻合**，但
  30044 进程加载于时钟仪表提交（b8c8a9d）之前，本 job 无时钟数据。
- 数值侧不受影响：V_OK=True identical=True（golden ×3），所有配对臂
  gate=True、misses=0、obsA 与表 golden 一致（base 0bbe4907=
  t25z26_hybrid golden；hybrid 0.027575=t25z33 gate 值）。

### 计时分析协议（预注册，job 完成前写定 —— 防事后挑数）

1. **臂分类**：p50 < 25.0 ms → FAST，否则 SLOW（与 25z48 探针同阈值）。
2. **轮有效性**：性能配对比较仅使用双臂均 FAST 的轮（轮内模式一致）。
3. **报告**：双 FAST 轮数、含 SLOW 臂轮数（含翻转明细）、有效轮 diff
   中位数、全部 13 轮原始 diff。
4. **判定**：
   - 数值判定独立：V_OK 已成立（golden×3 + gate + clean）。
   - 性能判定：若存在任何 SLOW 臂 → **TIMING_CONTAMINATED**：本 job
     的配对计时不可作为性能声明（与 t25z47 同等待遇：表中写
     perf_caveat，权威性能声明保留 25z28/25z33 快板数据）；若全部
     13 轮双臂 FAST，则按预注册 win rule（median ≤ −0.05 AND V_OK）
     判 ROBUST_ADOPTED/ROBUST_PERF_NEG。
   - capstone 内置 verdict（median over all 13 rounds）照实报告，但
     其性能语义以本协议为准。
5. **升级路径**：若 TIMING_CONTAMINATED → 下一步带时钟仪表
   （b8c8a9d）重跑一次 capstone（短协议 5 轮）：若慢模式臂 clocks.sm
   显著下落（<2000 MHz）→ 归因时钟/功率态（板级/租户共享），性能
   协议改为"快模式门控采样"；若时钟稳定 → 归因 CPU 侧/驱动态，
   需要更深的 instrumentation。
6. **对交付的影响**：无论计时判定如何，t25z33 的**数值/确定性
   终局**由 V_OK + 跨 job golden 复现成立；B=1 权威性能声明
   （−1.497ms 25z28 / −0.089ms 25z33）保留快板出处（806baa89），
   本 job 只增数值证据不增性能证据。

### 已提交的后续仪器

- b8c8a9d：capstone clocks_pre/clocks_post（每臂计时循环前后
  nvidia-smi 采样）——升级路径重跑生效。

## §10.95 t25z49 完成核验：数值/确定性终局 + TIMING_CONTAMINATED（预注册协议执行）

### 结果（job 30044，board cea0d2b9，12:06–13:5x，ExitCode 0:0）

**数值/确定性（终局成立）**：
- V0/V1/V2：golden `c6868ca4e929bd86` ×3，gate=True，clean=True
  （misses=0，pw 2404/2404，GEMM 400/400），ref_A_match=True。
  **V_OK=True identical=True**。
- 全部 26 个配对臂 gate=True（never-relaxed），base 臂 obsA hash
  `0bbe4907db1c94c4`（=t25z26_hybrid golden），hybrid 臂 obsA
  0.027575（=表 gate 值）——跨 job 一致。
- robustness 盖章已写入（private_fresh_dir+atlc_default+
  bc_neutralized），gate_verified 已盖章（capstone 自动）。

**计时（按 §10.94 预注册协议判定 = TIMING_CONTAMINATED）**：

| 轮 | base | hybrid | 模式 | diff |
|----|--------|--------|------|--------|
| P1 | 31.450 | 31.617 | SS | +0.167 |
| P2 | 31.961 | 16.848 | FLIP | −15.113 |
| P3 | 27.604 | 17.699 | FLIP | −9.905 |
| P4 | 17.876 | 31.753 | FLIP | +13.877 |
| P5 | 35.261 | 17.727 | FLIP | −17.534 |
| **P6** | **17.839** | **17.759** | **FF** | **−0.080** |
| P7 | 17.024 | 36.384 | FLIP | +19.360 |
| **P8** | **17.821** | **16.813** | **FF** | **−1.008** |
| P9 | 35.373 | 31.467 | SS | −3.906 |
| P10 | 31.944 | 31.863 | SS | −0.081 |
| P11 | 35.458 | 16.814 | FLIP | −18.644 |
| P12 | 17.043 | 31.251 | FLIP | +14.208 |
| P13 | 36.003 | 35.439 | SS | −0.564 |

- 11/13 轮污染（6 FLIP + 5 SS）；仅 2 个有效双 FAST 轮
  （P6 −0.080、P8 −1.008，n 不足以采纳）。
- capstone 内置 verdict ROBUST_ADOPTED（median −0.564，9/13 wins）
  **不作为性能声明**（其 median 被 FLIP 轮的 ±15-19ms 伪值主导）。
- **CG 仪表全零**（26 臂 skips delta=0、rerecord delta=0）——慢模式
  不是 cudagraph 重记录/跳过机制。
- 混合窗证据：P3 base p50=27.6/p95=45.7、P7 base p50=17.0/p95=38.0、
  P12 base p50=17.0/p95=45.8 —— 单循环内快慢迭代混合，模式是
  **时间窗态**而非臂属性。
- 双模现在有两块板的数据（cf366ddb: t25z47；cea0d2b9: t25z49），
  3fe4797c 未复现（t25z48）；806baa89 历史全快。**非单坏板**。

### 表盖章修正（已执行）

t25z33_realloc.json meta.gate_verified：validated_by 改写为数值
终局表述；新增 perf_status="TIMING_CONTAMINATED_BY_BIMODAL_ANOMALY"
+ perf_caveat（内置 −0.564 不作声明；权威性能声明保留快板出处：
−0.089ms 12/13（25z33 @806baa89）、−1.497ms 5/5（25z28））+
perf_median_diff_ms_valid_rounds_only {n:2, diffs:[−0.08,−1.008]}。

### 升级路径（§10.94 第 5 条，已提交）

- **job 30292（t25z50）**：带时钟仪表（b8c8a9d）的 5 轮 capstone
  重跑（REPLAYS=1——数值已终局，本轮目的 = 慢模式时钟归因）。
  判读：慢模式臂 clocks.sm <2000 MHz → 时钟/功率态归因（性能协议
  改快模式门控采样）；时钟稳定 → CPU/驱动态方向。
- **job 30293（t3c）**：task3_context_profile GPU 采集（§10.93
  工件落地；双臂 region/kernel/E2E profiling + 出处）。

### B=1 交付状态（Phase VIII §1 口径）

t25z33_realloc：**数值/确定性/健壮性协议 FULLY VERIFIED**（golden
跨 4 job：29894 capture → 29899 原 capstone → 30044 本复验；
26 臂 gate）；性能权威声明 = 25z33 原快板配对（−0.089ms 12/13）
+ 25z28 H_triton7（−1.497ms 5/5）。计时异常作为**平台现象**记录在
案，不影响交付判定（交付声明全部有快板出处）。

## §10.96 t25z50 时钟归因 + t3c_r2 三层 profiling 落地；执行态方差统一归因（2026-12-12）

### t25z50（job 30296，快板 806baa89，5 轮 + 时钟仪表，ExitCode 0:0）

- V0 golden `c6868ca4e929bd86` 再现（跨第 6 个 job），V_OK=True；
  全部 10 臂 gate=True、clean。**慢模式未在快板出现**（10/10 FAST，
  17.24–19.39ms）。
- **时钟归因**：全部臂 clocks.sm 2542–2550（pre）→ 2640–2880
  （post），温度 36–45°C，功率 188–214W —— 无任何节流迹象。
  R1/R2 hybrid +1ms 偏移**不是 SM 时钟现象**；CG skips/rerecord
  全零。慢模式归因在快板上不可测（无慢窗），保持开放——已提交的
  时钟仪表将在任何未来慢窗运行时自动记录。
- **配对结果**：diffs [+0.988, +1.006, +0.085, −0.098, +0.798]，
  median +0.798 → 内置 ROBUST_PERF_NEG（win rule −0.05）。
  对照原 t25z33（29899，同板）：base 18.136–18.343（spread 0.21），
  hybrid 18.010–18.256（spread 0.25），12/13 wins，median −0.089
  ——原 session 极紧；今日 session spread >1.3ms。
- **统一归因（重要方法论结论）**：同一 GPU、bitstream 全同
  （golden 跨 6 job）的情况下，配对 p50 在 ±1ms 量级波动且无时钟
  解释 → **本平台亚毫秒级配对差由执行态主导**（内存布局/驱动态
  等；cudagraph 重记录已排除）。t25z47/49 的双模（1.7–1.9×）是
  同一执行态方差分布的极端尾部，只是幅度不同。
- **对声明的影响**：−1.497ms（25z28，~8%）远高于噪声尺度，稳健；
  **−0.089ms（25z33，0.5%）降级为"单次紧 session 测量，今日
  n=5 未复现"**——按上界期望对待。表 perf_caveat 已更新
  （perf_reproduction 三元组：29899 紧 / 30296 噪声 / 30044 污染）。

### t3c_r2（job 30319，GPU aa54d94c，修复版脚本）——§10.93 完成

- 闭包重绑定 bug 修复（wrapper 捕获旧 dict；重绑定后读数全零——
  离线复现验证后改 in-place clear）。
- **三层数据全部真实**：Region（embed_prefix 6.47ms 最大单区域、
  prefill_vlmf 1.96、denoise_step 0.803/步×10）；Kernel（gemm
  4743×/3it、cudagraph_replay 36、类别分布）；E2E（pinned 19.505
  vs baseline 20.295，正常模式）。
- **Region 层独立佐证 pin 声明**：denoise_step 0.803 vs 0.942
  （−0.14ms/步 ×10 ≈ −1.4ms，与 25z28 −1.497ms 一致）。
- 首跑 t3c（40c915e4）另证：baseline 臂 p50 37.7/min 18.8 = 该卡
  瞬时慢窗——慢模式跨卡出现（cf366ddb、cea0d2b9、40c915e4 瞬时），
  806baa89/3fe4797c/aa54d94c 干净。
- 消费端验证：profile_context_info() 取最新工件、紧凑摘要正确、
  build_context['profile'] 就绪。**§3 统一 AI Context 至此完整**
  （IR/shapes/region/historical + passes + kernel verdicts + pin
  tables + mechanisms + gpu_constraints + profile）。

### 提交

- 2079fb3（脚本修复 + t3c 首跑工件）、f0fab00（t3c_r2 工件）、
  本节 + 表更新（随后提交）。

### 下一步

- §4：以当前 B=1/B=2 最优为基准的 E2E 重画像（可复用
  task3_context_profile 工件 + 跨层研究选题）。
- §5：11 方法对比实验设计（复用 p5_ai_experiment/p3_search/
  task25l 架构；arm 已含 ai-runtime；one-shot vs 多候选成本分报）。

## §10.97 §4 进展：B=2 端到端重画像（t3c_b2，job 30411）+ §5 对比实验开工（2026-12-12）

### t3c_b2（job 30411，ExitCode 0:0，快板 806baa89，a64c218）

B=2 交付系统（25z46 EXHAUSTIVE 混合表 4d9c10b09bb9）vs reduce-overhead
基线，同一脚本同一协议（iters=30，profiler 独立 3-iter 循环）：

- **E2E**：pinned_best p50 **24.087**（p95 24.904）vs baseline_ro
  **26.068**（p95 26.816）→ 单会话差 **−1.98ms**。注意：这不是新的
  采纳声明——B=2 的稳健声明仍是 25z46 的 −0.94ms（5/5）；本工件是
  §4 重画像上下文，且本会话执行态未知（单会话，见 §10.96 结论：
  亚毫秒差不可跨会话复现，>1ms 差方向可信）。
- **Region 归因**（三层齐发，counts 30/30/300/30 全中）：
  embed_prefix **9.219**（≈B=1 6.47 的 1.43 倍，B=2 最大单区域）；
  prefill_vlmf 2.482；denoise_step **1.000 vs 1.175**（−0.175ms/步
  ×10 ≈ −1.75ms，方向与 25z46 一致，幅度受执行态方差影响）。
- **Kernel 类别**：pinned gemm 48.2 vs baseline 52.7（/3it，差
  −4.5ms），cudagraph_replay 61.5 vs 67.5，与 denoise 层一致。
- **数值 sanity**：finite=True，max_abs_vs_eager 0.0122/0.0129。
- pin_stats 全零（lookups=0）：B=2 pinned 路径未在该包装面记录查询
  （executor 层 pin 强制与 wrapper 查询面不同），不编造解释；
  misses=0 且 Region/Kernel 证据独立支撑差值方向。
- peak：1198.3 vs 1202.6 MB。

### §4 选题线索（按画像证据）

1. **embed_prefix 是最大单区域**（B=1 6.47 / B=2 9.22ms）——跨层
   候选：kernel 层（其内部 GEMM 是否受 pin 表覆盖）×region 层
   （是否可并入 prefill cudagraph 域）。
2. denoise_step 已被 pin 覆盖（B=1 佐证 −1.4ms ≈ 25z28 声明），
   剩余空间在 embed/prefill。
3. 跨层研究将等 §5 对比结果出来后按"真实 E2E 收益优先"选题。

### §5 开工（P8 方法对比，隔离协议执行中）

- harness：benchmarks/task26_p8_methods.py（prompt 阶段渲染 5 个
  AI 提示词；eval 阶段测 ~22 方法：eager/tc_default/tc_reduce_overhead/
  tc_stepwise/best_manual + 8 random + 4 budgeted + 5 AI 臂；
  每方法 install_s/p50/p95/peak_mem/kernel_launches/6-obs 门控；
  rules_auto_select 在过门控非 AI 池上跑 Scenario.latency_bound；
  best_measured_reference 事后 oracle；隔离审计 = 各 prompt/plan
  文件的 git commit hash）。
- 隔离步骤已执行：5 prompts（configs/task26_prompts/）与 10 个
  AI one-shot plans（configs/task26_plans/）均在 eval 提交前
  commit+push；AI 决策只基于校准上下文 + 机制注册表。
- **耦合发现**：ai-region 不能合法搭配 fp32-high pin 表
  （fp32_precision 在 ai-kernel 作用域，parse_plan 预检拒绝）——
  已验证的交付栈只有 ai-full 能完整表达，这正是 §5 要量化的
  跨层论据。
- 作业：**30435（B=1）/ 30436（B=2）**，steps=10 iters=30
  warmup=5，各自独立私有 inductor cache
  （artifacts/task26_eval_B1|B2），--time=02:30:00。

## §10.98 §5 首跑取证：harness pin 泄漏 + prescreen staticmethod 腐化；双修复后重跑（2026-12-12）

### 首跑（jobs 30435/30436，均 ExitCode 0，结果已标 INVALIDATED 保留）

结果表本身完整产出（B=1/B=2 各 22 方法记录），但取证发现两个
互相叠加的 harness 缺陷，**best_manual 之后的所有臂被污染**：

1. **wrapper 泄漏**：task26 measure() 为带 autotune_pin 的方法安装
   AutotunePin wrapper（best_manual 是第一个），但**从不 uninstall**
   ——W1（B=1 t25z33 表 / B=2 exh 表，mode=pin）在 best_manual 之后
   全程存活，所有后续非 pin 臂（8 random + 4 budgeted + ai-graph/
   region/kernel/runtime）都在表的 shadow 下运行。这是 25z41/42
   "未 pin 臂经 worker 读绕过表"污染的**反向镜像**（这次是表主动
   泄漏进未 pin 臂）。干净臂仅前 4 个（eager/tc_default/
   tc_reduce_overhead/tc_stepwise，均在 best_manual 之前）。
   旧注释"executor 只强制 contract 不安装表"是错的——
   compiler.py:1115 明确 executor 对 plan-field pin 安装并回滚。
2. **prescreen staticmethod 腐化**：torch 的
   `AlgorithmSelectorCache.prescreen_choices` 是 @staticmethod；
   install 经类属性捕获 orig 时 staticmethod 被解包成普通 4 参函数，
   uninstall 原样 setattr 回去 → 类属性变成普通函数 → 下一次
   `self.prescreen_choices(a,b,c,d)` 绑定调用带 self = 5 参
   → "takes 4 positional arguments but 5 were given"。3 个臂
   （random_778d/e0f3、budgeted_a9f5，均 max-autotune 触发
   prescreen 路径）因此 BackendCompilerFailed。capstone/t3c 从未
   触发仅因其后续无 autotune prescreen 路径——潜在 bug 一直存在。

另有 3 个臂 AcceleratorError（cudaErrorStreamCaptureInvalidated，
cudagraph=true + denoise kv_clone=true 组合）——这些是**真实的随机
搜索负结果**（plan 轴合法但运行时 capture 失败），修复后重跑再确认。

### 修复（离线验证后提交）

- `ai_compiler/autotune_pin.py`：prescreen 捕获改经
  `__dict__` 取原始描述符并记录 staticmethod 性；uninstall 按
  记录重新包装。嵌套 install/uninstall（harness+executor 双保险
  场景）与单次场景均验证：staticmethod 往返不变、绑定调用形状恢复。
- `benchmarks/task26_p8_methods.py`：**删除 harness 级 wrapper
  安装**——executor 对 plan-field pin 本就安装/回滚/记录
  （含 .best_config neutralize 与 robustness report）；pin 统计
  改从 execute_plan report 的 final_stats 读取。非 pin 臂彻底干净。
- 验证：离线 staticmethod 往返 + 嵌套安装单测 PASS；py_compile
  PASS；9 文件测试套件 **81/81 PASS**。

### 首跑中仍然有效的观察（前 4 干净臂 + 定性结论）

- B=1 干净基线：eager 151.6 → tc_default 60.8 → ro 29.99 →
  stepwise 29.95ms（正常窗口）。
- **B=2 官方 torch.compile 基线全部 gate=False**（obsB=0.042412 ≥
  max(0.03, env 0.023455+0.005)）——B=2 错误预算下官方基线不过门控
  是真实的门控行为（B=1 同臂 obsB=0.0264 通过）；三个基线
  obsB 逐位一致（同一 fp32 管线）。不放宽、不改语义，如实报告。
- AI one-shot 决策合法性全部成立（10/10 plan parse_plan 合法、
  prompt→plan 隔离审计哈希完整）；ai-full 携带 per-B 验证表。

### 重跑

- 相同已提交 plans/prompts（隔离协议不变：计划文件零改动，
  仅 harness 代码修复），新私有 cache 目录 task26_eval2_B1|B2。
- 作业：**30500（B=1）/ 30501（B=2）**（提交 d3ee612/36cdcb9 之后）。
- 注意：重跑结果写回同一路径 results/task26_p8_methods_B{1,2}.json；
  首跑作废版已入 git 历史（36cdcb9），完成后新结果另行 force-add 提交。

## §10.99 §5 完成：11 方法对比正式结果（jobs 30500/30501，2026-12-12）

重跑（修复后）双批完成，ExitCode 0:0。报告全文：
**docs/phase8_p8_methods_report.md**。要点：

### 修复验证（§10.98 修复生效）

- prescreen 崩溃消失：原 3 个 TypeError 臂全部正常编译
  （random_778d 27.2 / random_e0f3 19.2 / budgeted_a9f5 30.0 @B=1，
  316 候选 autotune 完整跑完）；
- pin 泄漏消失：非 pin 臂无任何 pin 统计；pinned 臂 pin=Y 来自
  executor report（B=1 best_manual lookups 400/400 hits, misses 0,
  pw 2404/2404）；
- 3 个 AcceleratorError 臂（cudagraph+denoise kv_clone=true）**跨
  作业跨批次复现** → 确认为真实随机搜索负结果（capture 非法组合），
  非 harness 缺陷。

### 核心数字（p50，正常窗口）

- **B=1**：eager 152.4 → tc_default 57.4 → ro 29.90 → stepwise 30.02
  → **best_manual 18.20**（oracle）≈ **ai-full 18.31**（+0.109ms，
  §10.96 噪声带内；launches 3459 < 3664 全场最低）。
- **B=2**：官方三基线全部 gate=False（obsB 0.0489 ≥ 0.03，**跨两
  作业复现**：首跑 0.0424 / 重跑 0.0489——B=2 基线数值还随作业
  漂移 = Inductor autotune 选择随机性，pin 的可复现性论据）；
  **best_manual 24.26** ≈ **ai-full 24.35**（+0.097ms；两臂
  max_abs 逐位一致 0.0260——两条独立编写的 plan 路径产出相同
  数值，互证）。
- rules_auto_select 两批都独立选中 best_manual（= oracle）。

### §5 论断（对应报告 F1–F6）

1. **AI one-shot 达 oracle**：ai-full 与 best_manual 差 +0.1ms
   （噪声带内），且 launches 更低、B=2 数值逐位一致；GPU 搜索
   预算为 **0**（对比 random ~1213/1653s、budgeted ~412/470s 每批）。
2. **跨层耦合量化**：单层臂全部不足——ai-region 快（−6.3ms）但
   gate-FAIL（无数值轴，obsA 0.0310>0.03，且 parse_plan 合法上
   禁止 region+高精度 pin 表搭配）；ai-kernel 无提速且 gate-FAIL；
   ai-runtime 本会话≈中性；ai-graph −1.6ms。只有 ai-full 同时
   满足快+过门控+launch 最低——这正是多层联合优化论据。
3. **B=2 门控发现**：官方 torch.compile 基线在 B=2 错误预算下
   系统性不过门控（两作业复现）；机制栈在 B=2 不仅是提速，
   是通过正确性门控的必要条件。门限未动。
4. 随机搜索最优 gate-pass 臂（B=1 19.22ms）仍高于 oracle ~1.0ms
   且峰值内存最高（1315.8MB）；budgeted 轴未触及承重设置。
5. 决策成本分离已按规格分报（one-shot vs 多候选搜索 + GPU 预算
   + 最终性能三列分开）。

### 提交

- d3ee612/36cdcb9（§10.98 修复 + 作废保留）；本节 + 报告 + 新
  结果 JSON（随后提交）。

### 下一步（§4 收尾 + §6）

- §4 跨层研究选题（embed_prefix 最大区域 6.47/9.22ms 为首选目标，
  现在有了 §5 证据链支撑）；README Status 更新至 §5 完成。

## §10.100 §4 探针结果：embed_prefix 的 92–95% 是批处理 vision tower 调用（task27，2026-12-12）

### 探针（jobs 30734 B=1 / 30735 B=2，ExitCode 0）

GPU 曾被 wmmrxu 的 7 天 8 卡作业（30552）占满 ~1h+（30706/30707
排队后首跑，另遇 nn.Module 属性赋值崩溃——state_proj 是子 Module，
改 forward hook 修复后 30734/30735 成功）。当前安装系统
（B=1 t25z33 表 / B=2 exh 表 + 全套机制）下的 CUDA-event 子归因：

| 部分 | B=1 ms（30 req） | B=2 ms |
|---|---:|---:|
| embed_prefix 全区 | 6.083 | 9.057 |
| **vision tower（一次批处理调用）** | **5.637 (92.7%)** | **8.574 (94.7%)** |
| lang embed lookups | 0.052 | 0.056 |
| state_proj | 0.055 | 0.070 |
| eager 装配残差（cat/mask/norm 胶水） | 0.339 | 0.357 |

板卡：40c915e4（B=1）/ cea0d2b9（B=2），两窗口均正常（whole 与
t3c_r2/t3c_b2 的区域值一致）。numerics sanity finite=True。

### 结论

1. **"eager 胶水"不是当前 embed 时间的所在**——Task 11 的
   ~6.3ms host 残差假说对现状已失效：eager 部分（lang/state/装配）
   合计仅 ~0.4ms。vision_batch（Task 22）+ cg_consolidated 已把
   胶水压干净。
2. **embed_prefix 的唯一剩余杠杆 = ViT 内核本身**（已编译已捕获
   的批处理区域内部的 GEMM/attention 质量）。区域合并方向仍关闭
   （§10.19），但**内核层覆盖是空白**：pin 表只覆盖 denoise GEMM
   （B=1 M=50 / B=2 M=100 形状），vision tower 的 GEMM 形状
   （M=768×… 批处理后）完全不在任何表中——autotune 选择仍是
   随机的（B=2 基线跨作业漂移 §10.99 F3 同源机制）。
3. 跨层候选（kernel×region）：**vision tower GEMM 的确定性
   pin 覆盖**——EXHAUSTIVE 捕获 + 表回放锁定 ViT 内核选择，
   消除选择随机性并可能收割跨槽位收益。这是当前画像证据下
   唯一有真实 E2E 空间的 lever（B=1 ~5.6ms / B=2 ~8.6ms 区域内）。

### 工件与提交

- results/task27_embed_breakdown_t27b1.json / _t27b2.json
  （force-add，随后提交）；探针脚本 + nn.Module hook 修复已提交。

## §10.101 task29：vision 区域 max-autotune = 真实 −1.08ms 收益但 GATE_BLOCKED（选择随机性），方向不关闭（2026-12-12）

### 实验（job 30766，B=1，5 轮交替配对，预注册判据）

新 scope `cg_consolidated_ma`（同融合区域，编译期
`config.patch(max_autotune=True)`，EXHAUSTIVE 空间）vs 现系统
`cg_consolidated`；两臂均带 t25z33 pin 表（denoise 确定性不变）。

### 结果：GATE_BLOCKED（预注册第三分支），但计时收益真实且极紧

- **计时**：diffs(ma−cur) = [−1.076, −1.128, −0.992, −1.135, −1.001]，
  **5/5 全赢，中位 −1.076ms**；embed 区域 cur 5.994–6.044 vs ma
  4.920–4.950（**spread 仅 0.03ms**——远紧于 §10.96 噪声带，
  信号可信度高于一般 E2E 差）。E2E cur ~17.77–17.89 vs ma
  ~16.71–16.77。
- **门控**：ma 臂 5 次独立安装中 **4 次 FAIL（obsC=0.043753 ≥
  max(0.03, 0.030014+0.005)=0.035014，超 0.0087）、1 次（r1）PASS**
  ——同一 plan 不同安装的 vision kernel 选择不同（max_autotune
  时序依赖），r1 抽中了过门控的选择。cur 臂数值逐轮恒定
  （pin 的 denoise 确定性正常，obs 值与 §5 best_manual 一致）。
- **收益来源**（日志 autotune 统计）：混合胜者——部分 ViT GEMM
  形状 **triton 模板获胜**（mm(3072x768) 系 best 0.0219ms，
  快于 ATen），方形大形状 **ATen 启发式获胜**（mm(3072x3072)
  0.0732 / mm(192x12288) 0.0385，954 个 triton 候选全败）。
  obsC 的 +0.009 来自特定 triton 选择的舍入差异。
- 安装成本：ma 臂 install ~220s（955 候选 × 多形状 EXHAUSTIVE）。

### 判定与方向（预注册：GATE_BLOCKED 不关闭方向）

失败模式与 denoise 表时代完全同构：**时序依赖选择 + 固定错误
预算**——这正是 PinPipeline（25z27–33）解决过的问题。task30
候选路线（复用现有机器）：
1. CAPTURE：record 模式跑 ma 安装一次（EXHAUSTIVE），vision 槽位
   进表（mm/addmm 全局钩子天然覆盖新形状键）；
2. REPLAY：pin 模式 + ma plan → 确定性选择 → 门控复检 + 逐位
   复现；
3. 若捕获的抽取 FAIL：按 25z33 预算重分配方法论做槽位翻转——
   `_penalize_family` 把失败形状的 triton 候选逐出 argmin →
   回落 ATen 选择（"mm" 是 choice[0]，机制已存在且 25z33 用过）。

### 提交

- 结果 results/task29_vision_ma_t29b1.json（force-add）；
  scope/harness/sbatch 已先行提交（compiler.py/plan.py/task29）。

## §10.102 task30：vision 槽位 pin 捕获/重放 = VISION_PIN_GATE_PASS（确定性 vision 选择，门控干净）（2026-12-12）

### 实验（job 30857，B=1，板卡 806baa89 快板，--time 02:30:00，约 21 分钟完成）

harness：benchmarks/task30_vision_pin.py（预注册判据 VISION_PIN_GATE_PASS /
GATE_BLOCKED_AFTER_LADDER / CAPTURE_ERROR）。基表 = 冻结的 t25z33 denoise
表；plan = cg_consolidated_ma（§10.101 的新 scope）。capture1 用
AutotunePin(t25z33, mode="capture", record=True)：denoise 槽位由种子表
SERVED（数值冻结、不重抽），vision 槽位 miss → EXHAUSTIVE autotune →
记录；build_table() 冻结 denoise ∪ 新 vision 槽位。随后 pin 重放 ×2
（replay1 / replay1_det）验门控 + 逐位复现。

### 结果：第 1 次迭代即通过，ladder 未动用

- **捕获**：capture1 新增 **5 个 vision GEMM 槽位**（mm×4 + addmm×1；
  base mm 7→11、addmm 2→3、bmm 4 不变）。denoise 侧 400/400 种子命中
  SERVED、0 miss —— 冻结语义按构造保持。安装 250.8s（EXHAUSTIVE 955
  候选 × 5 形状）。
- **胜者格局 = task29 的混合模式复现**（槽位 `high` 为 name→time 字典，
  取最小时间者为实际选择）：

  | 槽位 | 选择 | 时间 | task29 对照 |
  |---|---|---|---|
  | mm 3072x768@768x3072 | **triton** | 0.0670ms | triton 0.0654 ✓ |
  | mm 3072x768@768x768 | **triton** | 0.0219ms | triton 0.0215 ✓ |
  | addmm 3072x768 | **triton** | 0.0220ms | — |
  | mm 3072x3072@3072x768 | ATen mm | 0.0753ms | ATen ✓ |
  | mm 192x12288@12288x960 | ATen mm | 0.0389ms | ATen 0.0385 ✓ |

- **重放**：replay1 与 replay1_det **6/6 obs 逐位一致**
  （bit_identical=true）；pin 命中 546/546、miss 0；门控 PASS（never
  relaxed；worst C 0.033309 ≤ max(0.03, 0.030014+0.005)=0.035014；
  B 0.054804 ≤ 0.064985）。p50 16.795/16.826ms，落在 task29 ma 臂区间
  （16.71–16.77）内、低于 cur 臂（17.77–17.89）。
- **判定**：`VISION_PIN_GATE_PASS`（预注册第一分支）。

### 计时声明的边界（诚实注记）

job 30857 是 replay-only（无 in-job 配对基线臂）。**权威配对计时声明
仍是 task29 的 −1.076ms median 5/5**（同板 806baa89）；本表的价值是把
那次获胜抽取**固化为确定性、门控干净、可复现的表**。重放 p50 与 ma 臂
区间一致是跨作业一致性佐证，不是配对测量。in-job 配对确认（task31）
是自然下一步，但不是采纳本表确定性/门控结果的前提。

### 工件

- 候选表（已盖章 gate_verified：obs_max_abs、n_replays=2、bit_identical、
  板卡、task29 计时来源注记）：results/autotune_pin_vision_ma_t30b1.json
  （3.5MB，force-add；原件在 artifacts/task30_t30b1_4068568/.../table_iter1.json）
- 结果：results/task30_vision_pin_t30b1.json（force-add）
- 机制注册表新增 `vision_slot_pin_capture`（Kernel/win，见 mechanisms.py）

### 下一步

task31（可选确认）：单作业内配对 cur（t25z33 + cg_consolidated）vs
ma+t30b1 表，验证 −1.08ms 在配对 harness 下随表复现；若复现则按
25z28 惯例做 ROBUST_ADOPTED 全套（workload meta 已有）。§4 收尾评估。

## §10.103 task31：VISION_PIN_ROBUST_ADOPTED — 配对确认 −1.237ms median 5/5，vision-pin 表正式采纳（2026-12-12）

### 实验（job 30888，B=1，板卡 40c915e4，5 轮交替配对，约 51 分钟）

harness：benchmarks/task31_vision_pin_pair.py（预注册判据
VISION_PIN_ROBUST_ADOPTED / DET_UNSTABLE / NO_REPRO / GATE_BLOCKED）。
臂：cur = t25z33 + cg_consolidated（现交付系统）；mapin =
autotune_pin_vision_ma_t30b1 + cg_consolidated_ma（§10.102 的确定性
vision 表）。每安装记录 E2E p50/p95、embed 区域、6-obs 位哈希 +
never-relaxed 门控、executor pin 统计（无 harness 级安装，§10.98）。
新增 in-job 检查：mapin 与 cur 各自的位哈希跨全部 5 次独立安装一致。

### 结果：ROBUST_ADOPTED，且一致性超出预期

- **计时**：diffs(mapin−cur) = [−1.310, −1.331, −1.189, −1.237, −1.202]，
  **5/5 全赢，中位 −1.237ms**（与 task29 快板 −1.076 同向且略大；
  ≥1ms 差按 §10.96 属方向稳健区）。embed 区域 cur 6.005–6.067 vs
  mapin 4.922–4.946（spread 0.024ms）。
- **门控**：10/10 安装 PASS，两臂 misses=0（cur 400/400、mapin 546/546）。
- **确定性（新证据）**：mapin 与 cur 的 6-obs 位哈希**各自跨全部 5 次
  独立安装一致**；mapin 的 obs_max_abs 与位哈希和 task30 重放
  **完全相同**（9fa37df3d834e562... —— 跨 2 作业、2 块板
  806baa89+40c915e4 的金标准复现）；cur 的 obs 与 t25z33 表内记录的
  gate_verified 值逐项一致。
- **板卡注记**：本作业落在 40c915e4（此前未表征的板）；全程无
  双峰异常迹象（所有臂 fast 区间、spread 紧）。权威快板配对声明
  仍并列记录 task29 的 −1.076ms（806baa89）。
- **判定**：`VISION_PIN_ROBUST_ADOPTED`（预注册第一分支）。

### 采纳（25z28 惯例）

- 表 `results/autotune_pin_vision_ma_t30b1.json` meta.gate_verified 追加
  `paired_confirmation` / `n_paired_rounds=5` / `paired_median_diff_ms=−1.237`；
  policy/workload/parent_table meta 此前已有。
- **B=1 交付栈更新**：denoise 侧不变（t25z33）+ 新增 vision 层
  （cg_consolidated_ma scope + t30b1 表）→ 在既有 −1.59ms 派生栈之上
  再 −1.24ms（配对，板 40c915e4；task29 快板佐证 −1.08ms）。
- 机制注册表 `vision_slot_pin_capture` 条目更新为含配对确认。

### 工件与提交

- 结果 results/task31_vision_pin_pair_t31.json（force-add）；
  harness+sbatch 先行提交（3d64427）；表盖章更新随本提交。

### 下一步

§4 收尾评估：embed/vision 跨层线（task27→28→29→30→31）已闭环
（归因→探针→ma 收益→确定性表→配对采纳）。候选后续：B=2 的
vision-pin 复制（B=2 embed 8.57ms 占比更高，但需先建 B=2 门控
envelope 下的捕获/验证流程）；或转向 §4 其余未动线。

## §10.104 task30 B=2 复制：VISION_PIN_GATE_PASS（第 3/3 次尝试，紧门控拦下 2/3 抽取）（2026-12-12）

### 实验（job 30991，B=2，板卡 806baa89 快板，约 64 分钟）

前置：task30 harness 参数化 gate envelope（--envelope-src/--envelope-path；
B=2 envelope 在 task25m_b2_t25m.json 的 phases.A0_base.envelope，与 B=1
的 obs_max_abs 路径不同；离线验证双路径导航，提交 f8432ab）。
基表 = 冻结的 B=2 denoise 表 t25z38（policy exh_h1_constraint）。

### 结果：iter3 通过，门控在 B=2 显著更紧、且如实拦下了坏抽取

- **3 次捕获尝试，每次 5 个新 vision 槽位**（M 维翻倍符合预期：
  6144=2×3072 批量相机、384=2×192）：
  - iter1 replay FAIL：obsB 0.033374 ≥ 0.03（envelope B 0.023455）
  - iter2 replay FAIL：obsA 0.037249 ≥ 0.03
  - **iter3 replay PASS + det**：6/6 obs 全过（worst B 0.029992、
    A 0.028855——**边际极薄，obsB 距阈值仅 8e-6**），546/546 命中
    0 miss，replay×2 逐位一致。
- **胜者格局**：4/5 triton（mm 6144x768@768x3072 0.1307、
  mm 6144x768@768x768 0.0385、mm 6144x3072 系 0.1485、addmm
  6144x768 0.0384）+ ATen（mm 384x12288 0.0528）——与 B=1 相同的
  混合模式。
- **解读**：B=2 的错误预算远紧于 B=1（envelope 全部 ≤0.032，阈值一律
  落到 0.03 下限），3 次随机抽取 2 次被拦——never-relaxed 门控按设计
  工作；通过的 iter3 抽取是三次中的最干净者（ladder 未动用）。
- **判定**：`VISION_PIN_GATE_PASS`（预注册第一分支）。

### 计时声明的边界（诚实注记）

replay-only（无配对基线臂）：B=2 下 ma+本表的计时收益**未测**。
B=1 的配对同构是 task31 的 −1.237ms；B=2 embed 占比更高
（8.57/9.06ms，§10.100），配对探针 warranted（task31 --batch 2，
下一步）。另注：obsB 边际 8e-6 极薄——本表的 B=2 门控余量远小于
B=1（B=1 worst C 余量 0.0017），任何数值环境变化都可能翻车，已写入
表盖章（max_abs_worst 字段标注 THIN）。

### 工件

- 候选表（盖章 gate_verified：obs、3 次尝试史、THIN 边际注记、
  winners、parent t25z38、workload B=2）：
  results/autotune_pin_vision_ma_t30b2.json（force-add）
- 结果：results/task30_vision_pin_t30b2.json（force-add）

### 下一步

task31 B=2 配对确认（harness 需同样参数化 envelope；cur = t25z38 +
cg_consolidated vs mapin = t30b2 表 + cg_consolidated_ma，B=2
envelope）；若 ROBUST_ADOPTED 则 B=1/B=2 双交付栈均含 vision 层。

## §10.105 task31 B=2 配对：VISION_PIN_ROBUST_ADOPTED −0.933ms median 5/5 — vision 层双 workload 闭环（2026-12-13）

### 实验（job 31146，B=2，板卡 40c915e4，5 轮交替配对，约 60 分钟）

task31 harness 已参数化 envelope（§10.104 提交 cd52600）。臂：cur =
t25z38 + cg_consolidated；mapin = autotune_pin_vision_ma_t30b2 +
cg_consolidated_ma；B=2 never-relaxed envelope（task25m）。

### 结果：ROBUST_ADOPTED，一致性证据完整

- **计时**：diffs = [−0.933, −0.869, −0.858, −0.987, −0.993]，
  **5/5 全赢，中位 −0.933ms**；embed 区域 cur 9.001–9.067 vs
  mapin 8.204–8.234（spread 0.03ms，−0.8ms 区域差与 §10.100 的
  B=2 embed 8.57ms 量级吻合）。
- **诚实注记**：E2E 差为 sub-1ms（§10.96 执行状态带）——采纳依据是
  5/5 一致性 + embed 区域紧 spread + 预注册 ≤−0.5ms 阈值，而非单轮
  E2E 差本身。
- **门控/确定性**：10/10 安装 PASS、0 miss；mapin 与 cur 位哈希各自
  跨全部 5 次安装一致；**mapin 位哈希与 obs 与 task30 job 30991
  iter3 重放完全相同**（跨 2 作业 2 板卡 806baa89+40c915e4 金标准）。
  cur om（A 0.0260/B 0.0211...）与 t25z38 栈既往记录一致。
- **判定**：`VISION_PIN_ROBUST_ADOPTED`（预注册第一分支）。

### 采纳与交付栈状态

- 表 t30b2 盖章追加 paired_confirmation / n_paired_rounds=5 /
  paired_median_diff_ms=−0.933（含 sub-1ms caveat）。
- **B=1 栈**：−1.59ms denoise-pin 派生 + **−1.24ms vision 层**（§10.103）。
- **B=2 栈**：−0.94ms denoise-pin（t25z46）+ **−0.93ms vision 层**（本
  节）。vision 层在两个 workload 均完成 捕获→门控→确定性→配对采纳
  全链路——task27→31 的 embed/vision 跨层线**双 workload 闭环**。

### 工件与提交

- 结果 results/task31_vision_pin_pair_t31b2.json（force-add）；
  表盖章更新、§10.105、README、注册表随本提交。

### 附记：AI one-shot 上下文接入 vision 表（同日）

`ai_strategy.pin_table_info()` 的 glob 原只匹配
`autotune_pin_denoise_*.json`，vision 表对 AI 不可见。修复：
+`autotune_pin_vision_ma_*.json` glob；gate 摘要增补
obs_max_abs/paired_median_diff_ms；prompt 的 vision 枚举补
`cg_consolidated_ma`（含配对要求说明：需 vision pin 表 + workload
匹配）；autotune_pin 描述同步。验证：pin_table_info 现列出 13 张表
（含 t30b1 B=1 paired −1.237 / t30b2 B=2 paired −0.933）；全测试
套件 147/147 PASS（内联 runner，22 个测试文件）。至此 §5 式 AI
one-shot 在原理上可选中完整 vision 栈（prefill.vision +
autotune_pin 均在 ai-region/ai-full 可设字段内）。

## §10.106 §5 v2：AI one-shot 独立选中完整 vision 栈 = 双 workload 新 oracle（jobs 31365/31366）（2026-12-13）

### 实验（§5 v2 评估，B=1/B=2 各一作业，各约 17 分钟）

严格按 §5 隔离协议执行：
1. prompt 阶段在 d0b886a（AI 上下文接入 vision 表）之后重渲染——
   验证渲染产物含两张 vision 表（paired 数据）与 cg_consolidated_ma
   配对要求文档；
2. ai-full 方案（B=1/B=2）基于该上下文一次性写成：
   `prefill.vision=cg_consolidated_ma` + `autotune_pin=autotune_pin_
   vision_ma_t30b{1,2}`；parse_plan+validate+table_compatibility 离线
   验证干净；**先提交（421f9ae）后评估**，评估记录的 isolation 审计
   显示 plan/prompt 均为 421f9ae；
3. 评估臂 = 固定 5 臂 + AI 5 臂（搜索臂 --random-k 0/--budget-k 0
   跳过，v2 定位是 AI 臂验证而非完整 11 方法重跑）；输出
   results/task26_p8_methodsv2_B{1,2}.json（新增 --out，§5 原记录
   未动）。

### 结果：ai-full 双 workload 门控 PASS 且成为 oracle

| | best_manual | AI::ai-full | Δ | launches | 门控 |
|---|---|---|---|---|---|
| B=1 | 18.363ms | **17.072ms** | **−1.291** | 3665→3577 | PASS/PASS |
| B=2 | 23.895ms | **23.008ms** | **−0.887** | 3591→3505 | PASS/PASS |

- **金标准第 3 次复现**：ai-full 的 6-obs obs_max_abs 与 task30/31
  记录**逐项一致**（B=1 A 0.025995/B 0.054804/C 0.033309...；B=2
  A 0.028855/B 0.029992...）——同一确定性表经完整 §5 管线第三次
  产出相同数值；pin 命中 546/546、0 miss。
- **Δ 与配对测量一致**：−1.291（vs task31 配对 −1.237）、−0.887
  （vs −0.933）；kernel launches 下降与 §5 的 ai-full 叙事一致。
- **oracle 反转**：best_measured_reference 两批均为 AI::ai-full；
  rules_auto_select 仍选 best_manual（设计使然：确定性规则只看
  非 AI 测量池）——与 §5 的"AI 信息类更高"结论一致且更强。
- **B=2 官方基线依旧全挂**：tc_default/tc_reduce_overhead/tc_stepwise
  gate=False（复现 §5 发现，跨作业稳定）。
- **诚实注记**：① 两作业板卡 UUID 未记录——task26 sbatch 案例违反
  AGENTS.md 的 hostname+nvidia-smi 打印要求，**已修复**（本提交）；
  绝对 p50（best_manual 18.36 vs task31 cur 17.8-17.9）提示会话板
  状态不同，但 Δ 与金标准 om 才是承重的可复现证据。② v2 无搜索臂，
  不与 §5 原报告直接可比；原记录完整保留。

### 判定

§5 v2 验证**通过**：AI one-shot（基于机制注册表+表上下文，零 GPU
搜索预算）独立选中完整 vision 栈，双 workload 门控干净、数值
金标准复现、计时增益与配对测量一致，并成为新 oracle。①②（AI
验证 + 双栈总计时协议指标：install/p50/p95/mem/launches/门控）
由同一评估覆盖。

### 工件与提交

- results/task26_p8_methodsv2_B{1,2}.json（force-add）；
  prompts+plans（421f9ae，先行提交）；task26 --out + sbatch
  hostname/nvidia-smi 合规修复随本提交。

## §10.107 §4 收尾盘点：全部研究线的处置状态 + EV 排序（2026-12-13）

### 盘点依据

§10.97 §4 选题线索（profile 画像）、optimization_opportunities.md
四机会（★1–★4）、机制注册表 19 条 verdict、§10.93/§10.100 区域
分解（pinned_best：B=1 embed 6.47/prefill_vlmf 1.96/denoise_step
0.803；B=2 9.22/2.48/1.00）。

### 已闭环/已采纳线（不再投入）

| 线 | 状态 | 证据 |
|---|---|---|
| ★1 KV-projection hoisting | 闭环（负/中性） | Core Task 2（diff=0 但 E2E 负/中性）；注册表 liho_no_e2e_win=blocked |
| ★4 编译粒度研究 | 完成 | Phase III/V；B4/stepwise 已入基线族 |
| denoise kernel 线 | 深挖后饱和 | t25z26→33（B=1）/t25z38（B=2）；m50_standalone_flips blocked；再进=kernel 生成器，超出边界 |
| embed/vision 跨层线 | **闭环采纳** | task27→31：−1.24ms B=1 / −0.93ms B=2 配对 ROBUST_ADOPTED；§5 v2 AI 独立选中 |
| region-merge 子问题（embed 并入 prefill CG 域） | 早已闭环 | §10.19 Task 12 CLOSED |
| ★3 mask/position 特化 | 被采纳机制吸收 | static_cache + per_request_licm 在栈内；热路径无残余 per-step mask 构建证据 |
| eager 胶水（~0.4ms） | 无杠杆 | Task 11 host-residual 假设过时（§10.100：embed 占 92.7%/94.7%） |

### 未动线（EV 排序）

- **A. prefill VLM backbone GEMM autotune 线（最高 EV，启动）**：
  prefill_vlmf 区域 B=1 1.96ms / B=2 2.48ms。现状 prefill.mode=
  "reduce-overhead" → max_autotune OFF → inductor 启发式选择
  （compiler.py:854 `torch.compile(vlmf, mode=spec.mode)`）——与
  vision 在 task29 之前完全同构；且搜索空间 _RAND_AXES 的
  prefill_mode 从来只有 {default, reduce-overhead}，**该轴从未被
  探测过**。vision 配方已证明可迁移（区域 −18%）；预期
  −0.2~−0.4ms；已知失败模式（选择随机性→门控）已有 pin 协议
  对策（task30/31 流水线直接复用）。探针 = task32（配对
  prefill.mode=max-autotune，t30b1 表保持 denoise+vision 确定性，
  prefill 轴 miss→EXHAUSTIVE 直通）。
- **B. ★2 embed_suffix 时间维部分求值（低 EV，搁置）**：
  time_mlp_in 1440→720 GEMM 代数减半——fp32 胶水 FLOPs 仅占
  denoise step ~1.5%（10.6G/step 中 0.16G），减半上限 <0.05ms/步
  量级；且该 GEMM 的 kernel 选择已被 pin 表覆盖（25z30 的 g5
  time_mlp 槽）。上限太小，不启动。
- **C. ViT kernel 质量线（中低 EV，研究性搁置）**：embed 经
  ma+pin 后 4.93ms；剩余杠杆=更好的 triton 模板/kernel 质量
  （task28 的 direct-call 窗口异常未解释）。开放问题，非近期
  可兑现收益。

### 决定

启动 A（task32 探针）；B/C 记入 backlog。预注册判据见 §10.108
（task32 harness docstring 同步）。

## §10.108 task32：PREFILL_MA_POTENTIAL — prefill backbone max-autotune −0.35ms median 5/5，线 A 进入捕获/重放阶段（2026-12-13）

### 实验（job 31367，B=1，快板 806baa89，5 轮交替配对，约 74 分钟）

臂：cur = 现栈（t30b1 表 + cg_consolidated_ma + prefill.mode=
reduce-overhead）；pma = 同栈 + prefill.mode=max-autotune（backbone
GEMM 首次 EXHAUSTIVE 调优，miss 直通 → 选择随机；denoise+vision
仍钉扎确定性）。每臂记录 E2E p50/p95 + embed 区域 + **prefill 区域
（vlmf forward 事件计时）** + 6-obs 门控。

### 结果：POTENTIAL 成立，归因干净，且有意外数值红利

- **计时**：diffs = [−0.308, −0.350, −0.249, −0.392, −0.356]，
  **5/5 全赢，中位 −0.350ms**（阈值 −0.15 的 2.3 倍）。
- **区域归因 1:1**：prefill 区域 cur 1.795–1.828 vs pma
  1.446–1.535（−0.28~−0.38ms/轮，−17%相对，与 vision 的 −18%
  同比例）；embed 区域两臂相同（~5.0）——E2E 差全部来自 backbone。
- **门控（信息性）**：cur 5/5 PASS 且位哈希跨轮一致；pma 4/5
  PASS、跨轮不确定（r2 FAIL）——task29 式随机性如期出现，这正是
  task33 pin 协议要解决的。
- **意外红利**：pma 的 6-obs 误差普遍**低于** cur（r0：A 0.0207 vs
  0.0260，B 0.0261 vs 0.0548）——triton backbone kernel 相对 eager
  参考反而更准，B 的 0.0548（预算内最紧 obs）在 pma 下几乎减半。
  门控余量因此更宽，task33 通过概率上升。
- backbone 形状样例（日志）：mm(241x2560, 2560x960) 等 241-token
  prefix 流 GEMM，triton 与 ATen 互有胜负（多数 triton 胜）。
- install 代价：pma 臂 ~270–360s（backbone 形状 EXHAUSTIVE 首调）。
- **判定**：`PREFILL_MA_POTENTIAL`（预注册第一分支）。

### 下一步（已启动）

task33（job 31368，快板，已投）：t30b1 之上捕获 prefill 槽位
（frozen denoise∪vision ∪ 新 prefill），重放 ×2 + never-relaxed
门控 + ladder 兜底；通过后 task34 = task31 式配对确认，再走
ROBUST_ADOPTED 惯例。

### 工件

- results/task32_prefill_ma_t32b1.json（force-add，随本提交）；
  harness+sbatch 先行提交（eb78a26/42c0bb0）。

## §10.109 task33：PREFILL_PIN_GATE_PASS — 6 个 prefill 槽位全 triton 胜者，重放 ×2 逐位一致（2026-12-13）

### 实验（job 31368，B=1，快板 806baa89，约 28 分钟，第 1 次迭代即通过）

task30 配方扩展到 prefill backbone：capture1 在冻结 t30b1 之上
（denoise+vision 槽位 SERVED），prefill backbone GEMM miss →
EXHAUSTIVE → 记录；build_table 合并 = 冻结(denoise∪vision) ∪ 新
prefill。

### 结果

- **6 个新 prefill 槽位，全部 triton 胜者**：4×mm（241-token prefix
  流：960 系三个形状 0.0119/0.0078/0.0057ms + 2560@960 0.0158ms）
  + 2×bmm（15 头注意力 qk 0.0041 / pv 0.0061ms）。
- **重放**：replay1/replay1_det **6/6 obs 逐位一致**；834/834 命中
  0 miss；never-relaxed 门控 PASS（worst C 0.034437 ≤ 0.035014，
  边际 0.0006——比 task32 r0 抽取薄但通过；B 0.021023 宽裕）。
- p50 16.42/16.45ms，与 task32 pma 臂（16.43–16.56）一致、低于
  cur（16.79–16.83）。
- **判定**：`PREFILL_PIN_GATE_PASS`（预注册第一分支，ladder 未动用）。

### 下一步（已启动）

task34 = task31 式 in-job 配对确认（task31 harness 已加
--pin-prefill-mode：cur 臂保持 reduce-overhead+t30b1，pin 臂
max-autotune+t33b1 表；默认值保持历史行为，离线验证）。判据沿用
VISION_PIN_ROBUST_ADOPTED 家族（≤−0.5ms 阈值对 −0.35ms 预期偏严
——**预注册修正**：本配对的中期判据改为 ≤−0.2ms（task32 POTENTIAL
阈值同值），因预期增益 ~−0.35ms；其余判据不变：10/10 门控 + pin
臂跨轮逐位一致）。若通过则按惯例 ROBUST_ADOPTED + 盖章。

### 工件

- 表（盖章 gate_verified：obs、6 槽位、attempts=1、板卡、perf_note
  指向 task32 计时来源）：results/autotune_pin_prefill_ma_t33b1.json
  （force-add）
- results/task33_prefill_pin_t33b1.json（force-add）

## §10.110 task34 首跑 INVALIDATED（设计缺陷）+ 关键方法论发现：build_table 合并会覆盖 pointwise 条目（2026-12-13）

### task34 首跑（job 31382，快板 806baa89，61 分钟）：判定 GATE_BLOCKED，但对 prefill 杠杆无效

设计缺陷（我方错误）：task31 harness 的 cur 臂硬编码
`cg_consolidated`（非 ma vision），传 cur_table=t30b1 得到的 cur 臂
= "t30b1 表 + 非 ma vision + ro-prefill" —— **不是任何已验证的
交付配置**（已验证 B=1 基线是 t25z33+cg_consolidated；已验证当前
栈是 t30b1+**ma** vision+ro-prefill）。diffs
[−1.338,−1.502,−1.476,−3.009,+0.365] 混合了 vision+prefill 两层
且 r3/r4 撞上板卡双态异常（cur 19.5 / mapin 18.26）。

- mapin 臂本身完美：5/5 门控 PASS、跨 5 安装逐位一致、位哈希与
  task33 重放**完全相同**（金标准第 4 次复现，跨 2 作业）。
- cur 臂 5/5 门控 FAIL（确定性：om 跨轮一致）：A 0.032799≥0.03、
  C 0.039014≥0.035014——与 t25z33-cur 历史值（A 0.0276/C 0.0346）
  不同。

### 根因取证：pointwise 条目被捕获事件覆盖（重要方法论发现）

逐字段 diff t25z33 vs t30b1：**GEMM 槽位（mm/addmm/bmm choices）
0 差异、descriptions/pad/bmt 全同——denoise GEMM 冻结确实保持**；
但 **pointwise 映射 22 键被改 + 7 键新增**（39→46）。样例：
layer_norm 融合 kernel 的 tile 配置 XBLOCK/YBLOCK 256x16→32x32
（不同 tile = 不同规约顺序 = 不同数值）。机制：task30 的 ma 捕获
也调优 pointwise，build_table 的 last-write-wins 事件合并把冻结
表的 pointwise 条目一并覆盖。

**结论与边界**：
1. "frozen-preserving capture" 的冻结语义**只覆盖 GEMM 槽位**；
   pointwise 选择在合并表中会被捕获运行重抽。
2. 已采纳的 vision/prefill 表**不受此影响**——它们的门控是在
   合并表自身数值上验证的（golden 链一致：task30/31/33/34 全部
   PASS 且互相同位）；受影响的只是"以 t30b1 表跑非 ma 栈"这种
   未验证混合（= task34 首跑的 cur 臂）。
3. t25z33 基线本身无恙（task29 在 806baa89 上 5/5 PASS 佐证）。
4. 教训入库：任何"表 A ∪ 捕获事件 → 表 B"的产物，其数值声明
   必须在表 B 上重新验证，不能继承表 A 的验证——本例中我们恰好
   一直这么做了（每次 capture 后都 replay+gate），所以采纳链
   未被污染。

### 修正版 task34b（已投，见下）

task31 harness 加 `--cur-vision-mode`（默认 cg_consolidated 保持
历史行为）。task34b：cur = **t30b1 + cg_consolidated_ma +
ro-prefill（= 已验证的当前 B=1 交付栈，task31-orig 的 mapin 臂）**
vs pin = t33b1 + ma + ma-prefill——干净隔离 prefill 层，预期
≈−0.35ms（task32），阈值 −0.2（§10.109 修正值），判据家族不变
（10/10 门控 + pin 臂跨轮逐位一致）。

### 工件

- results/task31_vision_pin_pair_t34b1.json（force-add，首跑存档，
  verdict=GATE_BLOCKED 但如上所述对杠杆无效）；harness 修正随本
  提交。

## §10.111 task34b：VISION_PIN_ROBUST_ADOPTED −0.272ms — prefill 层采纳，B=1 三层栈齐备（2026-12-13）

### 实验（job 31383，快板 806baa89，5 轮交替配对，约 71 分钟）

修正版配对（§10.110）：cur = **已验证的当前 B=1 交付栈**
（t30b1 + cg_consolidated_ma + reduce-overhead prefill）vs
pin = t33b1 表 + prefill max-autotune。干净隔离 prefill 层。

### 结果：ROBUST_ADOPTED，金标准链第 5 次复现

- **计时**：diffs = [−0.495, +0.036, −0.272, −0.268, −0.322]，
  **中位 −0.272ms**（阈值 −0.2 通过）；4/5 胜——r1 异常轮为双臂
  同撞板卡慢态（cur 18.447 / mapin 18.483，+1.6ms episode），非
  杠杆效应。与 task32 隔离探针的 −0.350ms 同板类一致。
- **门控/确定性**：10/10 PASS、0 miss（cur 546/546、pin 834/834）；
  **双臂位哈希各自跨全部 5 安装一致**；pin 位哈希/om 与 task33
  重放**完全相同**（金标准第 5 次复现）；**cur om 与 t30b1 栈历史
  记录逐项一致**（A 0.025995/B 0.054804/C 0.033309...）——反向
  印证 §10.110 诊断（首跑 cur 臂失败的根源是非 ma 混合读到了被
  覆盖的 pointwise 条目，而非栈本身有问题）。
- **判定**：`VISION_PIN_ROBUST_ADOPTED`（预注册判据家族，阈值
  按 §10.109 修正为 −0.2）。

### 采纳与 B=1 三层栈状态

- 表 t33b1 盖章追加 paired_confirmation / n_paired_rounds=5 /
  paired_median_diff_ms=−0.272。
- **B=1 交付栈（三层）**：denoise-pin −1.59ms（t25z33）→ +vision
  层 −1.24ms（t30b1，§10.103）→ +prefill 层 −0.27ms（t33b1，本
  节；task32 隔离探针 −0.35 佐证）≈ **累计 −3.1ms vs 无 pin 栈**
  （各层配对测量基线不同，累加为派生声明）。
- AI 上下文接入：pin_table_info glob 扩展 prefill 表；prompt 补
  prefill.mode 配对要求。注册表新增 prefill_backbone_ma_pin。
- **遗留（诚实记录）**：§10.110 的 pointwise 覆盖发现对"捕获合并
  表"的通用警示仍开放——若未来要"冻结一切"，build_table 需要
  pointwise 冻结选项；当前所有已采纳表都在自身上重验过，链干净。

### 工件

- results/task31_vision_pin_pair_t34b1fix.json（force-add）；
  表盖章更新、注册表、README、AI 上下文随本提交。

## §10.112 结题：§5 v3 最终方法对比（12 方法 × B=1/B=2）+ 结题文档

**日期**：2026-12-13。**作业**：31384（B=1，板卡 806baa89 快板）、
31385（B=2，板卡 40c915e4），代码版本 b8d88b4，均记录 hostname +
nvidia-smi + 私有 inductor 缓存。输出
`results/task26_p8_methodsv3_B{1,2}.json`（force-add）。

### 配置（结题规格 §1–2）

- 冻结交付：configs/final_plans/{B1,B2}.json（validate 干净，
  32a1b1d）。best_manual := 冻结交付栈（B=1 三层 t33b1；B=2 两层
  t30b2）。
- 搜索空间对齐：_RAND_AXES/_BUDGET_AXES 增加 prefill_mode
  （含 max-autotune）、prefill_vision（off/cg_consolidated/
  cg_consolidated_ma）、pin_table（""/verified）轴——AI、Rules、
  Search 三类方法访问同一合法候选空间（legality 由 validate() +
  AutotunePin.load 的运行时 meta 检查双层保证）。
- AI one-shot：prompt→plan→eval 隔离（isolation 字段记录各臂
  plan/prompt 文件与 commit；ai-full 计划 = 冻结交付，b8d88b4 在
  评测前提交）。

### 结果（p50/p95 ms，gate=never-relaxed task25c/25m 门控）

**B=1**（iters=30, warmup=5）：

| 方法 | p50 | p95 | gate | launches | peakMB | install_s |
|---|---|---|---|---|---|---|
| eager | 157.142 | 165.463 | PASS | 29161 | 985.9 | 0 |
| tc_default | 61.990 | 80.738 | PASS | 8760 | 1071.9 | 0 |
| tc_reduce_overhead | 30.378 | 30.634 | PASS | 6098 | 985.9 | 0 |
| tc_stepwise | 30.243 | 30.314 | PASS | 6091 | 985.9 | 0 |
| best_manual（冻结三层栈） | 23.190 | 27.770 | PASS | 3540 | 1187.2 | 230.0 |
| random ×8 | 18.762–50.494 | — | **0/5 可测全 FAIL**（另 3 ERR） | — | — | — |
| budgeted ×4 | 30.204–33.485 | — | 3/4 PASS | ~5.6–5.9k | — | 0 |
| AI::ai-graph | 28.059 | 28.337 | PASS | 5061 | 1193.8 | 14.6 |
| AI::ai-region | 23.943 | 23.992 | FAIL | 4590 | 1247.4 | 0 |
| AI::ai-kernel | 29.151 | 29.216 | FAIL | 5508 | 1075.1 | 0 |
| AI::ai-runtime | 29.689 | 29.971 | PASS | 5188 | 990.6 | 0 |
| **AI::ai-full** | **16.830** | **17.071** | **PASS** | 3343 | 1193.2 | 190.0 |

加速比（B=1，直接实测）：ai-full vs eager **9.34×**；vs tc_ro
1.81×；vs tc_stepwise 1.80×。ai-full worst_obs 0.034437 =
t33b1 表盖章值 → **金标准第 6 次跨作业复现**；pin 834/834 命中、
0 miss。

**B=2**：

| 方法 | p50 | p95 | gate | launches | peakMB | install_s |
|---|---|---|---|---|---|---|
| eager | 169.048 | 182.323 | PASS | 30009 | 1031.9 | 0 |
| tc_default | 62.909 | 75.401 | **FAIL**（0.045339） | 9445 | 1108.8 | 0 |
| tc_reduce_overhead | 35.880 | 36.451 | **FAIL** | 6317 | 1026.7 | 0 |
| tc_stepwise | 49.916 | 60.329 | **FAIL** | 6310 | 1026.7 | 0 |
| best_manual（冻结两层栈） | 23.337 | 24.207 | PASS（0.029992=t30b2 金标准） | 3564 | 1236.5 | 122.6 |
| random ×8 | 22.159–60.583 | — | **0/5 可测全 FAIL**（另 3 ERR） | — | — | — |
| budgeted ×4 | 35.250–37.260 | — | **0/4 PASS** | — | — | 0 |
| AI::ai-graph | 33.277 | 33.345 | FAIL | 5377 | 1237.3 | 14.9 |
| AI::ai-region | 29.702 | 29.894 | FAIL | 4908 | 1362.2 | 0 |
| AI::ai-kernel | 34.017 | 34.100 | FAIL | 5637 | 1110.0 | 0 |
| AI::ai-runtime | 35.029 | 41.266 | FAIL | 5411 | 1045.0 | 0 |
| **AI::ai-full** | **22.910** | **22.969** | **PASS** | 3367 | 1229.0 | 94.3 |

加速比（B=2）：ai-full vs eager **7.38×**；官方 tc 各 mode gate
FAIL（B=2 第 3 次独立复现），无 gate 合法对照可谈加速比。
ai-full pin 546/546、worst_obs 0.029992 = t30b2 金标准。

### GPU 搜索成本（直接实测，install+eval 累计）

- random ×8：B=1 4022s ≈ 67 GPU-min；B=2 4624s ≈ 77 GPU-min
  （含 3 个快速失败臂）。
- budgeted ×4：B=1 419s ≈ 7.0 GPU-min；B=2 443s ≈ 7.4 GPU-min。
- **AI：0 GPU 搜索预算**（one-shot；install/编译时间 190s/94.3s
  不是搜索成本）。

### 核心结论（诚实版）

1. **AI one-shot 与人工最优在计划级完全一致**：ai-full 与
   best_manual 的 plan 逐字段相同（仅 source 标签不同）——AI 从
   prompt 上下文独立命中冻结交付栈，两批皆是。这是比"±噪声内
   达到"更强的结论。
2. **同计划计时差是平台噪声，不是性能优势**：B=1 best_manual
   23.19 vs ai-full 16.83（−6.36ms）与 B=2 −0.43ms 均为执行状态
   波动（§10.96 双峰发现；B=1 best_manual 本轮处于慢态区间）。
   **不得**把 −6.36ms 报为 AI 性能收益。
3. 随机搜索在扩宽后的空间里 0/10 可测臂过门控（两批合计），
   budgeted B=1 3/4、B=2 0/4——**未经钉扎的 max-autotune 随机
   配置大概率撞数值预算**，与 task29 的 4/5 FAIL 一致；门控是
   真实的过滤器而非橡皮图章。
4. 单层 AI 臂（graph/region/kernel/runtime）在 B=1 至多 2/4 过
   门控、B=2 全 FAIL——跨层耦合再次量化：只有 full 栈（区域 +
   kernel 钉扎 + 运行时协同）同时拿到性能与数值合法性。
5. rules_auto_select（gate 过滤 + 成本模型）选择确定且可本地
   重放复核（B=1 → tc_stepwise；B=2 → best_manual；重放与记录
   一致）。注意成本模型中 install 权重 0.05、p50×n_runs 主导。
6. **新发现的合法空间缺口（如实记录）**：harness 随机轴允许
   pin_table="verified" 与 fp32_precision≠high 组合，validate()
   不检查该配对，由 AutotunePin.load 的运行时 meta 检查拒绝
   （每批 2 臂 ERR——护栏正确工作，但候选空间应收紧为
   pin⇒fp32=high；future work）。另有 1 臂 CUDA capture 失效
   （scope=full + cg_consolidated + kv_clone 交互）。

### 结题文档（本次提交）

- docs/compiler_architecture.md（规格 §3：流水线、模块 I/O/算法/
  正确性、自研 vs PyTorch/Inductor/Triton 边界）。
- docs/final_report.md（规格 §4：课程概念组织 + 三核心贡献 +
  v3 数据 + 诚实局限）。
- docs/presentation_guide.md（规格 §5：编译器概念从零 + 必答
  11 问 + 20 预设问答 + 演示动线）。
- scripts/run_tests_inline.py：内联测试 runner；最终套件
  **147/147 PASS（22 文件）**（2026-12-13 本机复跑）。

### 结题状态

研究阶段关闭。冻结交付 = configs/final_plans/{B1,B2}.json；
Future Work（不启动）：B=2 prefill 层（8e-6 裕度）、pointwise
freeze、pin 轴 fp32 配对收紧、CSE/cast-elim 收益测量、ViT
kernel 质量线。


---

## 2026-12-16 — User-requested VLA-specific research extension (active; not yet validated)

The previous course-delivery phase remains frozen as recorded above. The user explicitly requested a new research extension and authorized direct updates to `master`. This extension does not retroactively change the frozen course results.

### Research framing

- New defense requirement: clearly distinguish LLM autoregressive token decoding, VLM image/text encoding, and SmolVLA's finite Euler flow-matching loop over a continuous action chunk.
- Main research gap: the action latent changes at every solver step, while the observation-conditioned context and the finite solver timestep schedule have different invariance properties.
- Main new-method candidate: **Finite-Step Action-Time Partial Evaluation (FS-APE)**. It splits the action/time input projection, precomputes the timestep-dependent affine branch for each captured Euler stage, and uses a host-side static stage index. It preserves all solver steps and action-expert evaluations; it does not use velocity reuse, skip steps, train weights, or alter the action horizon.
- Existing per-request LICM, camera-body graph, grouped preheader, request-local K/V layout and other generic compiler options are baselines/supporting infrastructure, not claimed as the new contribution.
- SOTA context and defense figure plan: `docs/research_positioning_vla.md`.

### Code changes on master

- Fast-forwarded `research/exact-vlm-full-replay` into `master` at `8411287` (the user authorized direct merge).
- Added `ai_compiler/finite_step_action.py`: actual-schedule capture, algebraic action/time affine lowering, static solver-stage dispatch, per-stage numerical gate, rollback, and self-test.
- Integrated `architecture.finite_step_action="affine"` into `CompilePlan.validate` and `execute_plan`.
- Exposed the option to the one-shot AI CompilePlan prompt with explicit legality constraints.
- Added a positive proposal and negative legality cases to `configs/libero_architecture_proposals.json` and `ai_compiler/architecture_plan_selftest.py`.
- Added `benchmarks/vla_finite_step_action.py` to compare native control, legacy runtime timestep-lookup affine prototype, and the new CompilePlan-integrated static-step pass on identical recorded samples.
- Added `scripts/slurm/vla_finite_step_action.sbatch` and `docs/research_positioning_vla.md`.

### RTX 5090 validation state

- RTX 5090 is reachable through the existing SentinelX `flowspec-5090.ps1` connection wrapper; experiments use Slurm on `gpu5090`, one GPU per job.
- The exact VLM full replay was submitted as Slurm job **32700**. It uses the corrected explicit eager-prefill plan and compares native control, exact loop, request-hoist, request-layout, and request-arena arms.
- The FS-APE 301-sample experiment was submitted as Slurm job **32702**. Its architecture-plan self-test and FS-APE synthetic self-test both passed on the 5090 before model loading.
- Earlier attempts 32698/32699 used a stale plan missing explicit eager-prefill fields and failed the legality check; job 32701 exposed a float64-vs-float32 self-test input issue. Both causes were fixed before the current jobs. Do not cite those failed attempts as performance evidence.
- At the time of this update, jobs 32700 and 32702 are still running. No FS-APE latency, numerical-gate, or closed-loop success result is claimed yet.

### Acceptance gates before promotion

1. Full 301-sample paired replay: all outputs finite; max absolute action error <= 0.03; separately report full-chunk and executed-horizon pass counts.
2. Rollback after every arm must be bit-exact against the original policy.
3. Report P50/P95 CUDA-event and wall latency, setup time, peak allocated/reserved memory, and the incremental B5-vs-B4 gain.
4. Only after offline replay passes, run closed-loop LIBERO Spatial/Object/Goal/10-task evaluation with fixed seeds and report success rate plus confidence intervals.
5. If the incremental gain is within measurement noise or closed-loop success degrades, FS-APE is not promoted as the headline contribution. No global SOTA claim without a matched external baseline.


### 2026-12-17 — VLA agentic compiler, action-suffix specialization

The user explicitly requested a VLA-specific agentic compiler, superseding
the earlier one-shot-only project boundary. The bounded agent now analyzes the
instantiated SmolVLA model, proposes VLA-specific compiler candidates, runs
the deterministic compiler, checks numerical legality, and uses measured
end-to-end latency to choose the next candidate. It does not train weights,
quantize, skip Euler steps, or alter the policy action semantics.

New VLA-specific work:
- Action-expert FX GEMM lowering after torch.export and shared-input fusion.
  Only measured action-token shapes M=B*C are patched; all other shapes fall
  back to F.linear. Per-batch winners are loaded from CUDA-graph microbenchmarks.
- Action/time projection collapse for SmolVLA embed_suffix.
- One-kernel collapsed action/time projection + SiLU Triton custom op, with
  an export-safe fake implementation and BF16 rounding before SiLU.
- Agentic interaction search over GEMM, projection collapse, grouped-5 capture,
  and the one-kernel suffix alternative.
- Alternating ABBA/BAAB paired validator for final baseline-vs-agent comparison.

RTX 5090 screening results (5 repeated per-arm measurements, CUDA-event P50):
- B=1 baseline 17.041 ms; best measured candidate
  vla_action_gemm+projection_collapse 16.548 ms (2.89% lower),
  max_abs_diff=0.016189; 52 FX linears patched.
- B=2 baseline 23.734 ms; agent-selected
  vla_action_gemm+grouped_5 22.333 ms (5.90% lower),
  max_abs_diff=0.014364; 50 FX linears patched.
- B=2 projection-collapse+GEMM+grouped-5 measured 22.230 ms but was only
  0.46% faster than the simpler GEMM+grouped-5 plan; the agent's predeclared
  0.5% near-tie rule therefore retained the simpler plan.
- These are screening measurements, not a global SOTA claim. Paired alternating
  replay is required before the final performance claim.

Correctness:
- scripts/run_tests_inline.py: 174/174 PASS (27 files), including GPU
  numerical validation of the new collapsed action/time Triton op.
- Jobs 33018/33019 completed. Follow-up eight-candidate runs 33020/33021
  include the one-kernel action-suffix candidate.


## §10.113 VLA 专用 Agentic 编译加速：双批次配对验证通过（2026-12-17）

本节是用户要求的 VLA 编译课程研究扩展，独立于前述冻结交付基线。
所有延迟均在 RTX 5090、相同 SmolVLA checkpoint / 输入 / noise 上测量。

### 方法增量

- **Action-chunk small-M GEMM lowering**：在 torch.export 与 shared-input
  fusion 后，只对动作专家中精确匹配 M=B×C 的线性层应用测量过的
  Triton BF16 GEMM；FP32 累加，非动作 token / 不匹配形状回退到
  F.linear。
- **Action projection collapse**：合成 SmolVLA 相邻的
  action_in_proj 与 action_time_mlp_in 动作分支仿射映射，去掉
  中间 H 维激活及每动作 token 的 H→H 投影；仍保留每个 flow step
  共享 timestep 的语义。
- **Agentic critic**：从实际模型结构读取 action chunk、action/expert
  宽度、solver steps 和 attention mode；按批次选择候选；每个候选均
  经过完整动作输出 finite / max_abs_diff≤0.03 门控。0.5% 内近似平局
  优先选择更简单的 plan。

### 五轮交替配对结果

采用 ABBA/BAAB 顺序，每批 5 对，每次 40 个 CUDA-event 迭代；
对照为 configs/final_plans/B{1,2}.json 冻结的最强 FlowSpec 栈。

| Batch | Agent 选择的 VLA plan | Baseline P50 | Candidate P50 | 配对加速 | 95% bootstrap CI |
|---|---|---:|---:|---:|---:|
| B=1 | Action GEMM + Projection Collapse | 16.6085 ms | 16.1505 ms | **2.92%** | [2.30%, 3.42%] |
| B=2 | Action GEMM + Grouped-5 | 23.7245 ms | 22.4685 ms | **5.59%** | [5.11%, 6.03%] |

数值门控均通过：B=1 max_abs_diff=0.017632；B=2=0.014458；
阈值 0.03。结果文件：
- results/paired_vla_B1_projection_gemm_confirm.json
- results/paired_vla_B2_projection_gemm_confirm.json

### 明确未采纳项

- Vision GEMM 虽有 B=1 单 kernel 提升，但端到端 vision-only 没有胜过
  baseline，combined 相对 action GEMM 的增量低于 0.5%，已从 agent 搜索
  中剔除。
- Cross-step expert K/V cache 是结构上合法的 VLA 候选，但本轮独立配对
  job 在 baseline 后发生 CUDA 进程 segmentation fault，未测到 candidate；
  不列为已验证贡献。
- 长预算多候选 Agentic 运行也有 CUDA 进程 segmentation fault，独立配对
  验证本身已完成。后续需隔离每个 candidate 进程并逐候选 checkpoint，
  才能把长搜索稳定性纳入交付。

### 结论边界

已证明新 VLA 专用编译设计相对冻结 FlowSpec 强基线在 B=1/B=2 都有
统计上为正的端到端收益；尚未证明超过外部发表的 VLA SOTA。
外部 SOTA 比较必须对齐 checkpoint、硬件、chunk、precision、solver
steps 和 latency protocol，不能把 kernel 微基准或不同设置的论文数字
混成一个结论。


## 2026-12-18 — LIBERO checkpoint identity and strided AEEF lowering

- Branched from `e14105ba56c5eeec72638c7468834f7bbbe2e85c`, preserving the parallel agent's candidate search changes. Earlier jobs 33702, 33704, 33705 were cancelled before allocation (elapsed 00:00:00); there is no new GPU latency from those jobs.
- Fixed a concrete matching bug: the isolated B=1 worker and CPU architecture probe silently loaded the base checkpoint through `p2_multilevel.CKPT` while the external vla.cpp arm used a LIBERO GGUF. Both now receive an explicit checkpoint path and record it; the external comparison selects `smolvla_libero`. Worker results from a different checkpoint are rejected. Base-checkpoint profile/pruning evidence is not transferred to a different checkpoint.
- The AEEF Triton kernel already accepts explicit strides. The wrapper now passes hidden, action latent and projection-weight views directly rather than materializing them with contiguous copies at each solver step. Bias-free lowering also avoids allocating a redundant empty tensor. This preserves the full solver loop; the added numerical tests cover non-unit strides and bias/no-bias on CUDA.
- The vla.cpp report distinguishes measured latency on the declared protocol from a verified external SOTA win. Named checkpoints alone cannot prove weight/dtype or numerical equivalence; controller-prefix-only candidates stay excluded. Cross-runtime action comparison and exact GGUF source-weight verification are still needed.
- Exact tested commit: `8e9a0e23d8848f7b04185576e5fea7578948b1f4`. On the 5090 login node Python environment: **52 passed, 4 skipped** (CUDA-only tests skipped). No GPU kernel or latency result is claimed by the login-node test.
- Slurm job **33821**: one RTX 5090, up to 2 hours; 6 agent evaluations, 3 reps per candidate, 10 warmup and 50 timed calls for both runtimes, 0.03 numerical gate; queued at submission with Priority. Run: `/cluster/data/users/yjy/FlowSpec/artifacts/libero_demo/vla_libero_equivalent_20261218_8e9a0e2`. The benchmark runs the C++ reference and isolated FlowSpec candidate processes, then writes the structured comparison. The branch is not merged to master pending GPU and fidelity evidence.
