# 基线与 Profiling 报告（P6/P7）

> 平台：单卡 NVIDIA RTX 5090（compute capability (12,0)，Blackwell，32GB）。
> 输入：固定随机合法输入（3×[1,1,3,256,256] 图像 + 8 token 语言（mask 48）+ state[6]），
> 固定初始噪声，`torch.inference_mode()`。模型：官方 LeRobot `smolvla_base`
> （num_steps=10, chunk=50, max_action_dim=6, num_vlm_layers=16）。
> 所有数值为**真实测量**（未测项标注 TBD）。

## 1. 端到端延迟（B0–B4 基线，真实测量）

B=1，单步 `predict_action_chunk`（10 步去噪，chunk=50，action_dim=6），RTX 5090。

| 基线 | torch.compile mode | p50 (ms) | 相对 eager 加速 | 冷启动/编译 (ms) | 结果 |
|---|---|---|---|---|---|
| **B0** eager | — | **151.3** | 1.00× | 441（含 warmup） | ✅ finite |
| **B1** compile | max-autotune | — | — | — | ❌ CUDA graph 捕获崩溃 |
| **B2** inductor | default | **42.56** | **3.56×** | 28368.9（≈28.4s 冷编译） | ✅ finite |
| **B3** reduce-overhead | cudagraphs | — | — | — | ❌ CUDA graph 捕获崩溃 |
| B4 step-wise | — | TBD | TBD | TBD | 待跑 |

- 输出形状 `[1,50,6]`，所有成功模式 `finite=true`；峰值显存 alloc 恒为 **938 MB**。
- 数据来源：B0 job 28194/28195；B1/B2/B3 job 28196（`results/baseline/*.json`）。

**关键结论 ①：launch-bound 假设被验证。** inductor(default) 仅靠**算子融合 + 减少
kernel 启动**（不碰算法）即把 151.3ms → **42.56ms（3.56×）**。这与 P7 观察一致
（GPU 内核时间仅 ~33ms/次，eager 的 151ms 里约 78% 是启动/Python/小算子开销）。

**关键结论 ②：CUDA-graph 系模式开箱即崩（= P10 的直接动机）。** B1(max-autotune)与
B3(reduce-overhead)均报
`torch.AcceleratorError: CUDA error: operation not permitted when stream is capturing`。
根因：`denoise_step` 每步对 `DynamicCache` 做 **in-place `layer.crop(prefix_len -
layer.get_seq_length())`**（形状由张量状态决定的 data-dependent 操作）+ 跨步 in-place
append，违反 CUDA graph 捕获的"静态内存/无 data-dependent 控制流"前提。
→ 这正是 **P10「静态 buffer 规划 + IR 函数化」** pass 要消除的反模式：把 KV 缓存的
in-place crop/append 改写成对固定形状静态 buffer 的**非 in-place 读取/写入**，
即可让 CUDA graph 成功捕获，预期在 42.56ms 基础上进一步逼近 ~33ms GPU 内核时间下界。

> 备注：max-autotune 在 torch 2.9.1 中默认启用 cudagraphs；纯 GEMM/bmm 的
> `max-autotune-no-cudagraphs` 变体与 B2 同属非图模式，预计可正常跑通（待补）。

## 2. P7 每算子 GPU 时间分解（eager，torch.profiler，3 次完整调用）

表列：Self CUDA（该算子自身 GPU 时间）与占比。

| 算子 | Self CUDA | 占比 | 调用次数 |
|---|---|---|---|
| `aten::mm` (GEMM) | 23.15 ms | 23.5% | 3705 |
| `cutlass bf16 wmma tensorop` (bf16 GEMM kernel) | 15.24 ms | 15.5% | 2601 |
| `aten::copy_` (含 dtype 转换) | 16.82 ms | 17.1% | 11214 |
| `aten::addmm` | 12.96 ms | 13.2% | 771 |
| `aten::mul` | 8.44 ms | 8.6% | 7065 |
| `aten::bmm` | 7.76 ms | 7.9% | 1056 |
| `aten::add` | 3.77 ms | 3.8% | 2199 |
| `magma_sgemmEx` (fp32 GEMM) | 3.58 ms | 3.6% | 528 |
| `cutlass simt_sgemm` (fp32) | 3.42 ms | 3.5% | 570 |
| `_flash_attention_forward` (真实 attention) | 3.29 ms | 3.3% | 108 |
| `aten::pow` / `reshape` / `clone` / `to` / `_to_copy` | 各 2–4 ms | — | 大量 |

完整表：`Data/profiling/profile_eager.csv`；Chrome trace：`Data/profiling/profile_eager.json`。

## 3. 关键结论（决定 P8/P10 方向）

1. **模型是 launch/CPU 受限，而非 FLOPs 受限。**
   3 次完整调用 GPU 内核时间合计 ≈ 98 ms（≈ **33 ms/次**），而端到端 wall ≈ **151 ms/次**，
   即 **GPU 约 78% 时间在空等**（kernel 间隙 / 启动 / CPU 侧小算子 / 同步）。
   证据：海量小算子（`copy_` 11214、`to`/`_to_copy` ~17500、`mul` 7065、`reshape` 8841、`clone` 2844 次）。
2. **真实 attention 仅占 3.3%**，且已用 flash attention（`_flash_attention_forward`）。
   → cross-attention 本身的 FLOPs 不是瓶颈；瓶颈在**围绕它的大量小算子 + 启动开销**。
3. **GEMM 合计 ~40%**（mm+addmm+bf16/fp32 gemm 内核），但单次都很小（B=1, hidden~512），
   属低效小 GEMM；bf16 与 fp32 混合（attention 上溯 fp32 再 cast 回）产生大量 `copy_`/`_to_copy`。
4. **推论**：
   - `torch.compile` + **`reduce-overhead`（CUDA Graphs）** 预计收益最大（消除启动开销、
     融合 `copy_`/`mul`/cast 链条）。job 28196 将量化。
   - 定制 pass 目标应聚焦**每步小算子融合/消除**与 **buffer 复用**，而非 attention 重算。
   - `use_cache=True` 已把 prefix 只算一次；`denoise_step` 每步的 `layer.crop()` 维护也有开销，
     可评估用静态 buffer 规划替代 in-place crop/append。

## 4. 待补
- B4 step-wise（每去噪步分别计时/分别编译）的分解，确认 10 步内哪几步最贵。
- `max-autotune-no-cudagraphs` 变体（非图、带 GEMM 自调优）的稳态延迟，验证其 ≥ B2。
- P10 pass 落地后，重跑 reduce-overhead：预期能捕获 CUDA graph 且延迟进一步下降。

---

## 5 · Phase II — Static Cache / 编译优化 结果（真实测量，RTX 5090）

B=1，10 步去噪，chunk=50，action_dim=6（内部 denoise 空间 32）。所有配置与官方
eager 同输入/噪声/步数比较（diff = 输出最大绝对误差）。

| 配置 | p50 (ms) | 相对 eager 加速 | diff vs eager | 状态 |
|---|---|---|---|---|
| B0 官方 eager | 151.3 | 1.00× | — | ✅ |
| B2 官方 inductor (default) | 42.56 | 3.56× | ~0 | ✅ |
| B1 官方 max-autotune | — | — | — | ❌ CUDA-graph 崩溃 |
| B3 官方 reduce-overhead | — | — | — | ❌ CUDA-graph 崩溃 |
| Static-eager | 150.6–153.8 | ~1.0× | **0.0（逐位一致）** | ✅ |
| Static-inductor | **39.34** | 3.85× | 0.016 | ✅ |
| Static-maxautotune-no-cudagraphs | 39.52 | 3.83× | 0.026 | ✅ |
| **Static + CUDA Graph（denoise_step reduce-overhead）** | **38.91** | **3.89×** | 0.0046 | ✅ **最优** |

### 5.1 · Core Task 2 · Pass A — Cross-Attention KV Projection Hoisting（LICM）

`ai_compiler/passes/kv_hoisting.py`。denoise 循环里每个 cross-attn 层每步都重算
`expert_K = k_proj(prefix_K)` / `expert_V = v_proj(prefix_V)`；但 `prefix_K/V` 在整个
action chunk 内不变、expert 权重冻结 → 该投影 **loop-invariant**，本应从 10 次/步降为 1 次/块。

**逐层确认（job 28220，GPU probe）**：16 层中奇数层（1,3,…,15）为 cross-attn，其
expert `k_proj/v_proj` 的 `in_features = 320`（= VLM prefix 的 H·D = 5×64），与固定
prefix 维度一致 → **可提升**；偶数层（self-attn）`in_features = 720`（expert hidden），
读的是 suffix 而非 prefix，**不可提升**（Pass 只作用于 8 个 cross 层）。

**测量（RTX 5090，job 28225，`no_grad`，同官方 eager 输入/噪声/步数）：**
| 指标 | 结果 |
|---|---|
| 投影调用次数 | 每 cross 层 10 次/块 → **1 次/块**（8 层合计 80 → 8） |
| 新增 cache 显存 | **4.9 MB**（8 层 × K/V） |
| static+hoist eager | 192.3 ms，**diff = 0.0（逐位一致）**，13766 kernels |
| static+hoist inductor | 64.92 ms，diff 0.0046，4866 kernels |
| **static+hoist cudagraph** | **46.99 ms**，diff 0.0046，5306 kernels |

对照（未提升，job 28206/28211）：static eager 150.6 / inductor **39.34** / cudagraph **38.91** ms。

**结论（如实记录，负/中性结果）**：
1. **Pass A 数值无损**：static+hoist eager **diff=0.0**（逐位一致）——优化语义正确，
   确实把 8 个 loop-invariant 投影从 10 次/块降为 1 次/块。
2. **但性能不划算**：hoist 后 cudagraph **46.99 ms > 未提升 38.91 ms**（inductor 64.9 > 39.34）。
   原因有二：(a) 被提升的 8 个 expert K/V 投影（320 维 @ 241 token）在端到端里占比极小
   （P7：attention 仅 ~3.3%），省下的绝对量可忽略；(b) 以**源码 monkeypatch** 形态接入，
   patched 函数读非注册 module attr，编译图不如原路径优化 → 反而更慢。
3. **工程含义**：在本模型 B=1/chunk=50 的 launch-bound 场景下，Pass A 属「正确但无收益」的
   优化；真正的主加速来自 **Static Cache + CUDA Graph（38.91 ms，−8.7% vs inductor 42.56）**。
   若要把 Pass A 落地为净收益，应在 **P8 导出的真实 IR 上做成图级 pass**（把 k_proj 子图直接
   替换为常量，无 Python monkeypatch 开销），而非源码 patch。
4. **附带发现**：编译快路径下 CUDA-graph 的 `Inference tensor inplace update` 报错，根因是
   `inference_mode` 产生的 inference 张量；改用 `no_grad` 后 capture 正常（见 28225）。

> 说明：eager 下 8 次小 GEMM 提升的绝对量很小，不足以显著改变端到端延迟；Pass A 的价值在
> 「验证了一类可提升冗余 + 为 IR 级 pass 提供正确性参照」，本场景下不构成端到端加速。

**核心结论：**
1. **Static Cache / IR 函数化 = 数值无损**：static-eager 与官方 eager 逐位一致
   （diff=0.0）。它把 `DynamicCache` 的 in-place resize + data-dependent crop 改写为
   「不可变 prefix KV + `torch.cat` 固定形状」，消除所有动态形状。
2. **CUDA Graph 崩溃被修复并确认**：官方 max-autotune/reduce-overhead 因 in-cache
   突变（inductor 报 "mutated inputs"）崩溃；Static Cache 后，单独编译 `denoise_step`
   的 reduce-overhead **成功记录 cudagraph tree**（`recording cudagraph tree for graph
   without symints`，无 "skipping cudagraphs"）→ 非静默回退。p50 38.91 ms（最优）。
3. **进一步加速空间**：当前 38.91 ms 中 prefill（eager，未入图）占一部分。Core Task 2
   的 pass（KV hoisting / mask·pos hoisting / temporal partial eval / redundant
   copy·cast）将在真实 IR（P8 已导出 2592 节点单步子图）上继续压低 denoise 部分时间。

> 数据来源：官方 B0/B1/B2/B3 = jobs 28195/28196；Static 系列 = jobs 28206/28207；
> Static+CUDA-Graph = job 28211（`results/static_cache/*.json`）。
> 说明：kernel 计数为 profiler 统计的 kernel 执行数（CUDA graph 降低的是 launch/
> 同步开销，不改变 GPU kernel 数量），故不与加速比直接线性对应。
