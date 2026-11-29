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

**IR 级 pass（job 28232/28233，`ai_compiler/passes/ir_kv_hoist.py`）**：在 P8 导出的真实
2592 节点 FX 图上，把 8×2 个 `linear(k/v_proj(prefix))→view` 子图替换为预计算常量：
**图节点 2592 → 2169（−423）**。测量：
| 形态 | cudagraph p50 (ms) | diff | kernels/call | 图节点 |
|---|---|---|---|---|
| static（未提升，28211） | **38.91** | 0.0046 | 5946 | 2592 |
| 源码 monkeypatch（28225） | 46.99 | 0.0046 | 5306 | — |
| **IR 图级 pass（28233）** | **45.84** | **0.0（eager）/ 0.0046（cg）** | 5125 | **2169** |

**结论（如实记录，负/中性结果，三种接入形态一致）**：
1. **Pass A 数值无损（三种形态全部 diff≈0）**：eager 逐位一致（monkeypatch 0.0 / IR 0.0），
   确实把 8 个 loop-invariant 投影从 10 次/块降为 1 次/块，并把它们彻底移出编译图（IR 级
   −423 节点、cudagraph −821 kernels）。
2. **但端到端无加速**：三种形态 cudagraph 均 **> 38.91 ms**（46.99 / 45.84）。根因明确：
   被移除的 16 个 GEMM（320 维 @ 241 token，P7 中 attention 仅 ~3.3%）在 launch-bound 的
   ~5946-kernel/次 denoise 里占比可忽略；而 **transform 载体本身引入的开销**（export→改图→
   重编译的图不如 dynamo 直接 trace 的 eager denoise_step 优化得好）反而更大。
3. **工程结论**：本模型 B=1/chunk=50 场景下，**Pass A 不是有效优化杠杆**（正确但无收益）。
   主加速来自 **Static Cache + CUDA Graph（38.91 ms，−8.7% vs inductor 42.56）**。真正值得
   投入的方向是**降低 denoise 单步 kernel 数（~594/步，launch-bound）**与**prefill（VLM
   forward，当前 eager 未入图）**，而非跨迭代 KV 投影提升。
4. **附带发现（可复用）**：编译快路径的 cudagraph `Inference tensor inplace update` 报错根因
   是 `inference_mode` 产生的 inference 张量；改用 `no_grad` 后 capture 正常（28225）。

> 价值定位：Pass A 作为「在真实 IR 上验证的一类可提升冗余」已完成闭环（正确性 + 度量 +
> 根因），为后续 pass（B/C/D）提供了 IR 级 pass 的实现模板与「何时有收益」的判据。

### 5.2 · Pass D sizing — 真实 IR 冗余 copy/cast 度量（job 28235）
对单步 denoise_step（2592 节点）的 aten 算子直方图（call_function）：
| 类别 | 算子（单步计数） |
|---|---|
| dtype cast | **`to.dtype` 268**（bf16↔fp32 为主） |
| in-place copy | `copy_` 48、`clone` 16 |
| 拼接 | `cat` 45（static cache 每步 append） |
| shape（多为无算法开销，inductor 已融合） | `unsqueeze` 153、`transpose` 96、`reshape` 64、`view` 48、`expand` 34、`permute` 32 |
| 计算 | `linear` 116、`matmul` 32、`mul` 208、`add` 58、`silu` 17 … |

**读法**：5946 kernel/次的 denoise 里，绝大多数 shape 算子是「无算法开销」的元数据操作
（inductor + cudagraph 已融合/摊薄，很少单独成 kernel）；真正可省的**冗余 copy/cast 空间有限**——
268 个 `to.dtype` 大多是 RMSNorm/attention 周围**数值上必要**的 bf16↔fp32 往返，直接删除会改变
数值（风险高）。因此 **Pass D 安全可得的加速幅度预计较小**，需先做「相邻同 dtype 双 cast /
可证明冗余」的保守子集并实测，而非整体删除。真正更大的杠杆仍是 **prefill（VLM forward，当前
eager 未入图）** 与 cudagraph 下**小 kernel 的 GPU 执行时间本身**。

### 5.3 · prefill 加速 — 新的最优配置（job 28236/28238）

**先度量（28236，Static+CUDA-Graph 配置下 prefill vs denoise 分解）**：
| 区域 | 时间 | 占比 |
|---|---|---|
| embed_prefix（vision 编码器 + 词嵌入 + state 投影） | 11.37 ms | 27% |
| prefill VLM forward（16 层，241 token，填 KV cache） | 14.45 ms | 34% |
| **prefill 合计（当前 eager 未入图）** | **25.82 ms** | **61%** |
| denoise 区域（10 步，已 reduce-overhead 编译） | 16.25 ms | 39% |

→ prefill 是最大的一块，且完全 eager。把 prefill 也编译进去：

| 配置 | p50 (ms) | diff vs 官方 eager | 状态 |
|---|---|---|---|
| base（仅 denoise reduce-overhead） | 41.65 | 0.0046 | 对照（≈38.91，含 run 间方差） |
| + 编译 embed_prefix | 41.71 | 0.0189 | 无提升（vision 编码器主导，难融合） |
| **+ 编译 prefill VLM forward** | **30.22** | 0.0183 | ✅ **新最优** |

**核心结论**：
1. **编译 prefill VLM forward（16 层 @ 241 token）带来 −27%（41.65→30.22 ms，同 run 内测量）**，
   新的端到端最优 **30.22 ms**：−29% vs 官方 inductor 42.56、5.0× vs eager 151.3。
   之前「38.91 ms 已是最优」是因为**只编译了 denoise_step、prefill 仍是 eager**；把 prefill 纳入
   编译后还有 ~11 ms 空间。
2. **embed_prefix 单独编译无收益**（11.37ms 里 vision 编码器占主导，inductor 难显著融合）。
3. **数值权衡（如实）**：编译 prefill 后 diff 从 0.0046 升到 **~0.018**（bf16 inductor 融合 prefill
   的 VLM forward 引入的小数值差，传导到 6 维 action 输出）。这是「更多入图 → 更大融合 → 更小
   数值保真」的正常权衡；若需更低 diff，可用更高精度 inductor 设置或仅编译 prefill 的
   attention/FFN 子段（后续可做）。

> 最优配置更新为：**Static Cache + 编译 prefill VLM forward + denoise_step reduce-overhead
> = 30.22 ms**（`benchmarks/run_smolvla_prefill_opt.py`，job 28238）。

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
