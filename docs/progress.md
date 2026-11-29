# FlowSpec — Progress / Continuity Log

> This is the single source of truth for "where are we". Update after every step.
> Any agent (human or AI) should be able to resume from here without other context.

## Status: Phase 0 (environment) — in progress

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
**当前最优配置 = Static Cache + CUDA Graph（denoise_step reduce-overhead）= 38.91 ms。**

### ✅ P8 真实 IR（torch.export）
官方 `denoise_step` 因 DynamicCache mutation **无法直接 export**（= 需函数化的直接证据）。
Static Cache 落地后，用 `torch.export.export` 捕获单步子图 → **2592 节点**
（`results`… 实际 `artifacts/fx_ir/denoise_step_graph.py` + `denoise_step_ops.csv`）。
这是真实模型导出的 IR（非手工示意 IR），Core Task 2 的 pass 在其上实现/验证。

### ✅ Core Task 2 · Pass A — Cross-Attention KV Projection Hoisting（已实现+验证，负/中性结果）
`ai_compiler/passes/kv_hoisting.py`：8 个 cross 层（奇数层 1,3,…,15）的
`k_proj/v_proj(prefix)` 是 loop-invariant（prefix 固定 + 权重冻结），从 10 次/块降为 1 次/块。
GPU probe（job 28220）确认 cross 层 `k_proj.in_features=320`（=prefix H·D），self-attn 层 720
（不可提升）。**验证（job 28225，no_grad）**：static+hoist eager **diff=0.0（逐位一致）**、
inductor 64.92ms（diff 0.0046）、**cudagraph 46.99ms**（diff 0.0046），新增 cache **4.9 MB**。
**结论（如实）**：Pass A **数值无损**但**无端到端收益**——cudagraph 46.99ms **> 未提升 38.91ms**
（被提升的 8 个小 GEMM 占比极小 + 源码 monkeypatch 路径不如原路径优化）。工程上本场景不做
Pass A 提升；若需落地为净收益，应在 P8 真实 IR 上做成**图级 pass**。附带发现：编译快路径的
cudagraph `inference tensor inplace` 报错根因是 `inference_mode`，改 `no_grad` 即正常。详见
baseline_report §5.1。

### 待办（Core Task 2 其余 + 组合）
- [ ] Pass B（mask/position hoisting）、Pass C（temporal partial eval）、Pass D（redundant
      copy/cast）——在 P8 真实 IR 上实现 + 数值验证。
- [ ] 组合优化全表（§6）：official eager / inductor / max-autotune / static / static+cudagraph /
      static+KV-hoist（需静态图输入 lowering）/ … vs official eager。
- [ ] 编译粒度（1/2/5/10 步）+ Compilation Region Selector。
- [ ] TileLang GEMM smoke（仅 smoke，attention 占比 3.3% 暂缓新 kernel）。AI 模块仅留接口。
