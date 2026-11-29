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

### ✅ 核心任务一：Static Cache / IR Functionalization（数值无损）
`ai_compiler/passes/static_cache.py`：把 `transformers.DynamicCache` 替换为
**固定 buffer + Python 长度指针** 的 drop-in。`update()` 写固定切片（无 `torch.cat`
resize），`crop()/get_seq_length()` 只移动指针（无张量操作、无 data-dependent GPU 形状），
完整镜像 DynamicCache API。通过 `smolvlm_with_expert.DynamicCache -> 工厂` 注入，
buffer pool 跨调用复用（warm-up 后形状稳定 → CUDA-graph 友好）。
**已验证（job 28205）**：static-cache 输出与官方 eager **逐位一致**
（max_abs_diff=0.0, allclose, finite, shape [1,50,6]）。已提交 `008c3c7`。

**根因确认（CUDA graph 崩溃）**：`denoise_step` 每步对 self-attn 层做
`update`（cat resize 到 [prefix;suffix]）+ `crop(prefix_len - get_seq_length())`
（data-dependent 形状），cross-attn 层 `crop(0)`。DynamicCache 的 in-place 动态
resize 违反 CUDA-graph 捕获前提 → max-autotune/reduce-overhead 崩溃。
Static Cache 消除了所有动态形状 → 应可捕获。

### 🔄 进行中：Static Cache 四模式基准（job 28206）
static-{eager, inductor, cudagraph(reduce-overhead), maxautotune-no-cudagraphs}，
iters=40，含 kernel-launch 计数（确认 CUDA graph 真的 capture/replay，而非静默回退）。
关键验证点：**static-cudagraph 是否不再崩溃 + 延迟是否 < 42.56ms (inductor default)**。

### P8 真实 IR
官方 denoise_step 因 DynamicCache mutation **无法直接 export/trace**（= 需要函数化的
直接证据）。Static Cache 落地后，将用它重新 export 得到干净的单步 IR + op 直方图。
