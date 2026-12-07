# Phase V — AI-Assisted Multi-Level Specialized Compiler（2026-12-07 立项）

> 基准提交：`5038b1f`（Phase IV P1–P6 完成）。
> 目标：补全原研究路线——**真实 kernel 级优化 + 三层 AI 联合决策 + 反馈式 AI 编译搜索 + 统一最终 benchmark**。
> 不是单纯继续降延迟；负结果保留，所有数字必须真实测量（未测标 TBD）。

## 三个科学问题（最终答辩主线）

1. **Q1** 面向 VLA 迭代式推理，不同编译层级（graph / region / kernel）分别存在哪些有效的特化优化？
2. **Q2** AI 在不同编译层级能发挥什么作用？跨层联合优化是否优于单层优化？
3. **Q3** 相同搜索预算与正确性约束下，AI 能否比传统编译策略搜索更高效地找到高性能配置？

## 复用清单（不重写系统）

- `ai_compiler/`：CompilePlan / execute_plan（dynamo+IR 双路径）/ Pass registry / Region Selector / ai_strategy（scoped prompt + scope-mask 解析）
- `benchmarks/`：run_smolvla.build_batch、p5_ai_experiment（calibration/test 双臂协议）、p6_accuracy（Pareto harness）、profile_best（region 计时）
- 已有实测基线：eager 151.3（run_smolvla harness）/ 200.6（p6 harness，差异待 P4 核实）；
  最优 29.2–30.2ms（flowspec_prefill / full_perunit）；官方 inductor 42.56

---

## P1 — Real Kernel-level Optimization

### P1.1 kernel 级重剖析（当前最优配置 flowspec_prefill）
- `benchmarks/p1_kernel_profile.py`：
  - (A) region 墙时间（embed / prefill vlmf / denoise loop）
  - (B) E2E torch.profiler（record_shapes）→ top kernels + **aten op→shape 清单**（mm/addmm/bmm/conv 按 shape 聚合 count）
  - (C) 三个 region 各自隔离 profiling（hook 捕获真实调用参数后独立循环），拿每区域热点算子与形状
- 产物：`results/p1_kernel_profile.json`（git 内，小）+ chrome trace（数据盘，不入库）
- 判据：从真实 shape 清单选热点算子（候选已知：denoise_mlp 50×2048×720、prefill_qkv 1176×2304×768、prefill_mlp 1176×5120×768；剖析可能揭示视觉编码器 fp32 magma GEMM 等更大目标）

### P1.2 TileLang 工具链修复尝试（timebox，不阻塞）
- 已定位机制：`TILELANG_DEFAULT_TARGET` 环境变量可覆盖 auto 检测（auto 对 Blackwell 生成 `sm_120a`，本机 nvcc 12.8 只认 `sm_120`）
- 尝试：`TILELANG_DEFAULT_TARGET='{"kind":"cuda","arch":"sm_120"}'` + 平凡 add + 真实 GEMM 形状（`benchmarks/tilelang_fix_probe.py`）
- 若仍失败（模板依赖 tcgen05/'a' 特性）→ 记录根因，**主路径切 Triton 3.5.1**（sm_120 原生支持）
- 次选：pip 装 nvidia-cuda-nvcc-cu12 12.9+（需网络与安装许可，先试环境变量方案）

### P1.3 真实热点算子的 kernel 生成与调优（Triton 主路径）
- `benchmarks/p1_triton_gemm.py`：对 P1.1 选出的热点 shape 实现 Triton GEMM
  - autotune 维度：BLOCK_M/N/K、num_warps、num_stages（对应 CompilePlan.kernel_schedule 的真实落点）
  - fusion 变体：bias/激活 epilogue 融合 vs 分离（验证 fusion 收益）
  - memory layout 变体：行主序 vs 转置 B（按热点算子实际 layout）
- 每个 shape：数值验证（vs torch.matmul/cuBLAS，max-abs/rel）+ 单算子 benchmark（CUDA events，p50，含最优配置标注）
- **保留产物**：生成的 kernel 源码 + PTX（`artifacts/p1_kernels/`，数据盘）+ 各调度策略编译耗时 + 最优 config JSON（git 内 `results/p1_triton_gemm.json`）
- 回填 `CompilePlan.kernel_schedule`：让 kernel 层成为**真实可执行 lever**（P5 时代 ai_kernel 无杠杆的问题在此解决）

### P1.4 端到端集成评测
- 经 `torch.library` custom op（或模块 patch，记录 diff）把最优 kernel 接入真实模型路径
  - 候选接入点：denoise 区域内 GEMM（cudagraph 内，launch-bound 下预期收益小但真实可测）；prefill/视觉编码器 GEMM（若 P1.1 显示值得）
- 在最优配置下测 E2E p50/p95 + 数值 diff vs eager ref；**如实报告**（可能中性/负，保留现象）
- 产物：`results/p1_e2e_integration.json`

## P2 — Multi-level AI Optimization（扩展 P5）

- 统一三层可执行空间：graph passes × region 配置（prefill scope × denoise CG scope × granularity）× kernel schedule（P1 的真实 Triton config）
- 臂：**default_sane**（合理默认，不再用人为激进默认）、profile_guided、ai_graph、ai_region、ai_kernel、ai_hybrid、oracle（measured best）
- **一致性规则**：单层 AI 臂的其余层级用同一 default_sane 配置（修正 P5 中"负 hoist 拖累单级臂"的混杂；该交互另做显式消融）
- 交互消融矩阵：hoist∈{on,off} × region∈{sane,best} × kernel∈{default,tuned}（部分网格，控制 GPU 时间）
- 研究问题：各层独立收益 + 跨层联合额外收益（Q2）
- 产物：`results/p2_multilevel.json` + AI 计划 provenance（configs/）

## P3 — Feedback-driven AI Compiler Search

- 一次性决策 → **轻量离线反馈搜索**：AI 每轮读 {真实 IR 摘要、region 时间、编译日志、历史候选 (config→latency/diff/compile_s)、合法性反馈}，产出下一个 CompilePlan；编译器确定性执行+验证（不变）
- 臂（同预算对比，budget ∈ {1,4,8,16} 次候选评测）：
  - random_search（候选空间随机采样）
  - profile_guided_search（贪心：按 region 时间排序逐维取实测最优）
  - non_ai_autotune（网格/坐标下降，无 AI）
  - ai_search（反馈式）
- 指标：best-so-far 曲线、gap-to-best、无效候选比例（非法/编译失败/超 diff 预算）、搜索墙时间、累计编译开销
- **公平性**：AI 只见 calibration workload 的反馈；禁止泄露 test 最优；搜出的 plan 在 test workload 上评泛化
- 产物：`results/p3_search.json`（含每轮 feedback 记录）

## P4 — Final Benchmark

- 统一协议：固定权重/输入/初始噪声/dtype/设备/计时（CUDA events，≥10 warmup，p50/p95）
- **核实 151.3 vs 200.6 两组 eager baseline 差异**（假设：harness 不同——run_smolvla inference_mode+无 static cache vs p6 execute_plan 路径/计时方式；用同一脚本双跑对照定位）
- calibration + 3 个 test workloads（B2/10、B1/5、B1/20）上：性能、正确性、搜索效率、泛化
- 指标全集：p50/p95、kernel count、peak mem、compile/capture time、max-abs diff、MAE
- 产物：`results/p4_final.json` + `docs/phase5_summary.md`（含答辩用实验表格）

## 工程约束（沿 AGENTS.md）

- 不训练、不多卡、不做 agentic loop / 多 agent 自主搜索（P3 是离线反馈搜索，AI 仍只做计划决策，编译器确定性执行）
- 不改 SmolVLA 计算语义；adapter/patch 记录 diff
- GPU 实验一律 sbatch；每阶段独立 git commit；单测覆盖新增纯逻辑（plan 解析、搜索簿记、selector）
- 大产物（PTX、trace、kernel 缓存）进数据盘，git 内只留 JSON/源码/文档