# FlowSpec — Implementation Plan

Phases map to the project spec. ✅ done, 🔄 in progress, ⬜ not started.

## ✅ P0 Cluster recon
Paths, Slurm (`compute` / `gpu5090` / `gpu:rtx_5090`), no account/qos. `docs/environment.md`.

## ✅ P1 Repo + dirs
Code in Home, data in Data. `scripts/env.sh`, `.gitignore`, git init.

## 🔄 P2 Environment
- Miniconda on Data disk; env `flowspec` = **Python 3.12**, torch 2.9.1+cu128,
  Triton 3.5.1, LeRobot[smolvla], (later) TileLang.
- Learned: LeRobot needs py≥3.12; `defaults` conda channel is ToS-gated → use
  tuna conda-forge; compute node has no internet/conda → build env on login.

## ✅ P3 Download LeRobot source
`third_party/lerobot` @ `712d75a8`.

## ✅ P4 Source analysis (Phase 2 of spec)
`docs/smolvla_architecture.md`, `inference_callgraph.md`, `tensor_shapes.md`.
Runtime confirmation of ckpt dims pending (needs weights + GPU).

## ✅ P3(bis) Optimization opportunities (Phase 3 of spec)
`docs/optimization_opportunities.md` — 4 ranked targets w/ source evidence.

## ⬜ P5 Download weights + run model (needs weights + GPU)
`HF_ENDPOINT=https://hf-mirror.com` → `Data/checkpoints/smolvla_base`.
`scripts/slurm/smoke_test.sbatch` then verify shape/finiteness.

## ⬜ P6 Baselines B0–B4
`benchmarks/run_smolvla.py --mode {eager,compile,inductor,reduce-overhead}` + B4 step-wise.
`scripts/slurm/benchmark_{eager,compile}.sbatch`.

## ⬜ P7 Profiling
PyTorch profiler (separate from benchmark) → per-stage breakdown, kernel launch
count, peak mem. `docs/baseline_report.md` + `Data/profiling/`.

## ⬜ P8 FX IR extraction
`frontend/graph_capture.py`, `shape_analysis.py`, `dependency_analysis.py`,
`ir_visualizer.py`. Dependency tagging (constant/condition/timestep/state). →
`Data/artifacts/`, `docs/compiler_ir_analysis.md`.

## ⬜ P9 TileLang
`backend/kernels/{gemm,fused_linear,rmsnorm}.py`, `tile_scheduler.py`,
`kernel_registry.py`. Validate add + GEMM on RTX 5090 first. `scripts/slurm/test_tilelang.sbatch`.

## ⬜ P10 Compiler infra + first pass
`compiler/{pass_manager,loop_ir,legality,cost_model,regional_compiler}.py`,
`compiler/passes/{invariant_hoisting,temporal_partial_eval,pattern_rewrite}.py`.
Prototype ★1 (KV-proj hoist) with numeric validation first.

## AI strategy module
Interface + schema + validator done (`ai_compiler/strategy.py`, `configs/strategy.schema.json`).
No LLM calls, no agentic loop — one-shot offline strategy only.
