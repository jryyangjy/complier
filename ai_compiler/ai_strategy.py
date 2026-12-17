"""FlowSpec Phase III sec 5: the AI-Assisted compilation-strategy module.

Pipeline (ONE-SHOT, no agentic loop):
  1. gather_context(...)  -> a structured, REAL context (IR node/op summary, tensor
     shapes, region times, hardware attrs, historical perf on the calibration workload,
     the legal pass set with each pass's measured benefit class).
  2. render_prompt(ctx, arm) -> the exact text prompt the LLM is given, SCOPED by arm.
  3. The LLM (one-shot) emits a structured plan (JSON).
  4. parse_plan(raw, arm, baseline) -> a validated CompilePlan, with a SCOPE MASK: each
     arm may only override its own decision dimension; everything else stays at baseline.
  5. The deterministic compiler executes the plan + verifies.

Arms (what the AI may decide) — Phase VIII §2 (§10.89) aligned the arm
scopes with the CompilePlan's ACTUAL execution-affecting capabilities;
every arm axis below is enforced in the executor (ai_compiler.compiler)
and carries measured history (no decorative fields):
  ai-graph  : graph passes + the per_request_licm pass knob (licm.hoist_chains)
  ai-region : prefill/denoise region specs (mode, cudagraph, granularity,
              scope, cudagraph_scope, prefill.vision) + vision_batch_cameras
              + autotune_pin (kept here, not in ai-kernel: validate() couples
              the pin to denoise.mode ∈ {max-autotune, max-autotune-no-cudagraphs})
  ai-kernel : kernel_schedule + kernel_tier + the NUMERICAL layer
              (fp32_precision, attention_qk_dtype — both change executed
              kernels AND numerics; §2 lists them as the Numerical layer,
              folded into this arm because §5's method list has no
              separate AI-Numerical arm)
  ai-runtime: mark_step_begin + prefill.kv_clone (flat 'kv_clone' key) —
              the Runtime layer (boundary ownership / KV clone / step
              boundaries; kv_clone=False REQUIRES mark_step_begin=True,
              validate() enforces)
  ai-full   : all of the above
Deliberately NOT arms axes: cache.functionalize (executor implements only
static_cache; 'fixed_buffer' is unimplemented and 'none' a no-op — no
decision value until implemented; §10.89 audit), robust (a protocol
contract, validate()-forced, not a performance axis), source (metadata).

CPU-only (the LLM decision + parsing); the GPU side gathers the context.
"""
from __future__ import annotations
import json
from pathlib import Path
from .plan import CompilePlan
from .strategy import KernelSchedule


def legal_pass_info():
    """name -> {benefit_class, description} from the registry (real, no torch run)."""
    try:
        from .passes import pass_info
        return pass_info()
    except Exception:
        return {}


def p1_3_kernel_verdicts():
    """REAL P1.3 measured per-shape Triton-vs-cuBLAS verdicts keyed by "(N,K)" so the AI
    reasons over measured kernel data instead of guessing (Task 2: no fake kernel wins).
    Returns {} when the P1.3 results are absent."""
    try:
        from .kernel_patch import load_winning_configs
        return {f"{N}x{K}": {"speedup_vs_addmm": e.get("speedup_vs_addmm"),
                             "config_bm_bn_bk_nw_ns": e.get("config"),
                             "source": e.get("source")}
                for (N, K), e in load_winning_configs().items()}
    except Exception:
        return {}


def pin_table_info():
    """REAL captured autotune pin tables (flowspec-autotune-pin-v1) under
    results/, with their capture meta — so the AI reasons over tables that
    actually exist on this stack instead of inventing paths. Returns
    {path: {meta, n_gemm_slots, n_pointwise, n_pad, gate, robustness}};
    {} when absent.
    'gate' exposes the table's numerics-gate standing (task25z6/25z7:
    meta.gate_verified records the observed max_abs per obs + validation
    provenance) — prefer tables whose gate is recorded as passing.
    'robustness' exposes the table's verified cache robustness protocol
    standing (task25z46, §10.86: meta.robustness, stamped by full-
    protocol capstones t25z44+) — a table is only deterministic under
    the full protocol; None = not (yet) stamped."""
    import json
    from pathlib import Path
    root = Path(__file__).resolve().parents[1] / "results"
    cands = sorted(root.glob("autotune_pin_denoise_*.json"))
    # task30/31 (§10.102-105): vision-layer tables (frozen-denoise
    # augments); they pair with prefill.vision=cg_consolidated_ma and
    # carry their own workload stamp (B=1 / B=2)
    cands += sorted(root.glob("autotune_pin_vision_ma_*.json"))
    # task33/34b (§10.109-111): prefill-backbone tables (frozen
    # denoise U vision augments); they pair with prefill.mode=
    # max-autotune on top of the vision-table stack
    cands += sorted(root.glob("autotune_pin_prefill_ma_*.json"))
    cands += sorted(p for p in root.glob("*table_pass*.json")
                    if p not in cands)
    out = {}
    for p in cands:
        try:
            t = json.loads(p.read_text())
            meta = t.get("meta", {})
            gv = meta.get("gate_verified") or {}
            out[str(p.relative_to(root.parent))] = {
                "meta": meta,
                # workload/policy are the selection-policy axis (task25q):
                # a table is valid only for its capture batch size, and the
                # meta.policy says how its per-slot winners were chosen.
                "workload": meta.get("workload"),
                "policy": meta.get("policy"),
                "gate": ({"max_abs_A": gv.get("max_abs_A"),
                          "obs_max_abs": gv.get("obs_max_abs"),
                          "paired_median_diff_ms":
                              gv.get("paired_median_diff_ms"),
                          "validated_by": gv.get("validated_by")}
                         if gv else None),
                "n_gemm_slots": sum(len(v) for v in t.get("choices", {}).values()),
                "n_pointwise": len(t.get("pointwise", {})),
                "n_pad": len(t.get("pad", {})),
                "robustness": meta.get("robustness"),
            }
        except Exception:
            continue
    return out


def profile_context_info():
    """GPU-side gather_context (Phase VIII §3, §10.93): the REAL
    Graph/Region/Kernel profiling of the CURRENT system, captured by
    benchmarks/task3_context_profile.py (flowspec-context-profile-v1) and
    persisted under results/task3_context_profile_*.json. Returns a
    COMPACT summary of the newest artifact (per arm: e2e, region ms,
    top kernel categories, graph replays, peak mem, pin stats, numerics
    sanity) + provenance (device/code/table); {} when no artifact exists.
    The full top_kernels list is deliberately excluded (prompt budget)."""
    import json
    from pathlib import Path
    root = Path(__file__).resolve().parents[1] / "results"
    cands = sorted(root.glob("task3_context_profile_*.json"))
    if not cands:
        return {}
    try:
        t = json.loads(cands[-1].read_text())
    except Exception:
        return {}
    if t.get("format") != "flowspec-context-profile-v1":
        return {}
    prov = t.get("provenance", {})
    arms_out = {}
    for name, arm in (t.get("arms") or {}).items():
        prof = arm.get("profiler") or {}
        cats = prof.get("categories_ms") or {}
        arms_out[name] = {
            "e2e_ms": arm.get("e2e"),
            "region_ms": arm.get("region_ms"),
            "kernel_categories_ms": {k: v for k, v in
                                     list(cats.items())[:6]},
            "graph_replays": prof.get("graph_replays"),
            "launch_bound_ratio": prof.get("launch_bound_ratio"),
            "peak_mem_mb": arm.get("peak_mem_mb"),
            "pin_misses": (arm.get("pin_stats") or {}).get("misses"),
            "numerics": arm.get("numerics"),
        }
    return {
        "artifact": str(cands[-1].name),
        "device": prov.get("device"),
        "code_version": (prov.get("code_version") or "")[:12],
        "table": prov.get("table"),
        "arms": arms_out,
        "note": "REAL profiling of the current system (profiler loops "
                "separate from benchmark loops); numerics fields are "
                "context sanity, not adoption claims",
    }


def build_context(ir_summary, shapes, region_times_ms, hw, historical_perf):
    """Assemble the structured context the LLM reasons over. All inputs are REAL."""
    from .mechanisms import mechanism_registry, gpu_constraints
    return {
        "ir": ir_summary,                       # {nodes, top_ops:[(op,count)], dtype}
        "shapes": shapes,                       # key tensors {name: [dims]}
        "region_times_ms": region_times_ms,     # {prefill_embed, prefill_vlmf, denoise}
        "hardware": hw,                         # {gpu, sm, mem_gb, dtype}
        "historical_perf": historical_perf,     # {candidate_name: {p50_ms, diff, ...}}
        "legal_passes": legal_pass_info(),
        "kernel_verdicts": p1_3_kernel_verdicts(),   # REAL P1.3 Triton-vs-cuBLAS data
        "pin_tables": pin_table_info(),         # REAL captured autotune pin tables
        # Phase VIII §3 (§10.92): the VERIFIED mechanism history — measured
        # wins / blocked corners / toxicity / interactions, each with its
        # evidence provenance; plus the static GPU-stack constraints.
        "mechanisms": mechanism_registry(),
        "gpu_constraints": gpu_constraints(),
        # Phase VIII §3 (§10.93): REAL Graph/Region/Kernel profiling of
        # the current system (GPU-side gather_context artifact; {} when
        # not yet captured).
        "profile": profile_context_info(),
    }


# Phase VIII §2 (§10.89): every key is an execution-affecting CompilePlan
# capability with a real executor site (ai_compiler.compiler) — the audit
# table is §10.89. 'kv_clone' is a FLAT alias for prefill.kv_clone (Runtime
# layer); 'licm' carries the per_request_licm pass knob ({"hoist_chains":
# bool}). 'cache'/'robust'/'source' are deliberately absent (audit verdicts
# in the module docstring + §10.89).
_ARM_SCOPE = {
    "ai-graph":  ["graph_passes", "licm"],
    "ai-region": ["prefill", "denoise", "vision_batch_cameras",
                  "autotune_pin"],
    "ai-kernel": ["kernel_schedule", "kernel_tier", "fp32_precision",
                  "attention_qk_dtype"],
    "ai-runtime": ["mark_step_begin", "kv_clone"],
    "ai-vla": ["kernel_tier", "vla_optimizations", "denoise"],
    "ai-full":   ["graph_passes", "licm", "prefill", "denoise",
                  "vision_batch_cameras", "kernel_schedule", "kernel_tier",
                  "fp32_precision", "attention_qk_dtype", "mark_step_begin",
                  "kv_clone", "autotune_pin", "architecture",
                  "vla_optimizations"],
}


def render_prompt(ctx, arm, baseline):
    scope = _ARM_SCOPE[arm]
    scope_desc = {
        "architecture": ("Optional VLA-specific plan object: prefix_graph (bool), camera_body (bool), grouped_preheader (off/eager/compiled), exact_action (bool), request_region (off/compiled/exact_layout), finite_step_action (off/affine), executed_horizon (off/causal_truncate), executed_horizon_preserve_qkv_shape (bool), executed_horizon_preserve_attention_shape (bool; requires QKV shape preservation), action_qkv_fp32 (float32 outputs), action_qkv_fp32_accum (float32 accumulation with native BF16 outputs), action_qkv_fp32_layers (list). The main VLA-specific candidate is executed_horizon=causal_truncate: when the policy executes only the first H actions of a C-token chunk, verify that the suffix attention mask is strictly causal, then run the original model on H action tokens only. The first H outputs are independent of tokens H..C-1; this preserves the executed actions, all solver steps, and all weights. It can compose with request_region=exact_layout and requires eval mode, RTC disabled, a verified causal action mask, FP32 QK attention, and per-unit denoise capture. It composes with compiled VLM prefill, camera batching, LICM/shared-input fusion, and per-unit denoise CUDA graphs; it does not compose with request_region, exact_action, finite_step_action, or grouped denoise capture. Optionally preserve the original QKV projection sequence length with executed_horizon_preserve_qkv_shape when the numeric gate requires it. It keeps every flow-matching solver step and only removes the action suffix that the controller never executes. At runtime verify the actual action mask and compare the consumed H-token prefix against the full-chunk reference over the complete replay set. The secondary experimental finite_step_action=affine option partially evaluates the fixed Euler timestep branch and uses host-side static stage dispatch; it does not skip solver steps but is not promoted until full-chunk and closed-loop gates pass. Existing LICM, camera graph, grouped preheader, and request-region layout are supporting baselines, not the main new contribution. Validate dependencies and omit any option without matching workload evidence."),
        "graph_passes": "the ordered list of graph passes to apply (from legal_passes)",
        "vla_optimizations": ("VLA-semantic rewrites, not generic kernel knobs. action_head_euler_fusion fuses the final action_out_proj with the fixed NOISE_AT_ONE Euler residual update in one Triton GEMM epilogue and hoists the shared timestep schedule; it requires inference mode, a Linear action head, per-unit denoise capture, and no RTC/debug guidance, and preserves every solver step and action token. action_time_partial_eval is a separate legacy candidate that factors the shared timestep projection. Prefer AEEF when its structural preconditions and measured profile match."),
        "licm": ("knob of the per_request_licm pass: {\"hoist_chains\": bool}. "
                 "Only meaningful when graph_passes contains "
                 "'per_request_licm' (executor: ai_compiler/compiler.py — "
                 "otherwise ignored). hoist_chains=True (default) hoists the "
                 "request-invariant projection chains out of the denoise loop "
                 "body; False is the promote-only CONTROL arm (Task 1.5: keeps "
                 "the request-correct explicit-input promotion but leaves the "
                 "chains in the loop, isolating the LICM effect under the same "
                 "backend). The measured adopted configuration is True."),
        "prefill": ("the prefill region spec: {compile, mode, cudagraph, "
                    "scope, vision}. scope ∈ "
                    "{default, eager, embed, prefill, full, layerwise, "
                    "selective, embed_export} (which sub-parts compile; "
                    "embed_export = whole embed_prefix in ONE FX graph with "
                    "functionalize_index_put + boundary clones — the Task-12 "
                    "deliverable). vision ∈ {off, inductor, cg, "
                    "cg_consolidated, cg_consolidated_full, "
                    "cg_consolidated_ma, cg_consolidated_export, "
                    "cg_consolidated_export_fuse} — "
                    "the vision-tower BODY axis, orthogonal to scope (Task 6: "
                    "whole-embed capture is blocked by the vision tower's "
                    "aten.index_put_; the ViT body is pure tensor math). "
                    "cg_consolidated_ma = the cg_consolidated region compiled "
                    "with max_autotune=True (task29 §10.101: -1.076ms median "
                    "5/5 @ B=1 paired, but selection is timing-dependent -> "
                    "ONLY adoptable together with a vision pin table, i.e. "
                    "autotune_pin=autotune_pin_vision_ma_* whose workload "
                    "matches; tasks 30/31 §10.102-105 made it deterministic "
                    "and gate-clean: -1.24ms B=1, -0.93ms B=2 paired "
                    "ROBUST_ADOPTED). "
                    "Measured adopted configuration: scope=prefill, "
                    "mode=reduce-overhead, vision=cg_consolidated (encoder + "
                    "post_layernorm + connector fused into ONE captured "
                    "region; Tasks 6/19). KV-boundary clone is the FLAT "
                    "'kv_clone' key (ai-runtime axis), not a prefill field."),
        "denoise": ("the denoise region spec: {compile, mode, cudagraph, "
                    "granularity, cudagraph_scope}. granularity = denoise "
                    "steps per compiled region; cudagraph_scope ∈ {per-unit, "
                    "grouped, full-loop, full-chunk} = CUDA-graph capture "
                    "scope (separate axis). Measured adopted configuration: "
                    "mode=max-autotune (+ gate-verified pin table), "
                    "granularity=1, cudagraph_scope=per-unit."),
        "vision_batch_cameras": ("bool (default False): cross-camera vision "
                                 "batching — the per-camera embed_image calls "
                                 "become ONE vision-region call (Task 22 "
                                 "§10.30: 3xM256 -> 1xM768 cuts the "
                                 "vision-MLP GEMM pair 35%, M=256 is "
                                 "wave-quantized at ~96 blocks/170 SMs; the "
                                 "largest single lever since Task 6, part of "
                                 "the adopted B=1 system). Changes execution "
                                 "structure AND numerics (batched GEMM "
                                 "tiling — not bit-identical). Skipped (with "
                                 "a report reason) for prefill scopes that "
                                 "compile/replace embed_prefix themselves "
                                 "(e.g. embed_export)."),
        "mark_step_begin": ("bool (default False): torch.compiler."
                            "cudagraph_mark_step_begin() around EVERY "
                            "predict_action_chunk call (Task 13 §10.20: "
                            "measured −0.64ms median 5/5 paired, cross-job "
                            "confirmed; makes cudagraph_trees generation "
                            "bookkeeping explicit). ALSO unlocks "
                            "kv_clone=False — measured together −0.73ms "
                            "(fs_msB_nokv). Part of the adopted system."),
        "kv_clone": ("bool (default True): the Task-4b prefill KV boundary "
                     "clone (prefill CG output KV cloned eagerly OUTSIDE the "
                     "capture before the denoise CG region consumes it, "
                     "~4.71MB/request). False expresses the Task-4 "
                     "configuration (no clone) — REQUIRES "
                     "mark_step_begin=True: measured Task 4 without explicit "
                     "step boundaries fails 15/15 hard cudagraph_trees "
                     "errors; with msB it works and wins another −0.34~"
                     "−0.42ms (Task 13). Maps to plan.prefill.kv_clone; "
                     "only meaningful when the prefill region is CUDA-graph "
                     "captured (compile=True, mode reduce-overhead/max-"
                     "autotune)."),
        "fp32_precision": ("enum {highest, high} (default highest): fp32-"
                           "matmul precision (Task 20 §10.28). 'high' allows "
                           "TF32 tensor cores for fp32 GEMMs "
                           "(allow_tf32=True; measured −0.35ms paired @ B=1; "
                           "the CUDA graph FREEZES the kernel choice at "
                           "capture time, so this must be decided BEFORE "
                           "region compile). NUMERICS CONVENTION CHANGE "
                           "(10-bit mantissa), NOT bit-identical — must pass "
                           "the numerics gate. 'highest' = IEEE fp32 "
                           "(historical default)."),
        "attention_qk_dtype": ("enum {fp32, bf16} (default fp32): attention "
                               "QK^T dtype (Task 24 §10.32). 'bf16' runs "
                               "QK^T on bf16 tensorop inputs (fp32 "
                               "accumulate, fp32 mask/softmax) with the "
                               "eager-chain structure preserved (measured: "
                               "kernel GPU −0.75ms, wall median −0.54ms "
                               "5/5, fp32 sgemm launches 176→0 @ B=1). "
                               "NUMERICS CONVENTION CHANGE (bf16 input "
                               "rounding), NOT bit-identical — must pass the "
                               "numerics gate. 'fp32' = model default."),
        "kernel_schedule": ("the REAL per-op Triton GEMM schedule (Task 2 executor applies "
                            "it verbatim and dumps TTIR/PTX evidence). Set 'ops': "
                            "{shape_name: {backend, block_M, block_N, block_K, num_warps, "
                            "num_stages, layout, fusion}} — shape_name in "
                            "{vision_attn_proj, vision_mlp_up, vision_mlp_down, "
                            "vlm_prefill_proj}, backend in {triton, cublas}, layout in "
                            "{kn, nk}, fusion in {bias, none}. Global block_M/N/K/threads/"
                            "num_stages are the fallback tile; shapes with no ops entry keep "
                            "the P1.3 measured winner. Use kernel_verdicts to avoid configs "
                            "already measured slower; you MAY also explore new configs."),
        "kernel_tier": ("the low-level kernel lowering. For ai-vla ONLY choose "
                        "'default', 'triton_vla_action' (measured BF16 small-M "
                        "Action Expert GEMMs after export/shared-input fusion), "
                        "'triton_vla_vision' (camera-batched SigLIP GEMMs), or "
                        "'triton_vla' (both). Do not choose generic triton_vision "
                        "for this arm. Batch-specific winners come from the "
                        "matching vla_action_gemm_v2_B{batch}.json artifact; "
                        "the compiler falls back to stock F.linear outside the "
                        "measured action-token M and rejects missing artifacts."),
        "autotune_pin": ("path (repo-relative) to a captured autotune pin table "
                         "(context: pin_tables), or \"\" for native stochastic "
                         "autotune. Setting it REQUIRES denoise.mode = "
                         "max-autotune and freezes the whole kernel selection "
                         "(vision-layer tables autotune_pin_vision_ma_* "
                         "additionally REQUIRE prefill.vision = "
                         "cg_consolidated_ma and a matching meta.workload — "
                         "tasks 30/31 §10.102-105: -1.24ms B=1 / -0.93ms "
                         "B=2 paired ROBUST_ADOPTED; prefill-layer tables "
                         "autotune_pin_prefill_ma_* REQUIRE prefill.mode = "
                         "max-autotune on top of a vision-table stack — "
                         "tasks 33/34b §10.109-111: -0.27ms B=1 paired "
                         "ROBUST_ADOPTED) "
                         "(GEMM templates + pointwise/reduction configs + pad "
                         "decisions) => bit-reproducible inference on this "
                         "stack. Tables MAY ALSO carry a fusion_timings "
                         "section: frozen epilogue-fusion benchmark timings "
                         "keyed by generated-kernel source-content hash — "
                         "this pins the FUSION STRUCTURE itself (which ops "
                         "fuse into the GEMM templates), the last source of "
                         "selection stochasticity that per-kernel tables "
                         "cannot catch (task25z19: near-tie fuse decisions "
                         "flip with GPU timing drift). Measured: the "
                         "gate-verified fusion table reproduces its B=1 "
                         "draw bit-identically 15x across 3 GPU boards x "
                         "reseed x cache mode x production path with ZERO "
                         "benchmarks at runtime (task25z20/25z21) — prefer "
                         "such a table over a per-kernel-only table when "
                         "the workload matches. Only pick a table whose meta (torch/gpu/"
                         "fp32_precision) matches the current stack — load() "
                         "raises on mismatch. ALSO match meta.workload to the "
                         "serving batch size: a table captured at one batch "
                         "misses every GEMM shape at another (fresh shapes "
                         "re-benchmark => non-deterministic). The selection "
                         "POLICY is encoded in the table itself (meta.policy): "
                         "'latency_winners' = pure argmin of measured timings "
                         "(measured task25k @ B=1: median -0.91ms vs "
                         "reduce-overhead, 5/5, gate pass, cross-process "
                         "bit-identical); 'fidelity_hybrid_top4' = latency "
                         "winners except the 4 slots whose triton GEMM "
                         "templates measurably biased action-chunk numerics "
                         "past the parity gate, forced back to cuBLAS with "
                         "pointwise re-captured under that selection (measured "
                         "task25p @ B=2: median -3.75ms, 5/5, gate pass, "
                         "bit-identical); 'exhaustive_hybrid' = capture under "
                         "TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_SEARCH_SPACE="
                         "EXHAUSTIVE (190-645 GEMM candidates/slot vs the "
                         "default space's handful), then per-slot select: KEEP "
                         "the EXHAUSTIVE triton->triton flips (a tile-shape "
                         "change, reduction properties preserved => gate-safe) "
                         "and REVERT the cuBLAS->triton flips back to cuBLAS "
                         "(swapping cuBLAS low-occupancy wmma for Triton fine "
                         "tiles changes the reduction library + accumulation "
                         "order => systematically breaks the numerics gate), "
                         "with epilogue-fusion timings re-frozen under that "
                         "selection (measured task25z26/27/28 @ B=1: median "
                         "-1.497ms vs reduce-overhead, 5/5 wins, 3 "
                         "fresh-process replays bit-identical + cross-job "
                         "reproducible, zero runtime benchmarks, gate "
                         "verified; FASTER than the B=1 latency_winners "
                         "table's -0.91ms because EXHAUSTIVE finds finer-tile "
                         "Triton templates); 'budget_reallocation' = an "
                         "exhaustive_hybrid base PLUS cross-slot error-budget "
                         "funding: the numerics gate acts as a SHARED per-slot "
                         "error budget, so reverting one KEEP slot "
                         "EXHAUSTIVE->DEFAULT frees budget headroom that funds "
                         "a previously gate-blocked M=50 cuBLAS->triton flip "
                         "(measured task25z31/33 @ B=1: an f32 time_mlp revert "
                         "funds the bf16 gate_up flip -> median -0.089ms over "
                         "the exhaustive_hybrid table, 12/13 paired wins, 2 "
                         "fresh-process replays bit-identical, gate PASS, "
                         "cross-job reproducible — the current B=1 best). The "
                         "M=50 cuBLAS->triton perf win (-16..-33% per slot) "
                         "is gate-blocked per-slot (25z27 greedy: 0/6 flips "
                         "standalone gate-safe; large flips break obsF, small "
                         "flips break obsC) but NOT gate-blocked as funded "
                         "combos. CAVEATS (all measured): FRZ is a benchmark "
                         "draw, so a combo's gate-safety is draw-contingent "
                         "(same structure passed once, failed once, same "
                         "board) — the adoptable unit is the VERIFIED FROZEN "
                         "FULL table, never a re-freeze (a re-freeze is a new "
                         "draw and must re-pass the full capstone protocol); "
                         "additive per-slot error deltas do NOT predict combo "
                         "gates (the predicted obsF wall never materialized "
                         "in 5 measurements — obsC/obsA bind); surgical slot "
                         "edits without a full re-freeze break the pin (GEMM "
                         "winner changes cascade into the pointwise "
                         "decomposition). All policies are "
                         "deterministic; choose by workload, and prefer a "
                         "fidelity-hybrid / exhaustive-hybrid / "
                         "budget-reallocation table when a "
                         "pure latency winner fails the numerics gate. "
                         "NUMERICS-GATE STANDING is part of the context "
                         "(pin_tables[path].gate, from meta.gate_verified): "
                         "tables whose freeze-draw census was measured under "
                         "the never-relaxed gate (obs-A max_abs < 0.03 "
                         "absolute + per-obs parity) record max_abs_A there — "
                         "prefer gate-verified tables when the workload "
                         "matches, since a table's kernel-selection draw "
                         "moves the compiled-vs-eager error across the gate "
                         "band (measured 0.022-0.048 across draws). A table "
                         "without a recorded gate has NOT been gate-verified "
                         "and may fail numerics even though it is "
                         "deterministic. ROBUSTNESS CONTRACT (task25z46, "
                         "§10.86): a pin table is deterministic ONLY under "
                         "the verified cache robustness protocol — a fresh "
                         "private TORCHINDUCTOR_CACHE_DIR per pinned "
                         "process (set at startup), autotune_local_cache "
                         "left at its default, and .best_config "
                         "neutralization at pin install. These close three "
                         "INDEPENDENT contamination mechanisms (shared-dir "
                         "worker leak 25z41/43; atlc-flag toxicity 25z43; "
                         "unpinned-arm .best_config self-contamination "
                         "25z45/46). The plan contract (robust field) and "
                         "the executor enforce it; prefer tables whose "
                         "meta.robustness records the full protocol. "
                         "CANDIDATE LEGALITY (Phase VIII §3, §10.91): "
                         "parse_plan PRE-CHECKS a table that exists on "
                         "disk against the plan it is paired with — "
                         "torch/gpu stack, fp32_precision (the plan's "
                         "Numerical axis MUST match the table's capture "
                         "precision: TF32 vs IEEE changes the fp32 GEMM "
                         "candidate space), and — when the table records "
                         "meta.capture_provenance — the captured "
                         "graph_passes/denoise structure; mismatches are "
                         "REJECTED at decision time. Tables without "
                         "capture_provenance (all historical tables) are "
                         "accepted with an applicability WARNING: their "
                         "slot keys were captured under the rules-plan "
                         "structure, so a structure-changing plan "
                         "(graph_passes / denoise axes) needs a "
                         "regenerated table via the deterministic "
                         "PinPipeline — never assume a stale table is "
                         "additive on a new structure."),
    }
    decision_instruction = (
        "You are the VLA-specific proposal agent inside an iterative compiler loop. "
        "Use the measured SmolVLA structure, batch-specific kernel evidence and "
        "prior critic feedback in CONTEXT. Propose only one legal CompilePlan for "
        "this round; the orchestrator will compile it, measure it, check numerical "
        "equivalence, and return the result for the next round."
        if arm == "ai-vla" else
        "Make a ONE-SHOT compilation decision. No tools, no iteration; output one JSON plan."
    )
    lines = [
        "You are the strategy generator for an application-specific VLA inference compiler.",
        decision_instruction,
        f"ARM = {arm}. You may ONLY set: {scope}. Other fields stay at baseline.",
        "",
        "DECISION SCOPE for this arm:",
    ] + [f"  - {k}: {scope_desc[k]}" for k in scope] + [
        "",
        "CONTEXT (real, measured):",
        json.dumps(ctx, indent=2, ensure_ascii=False, default=str),
        "",
        f"BASELINE PLAN (defaults you keep outside your scope):",
        json.dumps(baseline.to_dict(), indent=2, ensure_ascii=False, default=str),
        "",
        "Use the legal_passes benefit_class (measured) to decide which passes are worth it.",
        "Reason over the CONTEXT mechanisms[] history (verdicts win/blocked/toxic/"
        "contract with measured evidence + interactions + conditions) and "
        "gpu_constraints: a mechanism's recorded conditions (workload, stack, "
        "dependencies) are part of its validity — never assume a mechanism "
        "transfers to your plan without its recorded conditions; blocked "
        "entries close candidate corners (e.g. toxic axes, gate-blocked "
        "standalone flips).",
        "Prefer the strategy with the best latency among numerically-correct options.",
        'Output ONLY a JSON object with keys drawn from your scope (e.g. '
        '{"graph_passes": [...]}).',
    ]
    return "\n".join(lines)


def parse_plan(raw, arm, baseline: CompilePlan) -> CompilePlan:
    """Apply the LLM's scoped plan onto a baseline, enforcing the arm's scope mask +
    legality. `raw` is a dict (parsed LLM JSON). Returns a validated CompilePlan; raises
    ValueError if the plan is illegal or touches out-of-scope fields."""
    scope = set(_ARM_SCOPE[arm])
    plan = CompilePlan.from_dict(baseline.to_dict(), source=arm)
    if not isinstance(raw, dict):
        raise ValueError(f"plan must be a JSON object, got {type(raw).__name__}")
    for k, v in raw.items():
        if k == "source":
            continue                          # metadata only
        if k not in scope:
            raise ValueError(f"arm {arm} may only set {sorted(scope)}; got '{k}'")
        if k == "kernel_schedule":
            if not isinstance(v, dict):
                raise ValueError("kernel_schedule must be an object")
            from .strategy import KernelSchedule
            # merge the AI's fields onto the baseline schedule (unspecified kept)
            merged = plan.kernel_schedule.to_dict()
            for f in ("block_M", "block_N", "block_K", "threads", "num_stages",
                      "layout", "fusion", "backend"):
                if f in v:
                    merged[f] = v[f]
            if "ops" in v:
                if not isinstance(v["ops"], dict):
                    raise ValueError("kernel_schedule.ops must be an object")
                merged["ops"] = {str(sk): dict(op) for sk, op in v["ops"].items()}
            plan.kernel_schedule = KernelSchedule.from_dict(merged)
        elif k == "kernel_tier":
            plan.kernel_tier = str(v)      # membership checked by plan.validate()
            if arm == "ai-vla" and plan.kernel_tier not in {
                    "default", "triton_vla_action", "triton_vla_vision", "triton_vla"}:
                raise ValueError(
                    "ai-vla kernel_tier must be default or a VLA-specific "
                    "triton_vla_action/triton_vla_vision/triton_vla lowering")
        elif k == "autotune_pin":
            plan.autotune_pin = str(v)     # mode coupling checked by plan.validate()
        elif k == "graph_passes":
            plan.graph_passes = list(v)
        elif k == "vla_optimizations":
            plan.vla_optimizations = list(v)
        # ---- Phase VIII §2 (§10.89): Runtime + Numerical + Region axes ----
        elif k == "mark_step_begin":
            plan.mark_step_begin = bool(v)
        elif k == "kv_clone":
            # flat alias for plan.prefill.kv_clone (Runtime layer); the
            # mark_step_begin dependency is enforced by plan.validate()
            plan.prefill.kv_clone = bool(v)
        elif k == "vision_batch_cameras":
            plan.vision_batch_cameras = bool(v)
        elif k == "fp32_precision":
            plan.fp32_precision = str(v)   # membership checked by plan.validate()
        elif k == "attention_qk_dtype":
            plan.attention_qk_dtype = str(v)  # membership checked by validate()
        elif k == "vla_optimizations":
            if not isinstance(v, list):
                raise ValueError("vla_optimizations must be a list")
            plan.vla_optimizations = list(v)
        elif k == "architecture":
            if not isinstance(v, dict):
                raise ValueError("architecture must be an object")
            plan.architecture = dict(v)
        elif k == "licm":
            if not isinstance(v, dict):
                raise ValueError("licm must be an object {hoist_chains: bool}")
            unknown = set(v) - {"hoist_chains"}
            if unknown:
                raise ValueError(f"licm: unknown keys {sorted(unknown)}")
            if "hoist_chains" in v:
                plan.licm.hoist_chains = bool(v["hoist_chains"])
        elif k in ("prefill", "denoise"):
            if not isinstance(v, dict):
                raise ValueError(f"{k} must be an object")
            r = getattr(plan, k)
            for f in ("compile", "mode", "cudagraph", "granularity",
                      "scope", "cudagraph_scope", "vision"):
                if f in v and hasattr(r, f):
                    setattr(r, f, v[f])
    # Phase VIII §3 (§10.91): candidate legality pre-check — a table that
    # EXISTS on disk must be compatible with the plan it is paired with
    # (stack / fp32_precision / recorded capture provenance). Problems ->
    # ValueError at DECISION time (clearer than the later execute_plan
    # load() failure); warnings (missing provenance on historical tables)
    # are informational and deliberately not surfaced here. A missing
    # file is left to execute_plan (the AI may name a table that exists
    # only on the GPU-side artifact tree).
    if plan.autotune_pin:
        from .autotune_pin import table_compatibility
        _tp = Path(__file__).resolve().parents[1] / plan.autotune_pin
        if _tp.exists():
            try:
                _meta = json.loads(_tp.read_text()).get("meta", {})
            except Exception:
                _meta = {}
            _probs, _warns = table_compatibility(_meta, plan)
            if _probs:
                raise ValueError(
                    f"autotune_pin={plan.autotune_pin!r} is incompatible "
                    "with this plan: " + "; ".join(_probs))
    probs = plan.validate()
    if probs:
        raise ValueError("illegal plan: " + "; ".join(probs))
    return plan


__all__ = ["build_context", "render_prompt", "parse_plan", "legal_pass_info", "_ARM_SCOPE"]
