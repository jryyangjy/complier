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

Arms (what the AI may decide):
  ai-graph : which graph passes to apply
  ai-region: prefill/denoise region partitioning (mode, cudagraph, granularity)
  ai-kernel: the kernel tier (default vs P1.3-tuned Triton vision GEMM) +
             the TileLang kernel schedule
  ai-full  : all of the above

CPU-only (the LLM decision + parsing); the GPU side gathers the context.
"""
from __future__ import annotations
import json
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


def build_context(ir_summary, shapes, region_times_ms, hw, historical_perf):
    """Assemble the structured context the LLM reasons over. All inputs are REAL."""
    return {
        "ir": ir_summary,                       # {nodes, top_ops:[(op,count)], dtype}
        "shapes": shapes,                       # key tensors {name: [dims]}
        "region_times_ms": region_times_ms,     # {prefill_embed, prefill_vlmf, denoise}
        "hardware": hw,                         # {gpu, sm, mem_gb, dtype}
        "historical_perf": historical_perf,     # {candidate_name: {p50_ms, diff, ...}}
        "legal_passes": legal_pass_info(),
        "kernel_verdicts": p1_3_kernel_verdicts(),   # REAL P1.3 Triton-vs-cuBLAS data
        "pin_tables": pin_table_info(),         # REAL captured autotune pin tables
    }


_ARM_SCOPE = {
    "ai-graph":  ["graph_passes"],
    "ai-region": ["prefill", "denoise", "autotune_pin"],
    "ai-kernel": ["kernel_schedule", "kernel_tier"],
    "ai-full":   ["graph_passes", "prefill", "denoise", "kernel_schedule",
                  "kernel_tier", "autotune_pin"],
}


def render_prompt(ctx, arm, baseline):
    scope = _ARM_SCOPE[arm]
    scope_desc = {
        "graph_passes": "the ordered list of graph passes to apply (from legal_passes)",
        "prefill": "the prefill region spec: {compile, mode, cudagraph}",
        "denoise": "the denoise region spec: {compile, mode, cudagraph, granularity}",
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
        "kernel_tier": ("the low-level kernel choice for the hot vision-tower Linears: "
                        "'default' (stock cuBLAS/addmm) or 'triton_vision' "
                        "(P1.3-tuned Triton GEMM; measured per-shape verdicts are in "
                        "the context's kernel_verdicts when available)"),
        "autotune_pin": ("path (repo-relative) to a captured autotune pin table "
                         "(context: pin_tables), or \"\" for native stochastic "
                         "autotune. Setting it REQUIRES denoise.mode = "
                         "max-autotune and freezes the whole kernel selection "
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
                         "meta.robustness records the full protocol."),
    }
    lines = [
        "You are the strategy generator for an application-specific VLA inference compiler.",
        "Make a ONE-SHOT compilation decision. No tools, no iteration; output one JSON plan.",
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
        elif k == "autotune_pin":
            plan.autotune_pin = str(v)     # mode coupling checked by plan.validate()
        elif k == "graph_passes":
            plan.graph_passes = list(v)
        elif k in ("prefill", "denoise"):
            if not isinstance(v, dict):
                raise ValueError(f"{k} must be an object")
            r = getattr(plan, k)
            for f in ("compile", "mode", "cudagraph", "granularity",
                      "scope", "cudagraph_scope"):
                if f in v and hasattr(r, f):
                    setattr(r, f, v[f])
    probs = plan.validate()
    if probs:
        raise ValueError("illegal plan: " + "; ".join(probs))
    return plan


__all__ = ["build_context", "render_prompt", "parse_plan", "legal_pass_info", "_ARM_SCOPE"]
