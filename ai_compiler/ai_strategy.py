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


def build_context(ir_summary, shapes, region_times_ms, hw, historical_perf):
    """Assemble the structured context the LLM reasons over. All inputs are REAL."""
    return {
        "ir": ir_summary,                       # {nodes, top_ops:[(op,count)], dtype}
        "shapes": shapes,                       # key tensors {name: [dims]}
        "region_times_ms": region_times_ms,     # {prefill_embed, prefill_vlmf, denoise}
        "hardware": hw,                         # {gpu, sm, mem_gb, dtype}
        "historical_perf": historical_perf,     # {candidate_name: {p50_ms, diff, ...}}
        "legal_passes": legal_pass_info(),
    }


_ARM_SCOPE = {
    "ai-graph":  ["graph_passes"],
    "ai-region": ["prefill", "denoise"],
    "ai-kernel": ["kernel_schedule", "kernel_tier"],
    "ai-full":   ["graph_passes", "prefill", "denoise", "kernel_schedule", "kernel_tier"],
}


def render_prompt(ctx, arm, baseline):
    scope = _ARM_SCOPE[arm]
    scope_desc = {
        "graph_passes": "the ordered list of graph passes to apply (from legal_passes)",
        "prefill": "the prefill region spec: {compile, mode, cudagraph}",
        "denoise": "the denoise region spec: {compile, mode, cudagraph, granularity}",
        "kernel_schedule": "the TileLang GEMM tile: {block_M, block_N, block_K, threads, num_stages}",
        "kernel_tier": ("the low-level kernel choice for the hot vision-tower Linears: "
                        "'default' (stock cuBLAS/addmm) or 'triton_vision' "
                        "(P1.3-tuned Triton GEMM; measured per-shape verdicts are in "
                        "the context's kernel_verdicts when available)"),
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
            ks = plan.kernel_schedule
            for f in ("block_M", "block_N", "block_K", "threads", "num_stages"):
                if f in v:
                    setattr(ks, f, int(v[f]))
        elif k == "kernel_tier":
            plan.kernel_tier = str(v)      # membership checked by plan.validate()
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
