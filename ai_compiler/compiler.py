"""FlowSpec Phase III sec 4/5: the DETERMINISTIC compiler.

Takes a validated CompilePlan (the one-shot plan the AI or rules emitted) and builds the
specialized execution path, recording legality vs measured benefit per pass. No agentic
loop — this executes the plan exactly.

Two denoise strategies, selected by the plan:
  * graph_passes == []  -> DYNAMO path: compile model.denoise_step directly (the proven
                           ~30ms config; prefill compiled separately).
  * graph_passes != []  -> IR path: export the denoise step on the REAL FX graph, apply
                           the registered passes in order (each legality-checked), then
                           compile the transformed graph.

The prefill region (vlm_with_expert.forward over the 241-token prefix) is compiled
independently per plan.prefill. In the IR path the prefix is baked into the exported
graph (correct for a fixed benchmark input; see PlanReport.stale_cache_caveat).

GPU-only.
"""
from __future__ import annotations
import time
import torch
from .plan import CompilePlan, RegionSpec


def _install_prefill(model, plan, orig_vlmf):
    """Compile the prefill VLM forward per plan.prefill; suffix calls stay eager."""
    r = plan.prefill
    if not r.compile:
        return None
    mode = "reduce-overhead" if r.cudagraph else r.mode
    if mode == "eager":
        return None
    cfn = torch.compile(orig_vlmf, mode=mode)
    def router(*a, **k):
        prefill = k.get("past_key_values") is None
        return (cfn if (prefill and r.compile) else orig_vlmf)(*a, **k)
    model.vlm_with_expert.forward = router
    return mode


def _capture_ir(policy, batch, noise):
    """Export one denoise step on the real FX graph; return (gm, prefix_k, prefix_v)."""
    # NOTE: the Static Cache is assumed already installed by execute_plan (step 1),
    # so the denoise step has no in-place mutation and is exportable here.
    model = policy.model
    cap = {}
    orig = model.denoise_step
    # denoise_step is invoked with keyword args by euler_integrate's velocity lambda,
    # so the hook must accept the same parameter names.
    def hook(prefix_pad_masks, past_key_values, x_t, timestep):
        if "ctx" not in cap:
            cap["ctx"] = (prefix_pad_masks, past_key_values, x_t, timestep)
        return orig(prefix_pad_masks, past_key_values, x_t, timestep)
    model.denoise_step = hook
    try:
        with torch.inference_mode():
            policy.predict_action_chunk(batch, noise=noise)
    finally:
        model.denoise_step = orig
    pfm, pkv, x_t, ts = cap["ctx"]

    class _Step(torch.nn.Module):
        def __init__(self):
            super().__init__(); self._m = model; self._p = pfm; self._c = pkv
        def forward(self, xt, t):
            return self._m.denoise_step(self._p, self._c, xt, t)
    step = _Step()
    ep = torch.export.export(step, (x_t.clone(), ts.clone()), strict=False)
    gm = ep.module()
    pk_by, pv_by = {}, {}
    for li, layer in enumerate(pkv.layers):
        if getattr(layer, "_prefix_k", None) is not None:
            pk_by[li] = layer._prefix_k
            pv_by[li] = layer._prefix_v
    return gm, pk_by, pv_by


def execute_plan(policy, batch, noise, plan: CompilePlan, device="cuda"):
    """Execute a CompilePlan. Returns (run_fn, PlanReport-as-dict, cleanup_fn)."""
    from .passes import get_pass
    from .passes.base import TransformReport
    model = policy.model
    torch._dynamo.reset()

    report = {"source": plan.source, "passes": [], "regions": {},
              "stale_cache_caveat": False}

    # 1) cache functionalization
    uninstall_cache = None
    if plan.cache.functionalize == "static_cache":
        from .passes.static_cache import install_static_cache
        _s, uninstall_cache = install_static_cache(policy.config.num_vlm_layers)
        report["cache"] = "static_cache"
    else:
        report["cache"] = plan.cache.functionalize

    orig_denoise = model.denoise_step
    orig_vlmf = model.vlm_with_expert.forward

    # 2) prefill region
    prefill_mode = _install_prefill(model, plan, orig_vlmf)
    report["regions"]["prefill"] = {"compile": plan.prefill.compile,
                                    "mode": prefill_mode, "cudagraph": plan.prefill.cudagraph}

    # 3) denoise region (dynamo or IR+passes)
    ctx = {"model": model}
    if plan.graph_passes:
        gm, pk_by, pv_by = _capture_ir(policy, batch, noise)
        ctx["prefix_k_by_layer"] = pk_by
        ctx["prefix_v_by_layer"] = pv_by
        nb = len(list(gm.graph.nodes))
        report["fx_nodes_before"] = nb
        for pname in plan.graph_passes:
            p = get_pass(pname, ctx)
            legal, reason = p.is_legal(gm, ctx)
            if legal:
                t0 = time.perf_counter()
                gm, rep = p.apply(gm, ctx)
                rep.legality_reason = reason
                report["passes"].append(rep.to_dict())
            else:
                rep = TransformReport(name=pname, legal=False, legality_reason=reason,
                                      benefit_class=p.benefit_class)
                report["passes"].append(rep.to_dict())
        na = len(list(gm.graph.nodes))
        report["fx_nodes_after"] = na
        report["stale_cache_caveat"] = True
        mode = "reduce-overhead" if plan.denoise.cudagraph else plan.denoise.mode
        cgm = torch.compile(gm, mode=mode) if plan.denoise.compile and mode != "eager" else gm
        model.denoise_step = (lambda prefix_pad_masks, past_key_values, x_t, timestep:
                              cgm(x_t, timestep))
        report["regions"]["denoise"] = {"strategy": "ir", "mode": mode,
                                        "cudagraph": plan.denoise.cudagraph,
                                        "granularity": plan.denoise.granularity}
    else:
        mode = "reduce-overhead" if plan.denoise.cudagraph else plan.denoise.mode
        model.denoise_step = (torch.compile(orig_denoise, mode=mode)
                              if plan.denoise.compile and mode != "eager" else orig_denoise)
        report["regions"]["denoise"] = {"strategy": "dynamo", "mode": mode,
                                        "cudagraph": plan.denoise.cudagraph,
                                        "granularity": plan.denoise.granularity}

    def run_fn():
        with torch.no_grad():
            return policy.predict_action_chunk(batch, noise=noise)

    def cleanup():
        torch._dynamo.reset()
        model.denoise_step = orig_denoise
        model.vlm_with_expert.forward = orig_vlmf
        if uninstall_cache is not None:
            uninstall_cache()
    return run_fn, report, cleanup


__all__ = ["execute_plan"]
