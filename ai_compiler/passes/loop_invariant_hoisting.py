"""FlowSpec Phase III sec 4: loop-invariant KV hoisting as a unified GraphPass.

Wraps the Phase-II IR-level transform (passes/ir_kv_hoist.apply_ir_kv_hoist) in the
GraphPass interface so the deterministic compiler can schedule it from a CompilePlan.

ctx requirements:
  model                 : the SmolVLA policy.model (for cross-layer indices + weights)
  prefix_k_by_layer     : {layer_idx: prefix_K tensor [B,H,S,D]}
  prefix_v_by_layer     : {layer_idx: prefix_V tensor [B,H,S,D]}

MEASURED STATUS (Phase II, RTX 5090): LEGAL and numerically lossless (diff 0.0), but
NEUTRAL-NEGATIVE end-to-end — the 8 hoisted 320-dim GEMMs are negligible in the
~5946-kernel launch-bound denoise, and the transform overhead dominates (cudagraph
45.84 ms vs 38.91 ms un-hoisted). Kept registered so the AI can still choose/reject it
(spec sec 4: distinguish legality from performance benefit).
"""
from __future__ import annotations
from .base import GraphPass, TransformReport


class LoopInvariantHoistingPass(GraphPass):
    name = "loop_invariant_hoisting"
    benefit_class = "negative"   # measured: legal + lossless, no E2E speedup here
    description = ("Hoist the 8 cross-layer k_proj/v_proj(prefix) GEMMs (loop-invariant "
                   "over the 10-step denoise) into precomputed constants. Legal & lossless; "
                   "measured neutral-negative on this launch-bound model.")

    def _cross_indices(self, model):
        from .kv_hoisting import _cross_layer_indices
        return _cross_layer_indices(model)

    def is_legal(self, gm, ctx):
        model = ctx.get("model")
        if model is None:
            return (False, "ctx missing 'model'")
        if "prefix_k_by_layer" not in ctx or "prefix_v_by_layer" not in ctx:
            return (False, "ctx missing prefix_k_by_layer / prefix_v_by_layer")
        from .ir_kv_hoist import _find
        missing = []
        for li in self._cross_indices(model):
            for tag in ("k", "v"):
                wname = (f"_model.vlm_with_expert.lm_expert.layers.{li}"
                         f".self_attn.{tag}_proj.weight")
                if _find(gm, "get_attr", lambda n, w=wname: n.target == w) is None:
                    missing.append(wname)
        if missing:
            return (False, f"{len(missing)} missing weight get_attr nodes (e.g. "
                           f"{missing[0]})")
        return (True, "8 cross layers' k/v_proj(prefix) subgraphs present & loop-invariant")

    def apply(self, gm, ctx):
        from .ir_kv_hoist import apply_ir_kv_hoist
        nb = len(list(gm.graph.nodes))
        gm2, meta = apply_ir_kv_hoist(gm, ctx["model"],
                                      ctx["prefix_k_by_layer"], ctx["prefix_v_by_layer"])
        na = len(list(gm2.graph.nodes))
        delta = 0
        for bname, buf in gm2.named_buffers():
            if bname.startswith("_flowspec_hoist_"):
                delta += buf.numel() * buf.element_size()
        rep = TransformReport(
            name=self.name, legal=True,
            legality_reason="loop-invariant K/V hoisting (prefix fixed + weights frozen)",
            nodes_before=nb, nodes_after=na,
            subgraphs_replaced=meta.get("replaced_k", 0) + meta.get("replaced_v", 0),
            cache_mem_delta_bytes=delta,
            benefit_class=self.benefit_class,
            benefit_evidence=("Phase II E2E: neutral-negative (cudagraph 45.84 vs 38.91 ms "
                              "un-hoisted); numerics diff 0.0"))
        return gm2, rep
