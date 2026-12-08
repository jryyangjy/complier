"""FlowSpec Phase VI Task 1.4: REAL redundant-cast elimination on the exported graph.

SmolVLA's attention code wraps most projections in defensive
`.to(dtype=weight.dtype)` casts; on the traced graph many of these are no-ops
(input dtype already equals the target) or immediately-cancelling duplicates.

Elimination rule (strictly numerics-preserving, using export FakeTensor meta):
  * `to(x, dtype=d)` where meta(x).dtype == d  -> replace uses with x (pure no-op), or
  * a cast whose result has exactly one use and whose own input was produced by an
    identical-dtype cast chain collapses iteratively (same rule, applied to fixed point).

Anything without dtype meta is left untouched (conservative)."""
from __future__ import annotations
import torch
import torch.fx as fx
from .base import GraphPass, TransformReport

_CAST_TARGETS = ("aten.to.default", "aten.to.dtype",
                 "torch.ops.aten.to.default", "torch.ops.aten.to.dtype")


def _cast_info(n):
    """If n is a dtype cast, return (input_node, target_dtype_or_None)."""
    if n.op != "call_function":
        return None
    t = str(n.target)
    if not (t in _CAST_TARGETS or t.endswith(".to.default") or t.endswith(".to.dtype")):
        return None
    args = n.args
    if not args or not isinstance(args[0], fx.Node):
        return None
    dt = None
    for a in args[1:]:
        if isinstance(a, torch.dtype):
            dt = a
    kw = n.kwargs or {}
    if dt is None and "dtype" in kw:
        dt = kw["dtype"]
    return args[0], dt


def _dtype_of(n):
    val = getattr(n, "meta", {}).get("val")
    return getattr(val, "dtype", None)


class RedundantCastEliminationPass(GraphPass):
    name = "redundant_cast_elimination"
    benefit_class = "neutral"   # removes no-op nodes; GEMM/launch count unchanged
    description = ("Remove .to(dtype) casts whose input already has the target dtype "
                   "(export FakeTensor meta verified). Strictly numerics-preserving.")

    def is_legal(self, gm, ctx):
        n_casts = removed = 0
        for n in gm.graph.nodes:
            ci = _cast_info(n)
            if ci is None:
                continue
            src, dt = ci
            if dt is None:
                return (False, f"cast node {n.name} has no explicit dtype; skipping "
                               f"graph (conservative)")
            n_casts += 1
            if _dtype_of(src) == dt:
                removed += 1
        if n_casts == 0:
            return (False, "no dtype-cast nodes found in graph")
        if removed == 0:
            return (False, f"all {n_casts} casts change dtype (none removable)")
        return (True, f"{removed}/{n_casts} casts are dtype no-ops")

    def apply(self, gm, ctx):
        nb = len(list(gm.graph.nodes))
        removed = 0
        changed = True
        while changed:                      # fixed point: cascades cancel too
            changed = False
            for n in list(gm.graph.nodes):
                ci = _cast_info(n)
                if ci is None:
                    continue
                src, dt = ci
                if dt is None or _dtype_of(src) != dt:
                    continue
                n.replace_all_uses_with(src)
                gm.graph.erase_node(n)   # erase now: a dead cast would re-trigger forever
                changed = True
                removed += 1
        gm.graph.eliminate_dead_code()
        gm.recompile()
        na = len(list(gm.graph.nodes))
        rep = TransformReport(
            name=self.name, legal=True,
            legality_reason="dtype no-op casts removed (meta-verified identical dtype)",
            nodes_before=nb, nodes_after=na, subgraphs_replaced=removed,
            benefit_class=self.benefit_class,
            benefit_evidence=f"{removed} cast nodes eliminated; numerics identical")
        return gm, rep