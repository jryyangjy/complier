"""FlowSpec Core Task 2 · Pass A (IR-level): Cross-Attention KV Projection Hoisting.

Applies the hoisting as a transform on the REAL exported denoise-step FX graph
(P8, 2592 nodes) instead of a Python source monkeypatch. For each cross layer the
graph contains the loop-invariant chain

    lifted_tensor (prefix K/V constant) -> transpose -> to(dtype) -> reshape
        -> linear(k_proj/v_proj) -> view   ->  (RoPE / attention)

whose value depends only on the fixed prefix + frozen weights. We replace the
`view` node (final [B, S, H', D'] tensor) with a precomputed constant, eliminating
the 8 k_proj/v_proj GEMMs (recomputed every Euler step) from the compiled graph
with NO Python patch overhead.

Usage:
    gm, meta = apply_ir_kv_hoist(gm, model, prefix_k_by_layer, prefix_v_by_layer)
"""
from __future__ import annotations
import torch
from .kv_hoisting import _vlm, _cross_layer_indices, prepare_kv_hoisting


def _find(gm, op, pred):
    for n in gm.graph.nodes:
        if n.op == op and pred(n):
            return n
    return None


def _linear_for_weight(gm, wname):
    wnode = _find(gm, "get_attr", lambda n: n.target == wname)
    if wnode is None:
        raise KeyError(f"weight get_attr not found: {wname}")
    linears = [u for u in wnode.users if "linear" in str(u.target)]
    if len(linears) != 1:
        raise ValueError(f"expected 1 linear for {wname}, found {len(linears)}")
    return linears[0]


def apply_ir_kv_hoist(gm, model, prefix_k_by_layer, prefix_v_by_layer):
    """Substitute the 8 cross-layer k_proj/v_proj(prefix) subgraphs with constants."""
    ekey, evals = prepare_kv_hoisting(model, prefix_k_by_layer, prefix_v_by_layer)
    meta = {"replaced_k": 0, "replaced_v": 0, "layers": []}
    for li in _cross_layer_indices(model):
        for tag, const in (("k", ekey[li]), ("v", evals[li])):
            wname = (f"_model.vlm_with_expert.lm_expert.layers.{li}"
                     f".self_attn.{tag}_proj.weight")
            L = _linear_for_weight(gm, wname)
            views = [u for u in L.users if "view" in str(u.target) or "reshape" in str(u.target)]
            if len(views) != 1:
                raise ValueError(f"expected 1 view user for {wname} linear, found {len(views)}")
            V = views[0]
            cname = f"_flowspec_hoist_{li}_{tag}"
            gm.register_buffer(cname, const.detach().clone(), persistent=False)
            with gm.graph.inserting_before(V):
                cnode = gm.graph.create_node("get_attr", cname)
            V.replace_all_uses_with(cnode)
            meta[f"replaced_{tag}"] += 1
            meta["layers"].append((li, tag, str(V.target)))
    gm.graph.eliminate_dead_code()
    gm.recompile()
    return gm, meta
