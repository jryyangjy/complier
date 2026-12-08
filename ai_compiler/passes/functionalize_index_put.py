"""FlowSpec Phase VI Task 6: functionalize in-place masked index assignment.

Motivation (Task 5 / §10.12): the SmolVLM vision tower's embedding preprocessing
(transformers smolvlm modeling, SmolVLMVisionEmbeddings.forward) computes
NaViT-style position ids with

    position_ids[patch_attention_mask.view(B, -1)] = pos_ids[patch_attention_mask.view(B, -1)]

which exports to `aten.index_put_(position_ids, [mask], pos_ids[mask], False)` —
an in-place scatter that is NOT stream-capturable (cudaErrorStreamCaptureInvalidated,
measured 15/15 hard-fail for scope=full). This pass rewrites the pattern to its
exact functional equivalent:

    x[m] = y[m]   ≡   torch.where(m, y, x)        (m a boolean mask)

Semantics: entries where m is True take y's values, entries where m is False keep
x's — precisely what the masked in-place assignment does. The rewrite consumes
the FULL source tensor y (not the compressed y[m] selection, which becomes dead
code and is eliminated), so torch.where(m, y, x) is shape-exact and the rewrite
is valid for ANY boolean mask, not just the all-ones mask this workload uses
(the compressed-selection form where(m, y[m], x) would NOT be: y[m] shrinks to
[num_true] and cannot broadcast against x). Boolean-mask indexing has no
duplicate-index ordering concerns (unlike integer-tensor indices).
No weights, dtype, resolution or mask semantics change; the op count drops by
one (index_put_ + its masked-select RHS collapse into a single where).

Conservative legality (anything else -> reject with reason):
  * target ends with "index_put_", accumulate=False constant;
  * exactly one index, a boolean-dtype fx.Node (export FakeTensor meta verified);
  * the assigned values are produced by index/masked_select over the SAME mask
    (identity, or one view/alias layer over it) — i.e. the y[m] RHS shape;
  * the LHS tensor has exactly one use (the index_put_ itself), so no other
    consumer observes the in-place mutation.
"""
from __future__ import annotations
import torch
import torch.fx as fx
from .base import GraphPass, TransformReport

_VIEWish = (".view.default", ".reshape.default", ".alias", ".contiguous.default",
            ".expand.default")


def _target_name(n):
    return str(n.target).rsplit(".", 1)[-1] if n.op == "call_function" else ""


def _full_target(n):
    return str(n.target) if n.op == "call_function" else ""


def _is_bool(n):
    val = getattr(n, "meta", {}).get("val")
    return getattr(val, "dtype", None) == torch.bool


def _mask_source(n, depth=0):
    """Resolve a mask-ish node to its underlying tensor node through view/alias
    layers (bounded depth). Returns the node itself when it is not a view."""
    cur = n
    for _ in range(depth + 1):
        if cur.op != "call_function":
            return cur
        t = _full_target(cur)
        if any(t.endswith(v) for v in _VIEWish) and cur.args and isinstance(cur.args[0], fx.Node):
            cur = cur.args[0]
        else:
            return cur
    return cur


def _same_mask(a, b):
    return a is b or _mask_source(a) is _mask_source(b)


def _broadcastable_to(ms, xs):
    """True when a mask of shape ms can broadcast elementwise onto the LHS shape
    xs (torch.where requires it). The real SmolVLM pattern has mask [1,1024]
    against full [1,1024]; a row-mask ([4] against [4,8]) is NOT elementwise
    and must be rejected (conservative)."""
    if ms is None or xs is None:
        return False
    ms, xs = tuple(ms), tuple(xs)
    if len(ms) > len(xs):
        return False
    pad = len(xs) - len(ms)
    for i, (m, x) in enumerate(zip((None,) * pad + ms, xs)):
        if m is None or m == x or m == 1 or x == 1:
            continue
        return False
    return True


def _rhs_is_masked_select(n, mask):
    """True when n computes src[mask] (aten.index / masked_select over `mask`).
    Export lowers boolean-mask getitem to aten.index.Tensor (observed in the real
    SmolVLMVisionEmbeddings export, task6 probe job 29197) — accept all index
    overloads plus masked_select and operator.getitem."""
    if n.op != "call_function":
        return False
    t = _full_target(n)
    if not (t.endswith(".index.default") or t.endswith(".index.Tensor")
            or ".masked_select" in t or t.endswith("masked_select.default")
            or t.endswith("operator.getitem")):
        return False
    args = n.args
    if not args or not isinstance(args[0], fx.Node):
        return False
    idx = args[1] if len(args) > 1 else None
    if isinstance(idx, (list, tuple)):
        idx = idx[0] if len(idx) == 1 else None
    return idx is not None and isinstance(idx, fx.Node) and _same_mask(idx, mask)


def _index_put_info(n):
    """If n is a functionalizable masked index_put_, return
    (lhs, mask, values, values_src) else None."""
    if n.op != "call_function":
        return None
    t = _full_target(n)
    # NB: the exported target is "aten.index_put_.default" — it ends with the
    # OVERLOAD name, not "index_put_" (bug in the first version, probe job
    # 29197: endswith("index_put_") never matched -> pass always rejected).
    if "index_put_" not in t:
        return None
    args, kw = n.args, (n.kwargs or {})
    if len(args) < 3:
        return None
    lhs, indices, values, accum = args[0], args[1], args[2], args[3] if len(args) > 3 else kw.get("accumulate", False)
    if accum is not False:
        return None
    if not isinstance(indices, (list, tuple)) or len(indices) != 1:
        return None
    mask = indices[0]
    if not isinstance(mask, fx.Node) or not _is_bool(mask):
        return None
    if not isinstance(values, fx.Node):
        return None
    if not _rhs_is_masked_select(values, mask):
        return None
    src = values.args[0]
    # LHS must have a single use (this index_put_) so no other consumer sees the
    # in-place mutation; a functional rewrite must not change observable state.
    if len(list(lhs.users)) != 1:
        return None
    # torch.where(mask, src, lhs) requires the mask to broadcast elementwise onto
    # the LHS (a row-mask x[m] with m shorter than x is NOT elementwise — reject).
    mval = getattr(mask, "meta", {}).get("val")
    lval = getattr(lhs, "meta", {}).get("val")
    if not _broadcastable_to(getattr(mval, "shape", None),
                             getattr(lval, "shape", None)):
        return None
    return lhs, mask, values, src


class FunctionalizeIndexPutPass(GraphPass):
    name = "functionalize_index_put"
    benefit_class = "positive"   # removes an un-capturable in-place scatter; same op count
    description = ("Rewrite x[bool_mask] = y[bool_mask] (aten.index_put_) to the exact "
                   "functional torch.where(mask, y, x). Removes in-place scatters that "
                   "block CUDA-graph capture; numerics identical for any boolean mask.")

    def is_legal(self, gm, ctx):
        n_ip = 0
        for n in gm.graph.nodes:
            if _target_name(n) != "index_put_" and "index_put_" not in _full_target(n):
                continue
            n_ip += 1
            info = _index_put_info(n)
            if info is None:
                return (False, f"index_put_ node {n.name} is not the boolean-masked "
                               f"x[m]=y[m] pattern (accumulate/indices/RHS/LHS-use "
                               f"check failed); refusing (conservative)")
        if n_ip == 0:
            return (False, "no index_put_ nodes found in graph")
        return (True, f"{n_ip} boolean-masked index_put_ node(s), all functionalizable")

    def apply(self, gm, ctx):
        nb = len(list(gm.graph.nodes))
        replaced = 0
        for n in list(gm.graph.nodes):
            if "index_put_" not in _full_target(n):
                continue
            info = _index_put_info(n)
            if info is None:
                continue
            lhs, mask, values, src = info
            # aten::where.self schema is (condition, self, other) -> condition ? self : other;
            # x[m] = y[m]  ==  where(m, y, x) with the FULL y (job 29199 step-0 bug: the
            # first version passed (src, lhs, condition=mask) — wrong binding — and
            # appended the node at the graph END, after its consumers, tripping
            # "used before it has been defined"; inserting_before(n) keeps the
            # topological order).
            with gm.graph.inserting_before(n):
                where = gm.graph.call_function(torch.ops.aten.where.self,
                                               (mask, src, lhs))
            where.meta["val"] = lhs.meta.get("val")
            n.replace_all_uses_with(where)
            gm.graph.erase_node(n)
            replaced += 1
        gm.graph.eliminate_dead_code()
        gm.recompile()
        na = len(list(gm.graph.nodes))
        rep = TransformReport(
            name=self.name, legal=True,
            legality_reason="boolean-masked x[m]=y[m] -> where(m, y, x); exact for any mask",
            nodes_before=nb, nodes_after=na, subgraphs_replaced=replaced,
            benefit_class=self.benefit_class,
            benefit_evidence=f"{replaced} index_put_ scatter(s) functionalized; "
                             f"removes stream-capture blocker")
        return gm, rep