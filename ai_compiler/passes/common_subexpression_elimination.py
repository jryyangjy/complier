"""FlowSpec Phase VI Task 1.4: REAL CSE on the exported denoise-step graph.

Groups nodes by (op, target, structural args, kwargs) and, within a group, merges
nodes with IDENTICAL FakeTensor meta (same dtype AND shape) into one, replacing the
users of the duplicates. Guards:
  * only call_function nodes with pure targets (skips anything impure per
    fx_ir.loop_structure._node_pure),
  * duplicates must have equal meta["val"] dtype+shape (or both meta-free AND
    structurally identical — accepted, since identical op+args on identical input
    nodes is the same computation),
  * never merges placeholders / get_attrs / outputs.

Conservative by construction: when meta is missing on either side, the two nodes must
directly consume the SAME input nodes (identity), which makes them the same
computation regardless of dtype knowledge."""
from __future__ import annotations
from ..fx_ir.loop_structure import _node_pure
from .base import GraphPass, TransformReport


def _meta_key(n):
    val = getattr(n, "meta", {}).get("val")
    if val is None:
        return None
    dtype = getattr(val, "dtype", None)
    shape = tuple(getattr(val, "shape", ()) or ())
    return (str(dtype), shape)


def _struct_key(n):
    def s(a):
        import torch.fx as fx
        if isinstance(a, fx.Node):
            return f"@{a.name}"
        if isinstance(a, (list, tuple)):
            return type(a).__name__ + "[" + ",".join(s(x) for x in a) + "]"
        if isinstance(a, dict):
            return "{" + ",".join(f"{k}:{s(v)}" for k, v in sorted(a.items())) + "}"
        return repr(a)
    return (n.op, str(n.target), tuple(s(a) for a in n.args),
            tuple(sorted((k, s(v)) for k, v in (n.kwargs or {}).items())))


def _groups(gm):
    groups = {}
    for n in gm.graph.nodes:
        if n.op != "call_function" or not _node_pure(n):
            continue
        sk = _struct_key(n)
        groups.setdefault(sk, []).append(n)
    return groups


def _mergable(a, b):
    ma, mb = _meta_key(a), _meta_key(b)
    if ma is not None and mb is not None:
        return ma == mb
    # meta missing on at least one side: require identical input-node identity
    return [x.name for x in a.all_input_nodes] == [x.name for x in b.all_input_nodes]


class CommonSubexpressionEliminationPass(GraphPass):
    name = "cse"
    benefit_class = "positive"   # strictly fewer nodes/kernels when duplicates exist
    description = ("Common-subexpression elimination on pure call_function nodes with "
                   "identical structure and (meta-verified) identical output dtype/shape.")

    def is_legal(self, gm, ctx):
        dup = 0
        for nodes in _groups(gm).values():
            kept = []
            for n in nodes:
                if any(_mergable(n, k) for k in kept):
                    dup += 1
                else:
                    kept.append(n)
        if dup == 0:
            return (False, "no mergeable duplicate computations found")
        return (True, f"{dup} duplicate computations found")

    def apply(self, gm, ctx):
        nb = len(list(gm.graph.nodes))
        removed = 0
        for nodes in _groups(gm).values():
            kept = []
            for n in nodes:
                target_keep = next((k for k in kept if _mergable(n, k)), None)
                if target_keep is not None:
                    n.replace_all_uses_with(target_keep)
                    removed += 1
                else:
                    kept.append(n)
        gm.graph.eliminate_dead_code()
        gm.recompile()
        na = len(list(gm.graph.nodes))
        rep = TransformReport(
            name=self.name, legal=True,
            legality_reason="pure nodes with identical structure + dtype/shape meta merged",
            nodes_before=nb, nodes_after=na, subgraphs_replaced=removed,
            benefit_class=self.benefit_class,
            benefit_evidence=f"{removed} duplicate computations eliminated")
        return gm, rep