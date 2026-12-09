"""Phase VI Task 18b: horizontal fusion of shared-input linear layers.

Task 18's kernel census on the best system (fs_msB_nokv) showed the GEMM time
is dominated by MANY TINY matrix multiplies (small-tile wmma kernels, a few us
each — launch/occupancy-bound, not FLOP-bound). The exported denoise-step graph
contains groups of aten.linear nodes that consume the SAME input node with
different constant weights (per-layer q/k/v projections pre-LICM; gate/up MLP
projections in every layer). Inductor compiles each linear separately and never
merges them: each tiny GEMM re-reads the shared activation and pays its own
launch/tail latency inside the CUDA graph.

Transform (per group of >=2 linears sharing one input node):
    y_i = linear(x, W_i[, b_i])   ->   Y = linear(x, cat([W_1..W_n], 0)[, cat(b)])
                                       y_i = Y.split_with_sizes(sizes)[i]

Mathematically identical (each output slice is exactly one member's GEMM);
bf16 accumulation order may differ slightly because the fused GEMM uses a
different tiling — the benchmark gates on the usual max_abs < 0.03 correctness
convention, NOT bit-identity.

Conservative legality rules (skip a group unless ALL hold):
  * every member is aten.linear.default(input_node, weight[, bias]) with the
    SAME input Node object;
  * every weight is a get_attr (constant) node — fused weights are materialized
    once via register_buffer (the ir_kv_hoist convention);
  * all weights are 2-D with the same K dim (shape[1]) and the same dtype;
  * bias presence is uniform across the group (all-or-none; mixed groups are
    skipped rather than padded with zeros);
  * group size >= 2.

Ordering: run AFTER per_request_licm when both are used — LICM removes the
loop-invariant k/v projections from the graph first, and this pass fuses
whatever shared-input groups remain (e.g. the gate/up MLP pairs).
"""
from __future__ import annotations
import operator

import torch
import torch.fx as fx
from .base import GraphPass, TransformReport
# Export-graph weights are get_attr nodes whose targets are DOTTED paths
# ("_m.vlm_with_expert...q_proj.weight") that plain getattr cannot walk;
# LICM's resolver covers named_parameters/_buffers/_constants + last-segment
# indexing (Task 18d diag: all 24 groups existed but every weight was
# "not resolvable" under plain getattr).
from .per_request_licm import _resolve, _collect_attr_tensors

_LINEAR_TARGETS = ("aten.linear.default", "torch.ops.aten.linear.default")


def _linear_info(n):
    """If n is an aten.linear call with a get_attr weight, return
    (input_node, weight_node, bias_node_or_None); else None."""
    if n.op != "call_function":
        return None
    if str(n.target) not in _LINEAR_TARGETS:
        return None
    args = n.args
    if len(args) < 2 or not isinstance(args[0], fx.Node) or not isinstance(args[1], fx.Node):
        return None
    x, w = args[0], args[1]
    b = args[2] if len(args) > 2 else None
    if w.op != "get_attr":
        return None
    if b is not None and (not isinstance(b, fx.Node) or b.op != "get_attr"):
        return None
    return x, w, b


def _find_groups(gm):
    """Shared-input linear groups in graph order: (input_node, [member nodes])."""
    by_input = {}
    for n in gm.graph.nodes:
        if _linear_info(n) is not None:
            by_input.setdefault(_linear_info(n)[0], []).append(n)
    return [(x, ms) for x, ms in by_input.items() if len(ms) >= 2]


def _fuseable(gm, members, attr_map):
    """Structural + tensor checks for one group. Returns (ok, reason)."""
    infos = [_linear_info(m) for m in members]
    kdims, dtypes, has_bias = set(), set(), None
    for (_x, w, b) in infos:
        wt = _resolve(gm, attr_map, w.target)
        if wt is None:
            return False, f"weight {w.target} not resolvable on gm"
        if not isinstance(wt, torch.Tensor) or wt.dim() != 2:
            return False, f"weight {w.target} not a 2-D tensor"
        kdims.add(wt.shape[1])
        dtypes.add(wt.dtype)
        hb = b is not None
        if has_bias is None:
            has_bias = hb
        elif hb != has_bias:
            return False, "mixed bias presence in group"
    if len(kdims) != 1:
        return False, f"mismatched K dims {sorted(kdims)}"
    if len(dtypes) != 1:
        return False, "mixed weight dtypes in group"
    return True, "ok"


class FuseSharedInputLinearsPass(GraphPass):
    name = "fuse_shared_input_linears"
    benefit_class = "positive"   # a priori: fewer tiny-GEMM launches (Task 18 census)
    description = ("Horizontal fusion: merge aten.linear groups that share one input "
                   "node and constant weights (q/k/v, gate/up) into a single GEMM + "
                   "split. Mathematically identical slices; bf16 tiling may differ.")

    def is_legal(self, gm, ctx):
        attr_map = _collect_attr_tensors(gm)
        groups = _find_groups(gm)
        cands, reject_reasons = [], []
        for x, ms in groups:
            ok, why = _fuseable(gm, ms, attr_map)
            if ok:
                cands.append((x, ms))
            else:
                reject_reasons.append(why)
        if not cands:
            detail = (f"rejects: {sorted(set(reject_reasons))[:3]}"
                      if reject_reasons else "no groups at all")
            return (False, f"{len(groups)} shared-input group(s) found; "
                           f"0 fuseable ({detail})")
        sizes = ",".join(str(len(m)) for _, m in cands)
        return (True, f"{len(cands)} fuseable groups (sizes {sizes}); "
                      f"{sum(len(m) for _, m in cands)} linear nodes -> "
                      f"{len(cands)} fused GEMMs")

    def apply(self, gm, ctx):
        nb = len(list(gm.graph.nodes))
        attr_map = _collect_attr_tensors(gm)
        fused = members_gone = 0
        for _x, members in _find_groups(gm):
            if not _fuseable(gm, members, attr_map)[0]:
                continue
            infos = [_linear_info(m) for m in members]
            weights = [_resolve(gm, attr_map, w.target) for (_x, w, _b) in infos]
            biases = [b for (_x, _w, b) in infos]
            has_bias = biases[0] is not None
            with torch.no_grad():
                fw = torch.cat(weights, dim=0).contiguous()
                fb = (torch.cat([_resolve(gm, attr_map, b.target) for b in biases],
                                dim=0).contiguous() if has_bias else None)
            wname = f"_flowspec_fused_w_{fused}"
            gm.register_buffer(wname, fw, persistent=False)
            anchor = members[0]
            x_node = anchor.args[0]
            with gm.graph.inserting_before(anchor):
                wnode = gm.graph.create_node("get_attr", wname)
                if fb is not None:
                    bname = f"_flowspec_fused_b_{fused}"
                    gm.register_buffer(bname, fb, persistent=False)
                    bnode = gm.graph.create_node("get_attr", bname)
                    flin = gm.graph.create_node(
                        "call_function", torch.ops.aten.linear.default,
                        (x_node, wnode, bnode))
                else:
                    flin = gm.graph.create_node(
                        "call_function", torch.ops.aten.linear.default,
                        (x_node, wnode))
            sizes = [int(wt.shape[0]) for wt in weights]
            with gm.graph.inserting_after(flin):
                split = gm.graph.create_node(
                    "call_function", torch.ops.aten.split_with_sizes.default,
                    (flin, tuple(sizes), -1))
            for i, m in enumerate(members):
                with gm.graph.inserting_after(split):
                    piece = gm.graph.create_node(
                        "call_function", operator.getitem, (split, i))
                m.replace_all_uses_with(piece)
                gm.graph.erase_node(m)
                members_gone += 1
            fused += 1
        gm.graph.eliminate_dead_code()
        gm.recompile()
        na = len(list(gm.graph.nodes))
        rep = TransformReport(
            name=self.name, legal=True,
            legality_reason="shared-input constant-weight linear groups fused "
                            "(mathematically identical slices; bf16 tiling may differ)",
            nodes_before=nb, nodes_after=na, subgraphs_replaced=fused,
            benefit_class=self.benefit_class,
            benefit_evidence=f"{fused} groups fused ({members_gone} linear nodes -> "
                             f"{fused} GEMMs + splits); expect fewer tiny-GEMM launches")
        return gm, rep