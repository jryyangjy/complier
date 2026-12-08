"""FlowSpec Phase VI Task 1.2/1.3: per-request LICM on the REAL exported graph.

Unlike passes/ir_kv_hoist.py (which BAKES per-request prefix projections as
register_buffer constants -> stale for every new observation), this pass:

  1. runs the REAL use-def loop-invariant analysis (fx_ir/loop_structure.classify),
  2. seeds candidate hoist chains from the model-specific k_proj/v_proj matchers but
     REQUIRES every chain node to pass the dependency check (loop-invariant + pure +
     exactly one prefix-tensor source, which must be the expected (layer, k/v)),
  3. rewrites the loop-body graph so that
       * every per-request prefix constant (prefix K/V baked at capture time) becomes
         an EXPLICIT tensor input, and
       * each hoisted projection chain leaves the loop body; its output becomes an
         EXPLICIT tensor input fed by a small per-request `pre_gm` executed ONCE per
         observation request (outside the 10 Euler steps),
  4. keeps DCE, so the compiled loop graph contains NO request-dependent constants:
     the SAME compiled GraphModule serves different same-shape requests (recompile only
     on shape guards).

New forward signature: (orig placeholders..., pfx_{li}_{k|v}..., h_{li}_{k|v}...)
in the deterministic orders recorded in ctx["licm"] for the compiler wiring.

ctx requirements:
  model                  SmolVLA VLAFlowMatching (cross-layer indices + weight names)
  prefix_k_by_layer      {li: prefix_K [B,H,S,D]} captured for THIS request
  prefix_v_by_layer      {li: prefix_V ...}
"""
from __future__ import annotations
import torch
import torch.fx as fx

from ..fx_ir.loop_structure import classify, transitive_deps
from .base import GraphPass, TransformReport
from .kv_hoisting import _cross_layer_indices


# --------------------------------------------------------------------------- helpers
def _collect_attr_tensors(gm):
    """name -> tensor for every tensor reachable as a get_attr target.

    Exported GraphModules expose tensors via _parameters/_buffers/_constants and
    (for nested modules) attribute paths. Index by exact name AND by last dotted
    segment so `a.b.c` targets can resolve to a flat `_constants['c']` entry."""
    out = {}

    def _add(name, t):
        if torch.is_tensor(t):
            out[name] = t
            out.setdefault(name.rsplit(".", 1)[-1], t)

    for n, p in gm.named_parameters():
        _add(n, p)
    for n, b in gm.named_buffers():
        _add(n, b)
    for n, t in (getattr(gm, "_constants", None) or {}).items():
        _add(n, t)
    return out


def _resolve(gm, attr_map, target):
    t = str(target)
    if t in attr_map:
        return attr_map[t]
    try:
        obj = gm
        for part in t.split("."):
            obj = getattr(obj, part)
        if torch.is_tensor(obj):
            return obj
    except AttributeError:
        pass
    return None


def _find_prefix_attr_nodes(gm, prefix_k_by_layer, prefix_v_by_layer):
    """get_attr node name -> (li, 'k'|'v') for nodes whose value IS a prefix tensor.

    Matched by (data_ptr, shape, dtype) first; falls back to a same-shape value probe
    (first-16 sample, then full equality) for exported clones."""
    attr_map = _collect_attr_tensors(gm)
    by_ptr = {}
    by_shape = {}
    for li, k in prefix_k_by_layer.items():
        by_ptr[(k.data_ptr(), tuple(k.shape), k.dtype)] = (li, "k")
        by_shape.setdefault(tuple(k.shape), []).append((li, "k", k))
    for li, v in prefix_v_by_layer.items():
        by_ptr[(v.data_ptr(), tuple(v.shape), v.dtype)] = (li, "v")
        by_shape.setdefault(tuple(v.shape), []).append((li, "v", v))
    found = {}
    for n in gm.graph.nodes:
        if n.op != "get_attr":
            continue
        t = _resolve(gm, attr_map, n.target)
        if not torch.is_tensor(t):
            continue
        key = (t.data_ptr(), tuple(t.shape), t.dtype)
        if key in by_ptr:
            found[n.name] = by_ptr[key]
            continue
        for li, tag, ref in by_shape.get(tuple(t.shape), ()):
            if (li, tag) in found.values():
                continue
            a, b = t.detach().reshape(-1)[:16], ref.detach().reshape(-1)[:16]
            if a.shape == b.shape and torch.equal(a, b) \
                    and torch.equal(t.detach(), ref.detach()):
                found[n.name] = (li, tag)
                break
    return found


def _chain_seed(gm, weight_attr_name):
    """Model-specific HINT: weight get_attr -> single linear user -> single view user."""
    wnode = next((n for n in gm.graph.nodes
                  if n.op == "get_attr" and str(n.target) == weight_attr_name), None)
    if wnode is None:
        return None, "weight get_attr not found"
    linears = [u for u in wnode.users if "linear" in str(u.target)]
    if len(linears) != 1:
        return None, f"expected 1 linear user of {weight_attr_name}, got {len(linears)}"
    views = [u for u in linears[0].users
             if "view" in str(u.target) or "reshape" in str(u.target)]
    if len(views) != 1:
        return None, f"expected 1 view user of {weight_attr_name} linear, got {len(views)}"
    return views[0], ""


def _map_args(fn, args, kwargs):
    def m(a):
        if isinstance(a, fx.Node):
            return fn(a)
        if isinstance(a, (list, tuple)):
            return type(a)(m(x) for x in a)
        if isinstance(a, dict):
            return {k: m(v) for k, v in a.items()}
        return a
    return tuple(m(a) for a in args), {k: m(v) for k, v in (kwargs or {}).items()}


# --------------------------------------------------------------------------- analysis
def _analyze(gm, ctx):
    """Shared by is_legal/apply. Returns (ok, reason, info)."""
    model = ctx.get("model")
    if model is None:
        return False, "ctx missing 'model'", None
    pk = ctx.get("prefix_k_by_layer") or {}
    pv = ctx.get("prefix_v_by_layer") or {}
    if not pk or not pv:
        return False, "ctx missing prefix_k_by_layer / prefix_v_by_layer", None

    placeholders = [n.name for n in gm.graph.nodes if n.op == "placeholder"]
    prefix_attrs = _find_prefix_attr_nodes(gm, pk, pv)
    if not prefix_attrs:
        return False, "no prefix K/V constants found in graph (capture mismatch?)", None

    # classify with the prefix get_attrs known as request sources; every placeholder is
    # treated as loop-carried (conservative: also covers explicit per-request inputs)
    cls = classify(gm, set(placeholders), set(prefix_attrs))

    by_name = {n.name: n for n in gm.graph.nodes}
    info = {"prefix_attrs": prefix_attrs, "classify": cls, "chains": {},
            "loop_vars": placeholders,
            "no_hoist": not ctx.get("licm_hoist_chains", True)}
    errors = []
    for li in ([] if info["no_hoist"] else _cross_layer_indices(model)):
        for tag in ("k", "v"):
            wname = (f"_model.vlm_with_expert.lm_expert.layers.{li}"
                     f".self_attn.{tag}_proj.weight")
            V, err = _chain_seed(gm, wname)
            if V is None:
                errors.append(f"layer {li} {tag}: {err}")
                continue
            chain = transitive_deps(gm, [V.name]) - {V.name}
            bad = sorted(c for c in chain if c not in cls["invariant"])
            if bad:
                errors.append(f"layer {li} {tag}: chain not loop-invariant "
                              f"(e.g. '{bad[0]}': {cls['reasons'].get(bad[0], '?')})")
                continue
            # The chain is closed under operands, so every source is INSIDE it: the
            # prefix tensor and the projection weight appear as get_attr nodes in-chain.
            prefix_deps = sorted(c for c in chain if c in prefix_attrs)
            if len(prefix_deps) != 1:
                errors.append(f"layer {li} {tag}: chain has {len(prefix_deps)} prefix "
                              f"sources (expected exactly 1)")
                continue
            pa_name = prefix_deps[0]
            if prefix_attrs[pa_name] != (li, tag):
                errors.append(f"layer {li} {tag}: chain consumes prefix "
                              f"{prefix_attrs[pa_name]} (expected ({li}, '{tag}'))")
                continue
            # dependency check: no chain node may depend on OTHER request data
            rd = cls["request_dep_invariants"]
            stray = sorted(c for c in chain if c in rd and rd[c] != {pa_name})
            if stray:
                errors.append(f"layer {li} {tag}: chain also depends on other "
                              f"request data via '{stray[0]}'")
                continue
            info["chains"][(li, tag)] = {"view": V.name, "chain": chain,
                                         "prefix_attr": pa_name}
    if not info["chains"]:
        if info["no_hoist"]:
            # promotion-only arm: legality = prefix constants found, no chain hoisting
            return True, (f"promotion-only mode: {len(prefix_attrs)} prefix constants "
                          f"promoted to explicit inputs; chain hoisting disabled"), info
        return False, ("no hoist chain passed dependency validation: "
                       + "; ".join(errors[:4])), info
    info["errors"] = errors
    return True, (f"{len(info['chains'])} hoist chains validated by dependency analysis"
                  + (f"; {len(errors)} seeds rejected" if errors else "")), info


# --------------------------------------------------------------------------- the pass
class PerRequestLicmPass(GraphPass):
    name = "per_request_licm"
    benefit_class = "unknown"   # measured by the Task 1.5 experiment
    description = ("Per-request LICM: promote per-request prefix constants to explicit "
                   "graph inputs and hoist dependency-validated cross-layer k/v "
                   "projection chains into a once-per-request preheader. The compiled "
                   "loop graph holds no request-dependent constants; the same graph "
                   "serves new observations of the same shape.")

    def is_legal(self, gm, ctx):
        if "licm" in ctx:
            return (False, "per_request_licm already applied")
        ok, reason, _ = _analyze(gm, ctx)
        return (ok, reason)

    def apply(self, gm, ctx):
        ok, reason, info = _analyze(gm, ctx)
        if not ok:
            raise ValueError(f"per_request_licm illegal: {reason}")
        chains = info["chains"]
        prefix_attrs = info["prefix_attrs"]       # attr node name -> (li, tag)

        prefix_order = sorted(set(prefix_attrs.values()), key=lambda x: (x[0], x[1]))
        hoist_order = sorted(chains.keys(), key=lambda x: (x[0], x[1]))
        by_name = {n.name: n for n in gm.graph.nodes}
        attr_map = _collect_attr_tensors(gm)

        # ---- preheader GraphModules (one per hoisted chain) --------------------
        pre_gms = {}
        for key in hoist_order:
            meta = chains[key]
            all_nodes = set(meta["chain"]) | {meta["view"]}
            chain_nodes = [by_name[c] for c in all_nodes]
            chain_nodes.sort(key=lambda n: list(gm.graph.nodes).index(n))
            root = torch.nn.Module()
            pg = fx.Graph()
            pmap = {by_name[meta["prefix_attr"]]: pg.placeholder("prefix")}
            for n in chain_nodes:                    # weights -> shared buffers
                if n.op == "get_attr":
                    wname = f"_w_{n.name.replace('.', '_')}"
                    wt = _resolve(gm, attr_map, n.target)
                    root.register_buffer(wname, wt.detach(), persistent=False)
                    pmap[n] = pg.create_node("get_attr", wname)
            for n in chain_nodes:
                if n.op == "get_attr":
                    continue
                args, kwargs = _map_args(lambda a: pmap[a], n.args, n.kwargs)
                pmap[n] = pg.create_node(n.op, n.target, args, kwargs)
            pg.output(pmap[by_name[meta["view"]]])
            pre_gm = fx.GraphModule(root, pg, f"Preheader_{key[0]}_{key[1]}")
            pre_gm.recompile()
            pre_gms[key] = pre_gm

        # ---- rebuild the loop-body graph ---------------------------------------
        hoisted_out = {by_name[c["view"]]: key for key, c in chains.items()}
        hoist_chain_names = set()
        for c in chains.values():
            hoist_chain_names |= set(c["chain"]) | {c["view"]}
        h_nodes = {key: None for key in hoist_order}
        promoted = {}

        ng = fx.Graph()
        pmap2 = {}
        for n in gm.graph.nodes:                     # 1) original placeholders
            if n.op == "placeholder":
                pmap2[n] = ng.placeholder(n.name)
        for aname, key in sorted(prefix_attrs.items(),
                                 key=lambda kv: prefix_order.index(kv[1])):
            promoted[by_name[aname]] = ng.placeholder(f"pfx_{key[0]}_{key[1]}")
        for key in hoist_order:                      # 3) hoisted outputs
            h_nodes[key] = ng.placeholder(f"h_{key[0]}_{key[1]}")

        def sub(a):
            if a in hoisted_out:
                return h_nodes[hoisted_out[a]]
            if a in promoted:
                return promoted[a]
            return pmap2[a]

        for n in gm.graph.nodes:
            if n.op == "output":
                args, kwargs = _map_args(sub, n.args, n.kwargs)
                ng.output(*args, **kwargs)
                continue
            if n.op == "placeholder":
                continue
            if n.op == "get_attr":
                if n.name in prefix_attrs:
                    continue                         # now an explicit input
                # all other get_attrs (weights) are cloned, INCLUDING chain weights:
                # they may still be used by non-chain nodes; DCE cleans up otherwise
                pmap2[n] = ng.create_node(n.op, n.target, n.args, n.kwargs)
                continue
            if n.name in hoist_chain_names:
                continue                             # hoisted out of the loop body
            args, kwargs = _map_args(sub, n.args, n.kwargs)
            pmap2[n] = ng.create_node(n.op, n.target, args, kwargs)

        ng.eliminate_dead_code()
        new_gm = fx.GraphModule(gm, ng, "LicmDenoiseStep")
        new_gm.recompile()

        ctx["licm"] = {
            "prefix_order": prefix_order,            # [(li, tag)] fed from live cache
            "hoist_order": hoist_order,              # [(li, tag)] fed from pre_gms
            "pre_gms": pre_gms,
            "loop_vars": info["loop_vars"],
            "chains": {f"{li}_{tag}": {"view": c["view"],
                                       "chain_nodes": len(c["chain"]),
                                       "prefix_attr": c["prefix_attr"]}
                       for (li, tag), c in chains.items()},
            "rejected_seeds": info.get("errors", []),
        }
        rep = TransformReport(
            name=self.name, legal=True, legality_reason=reason,
            nodes_before=len(list(gm.graph.nodes)), nodes_after=len(list(new_gm.graph.nodes)),
            subgraphs_replaced=len(chains),
            cache_mem_delta_bytes=0,   # preheader weights are SHARED tensors, zero copy
            benefit_class=self.benefit_class,
            benefit_evidence=(f"{len(hoist_order)} projection GEMMs hoisted to a "
                              f"once-per-request preheader; {len(prefix_order)} prefix "
                              f"constants promoted to explicit inputs; measured in the "
                              f"Task 1.5 experiment"))
        return new_gm, rep