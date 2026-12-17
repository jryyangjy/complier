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
# Private-but-stable torch.fx internals: an exported module's forward is generated
# from graph._codegen.pytree_info, so growing the input signature requires rebuilding
# that codegen (the same rewrite torch's ExportedProgram performs internally).
from torch.fx.graph import _PyTreeCodeGen, _PyTreeInfo
from torch.utils._pytree import tree_flatten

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


def _find_prefix_attr_nodes(gm, prefix_k_by_layer, prefix_v_by_layer,
                            expert_cross_kv_by_layer=None):
    """get_attr node name -> (li, tag) for request-local prefix/cache tensors.

    Matched by (data_ptr, shape, dtype) first; falls back to a same-shape value probe
    (first-16 sample, then full equality) for exported clones."""
    attr_map = _collect_attr_tensors(gm)
    by_ptr = {}
    by_shape = {}
    for li, k in prefix_k_by_layer.items():
        by_ptr[(k.data_ptr(), tuple(k.shape), k.dtype)] = (li, "k")
        by_shape.setdefault(tuple(k.shape), []).append(
            (li, "k", k, k.detach().reshape(-1)[:16].cpu()))
    for li, v in prefix_v_by_layer.items():
        by_ptr[(v.data_ptr(), tuple(v.shape), v.dtype)] = (li, "v")
        by_shape.setdefault(tuple(v.shape), []).append(
            (li, "v", v, v.detach().reshape(-1)[:16].cpu()))
    # VLA cross-attention expert K/V are derived from the fixed VLM prefix
    # once per observation. They are request-local too: promote them exactly
    # like raw prefix K/V so the compiled denoise graph never captures one
    # observation's projected context as a constant.
    for li, pair in (expert_cross_kv_by_layer or {}).items():
        ek, ev = pair
        for tag, tensor in (("expert_k", ek), ("expert_v", ev)):
            by_ptr[(tensor.data_ptr(), tuple(tensor.shape), tensor.dtype)] = (li, tag)
            by_shape.setdefault(tuple(tensor.shape), []).append(
                (li, tag, tensor, tensor.detach().reshape(-1)[:16].cpu()))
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
        cands = by_shape.get(tuple(t.shape))
        if not cands:
            continue
        # ONE device sync per get_attr (CPU probe sample); full equality only for
        # candidates whose 16-element sample matches. No "already found" skip: the
        # SAME prefix tensor may appear as several get_attr clones and EVERY clone
        # must be promoted; value equality is the sole arbiter.
        probe = t.detach().reshape(-1)[:16].cpu()
        for li, tag, ref, ref_probe in cands:
            if probe.shape == ref_probe.shape and torch.equal(probe, ref_probe) \
                    and torch.equal(t.detach(), ref.detach()):
                found[n.name] = (li, tag)
                break
    return found


def _chain_seed(gm, weight_path_suffix):
    """Model-specific HINT: weight get_attr -> single linear user -> single view user.

    `weight_path_suffix` is the STABLE TAIL of the weight's attribute path
    (e.g. "vlm_with_expert.lm_expert.layers.1.self_attn.k_proj.weight"), matched by
    endswith rather than exact equality: the root module attr differs between the
    synthetic test (_model) and the real torch.export capture (_m), and ModuleList
    layers serialise as a dotted integer index, so an exact full-path match is too
    brittle. The dependency validation in _analyze (loop-invariance, purity, exactly
    one prefix source bound to the expected (layer, k/v)) is the real arbiter, so a
    loose seed that happens to collide is rejected there, never silently hoisted."""
    wnode = next((n for n in gm.graph.nodes
                  if n.op == "get_attr" and str(n.target).endswith(weight_path_suffix)),
                 None)
    if wnode is None:
        return None, "weight get_attr not found"
    linears = [u for u in wnode.users if "linear" in str(u.target)]
    if len(linears) != 1:
        return None, (f"expected 1 linear user of ...{weight_path_suffix.rsplit('.', 2)[-2:]}, "
                      f"got {len(linears)}")
    views = [u for u in linears[0].users
             if "view" in str(u.target) or "reshape" in str(u.target)]
    if len(views) != 1:
        return None, (f"expected 1 view user of ...{weight_path_suffix.rsplit('.', 2)[-2:]} "
                      f"linear, got {len(views)}")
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
    prefix_attrs = _find_prefix_attr_nodes(
        gm, pk, pv, ctx.get("expert_cross_kv_by_layer"))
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
            # stable path tail (no root attr): the export root is _m, the synthetic
            # test root is _model — _chain_seed matches by endswith on this suffix.
            wsuffix = (f"vlm_with_expert.lm_expert.layers.{li}"
                       f".self_attn.{tag}_proj.weight")
            V, err = _chain_seed(gm, wsuffix)
            if V is None:
                errors.append(f"layer {li} {tag}: {err}")
                continue
            # Solver-specific maximal prefix transport chain. K/V projection
            # values remain fixed throughout all action updates. Extend ONLY
            # through single-consumer, deterministic layout/cast operations
            # (including GQA expansion); never move attention arithmetic or
            # loop-dependent operands. The entire candidate closure is checked
            # below by the same dependency proof as the original seed.
            if ctx.get("licm_extend_transport", False):
                allowed = {"view", "_unsafe_view", "reshape", "permute",
                           "transpose", "expand", "repeat", "repeat_interleave",
                           "unsqueeze", "squeeze", "clone", "contiguous",
                           "_to_copy", "alias", "flatten"}
                while len(V.users) == 1:
                    u = next(iter(V.users))
                    target = str(u.target).split(".")
                    op = target[-2] if len(target) >= 3 else str(u.target)
                    if (u.op != "call_function" or op not in allowed
                            or u.name not in cls["invariant"]
                            or cls["request_dep_invariants"].get(u.name)
                               != cls["request_dep_invariants"].get(V.name)):
                        break
                    closure = transitive_deps(gm, [u.name])
                    if not closure <= cls["invariant"]:
                        break
                    V = u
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
        relocated_checks = []
        for key in hoist_order:
            meta = chains[key]
            all_nodes = set(meta["chain"]) | {meta["view"]}
            chain_nodes = [by_name[c] for c in all_nodes]
            chain_nodes.sort(key=lambda n: list(gm.graph.nodes).index(n))
            root = torch.nn.Module()
            pg = fx.Graph()
            prefix_node = by_name[meta["prefix_attr"]]
            pmap = {prefix_node: pg.placeholder("prefix")}
            for n in chain_nodes:                    # weights -> shared buffers
                if n.op == "get_attr":
                    # The prefix node is the preheader's per-request INPUT (already
                    # mapped to the placeholder above); baking it as a buffer here
                    # would freeze the capture-time prefix and resurrect the stale
                    # cache the pass exists to remove. Only weights are shared.
                    if n is prefix_node:
                        continue
                    wname = f"_w_{n.name.replace('.', '_')}"
                    wt = _resolve(gm, attr_map, n.target)
                    root.register_buffer(wname, wt.detach(), persistent=False)
                    pmap[n] = pg.create_node("get_attr", wname)
            for n in chain_nodes:
                if n.op == "get_attr":
                    continue
                args, kwargs = _map_args(lambda a: pmap[a], n.args, n.kwargs)
                pmap[n] = pg.create_node(n.op, n.target, args, kwargs)
            # Export retains effectful metadata guards even when all tensor
            # consumers of a raw KV have moved. Transfer only guards whose
            # operands are already in this pure request-local preheader;
            # preserve the exact operator and all dtype/device/layout args.
            if ctx.get("licm_prune_prefix_abi", False):
                for check in list(gm.graph.nodes):
                    if (check.op == "call_function"
                            and check.target == torch.ops.aten._assert_tensor_metadata.default
                            and not check.users and check.all_input_nodes
                            and all(n in pmap for n in check.all_input_nodes)
                            and check not in relocated_checks):
                        pg.node_copy(check, lambda n: pmap[n])
                        relocated_checks.append(check)
            pg.output(pmap[by_name[meta["view"]]])
            pre_gm = fx.GraphModule(root, pg, f"Preheader_{key[0]}_{key[1]}")
            pre_gm.recompile()
            pre_gms[key] = pre_gm

        # ---- mutate the loop-body graph IN PLACE --------------------------------
        # Deliberately in-place on the ORIGINAL exported module (not a rebuilt
        # fx.GraphModule(gm, new_graph)): rebuilding shares _constants/get_attr
        # plumbing in ways that make inductor's fake-tensor tracing fail with
        # "fake mode ... doesn't match mode from fake tensor input". Phase II
        # validated in-place mutation + recompile on exactly these modules.
        nb = len(list(gm.graph.nodes))
        ng = gm.graph
        # capture the ORIGINAL output spec before any edit: promotion/hoisting grows
        # the INPUT signature only, the output tree is unchanged. (Plain GraphModules
        # use the default CodeGen, which regenerates forward from placeholder names on
        # every recompile, so they need no codegen rebuild — see below.)
        _old_codegen = gm.graph._codegen
        old_out_spec = (_old_codegen.pytree_info.out_spec
                        if isinstance(_old_codegen, _PyTreeCodeGen) else None)

        # New placeholders MUST follow every original placeholder so the forward-arg
        # order is (original loop vars..., pfx_*, h_*) — matching the wiring in
        # compiler.execute_plan. Inserting "before the first body node" is wrong: a
        # leading get_attr node precedes the placeholders, which would put the new
        # inputs AHEAD of the originals and shift every positional binding.
        anchor = None
        for n in ng.nodes:
            if n.op == "placeholder":
                anchor = n
        new_ph_names = ([f"pfx_{li}_{tag}" for li, tag in prefix_order]
                        + [f"h_{li}_{tag}" for li, tag in hoist_order])
        created = {}
        for name in new_ph_names:
            if anchor is not None:
                with ng.inserting_after(anchor):
                    created[name] = ng.placeholder(name)
            else:
                created[name] = ng.placeholder(name)
            anchor = created[name]

        # one explicit input per unique (li, tag); EVERY get_attr clone of a given
        # prefix tensor is repointed at the SAME placeholder — promoting only the
        # first clone would leave the other stale constant alive through DCE.
        promoted = {by_name[a]: created[f"pfx_{li}_{tag}"]
                    for a, (li, tag) in prefix_attrs.items()}
        h_nodes = {key: created[f"h_{key[0]}_{key[1]}"] for key in hoist_order}

        for an, ph in promoted.items():              # prefix constants -> inputs
            an.replace_all_uses_with(ph)
        for key in hoist_order:                      # chain outputs -> inputs
            by_name[chains[key]["view"]].replace_all_uses_with(h_nodes[key])

        # The exported module carries an input-constraint pre-hook pinned to the
        # ORIGINAL input tree spec; it would reject the grown signature before
        # reaching the regenerated forward.
        for hname in list(gm._forward_pre_hooks):
            if getattr(gm._forward_pre_hooks[hname], "__name__", "") == \
                    "_check_input_constraints_pre_hook":
                del gm._forward_pre_hooks[hname]

        for check in relocated_checks:
            ng.erase_node(check)
        ng.eliminate_dead_code()                     # chains + prefix attrs die here
        # Cross-module ABI specialization: do not transport raw perception
        # KV tensors whose only consumers moved into the expert adapter.
        # FX DCE intentionally preserves unused placeholders, so remove them
        # explicitly and rebuild the positional interface before recompile.
        pruned_prefix_order = []
        if ctx.get("licm_prune_prefix_abi", False):
            for li, tag in prefix_order:
                ph = created[f"pfx_{li}_{tag}"]
                if not ph.users:
                    ng.erase_node(ph)
                    pruned_prefix_order.append((li, tag))
            prefix_order = [key for key in prefix_order
                            if key not in pruned_prefix_order]
            ng.lint()


        # For an EXPORTED module the forward is generated from the pinned
        # graph._codegen.pytree_info, which still holds the ORIGINAL in_spec and
        # arg-names — recompile() alone would never grow the signature
        # ("forward() takes N args but M were given"). Rebuild the codegen with the
        # new flat in_spec before recompiling (the same rewrite path torch's
        # ExportedProgram uses internally). recompile() then re-attaches
        # _in_spec/_out_spec from the NEW pytree_info, so the stale-spec delattr the
        # old code needed is no longer required. Plain GraphModules (default CodeGen)
        # regenerate forward from placeholder names directly and are left alone.
        if isinstance(gm.graph._codegen, _PyTreeCodeGen):
            ph_names = [n.name for n in ng.nodes if n.op == "placeholder"]
            new_in_spec = tree_flatten((tuple(range(len(ph_names))), {}))[1]
            gm.graph._codegen = _PyTreeCodeGen(_PyTreeInfo(ph_names, new_in_spec,
                                                            old_out_spec))
        gm.recompile()

        ctx["licm"] = {
            "prefix_order": prefix_order,            # [(li, tag)] fed from live cache
            "pruned_prefix_order": pruned_prefix_order,
            "relocated_metadata_checks": len(relocated_checks),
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
            nodes_before=nb, nodes_after=len(list(gm.graph.nodes)),
            subgraphs_replaced=len(chains),
            cache_mem_delta_bytes=0,   # preheader weights are SHARED tensors, zero copy
            benefit_class=self.benefit_class,
            benefit_evidence=(f"{len(hoist_order)} projection GEMMs hoisted to a "
                              f"once-per-request preheader; {len(prefix_order)} prefix "
                              f"constants promoted to explicit inputs; measured in the "
                              f"Task 1.5 experiment"))
        return gm, rep