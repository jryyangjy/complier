"""FlowSpec Phase VI Task 1.2: REAL loop-invariant analysis over the exported FX graph.

Instead of matching hardcoded weight names, this walks the use-def graph and classifies
every node by what it transitively depends on:

  * LOOP-VAR      : placeholders named as loop-carried/dynamic inputs (x_t, timestep)
  * SIDE-EFFECT   : nodes with mutations or opaque targets (conservatively impure)
  * INVARIANT     : every transitive operand is a weight/constant and no side effects
                    -> safe to recompute outside the loop (LICM candidate)
  * PER-ITER      : anything else (depends on loop vars or side effects)

A node is invariant OVER THE LOOP, but a hoisted subgraph may still depend on
per-REQUEST data (prefix K/V, prefix_pad_masks). `classify` therefore also reports, for
each invariant node, which of its "request-source" constants (get_attr nodes flagged via
ctx['request_attrs']) it depends on — those are exactly the values the per-request LICM
pass must promote to explicit graph inputs (Task 1.3).

Pure-Python over fx nodes; torch only needed for the caller's tensors, not for the walk.
"""
from __future__ import annotations
from collections import deque

# Ops whose string target unconditionally mutates state or is opaque to the analysis.
_IMPURE_MARKERS = ("copy_", "append", "extend", "insert", "setitem", "pop",
                   "resize_", "zero_", "fill_", "scatter", "index_put", "masked_fill_",
                   "add_", "mul_", "sub_", "div_", "clamp_", "record_stream")


def _node_pure(n) -> bool:
    """Conservative purity test for one fx node."""
    if n.op in ("placeholder", "output", "get_attr"):
        # get_attr reads are pure (weights/constants); placeholders are classified
        # separately by name.
        return True
    if n.op == "call_method":
        t = str(n.target)
        return not any(m in t for m in _IMPURE_MARKERS)
    if n.op == "call_function":
        t = str(n.target)
        # in-place aten ops end with '_' (copy_, add_, ...); module mutation too
        leaf = t.rsplit(".", 1)[-1]
        if leaf.endswith("_") and not leaf.endswith("__"):
            return False
        if any(m in t for m in ("_foreach_copy", "copy_")):
            return False
        return True
    # call_module / higher-order ops: assume impure unless whitelisted
    return str(n.target) in ("operator.getitem", "operator.add", "operator.mul",
                             "len", "torch.sym_int", "torch.sym_float",
                             "torch.ops.aten.view.default", "torch.ops.aten.alias.default")


def classify(gm, loop_var_names, request_attr_names=()):
    """Return dict with per-node classification.

    Args:
      gm                : torch.fx.GraphModule (exported denoise step)
      loop_var_names    : set of placeholder node names that vary per loop iteration
                          (e.g. {"x_t", "timestep"} or the export-mangled equivalents)
      request_attr_names: optional set of get_attr node names whose value is
                          per-REQUEST data (prefix K/V baked at capture time). Used
                          to split INVARIANT into WEIGHT-ONLY vs REQUEST-DEPENDENT.

    Returns:
      {
        "purity":      {name: bool},
        "invariant":   set(names)   # loop-invariant AND pure (LICM candidates)
        "per_iter":    set(names)   # depends (transitively) on loop vars or impurity
        "request_dep_invariants": {inv_name: set(request_attr_names it depends on)},
        "loop_var_nodes": {name: node},
        "reasons":     {name: str}  # why per_iter, for the legality report
      }
    """
    loop_vars = set(loop_var_names)
    req_attrs = set(request_attr_names)
    purity, reasons = {}, {}
    # dependency edges: node -> operands (input nodes)
    deps = {n.name: [a.name for a in n.all_input_nodes] for n in gm.graph.nodes}

    # Phase 1: purity
    for n in gm.graph.nodes:
        if n.op == "placeholder" and n.name in loop_vars:
            purity[n.name] = False
            reasons[n.name] = "loop-carried input"
        else:
            purity[n.name] = _node_pure(n)
            if not purity[n.name]:
                reasons[n.name] = f"side-effecting/opaque op: {n.op} {n.target}"

    # Phase 2: backward fixpoint — a pure node is per-iter if any operand is per-iter
    # or impure (loop vars are impure by construction above).
    per_iter = set()
    changed = True
    while changed:
        changed = False
        for n in gm.graph.nodes:
            if n.name in per_iter or not purity[n.name]:
                continue
            for d in deps[n.name]:
                if d in per_iter or not purity.get(d, False):
                    per_iter.add(n.name)
                    reasons.setdefault(n.name, f"depends on impure/loop-var node '{d}'")
                    changed = True
                    break

    invariant = {n.name for n in gm.graph.nodes
                 if n.op != "placeholder" and purity[n.name] and n.name not in per_iter}

    # Phase 2.5: conservative aliasing guard. An invariant node feeding a side-effecting
    # node may have its inputs mutated for the next iteration (in-place writes into the
    # chain), which would change the hoisted value — so such nodes are NOT hoistable.
    for n in gm.graph.nodes:
        if purity[n.name]:
            continue
        for d in deps[n.name]:
            if d in invariant:
                invariant.discard(d)
                reasons.setdefault(
                    d, f"feeds side-effecting node '{n.name}' (aliasing risk)")

    # per_iter = everything not hoistable (includes impure nodes and loop-var roots)
    per_iter = {n.name for n in gm.graph.nodes if n.name not in invariant}
    for n in gm.graph.nodes:
        if n.name in per_iter and n.name not in reasons:
            reasons[n.name] = "not loop-invariant"

    # Phase 3: for invariants, which request-attrs do they (transitively) depend on?
    req_dep = {}
    if req_attrs:
        # backward reachability from each request attr over the invariant subgraph
        reach = {r: {r} for r in req_attrs}
        while True:
            grew = False
            for n in gm.graph.nodes:
                if n.name not in invariant:
                    continue
                for d in deps[n.name]:
                    for r in req_attrs:
                        if d in reach[r] and n.name not in reach[r]:
                            reach[r].add(n.name)
                            grew = True
            if not grew:
                break
        for name in invariant:
            hits = {r for r in req_attrs if name in reach[r]}
            if hits:
                req_dep[name] = hits

    return {"purity": purity, "invariant": invariant, "per_iter": per_iter,
            "request_dep_invariants": req_dep, "reasons": reasons,
            "loop_var_nodes": {n.name: n for n in gm.graph.nodes
                               if n.op == "placeholder" and n.name in loop_vars}}


def transitive_deps(gm, root_names):
    """All nodes reachable backwards from root_names (inclusive)."""
    deps = {n.name: [a.name for a in n.all_input_nodes] for n in gm.graph.nodes}
    by_name = {n.name: n for n in gm.graph.nodes}
    seen, queue = set(), deque(root_names)
    while queue:
        cur = queue.popleft()
        if cur in seen or cur not in by_name:
            continue
        seen.add(cur)
        queue.extend(deps.get(cur, []))
    return seen