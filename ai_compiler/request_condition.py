"""Extract request-dependent attention conditioning from the action FX graph.

Unlike a timestep/cache heuristic, this moves the actual pure mask/position
use-def subgraph outside the changing action computation. Fresh observations
always generate fresh conditioning. Conservative ATen whitelist: no mutation,
RNG, opaque operators or tensor-valued weights are moved.
"""
import operator
import torch
import torch.fx as fx
from torch.fx.graph import _PyTreeCodeGen, _PyTreeInfo
from torch.utils._pytree import tree_flatten

_ALLOWED = {
    "arange","ones","zeros","full","ones_like","zeros_like","full_like",
    "slice","select","unsqueeze","squeeze","expand","reshape","view",
    "_unsafe_view","transpose","permute","clone","contiguous","to","_to_copy",
    "cat","stack","cumsum","sum","min","max","amin","amax","add","sub",
    "mul","div","pow","sin","cos","eq","ne","lt","le","gt","ge",
    "logical_and","logical_or","logical_not","bitwise_and","bitwise_or",
    "bitwise_not","where","masked_fill","clamp","neg","floor","ceil",
}

def _pure(n):
    if n.op != "call_function":
        return False
    if n.target is operator.getitem:
        return True
    schema = getattr(n.target, "_schema", None)
    if schema is None or schema.is_mutable:
        return False
    return schema.name.split("::")[-1] in _ALLOWED

def lower_request_condition(gm):
    nodes = list(gm.graph.nodes)
    mask = next((n for n in nodes if n.op=="placeholder" and n.name=="prefix_pad_masks"),None)
    if mask is None:
        raise ValueError("missing explicit request mask")
    # Mark only deterministic, tensor-independent or mask-dependent nodes.
    safe={mask}
    depends={mask}
    for n in nodes:
        if not _pure(n) or not all(d in safe for d in n.all_input_nodes):
            continue
        safe.add(n)
        if any(d in depends for d in n.all_input_nodes):
            depends.add(n)
    # Move maximal mask-derived values that are read by the remaining graph.
    # Exclude edges to mutations, unknown calls and aliases that could escape.
    # A direct consumer's schema must certify read-only inputs; metadata
    # assertions are read-only despite retaining an observable check.
    def readable(u):
        if u.op=="output" or u.target is operator.getitem:
            return True
        schema=getattr(u.target,"_schema",None)
        return schema is not None and not schema.is_mutable
    boundaries=[n for n in nodes if n in depends and n is not mask and
                any(u not in safe for u in n.users) and
                all(readable(u) for u in n.users if u not in safe)]
    if not boundaries:
        return None, {"outputs":0,"removed_nodes":0}
    closure=set()
    def walk(n):
        if n in closure: return
        closure.add(n)
        for d in n.all_input_nodes: walk(d)
    for n in boundaries: walk(n)
    assert closure<=safe
    pg=fx.Graph()
    env={mask:pg.placeholder("prefix_pad_masks")}
    for n in nodes:
        if n in closure and n is not mask:
            env[n]=pg.node_copy(n,lambda x:env[x])
    pg.output(tuple(env[n] for n in boundaries))
    pg.lint()
    pre=fx.GraphModule(torch.nn.Module(),pg,"RequestConditionPreheader")
    old_codegen=gm.graph._codegen
    old_out=old_codegen.pytree_info.out_spec if isinstance(old_codegen,_PyTreeCodeGen) else None
    anchor=[n for n in nodes if n.op=="placeholder"][-1]
    before=len(nodes)
    for i,n in enumerate(boundaries):
        with gm.graph.inserting_after(anchor):
            p=gm.graph.placeholder("request_condition_"+str(i))
        anchor=p
        # Only replace external uses. Other selected outputs still use their
        # original dependencies in the preheader; DCE handles the old graph.
        for u in list(n.users):
            if u not in safe:
                u.replace_input_with(n,p)
    gm.graph.eliminate_dead_code()
    gm.graph.lint()
    for name in list(gm._forward_pre_hooks):
        if getattr(gm._forward_pre_hooks[name],"__name__","")=="_check_input_constraints_pre_hook":
            del gm._forward_pre_hooks[name]
    if isinstance(old_codegen,_PyTreeCodeGen):
        names=[n.name for n in gm.graph.nodes if n.op=="placeholder"]
        spec=tree_flatten((tuple(range(len(names))),{}))[1]
        gm.graph._codegen=_PyTreeCodeGen(_PyTreeInfo(names,spec,old_out))
    gm.recompile()
    return pre,{"outputs":len(boundaries),"preheader_nodes":len(closure),
                "removed_nodes":before+len(boundaries)-len(list(gm.graph.nodes)),
                "boundary_names":[n.name for n in boundaries]}
