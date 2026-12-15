"""Batch request-invariant VLA cross-attention projections across solver layers.

The existing LICM emits one small preheader graph per projected prefix tensor.
For VLA a request fixes every such input for all ten action-solver steps.
Pack all compatible, dependency-proven affine preheaders into one batched
GEMM per shape/dtype, with stacked weights frozen at compile time.
"""
from collections import defaultdict
import torch
import torch.fx as fx
from torch.fx.node import map_arg


class Recorder(fx.Interpreter):
    def __init__(self, gm):
        super().__init__(gm)
        self.values={}
    def run_node(self,n):
        v=super().run_node(n)
        self.values[n]=v
        return v


def _clone_node(graph, n, env, prefix):
    if n.op=="get_attr":
        return graph.get_attr(prefix+"."+str(n.target))
    return graph.node_copy(n,lambda x:env[x])


def build_grouped_preheader(licm, sample_prefixes):
    """Transform only pure one-linear preheaders already validated by LICM.
    Return a GraphModule with identical ordered outputs and a structural report.
    """
    keys=list(licm["hoist_order"])
    if not keys:
        raise ValueError("no LICM preheaders")
    root=torch.nn.Module()
    graph=fx.Graph()
    maps=[]; specs=[]; groups=defaultdict(list); refs=[]
    # All placeholders first.
    for i,key in enumerate(keys):
        pg=licm["pre_gms"][key]
        root.add_module(f"chain_{i}",pg)
        phs=[n for n in pg.graph.nodes if n.op=="placeholder"]
        assert len(phs)==1
        maps.append({phs[0]:graph.placeholder(f"prefix_{i}")})
    for i,key in enumerate(keys):
        pg=licm["pre_gms"][key]
        nodes=list(pg.graph.nodes)
        linear=[n for n in nodes if n.op=="call_function" and n.target==torch.ops.aten.linear.default]
        assert len(linear)==1, (key,"unsupported preheader")
        ln=linear[0]
        assert len(ln.args) in (2,3) and not ln.kwargs
        rec=Recorder(pg)
        ref=rec.run(sample_prefixes[i]); refs.append(ref)
        act=rec.values[ln.args[0]]
        weight_node=ln.args[1]
        assert weight_node.op=="get_attr"
        weight=rec.values[weight_node]
        bias=ln.args[2] if len(ln.args)==3 else None
        if isinstance(bias,fx.Node):
            assert bias.op=="get_attr"
            bias=rec.values[bias]
        assert act.ndim>=2 and weight.ndim==2 and act.shape[-1]==weight.shape[-1]
        assert act.dtype==weight.dtype and act.device==weight.device
        out=rec.values[ln]
        env=maps[i]
        # Clone input layout transformations, excluding the selected linear.
        for n in nodes:
            if n is ln: break
            if n.op=="placeholder": continue
            env[n]=_clone_node(graph,n,env,f"chain_{i}")
        k=weight.shape[1]; o=weight.shape[0]
        group=(tuple(act.shape),str(act.dtype),str(act.device),tuple(weight.shape),bias is not None)
        spec={"i":i,"nodes":nodes,"linear":ln,"act":env[ln.args[0]],"weight":weight,
              "bias":bias,"k":k,"o":o,"out_shape":tuple(out.shape)}
        specs.append(spec); groups[group].append(spec)
    for gid,group in enumerate(groups.values()):
        # Exact dependency analysis permits these independent projections to be
        # scheduled concurrently. BMM is a distinct lowering, so numerical
        # equivalence is checked, not assumed.
        w=torch.stack([s["weight"].detach().transpose(0,1) for s in group]).contiguous()
        root.register_buffer(f"weights_{gid}",w,persistent=False)
        wnode=graph.get_attr(f"weights_{gid}")
        xs=[graph.call_method("reshape",(s["act"],(-1,s["k"]))) for s in group]
        packed=graph.call_function(torch.stack,(xs,0))
        out=graph.call_function(torch.bmm,(packed,wnode))
        if group[0]["bias"] is not None:
            b=torch.stack([s["bias"].detach() for s in group])[:,None,:].contiguous()
            root.register_buffer(f"bias_{gid}",b,persistent=False)
            out=graph.call_function(torch.add,(out,graph.get_attr(f"bias_{gid}")))
        for j,s in enumerate(group):
            import operator
            item=graph.call_function(operator.getitem,(out,j))
            maps[s["i"]][s["linear"]]=graph.call_method("reshape",(item,s["out_shape"]))
    outputs=[]
    for s in specs:
        i=s["i"]; env=maps[i]; after=False
        for n in s["nodes"]:
            if n is s["linear"]:
                after=True
                continue
            if not after: continue
            if n.op=="output":
                outputs.append(map_arg(n.args[0],lambda x:env[x]))
            else:
                env[n]=_clone_node(graph,n,env,f"chain_{i}")
    graph.output(tuple(outputs))
    graph.eliminate_dead_code()
    graph.lint()
    gm=fx.GraphModule(root,graph,"BatchedVlaRequestPreheader")
    with torch.inference_mode():
        actual=gm(*sample_prefixes)
    errors=[]
    for a,b in zip(actual,refs):
        assert a.shape==b.shape and a.dtype==b.dtype and bool(torch.isfinite(a).all())
        errors.append(float((a.float()-b.float()).abs().max()))
    return gm,{"projections":len(keys),"batched_gemms":len(groups),
               "group_sizes":[len(g) for g in groups.values()],
               "projection_max_abs":errors}
