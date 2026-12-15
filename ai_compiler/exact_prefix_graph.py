"""Precision-preserving request-prefix CUDA graph lowering.

Capture the actual eager prefill kernels instead of Inductor's reassociated
arithmetic. Each request copies fresh observations into fixed-shape buffers,
replays the original operations, then materializes owned prefix KV tensors
for the solver. No stale cross-request cache. Experimental, fixed shapes.
"""
import torch
from torch.utils._pytree import tree_flatten, tree_unflatten
from .passes.static_cache import StaticCache


def owned(x):
    if torch.is_tensor(x):
        return x.clone()
    if isinstance(x, StaticCache):
        c=StaticCache(len(x.layers))
        for src,dst in zip(x.layers,c.layers):
            if src.keys is not None:
                dst._prefix_k=src.keys.clone()
                dst._prefix_v=src.values.clone()
        return c
    if isinstance(x,tuple):
        return tuple(owned(y) for y in x)
    if isinstance(x,list):
        return [owned(y) for y in x]
    if isinstance(x,dict):
        return {k:owned(v) for k,v in x.items()}
    if x is None or isinstance(x,(str,int,float,bool)):
        return x
    raise TypeError("unsupported captured output "+type(x).__name__)


class EagerGraph:
    def __init__(self,fn,materialize=owned):
        self.fn=fn
        self.materialize=materialize
        self.graph=None
        self.stats={"captures":0,"replays":0,"fallbacks":0}

    @staticmethod
    def signature(x):
        if torch.is_tensor(x):
            assert x.is_cuda
            return ("tensor",tuple(x.shape),tuple(x.stride()),x.dtype,x.device)
        if x is None or isinstance(x,(str,int,float,bool)):
            return ("value",type(x),x)
        raise TypeError("unsupported graph input "+type(x).__name__)

    def __call__(self,*args,**kwargs):
        flat,spec=tree_flatten((args,kwargs))
        signature=[self.signature(x) for x in flat]
        if self.graph is not None and (spec!=self.spec or signature!=self.sig):
            self.stats["fallbacks"]+=1
            return self.fn(*args,**kwargs)
        if self.graph is None:
            self.spec,self.sig=spec,signature
            self.buffers=[x.clone(memory_format=torch.preserve_format) if torch.is_tensor(x) else x for x in flat]
            a,k=tree_unflatten(self.buffers,spec)
            side=torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(3):
                    self.fn(*a,**k)
            torch.cuda.current_stream().wait_stream(side)
            torch.cuda.synchronize()
            g=torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                self.output=self.fn(*a,**k)
            self.graph=g
            self.stats["captures"]+=1
        for dst,src in zip(self.buffers,flat):
            if torch.is_tensor(src):
                dst.copy_(src)
        self.graph.replay()
        self.stats["replays"]+=1
        return self.materialize(self.output)


def install_exact_prefix(model,mode):
    assert mode in ("vlm","embed","both")
    original_vlm=model.vlm_with_expert.forward
    original_embed=model.embed_prefix
    stats={}
    if mode in ("vlm","both"):
        graph=EagerGraph(original_vlm)
        def router(*a,**kw):
            if kw.get("past_key_values") is not None:
                return original_vlm(*a,**kw)
            return graph(*a,**kw)
        model.vlm_with_expert.forward=router
        stats["vlm"]=graph.stats
    if mode in ("embed","both"):
        emb=EagerGraph(original_embed)
        model.embed_prefix=emb
        stats["embed"]=emb.stats
    def cleanup():
        model.vlm_with_expert.forward=original_vlm
        model.embed_prefix=original_embed
    return stats,cleanup


def install_fused_prefix_bridge(model, licm, grouped_gm, live_prefix_keys=None):
    """Fuse the perception producer and the expert's immutable KV adapter.

    The preheader is a real dependency-proven FX module. Capture it in the
    SAME request graph as the original VLM prefix computation, rather than
    dispatching a second graph or CPU-side set of GEMMs on entry to denoise.
    No cross-request reuse, no change to solver or model weights.
    """
    original = model.vlm_with_expert.forward
    order = tuple(licm["hoist_order"])
    def producer(*args, **kwargs):
        out = original(*args, **kwargs)
        cache = out[1]
        assert isinstance(cache, StaticCache)
        sources = tuple(cache.layers[i].keys if tag=="k" else cache.layers[i].values
                        for i,tag in order)
        projected = tuple(grouped_gm(*sources))
        return out, projected
    if live_prefix_keys is None:
        graph = EagerGraph(producer)
    else:
        live = set(live_prefix_keys)
        stats = {"raw_tensors_copied":0,"raw_bytes_copied":0,
                 "raw_tensors_elided":0,"raw_bytes_elided":0}
        def materialize(result):
            out, projected = result
            cache = out[1]
            fresh = StaticCache(len(cache.layers))
            copied = skipped = copied_bytes = skipped_bytes = 0
            for li,(src,dst) in enumerate(zip(cache.layers,fresh.layers)):
                for tag, attr in (("k","_prefix_k"),("v","_prefix_v")):
                    tensor = getattr(src,attr)
                    if tensor is None:
                        continue
                    size = tensor.numel()*tensor.element_size()
                    if (li,tag) in live:
                        setattr(dst,attr,tensor.clone())
                        copied += 1
                        copied_bytes += size
                    else:
                        skipped += 1
                        skipped_bytes += size
            stats.update(raw_tensors_copied=copied,raw_bytes_copied=copied_bytes,
                         raw_tensors_elided=skipped,raw_bytes_elided=skipped_bytes)
            return (owned(out[0]),fresh),owned(projected)
        graph = EagerGraph(producer,materialize=materialize)
        graph.stats["abi"] = stats
    def router(*args, **kwargs):
        if kwargs.get("past_key_values") is not None:
            return original(*args, **kwargs)
        out, projected = graph(*args, **kwargs)
        out[1]._flowspec_projected_prefix = projected
        return out
    model.vlm_with_expert.forward = router
    def cleanup():
        model.vlm_with_expert.forward = original
    return graph.stats, cleanup


def install_exact_action_graph(model):
    """Precision-preserving action region, with an explicit tensor cache ABI.

    Keep the deployed eager expert's operator order and dtype. Bind fresh
    per-request KV tensors, not Python cache identity, to the capture inputs.
    Every invocation computes the real action expert; no cached velocities.
    The returned output is owned before another replay can overwrite it.
    """
    original=model.denoise_step
    original_suffix=model.embed_suffix
    from lerobot.policies.smolvla.modeling_smolvla import create_sinusoidal_pos_embedding
    from torch.nn import functional as F
    checked=set()
    def static_suffix(noisy_actions,timestep):
        # Same arithmetic as deployed SmolVLA; only lower the all-ones
        # Python-list mask to a device-side fixed-shape constructor.
        action_emb=model.action_in_proj(noisy_actions)
        t=create_sinusoidal_pos_embedding(timestep,model.vlm_with_expert.expert_hidden_size,
            model.config.min_period,model.config.max_period,device=action_emb.device).type(dtype=action_emb.dtype)
        t=t[:,None,:].expand_as(action_emb)
        x=model.action_time_mlp_in(torch.cat([action_emb,t],dim=2))
        x=model.action_time_mlp_out(F.silu(x))
        # Preserve single-input cat, including output layout.
        x=torch.cat([x],dim=1)
        B,L=x.shape[:2]
        assert L==model.config.chunk_size
        pad=torch.cat([torch.ones(B,L,dtype=torch.bool,device=x.device)],dim=1)
        att=torch.ones(L,dtype=x.dtype,device=x.device)[None,:].expand(B,L)
        return x,pad,att
    model.embed_suffix=static_suffix
    def core(prefix_pad_masks,x_t,timestep,*raw):
        assert len(raw)%2==0
        cache=StaticCache(len(raw)//2)
        for i,layer in enumerate(cache.layers):
            layer._prefix_k=raw[2*i]
            layer._prefix_v=raw[2*i+1]
        return original(prefix_pad_masks,cache,x_t,timestep)
    graph=EagerGraph(core)
    def route(prefix_pad_masks,past_key_values,x_t,timestep):
        if not isinstance(past_key_values,StaticCache):
            return original(prefix_pad_masks,past_key_values,x_t,timestep)
        raw=tuple(t for layer in past_key_values.layers
                  for t in (layer.keys,layer.values))
        if any(t is None for t in raw):
            return original(prefix_pad_masks,past_key_values,x_t,timestep)
        key=(tuple(x_t.shape),x_t.dtype,x_t.device,tuple(timestep.shape),timestep.dtype)
        if key not in checked:
            for a,b in zip(static_suffix(x_t,timestep),original_suffix(x_t,timestep)):
                torch.testing.assert_close(a,b,rtol=0,atol=0)
            checked.add(key)
            graph.stats["suffix_shapes_verified"]=len(checked)
        return graph(prefix_pad_masks,x_t,timestep,*raw)
    model.denoise_step=route
    def cleanup():
        model.denoise_step=original
        model.embed_suffix=original_suffix
    return graph.stats,cleanup
