"""Request-scoped action-region specialization for heterogeneous SmolVLA.

Separate immutable perception K/V from the loop-carried action state.
Build a request-local consumer projection table using the original expert
linears, then capture the entire original Euler loop with explicit inputs.
Unlike a per-step graph, this binds raw context once per request. Unlike
Inductor LICM/batched GEMM, each hoisted projection uses the original
operator and shape, avoiding arithmetic reassociation.

This is a model-specific lowering: the deployed cross-attention consumer
must read only the matching cache layer for its K/V projections. Verify
every invocation's actual input against the proposed invariant expression
before replacing that projection, on two distinct recorded requests.
No cache survives a request; capture inputs are refreshed every invocation.
"""
import torch
from .exact_prefix_graph import EagerGraph, install_exact_action_graph
from .passes.static_cache import StaticCache
from lerobot.policies.smolvla import modeling_smolvla as ms

def install_request_action_region(model, hoist=True):
    ve=model.vlm_with_expert
    original_sample=model.sample_actions
    original_step=model.denoise_step
    original_suffix=model.embed_suffix
    assert model.config.use_cache and not model._rtc_enabled()
    assert "cross" in ve.attention_mode
    # Reuse the already verified capture-legal suffix construction, not the
    # per-step graph wrapper. Its original eager arithmetic is unchanged.
    _,restore_suffix=install_exact_action_graph(model)
    model.denoise_step=original_step
    static_suffix=model.embed_suffix
    layers=ve.get_model_layers([ve.get_vlm_model().text_model,ve.lm_expert])[1]
    targets=[]
    for i,l in enumerate(layers):
        if l is None or (ve.self_attn_every_n_layers>0 and i%ve.self_attn_every_n_layers==0):
            continue
        for tag in ("k","v"):
            lin=getattr(l.self_attn,tag+"_proj")
            targets.append((i,tag,lin,lin.forward))
    assert targets and len({id(x[2]) for x in targets})==len(targets)
    checked_requests=0
    verified_shapes=None
    stats={"hoist":hoist,"projections_per_request":len(targets),
           "expert_evaluations":int(model.config.num_steps),"verified_requests":0}
    steps=int(model.config.num_steps)
    def make_cache(raw):
        c=StaticCache(len(raw)//2)
        for i,l in enumerate(c.layers):
            l._prefix_k=raw[2*i]
            l._prefix_v=raw[2*i+1]
        return c
    def source(raw,i,tag,lin):
        r=raw[2*i+(tag=="v")].transpose(1,2)
        return r.to(dtype=lin.weight.dtype).reshape(*r.shape[:2],-1)
    def integrate(pad,noise,raw,verify=False):
        cache=make_cache(raw)
        replaced=[]
        hits={}
        try:
            if hoist:
                for i,tag,lin,orig in targets:
                    x=source(raw,i,tag,lin)
                    y=orig(x)
                    key=(i,tag)
                    hits[key]=0
                    def consume(actual,*args,_x=x,_y=y,_key=key,**kwargs):
                        assert not args and not kwargs
                        assert actual.shape==_x.shape and actual.dtype==_x.dtype
                        if verify:
                            torch.testing.assert_close(actual,_x,rtol=0,atol=0)
                        hits[_key]+=1
                        return _y
                    replaced.append((lin,orig))
                    lin.forward=consume
            out=ms.euler_integrate(lambda x,t:original_step(pad,cache,x,t),noise,steps)
            if hoist:
                assert all(n==steps for n in hits.values()),hits
            return out
        finally:
            for lin,orig in reversed(replaced):
                lin.forward=orig
    def core(pad,noise,*raw):
        return integrate(pad,noise,raw)
    graph=EagerGraph(core)
    stats["graph"]=graph.stats
    def sample(images,img_masks,lang_tokens,lang_masks,state,noise=None,**kw):
        nonlocal checked_requests,verified_shapes
        if (model.config.num_steps!=steps or model._rtc_enabled() or
                any(v is not None for v in kw.values()) or not model.config.use_cache):
            return original_sample(images,img_masks,lang_tokens,lang_masks,state,noise=noise,**kw)
        if noise is None:
            noise=model.sample_noise((state.shape[0],model.config.chunk_size,model.config.max_action_dim),state.device)
        else:
            noise=noise.to(device=state.device,dtype=torch.float32)
        emb,pad,att=model.embed_prefix(images,img_masks,lang_tokens,lang_masks,state=state)
        _,cache=ve.forward(attention_mask=ms.make_att_2d_masks(pad,att),
            position_ids=torch.cumsum(pad,dim=1)-1,past_key_values=None,
            inputs_embeds=[emb,None],use_cache=True)
        assert isinstance(cache,StaticCache)
        raw=tuple(t for l in cache.layers for t in (l.keys,l.values))
        assert all(t is not None for t in raw)
        signature=tuple(EagerGraph.signature(t) for t in (pad,noise,*raw))
        if verified_shapes is not None and signature!=verified_shapes:
            # Do not specialize an unverified shape.
            return ms.euler_integrate(lambda x,t:original_step(pad,cache,x,t),noise,steps)
        if checked_requests<2:
            # Original suffix arithmetic and actual K/V input equality;
            # compare complete original loop and lowered loop before replay.
            t=torch.ones(noise.shape[0],device=noise.device,dtype=torch.float32)
            for x,y in zip(static_suffix(noise,t),original_suffix(noise,t)):
                torch.testing.assert_close(x,y,rtol=0,atol=0)
            reference=ms.euler_integrate(lambda x,t:original_step(pad,cache,x,t),noise,steps)
            lowered=integrate(pad,noise,raw,verify=True)
            torch.testing.assert_close(lowered,reference,rtol=0,atol=0)
            verified_shapes=signature
            checked_requests+=1
            stats["verified_requests"]=checked_requests
        stats["raw_context_bytes"]=sum(x.numel()*x.element_size() for x in raw)
        stats["raw_context_bytes_per_step_baseline"]=stats["raw_context_bytes"]*steps
        stats["eliminated_projection_calls"]=(steps-1)*len(targets) if hoist else 0
        return graph(pad,noise,*raw)
    model.sample_actions=sample
    def cleanup():
        model.sample_actions=original_sample
        restore_suffix()
    return stats,cleanup
