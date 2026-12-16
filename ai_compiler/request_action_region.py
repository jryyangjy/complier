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

def install_request_action_region(model, hoist=True, consumer_layout=False, suffix_arena=False):
    ve=model.vlm_with_expert
    original_sample=model.sample_actions
    original_step=model.denoise_step
    original_suffix=model.embed_suffix
    original_cross=ve.forward_cross_attn_layer
    assert not consumer_layout or hoist
    assert not suffix_arena or consumer_layout
    from lerobot.policies.smolvla.smolvlm_with_expert import apply_rope
    assert model.config.use_cache and not model._rtc_enabled()
    assert "cross" in ve.attention_mode
    # FS-APE supplies its own static suffix. For causal horizon slicing,
    # capture the exact suffix at the *specialized* action length H; otherwise
    # the original Python-list -> CUDA tensor mask construction is illegal
    # inside the request-region CUDA graph.
    horizon_info=getattr(model,"_flowspec_executed_horizon",None)
    if getattr(model,"_flowspec_finite_step_action",None) is not None:
        restore_suffix=lambda: None
        static_suffix=model.embed_suffix
    elif horizon_info is not None:
        original_chunk=int(model.config.chunk_size)
        model.config.chunk_size=int(horizon_info["horizon"])
        try:
            _,restore_suffix=install_exact_action_graph(model)
        finally:
            model.config.chunk_size=original_chunk
        model.denoise_step=original_step
        static_suffix=model.embed_suffix
    else:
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
    stats={"hoist":hoist,"consumer_layout":consumer_layout,"suffix_arena":suffix_arena,"projections_per_request":len(targets),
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
        table={}
        arena={}
        arena_hits={}
        # Materialize the immutable prefix once in each self-attention arena.
        # Only the action-dependent suffix is overwritten each iteration.
        if suffix_arena:
            original_update=cache.update
            L=int(model.config.chunk_size)
            self_layers=[i for i,l in enumerate(layers) if l is not None
                         and (ve.self_attn_every_n_layers>0 and i%ve.self_attn_every_n_layers==0)]
            for i in self_layers:
                bufs=[]
                for p in (raw[2*i],raw[2*i+1]):
                    B,H,S,D=p.shape
                    buf=torch.empty((B,H,S+L,D),device=p.device,dtype=p.dtype)
                    buf[:,:,:S,:].copy_(p)
                    bufs.append((buf,S))
                arena[i]=bufs
            def update(k,v,layer_idx):
                if layer_idx not in arena:
                    return original_update(k,v,layer_idx)
                out=[]
                for x,(buf,S) in zip((k,v),arena[layer_idx]):
                    assert x.shape==buf[:,:,S:,:].shape and x.dtype==buf.dtype
                    buf[:,:,S:,:].copy_(x)
                    out.append(buf)
                arena_hits[layer_idx]=arena_hits.get(layer_idx,0)+1
                if verify:
                    for a,b in zip(out,original_update(k,v,layer_idx)):
                        torch.testing.assert_close(a,b,rtol=0,atol=0)
                        assert a.stride()==b.stride()
                return tuple(out)
            cache.update=update
        try:
            if consumer_layout:
                for i,tag,lin,orig in targets:
                    x=source(raw,i,tag,lin)
                    y=orig(x).view(*x.shape[:-1],-1,layers[i].self_attn.head_dim)
                    B,S,Hkv,D=y.shape
                    H=ve.num_attention_heads
                    assert Hkv==ve.num_key_value_heads and H%Hkv==0
                    y=y[:,:,:,None,:].expand(B,S,Hkv,H//Hkv,D).reshape(B,S,H,D)
                    table[i,tag]=y.to(torch.float32).transpose(1,2).transpose(2,3) if tag=="k" else y.permute(0,2,1,3)
                def cross(model_layers,inputs_embeds,layer_idx,position_ids,attention_mask,batch_size,head_dim,use_cache=True,past_key_values=None):
                    if (layer_idx,"k") not in table or inputs_embeds[0] is not None or past_key_values is not cache or not use_cache:
                        return original_cross(model_layers,inputs_embeds,layer_idx,position_ids,attention_mask,batch_size,head_dim,use_cache,past_key_values)
                    l=model_layers[1][layer_idx]
                    h=l.input_layernorm(inputs_embeds[1])
                    shape=(*h.shape[:-1],-1,l.self_attn.head_dim)
                    h=h.to(l.self_attn.q_proj.weight.dtype)
                    q=l.self_attn.q_proj(h).view(shape)
                    pos=position_ids-torch.min(position_ids,dim=1,keepdim=True).values
                    q=apply_rope(q,pos).to(torch.float32).transpose(1,2)
                    k,v=table[layer_idx,"k"],table[layer_idx,"v"]
                    mask=attention_mask[:,-inputs_embeds[1].shape[1]:,:k.shape[-1]:]
                    w=torch.matmul(q,k)
                    w*=head_dim**-0.5
                    w=w.to(torch.float32)
                    probs=torch.nn.functional.softmax(torch.where(mask[:,None,:,:],w,torch.finfo(w.dtype).min),dim=-1).to(v.dtype)
                    out=torch.matmul(probs,v).permute(0,2,1,3).reshape(batch_size,-1,ve.num_attention_heads*head_dim)
                    hits[layer_idx]=hits.get(layer_idx,0)+1
                    if verify:
                        expected,_=original_cross(model_layers,inputs_embeds,layer_idx,position_ids,attention_mask,batch_size,head_dim,use_cache,past_key_values)
                        torch.testing.assert_close(out,expected[0],rtol=0,atol=0)
                    return [out],past_key_values
                ve.forward_cross_attn_layer=cross
            elif hoist:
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
            begin_fsape=getattr(model,"_flowspec_begin_action_request",None)
            end_fsape=getattr(model,"_flowspec_end_action_request",None)
            use_fsape=begin_fsape is not None and not verify
            if use_fsape:
                begin_fsape()
            try:
                out=ms.euler_integrate(lambda x,t:original_step(pad,cache,x,t),noise,steps)
            finally:
                if use_fsape:
                    end_fsape()
            if suffix_arena:
                assert set(arena_hits)==set(arena) and all(n==steps for n in arena_hits.values()),arena_hits
            if consumer_layout:
                assert set(hits)=={i for i,_,_,_ in targets} and all(n==steps for n in hits.values()),hits
            elif hoist:
                assert all(n==steps for n in hits.values()),hits
            return out
        finally:
            ve.forward_cross_attn_layer=original_cross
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
        stats["eliminated_consumer_layout_calls"]=(steps-1)*len(targets) if consumer_layout else 0
        self_indices=[i for i,l in enumerate(layers) if l is not None and ve.self_attn_every_n_layers>0 and i%ve.self_attn_every_n_layers==0]
        stats["eliminated_self_prefix_copy_bytes"]=(steps-1)*sum(raw[2*i+j].numel()*raw[2*i+j].element_size() for i in self_indices for j in (0,1)) if suffix_arena else 0
        return graph(pad,noise,*raw)
    if horizon_info is not None:
        region_sample=sample
        horizon=int(horizon_info["horizon"])
        full_chunk=int(horizon_info["full_chunk"])
        def sample(images,img_masks,lang_tokens,lang_masks,state,noise=None,**kw):
            previous=int(model.config.chunk_size)
            model.config.chunk_size=horizon
            if noise is not None:
                if noise.ndim!=3 or noise.shape[1] not in (full_chunk,horizon):
                    raise ValueError(f"unexpected action noise shape {tuple(noise.shape)}")
                noise=noise[:,:horizon,:]
            try:
                return region_sample(images,img_masks,lang_tokens,lang_masks,state,noise=noise,**kw)
            finally:
                model.config.chunk_size=previous
    model.sample_actions=sample
    def cleanup():
        model.sample_actions=original_sample
        restore_suffix()
    return stats,cleanup
