"""Request-scoped masked-prefix compaction for iterative SmolVLA.

A VLA action chunk revisits the SAME multimodal prefix at every solver step.
Remove only keys that the original prefix padding mask makes invisible; keep
a fixed-size bucket for export/CUDA graph reuse. Never drop valid tokens or
reuse a prefix across requests. This prototype requires FlowSpec StaticCache
and per-unit IR execution; it does not change the prefill or solver.
"""
import torch
from ai_compiler.passes.static_cache import StaticCache


def compact_prefix(mask, cache, bucket):
    """Return packed mask/cache; return None when the specialization is unsafe.

    Keys already contain RoPE where required. Their order is preserved; suffix
    position IDs depend on sum(mask), which is unchanged. Masked slots retained
    for bucket alignment are still masked. Batch rows may have different masks.
    """
    if not isinstance(cache, StaticCache) or mask.ndim != 2 or mask.dtype != torch.bool:
        return None
    b, n = mask.shape
    if not 0 < bucket < n:
        return None
    counts = mask.sum(dim=1)
    # One explicit host guard per request, INCLUDED in end-to-end timing.
    lo, hi = torch.aminmax(counts)
    if int(lo.item()) == 0 or int(hi.item()) > bucket:
        return None
    ids = torch.arange(n, device=mask.device).expand(b, n)
    # Unique priorities: valid positions first, then padding, original order.
    indices = (ids + (~mask).to(ids.dtype) * n).argsort(dim=1)[:, :bucket]
    packed_mask = mask.gather(1, indices)
    packed = StaticCache(len(cache.layers))
    for src, dst in zip(cache.layers, packed.layers):
        k, v = src.keys, src.values
        if k is None and v is None:
            continue
        if k is None or v is None or k.ndim != 4 or v.ndim != 4:
            return None
        if k.shape[0] != b or v.shape[0] != b or k.shape[2] != n or v.shape[2] != n:
            return None
        if b == 1:
            dst._prefix_k = k.index_select(2, indices[0])
            dst._prefix_v = v.index_select(2, indices[0])
        else:
            dst._prefix_k = k.gather(2, indices[:, None, :, None].expand(b, k.shape[1], bucket, k.shape[3]))
            dst._prefix_v = v.gather(2, indices[:, None, :, None].expand(b, v.shape[1], bucket, v.shape[3]))
    return packed_mask, packed


def install_request_compaction(policy, bucket):
    """Install BEFORE execute_plan so FX captures packed shapes, not old shapes.

    Wrap each predict call rather than patching prefill: prefix computation and
    absolute position IDs are unchanged. The existing execute_plan sees a
    compact cache during its capture hook, then uses it as explicit IR inputs.
    Unsupported requests route to the original denoise implementation.
    Return cleanup and audit counters. Sequential inference only.
    """
    model = policy.model
    predict = policy.predict_action_chunk
    raw_step = model.denoise_step
    counters = {"bucket": bucket, "packed_requests": 0, "fallback_requests": 0,
                "original_lengths": {}, "removed_slots": 0}
    state = {"installing": True}

    def request(*args, **kwargs):
        current_step = model.denoise_step
        local = {"source": None, "packed": None}

        def step(prefix_pad_masks, past_key_values, x_t, timestep):
            if local["source"] is not past_key_values:
                local["source"] = past_key_values
                local["packed"] = compact_prefix(prefix_pad_masks, past_key_values, bucket)
                n = prefix_pad_masks.shape[1]
                if local["packed"] is None:
                    counters["fallback_requests"] += 1
                    if state["installing"]:
                        raise RuntimeError("Cannot capture packed graph: invalid calibration prefix")
                else:
                    counters["packed_requests"] += 1
                    counters["removed_slots"] += n - bucket
                    hist = counters["original_lengths"]
                    hist[n] = hist.get(n, 0) + 1
            if local["packed"] is None:
                return raw_step(prefix_pad_masks, past_key_values, x_t, timestep)
            pm, pc = local["packed"]
            return current_step(pm, pc, x_t, timestep)

        model.denoise_step = step
        try:
            return predict(*args, **kwargs)
        finally:
            model.denoise_step = current_step

    policy.predict_action_chunk = request

    def ready():
        state["installing"] = False

    def cleanup():
        policy.predict_action_chunk = predict

    return ready, cleanup, counters


def self_test():
    torch.manual_seed(42)
    b, h, n, d = 2, 3, 12, 8
    mask = torch.tensor([[1,0,1,0,1,0,0,1,0,0,0,0],
                         [0,1,1,0,0,1,1,0,1,0,0,0]], dtype=torch.bool)
    cache = StaticCache(2)
    for i in range(2):
        cache.update(torch.randn(b,h,n,d), torch.randn(b,h,n,d), i)
    pm, pc = compact_prefix(mask, cache, 8)
    torch.testing.assert_close(pm.sum(1), mask.sum(1))
    assert cache.layers[0].keys.shape[2] == n
    q = torch.randn(b,h,5,d)
    for src, dst in zip(cache.layers, pc.layers):
        sk, sv = torch.randn(b,h,5,d), torch.randn(b,h,5,d)
        # Test both cross-attention and mixed prefix+suffix self-attention.
        for include_suffix in (False, True):
            def attention(k,v,m):
                if include_suffix:
                    k,v = torch.cat((k,sk),2),torch.cat((v,sv),2)
                    m = torch.cat((m,torch.ones(b,5,dtype=torch.bool)),1)
                s = (q @ k.transpose(-1,-2)) / d**0.5
                return s.masked_fill(~m[:,None,None,:],float("-inf")).softmax(-1) @ v
            torch.testing.assert_close(attention(src.keys,src.values,mask),
                                       attention(dst.keys,dst.values,pm),atol=1e-6,rtol=1e-5)
    assert compact_prefix(mask,cache,4) is None
    assert compact_prefix(torch.zeros_like(mask),cache,8) is None
    assert compact_prefix(mask,cache,n) is None
    print("prefix compaction CPU self-test PASS")


if __name__ == "__main__":
    self_test()
