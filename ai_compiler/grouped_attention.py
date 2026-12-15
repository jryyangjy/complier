"""Consumer-layout lowering for heterogeneous VLA attention.

The VLM produces a narrow Hkv-head representation. Rather than expand it
to H query heads on every action evaluation, move the grouping dimension
into the query rows: [B,Hkv,G,L,D] -> [B,Hkv,G*L,D]. The same per-query
softmax and value reduction are computed without replicating K or V.
This is standard grouped-query algebra, applied to the VLA consumer ABI;
no reduced precision, attention pruning, or fewer action evaluations.
"""
import torch
from torch.nn import functional as F

def make_grouped_attention(H,Hkv):
    assert H % Hkv == 0
    G = H//Hkv
    def grouped(mask,B,D,q,k,v):
        L,S=q.shape[1],k.shape[1]
        assert q.shape==(B,L,H,D)
        assert k.shape==(B,S,Hkv,D) and v.shape==k.shape
        qg=q.transpose(1,2).reshape(B,Hkv,G*L,D).float()
        kg=k.transpose(1,2).float()
        scores=torch.matmul(qg,kg.transpose(-1,-2)).reshape(B,H,L,S)
        scores=scores*(D**-.5)
        probs=F.softmax(torch.where(mask[:,None,:,:],scores,
                                   torch.finfo(scores.dtype).min),dim=-1)
        probs=probs.to(v.dtype).reshape(B,Hkv,G*L,S)
        out=torch.matmul(probs,v.transpose(1,2))
        return out.reshape(B,H,L,D).transpose(1,2).reshape(B,L,H*D)
    return grouped

def install_grouped_attention(model,scope):
    assert scope in ("expert","all")
    ve=model.vlm_with_expert
    orig=ve.get_attention_interface()
    H,Hkv=ve.num_attention_heads,ve.num_key_value_heads
    grouped=make_grouped_attention(H,Hkv)
    chunk=int(model.config.chunk_size)
    def route(mask,B,D,q,k,v):
        if scope=="all" or q.shape[1]==chunk:
            return grouped(mask,B,D,q,k,v)
        return orig(mask,B,D,q,k,v)
    ve.get_attention_interface=lambda:route
    return {"scope":scope,"query_heads":H,"kv_heads":Hkv,
            "avoided_kv_head_replication_factor":H//Hkv}

def self_test():
    torch.manual_seed(3)
    B,H,Hkv,D=1,8,2,64
    for L,S in [(50,177),(50,227),(177,177)]:
        for dtype in (torch.float32,torch.bfloat16):
            q=torch.randn(B,L,H,D,device="cuda",dtype=dtype)
            k=torch.randn(B,S,Hkv,D,device="cuda",dtype=dtype)
            v=torch.randn_like(k)
            mask=torch.rand(B,L,S,device="cuda")>.2
            kk=k.repeat_interleave(H//Hkv,dim=2)
            vv=v.repeat_interleave(H//Hkv,dim=2)
            a=q.transpose(1,2).float()@kk.transpose(1,2).float().transpose(-1,-2)
            a=a*(D**-.5)
            p=F.softmax(torch.where(mask[:,None],a,torch.finfo(a.dtype).min),dim=-1).to(dtype)
            ref=(p@vv.transpose(1,2)).transpose(1,2).reshape(B,L,H*D)
            out=make_grouped_attention(H,Hkv)(mask,B,D,q,k,v)
            torch.testing.assert_close(out,ref,atol=.015 if dtype==torch.bfloat16 else 2e-5,
                                       rtol=.015 if dtype==torch.bfloat16 else 2e-5)
    print("Grouped consumer attention algebra self-test PASS")

if __name__=="__main__":
    self_test()
