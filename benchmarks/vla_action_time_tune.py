#!/usr/bin/env python
"""Tune the VLA shared-timestep action projection kernel on RTX 5090."""
from __future__ import annotations
import argparse, json, statistics, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
import torch.nn.functional as F
from ai_compiler.vla_triton import action_time_fused_from_weights


def bench(fn, inner=16, reps=7):
    for _ in range(5): fn()
    torch.cuda.synchronize()
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(inner): fn()
    for _ in range(3): g.replay()
    torch.cuda.synchronize()
    vals=[]
    st=torch.cuda.Event(enable_timing=True)
    en=torch.cuda.Event(enable_timing=True)
    for _ in range(reps):
        st.record(); g.replay(); en.record(); en.synchronize()
        vals.append(st.elapsed_time(en)/inner)
    return statistics.median(vals)


def run(batch, out_path):
    torch.manual_seed(20261217+batch)
    B=batch; C=50; H=720
    action=torch.randn(B,C,H,device="cuda",dtype=torch.bfloat16)
    time=torch.randn(B,H,device="cuda",dtype=torch.bfloat16)
    # SmolVLA checkpoint linear weights are small (not unit-variance random).
    # Match a typical pretrained BF16 projection scale to avoid rejecting
    # kernels on unrealistic saturation/rounding from synthetic O(1) weights.
    weight=(torch.randn(H,2*H,device="cuda",dtype=torch.bfloat16)*0.03)
    bias=(torch.randn(H,device="cuda",dtype=torch.bfloat16)*0.01)
    expanded=time[:,None,:].expand(B,C,H)
    ref=lambda:F.silu(F.linear(torch.cat([action,expanded],dim=-1),weight,bias))
    ref_out=ref()
    base=bench(ref)
    configs=[(bm,bn,bk,nw,ns)
             for bm in (16,32,64)
             for bn in (32,64,128)
             for bk in (32,64)
             for nw in (4,8)
             for ns in (2,3)]
    rows=[]
    rejected=[]
    for i,cfg in enumerate(configs,1):
        bm,bn,bk,nw,ns=cfg
        fn=lambda:action_time_fused_from_weights(
            action,time,weight,bias,block_m=bm,block_n=bn,block_k=bk,
            num_warps=nw,num_stages=ns)
        try:
            out=fn(); torch.cuda.synchronize()
            diff=(out.float()-ref_out.float()).abs()
            maxdiff=float(diff.max()); meandiff=float(diff.mean())
            if not torch.isfinite(out).all() or maxdiff>0.08 or meandiff>0.006:
                rejected.append({"config":list(cfg),"rejected":"numeric",
                                 "max_abs_diff":maxdiff,"mean_abs_diff":meandiff})
                continue
            ms=bench(fn)
            rows.append({"config":list(cfg),"ms":round(ms,6),
                         "speedup_vs_cat_linear_silu":round(base/ms,4),
                         "max_abs_diff":maxdiff,"mean_abs_diff":meandiff})
        except Exception as exc:
            rejected.append({"config":list(cfg),"error":f"{type(exc).__name__}: {str(exc)[:160]}"})
        if i%12==0:
            print(f"batch={B} tested={i}/{len(configs)}",flush=True)
    good=[r for r in rows if "ms" in r]
    good.sort(key=lambda x:x["ms"])
    report={"batch":B,"action_chunk":C,"hidden":H,
            "device":torch.cuda.get_device_name(0),
            "reference_ms":round(base,6),"best":good[0] if good else None,
            "top10":good[:10],"tested":len(configs),
            "rejected_count":len(rejected),"rejected_examples":rejected[:8]}
    Path(out_path).write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--batch",type=int,choices=[1,2],required=True)
    ap.add_argument("--out",default=None)
    a=ap.parse_args()
    run(a.batch,a.out or f"results/vla_action_time_tune_B{a.batch}.json")
