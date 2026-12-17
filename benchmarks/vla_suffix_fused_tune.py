#!/usr/bin/env python
"""Tune the VLA shared-timestep action-suffix fusion at real SmolVLA shapes."""
from __future__ import annotations
import argparse, json, statistics, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/"benchmarks"))
import torch
import torch.nn.functional as F
from ai_compiler.vla_passes import compose_action_projections
from ai_compiler.vla_triton import action_projection_collapse_fused_triton
from p2_multilevel import load_policy
from run_smolvla import build_batch


def configs():
    return [(bm,bn,32,bkt,nw,ns)
            for bm in (16,32,64)
            for bn in (64,128)
            for bkt in (64,128)
            for nw in (4,8)
            for ns in (2,3)]


def graph_bench(fn, inner=32, reps=7):
    for _ in range(4): fn()
    torch.cuda.synchronize()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(inner):
            fn()
    for _ in range(2): graph.replay()
    torch.cuda.synchronize()
    samples=[]
    start=torch.cuda.Event(enable_timing=True)
    end=torch.cuda.Event(enable_timing=True)
    for _ in range(reps):
        start.record(); graph.replay(); end.record(); end.synchronize()
        samples.append(start.elapsed_time(end)/inner)
    return statistics.median(samples)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--batch",type=int,choices=[1,2],required=True)
    ap.add_argument("--out",default=None)
    args=ap.parse_args()
    assert torch.cuda.is_available()
    torch.manual_seed(20261217)
    torch.cuda.manual_seed_all(20261217)
    policy=load_policy()
    generator=torch.Generator().manual_seed(20261217)
    _,noise=build_batch(policy,"cuda",generator,B=args.batch)
    model=policy.model
    action_proj=model.action_in_proj
    time_proj=model.action_time_mlp_in
    hidden=int(model.vlm_with_expert.expert_hidden_size)
    sinusoidal=model.embed_suffix.__func__.__globals__["create_sinusoidal_pos_embedding"]
    timestep=torch.full((args.batch,),0.5,device="cuda",dtype=torch.float32)
    time_emb=sinusoidal(
        timestep,hidden,model.config.min_period,model.config.max_period,
        device=noise.device).to(dtype=noise.dtype)
    with torch.no_grad():
        w_eff,b_eff,w_time=compose_action_projections(action_proj,time_proj)
        w_eff=w_eff.to(dtype=action_proj.weight.dtype).contiguous()
        b_eff=b_eff.to(dtype=action_proj.weight.dtype).contiguous()
        w_time=w_time.to(dtype=action_proj.weight.dtype).contiguous()

    def reference():
        action=F.linear(noise,action_proj.weight,action_proj.bias)
        t=time_emb[:,None,:].expand_as(action)
        z=F.linear(torch.cat((action,t),dim=-1),time_proj.weight,time_proj.bias)
        return F.silu(z)

    ref=reference()
    base_ms=graph_bench(reference)
    rows=[]
    for cfg in configs():
        bm,bn,bka,bkt,nw,ns=cfg
        def candidate():
            return action_projection_collapse_fused_triton(
                noise,time_emb,w_eff,w_time,b_eff,
                block_m=bm,block_n=bn,
                block_k_action=bka,block_k_time=bkt,
                num_warps=nw,num_stages=ns)
        try:
            out=candidate()
            torch.cuda.synchronize()
            diff=(out.float()-ref.float()).abs()
            max_diff=float(diff.max())
            mae=float(diff.mean())
            if not torch.isfinite(out).all() or max_diff>0.03:
                rows.append({"config":list(cfg),"max_abs_diff":max_diff,
                             "mae":mae,"rejected":"numeric_gate"})
                continue
            ms=graph_bench(candidate)
            rows.append({"config":list(cfg),"ms":round(ms,6),
                         "speedup":round(base_ms/ms,4),
                         "max_abs_diff":max_diff,"mae":mae})
            rows.sort(key=lambda x:x.get("ms",float("inf")))
            good=[x for x in rows if "ms" in x]
            best=good[0] if good else None
            print("cfg",cfg,"ms",round(ms,6),"speedup",round(base_ms/ms,3),
                  "diff",max_diff,"best",best,flush=True)
        except Exception as exc:
            rows.append({"config":list(cfg),
                         "error":f"{type(exc).__name__}: {str(exc)[:180]}"})
            print("cfg",cfg,"ERROR",rows[-1]["error"],flush=True)

    rows.sort(key=lambda x:x.get("ms",float("inf")))
    good=[x for x in rows if "ms" in x]
    best=good[0] if good else None
    report={
        "batch":args.batch,"action_tokens":int(noise.shape[1]),
        "action_dim":int(noise.shape[2]),"hidden":hidden,
        "device":torch.cuda.get_device_name(0),"torch":torch.__version__,
        "baseline_ms":round(base_ms,6),"best":best,"top8":good[:8],
        "configs_tested":len(rows),
        "method":"factor shared timestep projection once per action-token tile; compose action input affine; fused SiLU epilogue",
        "gate":{"max_abs_diff":0.03},
    }
    out=Path(args.out) if args.out else ROOT/"results"/f"vla_suffix_fused_B{args.batch}.json"
    out.write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)


if __name__=="__main__":
    main()
