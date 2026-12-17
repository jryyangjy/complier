#!/usr/bin/env python
"""Tune exact SmolVLA action-expert small-M BF16 GEMMs for B=1/2.

Shapes include individual expert linears and the post-fusion QKV / gate-up
matrices. All measurements use CUDA-graph replay and F.linear as the local
cuBLAS reference. A winner is eligible only with >=1.05x kernel speedup and
max_abs_diff <= 0.03.
"""
from __future__ import annotations
import argparse, json, statistics, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch, triton
import torch.nn.functional as F
from ai_compiler.triton_kernels import gemm_kn, gemm_nk

SHAPES = {
    "expert_q_proj_960x720": (960, 720),
    "expert_o_proj_720x960": (720, 960),
    "expert_kv_320x720": (320, 720),
    "expert_kv_320x320": (320, 320),
    "expert_mlp_up_2048x720": (2048, 720),
    "expert_mlp_down_720x2048": (720, 2048),
    "expert_mlp_gateup_4096x720": (4096, 720),
    "expert_qkv_1600x720": (1600, 720),
    "expert_kv_pair_640x320": (640, 320),
    "expert_time_out_720x720": (720, 720),
    "expert_time_in_720x1440": (720, 1440),
    "expert_action_in_720x32": (720, 32),
    "expert_action_out_32x720": (32, 720),
}


def configs(M):
    bm=(16,32,64) if M<=128 else (32,64,128)
    bn=(32,64,128)
    return [(m,n,64,w,st) for m in bm for n in bn
            for w in (4,8) for st in (2,3)]


def graph_bench(fn, inner=24, reps=8):
    for _ in range(4): fn()
    torch.cuda.synchronize()
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(inner): fn()
    for _ in range(2): g.replay()
    torch.cuda.synchronize()
    samples=[]
    start=torch.cuda.Event(enable_timing=True)
    end=torch.cuda.Event(enable_timing=True)
    for _ in range(reps):
        start.record(); g.replay(); end.record(); end.synchronize()
        samples.append(start.elapsed_time(end)/inner)
    return statistics.median(samples)


def launch(A,W,Wt,bias,out,M,N,K,layout,cfg):
    bm,bn,bk,nw,ns=cfg
    fn=gemm_kn if layout=="kn" else gemm_nk
    B=Wt if layout=="kn" else W
    grid=(triton.cdiv(M,bm),triton.cdiv(N,bn))
    fn[grid](A,B,out,bias,M,N,K,
             A.stride(0),A.stride(1),B.stride(0),B.stride(1),
             out.stride(0),out.stride(1),HAS_BIAS=True,
             BLOCK_M=bm,BLOCK_N=bn,BLOCK_K=bk,
             num_warps=nw,num_stages=ns)


def run(batch,out_path):
    torch.manual_seed(20261217)
    assert torch.cuda.is_available()
    M=batch*50
    report={"batch":batch,"M":M,"device":torch.cuda.get_device_name(0),
            "torch":torch.__version__,"triton":triton.__version__,"shapes":{}}
    for name,(N,K) in SHAPES.items():
        A=torch.randn(M,K,device="cuda",dtype=torch.bfloat16)
        W=torch.randn(N,K,device="cuda",dtype=torch.bfloat16)
        Wt=W.t().contiguous()
        bias=torch.randn(N,device="cuda",dtype=torch.bfloat16)
        out=torch.empty((M,N),device="cuda",dtype=torch.bfloat16)
        ref=F.linear(A,W,bias)
        base=graph_bench(lambda:F.linear(A,W,bias))
        rows=[]
        for layout in ("kn","nk"):
            for cfg in configs(M):
                try:
                    launch(A,W,Wt,bias,out,M,N,K,layout,cfg)
                    torch.cuda.synchronize()
                    diff=float((out.float()-ref.float()).abs().max())
                    if not torch.isfinite(out).all() or diff>0.03:
                        continue
                    ms=graph_bench(lambda:launch(A,W,Wt,bias,out,M,N,K,layout,cfg))
                    rows.append({"layout":layout,"config":list(cfg),"ms":round(ms,6),
                                 "speedup":round(base/ms,4),"max_abs_diff":diff})
                except Exception as exc:
                    rows.append({"layout":layout,"config":list(cfg),
                                 "error":f"{type(exc).__name__}: {str(exc)[:120]}"})
        rows.sort(key=lambda r:r.get("ms",float("inf")))
        good=[r for r in rows if "ms" in r]
        report["shapes"][name]={
            "M":M,"N":N,"K":K,"cublas_ms":round(base,6),
            "best":good[0] if good else None,"top5":good[:5],
            "configs_tested":len(rows)}
        print(name,"M",M,"base",round(base,6),"best",
              report["shapes"][name]["best"],flush=True)
        Path(out_path).write_text(json.dumps(report,indent=2))
    return report


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--batch",type=int,choices=[1,2],required=True)
    ap.add_argument("--out",default=None)
    a=ap.parse_args()
    out=a.out or f"results/vla_action_gemm_v2_B{a.batch}.json"
    run(a.batch,out)
