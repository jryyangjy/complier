#!/usr/bin/env python
"""Tune exact BF16 small-M GEMMs used by SmolVLA's action expert.

This is a kernel-only screening stage. It uses the real action-expert matrix
shapes (M=B*50, hidden=720, MLP width=2048), compares against F.linear under
CUDA-graph replay, and only retains configurations passing the 0.03 absolute
output gate. End-to-end adoption is a separate agentic_vla experiment.
"""
from __future__ import annotations
import argparse, json, statistics, time, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch, triton
import torch.nn.functional as F
from ai_compiler.triton_kernels import gemm_kn, gemm_nk

SHAPES = {
    "expert_attn_720": (720, 720),
    "expert_mlp_up_2048": (2048, 720),
    "expert_mlp_down_720": (720, 2048),
}


def configs(M):
    bm = (16, 32, 64) if M <= 64 else (32, 64, 128)
    bn = (32, 64, 128)
    bk = (32, 64)
    return [(m,n,k,w,st) for m in bm for n in bn for k in bk
            for w in (4,8) for st in (2,3)]


def graph_bench(fn, inner=32, reps=12):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(inner):
            fn()
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    samples=[]
    start=torch.cuda.Event(enable_timing=True)
    end=torch.cuda.Event(enable_timing=True)
    for _ in range(reps):
        start.record(); g.replay(); end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) / inner)
    return statistics.median(samples)


def launch(A, W, Wt, bias, out, M, N, K, layout, cfg):
    bm,bn,bk,nw,ns=cfg
    fn=gemm_kn if layout=="kn" else gemm_nk
    B=Wt if layout=="kn" else W
    grid=(triton.cdiv(M,bm),triton.cdiv(N,bn))
    fn[grid](A,B,out,bias if bias is not None else A,M,N,K,
             A.stride(0),A.stride(1),B.stride(0),B.stride(1),
             out.stride(0),out.stride(1),HAS_BIAS=bias is not None,
             BLOCK_M=bm,BLOCK_N=bn,BLOCK_K=bk,num_warps=nw,num_stages=ns)


def run(batch, out_path):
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
        base_ms=graph_bench(lambda:F.linear(A,W,bias))
        rows=[]
        for layout in ("kn","nk"):
            for cfg in configs(M):
                try:
                    launch(A,W,Wt,bias,out,M,N,K,layout,cfg)
                    torch.cuda.synchronize()
                    diff=float((out.float()-ref.float()).abs().max())
                    if not torch.isfinite(out).all(): continue
                    if diff>0.03: continue
                    ms=graph_bench(lambda:launch(A,W,Wt,bias,out,M,N,K,layout,cfg))
                    rows.append({"layout":layout,"config":list(cfg),"ms":round(ms,6),
                                 "speedup":round(base_ms/ms,4),"max_abs_diff":diff})
                except Exception as exc:
                    rows.append({"layout":layout,"config":list(cfg),
                                 "error":f"{type(exc).__name__}: {str(exc)[:140]}"})
        good=[r for r in rows if "ms" in r]
        good.sort(key=lambda r:r["ms"])
        report["shapes"][name]={"M":M,"N":N,"K":K,
            "cublas_ms":round(base_ms,6),"best":good[0] if good else None,
            "top5":good[:5],"configs_tested":len(rows)}
        print(name, "M",M,"cublas",round(base_ms,6),
              "best",report["shapes"][name]["best"],flush=True)
        Path(out_path).write_text(json.dumps(report,indent=2))
    return report


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--batch",type=int,choices=[1,2],required=True)
    ap.add_argument("--out",default=None)
    a=ap.parse_args()
    out=a.out or f"results/vla_action_gemm_B{a.batch}.json"
    run(a.batch,out)
