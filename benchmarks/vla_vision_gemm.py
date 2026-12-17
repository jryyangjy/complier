#!/usr/bin/env python
"""Tune SigLIP vision-tower GEMMs at SmolVLA's actual camera-token M."""
from __future__ import annotations
import argparse, json, statistics, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch, triton
import torch.nn.functional as F
from ai_compiler.triton_kernels import gemm_kn, gemm_nk

SHAPES={
    "vision_attn_768x768":(768,768),
    "vision_mlp_up_3072x768":(3072,768),
    "vision_mlp_down_768x3072":(768,3072),
}

def configs(M):
    return [(bm,bn,64,nw,ns)
            for bm in (32,64,128)
            for bn in (32,64,128)
            for nw in (4,8)
            for ns in (2,3)]

def graph_bench(fn,inner=24,reps=8):
    for _ in range(4): fn()
    torch.cuda.synchronize()
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(inner): fn()
    for _ in range(2): g.replay()
    torch.cuda.synchronize()
    vals=[]
    st=torch.cuda.Event(enable_timing=True)
    en=torch.cuda.Event(enable_timing=True)
    for _ in range(reps):
        st.record(); g.replay(); en.record(); en.synchronize()
        vals.append(st.elapsed_time(en)/inner)
    return statistics.median(vals)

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
    M=batch*3*16*16
    report={"batch":batch,"M":M,"camera_count":3,"image_hw":[256,256],
            "patch_size":16,"device":torch.cuda.get_device_name(0),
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
                    if not torch.isfinite(out).all() or diff>0.03: continue
                    ms=graph_bench(lambda:launch(A,W,Wt,bias,out,M,N,K,layout,cfg))
                    rows.append({"layout":layout,"config":list(cfg),"ms":round(ms,6),
                                 "speedup":round(base/ms,4),"max_abs_diff":diff})
                except Exception as exc:
                    rows.append({"layout":layout,"config":list(cfg),
                                 "error":f"{type(exc).__name__}: {str(exc)[:120]}"})
        good=[r for r in rows if "ms" in r]
        good.sort(key=lambda r:r["ms"])
        report["shapes"][name]={"M":M,"N":N,"K":K,"cublas_ms":round(base,6),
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
    run(a.batch,a.out or f"results/vla_vision_gemm_B{a.batch}.json")
