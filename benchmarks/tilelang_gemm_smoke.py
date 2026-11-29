#!/usr/bin/env python
"""FlowSpec P4 · TileLang GEMM smoke on RTX 5090 (sm_120).

Confirms TileLang really COMPILES + EXECUTES on this hardware, on real SmolVLA
GEMM shapes, and compares against PyTorch matmul. This is the go/no-go gate for
porting ONE hot op; if this fails on sm_120, the TileLang track stays a
cross-layer experiment.

Usage: python benchmarks/tilelang_gemm_smoke.py --out results/tilelang_gemm.json
"""
from __future__ import annotations
import argparse, json, statistics, sys, time
from pathlib import Path
import torch


def make_gemm(M, N, K, block_M, block_N, block_K, threads, stages, dtype="bfloat16"):
    import tilelang
    from tilelang import language as T

    @tilelang.jit(out_idx=[2])
    def matmul(M_, N_, K_):
        A = T.Tensor((M_, K_), dtype)
        B = T.Tensor((K_, N_), dtype)
        C = T.empty((M_, N_), dtype)
        with T.Kernel(T.ceildiv(N_, block_N), T.ceildiv(M_, block_M), threads=threads) as (bx, by):
            accum = T.alloc_fragment((block_M, block_N), "float32")
            T.clear(accum)
            for ko in T.Pipelined(T.ceildiv(K_, block_K), num_stages=stages):
                A_frag = T.alloc_fragment((block_M, block_K), dtype)
                B_frag = T.alloc_fragment((block_K, block_N), dtype)
                T.copy(A[by * block_M, ko * block_K], A_frag)
                T.copy(B[ko * block_K, bx * block_N], B_frag)
                T.gemm(A_frag, B_frag, accum)
            T.copy(accum, C[by * block_M, bx * block_N])
        return C
    return matmul(M, N, K)


def bench(fn, a, b, iters=50, warm=10):
    for _ in range(warm): fn(a, b)
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        s, e = torch.cuda.Event(True), torch.cuda.Event(True); s.record()
        fn(a, b); e.record(); torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    return statistics.median(ts)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=None); args = ap.parse_args()
    print("device:", torch.cuda.get_device_name(0), "cap", torch.cuda.get_device_capability(0))
    results = []
    # Real SmolVLA GEMM shapes (bf16): denoise expert MLP, prefill self-attn proj, qkv
    shapes = [
        ("denoise_mlp",   50,  2048, 720),
        ("prefill_qkv",  1176, 2304, 768),
        ("prefill_mlp",  1176, 5120, 768),
    ]
    schedules = [(128, 128, 32, 256, 2)]  # default schedule (block_M,block_N,block_K,threads,stages)
    for name, M, N, K in shapes:
        a = torch.randn(M, K, dtype=torch.bfloat16, device="cuda")
        b = torch.randn(K, N, dtype=torch.bfloat16, device="cuda")
        ref = (a.float() @ b.float())
        a_ref = a @ b
        torch_mat = bench(lambda x, y: x @ y, a, b)
        row = {"shape": name, "M": M, "N": N, "K": K, "torch_matmul_ms": round(torch_mat, 4)}
        for (bm, bn, bk, th, st) in schedules:
            try:
                t0 = time.perf_counter()
                fn = make_gemm(M, N, K, bm, bn, bk, th, st)
                compile_s = time.perf_counter() - t0
                out = fn(a, b)
                torch.cuda.synchronize()
                d = float((out.float() - ref).abs().max())
                tl_ms = bench(fn, a, b)
                row[f"tilelang_b{bm}x{bn}x{bk}_t{th}_s{st}"] = {
                    "compile_s": round(compile_s, 2), "ms": round(tl_ms, 4),
                    "max_abs_diff": d, "speedup_vs_torch": round(torch_mat / tl_ms, 3) if tl_ms > 0 else None}
            except Exception as ex:
                row[f"tilelang_b{bm}x{bn}x{bk}_t{th}_s{st}"] = {"error": f"{type(ex).__name__}: {str(ex)[:300]}"}
        results.append(row)
        print(json.dumps(row, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, indent=2)); print("wrote", args.out)


if __name__ == "__main__":
    main()
