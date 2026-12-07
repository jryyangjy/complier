#!/usr/bin/env python
"""Phase V P1.3: real Triton GEMM kernels for hot SmolVLA shapes.

Per shape, two phases:
  Phase 1 (plain):  sweep (BLOCK_M, BLOCK_N, BLOCK_K, num_warps, num_stages) x layout
                    ((K,N) row-major vs (N,K) = nn.Linear native), numerics vs an
                    fp32-accumulated reference, single-op p50 timing vs cuBLAS.
  Phase 2 (fusion): re-run the top-K plain configs with a fused bias epilogue and
                    compare vs cuBLAS addmm (fusion lever).

Artifacts kept (spec P1): winning config + sweep table -> results/p1_triton_gemm.json
(git); generated TTIR/TTGIR/PTX of the winning kernel -> $FLOWSPEC_ARTIFACTS/p1_kernels/
(data disk). Winning configs map onto CompilePlan.kernel_schedule {block_M/N/K,
threads=32*num_warps, num_stages} -> the REAL kernel-level lever for P2/P3.

Usage: python benchmarks/p1_triton_gemm.py [--shapes denoise_mlp,prefill_qkv,prefill_mlp]
"""
from __future__ import annotations
import argparse, json, os, time
from pathlib import Path
import torch
import triton
import triton.language as tl

ROOT = Path(__file__).resolve().parents[1]
ART = Path(os.environ.get("FLOWSPEC_ARTIFACTS", "/cluster/data/users/yjy/FlowSpec/artifacts")) / "p1_kernels"

# Real hot bf16 GEMM shapes from the P1.1 re-profile (results/p1_kernel_profile.json,
# per-region isolated shape inventories). Counts = GEMM launches per region call.
#   vision tower (embed_prefix, EAGER in the best config, 43% of wall):
#     addmm [1024,768]@[768,768]  x144/call ; [1024,768]@[768,3072] x36 ; [1024,3072]@[3072,768] x36
#   VLM prefill (compiled region): mm [241,960]@[960,960] x32/call
# Denoise-region GEMMs (M=50, expert, partly fp32) are deliberately EXCLUDED: that region
# is already CUDA-graphed/launch-bound (P1 rationale, Phase IV P1); single-op kernel swaps
# there have no E2E lever (Phase III Pass A lesson).
SHAPES = {
    "vision_attn_proj": (1024, 768, 768),
    "vision_mlp_up":    (1024, 3072, 768),
    "vision_mlp_down":  (1024, 768, 3072),
    "vlm_prefill_proj": (241, 960, 960),
}
TOPK_BIAS = 6


@triton.jit
def gemm_kn(A_ptr, B_ptr, C_ptr, Bias_ptr,
            M, N, K,
            sam, sak, sbk, sbn, scm, scn,
            HAS_BIAS: tl.constexpr,
            BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    """C[M,N] = A[M,K] @ B[K,N] (+ bias[N]); B is (K,N) row-major."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    A_p = A_ptr + rm[:, None] * sam + rk[None, :] * sak
    B_p = B_ptr + rk[:, None] * sbk + rn[None, :] * sbn
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _k in range(0, tl.cdiv(K, BLOCK_K)):
        kmask = _k * BLOCK_K + rk < K
        a = tl.load(A_p, mask=(rm[:, None] < M) & kmask[None, :], other=0.0)
        b = tl.load(B_p, mask=kmask[:, None] & (rn[None, :] < N), other=0.0)
        acc += tl.dot(a, b)
        A_p += BLOCK_K * sak
        B_p += BLOCK_K * sbk
    if HAS_BIAS:
        bias = tl.load(Bias_ptr + rn, mask=rn < N, other=0.0).to(tl.float32)
        acc += bias[None, :]
    C_p = C_ptr + rm[:, None] * scm + rn[None, :] * scn
    tl.store(C_p, acc.to(tl.bfloat16), mask=(rm[:, None] < M) & (rn[None, :] < N))


@triton.jit
def gemm_nk(A_ptr, B_ptr, C_ptr, Bias_ptr,
            M, N, K,
            sam, sak, sbn, sbk, scm, scn,
            HAS_BIAS: tl.constexpr,
            BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    """C[M,N] = A[M,K] @ B^T with B stored (N,K) row-major (nn.Linear native layout)."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    A_p = A_ptr + rm[:, None] * sam + rk[None, :] * sak
    B_p = B_ptr + rn[:, None] * sbn + rk[None, :] * sbk
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _k in range(0, tl.cdiv(K, BLOCK_K)):
        kmask = _k * BLOCK_K + rk < K
        a = tl.load(A_p, mask=(rm[:, None] < M) & kmask[None, :], other=0.0)
        b = tl.load(B_p, mask=(rn[:, None] < N) & kmask[None, :], other=0.0)
        acc += tl.dot(a, tl.trans(b))
        A_p += BLOCK_K * sak
        B_p += BLOCK_K * sbk
    if HAS_BIAS:
        bias = tl.load(Bias_ptr + rn, mask=rn < N, other=0.0).to(tl.float32)
        acc += bias[None, :]
    C_p = C_ptr + rm[:, None] * scm + rn[None, :] * scn
    tl.store(C_p, acc.to(tl.bfloat16), mask=(rm[:, None] < M) & (rn[None, :] < N))


def _np2(x):
    return 1 << (x - 1).bit_length()


def sweep_configs(M, N, K):
    """Curated tile-size / warps / stages space (pruned by tile area and M size)."""
    if M <= 64:
        bm_opts = [16, 32, 64]
    elif M <= 256:
        bm_opts = [32, 64, 128]
    else:
        bm_opts = [64, 128, 256]
    bn_opts = [b for b in (32, 64, 128, 256) if b <= _np2(N)]
    bk_opts = [32, 64]
    ns_opts = [2, 3, 4]
    cfgs = []
    for bm in bm_opts:
        for bn in bn_opts:
            area = bm * bn
            if area > 128 * 256:
                continue
            nw_opts = [4, 8] if area >= 128 * 128 else ([2, 4] if area <= 32 * 64 else [2, 4, 8])
            for bk in bk_opts:
                for nw in nw_opts:
                    for ns in ns_opts:
                        cfgs.append((bm, bn, bk, nw, ns))
    return cfgs


def bench(fn, iters=100, warmup=20):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


def launch(kern_fn, layout, A, B, bias, C, M, N, K, bm, bn, bk, nw, ns, has_bias):
    grid = (triton.cdiv(M, bm), triton.cdiv(N, bn))
    if layout == "kn":
        return kern_fn[grid](A, B, C, bias, M, N, K,
                             A.stride(0), A.stride(1), B.stride(0), B.stride(1),
                             C.stride(0), C.stride(1),
                             HAS_BIAS=has_bias, BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk,
                             num_warps=nw, num_stages=ns)
    return kern_fn[grid](A, B, C, bias, M, N, K,
                         A.stride(0), A.stride(1), B.stride(0), B.stride(1),
                         C.stride(0), C.stride(1),
                         HAS_BIAS=has_bias, BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk,
                         num_warps=nw, num_stages=ns)


def run_shape(name, M, N, K, out_rows):
    torch.manual_seed(0)
    A = torch.randn(M, K, dtype=torch.bfloat16, device="cuda")
    Bkn = torch.randn(K, N, dtype=torch.bfloat16, device="cuda")
    Bnk = Bkn.t().contiguous()
    bias = torch.randn(N, dtype=torch.bfloat16, device="cuda")
    C = torch.empty(M, N, dtype=torch.bfloat16, device="cuda")
    ref = (A.float() @ Bkn.float()).to(torch.bfloat16)
    ref_bias = (A.float() @ Bkn.float() + bias.float()).to(torch.bfloat16)
    cublas_ms = bench(lambda: A @ Bkn)
    cublas_bias_ms = bench(lambda: torch.addmm(bias, A, Bkn))
    row = {"shape": name, "M": M, "N": N, "K": K,
           "cublas_ms": round(cublas_ms, 4), "cublas_bias_ms": round(cublas_bias_ms, 4)}

    t0 = time.perf_counter()
    plain = []
    n_eval = 0
    for (bm, bn, bk, nw, ns) in sweep_configs(M, N, K):
        for layout, B in (("kn", Bkn), ("nk", Bnk)):
            kern_fn = gemm_kn if layout == "kn" else gemm_nk
            try:
                kern = launch(kern_fn, layout, A, B, bias, C, M, N, K, bm, bn, bk, nw, ns, False)
                torch.cuda.synchronize()
            except Exception as ex:
                out_rows.append({"shape": name, "config": [bm, bn, bk, nw, ns],
                                 "layout": layout, "bias": False,
                                 "error": f"{type(ex).__name__}: {str(ex)[:90]}"})
                continue
            n_eval += 1
            d = float((C.float() - ref.float()).abs().max())
            rel = d / max(1e-9, float(ref.float().abs().max()))
            ok = rel < 2e-2
            ms = bench(lambda: launch(kern_fn, layout, A, B, bias, C, M, N, K,
                                      bm, bn, bk, nw, ns, False), iters=50, warmup=10)
            rec = {"shape": name, "config": [bm, bn, bk, nw, ns], "layout": layout,
                   "bias": False, "ms": round(ms, 4),
                   "speedup_vs_cublas": round(cublas_ms / ms, 3),
                   "max_abs_diff": d, "rel_diff": round(rel, 6), "numerics_ok": ok}
            out_rows.append(rec)
            if ok:
                plain.append((ms, rec, kern))
    plain.sort(key=lambda x: x[0])
    row["sweep_s"] = round(time.perf_counter() - t0, 1)
    row["plain_configs_evaluated"] = n_eval
    row["plain_top3"] = [{k: r[k] for k in ("config", "layout", "ms", "speedup_vs_cublas",
                                            "rel_diff")} for _, r, _ in plain[:3]]

    best = None
    if plain:
        ms0, rec0, kern0 = plain[0]
        best = {"config": rec0["config"], "layout": rec0["layout"], "bias": False,
                "ms": rec0["ms"], "rel_diff": rec0["rel_diff"],
                "max_abs_diff": rec0["max_abs_diff"],
                "speedup_vs_cublas": rec0["speedup_vs_cublas"]}

    # Phase 2: fused-bias epilogue on top-K plain configs (fusion lever)
    bias_recs = []
    for ms_p, rec_p, _ in plain[:TOPK_BIAS]:
        bm, bn, bk, nw, ns = rec_p["config"]
        layout = rec_p["layout"]
        B = Bkn if layout == "kn" else Bnk
        kern_fn = gemm_kn if layout == "kn" else gemm_nk
        try:
            launch(kern_fn, layout, A, B, bias, C, M, N, K, bm, bn, bk, nw, ns, True)
            torch.cuda.synchronize()
            d = float((C.float() - ref_bias.float()).abs().max())
            rel = d / max(1e-9, float(ref_bias.float().abs().max()))
            ms_b = bench(lambda: launch(kern_fn, layout, A, B, bias, C, M, N, K,
                                        bm, bn, bk, nw, ns, True), iters=50, warmup=10)
            rec = {"shape": name, "config": [bm, bn, bk, nw, ns], "layout": layout,
                   "bias": True, "ms": round(ms_b, 4),
                   "speedup_vs_cublas_bias": round(cublas_bias_ms / ms_b, 3),
                   "max_abs_diff": d, "rel_diff": round(rel, 6),
                   "numerics_ok": rel < 2e-2}
            out_rows.append(rec)
            bias_recs.append(rec)
        except Exception as ex:
            out_rows.append({"shape": name, "config": [bm, bn, bk, nw, ns],
                             "layout": layout, "bias": True,
                             "error": f"{type(ex).__name__}: {str(ex)[:90]}"})
    row["bias_fusion_results"] = [{k: r[k] for k in ("config", "layout", "ms",
                                                     "speedup_vs_cublas_bias", "rel_diff")}
                                  for r in bias_recs]
    if best:
        best["kernel_schedule"] = {"block_M": best["config"][0], "block_N": best["config"][1],
                                   "block_K": best["config"][2],
                                   "threads": best["config"][3] * 32,
                                   "num_stages": best["config"][4]}
        # keep generated IR/PTX of the winning plain kernel
        if plain:
            try:
                kern = plain[0][2]
                d = ART / name
                d.mkdir(parents=True, exist_ok=True)
                asm = getattr(kern, "asm", {}) or {}
                saved = []
                for ext in ("ttir", "ttgir", "ptx"):
                    if ext in asm and isinstance(asm[ext], (str, bytes)):
                        data = asm[ext]
                        (d / f"kernel_best.{ext}").write_bytes(
                            data if isinstance(data, bytes) else data.encode())
                        saved.append(ext)
                if "cubin" in asm:
                    data = asm["cubin"]
                    (d / "kernel_best.cubin").write_bytes(
                        data if isinstance(data, bytes) else data.encode())
                    saved.append("cubin")
                best["artifacts_dir"] = str(d)
                best["saved"] = saved
            except Exception as ex:
                best["artifact_error"] = f"{type(ex).__name__}: {ex}"[:150]
    row["best"] = best
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", default=",".join(SHAPES))
    ap.add_argument("--out", default=str(ROOT / "results" / "p1_triton_gemm.json"))
    args = ap.parse_args()
    assert torch.cuda.is_available(), "GPU node required"
    print("device", torch.cuda.get_device_name(0),
          "cap", torch.cuda.get_device_capability(0), "triton", triton.__version__, flush=True)
    ART.mkdir(parents=True, exist_ok=True)
    rows, summary = [], {}
    out_path = Path(args.out)

    def save():
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(
            {"device": torch.cuda.get_device_name(0),
             "capability": list(torch.cuda.get_device_capability(0)),
             "triton": triton.__version__, "summary": summary, "sweep": rows},
            indent=2))

    for name in args.shapes.split(","):
        M, N, K = SHAPES[name]
        print(f"=== {name} {M}x{N}x{K} ===", flush=True)
        try:
            row = run_shape(name, M, N, K, rows)
        except Exception as ex:
            row = {"shape": name, "error": f"{type(ex).__name__}: {ex}"[:300]}
            import traceback
            traceback.print_exc()
        summary[name] = row
        save()          # incremental: a later shape crash never loses earlier results
        print(json.dumps(row, indent=2), flush=True)
    save()
    print("wrote", out_path)


if __name__ == "__main__":
    main()