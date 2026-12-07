#!/usr/bin/env python
"""Phase V P1.2: TileLang toolchain fix probe (sm_120a blocker).

Root cause (Phase IV P4): tilelang 0.1.16 auto-target emits sm_120a for Blackwell;
local nvcc (CUDA 12.8) only defines sm_120 -> every kernel fails in device_codegen.
Fix attempt: TILELANG_DEFAULT_TARGET='{"kind":"cuda","arch":"sm_120"}' (env.py supports
overriding auto-detection; no code patch). This probe verifies, ON GPU:
  0) which nvcc tilelang sees; the resolved target string (must NOT contain 'a' suffix)
  1) trivial elementwise add compiles + is numerically correct
  2) the 3 real SmolVLA GEMM shapes compile + match torch.matmul + timing vs cuBLAS
Output: results/tilelang_fix_probe.json. GPU-only. Timeboxed: if this fails, the
kernel path switches to Triton (P1.3) and TileLang stays a recorded blocker.
"""
from __future__ import annotations
import argparse, json, os, shutil, subprocess, sys, time, traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Real hot bf16 GEMM shapes from the P1.1 re-profile (results/p1_kernel_profile.json).
SHAPES = [("vision_attn_proj", 1024, 768, 768), ("vision_mlp_up", 1024, 3072, 768),
          ("vlm_prefill_proj", 241, 960, 960)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results" / "tilelang_fix_probe.json"))
    ap.add_argument("--override-target", default="none",
                    choices=["none", "sm_120", "sm_120a"],
                    help="none = tilelang auto target; sm_120/sm_120a = force arch")
    args = ap.parse_args()
    # MUST be set before tilelang import (env.py reads os.environ at access time).
    if args.override_target != "none":
        os.environ["TILELANG_DEFAULT_TARGET"] = json.dumps(
            {"kind": "cuda", "arch": args.override_target})
    out = {"override": os.environ.get("TILELANG_DEFAULT_TARGET", "(auto)"),
           "cuda_home_env": os.environ.get("CUDA_HOME"), "steps": []}
    import torch
    print("device", torch.cuda.get_device_name(0),
          "cap", torch.cuda.get_device_capability(0), flush=True)
    out["device"] = torch.cuda.get_device_name(0)
    out["capability"] = list(torch.cuda.get_device_capability(0))

    nvcc = shutil.which("nvcc")
    out["nvcc_path"] = nvcc
    if nvcc:
        try:
            out["nvcc_version"] = subprocess.run([nvcc, "--version"],
                                                 capture_output=True, text=True).stdout.strip().splitlines()[-1]
        except Exception as e:
            out["nvcc_version"] = f"err: {e}"

    import tilelang
    from tilelang import language as T
    out["tilelang_version"] = tilelang.__version__
    try:
        from tilelang import env as tlenv
        out["tilelang_cuda_home"] = str(getattr(tlenv, "CUDA_HOME", None))
    except Exception:
        pass
    try:
        from tilelang.backend.target import determine_target
        out["resolved_target"] = str(determine_target())
    except Exception as e:
        out["resolved_target"] = f"err: {type(e).__name__}: {e}"
    print("target:", out.get("resolved_target"), "| nvcc:", out.get("nvcc_path"), flush=True)

    # ---- (1) trivial add ---------------------------------------------------------
    t0 = time.perf_counter()
    try:
        @tilelang.jit
        def add_k(A: T.Tensor((1024,), "float32"), B: T.Tensor((1024,), "float32")):
            C = T.empty((1024,), "float32")
            with T.Kernel(4) as bx:
                for i in T.serial(256):
                    C[bx * 256 + i] = A[bx * 256 + i] + B[bx * 256 + i]
            return C
        a = torch.randn(1024, device="cuda"); b = torch.randn(1024, device="cuda")
        c = add_k(a, b); torch.cuda.synchronize()
        out["steps"].append({"name": "add", "ok": True,
                             "compile_s": round(time.perf_counter() - t0, 2),
                             "max_abs_diff": float((c - (a + b)).abs().max())})
        print("ADD OK", out["steps"][-1], flush=True)
    except Exception as e:
        out["steps"].append({"name": "add", "ok": False,
                             "error": f"{type(e).__name__}", "traceback": traceback.format_exc()[-1500:]})
        print("ADD FAILED", out["steps"][-1]["error"], flush=True)

    if not out["steps"][-1]["ok"]:
        out["conclusion"] = "BLOCKED: even trivial add fails with sm_120 override -> kernel path = Triton"
    else:
        # ---- (2) real GEMM shapes --------------------------------------------------
        gemms_ok = True
        for name, M, N, K in SHAPES:
            t0 = time.perf_counter()
            try:
                @tilelang.jit
                def mm_k(A: T.Tensor((M, K), "bfloat16"), B: T.Tensor((K, N), "bfloat16")):
                    C = T.empty((M, N), "bfloat16")
                    with T.Kernel(T.ceildiv(N, 128), T.ceildiv(M, 128), threads=256) as (bx, by):
                        accum = T.alloc_fragment((128, 128), "float32")
                        T.clear(accum)
                        for ko in T.Pipelined(T.ceildiv(K, 32), num_stages=2):
                            A_f = T.alloc_fragment((128, 32), "bfloat16")
                            B_f = T.alloc_fragment((32, 128), "bfloat16")
                            T.copy(A[by * 128, ko * 32], A_f)
                            T.copy(B[ko * 32, bx * 128], B_f)
                            T.gemm(A_f, B_f, accum)
                        T.copy(accum, C[by * 128, bx * 128])
                    return C
                a = torch.randn(M, K, dtype=torch.bfloat16, device="cuda")
                b = torch.randn(K, N, dtype=torch.bfloat16, device="cuda")
                c = mm_k(a, b); torch.cuda.synchronize()
                ref = a @ b
                d = float((c.float() - ref.float()).abs().max())
                rel = d / max(1e-9, float(ref.float().abs().max()))
                # timing: tilelang vs cuBLAS
                for _ in range(20):
                    mm_k(a, b); ref_t = a @ b
                torch.cuda.synchronize()
                def bench(fn, n=200):
                    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
                    torch.cuda.synchronize(); s.record()
                    for _ in range(n):
                        fn()
                    e.record(); torch.cuda.synchronize()
                    return s.elapsed_time(e) / n
                tl_ms = bench(lambda: mm_k(a, b))
                tc_ms = bench(lambda: a @ b)
                out["steps"].append({"name": name, "shape": [M, N, K], "ok": True,
                                     "compile_s": round(time.perf_counter() - t0, 2),
                                     "max_abs_diff": d, "rel_diff": rel,
                                     "tilelang_ms": round(tl_ms, 4), "cublas_ms": round(tc_ms, 4)})
                print(f"GEMM {name} OK diff={d:.4f} tl={tl_ms:.4f}ms tc={tc_ms:.4f}ms", flush=True)
            except Exception as e:
                gemms_ok = False
                out["steps"].append({"name": name, "shape": [M, N, K], "ok": False,
                                     "error": f"{type(e).__name__}",
                                     "traceback": traceback.format_exc()[-1200:]})
                print(f"GEMM {name} FAILED {e}", flush=True)
        out["conclusion"] = ("FIX WORKS: sm_120 override compiles+runs on sm_120 device"
                             if gemms_ok else
                             "PARTIAL: add works but GEMM templates fail -> inspect templates or use Triton")

    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print("wrote", p)


if __name__ == "__main__":
    main()