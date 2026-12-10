"""Task 25z12 — M=50 denoise GEMM per-shape kernel microbenchmark.

Task 25 (§10.33) located the denoise M=50 GEMM family as the #1 kernel
mass: one cutlass_80_wmma bf16 32x32 family, 704 launches/predict,
4.24ms/predict, occupancy ~13% (grid [64,4,1]=256 CTAs ≈ 1.5 waves on
170 SMs), ~11-48 TFLOPS effective — latency/wave-bound, NOT FLOP-bound.
Task 25b (§10.34) showed max-autotune replaces 160 of those launches
with a triton_tem_fused mm+view/permute template (~2x/launch, median
-0.84ms wall) but the numerics are stochastic and the selection is not
pinned. ncu/nsys are NOT available on this cluster, so per-kernel
occupancy counters cannot be read directly; this probe instead builds
the profiling foundation from first principles + torch.profiler kernel
names + CUDA-event timing.

For EACH M=50 denoise GEMM shape (extracted from the Task 25 v4 census
rows_deployed_raw, bf16 body), benchmark PAIRED:
  eager    — torch.matmul (cuBLAS; the base system's kernel)
  compiled — torch.compile(mode="max-autotune") (the per-shape best-of
             mechanism: benchmarks Triton mm templates vs cuBLAS/aten
             and picks the winner)
Report per shape: median latency (CUDA events, paired rounds), TFLOPS,
winner + speedup, the compiled top-kernel name (confirms Triton template
vs cutlass wmma), and the eager-vs-compiled numerics delta (the autotune
kernel-diff magnitude that the gate must absorb).

A vision-side M=768 reference shape is included as the size-law control
(Task 19: cuBLAS wins at M=768; Task 25b: Triton template wins at M=50).

Readout:
  M=50 shapes where compiled (Triton template) wins => the max-autotune
  mechanism is real PER SHAPE; the win is a per-shape best-of, and a
  gate-passing deterministic selection can capture it (pin-table /
  gate-constrained draw search). Shapes where eager (cuBLAS) wins are
  NOT worth replacing. The M=768 control should favor eager (size law).

Results -> results/task25z12_m50_microbench_{tag}.json. Env:
TORCHINDUCTOR_FX_GRAPH_CACHE=0, fresh TORCHINDUCTOR_CACHE_DIR (the
25z11 .best_config deploy constraint).
"""
from __future__ import annotations

import argparse, json, os, statistics, time
from pathlib import Path

import torch

# (name, M, K, N) bf16 — A=[M,K] @ B=[K,N] -> [M,N]. From Task 25 v4
# census rows_deployed_raw (M==50 bf16 body) + M=768 size-law control.
SHAPES = [
    ("o_proj",          50,  960,  720),
    ("down_proj",       50, 2048,  720),
    ("gate_up_fused",   50,  720, 4096),
    ("q_proj",          50,  720,  960),
    ("qkv_fused",       50,  720, 1600),
    ("vision_ref_M768", 768, 720, 4096),
]
ROUNDS = 5
WIN = 30       # iters per timed window
WARMUP = 10


def _time_window(fn, win):
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(win):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / win


def _bench_shape(name, M, K, N, rounds, win, warmup):
    dev = "cuda"
    torch.manual_seed(0)
    A = torch.randn(M, K, dtype=torch.bfloat16, device=dev)
    B = torch.randn(K, N, dtype=torch.bfloat16, device=dev)

    def mm(a, b):
        return torch.matmul(a, b)

    eager = lambda: mm(A, B)
    cfn = torch.compile(mm, mode="max-autotune", dynamic=False)
    compiled = lambda: cfn(A, B)

    # trigger compilation first (outside timing)
    t0 = time.perf_counter()
    for _ in range(warmup):
        compiled()
    torch.cuda.synchronize()
    compile_s = round(time.perf_counter() - t0, 2)

    for _ in range(warmup):
        eager()
    torch.cuda.synchronize()

    # paired rounds: alternate eager/compiled to cancel clock drift
    eager_ms, comp_ms = [], []
    for _ in range(rounds):
        eager_ms.append(_time_window(eager, win))
        comp_ms.append(_time_window(compiled, win))

    e_med = statistics.median(eager_ms)
    c_med = statistics.median(comp_ms)
    flops = 2.0 * M * N * K
    rec = {
        "shape": name, "M": M, "K": K, "N": N,
        "gflop_per_launch": round(flops / 1e9, 4),
        "eager_ms_median": round(e_med, 4),
        "compiled_ms_median": round(c_med, 4),
        "speedup_compiled_vs_eager": round(e_med / c_med, 3) if c_med else None,
        "eager_tflops": round(flops / (e_med / 1e3) / 1e12, 1),
        "compiled_tflops": round(flops / (c_med / 1e3) / 1e12, 1),
        "winner": "compiled" if c_med < e_med else "eager",
        "compile_s": compile_s,
        "eager_all_ms": [round(x, 4) for x in eager_ms],
        "compiled_all_ms": [round(x, 4) for x in comp_ms],
    }

    # numerics delta eager vs compiled (autotune kernel-diff magnitude)
    with torch.inference_mode():
        oe = eager()
        oc = compiled()
        rec["max_abs_eager_vs_compiled"] = round(
            float((oe.float() - oc.float()).abs().max()), 6)

    # top compiled kernel name (confirms Triton template vs cutlass wmma)
    try:
        from torch.profiler import profile, ProfilerActivity
        trace_path = f"/tmp/t25z12_{name}.json"
        with profile(activities=[ProfilerActivity.CPU,
                                 ProfilerActivity.CUDA]) as prof:
            for _ in range(3):
                compiled()
            torch.cuda.synchronize()
        prof.export_chrome_trace(trace_path)
        tr = json.loads(Path(trace_path).read_text())
        events = tr.get("traceEvents", tr) if isinstance(tr, dict) else tr
        kernels = [e for e in events if e.get("cat") == "kernel"]
        if kernels:
            agg = {}
            for e in kernels:
                a = agg.setdefault(e["name"], [0, 0.0])
                a[0] += 1
                a[1] += e.get("dur", 0)
            top = max(agg.items(), key=lambda kv: kv[1][1])
            rec["compiled_top_kernel"] = top[0][:110]
            rec["compiled_top_kernel_count"] = top[1][0]
        try:
            os.remove(trace_path)
        except OSError:
            pass
    except Exception as ex:
        rec["compiled_top_kernel_err"] = f"{type(ex).__name__}: {str(ex)[:120]}"

    print(f"[t25z12] {name:16s} M={M} K={K} N={N}  eager={e_med:.4f}ms "
          f"({rec['eager_tflops']} TF)  compiled={c_med:.4f}ms "
          f"({rec['compiled_tflops']} TF)  winner={rec['winner']} "
          f"x{rec['speedup_compiled_vs_eager']}  numerics="
          f"{rec['max_abs_eager_vs_compiled']}", flush=True)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="t25z12")
    ap.add_argument("--rounds", type=int, default=ROUNDS)
    args = ap.parse_args()
    assert torch.cuda.is_available(), "GPU node required"
    assert os.environ.get("TORCHINDUCTOR_FX_GRAPH_CACHE") == "0"
    print(f"[t25z12] hostname={os.uname().nodename} "
          f"torch={torch.__version__}", flush=True)

    root = Path(__file__).resolve().parents[1]
    res = root / "results" / f"task25z12_m50_microbench_{args.tag}.json"
    out = {"protocol": {
               "phase": "task25z12_m50_microbench",
               "purpose": "per-shape M=50 denoise GEMM kernel landscape "
                          "(eager cuBLAS vs torch.compile max-autotune), "
                          "profiling foundation absent ncu",
               "shapes": [list(s) for s in SHAPES],
               "rounds": args.rounds, "win": WIN, "warmup": WARMUP,
               "timing": "CUDA-event windows, paired rounds",
               "note": "isolated GEMM shapes from Task 25 v4 census; "
                       "M=768 = size-law control (Task 19 cuBLAS wins)"},
           "shapes": {}}
    res.write_text(json.dumps(out, indent=1))

    for name, M, K, N in SHAPES:
        out["shapes"][name] = _bench_shape(name, M, K, N, args.rounds,
                                           WIN, WARMUP)
        res.write_text(json.dumps(out, indent=1))

    # summary
    m50 = {k: v for k, v in out["shapes"].items()
           if k != "vision_ref_M768"}
    comp_wins = [k for k, v in m50.items() if v["winner"] == "compiled"]
    eager_wins = [k for k, v in m50.items() if v["winner"] == "eager"]
    tot_eager = sum(v["eager_ms_median"] for v in m50.values())
    tot_comp = sum(v["compiled_ms_median"] for v in m50.values())
    v768 = out["shapes"].get("vision_ref_M768", {})
    summary = {
        "m50_shapes_compiled_wins": comp_wins,
        "m50_shapes_eager_wins": eager_wins,
        "m50_total_eager_ms": round(tot_eager, 4),
        "m50_total_compiled_ms": round(tot_comp, 4),
        "m50_speedup": round(tot_eager / tot_comp, 3) if tot_comp else None,
        "m768_winner": v768.get("winner"),
        "m768_speedup": v768.get("speedup_compiled_vs_eager"),
    }
    if comp_wins and v768.get("winner") == "eager":
        summary["readout"] = (
            "SIZE_LAW_CONFIRMED_PER_SHAPE: the Triton-template (max-"
            "autotune) win is real and per-shape for the M=50 denoise "
            "GEMMs while cuBLAS wins the M=768 control => the win is the "
            "per-shape best-of mechanism, adoptable deterministically via "
            "the pin table / gate-constrained draw search; shapes where "
            "eager wins are not worth replacing")
    elif comp_wins:
        summary["readout"] = (
            "M50_COMPILED_WINS: compiled (Triton template) wins "
            f"{len(comp_wins)}/{len(m50)} M=50 shapes; size-law control "
            f"M=768 winner={v768.get('winner')}")
    else:
        summary["readout"] = (
            "M50_EAGER_WINS: eager (cuBLAS) wins all M=50 shapes in this "
            "isolated probe — the Task 25b win may depend on in-graph "
            "fusion (view/permute) absent here; inspect kernel names")
    out["summary"] = summary
    res.write_text(json.dumps(out, indent=1))
    print("SUMMARY:", json.dumps(summary, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())