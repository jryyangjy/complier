"""Task 25z15 — pinned-A4 capstone: latency + fusion-structure confirmation.

25l (t25l2, re-verified by job 29772 as t25l3) established the B=1
DETERMINISTIC system: A4 max-autotune table (t25jA4) pinned through the
PRODUCTION plan path (CompilePlan.autotune_pin -> execute_plan), gate
pass, bit-identical replays, zero misses. 25z14 established that native
max-autotune wins -0.903ms GPU via 7 triton_tem_fused kernels (o_proj +
4 attention bmm + 2 addmm), and the offline A4 analysis (§10.45) showed
the table's 7 Triton template winners map 1:1 to those 7 kernels.

What is STILL unmeasured: the PINNED system's own steady-state latency
and its actual kernel census. The pin forces autotune selection, but
only a census proves the 7 tem_fused kernels materialize in the pinned
install (fusion structure preserved under pinning), and only latency
measurement proves the -0.9ms-class win survives the production path.

Arms (B=1 = M=50 protocol, paired, in-process with cleanup between):
  base : denoise.mode=reduce-overhead, no pin (the B0-class reference)
  pin  : denoise.mode=max-autotune + autotune_pin=A4 table (production)

Per arm: install_s; steady-state latency (>=10 warmup, 60 iters, CUDA
events: P50/P95/mean/std/min); FULL kernel-name census (25z14 protocol:
3 warmup, 2 profiled iters); peak alloc/reserved memory; obs-A max_abs
vs eager reference (sanity only — the gate verdict belongs to 25l).

Readout: (1) tem_fused distinct/launches in the pin arm (expect 7 /
~500); (2) pin-vs-base latency delta (expect ~-0.9ms class); (3) pin
final_stats zero misses.

Results -> results/task25z15_pinned_capstone_{tag}.json
Env: TORCHINDUCTOR_FX_GRAPH_CACHE=0 (25l protocol).
"""
from __future__ import annotations
import argparse, gc, json, os, statistics, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import torch
from p2_multilevel import load_policy
from run_smolvla import build_batch
from ai_compiler.plan import CompilePlan
from ai_compiler.compiler import execute_plan
from task25z14_fusion_products import _plan, _kernel_census, _artifacts_root

ROOT = Path(__file__).resolve().parents[1]
A4_TABLE = str(ROOT / "results" / "autotune_pin_denoise_t25jA4.json")
WARMUP, ITERS = 10, 60


def _latency(predict_fn, b, n):
    """Steady-state latency: >=WARMUP warmup then ITERS CUDA-event iters."""
    for _ in range(WARMUP):
        predict_fn(b, noise=n)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    ts = []
    for _ in range(ITERS):
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record()
        predict_fn(b, noise=n)
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    ts_sorted = sorted(ts)
    return {
        "warmup": WARMUP, "iters": ITERS,
        "p50_ms": round(ts_sorted[len(ts_sorted) // 2], 3),
        "p95_ms": round(ts_sorted[int(len(ts_sorted) * 0.95) - 1], 3),
        "mean_ms": round(statistics.fmean(ts), 3),
        "std_ms": round(statistics.pstdev(ts), 3),
        "min_ms": round(ts_sorted[0], 3),
        "peak_alloc_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1),
        "peak_reserved_mb": round(torch.cuda.max_memory_reserved() / 2**20, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="t25z15")
    args = ap.parse_args()
    assert torch.cuda.is_available(), "GPU node required"
    assert os.environ.get("TORCHINDUCTOR_FX_GRAPH_CACHE") == "0"
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    print(f"hostname: {os.uname().nodename}", flush=True)

    policy = load_policy()
    g = torch.Generator().manual_seed(1000)
    b, n = build_batch(policy, "cuda", g, B=1)
    with torch.inference_mode():
        ref = policy.predict_action_chunk(b, noise=n).cpu().clone()

    out = {"protocol": {
               "phase": "task25z15_pinned_capstone", "batch": 1,
               "question": "does the PINNED A4 system (production plan "
                           "path) materialize the 7 tem_fused kernels and "
                           "keep the ~-0.9ms-class win vs base?",
               "table": A4_TABLE, "latency": f"{WARMUP} warmup + {ITERS} "
               "iters CUDA events", "fx_graph_cache": "0 (forced)"},
           "arms": {}}

    tdir = _artifacts_root() / "task25z15" / "traces"
    tdir.mkdir(parents=True, exist_ok=True)

    import torch._functorch.aot_autograd as aot_mod
    import itertools
    orig_counter = aot_mod.AOT_COUNTER

    # 25l production path: autotune_pin as a plan field (from_dict)
    pin_dict = {
        "graph_passes": ["per_request_licm", "fuse_shared_input_linears"],
        "prefill": {"compile": True, "mode": "reduce-overhead",
                    "scope": "prefill", "vision": "cg_consolidated",
                    "kv_clone": False},
        "denoise": {"compile": True, "mode": "max-autotune",
                    "cudagraph": True, "granularity": 1,
                    "cudagraph_scope": "per-unit"},
        "cache": "static_cache", "kernel_tier": "default",
        "source": "rules", "mark_step_begin": True,
        "fp32_precision": "high",
        "vision_batch_cameras": True,
        "attention_qk_dtype": "bf16",
        "autotune_pin": A4_TABLE}
    pin_plan = CompilePlan.from_dict(pin_dict)
    assert not pin_plan.validate()
    assert pin_plan.autotune_pin == A4_TABLE
    base_plan = _plan("reduce-overhead")

    for aname, mode, plan in (("base", "reduce-overhead", base_plan),
                              ("pin", "max-autotune", pin_plan)):
        aot_mod.AOT_COUNTER = itertools.count(0)
        rec = {"mode": mode, "autotune_pin": bool(plan.autotune_pin)}
        t0 = time.perf_counter()
        try:
            with torch.inference_mode():
                _s, report, cleanup = execute_plan(policy, b, n, plan)
                rec["install_s"] = round(time.perf_counter() - t0, 1)
                if report.get("autotune_pin"):
                    fs = report["autotune_pin"].get("final_stats", {})
                    rec["pin_final_stats"] = {k: fs.get(k) for k in
                                              ("lookups", "hits", "misses",
                                               "rebmk", "pw_lookups",
                                               "pw_hits", "pw_freeze")}
                with torch.inference_mode():
                    o = policy.predict_action_chunk(b, noise=n).cpu()
                    rec["obsA_max_abs"] = round(
                        (o - ref).abs().max().item(), 6)
                    rec["finite"] = bool(torch.isfinite(o).all())
                rec["latency"] = _latency(policy.predict_action_chunk, b, n)
                rec["census"] = _kernel_census(
                    policy.predict_action_chunk, b, n,
                    tdir / f"{aname}.json")
                cleanup()
        except Exception as e:
            import traceback; traceback.print_exc()
            rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
            try:
                cleanup()
            except Exception:
                pass
        finally:
            gc.collect(); torch.cuda.empty_cache()
        out["arms"][aname] = rec
        c = rec.get("census", {})
        print(f"[t25z15 {aname}] install_s={rec.get('install_s')} "
              f"lat_p50={rec.get('latency', {}).get('p50_ms')} "
              f"launches={c.get('kernel_launches_per_predict')} "
              f"gpu_ms={c.get('kernel_gpu_ms_per_predict')} "
              f"err={rec.get('error')}", flush=True)
    aot_mod.AOT_COUNTER = orig_counter

    # ---- readout ---------------------------------------------------------
    bc = out["arms"].get("base", {}).get("census", {})
    pc = out["arms"].get("pin", {}).get("census", {})
    bl = out["arms"].get("base", {}).get("latency", {})
    pl = out["arms"].get("pin", {}).get("latency", {})
    out["readout"] = {
        "tem_fused_pin": {
            "distinct": pc.get("patterns", {}).get("tem_fused", {})
                        .get("distinct_names", 0),
            "launches": pc.get("patterns", {}).get("tem_fused", {})
                        .get("launches", 0),
            "kernels": pc.get("tem_fused_kernels", [])},
        "latency_delta_p50_ms": round(pl.get("p50_ms", 0)
                                      - bl.get("p50_ms", 0), 3),
        "gpu_ms_delta": round(pc.get("kernel_gpu_ms_per_predict", 0)
                              - bc.get("kernel_gpu_ms_per_predict", 0), 3),
        "pin_zero_misses": out["arms"].get("pin", {})
                           .get("pin_final_stats", {}).get("misses") == 0,
    }
    op_path = ROOT / "results" / f"task25z15_pinned_capstone_{args.tag}.json"
    op_path.parent.mkdir(parents=True, exist_ok=True)
    op_path.write_text(json.dumps(out, indent=1, default=str))
    print("[t25z15] readout:", json.dumps(
        {k: v for k, v in out["readout"].items() if k != "tem_fused_pin"},
        indent=1))
    print("[t25z15] tem_fused in pin arm:", json.dumps(
        out["readout"]["tem_fused_pin"], indent=1))
    print("wrote", op_path)


if __name__ == "__main__":
    main()