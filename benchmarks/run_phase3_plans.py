#!/usr/bin/env python
"""Phase III sec 3/4/5 integration: run CompilePlans through the DETERMINISTIC compiler.

Proves the auto-generated specialized execution path (no hand-modified SmolVLA copies):
each plan is executed by ai_compiler.compiler.execute_plan, then measured for
cold-compile time, warm P50/P95, numerical diff vs official eager, peak memory, and
GPU kernel-launch count. The measured candidates are then passed to the Region Selector.

Plans (all: same model/weights/batch/noise/10 steps):
  p_eager           : nothing compiled (official path, stock DynamicCache)
  p_dynamo_base     : static cache + denoise reduce-overhead (no prefill compile)  ~41ms
  p_dynamo_prefill  : static cache + prefill(default) + denoise reduce-overhead     ~30ms
  p_ir_hoist        : + graph_passes=[loop_invariant_hoisting] on the real FX graph
  p_ir_hoist_base   : hoist, prefill not compiled (reproduces Phase-II IR ~45.84ms)
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path
import torch

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE)); sys.path.insert(0, str(_HERE.parent))
from run_smolvla import build_batch
from ai_compiler.plan import CompilePlan
from ai_compiler.compiler import execute_plan
from ai_compiler.region import Candidate, select


def load(ckpt, device):
    from lerobot.policies.smolvla import SmolVLAPolicy
    return SmolVLAPolicy.from_pretrained(ckpt).to(device).eval()


def count_kernels(run_fn):
    from torch.profiler import profile, ProfilerActivity
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        run_fn()
        torch.cuda.synchronize()
    n = 0
    for ev in prof.key_averages():
        if ev.self_device_time_total > 0:
            n += ev.count
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.environ.get("FLOWSPEC_CHECKPOINTS",
                    "/cluster/data/users/yjy/FlowSpec/checkpoints") + "/smolvla_base")
    ap.add_argument("--out", default=os.environ.get("FLOWSPEC_RESULTS",
                    "/cluster/data/users/yjy/FlowSpec/results") + "/phase3_plans.json")
    ap.add_argument("--warmup", type=int, default=4)
    ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--n-runs", type=int, default=1000,
                    help="deployment-scale run count for the Region Selector cost")
    ap.add_argument("--only", default="",
                    help="comma-separated plan names to run (default: all)")
    args = ap.parse_args()
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    g = torch.Generator().manual_seed(0); device = "cuda"
    assert torch.cuda.is_available(), "GPU node required"

    policy = load(args.ckpt, device); model = policy.model
    batch, noise = build_batch(policy, device, g)
    with torch.no_grad():
        ref = policy.predict_action_chunk(batch, noise=noise).float().cpu()
    print(f"[ref] official eager {tuple(ref.shape)} finite={torch.isfinite(ref).all().item()}")

    PLANS = {
        "p_eager":          {"cache": "none",
                             "prefill": {"compile": False, "mode": "default"},
                             "denoise": {"compile": False, "mode": "default",
                                         "cudagraph": False, "granularity": 1},
                             "graph_passes": []},
        "p_dynamo_base":    {"cache": "static_cache",
                             "prefill": {"compile": False, "mode": "default"},
                             "denoise": {"compile": True, "mode": "reduce-overhead",
                                         "cudagraph": True, "granularity": 1},
                             "graph_passes": []},
        "p_dynamo_prefill": {"cache": "static_cache",
                             "prefill": {"compile": True, "mode": "default"},
                             "denoise": {"compile": True, "mode": "reduce-overhead",
                                         "cudagraph": True, "granularity": 1},
                             "graph_passes": []},
        "p_ir_hoist_base":  {"cache": "static_cache",
                             "prefill": {"compile": False, "mode": "default"},
                             "denoise": {"compile": True, "mode": "reduce-overhead",
                                         "cudagraph": True, "granularity": 1},
                             "graph_passes": ["loop_invariant_hoisting"]},
        "p_ir_hoist":       {"cache": "static_cache",
                             "prefill": {"compile": True, "mode": "default"},
                             "denoise": {"compile": True, "mode": "reduce-overhead",
                                         "cudagraph": True, "granularity": 1},
                             "graph_passes": ["loop_invariant_hoisting"]},
    }

    only = {x.strip() for x in args.only.split(",") if x.strip()}
    results = {}
    for name, d in PLANS.items():
        if only and name not in only:
            continue
        plan = CompilePlan.from_dict(d, source="rules")
        probs = plan.validate()
        torch._dynamo.reset()
        torch.cuda.reset_peak_memory_stats()
        try:
            t0 = time.perf_counter()
            run_fn, report, cleanup = execute_plan(policy, batch, noise, plan)
            for _ in range(args.warmup):
                run_fn()
            torch.cuda.synchronize()
            cold_s = time.perf_counter() - t0

            ts = []
            for _ in range(args.iters):
                s = time.perf_counter(); run_fn(); torch.cuda.synchronize()
                ts.append((time.perf_counter() - s) * 1e3)
            ts.sort()
            p50, p95 = ts[len(ts)//2], ts[min(len(ts)-1, int(0.95*len(ts)))]

            with torch.no_grad():
                out = policy.predict_action_chunk(batch, noise=noise).float().cpu()
            diff = (out - ref).abs().max().item()
            finite = bool(torch.isfinite(out).all().item())
            peak = torch.cuda.max_memory_allocated() / 1e6
            kernels = count_kernels(run_fn)

            results[name] = {"plan": d, "cold_compile_s": round(cold_s, 2),
                             "p50_ms": round(p50, 3), "p95_ms": round(p95, 3),
                             "max_abs_diff": diff, "finite": finite,
                             "peak_mem_mb": round(peak, 1), "kernels": kernels,
                             "report": report, "plan_problems": probs}
            print(f"[{name}] p50={p50:.2f} p95={p95:.2f} diff={diff:.4f} "
                  f"finite={finite} cold={cold_s:.1f}s peak={peak:.0f}MB "
                  f"kk={kernels} strategy={report['regions']['denoise']['strategy']}")
        except Exception as e:
            import traceback; traceback.print_exc()
            results[name] = {"error": f"{type(e).__name__}: {str(e)[:400]}", "plan": d}
            print(f"[{name}] FAILED: {type(e).__name__}: {str(e)[:200]}")
        finally:
            try:
                cleanup()
            except Exception:
                pass
            torch._dynamo.reset()

    # --- Region Selector over the measured candidates ---------------------------
    cands = [Candidate(name=n, p50_ms=v["p50_ms"], max_abs_diff=v["max_abs_diff"],
                       finite=v.get("finite", False), compile_s=v.get("cold_compile_s", 0.0),
                       peak_mem_mb=v.get("peak_mem_mb", 0.0), kernels=v.get("kernels", 0))
             for n, v in results.items() if "p50_ms" in v]
    sel = {}
    for tag, md in (("no_gate", None), ("gate_0.01", 0.01), ("gate_0.03", 0.03)):
        best, ranking, problems = select(cands, n_runs=args.n_runs, max_diff=md)
        sel[tag] = {"best": best, "n_runs": args.n_runs, "max_diff": md,
                    "ranking": ranking, "problems": problems}
        print(f"[selector {tag}] best={best} ranking={ranking}")

    out = {"ref": {"shape": list(ref.shape)}, "n_runs_for_selector": args.n_runs,
           "results": results, "selector": sel}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False, default=float))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
