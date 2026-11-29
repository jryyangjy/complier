#!/usr/bin/env python
"""FlowSpec P2: joint prefill-scope x denoise-cudagraph-scope experiment.

Prefill scope: eager / embed / prefill / full / layerwise / selective.
Denoise cudagraph scope (separate axis): per-unit / grouped(G) / full-loop.
Uses execute_plan with auto-generated CompilePlans; measures cold-compile, p50/p95,
max-abs diff vs a shared eager reference, peak mem. No hand-modified model.

Usage: python benchmarks/run_phase4_regions.py [--only name,name ...]
"""
from __future__ import annotations
import argparse, json, statistics, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from ai_compiler.plan import CompilePlan
from ai_compiler.compiler import execute_plan
from run_smolvla import build_batch

def make(name, **over):
    d = {"graph_passes": [], "prefill": {}, "denoise": {"cudagraph": True, "mode": "reduce-overhead"},
         "cache": {"functionalize": "static_cache"}, "source": "ai-region"}
    d.update(over); return CompilePlan.from_dict(d)

PLANS = [
    make("baseline_prefill_perunit", prefill={"scope": "prefill", "mode": "default"}),
    make("embed_perunit",            prefill={"scope": "embed", "mode": "default"}),
    make("full_perunit",             prefill={"scope": "full", "mode": "default"}),
    make("prefill_fullloop",         prefill={"scope": "prefill", "mode": "default"},
         denoise={"cudagraph": True, "mode": "reduce-overhead", "cudagraph_scope": "full-loop"}),
    make("full_fullloop",            prefill={"scope": "full", "mode": "default"},
         denoise={"cudagraph": True, "mode": "reduce-overhead", "cudagraph_scope": "full-loop"}),
    make("prefill_grouped5",         prefill={"scope": "prefill", "mode": "default"},
         denoise={"cudagraph": True, "mode": "reduce-overhead", "cudagraph_scope": "grouped", "granularity": 5}),
    make("layerwise_perunit",        prefill={"scope": "layerwise", "mode": "default"}),
]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--only", default=""); ap.add_argument("--out", default=None); args = ap.parse_args()
    only = {x for x in args.only.split(",") if x}
    torch.manual_seed(0); torch.cuda.manual_seed_all(0); g = torch.Generator().manual_seed(0)
    from lerobot.policies.smolvla import SmolVLAPolicy
    ckpt = "/cluster/data/users/yjy/FlowSpec/checkpoints/smolvla_base"
    policy = SmolVLAPolicy.from_pretrained(ckpt).to("cuda"); policy.eval()
    batch, noise = build_batch(policy, "cuda", g)

    ref = {}
    with torch.no_grad():
        ref["out"] = policy.predict_action_chunk(batch, noise=noise).cpu()
    ref["peak"] = torch.cuda.max_memory_allocated() / 1e6

    results = []
    for plan in PLANS:
        if only and plan.source and not any(o in json.dumps(plan.to_dict()) for o in only):
            pass
        name = json.dumps(plan.to_dict())  # placeholder
        nm = PLANS and None
        results.append(_run_one(policy, batch, noise, plan, ref, only))

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, indent=2))
        print("wrote", args.out)
    for r in results:
        print(f"{r['name']:26s} p50={r.get('p50')} cold={r.get('cold_compile_s')} diff={r.get('max_abs_diff')} err={r.get('error')}")

def _run_one(policy, batch, noise, plan, ref, only):
    # derive a stable name
    pf = plan.prefill.scope or "default"; ds = plan.denoise.cudagraph_scope
    nm = f"{pf}_{ds}" + (f"g{plan.denoise.granularity}" if ds == "grouped" else "")
    if only and not any(o in nm for o in only):
        return {"name": nm, "skipped": True}
    res = {"name": nm, "prefill": pf, "denoise_cudagraph_scope": ds,
           "granularity": plan.denoise.granularity}
    try:
        torch.cuda.empty_cache(); torch.cuda.synchronize()
        t0 = time.perf_counter()
        run_fn, report, cleanup = execute_plan(policy, batch, noise, plan)
        torch.cuda.synchronize()
        res["cold_compile_s"] = round(time.perf_counter() - t0, 2)
        for _ in range(3): run_fn()
        torch.cuda.synchronize()
        times = []
        for _ in range(30):
            s, e = torch.cuda.Event(True), torch.cuda.Event(True); s.record()
            out = run_fn(); e.record(); torch.cuda.synchronize()
            times.append(s.elapsed_time(e))
        o = out.cpu()
        res["p50"] = round(sorted(times)[15], 3); res["p95"] = round(sorted(times)[28], 3)
        res["finite"] = bool(torch.isfinite(o).all()); res["max_abs_diff"] = float((o - ref["out"]).abs().max())
        res["peak_mem_mb"] = round(torch.cuda.max_memory_allocated() / 1e6, 1)
        res["report"] = report
        cleanup()
    except Exception as ex:
        res["error"] = f"{type(ex).__name__}: {str(ex)[:200]}"
    return res

if __name__ == "__main__":
    main()
