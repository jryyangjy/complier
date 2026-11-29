#!/usr/bin/env python
"""FlowSpec P6: final E2E performance + accuracy (latency-accuracy Pareto).

For a set of REAL compiler configs at the SAME dtype (bf16) and full 10 denoise steps
(no lower precision / fewer steps / fewer layers / weight change), measure:
  - E2E p50/p95 latency
  - numerics vs an eager reference: max-abs, MAE, RMSE
and report the latency-accuracy Pareto. Also re-measures the controlled baselines
(eager / inductor-default / FlowSpec-best) + ablations in one consistent run.
Usage: python benchmarks/p6_accuracy.py --out results/p6_accuracy.json
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from ai_compiler.plan import CompilePlan
from ai_compiler.compiler import execute_plan
from run_smolvla import build_batch

ROOT = Path(__file__).resolve().parents[1]
CKPT = "/cluster/data/users/yjy/FlowSpec/checkpoints/smolvla_base"

def _plan(**over):
    d = {"graph_passes": [], "prefill": {"scope": "eager"},
         "denoise": {"compile": True, "cudagraph": True, "mode": "reduce-overhead"},
         "cache": {"functionalize": "static_cache"}, "source": "rules"}
    d.update(over); return CompilePlan.from_dict(d)

CONFIGS = {
    "eager":             _plan(prefill={"scope": "eager"},
                               denoise={"compile": False, "cudagraph": False, "mode": "eager"},
                               cache={"functionalize": "none"}),
    "inductor_denoise":  _plan(prefill={"scope": "eager"}),
    "selective_prefill": _plan(prefill={"scope": "selective", "mode": "default"}),
    "flowspec_prefill":  _plan(prefill={"scope": "prefill", "mode": "default"}),
    "flowspec_full":     _plan(prefill={"scope": "full", "mode": "default"}),
}

@torch.inference_mode()
def measure(policy, batch, noise, plan, ref, warm=4, iters=30):
    torch.cuda.empty_cache(); torch.cuda.synchronize()
    run_fn, report, cleanup = execute_plan(policy, batch, noise, plan)
    for _ in range(warm): run_fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        s, e = torch.cuda.Event(True), torch.cuda.Event(True); s.record()
        out = run_fn(); e.record(); torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    finite = bool(torch.isfinite(out).all())
    outc = out.detach().cpu().float()
    o = (outc - ref.float()).abs()
    res = {"p50": round(sorted(ts)[len(ts)//2], 3), "p95": round(sorted(ts)[int(0.95*len(ts))], 3),
           "max_abs": round(float(o.max()), 6), "mae": round(float(o.mean()), 6),
           "rmse": round(float(torch.sqrt((outc-ref.float())**2).mean()), 6),
           "finite": finite,
           "peak_mem_mb": round(torch.cuda.max_memory_allocated()/1e6, 1),
           "report": {k: report[k] for k in ("regions",) if k in report}}
    cleanup(); torch.cuda.empty_cache(); return res

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=str(ROOT/"results"/"p6_accuracy.json")); args = ap.parse_args()
    torch.manual_seed(0); torch.cuda.manual_seed_all(0); g = torch.Generator().manual_seed(0)
    from lerobot.policies.smolvla import SmolVLAPolicy
    policy = SmolVLAPolicy.from_pretrained(CKPT).to("cuda"); policy.eval()
    print("device", torch.cuda.get_device_name(0), "num_steps", policy.config.num_steps)
    batch, noise = build_batch(policy, "cuda", g, B=1)
    with torch.no_grad(): ref = policy.predict_action_chunk(batch, noise=noise).cpu()
    out = {"device": torch.cuda.get_device_name(0), "B": 1, "steps": 10, "configs": {}}
    for name, plan in CONFIGS.items():
        try:
            r = measure(policy, batch, noise, plan, ref); out["configs"][name] = r
            print(f"{name:18s} p50={r['p50']} maxabs={r['max_abs']} mae={r['mae']} rmse={r['rmse']}")
        except Exception as ex:
            out["configs"][name] = {"error": f"{type(ex).__name__}: {str(ex)[:160]}"}
            print(f"{name:18s} ERR {ex}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2)); print("wrote", args.out)

if __name__ == "__main__":
    main()
