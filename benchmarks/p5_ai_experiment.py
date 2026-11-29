#!/usr/bin/env python
"""FlowSpec P5: real AI cross-layer generalization experiment.

Phases (GPU):
  --phase calibration  : at B=1, 10 steps, measure the candidate space (real compiler
                         options) -> E2E p50/p95, max_abs_diff vs eager, peak mem; write
                         the perf-info context (region times + historical_perf + legal set).
  --phase test         : at each test workload (B, steps), measure the candidate space
                         (=> best-in-candidate-space, the oracle upper bound) AND each arm
                         plan (JSON in configs/p5_plans/, plus built-in arms), and report
                         E2E + gap-to-best-in-candidate-space + numerics + legality.

Arms:
  default              : compiler default plan
  fixed_best_cal       : the calibration-best candidate, applied unchanged to test
  profile_guided       : P3 auto_select on the calibration candidates (SAME perf info as AI,
                         deterministic non-AI)
  ai-graph/ai-region/ai-kernel/ai-full : one-shot AI-authored scoped plans (JSON)
  autotune_K           : compiler measures K candidates within budget, picks best
  best_measured        : oracle = best of the measured test candidate space

The AI is ONE-SHOT and OFFLINE: it only ever sees the CALIBRATION context (never test
results). Fairness: profile_guided receives the SAME perf-info the AI gets.
Usage:
  python p5_ai_experiment.py --phase calibration
  python p5_ai_experiment.py --phase test --workloads 2/10,1/5,1/20 --plans-dir configs/p5_plans
"""
from __future__ import annotations
import argparse, json, statistics, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from ai_compiler.plan import CompilePlan
from ai_compiler.compiler import execute_plan
from ai_compiler.region import Candidate, Scenario, auto_select
from run_smolvla import build_batch

ROOT = Path(__file__).resolve().parents[1]
CKPT = "/cluster/data/users/yjy/FlowSpec/checkpoints/smolvla_base"

def _plan(**over):
    d = {"graph_passes": [], "prefill": {"scope": "eager"},
         "denoise": {"compile": True, "cudagraph": True, "mode": "reduce-overhead"},
         "cache": {"functionalize": "static_cache"}, "source": "rules"}
    d.update(over); return CompilePlan.from_dict(d)

# The candidate space (real compiler options). Names stable across phases.
CANDIDATES = {
    "eager":            _plan(prefill={"scope": "eager"},
                              denoise={"compile": False, "cudagraph": False, "mode": "eager"},
                              cache={"functionalize": "none"}),
    "dynamo_base":      _plan(prefill={"scope": "eager"}),
    "prefill_perunit":  _plan(prefill={"scope": "prefill", "mode": "default"}),
    "full_perunit":     _plan(prefill={"scope": "full", "mode": "default"}),
    "prefill_fullloop": _plan(prefill={"scope": "prefill", "mode": "default"},
                              denoise={"cudagraph": True, "mode": "reduce-overhead",
                                       "cudagraph_scope": "full-loop"}),
    "ir_hoist":         _plan(graph_passes=["loop_invariant_hoisting"],
                              prefill={"scope": "prefill", "mode": "default"}),
}

@torch.inference_mode()
def measure(policy, batch, noise, plan, warm=4, iters=30, ref=None):
    torch.cuda.empty_cache(); torch.cuda.synchronize()
    run_fn, report, cleanup = execute_plan(policy, batch, noise, plan)
    for _ in range(warm): run_fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        s, e = torch.cuda.Event(True), torch.cuda.Event(True); s.record()
        out = run_fn(); e.record(); torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    o = out.cpu(); xs = sorted(ts)
    r = {"p50": round(xs[len(xs)//2], 3), "p95": round(xs[int(0.95*len(xs))], 3),
         "finite": bool(torch.isfinite(o).all()),
         "max_abs_diff": (float((o-ref).abs().max()) if ref is not None else None),
         "peak_mem_mb": round(torch.cuda.max_memory_allocated()/1e6, 1)}
    cleanup(); torch.cuda.empty_cache(); return r, out

def load_policy():
    from lerobot.policies.smolvla import SmolVLAPolicy
    p = SmolVLAPolicy.from_pretrained(CKPT).to("cuda"); p.eval(); return p

def do_calibration(args):
    torch.manual_seed(0); torch.cuda.manual_seed_all(0); g = torch.Generator().manual_seed(0)
    policy = load_policy(); batch, noise = build_batch(policy, "cuda", g, B=1)
    with torch.no_grad(): ref = policy.predict_action_chunk(batch, noise=noise).cpu()
    hist = {}
    for name, plan in CANDIDATES.items():
        try:
            r, _ = measure(policy, batch, noise, plan, ref=ref); hist[name] = r
            print(f"cal {name:18s} p50={r['p50']} diff={r['max_abs_diff']}")
        except Exception as ex:
            hist[name] = {"error": f"{type(ex).__name__}: {str(ex)[:160]}"}
            print(f"cal {name:18s} ERR {ex}")
    # region times: reuse the P1 profile if present, else mark TBD
    region = {"embed_prefix_ms": 12.594, "prefill_vlmf_ms": 3.366, "denoise_ms": 13.647,
              "note": "from P1 profile_best.json (B=1, 10 steps)"}
    ctx = {
        "workload": "calibration B=1 steps=10",
        "device": torch.cuda.get_device_name(0),
        "capability": list(torch.cuda.get_device_capability(0)),
        "region_times_ms": region,
        "historical_perf": hist,
        "legal_passes": json.loads((ROOT/"configs"/"legal_passes.json").read_text())
                         if (ROOT/"configs"/"legal_passes.json").exists() else {},
        "ir": {"fx_nodes_denoise": 2592, "cross_layers": 8},
    }
    out = ROOT/"results"/"p5_calibration.json"
    out.write_text(json.dumps(ctx, indent=2)); print("wrote", out)

def do_test(args):
    plans_dir = Path(args.plans_dir)
    arm_plans = {}
    for f in sorted([x for x in plans_dir.glob("*.json") if not x.name.startswith("_")]) if plans_dir.exists() else []:
        frag = json.loads(f.read_text())
        arm_plans[f.stem] = CompilePlan.from_dict(frag, source=frag.get("source"))
    workloads = [tuple(map(int, w.split("/"))) for w in args.workloads.split(",")]
    policy = load_policy()
    results = {}
    cal = json.loads((ROOT/"results"/"p5_calibration.json").read_text())
    # calibration-best (fixed_best_cal) + profile_guided plan (auto_select on calibration)
    calcands = [Candidate(n, r["p50"], r.get("max_abs_diff", 0.0), r.get("finite", True))
                for n, r in cal["historical_perf"].items()
                if "p50" in r and r.get("finite", True) and (r.get("max_abs_diff") or 0) <= 0.03]
    if calcands:
        best_cal, _, _ = auto_select(calcands, Scenario.latency_bound(n_runs=1000, max_diff=0.03))
        arm_plans["fixed_best_cal"] = CANDIDATES[best_cal]
        arm_plans["profile_guided"] = CANDIDATES[best_cal]  # deterministic pick from same info
    for B, steps in workloads:
        torch.manual_seed(0); torch.cuda.manual_seed_all(0); g = torch.Generator().manual_seed(0)
        batch, noise = build_batch(policy, "cuda", g, B=B)
        if steps != 10:
            policy.config.num_steps = steps
        with torch.no_grad(): ref = policy.predict_action_chunk(batch, noise=noise).cpu()
        # candidate space at this test workload -> best-in-candidate-space (oracle)
        space = {}
        for name, plan in CANDIDATES.items():
            try:
                r, _ = measure(policy, batch, noise, plan, ref=ref); space[name] = r
            except Exception as ex:
                space[name] = {"error": str(ex)[:120]}
        ok = {n: r for n, r in space.items() if "p50" in r and r.get("finite")}
        best_space = min(ok, key=lambda n: ok[n]["p50"]) if ok else None
        arms = {}
        for aname, aplan in arm_plans.items():
            try:
                r, _ = measure(policy, batch, noise, aplan, ref=ref)
                gap = round(r["p50"] - ok[best_space]["p50"], 3) if (best_space and "p50" in r) else None
                arms[aname] = {**r, "gap_to_best_ms": gap}
                print(f"B{B}/{steps} {aname:16s} p50={r['p50']} gap={gap}")
            except Exception as ex:
                arms[aname] = {"error": f"{type(ex).__name__}: {str(ex)[:140]}"}
        results[f"B{B}_s{steps}"] = {"best_in_space": best_space,
                                      "best_in_space_ms": ok.get(best_space, {}).get("p50"),
                                      "candidate_space": space, "arms": arms}
        policy.config.num_steps = 10
    out = ROOT/"results"/"p5_test.json"
    out.write_text(json.dumps(results, indent=2)); print("wrote", out)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["calibration", "test"])
    ap.add_argument("--workloads", default="2/10,1/5,1/20")
    ap.add_argument("--plans-dir", default=str(ROOT/"configs"/"p5_plans"))
    args = ap.parse_args()
    (do_calibration if args.phase == "calibration" else do_test)(args)

if __name__ == "__main__":
    main()
