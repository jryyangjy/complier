#!/usr/bin/env python
"""FlowSpec Phase V P2: multi-level AI optimization over a UNIFIED executable space.

The three decision tiers are first-class CompilePlan dimensions (one space, no
artificially-fixed negative passes):
  graph  : [] | ["loop_invariant_hoisting"]           (legal, measured-negative pass)
  region : eager_all | denoise_only | prefill_perunit | full_perunit
           | prefill_fullloop | full_fullloop
  kernel : default (cuBLAS/addmm) | triton_vision (P1.3-tuned Triton GEMM, selective)

Phases (GPU):
  --phase calibration : measure the FULL 2x6x2 grid at B=1/s10 -> results/p2_calibration.json
                        (per-candidate p50/p95/numerics/peak-mem + explicit interaction
                        ablation summary: kernel effect per region, hoist effect per region,
                        both crossed). This grid IS the calibration perf context the AI arms
                        are authored from (offline, one-shot).
  --phase test        : at each test workload measure the full candidate space (=> measured
                        oracle) and each arm plan; report gap-to-best + numerics.
                        Arms: default, fixed_best_cal, profile_guided (deterministic, same
                        calibration info as the AI), ai_graph/ai_region/ai_kernel/ai_hybrid
                        (AI-authored scoped plans in configs/p2_plans/, scope-mask enforced
                        via ai_strategy.parse_plan), oracle (best-in-space at this workload).
                        Per-workload output: results/p2_test_B{B}_s{steps}.json so split
                        per-workload jobs never clobber each other.

Fairness: default = ([], full_perunit, default) — a sane config, no negative pass forced.
profile_guided sees the SAME calibration perf info as the AI arms. The AI is one-shot and
offline: it only ever sees the calibration context, never test results.

Usage:
  python benchmarks/p2_multilevel.py --phase calibration
  python benchmarks/p2_multilevel.py --phase test --workloads 2/10 --plans-dir configs/p2_plans
"""
from __future__ import annotations
import argparse, copy, json, statistics, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from ai_compiler import ai_strategy as ai
from ai_compiler.plan import CompilePlan
from ai_compiler.compiler import execute_plan
from ai_compiler.region import Candidate, Scenario, auto_select
from run_smolvla import build_batch

ROOT = Path(__file__).resolve().parents[1]
CKPT = "/cluster/data/users/yjy/FlowSpec/checkpoints/smolvla_base"

# ---------------------------------------------------------------- unified space
BASE_PLAN = {
    "graph_passes": [],
    "prefill": {"compile": True, "mode": "default", "scope": "full"},
    "denoise": {"compile": True, "mode": "reduce-overhead", "cudagraph": True,
                "granularity": 1, "cudagraph_scope": "per-unit"},
    "cache": {"functionalize": "static_cache"},
    "kernel_tier": "default",
    "source": "rules",
}
REGION_PRESETS = {
    "eager_all": {"prefill": {"scope": "eager"},
                  "denoise": {"compile": False, "cudagraph": False, "mode": "eager"},
                  "cache": {"functionalize": "none"}},
    "denoise_only": {"prefill": {"scope": "eager"}},
    "prefill_perunit": {"prefill": {"scope": "prefill", "mode": "default"}},
    "full_perunit": {"prefill": {"scope": "full", "mode": "default"}},
    "prefill_fullloop": {"prefill": {"scope": "prefill", "mode": "default"},
                         "denoise": {"compile": True, "cudagraph": True,
                                     "mode": "reduce-overhead",
                                     "cudagraph_scope": "full-loop"}},
    "full_fullloop": {"prefill": {"scope": "full", "mode": "default"},
                      "denoise": {"compile": True, "cudagraph": True,
                                  "mode": "reduce-overhead",
                                  "cudagraph_scope": "full-loop"}},
}
GRAPH_TAGS = {"no_hoist": [], "hoist": ["loop_invariant_hoisting"]}
KERNEL_TAGS = ("default", "triton_vision")
REGIONS = tuple(REGION_PRESETS)
MAX_ABS_GATE = 0.03          # correctness gate for candidate selection (P5-consistent)


def cand_name(graph_tag, region, kernel):
    return f"{graph_tag}__{region}__{kernel}"


def build_space():
    """The full 2x6x2 candidate space as validated CompilePlans (name-stable)."""
    space = {}
    for gtag, passes in GRAPH_TAGS.items():
        for region in REGIONS:
            for kernel in KERNEL_TAGS:
                d = copy.deepcopy(BASE_PLAN)
                d.update(copy.deepcopy(REGION_PRESETS[region]))
                d["graph_passes"] = list(passes)
                d["kernel_tier"] = kernel
                p = CompilePlan.from_dict(d)
                probs = p.validate()
                assert not probs, f"illegal candidate {gtag}/{region}/{kernel}: {probs}"
                space[cand_name(gtag, region, kernel)] = p
    return space


DEFAULT_NAME = cand_name("no_hoist", "full_perunit", "default")


# ---------------------------------------------------------------- measurement
@torch.inference_mode()
def measure(policy, batch, noise, plan, warm=4, iters=30, ref=None):
    torch.cuda.empty_cache(); torch.cuda.synchronize()
    run_fn, report, cleanup = execute_plan(policy, batch, noise, plan)
    for _ in range(warm):
        run_fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        s, e = torch.cuda.Event(True), torch.cuda.Event(True); s.record()
        out = run_fn(); e.record(); torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    o = out.detach().cpu().float(); xs = sorted(ts)
    r = {"p50": round(xs[len(xs) // 2], 3), "p95": round(xs[int(0.95 * len(xs))], 3),
         "finite": bool(torch.isfinite(o).all()),
         "max_abs_diff": (round(float((o - ref).abs().max()), 6)
                          if ref is not None else None),
         "mae": (round(float((o - ref).abs().mean()), 6) if ref is not None else None),
         "peak_mem_mb": round(torch.cuda.max_memory_allocated() / 1e6, 1),
         "kernel_tier": plan.kernel_tier,
         "patched_linears": (report.get("kernel_tier") or {}).get("patched")}
    cleanup(); torch.cuda.empty_cache()
    return r


def load_policy():
    from lerobot.policies.smolvla import SmolVLAPolicy
    p = SmolVLAPolicy.from_pretrained(CKPT).to("cuda"); p.eval(); return p


def _measure_many(policy, batch, noise, units, ref, reps, iters):
    """Multi-rep ROTATED measurement of (key, plan) units (P1.4-v2 protocol).

    Job 28398 showed same-plan spreads of 6.8-8.7ms (triton plans) vs 2.0-2.7ms
    (default plans) with single reps — larger than the lever effects themselves.
    Each rep walks the units in rotated order (transient node effects hit all units
    roughly equally); the summary is the per-median with min/max spread."""
    per = {k: [] for k, _ in units}
    umap = dict(units)
    for rep in range(reps):
        order = units[rep % len(units):] + units[:rep % len(units)]
        for k, _ in order:
            try:
                r = measure(policy, batch, noise, umap[k], ref=ref, iters=iters)
                per[k].append(r)
                print(f"rep{rep} {k:46s} p50={r['p50']:8.3f}", flush=True)
            except Exception as ex:
                per[k].append({"error": f"{type(ex).__name__}: {str(ex)[:160]}"})
                print(f"rep{rep} {k:46s} ERR {ex}", flush=True)
    out = {}
    for k, rs in per.items():
        oks = [r for r in rs if "p50" in r]
        if not oks:
            out[k] = rs[0] if rs else {"error": "not measured"}
            continue
        p50s = sorted(r["p50"] for r in oks)
        summ = {"p50": statistics.median(p50s),
                "p95": statistics.median([r["p95"] for r in oks]),
                "p50_min": p50s[0], "p50_max": p50s[-1],
                "reps_ok": len(oks), "reps": len(rs),
                "finite": all(r["finite"] for r in oks),
                "max_abs_diff": oks[0]["max_abs_diff"], "mae": oks[0]["mae"],
                "peak_mem_mb": max(r["peak_mem_mb"] for r in oks),
                "kernel_tier": oks[0]["kernel_tier"],
                "patched_linears": oks[0]["patched_linears"],
                "per_rep_p50": p50s}
        if len(oks) < len(rs):
            summ["errors"] = [r["error"] for r in rs if "error" in r]
        out[k] = summ
    return out


def _cal_region_times():
    """Real region times from the P1.1 profile when present; else TBD marker."""
    p = ROOT / "results" / "p1_kernel_profile.json"
    if p.exists():
        d = json.loads(p.read_text())
        rt = d.get("region_ms") or {}
        out = {"embed_prefix_ms": rt.get("embed_prefix_ms"),
               "prefill_vlmf_ms": rt.get("prefill_vlmf_ms"),
               "denoise_ms": rt.get("denoise_loop_total_ms")}
        if all(v is not None for v in out.values()):
            out["note"] = "P1.1 per-region wall times (B=1, s10)"
            return out
    return {"embed_prefix_ms": None, "prefill_vlmf_ms": None, "denoise_ms": None,
            "note": "TBD — rerun benchmarks/p1_kernel_profile.py"}


def _kernel_verdicts():
    from ai_compiler.kernel_patch import load_winning_configs
    w = load_winning_configs()
    return {f"N{nk[0]}_K{nk[1]}": {"config": v["config"], "source": v["source"],
                                   "kernel_ms": v["kernel_ms"],
                                   "cublas_bias_ms": v["cublas_bias_ms"],
                                   "speedup_vs_addmm": v["speedup_vs_addmm"]}
            for nk, v in sorted(w.items())}


# ---------------------------------------------------------------- calibration
def do_calibration(args):
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    g = torch.Generator().manual_seed(0)
    policy = load_policy()
    batch, noise = build_batch(policy, "cuda", g, B=1)
    with torch.no_grad():
        ref = policy.predict_action_chunk(batch, noise=noise).cpu()
    space = build_space()
    hist = {}
    for name, plan in space.items():
        try:
            hist[name] = measure(policy, batch, noise, plan, ref=ref,
                                 iters=args.iters)
            r = hist[name]
            print(f"cal {name:44s} p50={r['p50']:8.3f} diff={r['max_abs_diff']} "
                  f"patched={r['patched_linears']}", flush=True)
        except Exception as ex:
            hist[name] = {"error": f"{type(ex).__name__}: {str(ex)[:160]}"}
            print(f"cal {name:44s} ERR {ex}", flush=True)
    ctx = {
        "workload": "calibration B=1 steps=10",
        "device": torch.cuda.get_device_name(0),
        "capability": list(torch.cuda.get_device_capability(0)),
        "space": {"graph": list(GRAPH_TAGS), "region": list(REGIONS),
                  "kernel": list(KERNEL_TAGS)},
        "default_candidate": DEFAULT_NAME,
        "region_times": _cal_region_times(),
        "kernel_verdicts": _kernel_verdicts(),
        "legal_passes": ai.legal_pass_info(),
        "ir": {"fx_nodes_denoise": 2592, "cross_layers": 8},
        "historical_perf": hist,
        "interaction": interaction_summary(hist),
    }
    out = ROOT / "results" / "p2_calibration.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(ctx, indent=2))
    print("wrote", out)


def interaction_summary(hist):
    """Explicit cross-tier interaction ablation over the measured grid."""
    def p50(n):
        r = hist.get(n, {})
        return r.get("p50") if r.get("finite", False) else None
    inter = {}
    # kernel effect (default - triton, + means triton helps) per region x graph
    for gtag in GRAPH_TAGS:
        for region in REGIONS:
            a = p50(cand_name(gtag, region, "default"))
            b = p50(cand_name(gtag, region, "triton_vision"))
            if a and b:
                inter.setdefault("kernel_effect_ms", {})[f"{gtag}__{region}"] = \
                    round(a - b, 3)
    # hoist effect (no_hoist - hoist, + means hoisting helps) per region x kernel
    for region in REGIONS:
        for kernel in KERNEL_TAGS:
            a = p50(cand_name("no_hoist", region, kernel))
            b = p50(cand_name("hoist", region, kernel))
            if a and b:
                inter.setdefault("hoist_effect_ms", {})[f"{region}__{kernel}"] = \
                    round(a - b, 3)
    return inter


# ---------------------------------------------------------------- test
def _select_cal(cal):
    """Deterministic profile-guided pick from calibration (correctness-gated)."""
    cands = [Candidate(n, r["p50"], r.get("max_abs_diff") or 0.0, r.get("finite", True))
             for n, r in cal["historical_perf"].items()
             if "p50" in r and r.get("finite", True)
             and (r.get("max_abs_diff") or 0) <= MAX_ABS_GATE]
    if not cands:
        return None
    best, _, _ = auto_select(cands, Scenario.latency_bound(n_runs=1000,
                                                           max_diff=MAX_ABS_GATE))
    return best


def _arm_plans(args, space, cal):
    """Built-in arms + AI-authored scoped plans (scope-mask enforced)."""
    baseline = space[DEFAULT_NAME]
    arms = {a: space[DEFAULT_NAME] for a in ("default",)}
    best_cal = _select_cal(cal)
    if best_cal:
        arms["fixed_best_cal"] = space[best_cal]
        arms["profile_guided"] = space[best_cal]
    plans_dir = Path(args.plans_dir)
    arm_of_file = {"ai_graph": "ai-graph", "ai_region": "ai-region",
                   "ai_kernel": "ai-kernel", "ai_hybrid": "ai-full"}
    prov = {}
    if plans_dir.exists():
        for f in sorted(plans_dir.glob("*.json")):
            if f.name.startswith("_"):
                prov[f.stem] = json.loads(f.read_text())
                continue
            arm = arm_of_file.get(f.stem)
            if arm is None:
                print(f"WARNING: {f.name}: no arm mapping, skipped", flush=True)
                continue
            raw = json.loads(f.read_text())
            frag = {k: v for k, v in raw.items() if k != "_provenance"}
            try:
                arms[f.stem] = ai.parse_plan(frag, arm, baseline)
                print(f"arm {f.stem}: parsed via {arm} scope mask; "
                      f"plan={json.dumps(arms[f.stem].to_dict())}", flush=True)
            except ValueError as e:
                print(f"WARNING: {f.name}: illegal/out-of-scope plan: {e}", flush=True)
    return arms, best_cal, prov


def do_test(args):
    cal = json.loads((ROOT / "results" / "p2_calibration.json").read_text())
    space = build_space()
    arms, best_cal, prov = _arm_plans(args, space, cal)
    if best_cal is None:
        print("WARNING: no correct calibration candidate — fixed_best_cal/profile_guided absent")
    workloads = [tuple(map(int, w.split("/"))) for w in args.workloads.split(",")]
    policy = load_policy()
    tag = f"_{args.tag}" if args.tag else ""
    for B, steps in workloads:
        torch.manual_seed(0); torch.cuda.manual_seed_all(0)
        g = torch.Generator().manual_seed(0)
        batch, noise = build_batch(policy, "cuda", g, B=B)
        if steps != 10:
            policy.config.num_steps = steps
        with torch.no_grad():
            ref = policy.predict_action_chunk(batch, noise=noise).cpu()
        # candidate space at this workload -> measured oracle (multi-rep rotated)
        space_res = _measure_many(policy, batch, noise, list(space.items()), ref,
                                  args.reps, args.iters)
        ok = {n: r for n, r in space_res.items()
              if "p50" in r and r.get("finite")
              and (r.get("max_abs_diff") or 0) <= MAX_ABS_GATE}
        best = min(ok, key=lambda n: ok[n]["p50"]) if ok else None
        arms["oracle"] = space[best] if best else None
        arm_units = [(a, p) for a, p in arms.items() if p is not None]
        arm_res = _measure_many(policy, batch, noise, arm_units, ref,
                                args.reps, args.iters)
        for aname, aplan in arms.items():
            if aplan is None:
                arm_res[aname] = {"error": "no legal candidate to serve as oracle"}
            elif "p50" in arm_res.get(aname, {}):
                arm_res[aname]["gap_to_best_ms"] = (round(arm_res[aname]["p50"]
                                                          - ok[best]["p50"], 3)
                                                    if best else None)
        out = {"workload": f"B{B}_s{steps}",
               "protocol": {"reps": args.reps, "iters": args.iters,
                            "rotated_order": args.reps > 1},
               "best_in_space": best,
               "best_in_space_ms": ok.get(best, {}).get("p50") if best else None,
               "cal_best": best_cal,
               "candidate_space": space_res, "arms": arm_res}
        op = ROOT / "results" / f"p2_test{tag}_B{B}_s{steps}.json"
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(out, indent=2))
        print("wrote", op, flush=True)
        policy.config.num_steps = 10


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["calibration", "test"])
    ap.add_argument("--workloads", default="2/10,1/5,1/20")
    ap.add_argument("--plans-dir", default=str(ROOT / "configs" / "p2_plans"))
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--reps", type=int, default=1,
                    help="measurement rounds with rotated unit order; summary = median")
    ap.add_argument("--tag", default="",
                    help="output file tag, e.g. --tag v2 -> p2_test_v2_B1_s10.json")
    args = ap.parse_args()
    (do_calibration if args.phase == "calibration" else do_test)(args)


if __name__ == "__main__":
    main()