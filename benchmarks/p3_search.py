#!/usr/bin/env python
"""FlowSpec Phase V P3: feedback-driven compiler-search experiment (offline, bounded budget).

Extends the P5 one-shot AI decision to a lightweight OFFLINE feedback search over the
SAME unified 2x6x2 space as P2 (benchmarks/p2_multilevel.build_space, 24 candidates).
All strategies get the SAME evaluation budget K on the calibration workload (B=1/s10);
each spends real evaluations (compile + measure + numerical verification) and we record
best-so-far latency, gap-to-grid-best, invalid-candidate ratio, search wall time and
compile/setup overhead. NO test-workload information is ever fed to any strategy.

Strategies (--strategy):
  random          sample K candidates uniformly (fixed seed; no perf info)
  autotune        measure candidates in a fixed canonical order (no perf info; the
                  non-AI "just try stuff in order" baseline)
  profile_guided  rank candidates by the CALIBRATION historical perf (the same info the
                  AI gets) and evaluate the top-K; cached calibration results count as
                  known (their eval slot is still spent re-verifying on this run)
  ai              multi-round feedback search. The driver does NOT decide candidates:
                  --phase ai_eval reads configs/p3_ai_rounds/round_<R>.json (candidate
                  names, authored offline by the AI from results/p3_feedback/), evaluates
                  them, and appends results/p3_feedback/round_<R>.json (per-candidate
                  results + running best-so-far + invalid ratio). The AI authors the next
                  round from that feedback. Equal-budget accounting: sum of evaluated
                  candidates across rounds <= K.

Usage:
  python benchmarks/p3_search.py --phase search --strategy random --budget 4 --seed 0
  python benchmarks/p3_search.py --phase search --strategy profile_guided --budget 8
  python benchmarks/p3_search.py --phase ai_eval --round 1
Outputs: results/p3_<strategy>_b<K>.json / results/p3_feedback/round_<R>.json
"""
from __future__ import annotations
import argparse, json, random, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import torch
from p2_multilevel import build_space, measure, load_policy, DEFAULT_NAME, MAX_ABS_GATE
from run_smolvla import build_batch

ROOT = Path(__file__).resolve().parents[1]


def _load_cal():
    return json.loads((ROOT / "results" / "p2_calibration.json").read_text())


def enforce_budget(spent, new, total):
    """Phase VI: the evaluation budget is a HARD stop, not a warning. Returns the
    new spent total; raises SystemExit when this round would exceed the budget."""
    if spent + new > total:
        raise SystemExit(f"budget exhausted: {spent} spent + {new} new > {total}")
    return spent + new


def _grid_best(cal):
    """Best CORRECT calibration candidate over the full grid (the gap reference)."""
    ok = {n: r["p50"] for n, r in cal["historical_perf"].items()
          if "p50" in r and r.get("finite") and (r.get("max_abs_diff") or 0) <= MAX_ABS_GATE}
    return min(ok, key=ok.get), ok


def _canonical_order(space):
    """Fixed non-AI order: region axis outermost around the default, then kernel, then graph."""
    regions = ["full_perunit", "prefill_perunit", "prefill_fullloop", "full_fullloop",
               "denoise_only", "eager_all"]
    order = []
    for region in regions:
        for kernel in ("default", "triton_vision"):
            for gtag in ("no_hoist", "hoist"):
                name = f"{gtag}__{region}__{kernel}"
                if name in space:
                    order.append(name)
    return order


@torch.inference_mode()
def _eval_one(policy, batch, noise, plan, ref):
    """One evaluation: compile+install, measure, verify numerics. Returns a record."""
    t0 = time.perf_counter()
    try:
        r = measure(policy, batch, noise, plan, ref=ref)
        invalid = (not r["finite"]) or (r["max_abs_diff"] or 0) > MAX_ABS_GATE
        rec = {"status": "invalid" if invalid else "ok", **r}
    except Exception as ex:
        rec = {"status": "error", "error": f"{type(ex).__name__}: {str(ex)[:200]}"}
    rec["eval_seconds"] = round(time.perf_counter() - t0, 2)
    return rec


def _run_budgeted(policy, batch, noise, ref, space, order, cal_best, grid_best_ms,
                  budget, tag):
    """Evaluate `order` (list of candidate names) up to budget; best-so-far trace."""
    trace, evaluated = [], []
    for name in order[:budget]:
        plan = space[name]
        rec = _eval_one(policy, batch, noise, plan, ref)
        rec["candidate"] = name
        evaluated.append(name)
        oks = [t["p50"] for t in trace if t["status"] == "ok"]
        best_so_far = min(oks) if oks else None
        trace.append({**rec,
                      "best_so_far_ms": best_so_far,
                      "gap_to_grid_best_ms": (round(best_so_far - grid_best_ms, 3)
                                              if best_so_far else None)})
        print(f"[{tag}] eval {name:44s} {rec['status']:7s} "
              f"p50={rec.get('p50')} best_so_far={best_so_far}", flush=True)
    oks = [t for t in trace if t["status"] == "ok"]
    n_invalid = sum(1 for t in trace if t["status"] != "ok")
    best = min(oks, key=lambda t: t["p50"]) if oks else None
    return {"tag": tag, "budget": budget, "evaluated": evaluated,
            "best_candidate": best["candidate"] if best else None,
            "best_ms": best["p50"] if best else None,
            "gap_to_grid_best_ms": (round(best["p50"] - grid_best_ms, 3)
                                    if best else None),
            "invalid_ratio": round(n_invalid / len(trace), 3) if trace else None,
            "search_wall_s": round(sum(t["eval_seconds"] for t in trace), 1),
            "compile_overhead_s": round(sum(t.get("eval_seconds", 0) for t in trace), 1),
            "trace": trace}


def do_search(args):
    cal = _load_cal()
    space = build_space()
    grid_best_name, grid_best = _grid_best(cal)
    grid_best_ms = grid_best[grid_best_name]
    print(f"grid best (calibration): {grid_best_name} {grid_best_ms}ms", flush=True)
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    g = torch.Generator().manual_seed(0)
    policy = load_policy()
    batch, noise = build_batch(policy, "cuda", g, B=1)
    with torch.no_grad():
        ref = policy.predict_action_chunk(batch, noise=noise).cpu()

    strategy = args.strategy
    if strategy == "random":
        rng = random.Random(args.seed)
        names = list(space)
        rng.shuffle(names)
        order = names
    elif strategy == "autotune":
        order = _canonical_order(space)
    elif strategy == "profile_guided":
        hist = cal["historical_perf"]
        ranked = sorted((n for n in space if "p50" in hist.get(n, {})
                         and hist[n].get("finite")
                         and (hist[n].get("max_abs_diff") or 0) <= MAX_ABS_GATE),
                        key=lambda n: hist[n]["p50"])
        order = ranked
    else:
        raise SystemExit("use --phase ai_eval for the ai strategy")
    out = _run_budgeted(policy, batch, noise, ref, space, order, grid_best_name,
                        grid_best_ms, args.budget, f"{strategy}_b{args.budget}")
    out.update({"strategy": strategy, "budget": args.budget, "seed": args.seed,
                "grid_best_candidate": grid_best_name, "grid_best_ms": grid_best_ms,
                "workload": "calibration B=1 s10"})
    op = ROOT / "results" / f"p3_{strategy}_b{args.budget}.json"
    op.write_text(json.dumps(out, indent=2))
    print("wrote", op)


def do_ai_eval(args):
    """Evaluate one AI-authored round and append the feedback log."""
    fb_dir = ROOT / "results" / "p3_feedback"
    rounds_dir = ROOT / "configs" / "p3_ai_rounds"
    fb_dir.mkdir(parents=True, exist_ok=True)
    rfile = rounds_dir / f"round_{args.round}.json"
    spec = json.loads(rfile.read_text())
    names = spec["candidates"]
    cal = _load_cal()
    space = build_space()
    grid_best_name, grid_best = _grid_best(cal)
    grid_best_ms = grid_best[grid_best_name]
    # equal-budget accounting: total evaluated so far across rounds
    prev_files = sorted(fb_dir.glob("round_*.json"))
    spent = sum(len(json.loads(f.read_text()).get("evaluated", [])) for f in prev_files)
    enforce_budget(spent, len(names), args.total_budget)
    unknown = [n for n in names if n not in space]
    if unknown:
        raise SystemExit(f"unknown candidates in {rfile.name}: {unknown}")
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    g = torch.Generator().manual_seed(0)
    policy = load_policy()
    batch, noise = build_batch(policy, "cuda", g, B=1)
    with torch.no_grad():
        ref = policy.predict_action_chunk(batch, noise=noise).cpu()
    prev_best = None
    for f in prev_files:
        d = json.loads(f.read_text())
        if d.get("best_ms") is not None and (prev_best is None
                                             or d["best_ms"] < prev_best):
            prev_best = d["best_ms"]
    trace = []
    for name in names:
        rec = _eval_one(policy, batch, noise, space[name], ref)
        rec["candidate"] = name
        oks = [t["p50"] for t in trace
               if t["status"] == "ok" and t.get("p50")]
        running = min(oks + ([prev_best] if prev_best else [])) if (oks or prev_best) else None
        trace.append({**rec, "best_so_far_ms": running,
                      "gap_to_grid_best_ms": (round(running - grid_best_ms, 3)
                                              if running else None)})
        print(f"[ai_r{args.round}] eval {name:44s} {rec['status']:7s} "
              f"p50={rec.get('p50')} best_so_far={running}", flush=True)
    oks = [t for t in trace if t["status"] == "ok"]
    best = min(oks, key=lambda t: t["p50"]) if oks else None
    best_ms = min([best["p50"]] + ([prev_best] if prev_best else [])) if (best or prev_best) else None
    total_spent = spent + len(names)
    out = {"round": args.round, "rationale": spec.get("rationale", ""),
           "evaluated": names, "total_evaluated": total_spent,
           "total_budget": args.total_budget,
           "best_candidate": best["candidate"] if best else None,
           "best_ms": best_ms,
           "gap_to_grid_best_ms": (round(best_ms - grid_best_ms, 3)
                                   if best_ms else None),
           "invalid_ratio": (round(sum(1 for t in trace if t["status"] != "ok")
                                   / len(trace), 3) if trace else None),
           "search_wall_s": round(sum(t["eval_seconds"] for t in trace), 1),
           "grid_best_candidate": grid_best_name, "grid_best_ms": grid_best_ms,
           "trace": trace}
    op = fb_dir / f"round_{args.round}.json"
    op.write_text(json.dumps(out, indent=2))
    print("wrote", op)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["search", "ai_eval"])
    ap.add_argument("--strategy", default="random",
                    choices=["random", "autotune", "profile_guided"])
    ap.add_argument("--budget", type=int, default=4)
    ap.add_argument("--total-budget", type=int, default=16)
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    (do_search if args.phase == "search" else do_ai_eval)(args)


if __name__ == "__main__":
    main()