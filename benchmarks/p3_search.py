#!/usr/bin/env python
"""FlowSpec Phase VI Task 8: LEAK-FREE AI compilation search over an UNKNOWN space.

Replaces the Phase-V P3 prototype, which had two disqualifying defects:
  (1) it searched on the CALIBRATION workload while also handing every strategy the
      FULL calibration grid as "prior" — so the answer was in the prior and nothing
      was actually searched;
  (2) it wrote `grid_best_candidate` / `grid_best_ms` / `gap_to_grid_best_ms` into the
      AI feedback file, so the "feedback-driven" AI could simply copy the oracle.

This rewrite makes the space genuinely UNKNOWN and the search leak-free:

  * TARGET workload (default B=2 steps=10 — the converged-variance family per §10.3)
    is where the search happens. Its ground truth is HIDDEN from every strategy.
  * The calibration grid (B=1/s10) is a DIFFERENT workload and is used only as a
    transfer prior (the legitimate "profile" in profile-guided optimization). It is
    not the answer for the target.
  * ORACLE = the full target space measured once (multi-rep median, fingerprint-dedup,
    correctness-gated). It is computed for REPORTING ONLY and never enters any
    strategy context or feedback. `_assert_no_leak` is a runtime safety net that walks
    every AI-visible structure and raises if an oracle-bearing key appears.
  * Feedback for the iterative AI is limited to candidates IT evaluated on the target
    (plus its own best-so-far) — never the unmeasured space, never the oracle.

Comparators (--strategy / --phase):
  random          K uniformly-random candidates (fixed seed; no perf info)
  profile_guided  rank the space by the CALIBRATION prior (correctness-gated), evaluate
                  the top-K on the target (transfer prior, not the target's answer)
  coordinate      greedy coordinate descent over the graph/region/kernel axes, evaluated
                  on the target (adaptive)
  ai_oneshot      the AI (Qwen Code, per the _provenance convention) authors ONE plan
                  from the static context (calibration prior + structure + legality +
                  region times + hardware + kernel verdicts); no target feedback
  ai_feedback     multi-round AI feedback search: author round R from the static context
                  + the target results of rounds < R; evaluate; repeat within budget
  oracle          the measured target best (evaluator-only reference; never a strategy)

Budgets 1/4/8/16 are read off the SAME trajectory (best-so-far after eval #k), so one
run per strategy yields the whole search-efficiency curve. Every evaluation is a real
compile+measure+verify (the search cost); the oracle is multi-rep for a stable
reference, strategies are single-rep (realistic noisy search feedback — the asymmetry
is documented in the report).

Phases:
  oracle     measure the full target space -> results/task8_oracle_<wl>.json  (GPU)
  search     run random/profile_guided/coordinate -> results/task8_<strat>_<wl>.json (GPU)
  ai_prompt  render + save the exact prompt for AI round R (oneshot | 0..N) (CPU/login)
  ai_eval    evaluate the AI-authored configs/task8_ai/<round>.json, write feedback +
             parsed plans -> results/task8_feedback/round_<round>.json            (GPU)
  report     combine oracle + strategies + AI rounds -> results/task8_report_<wl>.json

Usage:
  python benchmarks/p3_search.py --phase oracle --workload 2/10 --reps 3 --iters 30
  python benchmarks/p3_search.py --phase search --strategy random --budget 16 --workload 2/10
  python benchmarks/p3_search.py --phase search --strategy coordinate --budget 16
  python benchmarks/p3_search.py --phase ai_prompt --round oneshot
  python benchmarks/p3_search.py --phase ai_eval --round oneshot --total-budget 1
  python benchmarks/p3_search.py --phase ai_prompt --round 0
  python benchmarks/p3_search.py --phase ai_eval --round 0 --total-budget 16
  python benchmarks/p3_search.py --phase report --workload 2/10
"""
from __future__ import annotations
import argparse, json, random, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import torch
from p2_multilevel import (build_space, measure, load_policy, DEFAULT_NAME,
                           MAX_ABS_GATE, _measure_many, group_by_fingerprint,
                           GRAPH_TAGS, REGIONS, KERNEL_TAGS)
from run_smolvla import build_batch

ROOT = Path(__file__).resolve().parents[1]
BUDGETS = [1, 4, 8, 16]
AXES = ["region", "kernel", "graph"]          # coordinate-descent axis cycle
AI_ROUNDS_DIR = ROOT / "configs" / "task8_ai"
FB_DIR = ROOT / "results" / "task8_feedback"
PROMPT_DIR = ROOT / "results" / "task8_ai_prompts"


def _fb_stem(rnd: str) -> str:
    """Canonical feedback-file stem for a round id. Accepts both conventions
    ('3' and 'round_3') and normalizes to 'round_3' ('oneshot' stays as-is),
    so a feedback round never produces a double-prefixed 'round_round_3'."""
    if rnd == "oneshot":
        return "oneshot"
    return rnd if rnd.startswith("round_") else f"round_{rnd}"

# Keys that must NEVER appear in any strategy/AI-visible structure (leak safety net).
FORBIDDEN_KEYS = {"grid_best_candidate", "grid_best_ms", "gap_to_grid_best_ms",
                  "oracle", "oracle_best", "oracle_best_ms", "target_oracle",
                  "target_best_candidate", "target_best_ms", "gap_to_best"}


# ------------------------------------------------------------------ budget (tested)
def enforce_budget(spent, new, total):
    """Phase VI: the evaluation budget is a HARD stop, not a warning. Returns the
    new spent total; raises SystemExit when this round would exceed the budget."""
    if spent + new > total:
        raise SystemExit(f"budget exhausted: {spent} spent + {new} new > {total}")
    return spent + new


# ------------------------------------------------------------------ space helpers
def _load_cal():
    return json.loads((ROOT / "results" / "p2_calibration.json").read_text())


def _wl_tag(args):
    B, steps = (int(x) for x in args.workload.split("/"))
    return f"B{B}_s{steps}"


def _parse_axes(name):
    """'no_hoist__full_perunit__default' -> (graph, region, kernel). Region names use
    SINGLE underscores, so the DOUBLE-underscore split is unambiguous."""
    g, r, k = name.split("__")
    return g, r, k


def _with_axis(name, axis, value):
    g, r, k = _parse_axes(name)
    cur = {"graph": g, "region": r, "kernel": k}
    cur[axis] = value
    return f"{cur['graph']}__{cur['region']}__{cur['kernel']}"


def _cal_prior(cal):
    """Correctness-gated calibration history = the TRANSFER prior (a different
    workload). {name: {p50, max_abs_diff, finite}}."""
    out = {}
    for n, r in cal.get("historical_perf", {}).items():
        if "p50" in r and r.get("finite") and (r.get("max_abs_diff") or 0) <= MAX_ABS_GATE:
            out[n] = {"p50": r["p50"], "max_abs_diff": r.get("max_abs_diff"),
                      "finite": True}
    return out


def _cal_ranking(cal):
    prior = _cal_prior(cal)
    return sorted(prior, key=lambda n: prior[n]["p50"])


# ------------------------------------------------------------------ leak audit
def _assert_no_leak(obj, where=""):
    """Runtime safety net: walk any structure that will be shown to a strategy/AI and
    raise if an oracle-bearing key appears. By construction the context/feedback never
    include these; this makes the guarantee executable, not aspirational."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in FORBIDDEN_KEYS:
                raise AssertionError(f"LEAK: forbidden key '{k}' in {where}")
            _assert_no_leak(v, f"{where}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_no_leak(v, f"{where}[{i}]")


# ------------------------------------------------------------------ AI context
def _build_context(cal, space, wl_tag, feedback_so_far=None):
    """The static + feedback context the AI reasons over. Contains the calibration
    TRANSFER prior (a different workload) and the space structure, but NEVER the
    target workload's measurements. `feedback_so_far` (target results of candidates the
    AI itself evaluated in earlier rounds) is the only target information allowed."""
    prior = _cal_prior(cal)
    ctx = {
        "task": ("Choose compilation-strategy candidates for the TARGET workload below "
                 "to minimize steady-state latency. You may only learn the target's "
                 "latency for candidates YOU evaluate; the full target landscape and "
                 "its best are hidden."),
        "target_workload": wl_tag + " (converged-variance family)",
        "space": {"graph": list(GRAPH_TAGS), "region": list(REGIONS),
                  "kernel": list(KERNEL_TAGS)},
        "candidate_names": sorted(space),
        "default_candidate": DEFAULT_NAME,
        "hardware": {"gpu": cal.get("device"), "sm": cal.get("capability")},
        "region_times_ms": cal.get("region_times"),
        "kernel_verdicts": cal.get("kernel_verdicts"),
        "legal_passes": cal.get("legal_passes"),
        "interaction_ablation_on_calibration": cal.get("interaction"),
        "calibration_history_B1_s10_TRANSFER_PRIOR": prior,
        "target_feedback_so_far": feedback_so_far or [],
    }
    _assert_no_leak(ctx, "ai_context")     # must pass or we have a leak
    return ctx


def _render_prompt(ctx, mode, budget):
    lines = [
        "You are the search driver for an application-specific VLA inference compiler.",
        f"MODE = {mode}. Evaluation budget on the target workload = {budget} compile+measure calls.",
        "",
        "DECISION: output a JSON object. For oneshot: {\"plan\": <CompilePlan fragment>, "
        "\"rationale\": \"...\"}. For a feedback round: {\"candidates\": [<candidate "
        "names>], \"rationale\": \"...\"} (you propose the NEXT candidates to evaluate; "
        "they must be drawn from candidate_names and not already in "
        "target_feedback_so_far unless you want to re-measure).",
        "",
        "The calibration history is a DIFFERENT workload (transfer prior). The target "
        "workload's true landscape and best are HIDDEN — you only see target results for "
        "candidates you have evaluated.",
        "",
        "CONTEXT (real, measured):",
        json.dumps(ctx, indent=2, ensure_ascii=False, default=str),
        "",
        "Output ONLY the JSON object.",
    ]
    return "\n".join(lines)


# ------------------------------------------------------------------ measurement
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


_SETUP_CACHE = {}


def _setup_target(args):
    """Load policy + build the target workload batch + eager numeric reference.
    Cached per workload so a `suite` run (oracle + several strategies in one process)
    loads the policy only once."""
    key = args.workload
    if key in _SETUP_CACHE:
        return _SETUP_CACHE[key]
    B, steps = (int(x) for x in args.workload.split("/"))
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    g = torch.Generator().manual_seed(0)
    policy = load_policy()
    if steps != 10:
        policy.config.num_steps = steps
    batch, noise = build_batch(policy, "cuda", g, B=B)
    with torch.no_grad():
        ref = policy.predict_action_chunk(batch, noise=noise).cpu()
    _SETUP_CACHE[key] = (policy, batch, noise, ref)
    return _SETUP_CACHE[key]


def _trace_entry(rec, name, cum, trace):
    # best_so_far_ms = best-so-far AFTER this eval (includes the current rec;
    # `trace` here holds only the PREVIOUS entries — caller appends after).
    oks = [t["p50"] for t in trace if t["status"] == "ok" and t.get("p50") is not None]
    if rec.get("status") == "ok" and rec.get("p50") is not None:
        oks.append(rec["p50"])
    best = min(oks) if oks else None
    return {"candidate": name, "cum_evals": cum, **rec, "best_so_far_ms": best}


def _readoff(trace):
    """best-so-far after eval #k, for k in BUDGETS (read off the SAME trajectory).
    Budget k INCLUDES eval #k. Derived from the raw per-eval data (status/p50),
    not from the derived best_so_far_ms field, so it stays correct even if a
    result file was written by an older (off-by-one) version."""
    out = {}
    for b in BUDGETS:
        oks = [t["p50"] for t in trace[:b]
               if t.get("status") == "ok" and t.get("p50") is not None]
        out[str(b)] = round(min(oks), 3) if oks else None
    return out


# ------------------------------------------------------------------ phase: oracle
def do_oracle(args):
    """Measure the FULL target space (multi-rep, fingerprint-dedup, correctness-gated).
    This is the evaluator-only ground truth; it is NEVER fed to a strategy."""
    assert torch.cuda.is_available(), "GPU node required"
    space = build_space()
    policy, batch, noise, ref = _setup_target(args)
    anchor_fp = space[DEFAULT_NAME].execution_fingerprint()
    res, drift, env = _measure_many(policy, batch, noise, list(space.items()), ref,
                                    args.reps, args.iters, anchor_fp=anchor_fp)
    ok = {n: r for n, r in res.items()
          if "p50" in r and r.get("finite") and (r.get("max_abs_diff") or 0) <= MAX_ABS_GATE}
    best = min(ok, key=lambda n: ok[n]["p50"]) if ok else None
    out = {"phase": "oracle", "role": "evaluator-only ground truth (never shown to strategies)",
           "workload": args.workload, "wl_tag": _wl_tag(args),
           "reps": args.reps, "iters": args.iters, "fingerprint_dedup": True,
           "anchor_drift": drift, "env": env,
           "correct": sorted(ok),
           "best_candidate": best, "best_ms": ok[best]["p50"] if best else None,
           "per_candidate": {n: {"p50": r.get("p50"), "max_abs_diff": r.get("max_abs_diff"),
                                 "finite": r.get("finite"), "reps_ok": r.get("reps_ok"),
                                 "per_rep_p50_raw": r.get("per_rep_p50_raw")}
                             for n, r in res.items()}}
    op = ROOT / "results" / f"task8_oracle_{_wl_tag(args)}.json"
    op.write_text(json.dumps(out, indent=2))
    print("oracle best:", best, ok[best]["p50"] if best else None, "ms; wrote", op)


# ------------------------------------------------------------------ phase: search
def _run_budgeted(policy, batch, noise, ref, space, order, budget, tag):
    """Evaluate a PRE-COMPUTED order (random / profile_guided) up to budget."""
    trace = []
    for name in order[:budget]:
        rec = _eval_one(policy, batch, noise, space[name], ref)
        trace.append(_trace_entry(rec, name, len(trace) + 1, trace))
        print(f"[{tag}] eval {name:44s} {rec['status']:7s} "
              f"p50={rec.get('p50')} best_so_far={trace[-1]['best_so_far_ms']}", flush=True)
    return trace


def _run_coordinate(policy, batch, noise, ref, space, budget, tag):
    """Greedy coordinate descent over graph/region/kernel, evaluated on the target.
    Adaptive: the next axis's variants depend on the current best (measured)."""
    trace = []
    current = DEFAULT_NAME
    axis_i = 0
    spent = 0
    evaluated = {current}
    while spent < budget:
        axis = AXES[axis_i % len(AXES)]
        variants = [n for n in space
                    if n != current and n not in evaluated
                    and _differs_only_in(n, current, axis)]
        if not variants:
            axis_i += 1
            if axis_i > 3 * len(AXES):        # no progress in a full cycle
                break
            continue
        # evaluate this axis's variants one at a time, tracking the best on this axis
        axis_best, axis_best_p50 = current, _p50_of(trace, current)
        for v in variants:
            if spent >= budget:
                break
            rec = _eval_one(policy, batch, noise, space[v], ref)
            trace.append(_trace_entry(rec, v, spent + 1, trace))
            evaluated.add(v); spent += 1
            print(f"[{tag}] eval {v:44s} {rec['status']:7s} "
                  f"p50={rec.get('p50')} best_so_far={trace[-1]['best_so_far_ms']}", flush=True)
            if rec["status"] == "ok" and (axis_best_p50 is None or rec["p50"] < axis_best_p50):
                axis_best, axis_best_p50 = v, rec["p50"]
        if axis_best_p50 is not None and (_p50_of(trace, current) is None
                                          or axis_best_p50 < _p50_of(trace, current)):
            current = axis_best
        axis_i += 1
    return trace


def _differs_only_in(a, b, axis):
    ga, ra, ka = _parse_axes(a)
    gb, rb, kb = _parse_axes(b)
    da = {"graph": ga, "region": ra, "kernel": ka}
    db = {"graph": gb, "region": rb, "kernel": kb}
    return any(da[k] != db[k] for k in da if k == axis) and \
        all(da[k] == db[k] for k in da if k != axis)


def _p50_of(trace, name):
    for t in trace:
        if t["candidate"] == name and t["status"] == "ok":
            return t.get("p50")
    return None


def do_search(args):
    assert torch.cuda.is_available(), "GPU node required"
    cal = _load_cal()
    space = build_space()
    policy, batch, noise, ref = _setup_target(args)
    strategy = args.strategy
    tag = f"{strategy}_{_wl_tag(args)}"
    if strategy == "random":
        rng = random.Random(args.seed)
        order = list(space); rng.shuffle(order)
        trace = _run_budgeted(policy, batch, noise, ref, space, order, args.budget, tag)
    elif strategy == "profile_guided":
        order = _cal_ranking(cal)          # TRANSFER prior (calibration workload)
        trace = _run_budgeted(policy, batch, noise, ref, space, order, args.budget, tag)
    elif strategy == "coordinate":
        trace = _run_coordinate(policy, batch, noise, ref, space, args.budget, tag)
    else:
        raise SystemExit(f"strategy {strategy} is not an automated search")
    out = {"phase": "search", "strategy": strategy, "workload": args.workload,
           "wl_tag": _wl_tag(args), "budget": args.budget, "seed": args.seed,
           "readoff": _readoff(trace), "evaluated": [t["candidate"] for t in trace],
           "invalid_ratio": (round(sum(1 for t in trace if t["status"] != "ok")
                                   / len(trace), 3) if trace else None),
           "search_wall_s": round(sum(t.get("eval_seconds", 0) for t in trace), 1),
           "trace": trace}
    op = ROOT / "results" / f"task8_{strategy}_{_wl_tag(args)}.json"
    op.write_text(json.dumps(out, indent=2))
    print("readoff:", out["readoff"], "; wrote", op)


# ------------------------------------------------------------------ phase: ai_prompt
def do_ai_prompt(args):
    """CPU/login-node: render + save the EXACT prompt for an AI round. No GPU needed —
    the context is built from the calibration file + (for feedback rounds) the saved
    target feedback. This file IS the real prompt handed to the AI."""
    cal = _load_cal()
    space = build_space()
    wl_tag = _wl_tag(args)
    rnd = args.round
    feedback_so_far = []
    if rnd != "oneshot":
        for f in sorted(FB_DIR.glob(f"round_*.json")):
            d = json.loads(f.read_text())
            for t in d.get("trace", []):
                feedback_so_far.append({"candidate": t["candidate"],
                                        "target_p50": t.get("p50"),
                                        "status": t["status"]})
    mode = "oneshot" if rnd == "oneshot" else "ai_feedback"
    budget = 1 if rnd == "oneshot" else args.total_budget
    ctx = _build_context(cal, space, wl_tag, feedback_so_far)
    prompt = _render_prompt(ctx, mode, budget)
    PROMPT_DIR.mkdir(parents=True, exist_ok=True)
    op = PROMPT_DIR / f"{rnd}_{wl_tag}.txt"
    op.write_text(prompt)
    print(f"wrote prompt {op} ({len(prompt)} chars); feedback_so_far={len(feedback_so_far)}")
    print("---- PROMPT (head) ----")
    print("\n".join(prompt.splitlines()[:14]))


# ------------------------------------------------------------------ phase: ai_eval
def do_ai_eval(args):
    """GPU: evaluate the AI-authored round file, write feedback + parsed plans. The
    feedback contains ONLY this AI's own target results — never the oracle."""
    assert torch.cuda.is_available(), "GPU node required"
    rnd = args.round
    rfile = AI_ROUNDS_DIR / f"{rnd}_{_wl_tag(args)}.json"
    if not rfile.exists():
        rfile = AI_ROUNDS_DIR / f"{rnd}.json"
    if not rfile.exists():
        raise SystemExit(f"no AI-authored round file for {rnd} (looked in {AI_ROUNDS_DIR})")
    spec = json.loads(rfile.read_text())
    space = build_space()
    if rnd == "oneshot":
        from ai_compiler import ai_strategy as ai
        baseline = space[DEFAULT_NAME]
        frag = {k: v for k, v in spec.get("plan", spec).items() if k != "_provenance"}
        try:
            plan = ai.parse_plan(frag, "ai-full", baseline)
        except ValueError as e:
            raise SystemExit(f"illegal AI one-shot plan: {e}")
        names = ["__ai_oneshot__"]
        plans = {"__ai_oneshot__": plan}
    else:
        names = spec["candidates"]
        unknown = [n for n in names if n not in space]
        if unknown:
            raise SystemExit(f"unknown candidates in {rfile.name}: {unknown}")
        plans = {n: space[n] for n in names}
    # equal-budget accounting across feedback rounds
    FB_DIR.mkdir(parents=True, exist_ok=True)
    prev = sorted(FB_DIR.glob("round_*.json"))
    spent = sum(len(json.loads(f.read_text()).get("evaluated", [])) for f in prev)
    if rnd != "oneshot":
        enforce_budget(spent, len(names), args.total_budget)
    policy, batch, noise, ref = _setup_target(args)
    trace = []
    for name in names:
        rec = _eval_one(policy, batch, noise, plans[name], ref)
        trace.append(_trace_entry(rec, name, spent + len(trace) + 1, trace))
        print(f"[ai_{rnd}] eval {name:44s} {rec['status']:7s} "
              f"p50={rec.get('p50')} best_so_far={trace[-1]['best_so_far_ms']}", flush=True)
    oks = [t for t in trace if t["status"] == "ok"]
    best = min(oks, key=lambda t: t["p50"]) if oks else None
    out = {"phase": "ai_feedback" if rnd != "oneshot" else "ai_oneshot", "round": rnd,
           "workload": args.workload, "wl_tag": _wl_tag(args),
           "rationale": spec.get("rationale", ""),
           "evaluated": names, "total_evaluated": spent + len(names),
           "total_budget": args.total_budget,
           "best_candidate": best["candidate"] if best else None,
           "best_ms": best["p50"] if best else None,
           "invalid_ratio": (round(sum(1 for t in trace if t["status"] != "ok")
                                   / len(trace), 3) if trace else None),
           "search_wall_s": round(sum(t.get("eval_seconds", 0) for t in trace), 1),
           "trace": trace,
           "plans": {n: p.to_dict() for n, p in plans.items()}}
    _assert_no_leak(out, "ai_eval_output")     # safety net: no oracle keys
    stem = _fb_stem(rnd)
    op = FB_DIR / f"{stem}_{_wl_tag(args)}.json"
    op.write_text(json.dumps(out, indent=2))
    print("wrote", op)


# ------------------------------------------------------------------ phase: report
def do_report(args):
    """Combine oracle + automated strategies + AI rounds into the comparison. Gap-to-
    oracle is computed HERE (post-hoc, reporting only) and is never fed back."""
    wl_tag = _wl_tag(args)
    orc_f = ROOT / "results" / f"task8_oracle_{wl_tag}.json"
    if not orc_f.exists():
        raise SystemExit(f"no oracle at {orc_f}; run --phase oracle first")
    orc = json.loads(orc_f.read_text())
    oracle_best_ms = orc.get("best_ms")
    strategies = {}
    for strat in ("random", "profile_guided", "coordinate"):
        f = ROOT / "results" / f"task8_{strat}_{wl_tag}.json"
        if f.exists():
            strategies[strat] = json.loads(f.read_text())
    ai_rounds = {}
    if FB_DIR.exists():
        for f in sorted(FB_DIR.glob("*_{}.json".format(wl_tag))):
            d = json.loads(f.read_text())
            ai_rounds[f.stem] = d
    # cumulative AI feedback trace across rounds (for readoff)
    ai_trace = []
    for key in sorted(k for k in ai_rounds if k.startswith("round_")):
        ai_trace.extend(ai_rounds[key].get("trace", []))
    oneshot = ai_rounds.get(f"oneshot_{wl_tag}")
    report = {"phase": "report", "workload": args.workload, "wl_tag": wl_tag,
              "oracle": {"best_candidate": orc.get("best_candidate"),
                         "best_ms": oracle_best_ms, "correct": orc.get("correct")},
              "budgets": BUDGETS,
              "gap_note": ("gap_to_oracle_ms = readoff best-so-far (single-rep search "
                           "measurement) minus oracle best (multi-rep median). The "
                           "single-rep min is biased low vs the multi-rep median; the "
                           "bias is COMMON to all strategies, so cross-strategy ranking "
                           "is unaffected."),
              "strategies": {}, "ai_oneshot": None, "ai_feedback": {}}
    for strat, d in strategies.items():
        # recompute from the raw trace (the stored readoff field may predate the
        # off-by-one fix in _readoff)
        ro = _readoff(d["trace"]) if d.get("trace") else d["readoff"]
        report["strategies"][strat] = {
            "readoff_best_ms": ro,
            "gap_to_oracle_ms": {b: (round(ro[b] - oracle_best_ms, 3)
                                     if ro.get(b) is not None and oracle_best_ms else None)
                                 for b in map(str, BUDGETS)},
            "invalid_ratio": d.get("invalid_ratio"),
            "search_wall_s": d.get("search_wall_s")}
    if oneshot:
        ro = _readoff(oneshot["trace"])
        report["ai_oneshot"] = {"readoff_best_ms": ro,
                                "gap_to_oracle_ms": {b: (round(ro[b] - oracle_best_ms, 3)
                                                         if ro.get(b) is not None and oracle_best_ms else None)
                                                     for b in map(str, BUDGETS)},
                                "best_candidate": oneshot.get("best_candidate")}
    if ai_trace:
        ro = _readoff(ai_trace)
        report["ai_feedback"] = {"readoff_best_ms": ro,
                                 "gap_to_oracle_ms": {b: (round(ro[b] - oracle_best_ms, 3)
                                                          if ro.get(b) is not None and oracle_best_ms else None)
                                                      for b in map(str, BUDGETS)},
                                 "rounds": {k: ai_rounds[k].get("best_ms")
                                            for k in ai_rounds if k.startswith("round_")}}
    op = ROOT / "results" / f"task8_report_{wl_tag}.json"
    op.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print("wrote", op)


def do_suite(args):
    """One-process suite: oracle + the three automated strategies (policy loaded once
    via the _setup_target cache). Each strategy runs its full budget-16 trajectory;
    the report phase reads off the 1/4/8/16 budget points from it."""
    do_oracle(args)
    for strat in ("random", "profile_guided", "coordinate"):
        args.strategy = strat
        args.budget = 16
        do_search(args)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True,
                    choices=["oracle", "search", "suite", "ai_prompt", "ai_eval",
                             "report"])
    ap.add_argument("--strategy", default="random",
                    choices=["random", "profile_guided", "coordinate"])
    ap.add_argument("--workload", default="2/10", help="B/steps (e.g. 2/10)")
    ap.add_argument("--budget", type=int, default=16)
    ap.add_argument("--total-budget", type=int, default=16)
    ap.add_argument("--round", default="0", help="oneshot | 0 | 1 | ...")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--iters", type=int, default=30)
    args = ap.parse_args()
    {"oracle": do_oracle, "search": do_search, "suite": do_suite,
     "ai_prompt": do_ai_prompt, "ai_eval": do_ai_eval,
     "report": do_report}[args.phase](args)


if __name__ == "__main__":
    main()