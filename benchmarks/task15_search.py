#!/usr/bin/env python
"""Phase VI Task 15: EXTENDED-SPACE leak-free AI search over the execution-model axes.

Task 8 (§10.15) searched a 24-candidate space (graph x region x kernel) that PREDATES
the Phase-VI wins: vision=cg_consolidated (Task 6), prefill reduce-overhead CG (Task
4b), kv_clone (Task 4b/13) and cudagraph_mark_step_begin (Task 13) were not expressible
axes there. Task 15a made mark_step_begin a plan axis; this harness searches the space
the compiler KNOWS after Tasks 4-14:

  axes (candidate name = graph__region__msb__kv):
    graph  : no_hoist | hoist            (hoist = per_request_licm, the PROVEN pass;
                                          Task 8's 'hoist' axis used the old negative
                                          loop_invariant_hoisting pass)
    region : eager_prefill               (prefill eager; denoise per-unit CG kept)
             prefill_nocg                (scope=prefill, mode=default — no CG)
             prefill_cg                  (scope=prefill, mode=reduce-overhead)
             prefill_cgc                 (+ vision=cg_consolidated — the Task 6/7 win)
    msb    : off | on                    (mark_step_begin per predict, Task 13)
    kv     : clone | nokv                (only varied where the clone gate is active,
                                          i.e. prefill CG regions; nokv requires msb=on
                                          — validate() encodes the Task-4-vs-13
                                          measured dependency, so the infeasible
                                          corner never enters the space)
    => 2 x (2 + 2 + 3 + 3) = 20 candidates. Denoise config (per-unit CG, granularity
    1) and kernel tier (default/cuBLAS — Triton lever closed by Task 6's GPU-time
    argument) are FIXED across the space; full-loop denoise CG is dropped (Task 3
    disproved it).

LEAK-FREE protocol (identical guarantees to Task 8):
  * TARGET workload (default B=1/s10 — the workload on which every Phase-VI win was
    established) is hidden from every strategy.
  * The transfer prior is results/task8_oracle_B2_s10.json: the OLD 24-candidate
    space measured at B=2 — a DIFFERENT workload AND a different space (no vision/msb/
    kv axes, different hoist pass). It is imperfect by construction (Task 8 measured
    ranking drift; its 'best' at B=2 had no prefill CG) — that is the honest setup.
  * ORACLE = full target space, multi-rep, correctness-gated, computed for REPORTING
    ONLY, never in any strategy/AI context (_assert_no_leak runtime safety net).
  * Feedback for iterative AI = the AI's OWN target evaluations only.
  * Disclosure (report-only): the space contains the candidate corresponding to the
    manually-found Task-13 best (hoist__prefill_cgc__on__nokv). This is disclosed in
    the REPORT, never to the AI — the experiment question is whether feedback-driven
    search converges to it within budget 16, and whether anything beats it.

Phases:
  oracle     measure the full target space (checkpointed, multi-rep) ->
             results/task15_oracle_<wl>.json                                  (GPU)
  search     random | coordinate -> results/task15_<strat>_<wl>.json          (GPU)
  ai_prompt  render + save the exact prompt for round R (oneshot | 0..N)      (CPU)
  ai_eval    evaluate configs/task15_ai/<round>.json selections; write feedback +
             parsed plans -> results/task15_feedback/<stem>_<wl>.json         (GPU)
  report     oracle + strategies + AI rounds -> results/task15_report_<wl>.json (CPU)

Usage:
  python benchmarks/task15_search.py --phase oracle --workload 1/10 --reps 2
  python benchmarks/task15_search.py --phase search --strategy coordinate --budget 16
  python benchmarks/task15_search.py --phase ai_prompt --round 0
  python benchmarks/task15_search.py --phase ai_eval --round 0 --total-budget 16
  python benchmarks/task15_search.py --phase report --workload 1/10
"""
from __future__ import annotations
import argparse, copy, json, random, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import torch
from p2_multilevel import (measure, load_policy, MAX_ABS_GATE, _summarize,
                           anchor_drift_report, _env_snapshot, _cal_region_times)
from p3_search import (_eval_one, _trace_entry, _readoff, _assert_no_leak,
                       enforce_budget, _fb_stem, _setup_target, BUDGETS)
from ai_compiler.plan import CompilePlan

ROOT = Path(__file__).resolve().parents[1]
AI_ROUNDS_DIR = ROOT / "configs" / "task15_ai"
FB_DIR = ROOT / "results" / "task15_feedback"
PROMPT_DIR = ROOT / "results" / "task15_ai_prompts"
PRIOR_FILE = ROOT / "results" / "task8_oracle_B2_s10.json"

# The manually-found Task-13 best (fs_msB_nokv), expressed in the extended space.
# Used ONLY as the oracle drift anchor and for the report-only comparison — never
# shown to any strategy or AI.
MANUAL_BEST = "hoist__prefill_cgc__on__nokv"

AXES15 = ["graph", "region", "msb", "kv"]     # coordinate-descent axis cycle
COORD_START = "no_hoist__prefill_nocg__off__clone"   # prior-consistent base

GRAPH15 = {"no_hoist": [], "hoist": ["per_request_licm"]}
BASE15 = {
    "graph_passes": [],
    "prefill": {"compile": True, "mode": "reduce-overhead", "scope": "prefill"},
    "denoise": {"compile": True, "mode": "reduce-overhead", "cudagraph": True,
                "granularity": 1, "cudagraph_scope": "per-unit"},
    "cache": "static_cache",
    "kernel_tier": "default",
    "source": "rules",
}
# region presets; _cg flags whether the prefill clone gate is active (kv axis real)
REGION15 = {
    "eager_prefill": ({"prefill": {"scope": "eager"}}, False),
    "prefill_nocg": ({"prefill": {"scope": "prefill", "mode": "default"}}, False),
    "prefill_cg": ({"prefill": {"scope": "prefill", "mode": "reduce-overhead"}}, True),
    "prefill_cgc": ({"prefill": {"scope": "prefill", "mode": "reduce-overhead",
                                  "vision": "cg_consolidated"}}, True),
}


def cand_name15(graph, region, msb, kv):
    return f"{graph}__{region}__{msb}__{kv}"


def build_space15():
    """The 20-candidate extended space as validated CompilePlans (name-stable)."""
    space = {}
    for gtag, passes in GRAPH15.items():
        for rname, (rover, cg_active) in REGION15.items():
            for msb in (("off", "on")):
                kv_vals = ("clone", "nokv") if cg_active else ("clone",)
                for kv in kv_vals:
                    if kv == "nokv" and msb == "off":
                        continue        # validate() would reject; keep space clean
                    d = copy.deepcopy(BASE15)
                    d.update(copy.deepcopy(rover))
                    d["graph_passes"] = list(passes)
                    d["mark_step_begin"] = (msb == "on")
                    d["prefill"]["kv_clone"] = (kv == "clone")
                    p = CompilePlan.from_dict(d)
                    probs = p.validate()
                    assert not probs, f"illegal candidate {gtag}/{rname}/{msb}/{kv}: {probs}"
                    space[cand_name15(gtag, rname, msb, kv)] = p
    assert len(space) == 20, f"expected 20 candidates, got {len(space)}"
    assert MANUAL_BEST in space
    return space


def _wl_tag(args):
    B, steps = (int(x) for x in args.workload.split("/"))
    return f"B{B}_s{steps}"


def _parse_axes15(name):
    g, r, m, k = name.split("__")
    return {"graph": g, "region": r, "msb": m, "kv": k}


def _differs_only_in15(a, b, axis):
    da, db = _parse_axes15(a), _parse_axes15(b)
    return (any(da[k] != db[k] for k in da if k == axis)
            and all(da[k] == db[k] for k in da if k != axis))


def _p50_of(trace, name):
    for t in trace:
        if t["candidate"] == name and t["status"] == "ok":
            return t.get("p50")
    return None


def _load_prior():
    """Transfer prior = the OLD space measured at a DIFFERENT workload (Task 8's
    B=2 oracle grid). Never the target's ground truth."""
    if not PRIOR_FILE.exists():
        return {}
    d = json.loads(PRIOR_FILE.read_text())
    return {n: {"p50": r.get("p50"), "workload": "B=2 steps=10 (Task 8 grid, old space)"}
            for n, r in d.get("per_candidate", {}).items() if r.get("p50") is not None}


# ------------------------------------------------------------------ phase: oracle
def do_oracle(args):
    """Checkpointed multi-rep measurement of the FULL target space. Evaluator-only."""
    assert torch.cuda.is_available(), "GPU node required"
    space = build_space15()
    policy, batch, noise, ref = _setup_target(args)
    names = list(space)
    wl = _wl_tag(args)
    cpath = ROOT / "results" / f"task15_oracle_{wl}_checkpoint.json"
    records = {n: [] for n in names}
    if cpath.exists():                      # resume after timeout/crash
        old = json.loads(cpath.read_text())
        records.update({n: old.get(n, []) for n in names})
        done = sum(1 for n in names if len(records[n]) >= args.reps)
        print(f"[oracle] resumed checkpoint: {done}/{len(names)} complete", flush=True)
    env = []
    for rep in range(args.reps):
        order = names[rep % len(names):] + names[:rep % len(names)]   # rotation
        env.append(_env_snapshot())
        for name in order:
            if len(records.get(name, [])) > rep:
                continue                    # already measured in a previous pass
            t0 = time.perf_counter()
            try:
                r = measure(policy, batch, noise, space[name], ref=ref, iters=args.iters)
                r["anchor"] = (name == MANUAL_BEST)
            except Exception as ex:
                r = {"error": f"{type(ex).__name__}: {str(ex)[:200]}"}
            r["eval_seconds"] = round(time.perf_counter() - t0, 1)
            records.setdefault(name, []).append(r)
            cpath.write_text(json.dumps(records, indent=1))    # checkpoint
            if "error" in r:
                line = f"ERR {str(r['error'])[:80]}"
            else:
                line = f"p50={r['p50']:8.3f}"
            print(f"[oracle] rep{rep} {name:44s} {line}", flush=True)
    summaries = {n: _summarize(records[n]) for n in names}
    drift = anchor_drift_report(
        [r.get("p50") for r in records.get(MANUAL_BEST, []) if "p50" in r])
    ok = {n: s for n, s in summaries.items()
          if "p50" in s and s.get("finite") and (s.get("max_abs_diff") or 0) <= MAX_ABS_GATE}
    best = min(ok, key=lambda n: ok[n]["p50"]) if ok else None
    out = {"phase": "oracle", "role": "evaluator-only ground truth (never shown to strategies)",
           "workload": args.workload, "wl_tag": wl, "reps": args.reps, "iters": args.iters,
           "space": {"axes": AXES15, "n_candidates": len(space),
                     "manual_best_anchor": MANUAL_BEST,
                     "note": "extended execution-model space (Tasks 4-14 levers as axes)"},
           "anchor_drift": drift, "env": env,
           "correct": sorted(ok), "best_candidate": best,
           "best_ms": ok[best]["p50"] if best else None,
           "per_candidate": {n: {"p50": s.get("p50"), "max_abs_diff": s.get("max_abs_diff"),
                                 "finite": s.get("finite"), "reps_ok": s.get("reps_ok"),
                                 "per_rep_p50_raw": s.get("per_rep_p50_raw"),
                                 "errors": s.get("errors")}
                             for n, s in summaries.items()}}
    op = ROOT / "results" / f"task15_oracle_{wl}.json"
    op.write_text(json.dumps(out, indent=2))
    print("oracle best:", best, out["best_ms"], "ms; wrote", op, flush=True)


# ------------------------------------------------------------------ phase: search
def _run_budgeted(policy, batch, noise, ref, space, order, budget, tag):
    trace = []
    for name in order[:budget]:
        rec = _eval_one(policy, batch, noise, space[name], ref)
        trace.append(_trace_entry(rec, name, len(trace) + 1, trace))
        print(f"[{tag}] eval {name:44s} {rec['status']:7s} "
              f"p50={rec.get('p50')} best_so_far={trace[-1]['best_so_far_ms']}", flush=True)
    return trace


def _run_coordinate(policy, batch, noise, ref, space, budget, tag):
    """Greedy coordinate descent over the four extended axes."""
    trace = []
    current = COORD_START
    axis_i = 0
    spent = 0
    evaluated = set()
    rec = _eval_one(policy, batch, noise, space[current], ref)
    trace.append(_trace_entry(rec, current, 1, trace))
    evaluated.add(current); spent = 1
    print(f"[{tag}] eval {current:44s} {rec['status']:7s} "
          f"p50={rec.get('p50')}", flush=True)
    while spent < budget:
        axis = AXES15[axis_i % len(AXES15)]
        variants = [n for n in space
                    if n != current and n not in evaluated
                    and _differs_only_in15(n, current, axis)]
        if not variants:
            axis_i += 1
            if axis_i > 3 * len(AXES15):
                break
            continue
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


def do_search(args):
    assert torch.cuda.is_available(), "GPU node required"
    space = build_space15()
    policy, batch, noise, ref = _setup_target(args)
    strategy = args.strategy
    wl = _wl_tag(args)
    if strategy == "random":
        rng = random.Random(args.seed)
        order = list(space); rng.shuffle(order)
        trace = _run_budgeted(policy, batch, noise, ref, space, order, args.budget, strategy)
    elif strategy == "coordinate":
        trace = _run_coordinate(policy, batch, noise, ref, space, args.budget, strategy)
    else:
        raise SystemExit(f"strategy {strategy} is not an automated search "
                         f"(profile_guided dropped: the prior space lacks the new axes)")
    out = {"phase": "search", "strategy": strategy, "workload": args.workload,
           "wl_tag": wl, "budget": args.budget, "seed": args.seed,
           "readoff": _readoff(trace), "evaluated": [t["candidate"] for t in trace],
           "invalid_ratio": (round(sum(1 for t in trace if t["status"] != "ok")
                                   / len(trace), 3) if trace else None),
           "search_wall_s": round(sum(t.get("eval_seconds", 0) for t in trace), 1),
           "trace": trace}
    op = ROOT / "results" / f"task15_{strategy}_{wl}.json"
    op.write_text(json.dumps(out, indent=2))
    print("readoff:", out["readoff"], "; wrote", op, flush=True)


# ------------------------------------------------------------------ AI context
def _prior_block15(prior, wl):
    """The prior's relationship to the target depends on the target's batch scale:
    at B=2 the Task-8 grid is WORKLOAD-matched but space-mismatched (old axes);
    at B=1 it is mismatched on both (documented ranking drift). Say which it is."""
    if wl.startswith("B2"):
        return {
            "source": "Task 8 oracle grid: the OLD 24-candidate space (graph x region x "
                      "kernel; hoist axis used the OLD negative loop_invariant_hoisting "
                      "pass) measured at THIS workload B=2/steps=10 — same workload, "
                      "DIFFERENT space (no vision/msb/kv axes)",
            "caveat": "workload-matched but space-mismatched: the prior's region/graph "
                      "rankings at B=2 are direct evidence, but the new axes (vision "
                      "cg_consolidated, mark_step_begin, kv clone) were never measured "
                      "in the prior. Task 16 (same workload, 4-arm subset) showed the "
                      "mark_step_begin-alone win is batch-scale-dependent (~noise at "
                      "B=2 vs -0.6~-0.7ms at B=1) while the no-KV-clone increment "
                      "transfers (~-0.31ms, 5/5 paired); Task 8 documented that the "
                      "prior's own B=2 best had NO prefill CG",
            "measurements": prior}
    return {
        "source": "Task 8 oracle grid: the OLD 24-candidate space (graph x region x "
                  "kernel; hoist axis used the OLD negative loop_invariant_hoisting "
                  "pass) measured at B=2/steps=10 — a DIFFERENT workload AND space",
        "caveat": "ranking drift is documented (Task 8): the prior's best at B=2 had "
                  "NO prefill CG; do not assume the prior transfers",
        "measurements": prior}


def _search_lessons15(wl):
    if wl.startswith("B2"):
        return [
            "same-candidate noise: retest spread ~0.6-0.9ms, cross-job spread ~1ms "
            "(Task 8, this workload); within-job paired diffs are the reliable signal",
            "Task 16 paired B=2 protocol: noise floor ~0.06ms with frozen arms tight "
            "(p50 spread ±0.04ms across rounds); single-rep search evaluations still "
            "carry compile/capture variance, so treat sub-0.1ms gaps as ties",
            "B=2 is more GPU-bound than B=1 (kernel GPU ~27.5ms vs wall ~34.4ms; "
            "B=1 was 18.1/23.3): host-side savings partially hide under GPU work, "
            "so host-overhead levers shrink while data-movement levers persist",
        ]
    return [
        "same-candidate noise: retest spread ~0.6-0.9ms, cross-job spread ~1ms "
        "(Task 8, B=2); within-job paired diffs are the reliable signal",
        "B=1 has a lower noise floor (~0.06ms paired, Task 6) but single-rep search "
        "evaluations still carry compile/capture variance",
    ]


def _build_context15(space, wl, feedback_so_far=None):
    prior = _load_prior()
    _assert_no_leak(prior, "prior")
    axes_desc = {
        "graph": {"no_hoist": "no graph passes",
                  "hoist": "per_request_licm (proven Phase-VI pass: explicit per-request "
                           "inputs + hoisted k/v projection preheader; Tasks 1.5/7)"},
        "region": {
            "eager_prefill": "prefill eager; denoise per-unit CUDA-graph CG (baseline family)",
            "prefill_nocg": "prefill scope=prefill compiled mode=default (no CG)",
            "prefill_cg": "prefill scope=prefill compiled mode=reduce-overhead (CG)",
            "prefill_cgc": "prefill_cg + vision=cg_consolidated (ViT body compiled+captured "
                           "separately; index_put/mask preprocessing stays eager)"},
        "msb": {"off": "no explicit step boundaries",
                "on": "torch.compiler.cudagraph_mark_step_begin() around every predict "
                      "(explicit cudagraph_trees step boundaries)"},
        "kv": {"clone": "prefill CG output KV cloned eagerly before denoise consumes it",
               "nokv": "no clone — REQUIRES msb=on (measured dependency: the trees "
                       "live-output failure family needs explicit step boundaries)"}},
    legality = [
        "kv=nokv is only defined for CG prefill regions (prefill_cg, prefill_cgc); "
        "for eager_prefill/prefill_nocg the clone gate is inactive and only kv=clone exists",
        "kv=nokv requires msb=on (validate() enforces; the infeasible corner is not in the space)",
        "denoise region config (per-unit CG, granularity 1) and kernel_tier=default are "
        "FIXED across the space; the denoise full-loop CG direction was disproved earlier",
    ]
    ctx = {
        "task": "select the candidate(s) most likely to be FASTEST on the hidden target "
                "workload while passing the correctness gate",
        "target_workload": f"B/steps encoded as '{wl}' (ground truth HIDDEN)",
        "space": {"axes": axes_desc, "legality_constraints": legality,
                  "n_candidates": len(space),
                  "candidate_names": sorted(space)},
        "hardware": "NVIDIA RTX 5090 (Blackwell), torch 2.9.1+cu128, bf16 SmolVLA policy",
        "region_times_B1": _cal_region_times(),
        "search_lessons": _search_lessons15(wl),
    }
    ctx["transfer_prior"] = _prior_block15(prior, wl)
    if feedback_so_far:
        ctx["your_previous_target_results"] = feedback_so_far
        ctx["feedback_rule"] = ("iterate from YOUR OWN previous target results above; "
                                "the unmeasured space and any ground truth are hidden")
    _assert_no_leak(ctx, "ai_context")
    return ctx


def _render_prompt15(ctx, rnd, budget):
    names = ctx["space"]["candidate_names"]
    if rnd == "oneshot":
        ask = (f"Author ONE round: select EXACTLY 1 candidate you believe is fastest on the "
               f"target workload. Budget: 1 evaluation.")
        fmt = ('Write a JSON file with {"candidates": ["<one candidate name>"], '
               '"rationale": "<why>"}')
    else:
        ask = (f"Author ONE feedback round: select AT MOST 3 candidates to evaluate next "
               f"(they count against the remaining budget of {budget} total evaluations). "
               f"Use your previous target results to converge; explore axes you have not "
               f"tried when the evidence is thin.")
        fmt = ('Write a JSON file with {"candidates": ["<up to 3 names from the space>"], '
               '"rationale": "<why>"}')
    return (
        "You are the plan-space search module of the FlowSpec AI-assisted compiler.\n"
        + ask + "\n\n" + fmt + "\n\nCandidate names must be EXACT members of "
        "candidate_names. Unknown names abort the round.\n\n=== CONTEXT (JSON) ===\n"
        + json.dumps(ctx, indent=1) + "\n=== END CONTEXT ===\n")


def do_ai_prompt(args):
    """CPU/login: render + save the EXACT prompt for an AI round."""
    space = build_space15()
    wl = _wl_tag(args)
    rnd = args.round
    feedback_so_far = []
    if rnd != "oneshot":
        for f in sorted(FB_DIR.glob(f"round_*_{wl}.json")):
            d = json.loads(f.read_text())
            for t in d.get("trace", []):
                feedback_so_far.append({"candidate": t["candidate"],
                                        "target_p50": t.get("p50"),
                                        "status": t["status"]})
    budget = 1 if rnd == "oneshot" else args.total_budget
    ctx = _build_context15(space, wl, feedback_so_far)
    prompt = _render_prompt15(ctx, rnd, budget)
    PROMPT_DIR.mkdir(parents=True, exist_ok=True)
    op = PROMPT_DIR / f"{rnd}_{wl}.txt"
    op.write_text(prompt)
    print(f"wrote prompt {op} ({len(prompt)} chars); feedback_so_far={len(feedback_so_far)}")
    print("---- PROMPT (head) ----")
    print("\n".join(prompt.splitlines()[:12]))


def do_ai_eval(args):
    """GPU: evaluate the AI round's selections; feedback = this AI's own results only."""
    assert torch.cuda.is_available(), "GPU node required"
    rnd = args.round
    wl = _wl_tag(args)
    rfile = AI_ROUNDS_DIR / f"{rnd}_{wl}.json"
    if not rfile.exists():
        rfile = AI_ROUNDS_DIR / f"{rnd}.json"
    if not rfile.exists():
        raise SystemExit(f"no AI-authored round file for {rnd} (looked in {AI_ROUNDS_DIR})")
    spec = json.loads(rfile.read_text())
    space = build_space15()
    names = spec["candidates"]
    unknown = [n for n in names if n not in space]
    if unknown:
        raise SystemExit(f"unknown candidates in {rfile.name}: {unknown}")
    FB_DIR.mkdir(parents=True, exist_ok=True)
    prev = sorted(FB_DIR.glob(f"round_*_{wl}.json"))
    spent = sum(len(json.loads(f.read_text()).get("evaluated", [])) for f in prev)
    if rnd != "oneshot":
        enforce_budget(spent, len(names), args.total_budget)
    policy, batch, noise, ref = _setup_target(args)
    trace = []
    for name in names:
        rec = _eval_one(policy, batch, noise, space[name], ref)
        trace.append(_trace_entry(rec, name, spent + len(trace) + 1, trace))
        print(f"[ai_{rnd}] eval {name:44s} {rec['status']:7s} "
              f"p50={rec.get('p50')} best_so_far={trace[-1]['best_so_far_ms']}", flush=True)
    oks = [t for t in trace if t["status"] == "ok"]
    best = min(oks, key=lambda t: t["p50"]) if oks else None
    out = {"phase": "ai_feedback" if rnd != "oneshot" else "ai_oneshot", "round": rnd,
           "workload": args.workload, "wl_tag": wl,
           "rationale": spec.get("rationale", ""),
           "evaluated": names, "total_evaluated": spent + len(names),
           "total_budget": args.total_budget,
           "best_candidate": best["candidate"] if best else None,
           "best_ms": best["p50"] if best else None,
           "invalid_ratio": (round(sum(1 for t in trace if t["status"] != "ok")
                                   / len(trace), 3) if trace else None),
           "search_wall_s": round(sum(t.get("eval_seconds", 0) for t in trace), 1),
           "trace": trace,
           "plans": {n: space[n].to_dict() for n in names}}
    _assert_no_leak(out, "ai_eval_output")
    stem = _fb_stem(rnd)
    op = FB_DIR / f"{stem}_{wl}.json"
    op.write_text(json.dumps(out, indent=2))
    print("wrote", op, flush=True)


# ------------------------------------------------------------------ phase: report
def do_report(args):
    """Combine oracle + strategies + AI rounds. Gap-to-oracle computed HERE only."""
    wl = _wl_tag(args)
    ofile = ROOT / "results" / f"task15_oracle_{wl}.json"
    if not ofile.exists():
        raise SystemExit(f"no oracle file for {wl}; run --phase oracle first")
    oracle = json.loads(ofile.read_text())
    rep = {"phase": "report", "workload": args.workload, "wl_tag": wl,
           "oracle_best": {"candidate": oracle["best_candidate"], "ms": oracle["best_ms"]},
           "manual_best_comparison": {
               "note": "REPORT-ONLY disclosure: hoist__prefill_cgc__on__nokv is the "
                       "manually-found Task-13 best (fs_msB_nokv); it was in the space by "
                       "design but its winner status was NEVER shown to any strategy/AI",
               "candidate": MANUAL_BEST,
               "oracle_p50_ms": (oracle["per_candidate"].get(MANUAL_BEST) or {}).get("p50"),
               "gap_to_oracle_ms": None},
           "strategies": {}, "ai_rounds": []}
    ob = oracle["best_ms"]
    if rep["manual_best_comparison"]["oracle_p50_ms"] is not None and ob:
        rep["manual_best_comparison"]["gap_to_oracle_ms"] = round(
            rep["manual_best_comparison"]["oracle_p50_ms"] - ob, 3)
    for strat in ("random", "coordinate"):
        f = ROOT / "results" / f"task15_{strat}_{wl}.json"
        if f.exists():
            d = json.loads(f.read_text())
            rep["strategies"][strat] = {
                "readoff": d["readoff"], "n_evaluated": len(d["evaluated"]),
                "invalid_ratio": d.get("invalid_ratio"),
                "evaluated": d["evaluated"]}
            r16 = d["readoff"].get("16")
            rep["strategies"][strat]["gap_to_oracle_at_16"] = (
                round(r16 - ob, 3) if r16 and ob else None)
    for f in sorted(FB_DIR.glob(f"*_{wl}.json")):
        d = json.loads(f.read_text())
        rep["ai_rounds"].append({"file": f.name, "round": d.get("round"),
                                 "evaluated": d.get("evaluated"),
                                 "best_ms": d.get("best_ms"),
                                 "total_evaluated": d.get("total_evaluated"),
                                 "rationale_head": (d.get("rationale") or "")[:200]})
    fb_files = sorted(FB_DIR.glob(f"round_*_{wl}.json"))
    if fb_files and ob:
        cum_best = None
        for f in fb_files:
            d = json.loads(f.read_text())
            oks = [t["p50"] for t in d.get("trace", []) if t.get("status") == "ok"]
            if oks:
                cum_best = min(cum_best, min(oks)) if cum_best else min(oks)
        rep["ai_feedback"] = {"cum_best_ms": cum_best,
                              "gap_to_oracle": round(cum_best - ob, 3) if cum_best else None,
                              "rounds": len(fb_files)}
    op = ROOT / "results" / f"task15_report_{wl}.json"
    op.write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=1)[:3000])
    print("wrote", op)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True,
                    choices=["oracle", "search", "ai_prompt", "ai_eval", "report"])
    ap.add_argument("--workload", default="1/10")
    ap.add_argument("--strategy", default="random")
    ap.add_argument("--budget", type=int, default=16)
    ap.add_argument("--total-budget", type=int, default=16)
    ap.add_argument("--round", default="oneshot")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    {"oracle": do_oracle, "search": do_search, "ai_prompt": do_ai_prompt,
     "ai_eval": do_ai_eval, "report": do_report}[args.phase](args)


if __name__ == "__main__":
    main()