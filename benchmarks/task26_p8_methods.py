#!/usr/bin/env python
"""Phase VIII §5: the 11-method comparison on real workloads.

Methods (names stable across workloads):
  eager                     B0: official eager inference path
  tc_default                B2-style: torch.compile default (prefill+denoise)
  tc_reduce_overhead        B3-style: torch.compile reduce-overhead
  tc_stepwise               B4-style: per-step compiled denoise (granularity 1)
  best_manual               the verified deliverable system (mechanisms +
                            gate-verified pin table for THIS workload)
  random_search_K{K}        K random LEGAL plans (fixed seed), measured;
                            search cost reported separately
  budgeted_autotune_K{K}    K-candidate budgeted measurement over the
                            high-value axis subspace (fixed seed)
  rules_auto_select         deterministic rule: gate-filter + min p50 over
                            the MEASURED non-AI pool (auto_select, latency
                            scenario) — SAME information class as the AI,
                            no LLM
  ai-graph / ai-region /    one-shot AI-authored scoped plans (configs/
  ai-kernel / ai-runtime /  task26_plans/<arm>.json), parsed+legality-checked
  ai-full                   by ai_strategy.parse_plan
  best_measured_reference   POST-HOC oracle (min p50 over all measured
                            methods at this workload) — reported separately,
                            never an input to any decision

Isolation (calibration-target): AI prompts are rendered from the
CALIBRATION context only (configs/task26_prompts/); AI plans must be
committed BEFORE the eval phase runs on any test workload; the eval
output records the git hashes of both the prompt and plan directories
so the ordering is auditable. Random/budgeted use fixed seeds and never
see any measurement of the eval workload before selecting (they select
AFTER measuring, as compilers do — their search cost is reported).

Per-method record: install_s (compile overhead), E2E p50/p95 (CUDA
events, warmup separated), peak memory, kernel launch count (separate
3-iteration profiler loop), numerics (6 obs vs eager, never-relaxed
task25c gate, per-B envelope), finite flag.

Phases:
  prompt  (login OK): render the five AI-arm prompts from the calibration
          context -> configs/task26_prompts/<arm>.txt
  eval    (GPU):     measure the method set at --batch B ->
          results/task26_p8_methods_B{B}.json

GPU node only for eval. EXHAUSTIVE + FX_GRAPH_CACHE=0 required when the
best_manual pin table is used (kept-slot EXHAUSTIVE winners).
"""
from __future__ import annotations
import argparse, hashlib, json, os, random, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks")); sys.path.insert(0, str(ROOT))

PROMPT_DIR = ROOT / "configs" / "task26_prompts"
PLAN_DIR = ROOT / "configs" / "task26_plans"
AI_ARMS = ("ai-graph", "ai-region", "ai-kernel", "ai-runtime", "ai-full")
OBS_NAMES = ("A", "B", "C", "D", "E", "F")

# The best_manual table per workload (verified deliverables).
# §5 v3 FINALIZATION: best_manual = the current verified best stack —
# B=1 three-layer (denoise-pin t25z33 lineage U vision t30b1 U prefill
# t33b1, ma vision + ma prefill; task34b §10.111 ROBUST_ADOPTED),
# B=2 two-layer (denoise t25z38 U vision t30b2; task31b2 §10.105).
# B=2 prefill layer NOT adopted (thin 8e-6 gate margin; recorded as
# future work in §10.112).
BEST_TABLE = {1: "results/autotune_pin_prefill_ma_t33b1.json",
              2: "results/autotune_pin_vision_ma_t30b2.json"}
BEST_POLICY = {1: "prefill_ma_augment", 2: "vision_ma_augment"}
BEST_VISION = {1: "cg_consolidated_ma", 2: "cg_consolidated_ma"}
BEST_PREFILL_MODE = {1: "max-autotune", 2: "reduce-overhead"}


def _mechanism_plan(batch: int) -> dict:
    d = {"graph_passes": ["per_request_licm", "fuse_shared_input_linears"],
         "prefill": {"compile": True,
                     "mode": BEST_PREFILL_MODE[batch],
                     "scope": "prefill", "vision": BEST_VISION[batch],
                     "kv_clone": False},
         "denoise": {"compile": True, "mode": "max-autotune",
                     "cudagraph": True, "granularity": 1,
                     "cudagraph_scope": "per-unit"},
         "cache": "static_cache", "kernel_tier": "default",
         "source": "rules", "mark_step_begin": True,
         "fp32_precision": "high",
         "vision_batch_cameras": True,
         "attention_qk_dtype": "bf16",
         "autotune_pin": BEST_TABLE[batch]}
    return d


def fixed_methods(batch: int) -> dict:
    """The deterministic method set (plan dicts)."""
    return {
        "eager": {"graph_passes": [],
                  "prefill": {"compile": False, "scope": "eager"},
                  "denoise": {"compile": False, "cudagraph": False,
                              "mode": "eager"},
                  "cache": "none", "source": "rules"},
        "tc_default": {"graph_passes": [],
                       "prefill": {"compile": True, "scope": "prefill",
                                   "mode": "default"},
                       "denoise": {"compile": True, "mode": "default",
                                   "cudagraph": False, "granularity": 1},
                       "cache": "static_cache", "source": "rules"},
        "tc_reduce_overhead": {"graph_passes": [],
                               "prefill": {"compile": True,
                                           "scope": "prefill",
                                           "mode": "reduce-overhead"},
                               "denoise": {"compile": True,
                                           "mode": "reduce-overhead",
                                           "cudagraph": True,
                                           "granularity": 1},
                               "cache": "static_cache", "source": "rules"},
        "tc_stepwise": {"graph_passes": [],
                        "prefill": {"compile": True, "scope": "prefill",
                                    "mode": "reduce-overhead"},
                        "denoise": {"compile": True,
                                    "mode": "reduce-overhead",
                                    "cudagraph": True, "granularity": 1,
                                    "cudagraph_scope": "per-unit"},
                        "cache": "static_cache", "source": "rules"},
        "best_manual": _mechanism_plan(batch),
    }


# ---- random / budgeted search spaces (legal CompilePlan axes) -----------
# §5 v3: search arms get the SAME legal candidate space as the AI —
# prefill max-autotune (task32 §10.108), the vision axis (tasks 6/19/29),
# and the verified pin tables (validate() rejects pin+non-max-autotune
# combos, so legality is enforced by the compiler, not by us).
_RAND_AXES = {
    "prefill_scope": ["default", "prefill", "full"],
    "prefill_mode": ["default", "reduce-overhead", "max-autotune"],
    "prefill_vision": ["off", "cg_consolidated", "cg_consolidated_ma"],
    "denoise_mode": ["default", "reduce-overhead", "max-autotune"],
    "denoise_cudagraph": [True, False],
    "mark_step_begin": [True, False],
    "fp32_precision": ["highest", "high"],
    "attention_qk_dtype": ["fp32", "bf16"],
    "vision_batch_cameras": [True, False],
    "pin_table": ["", "verified"],   # "verified" -> BEST_TABLE[batch]
    "graph_passes": [[], ["per_request_licm"],
                     ["fuse_shared_input_linears"],
                     ["per_request_licm", "fuse_shared_input_linears"]],
}
# budgeted: the high-value subspace only (compile modes + cudagraph)
_BUDGET_AXES = {
    "prefill_mode": ["default", "reduce-overhead", "max-autotune"],
    "denoise_mode": ["default", "reduce-overhead", "max-autotune"],
    "denoise_cudagraph": [True, False],
}


def _rand_plan(sample: dict, batch: int) -> dict:
    # axes absent from `sample` keep their baseline defaults (the budgeted
    # subspace only varies the compile-mode axes)
    kv = sample.get("mark_step_begin", False)
    d = {
        "graph_passes": sample.get("graph_passes", []),
        "prefill": {"compile": True,
                    "scope": sample.get("prefill_scope", "prefill"),
                    "mode": sample.get("prefill_mode", "reduce-overhead"),
                    # kv_clone=False REQUIRES msB=True (validate): pair
                    # the polarity so every sample stays legal
                    "kv_clone": not kv},
        "denoise": {"compile": True,
                    "mode": sample.get("denoise_mode", "reduce-overhead"),
                    "cudagraph": sample.get("denoise_cudagraph", True),
                    "granularity": 1},
        "cache": "static_cache", "source": "rules",
        "mark_step_begin": kv,
        "fp32_precision": sample.get("fp32_precision", "highest"),
        "attention_qk_dtype": sample.get("attention_qk_dtype", "fp32"),
        "vision_batch_cameras": sample.get("vision_batch_cameras", False),
    }
    if "prefill_vision" in sample:
        d["prefill"]["vision"] = sample["prefill_vision"]
    if sample.get("pin_table") == "verified":
        d["autotune_pin"] = BEST_TABLE[batch]
    return d


def search_methods(axes: dict, k: int, seed: int, batch: int) -> dict:
    """K legal, deduplicated plans sampled from `axes` (fixed seed)."""
    rng = random.Random(seed)
    out, seen = {}, set()
    guard = 0
    while len(out) < k and guard < 400:
        guard += 1
        sample = {ax: rng.choice(vals) for ax, vals in axes.items()}
        key = tuple(sorted((ax, str(v)) for ax, v in sample.items()))
        if key in seen:
            continue
        seen.add(key)
        pd = _rand_plan(sample, batch)
        from ai_compiler.plan import CompilePlan
        p = CompilePlan.from_dict(pd, source="rules")
        if p.validate():
            continue
        # hash-suffixed name: truncation collided on long axis tuples
        desc = "_".join(f"{a}={v}" for a, v in sorted(sample.items()))
        name = "rand_" + hashlib.sha1(desc.encode()).hexdigest()[:10]
        pd["_search_sample"] = desc      # readability, ignored by plan
        out[name] = pd
    return out


def git_hash(path: Path) -> str:
    r = subprocess.run(["git", "log", "-1", "--format=%h", "--", str(path)],
                       cwd=ROOT, capture_output=True, text=True)
    return r.stdout.strip() or "uncommitted-or-absent"


# ---- eval ----------------------------------------------------------------
def do_eval(args):
    import torch
    assert torch.cuda.is_available(), "GPU node required"
    batch = args.batch
    from ai_compiler.compiler import execute_plan
    from ai_compiler.plan import CompilePlan
    from ai_compiler.region import Candidate, Scenario, auto_select
    from ai_compiler import ai_strategy as ais
    import task25c_pin_probe as t25c
    t25c.torch = torch
    from p2_multilevel import load_policy
    from run_smolvla import build_batch

    # gate envelope per B (never-relaxed)
    if batch == 2:
        env_src = ROOT / "results" / "task25m_b2_t25m.json"
        env_key = "envelope"
    else:
        env_src = ROOT / "results" / "task25c_pin_probe_t25c.json"
        env_key = "obs_max_abs"
    envelope = json.loads(env_src.read_text())["phases"]["A0_base"][env_key]

    # the robustness protocol's first precondition, established at process
    # STARTUP (capstone pattern): a fresh private inductor cache dir before
    # ANY compile worker exists. All arms share it; pinned installs
    # neutralize .best_config at install (25z45/46). The executor entry
    # accepts the harness-established dir (flowspec_pin_ind_ prefix).
    import tempfile as _tempfile
    _iso_base = os.environ.get(
        "FLOWSPEC_PIN_CACHE_BASE",
        "/cluster/data/users/yjy/FlowSpec/artifacts")
    os.makedirs(_iso_base, exist_ok=True)
    _amb = os.environ.get("TORCHINDUCTOR_CACHE_DIR")
    _ind = _tempfile.mkdtemp(prefix="flowspec_pin_ind_", dir=_iso_base)
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = _ind
    print(f"inductor cache isolated: ambient={_amb} -> private={_ind}",
          flush=True)

    torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    g = torch.Generator().manual_seed(0)
    policy = load_policy()
    obs = {}
    for nm in OBS_NAMES:
        gg = torch.Generator().manual_seed(t25c.OBS_SEEDS[nm])
        obs[nm] = build_batch(policy, "cuda", gg, B=batch)
    ref = {}
    with torch.inference_mode():
        for nm in OBS_NAMES:
            b, n = obs[nm]
            ref[nm] = policy.predict_action_chunk(b, noise=n).cpu().clone()

    # method table: fixed + searches + AI arms
    methods = dict(fixed_methods(batch))
    methods.update({f"random_{k}": v for k, v in
                    search_methods(_RAND_AXES, args.random_k, 26, batch)
                    .items()})
    methods.update({f"budgeted_{k}": v for k, v in
                    search_methods(_BUDGET_AXES, args.budget_k, 26, batch)
                    .items()})
    ai_plans = {}
    for arm in AI_ARMS:
        f = PLAN_DIR / f"{arm}_B{batch}.json"
        if f.exists():
            ai_plans[arm] = json.loads(f.read_text())

    def numerics(run_out):
        om, finite = {}, True
        for nm in OBS_NAMES:
            b, n = obs[nm]
            with torch.inference_mode():
                o = policy.predict_action_chunk(b, noise=n).cpu()
            finite = finite and bool(torch.isfinite(o).all())
            om[nm] = round((o - ref[nm]).abs().max().item(), 6)
        ok, reason = t25c.gate_check({"obs_max_abs": om, "finite": finite},
                                     envelope)
        return om, finite, bool(ok), reason

    def measure(name, plan_dict, wrapper=None):
        plan = (plan_dict if isinstance(plan_dict, CompilePlan)
                else CompilePlan.from_dict(plan_dict))
        rec = {"plan": plan.to_dict()}
        import itertools
        import torch._functorch.aot_autograd as aot_mod
        aot_mod.AOT_COUNTER = itertools.count(0)
        if wrapper is not None:
            wrapper.install()
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        cleanup = None
        try:
            with torch.inference_mode():
                _s, _rep, cleanup = execute_plan(policy, obs["A"][0],
                                                 obs["A"][1], plan)
                rec["install_s"] = round(time.perf_counter() - t0, 1)
                for _ in range(args.warmup):
                    policy.predict_action_chunk(obs["A"][0],
                                                noise=obs["A"][1])
                torch.cuda.synchronize()
                ts = []
                for _ in range(args.iters):
                    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
                    s.record()
                    policy.predict_action_chunk(obs["A"][0],
                                                noise=obs["A"][1])
                    e.record(); torch.cuda.synchronize()
                    ts.append(s.elapsed_time(e))
                xs = sorted(ts)
                rec["p50_ms"] = round(xs[len(xs) // 2], 3)
                rec["p95_ms"] = round(xs[int(0.95 * len(xs)) - 1], 3)
                om, finite, ok, reason = numerics(None)
                rec["obs_max_abs"] = om
                rec["finite"] = finite
                rec["gate_pass"] = ok
                rec["gate_reason"] = reason
                # launch count: SEPARATE profiler loop
                from torch.profiler import profile, ProfilerActivity
                with profile(activities=[ProfilerActivity.CPU,
                                         ProfilerActivity.CUDA]) as prof:
                    with torch.inference_mode():
                        policy.predict_action_chunk(obs["A"][0],
                                                    noise=obs["A"][1])
                    torch.cuda.synchronize()
                launches = sum(ev.count for ev in prof.key_averages()
                               if ev.self_device_time_total > 0)
                rec["kernel_launches_1req"] = launches
                # pin stats come from the EXECUTOR's report (the executor
                # installs/uninstalls the table per plan; a harness-level
                # install would LEAK the wrapper across subsequent methods
                # — task26 jobs 30435/30436 forensic finding).
                if isinstance(_rep, dict) and \
                        isinstance(_rep.get("autotune_pin"), dict):
                    _ap = _rep["autotune_pin"]
                    rec["pin_stats"] = _ap.get("final_stats")
                    rec["pin_misses"] = (_ap.get("final_stats")
                                         or {}).get("misses")
                    rec["pin_bc_neutralized"] = (_ap.get("robustness")
                                                 or {}).get(
                                                     "bc_neutralized")
        except Exception as e:
            import traceback; traceback.print_exc()
            rec["error"] = f"{type(e).__name__}: {str(e)[:200]}"
        finally:
            if cleanup is not None:
                cleanup()
            torch.cuda.empty_cache()
        rec["peak_mem_mb"] = round(torch.cuda.max_memory_allocated() / 1e6, 1)
        print(f"[{name}] " + (f"ERR {rec['error']}" if "error" in rec else
              f"p50={rec['p50_ms']} gate={rec['gate_pass']} "
              f"install={rec['install_s']}s"), flush=True)
        return rec

    results = {"batch": batch, "steps": 10, "iters": args.iters,
               "warmup": args.warmup, "seeds": "fixed (0 / OBS_SEEDS)",
               "gate": "task25c gate_check, never-relaxed, envelope "
                       + str(env_src.name),
               "cache_dir_private": _ind, "cache_dir_ambient": _amb,
               "methods": {}, "search_costs": {}, "isolation": {}}

    # deterministic + search methods
    for name, pd in methods.items():
        # NO harness-level AutotunePin install: execute_plan's executor
        # installs/uninstalls the table per plan-field pin (with the
        # robustness contract enforced + .best_config neutralization +
        # stats in the report). A harness install here LEAKED the wrapper
        # across all subsequent methods (jobs 30435/30436: the t25z33
        # table stayed live during every unpinned arm — inverted mirror
        # of the 25z41/42 unpinned-arm contamination).
        t0 = time.perf_counter()
        results["methods"][name] = measure(name, pd)
        if name.startswith(("random_", "budgeted_")):
            results["search_costs"].setdefault(
                name.split("_")[0], []).append(
                    round(time.perf_counter() - t0, 1))

    # AI arms (parse_plan legality at decision time)
    baseline = CompilePlan.from_dict(fixed_methods(batch)["tc_stepwise"],
                                     source="rules")
    for arm, frag in ai_plans.items():
        try:
            plan = ais.parse_plan(frag, arm, baseline)
            results["methods"][f"AI::{arm}"] = measure(f"AI::{arm}", plan)
        except ValueError as e:
            results["methods"][f"AI::{arm}"] = {"error": f"illegal plan: {e}"}

    # rules_auto_select: gate-filter + min p50 over the measured non-AI pool
    pool = [Candidate(n, r["p50_ms"], r["obs_max_abs"].get("A", 9.9),
                      r.get("finite", False), r.get("install_s", 0.0),
                      0.0, r.get("peak_mem_mb", 0.0),
                      r.get("kernel_launches_1req", 0))
            for n, r in results["methods"].items()
            if not n.startswith("AI::") and "p50_ms" in r
            and r.get("gate_pass")]
    if pool:
        best, ranking, probs = auto_select(
            pool, Scenario.latency_bound(n_runs=1000))
        results["rules_auto_select"] = {
            "picked": best, "problems": probs,
            "note": "deterministic; gate-filtered min-cost over the "
                    "measured non-AI pool (latency scenario)"}

    # post-hoc oracle (reported separately, never an input)
    okm = {n: r for n, r in results["methods"].items()
           if "p50_ms" in r and r.get("gate_pass")}
    results["best_measured_reference"] = (
        min(okm, key=lambda n: okm[n]["p50_ms"]) if okm else None)

    # isolation audit: prompt/plan provenance
    for arm in AI_ARMS:
        f = PLAN_DIR / f"{arm}_B{batch}.json"
        results["isolation"][arm] = {
            "plan_file": str(f.relative_to(ROOT)) if f.exists() else None,
            "plan_last_commit": git_hash(f) if f.exists() else None,
            "prompt_file": str((PROMPT_DIR / f"{arm}.txt").relative_to(ROOT))
            if (PROMPT_DIR / f"{arm}.txt").exists() else None,
            "prompt_last_commit": git_hash(PROMPT_DIR / f"{arm}.txt")
            if (PROMPT_DIR / f"{arm}.txt").exists() else None}

    out = Path(args.out) if args.out else \
        ROOT / "results" / f"task26_p8_methods_B{batch}.json"
    out.write_text(json.dumps(results, indent=1, default=str))
    print("wrote", out, flush=True)


# ---- prompt --------------------------------------------------------------
def do_prompt(args):
    """Login-node: render the AI-arm prompts from CALIBRATION-only context."""
    from ai_compiler import ai_strategy as ais
    from ai_compiler.plan import CompilePlan
    from ai_compiler.mechanisms import gpu_constraints
    cal_path = ROOT / "results" / "p5_calibration.json"
    cal = json.loads(cal_path.read_text()) if cal_path.exists() else {}
    # region times: the newest REAL context-profile artifact (B=1) if present
    region = {"note": "P1 profile (carried)"}
    profs = sorted((ROOT / "results").glob("task3_context_profile_*.json"))
    for p in reversed(profs):
        try:
            d = json.loads(p.read_text())
            if d.get("provenance", {}).get("batch", 1) == 1:
                rm = d["arms"]["pinned_best"]["region_ms"]
                region = {"embed_prefix_ms": rm.get("embed_prefix"),
                          "prefill_vlmf_ms": rm.get("prefill_vlmf"),
                          "denoise_per_step_ms": rm.get("denoise_step"),
                          "source": p.name}
                break
        except Exception:
            continue
    ctx = ais.build_context(
        ir_summary={"nodes": None, "top_ops": [],
                    "dtype": "fp32/bf16 mixed (SmolVLA)"},
        shapes={"action_chunk": [1, 50, 32], "note": "B=1 denoise M=50"},
        region_times_ms=region,
        hw={"gpu": gpu_constraints()["gpu"],
            "sm": "sm_120", "sms": 170, "dtype": "fp32"},
        historical_perf=cal.get("historical_perf", {}))
    baseline = CompilePlan.from_dict(fixed_methods(1)["tc_stepwise"],
                                     source="rules")
    PROMPT_DIR.mkdir(parents=True, exist_ok=True)
    for arm in AI_ARMS:
        prompt = ais.render_prompt(ctx, arm, baseline)
        (PROMPT_DIR / f"{arm}.txt").write_text(prompt)
        print(f"wrote configs/task26_prompts/{arm}.txt ({len(prompt)} chars)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["prompt", "eval"])
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--random-k", type=int, default=8)
    ap.add_argument("--budget-k", type=int, default=4)
    ap.add_argument("--out", default="",
                    help="result JSON path (default results/task26_p8_"
                         "methods_B<batch>.json; use a v2 name to preserve "
                         "the original §5 record)")
    args = ap.parse_args()
    (do_prompt if args.phase == "prompt" else do_eval)(args)


if __name__ == "__main__":
    main()