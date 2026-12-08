"""Phase VI Task 13: cudagraph_mark_step_begin as the step-boundary lever.

Task 11 (§10.18) put ~6.3ms/predict of host-side overhead in the prefill/
vision phase: cudagraph-trees input staging (_foreach_copy_ 0.21ms x 14
launches ~ 2.9ms), the Task-4b KV clone (4.71MB D2D + host ops), dynamo
wrapper overhead. Task 12 (§10.19) showed the trees "output overwritten by a
subsequent run" family fires whenever CG outputs are consumed across
generation boundaries, and that the error message's OWN alternative fix —
torch.compiler.cudagraph_mark_step_begin() before each model invocation —
remains untested. This job tests it:

  fs_ai         FROZEN baseline (scope=prefill CG + KV clone + LICM +
                vision=cg_consolidated)                          [reference]
  fs_ai_dup     IDENTICAL plan to fs_ai (harness noise pair)
  fs_msB        frozen + cudagraph_mark_step_begin() wrapped around EVERY
                predict_action_chunk call (inside the measured region)
  fs_msB_nokv   fs_msB + prefill.kv_clone=False (the Task-4 configuration:
                the denoise CG region consumes the prefill CG output KV
                static buffer directly). Task 4 hard-failed this 15/15 WITHOUT
                mark_step_begin; if explicit step boundaries unlock it, the
                4.71MB/request clone (D2D copy + host ops) disappears.

The mark_step_begin wrapper is installed on the policy AFTER execute_plan and
removed before cleanup; it is part of the arm's measured program (the API
call itself is timed). Per-arm error catching: a nokv trees failure does not
kill the other arms' data. CG evidence after the paired rounds: cudaGraphLaunch
count, aten::_foreach_copy_ count (staging), sync census, kernel GPU time.
"""
from __future__ import annotations
import argparse, gc, json, statistics, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import torch
from p2_multilevel import load_policy
from run_smolvla import build_batch
from p6_graph_experiment import _dynamo_counters, _counter_delta, _time_predict
from ai_compiler.plan import CompilePlan
from ai_compiler.compiler import execute_plan

ROOT = Path(__file__).resolve().parents[1]
MAX_ABS_GATE = 0.03


def _region_base():
    return {"graph_passes": [],
            "prefill": {"compile": True, "mode": "default", "scope": "default"},
            "denoise": {"compile": True, "mode": "reduce-overhead", "cudagraph": True,
                        "granularity": 1, "cudagraph_scope": "per-unit"},
            "cache": "static_cache", "kernel_tier": "default", "source": "rules"}


def _plan_frozen(kv_clone=True):
    d = _region_base()
    d["prefill"]["scope"] = "prefill"
    d["prefill"]["mode"] = "reduce-overhead"
    d["prefill"]["vision"] = "cg_consolidated"
    d["prefill"]["kv_clone"] = kv_clone
    d["graph_passes"] = ["per_request_licm"]
    return CompilePlan.from_dict(d)


def _artifacts_root():
    import os
    return Path(os.environ.get(
        "FLOWSPEC_ARTIFACTS", "/cluster/data/users/yjy/FlowSpec/artifacts"))


def _wrap_msb(policy):
    """Wrap predict_action_chunk with cudagraph_mark_step_begin(); return the
    original for restoration."""
    orig = policy.predict_action_chunk

    def _wrapped(*a, __o=orig, **k):
        torch.compiler.cudagraph_mark_step_begin()
        return __o(*a, **k)

    policy.predict_action_chunk = _wrapped
    return orig


def _cg_evidence(policy, b, n, trace_path, msb=False):
    """One profiled predict: graph launches, staging copies, syncs, GPU time."""
    from torch.profiler import profile, ProfilerActivity
    orig = _wrap_msb(policy) if msb else None
    try:
        with profile(activities=[ProfilerActivity.CPU,
                                 ProfilerActivity.CUDA]) as prof:
            policy.predict_action_chunk(b, noise=n)
            torch.cuda.synchronize()
    finally:
        if orig is not None:
            policy.predict_action_chunk = orig
    prof.export_chrome_trace(str(trace_path))
    tr = json.loads(Path(trace_path).read_text())
    events = tr.get("traceEvents", tr) if isinstance(tr, dict) else tr
    gl = [e for e in events if "graphlaunch" in str(e.get("name", "")).lower()]
    fc = [e for e in events if e.get("cat") == "cpu_op"
          and "_foreach_copy_" in str(e.get("name", ""))]
    sy = [e for e in events if e.get("cat") == "cuda_runtime"
          and "streamsync" in str(e.get("name", "")).lower()]
    kernels = [e for e in events if e.get("cat") == "kernel"]
    return {"cuda_graph_launch_events": len(gl),
            "foreach_copy_events": len(fc),
            "stream_sync_events": len(sy),
            "kernel_launches": len(kernels),
            "kernel_gpu_time_ms": round(
                sum(e.get("dur", 0) for e in kernels) / 1000.0, 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--tag", default="t13msb")
    args = ap.parse_args()
    assert torch.cuda.is_available(), "GPU node required"
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    policy = load_policy()

    obs = {}
    for name, off in (("A", 0), ("B", 101), ("C", 202)):
        g = torch.Generator().manual_seed(1000 + off)
        obs[name] = build_batch(policy, "cuda", g, B=1)

    out = {"protocol": {"phase": "task13_mark_step_begin", "rounds": args.rounds,
                        "iters": args.iters, "warmup": args.warmup,
                        "batch": 1, "steps": policy.config.num_steps,
                        "design": "paired rotated rounds, one job; mark_step_begin "
                                  "per predict on the frozen config; nokv arm = "
                                  "Task-4 configuration (no KV clone) under "
                                  "explicit step boundaries",
                        "region_base": _region_base()},
           "eager_ref": {}, "rounds": [], "analysis": {}}

    ref = {}
    try:
        with torch.inference_mode():
            for nm, (b, n) in obs.items():
                ref[nm] = policy.predict_action_chunk(b, noise=n).cpu()
            p50, _ = _time_predict(policy, obs["A"][0], obs["A"][1],
                                   args.iters, args.warmup)
        out["eager_ref"] = {"p50_ms": p50, "ok": True}
        print(f"[eager anchor] p50={p50}ms", flush=True)
    except Exception as e:
        out["eager_ref"] = {"error": f"{type(e).__name__}: {e}"}
        ref = {}
        print("[eager anchor] ERROR", e, flush=True)

    arms = [("fs_ai", _plan_frozen(True), False),
            ("fs_ai_dup", _plan_frozen(True), False),
            ("fs_msB", _plan_frozen(True), True),
            ("fs_msB_nokv", _plan_frozen(False), True)]
    names = [n for n, _, _ in arms]
    plan_of = {n: p for n, p, _ in arms}
    msb_of = {n: m for n, _, m in arms}

    for rnd in range(args.rounds):
        order = names[rnd % len(names):] + names[:rnd % len(names)]
        rrec = {"order": order, "arms": {}}
        for aname in order:
            rec = {"round": rnd, "msb": msb_of[aname]}
            t0 = time.perf_counter()
            try:
                with torch.inference_mode():
                    _s, report, cleanup = execute_plan(policy, obs["A"][0],
                                                       obs["A"][1], plan_of[aname])
                    orig_pac = _wrap_msb(policy) if msb_of[aname] else None
                    try:
                        bo = report.get("boundary_ownership")
                        rec["install_s"] = round(time.perf_counter() - t0, 2)
                        rec["clone_kv"] = (report.get("regions", {})
                                           .get("prefill", {}).get("clone_kv"))
                        rec["boundary_ownership_kv"] = (
                            bo.to_dict() if hasattr(bo, "to_dict") else bo)
                        worst, finite = 0.0, True
                        obs_max = {}
                        c0 = _dynamo_counters()
                        outs = {}
                        for rq in ("A", "B", "C", "A2"):
                            key = "A" if rq == "A2" else rq
                            b, n = obs[key]
                            o = policy.predict_action_chunk(b, noise=n).cpu()
                            outs[rq] = o
                            finite = finite and bool(torch.isfinite(o).all())
                            if rq != "A2" and rq in ref:
                                mad = (o - ref[rq]).abs().max().item()
                                obs_max[rq] = round(mad, 6)
                                worst = max(worst, mad)
                        c1 = _dynamo_counters()
                        rec["req2_4_compile_delta"] = sum(
                            v for k, v in _counter_delta(c0, c1).items()
                            if k in ("frames.ok", "frames.total",
                                     "stats.unique_graphs", "aot_autograd.ok"))
                        rec["obs_max_abs_vs_eager"] = obs_max
                        rec["worst_vs_eager"] = round(worst, 6)
                        rec["stale_max_abs"] = round(
                            (outs["A2"] - outs["A"]).abs().max().item(), 6)
                        p50, raw = _time_predict(policy, obs["A"][0],
                                                 obs["A"][1], args.iters,
                                                 args.warmup)
                        mad_a = obs_max.get("A")
                        rec.update({"p50A": p50,
                                    "raw_ms": [round(x, 3) for x in raw],
                                    "finite": finite,
                                    "max_abs_diff": mad_a,
                                    "correct": bool(finite
                                                    and (mad_a is None
                                                         or mad_a < MAX_ABS_GATE)
                                                    and rec["stale_max_abs"]
                                                    < MAX_ABS_GATE)})
                    finally:
                        if orig_pac is not None:
                            policy.predict_action_chunk = orig_pac
                        cleanup()
                        gc.collect(); torch.cuda.empty_cache()
            except Exception as e:
                import traceback; traceback.print_exc()
                rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
            rrec["arms"][aname] = rec
            print(f"[t13 r{rnd}] {aname:13s} p50A={rec.get('p50A', 'ERR')} "
                  f"correct={rec.get('correct')} max_abs={rec.get('max_abs_diff')} "
                  f"err={str(rec.get('error'))[:120]}", flush=True)
        out["rounds"].append(rrec)

    def _paired(a, b):
        vals = []
        for rrec in out["rounds"]:
            va = rrec["arms"].get(a, {}).get("p50A")
            vb = rrec["arms"].get(b, {}).get("p50A")
            if va is not None and vb is not None:
                vals.append(round(va - vb, 3))
        return vals

    ana = {"paired_msB_minus_ai": _paired("fs_msB", "fs_ai"),
           "paired_msB_nokv_minus_ai": _paired("fs_msB_nokv", "fs_ai"),
           "paired_noise_dup_minus_ai": _paired("fs_ai_dup", "fs_ai"),
           "p50A_per_round": {n: [r["arms"].get(n, {}).get("p50A")
                                  for r in out["rounds"]] for n in names}}
    for k in ("paired_msB_minus_ai", "paired_msB_nokv_minus_ai",
              "paired_noise_dup_minus_ai"):
        ana[f"median_{k}"] = (round(statistics.median(ana[k]), 3)
                              if ana[k] else None)
    ana["correctness"] = {
        n: {"max_abs_diff_A": r["arms"].get(n, {}).get("max_abs_diff"),
            "obs_max_abs_vs_eager": r["arms"].get(n, {}).get("obs_max_abs_vs_eager"),
            "stale_max_abs": r["arms"].get(n, {}).get("stale_max_abs"),
            "correct": r["arms"].get(n, {}).get("correct"),
            "error": r["arms"].get(n, {}).get("error")}
        for r in [out["rounds"][-1]] for n in names}
    out["analysis"] = ana

    ev = {}
    tdir = _artifacts_root() / "task13" / "traces"
    tdir.mkdir(parents=True, exist_ok=True)
    for aname in names:
        try:
            with torch.inference_mode():
                _s, _r, cleanup = execute_plan(policy, obs["A"][0], obs["A"][1],
                                               plan_of[aname])
                try:
                    ev[aname] = _cg_evidence(policy, obs["A"][0], obs["A"][1],
                                             tdir / f"{aname}.json",
                                             msb=msb_of[aname])
                finally:
                    cleanup(); gc.collect(); torch.cuda.empty_cache()
        except Exception as e:
            ev[aname] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
        print(f"[t13 cg_evidence {aname}] {ev[aname]}", flush=True)
    out["cg_evidence"] = ev

    op = ROOT / "results" / f"task13_msb_{args.tag}.json"
    op.parent.mkdir(parents=True, exist_ok=True)
    op.write_text(json.dumps(out, indent=2))
    print("wrote", op)
    print("median_msB_minus_ai:", ana["median_paired_msB_minus_ai"],
          "| median_msB_nokv_minus_ai:",
          ana["median_paired_msB_nokv_minus_ai"],
          "| noise floor:", ana["median_paired_noise_dup_minus_ai"])


if __name__ == "__main__":
    main()