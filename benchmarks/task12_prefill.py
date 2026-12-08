"""Phase VI Task 12: prefill-phase compile strategies vs the frozen system.

Task 11 (§10.18) localized the frozen system's ~6.3ms non-kernel residual to
HOST-SIDE overhead CONCENTRATED IN THE PREFILL/VISION PHASE: eager embeddings
Python + boolean-mask syncs (aten::nonzero 2.4-2.8ms, index_put_/nonzero gap
2.127ms), cudagraph-trees input staging (_foreach_copy_ 0.21ms x 14 launches),
and dynamo wrapper overhead (Cache Lookup 17-45% of idle-phase host time). The
denoise loop is packed (~0.08ms/step, sync-free). This job attacks that
residual with TWO compile strategies for the prefill phase, paired against the
frozen baseline:

  fs_ai        FROZEN baseline: scope=prefill CG + KV clone + LICM +
               vision=cg_consolidated (embeddings stay eager)   [reference]
  fs_ai_dup    IDENTICAL plan to fs_ai (harness noise pair)
  fs_full_def  Arm A: scope=full + mode=default + vision=off + LICM — the
               WHOLE prefill (embed_prefix + VLM forward) inductor-compiled
               with mode "default" (fusion, NO CUDA graphs anywhere in
               prefill). Zero new code (Task 5 proved this compiles; its
               failure was runtime CAPTURE with reduce-overhead). Trades the
               prefill CG win (~-1.4ms, Task 4b) for eliminating ALL eager
               prefill Python/mask overhead.
  fs_embexp    Arm B: scope=embed_export (NEW) + mode=reduce-overhead +
               vision=off + LICM — the WHOLE embed_prefix (vision tower +
               lang/state embeddings) exported to one FX graph,
               functionalize_index_put applied, captured with reduce-overhead
               (the Task-10-proven export path). vlmf keeps its CG + KV clone.
               Boundary: the 3-tuple outputs are CG static buffers consumed
               across generations (embs -> vlmf CG; pad_masks -> denoise CG
               LICM input + eager reads) — trees' storage-access-error family
               (jobs 29330 no-clone / 29331 embs-only-clone both failed), so
               the ENTIRE tuple is cloned eagerly OUTSIDE the capture (Task
               4b mechanism, ~31KB). Keeps the prefill CG win AND captures
               the embeddings region.

Paired protocol (Task 9/10): rotated arm order per round, same job/policy/
batches; within-job paired diffs only (cross-job absolute values are not
comparable). Correctness gate = Task 9 convention: obs A ONLY, max_abs < 0.03
(B/C recorded per-obs as informational — all-obs max gate fails even the
frozen baseline, Task 10 §10.17 lesson). Per-arm error catching so a failed
Arm B install does not kill Arm A / baseline data.

After the paired rounds: CG mechanism evidence (cudaGraphLaunch count + kernel
GPU time) once per arm under the profiler — expected launch structure:
fs_ai ~12 (vision body + prefill VLM + 10 denoise), fs_full_def ~10 (denoise
only — no prefill CG), fs_embexp ~12 (vlmf + embed_prefix + 10 denoise).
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
    """Task 1.5 compiled_unopt region spec (same as the task2/task9/10 harness)."""
    return {"graph_passes": [],
            "prefill": {"compile": True, "mode": "default", "scope": "default"},
            "denoise": {"compile": True, "mode": "reduce-overhead", "cudagraph": True,
                        "granularity": 1, "cudagraph_scope": "per-unit"},
            "cache": "static_cache", "kernel_tier": "default", "source": "rules"}


def _plan(scope, mode, vision, passes=()):
    d = _region_base()
    d["prefill"]["scope"] = scope
    d["prefill"]["mode"] = mode
    d["prefill"]["vision"] = vision
    d["graph_passes"] = list(passes)
    return CompilePlan.from_dict(d)


def _frozen():
    return _plan("prefill", "reduce-overhead", "cg_consolidated",
                 ["per_request_licm"])


def _artifacts_root():
    import os
    return Path(os.environ.get(
        "FLOWSPEC_ARTIFACTS", "/cluster/data/users/yjy/FlowSpec/artifacts"))


def _cg_evidence(policy, b, n, trace_path):
    """One profiled predict: cudaGraphLaunch count + kernel GPU time."""
    from torch.profiler import profile, ProfilerActivity
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        policy.predict_action_chunk(b, noise=n)
        torch.cuda.synchronize()
    prof.export_chrome_trace(str(trace_path))
    tr = json.loads(Path(trace_path).read_text())
    events = tr.get("traceEvents", tr) if isinstance(tr, dict) else tr
    gl = [e for e in events if "graphlaunch" in str(e.get("name", "")).lower()]
    kernels = [e for e in events if e.get("cat") == "kernel"]
    return {"cuda_graph_launch_events": len(gl),
            "kernel_launches": len(kernels),
            "kernel_gpu_time_ms": round(
                sum(e.get("dur", 0) for e in kernels) / 1000.0, 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--tag", default="t12pre")
    args = ap.parse_args()
    assert torch.cuda.is_available(), "GPU node required"
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    policy = load_policy()

    # 3 noise observations on seed 0 (A measured; B/C correctness cross-checks)
    obs = {}
    for name, off in (("A", 0), ("B", 101), ("C", 202)):
        g = torch.Generator().manual_seed(1000 + off)
        obs[name] = build_batch(policy, "cuda", g, B=1)

    out = {"protocol": {"phase": "task12_prefill_compile", "rounds": args.rounds,
                        "iters": args.iters, "warmup": args.warmup,
                        "batch": 1, "steps": policy.config.num_steps,
                        "design": "paired rotated rounds, one job; two prefill "
                                  "compile strategies vs frozen (Arm A "
                                  "scope=full+default no-CG, Arm B new scope="
                                  "embed_export whole-embed_prefix export CG); "
                                  "fs_ai_dup is the reproducibility pair",
                        "region_base": _region_base()},
           "eager_ref": {}, "rounds": [], "analysis": {}}

    # eager reference (correctness ground truth) + eager timing anchor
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

    arms = [("fs_ai", _frozen()),
            ("fs_ai_dup", _frozen()),
            ("fs_full_def", _plan("full", "default", "off",
                                  ["per_request_licm"])),
            ("fs_embexp", _plan("embed_export", "reduce-overhead", "off",
                                ["per_request_licm"]))]
    names = [n for n, _ in arms]
    plan_of = {n: p for n, p in arms}

    for rnd in range(args.rounds):
        order = names[rnd % len(names):] + names[:rnd % len(names)]
        rrec = {"order": order, "arms": {}}
        for aname in order:
            rec = {"round": rnd}
            t0 = time.perf_counter()
            try:
                with torch.inference_mode():
                    _s, report, cleanup = execute_plan(policy, obs["A"][0],
                                                       obs["A"][1], plan_of[aname])
                    try:
                        bo = report.get("boundary_ownership")
                        bov = report.get("boundary_ownership_vision")
                        boe = report.get("boundary_ownership_embed")
                        rec["install_s"] = round(time.perf_counter() - t0, 2)
                        rec["regions"] = report.get("regions_installed")
                        rec["prefill_region"] = (report.get("regions", {})
                                                 .get("prefill", {}))
                        rec["embed_export_caveat"] = report.get("embed_export_caveat")
                        # snapshot AFTER measurement predicts (Task 7 fix)
                        rec["boundary_ownership"] = {
                            "kv": bo.to_dict() if hasattr(bo, "to_dict") else bo,
                            "vision": bov.to_dict() if hasattr(bov, "to_dict")
                            else bov,
                            "embed": boe.to_dict() if hasattr(boe, "to_dict")
                            else boe}
                        # correctness: 3 observations vs eager + stale re-run.
                        # Gate = Task 9 convention: obs A ONLY, max_abs < 0.03.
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
                        cleanup()
                        gc.collect(); torch.cuda.empty_cache()
            except Exception as e:
                import traceback; traceback.print_exc()
                rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
            rrec["arms"][aname] = rec
            print(f"[t12 r{rnd}] {aname:12s} p50A={rec.get('p50A', 'ERR')} "
                  f"correct={rec.get('correct')} max_abs={rec.get('max_abs_diff')} "
                  f"err={str(rec.get('error'))[:120]}", flush=True)
        out["rounds"].append(rrec)

    # ---- analysis: same-round paired diffs ----
    def _paired(a, b):
        vals = []
        for rrec in out["rounds"]:
            va = rrec["arms"].get(a, {}).get("p50A")
            vb = rrec["arms"].get(b, {}).get("p50A")
            if va is not None and vb is not None:
                vals.append(round(va - vb, 3))
        return vals

    ana = {"paired_full_def_minus_ai": _paired("fs_full_def", "fs_ai"),
           "paired_embexp_minus_ai": _paired("fs_embexp", "fs_ai"),
           "paired_noise_dup_minus_ai": _paired("fs_ai_dup", "fs_ai"),
           "p50A_per_round": {n: [r["arms"].get(n, {}).get("p50A")
                                  for r in out["rounds"]] for n in names}}
    for k in ("paired_full_def_minus_ai", "paired_embexp_minus_ai",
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

    # ---- CG mechanism evidence (after paired rounds; clean eager state) ----
    ev = {}
    tdir = _artifacts_root() / "task12" / "traces"
    tdir.mkdir(parents=True, exist_ok=True)
    for aname in names:
        try:
            with torch.inference_mode():
                _s, _r, cleanup = execute_plan(policy, obs["A"][0], obs["A"][1],
                                               plan_of[aname])
                try:
                    ev[aname] = _cg_evidence(policy, obs["A"][0], obs["A"][1],
                                             tdir / f"{aname}.json")
                finally:
                    cleanup(); gc.collect(); torch.cuda.empty_cache()
        except Exception as e:
            ev[aname] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
        print(f"[t12 cg_evidence {aname}] {ev[aname]}", flush=True)
    out["cg_evidence"] = ev

    op = ROOT / "results" / f"task12_prefill_{args.tag}.json"
    op.parent.mkdir(parents=True, exist_ok=True)
    op.write_text(json.dumps(out, indent=2))
    print("wrote", op)
    print("median_full_def_minus_ai:", ana["median_paired_full_def_minus_ai"],
          "| median_embexp_minus_ai:", ana["median_paired_embexp_minus_ai"],
          "| noise floor:", ana["median_paired_noise_dup_minus_ai"])


if __name__ == "__main__":
    main()