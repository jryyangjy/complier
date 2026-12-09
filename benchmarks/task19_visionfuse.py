"""Phase VI Task 19: does fuse_shared_input_linears ALSO win on the vision body?

SmolVLMVisionAttention computes q/k/v_proj(hidden_states) from ONE shared input
node per layer (modeling_smolvlm.py) -> 27 fusable QKV triples inside the ViT
body. The Task-6 region (encoder+post_layernorm+connector) is compiled via
dynamo (torch.compile(module)) which offers NO FX pass hook; the new
cg_consolidated_export{,_fuse} vision modes route the SAME region through
torch.export -> (optional fuse pass) -> torch.compile(gm).

The Task-18 lesson applies: probe legality on the real graph BEFORE benchmarking
(a silent pass rejection once wasted a full paired run). TASK19_SUBPHASE=probe
installs each export mode once, prints the vision_compiled report (incl. the
fuse pass report / rejection reason) and checks one predict against eager.

Bench arms (paired rotated rounds, B=1/s10; denoise side IDENTICAL everywhere =
current best system with denoise LICM+fuse, so the ONLY axis is vision):
  fs_best           vision=cg_consolidated (dynamo route)     [reference = A]
  fs_best_dup       identical plan (noise pair)
  vis_export        vision=cg_consolidated_export             [route control = C]
  vis_export_dup    identical plan (noise pair)
  vis_export_fuse   vision=cg_consolidated_export_fuse        [treatment = B]
  vis_export_fuse_dup identical plan (noise pair)

Key diffs: B-C = pure pass effect on the vision body; C-A = route-change cost
(export vs dynamo for the same region); B-A = total swap effect.
Correctness gate = obs A only max_abs < 0.03 (Task 9/10/16/18 convention).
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


def _plan(vision="cg_consolidated"):
    d = _region_base()
    d["prefill"]["scope"] = "prefill"
    d["prefill"]["mode"] = "reduce-overhead"
    d["prefill"]["vision"] = vision
    d["prefill"]["kv_clone"] = False
    d["graph_passes"] = ["per_request_licm", "fuse_shared_input_linears"]
    d["mark_step_begin"] = True
    p = CompilePlan.from_dict(d)
    problems = p.validate()
    assert not problems, f"plan illegal: {problems}"
    return p


def _artifacts_root():
    import os
    return Path(os.environ.get(
        "FLOWSPEC_ARTIFACTS", "/cluster/data/users/yjy/FlowSpec/artifacts"))


def _kernel_census(predict_fn, b, n, trace_path):
    from torch.profiler import profile, ProfilerActivity
    with profile(activities=[ProfilerActivity.CPU,
                             ProfilerActivity.CUDA]) as prof:
        predict_fn(b, noise=n)
        torch.cuda.synchronize()
    prof.export_chrome_trace(str(trace_path))
    tr = json.loads(Path(trace_path).read_text())
    events = tr.get("traceEvents", tr) if isinstance(tr, dict) else tr
    kernels = [e for e in events if e.get("cat") == "kernel"]
    gl = [e for e in events if "graphlaunch" in str(e.get("name", "")).lower()]
    from collections import defaultdict
    agg = defaultdict(lambda: [0, 0.0])
    for e in kernels:
        a = agg[e["name"]]
        a[0] += 1; a[1] += e.get("dur", 0) / 1000.0
    top_wmma = {k: v for k, v in agg.items() if "wmma" in k or "tensorop" in k}
    return {"kernel_launches": len(kernels),
            "kernel_gpu_time_ms": round(sum(e.get("dur", 0) for e in kernels) / 1000.0, 3),
            "graph_launch_events": len(gl),
            "gemm_kernel_launches": sum(v[0] for v in top_wmma.values()),
            "gemm_kernel_gpu_ms": round(sum(v[1] for v in top_wmma.values()), 3)}


def _probe(policy, obs, ref):
    """Install each new vision mode once; verify legality + one correct predict."""
    out = {}
    for vision in ("cg_consolidated_export", "cg_consolidated_export_fuse"):
        rec = {}
        t0 = time.perf_counter()
        try:
            with torch.inference_mode():
                _s, report, cleanup = execute_plan(policy, obs[0], obs[1],
                                                   _plan(vision))
                try:
                    rec["install_s"] = round(time.perf_counter() - t0, 1)
                    vc = (report.get("regions", {}).get("prefill", {})
                          .get("vision_compiled"))
                    verr = (report.get("regions", {}).get("prefill", {})
                            .get("vision_error"))
                    rec["vision_compiled"] = vc
                    rec["vision_error"] = verr
                    if vc is None and verr is None:
                        # silent skip = the mode never installed (this happened
                        # once via a hardcoded mode tuple in compiler.py); a
                        # "correct" predict under vision=off proves nothing.
                        rec["error"] = ("vision mode silently not installed: "
                                        "no vision_compiled and no vision_error "
                                        "in the report")
                    o = policy.predict_action_chunk(obs[0], noise=obs[1]).cpu()
                    mad = (o - ref).abs().max().item()
                    rec["max_abs_vs_eager_A"] = round(mad, 6)
                    rec["correct"] = bool(torch.isfinite(o).all()
                                          and mad < MAX_ABS_GATE)
                finally:
                    cleanup()
                    gc.collect(); torch.cuda.empty_cache()
        except Exception as e:
            import traceback; traceback.print_exc()
            rec["error"] = f"{type(e).__name__}: {str(e)[:400]}"
        out[vision] = rec
        print(f"[t19 probe] {vision}: {json.dumps(rec, default=str)[:800]}",
              flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subphase", default="bench", choices=["probe", "bench"])
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--tag", default="t19vis")
    args = ap.parse_args()
    assert torch.cuda.is_available(), "GPU node required"
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    policy = load_policy()

    obs = {}
    for name, off in (("A", 0), ("B", 101), ("C", 202)):
        g = torch.Generator().manual_seed(1000 + off)
        obs[name] = build_batch(policy, "cuda", g, B=args.batch)

    if args.subphase == "probe":
        ref = {}
        with torch.inference_mode():
            for nm, (b, n) in obs.items():
                ref[nm] = policy.predict_action_chunk(b, noise=n).cpu()
        probe = _probe(policy, obs["A"], ref["A"])
        op = ROOT / "results" / f"task19_probe_{args.tag}.json"
        op.write_text(json.dumps({"probe": probe}, indent=2, default=str))
        print("wrote", op)
        return

    out = {"protocol": {"phase": "task19_vision_fuse_paired",
                        "rounds": args.rounds, "iters": args.iters,
                        "warmup": args.warmup, "batch": args.batch,
                        "steps": policy.config.num_steps,
                        "design": "paired rotated rounds; ONLY the vision axis "
                                  "varies (denoise = LICM+fuse everywhere); "
                                  "B-C = pass effect, C-A = route cost",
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
        print("[eager anchor] ERROR", e, flush=True)

    arms = [("fs_best", _plan("cg_consolidated")),
            ("fs_best_dup", _plan("cg_consolidated")),
            ("vis_export", _plan("cg_consolidated_export")),
            ("vis_export_dup", _plan("cg_consolidated_export")),
            ("vis_export_fuse", _plan("cg_consolidated_export_fuse")),
            ("vis_export_fuse_dup", _plan("cg_consolidated_export_fuse"))]
    names = [n for n, _ in arms]
    plan_of = dict(arms)

    for rnd in range(args.rounds):
        order = names[rnd % len(names):] + names[:rnd % len(names)]
        rrec = {"order": order, "arms": {}}
        for aname in order:
            plan = plan_of[aname]
            rec = {"round": rnd, "vision": plan.prefill.vision}
            t0 = time.perf_counter()
            try:
                with torch.inference_mode():
                    _s, report, cleanup = execute_plan(policy, obs["A"][0],
                                                       obs["A"][1], plan)
                    try:
                        rec["install_s"] = round(time.perf_counter() - t0, 2)
                        rec["passes"] = report.get("passes", [])
                        vc = (report.get("regions", {}).get("prefill", {})
                              .get("vision_compiled"))
                        rec["vision_compiled"] = vc
                        rec["vision_error"] = (report.get("regions", {})
                                               .get("prefill", {})
                                               .get("vision_error"))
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
            print(f"[t19 r{rnd}] {aname:20s} p50A={rec.get('p50A', 'ERR')} "
                  f"correct={rec.get('correct')} max_abs={rec.get('max_abs_diff')} "
                  f"verr={str(rec.get('vision_error'))[:80]} "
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

    ana = {"paired_fuse_minus_export": _paired("vis_export_fuse", "vis_export"),
           "paired_export_minus_best": _paired("vis_export", "fs_best"),
           "paired_fuse_minus_best": _paired("vis_export_fuse", "fs_best"),
           "paired_noise_best_dup": _paired("fs_best_dup", "fs_best"),
           "paired_noise_export_dup": _paired("vis_export_dup", "vis_export"),
           "paired_noise_fuse_dup": _paired("vis_export_fuse_dup",
                                            "vis_export_fuse"),
           "p50A_per_round": {n: [r["arms"].get(n, {}).get("p50A")
                                  for r in out["rounds"]] for n in names}}
    for k in ("paired_fuse_minus_export", "paired_export_minus_best",
              "paired_fuse_minus_best", "paired_noise_best_dup",
              "paired_noise_export_dup", "paired_noise_fuse_dup"):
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
    tdir = _artifacts_root() / "task19" / "traces"
    tdir.mkdir(parents=True, exist_ok=True)
    for aname in names:
        try:
            with torch.inference_mode():
                _s, _r, cleanup = execute_plan(policy, obs["A"][0], obs["A"][1],
                                               plan_of[aname])
                try:
                    ev[aname] = _kernel_census(policy.predict_action_chunk,
                                               obs["A"][0], obs["A"][1],
                                               tdir / f"{aname}.json")
                finally:
                    cleanup(); gc.collect(); torch.cuda.empty_cache()
        except Exception as e:
            ev[aname] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
        print(f"[t19 census {aname}] {ev[aname]}", flush=True)
    out["census"] = ev

    op = ROOT / "results" / f"task19_visionfuse_{args.tag}.json"
    op.parent.mkdir(parents=True, exist_ok=True)
    op.write_text(json.dumps(out, indent=2))
    print("wrote", op)
    print("median_fuse_minus_export:", ana["median_paired_fuse_minus_export"],
          "| export_minus_best:", ana["median_paired_export_minus_best"],
          "| noise floors:", ana["median_paired_noise_best_dup"],
          ana["median_paired_noise_export_dup"],
          ana["median_paired_noise_fuse_dup"])


if __name__ == "__main__":
    main()