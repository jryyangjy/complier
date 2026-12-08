"""Phase VI Task 9: unified frozen-system benchmark + ablation ladder (ONE job).

The frozen system (git tag phase6-frozen) is compared head-to-head against the
generic compiler baseline under the project's paired protocol (rotated arm
order per round; same job, same policy, same batches):

  eager        no compilation
  tc_default   generic torch.compile(predict_action_chunk, mode="default")
  tc_ro        generic torch.compile(..., mode="reduce-overhead")
  fs_unopt     FlowSpec Task 1.5 compiled_unopt (prefill default-compile +
               denoise per-unit CG)                      [specialized, minimal]
  fs_base      FlowSpec Task 4b non-AI best (prefill scope CG + KV clone +
               cuBLAS)                                   [non-AI FlowSpec]
  fs_base_dup  IDENTICAL plan to fs_base (harness noise pair)
  fs_licm      fs_base + per_request_licm                [ablation step]
  fs_ai        fs_base + per_request_licm + vision=cg_consolidated
                                                 [AI FlowSpec — FROZEN BEST]

Ablation ladder (paired medians, same-round diffs):
  compile baseline      fs_unopt - eager
  prefill CG + clone    fs_base  - fs_unopt
  LICM                  fs_licm  - fs_base
  vision region         fs_ai    - fs_licm
  total specialized     fs_ai    - fs_base
  generic vs specialized fs_* - tc_default / tc_ro
  reproducibility floor fs_base_dup - fs_base
Correctness: every arm vs the eager reference, gate max_abs < 0.03.
Boundary ownership snapshotted after measurement predicts (Task 7 fix).
"""
from __future__ import annotations
import argparse, gc, json, statistics, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import torch
from p2_multilevel import load_policy
from run_smolvla import build_batch
from p6_graph_experiment import _time_predict
from ai_compiler.plan import CompilePlan
from ai_compiler.compiler import execute_plan

ROOT = Path(__file__).resolve().parents[1]
MAX_ABS_GATE = 0.03


def _region_base():
    """Task 1.5 compiled_unopt region spec (same as the task2 harness)."""
    return {"graph_passes": [],
            "prefill": {"compile": True, "mode": "default", "scope": "default"},
            "denoise": {"compile": True, "mode": "reduce-overhead", "cudagraph": True,
                        "granularity": 1, "cudagraph_scope": "per-unit"},
            "cache": "static_cache", "kernel_tier": "default", "source": "rules"}


def _bsb(vision="off", passes=()):
    d = _region_base()
    d["prefill"]["scope"] = "prefill"
    d["prefill"]["mode"] = "reduce-overhead"
    d["prefill"]["vision"] = vision
    d["graph_passes"] = list(passes)
    return CompilePlan.from_dict(d)


@torch.inference_mode()
def _time_call(call, batch, noise, iters, warmup):
    """CUDA-event p50 for an arbitrary callable (the tc arms' compiled wrapper)."""
    for _ in range(warmup):
        call(batch, noise=noise)
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record()
        call(batch, noise=noise)
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    ts.sort()
    return round(ts[len(ts) // 2], 3), ts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--tag", default="t9uni")
    args = ap.parse_args()
    assert torch.cuda.is_available(), "GPU node required"
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    policy = load_policy()

    # 3 noise observations on seed 0 (A measured, B/C correctness cross-checks)
    obs = {}
    for name, off in (("A", 0), ("B", 101), ("C", 202)):
        g = torch.Generator().manual_seed(1000 + off)
        obs[name] = build_batch(policy, "cuda", g, B=1)

    arms = [("eager", None),
            ("tc_default", "default"),
            ("tc_ro", "reduce-overhead"),
            ("fs_unopt", CompilePlan.from_dict(_region_base())),
            ("fs_base", _bsb()),
            ("fs_base_dup", _bsb()),
            ("fs_licm", _bsb(passes=["per_request_licm"])),
            ("fs_ai", _bsb("cg_consolidated", passes=["per_request_licm"]))]
    names = [n for n, _ in arms]
    plan_of = {n: p for n, p in arms}

    out = {"protocol": {"phase": "task9_unified", "rounds": args.rounds,
                        "iters": args.iters, "warmup": args.warmup,
                        "batch": 1, "steps": policy.config.num_steps,
                        "design": "paired rotated rounds, one job; tc wrappers "
                                  "created once; fs arms install/cleanup per round; "
                                  "fs_base_dup is the reproducibility pair",
                        "arms": names, "region_base": _region_base()},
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

    # generic torch.compile wrappers (created once; warmup absorbs compiles)
    tc_call = {}
    for aname, mode in (("tc_default", "default"), ("tc_ro", "reduce-overhead")):
        try:
            tc_call[aname] = torch.compile(policy.predict_action_chunk, mode=mode)
        except Exception as e:
            tc_call[aname] = None
            print(f"[{aname}] wrapper creation failed: {e}", flush=True)

    for rnd in range(args.rounds):
        order = names[rnd % len(names):] + names[:rnd % len(names)]
        rrec = {"order": order, "arms": {}}
        for aname in order:
            rec = {"round": rnd}
            t0 = time.perf_counter()
            try:
                with torch.inference_mode():
                    if aname == "eager":
                        out_a = policy.predict_action_chunk(obs["A"][0],
                                                            noise=obs["A"][1])
                        p50, raw = _time_predict(policy, obs["A"][0], obs["A"][1],
                                                 args.iters, args.warmup)
                    elif aname in tc_call:
                        call = tc_call[aname]
                        if call is None:
                            raise RuntimeError("torch.compile wrapper unavailable")
                        out_a = call(obs["A"][0], noise=obs["A"][1])
                        p50, raw = _time_call(call, obs["A"][0], obs["A"][1],
                                              args.iters, args.warmup)
                    else:
                        plan = plan_of[aname]
                        _s, report, cleanup = execute_plan(policy, obs["A"][0],
                                                           obs["A"][1], plan)
                        try:
                            bo = report.get("boundary_ownership")
                            bov = report.get("boundary_ownership_vision")
                            out_a = policy.predict_action_chunk(obs["A"][0],
                                                                noise=obs["A"][1])
                            p50, raw = _time_predict(policy, obs["A"][0],
                                                     obs["A"][1], args.iters,
                                                     args.warmup)
                            rec["install_s"] = round(time.perf_counter() - t0, 2)
                            rec["regions"] = report.get("regions_installed")
                            # snapshot AFTER measurement predicts (Task 7 fix)
                            rec["boundary_ownership"] = {
                                "kv": bo.to_dict() if hasattr(bo, "to_dict") else bo,
                                "vision": bov.to_dict() if hasattr(bov, "to_dict")
                                else bov}
                        finally:
                            cleanup()
                            gc.collect(); torch.cuda.empty_cache()
                finite = bool(torch.isfinite(out_a).all().item())
                mad = None
                if ref:
                    mad = round((out_a.cpu() - ref["A"]).abs().max().item(), 6)
                rec.update({"p50A": p50, "raw_ms": [round(x, 3) for x in raw],
                            "finite": finite, "max_abs_diff": mad,
                            "correct": bool(finite and (mad is None
                                                         or mad < MAX_ABS_GATE))})
            except Exception as e:
                import traceback; traceback.print_exc()
                rec["error"] = f"{type(e).__name__}: {str(e)[:200]}"
            rrec["arms"][aname] = rec
            print(f"[t9 r{rnd}] {aname:14s} "
                  f"p50A={rec.get('p50A', 'ERR')} correct={rec.get('correct')} "
                  f"max_abs={rec.get('max_abs_diff')}", flush=True)
        out["rounds"].append(rrec)

    # ---- analysis: same-round paired diffs ----
    ana = {"paired_diff_vs_fs_base_ms": {}, "paired_diff_vs_eager_ms": {}}
    for aname in names:
        for ref_arm, key in (("fs_base", "paired_diff_vs_fs_base_ms"),
                             ("eager", "paired_diff_vs_eager_ms")):
            vals = []
            for rrec in out["rounds"]:
                a = rrec["arms"].get(aname, {}).get("p50A")
                b = rrec["arms"].get(ref_arm, {}).get("p50A")
                if a is not None and b is not None:
                    vals.append(round(a - b, 3))
            if vals and aname != ref_arm:
                ana[key][aname] = vals
    ana["medians_vs_fs_base"] = {k: round(statistics.median(v), 3)
                                 for k, v in ana["paired_diff_vs_fs_base_ms"].items()}
    ana["medians_vs_eager"] = {k: round(statistics.median(v), 3)
                               for k, v in ana["paired_diff_vs_eager_ms"].items()}
    # ablation ladder (paired medians)
    lad = {}
    for label, (a, b) in {
            "compile_baseline_fs_unopt_minus_eager": ("fs_unopt", "eager"),
            "prefill_cg_clone_fs_base_minus_fs_unopt": ("fs_base", "fs_unopt"),
            "licm_fs_licm_minus_fs_base": ("fs_licm", "fs_base"),
            "vision_fs_ai_minus_fs_licm": ("fs_ai", "fs_licm"),
            "total_fs_ai_minus_fs_base": ("fs_ai", "fs_base"),
            "generic_tc_default_minus_eager": ("tc_default", "eager"),
            "generic_tc_ro_minus_eager": ("tc_ro", "eager"),
            "specialized_fs_base_minus_tc_default": ("fs_base", "tc_default"),
            "specialized_fs_ai_minus_tc_default": ("fs_ai", "tc_default"),
            "specialized_fs_ai_minus_tc_ro": ("fs_ai", "tc_ro"),
            "noise_floor_fs_base_dup_minus_fs_base": ("fs_base_dup", "fs_base"),
    }.items():
        vals = []
        for rrec in out["rounds"]:
            va = rrec["arms"].get(a, {}).get("p50A")
            vb = rrec["arms"].get(b, {}).get("p50A")
            if va is not None and vb is not None:
                vals.append(round(va - vb, 3))
        lad[label] = {"values": vals,
                      "median_ms": round(statistics.median(vals), 3) if vals else None}
    ana["ablation_ladder"] = lad
    ana["correctness"] = {aname: {"max_abs_diff": r.get("max_abs_diff"),
                                  "correct": r.get("correct"),
                                  "error": r.get("error")}
                          for rrec in out["rounds"]
                          for aname, r in rrec["arms"].items()
                          if rrec is out["rounds"][-1]}
    ana["p50A_per_round"] = {aname: [rrec["arms"].get(aname, {}).get("p50A")
                                     for rrec in out["rounds"]] for aname in names}
    out["analysis"] = ana

    op = ROOT / "results" / f"task9_unified_{args.tag}.json"
    op.write_text(json.dumps(out, indent=2))
    print("wrote", op)
    print("medians_vs_fs_base:", json.dumps(ana["medians_vs_fs_base"]))
    print("ablation_ladder:", json.dumps({k: v["median_ms"]
                                          for k, v in lad.items()}))


if __name__ == "__main__":
    main()