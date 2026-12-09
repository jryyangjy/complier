"""Phase VI Task 25b: denoise max-autotune probe (census-driven).

Task 25 static census (best-system denoise IR path, job 29503):
  * denoise stream = M=50 tokens, hidden 720, 16 expert layers;
    ~100 GEMM nodes/step post-fuse (8 QKV-fused + 8 q_proj + 16 o_proj +
    16 gate/up-fused + 16 down + 4 fp32 glue) + 32 attention matmuls.
  * Task-23 kernel census: the M=50 GEMM family runs as ONE 32x32-tile
    wmma cuBLASLt kernel (grid [64,4,1] = 256 CTAs ~ 1.5 waves on 170
    SMs, 13% occupancy, avg 6.1us) — o_proj-class GEMMs reach only
    ~11 TFLOPS effective; gate/up-fused ~48 TFLOPS. Latency/wave-bound,
    not FLOP-bound. Denoise GEMM mass ~3.9ms/predict in that family.
  * The hand-written Triton lever is CLOSED (Task 2: P1.3 Triton GEMMs
    lost to cuBLAS at vision sizes) — but max-autotune is a different
    mechanism: inductor benchmarks Triton templates AND aten/cuBLAS per
    unique GEMM shape and PICKS THE WINNER, so it can only deviate where
    a template genuinely beats cuBLASLt's heuristic choice.

Lever is ZERO-CODE: plan axis denoise.mode already accepts
"max-autotune" (COMPILE_MODES; compiler.py ir_mode passthrough). The
probe is a paired E2E comparison on the FULL current best system
(fs_msB_nokv + fuse + fp32_precision=high + vision_batch_cameras +
attention_qk_dtype=bf16), the only diff being denoise.mode.

Arms (paired rotated rounds):
  base / base_dup   denoise.mode=reduce-overhead (current best)
  ma   / ma_dup     denoise.mode=max-autotune

NUMERICS: different kernels => not bit-identical. Gate = obs-A max_abs
< 0.03 vs the eager reference (project convention); the ma-vs-base
arm-to-arm delta is ALSO recorded (isolates the autotune kernel delta
from the pre-existing bf16-QK^T delta of the base system).

PRE-REGISTERED DECISION RULE:
  WIN     = median paired (ma - base) <= -0.3ms AND all ma arms correct
            AND mechanism visible (census kernel-family diff);
  BLOCKED = wins but an ma arm fails the gate;
  NEG     = median > -0.3ms (close the direction, like Task 21).
Noise floors from the dup arms.

COST NOTE: max-autotune autotunes per unique GEMM shape at install;
install_s is recorded per arm. Inductor's persistent cache may make
repeat installs cheaper within/across jobs on the same node.
"""
from __future__ import annotations
import argparse, gc, json, statistics, sys, time
from collections import defaultdict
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


def _plan(denoise_mode):
    d = {"graph_passes": ["per_request_licm", "fuse_shared_input_linears"],
         "prefill": {"compile": True, "mode": "reduce-overhead",
                     "scope": "prefill", "vision": "cg_consolidated",
                     "kv_clone": False},
         "denoise": {"compile": True, "mode": denoise_mode,
                     "cudagraph": True, "granularity": 1,
                     "cudagraph_scope": "per-unit"},
         "cache": "static_cache", "kernel_tier": "default",
         "source": "rules", "mark_step_begin": True,
         "fp32_precision": "high",
         "vision_batch_cameras": True,
         "attention_qk_dtype": "bf16"}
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
    # warmup BEFORE profiling (Task-23 lesson: unprofiled warmup absorbs
    # capture/autotune stragglers out of the trace window)
    for _ in range(3):
        predict_fn(b, noise=n)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU,
                             ProfilerActivity.CUDA]) as prof:
        for _ in range(2):
            predict_fn(b, noise=n)
        torch.cuda.synchronize()
    prof.export_chrome_trace(str(trace_path))
    tr = json.loads(Path(trace_path).read_text())
    events = tr.get("traceEvents", tr) if isinstance(tr, dict) else tr
    kernels = [e for e in events if e.get("cat") == "kernel"]
    agg = defaultdict(lambda: [0, 0.0])
    for e in kernels:
        a = agg[e["name"]]
        a[0] += 1
        a[1] += e.get("dur", 0) / 1000.0
    n_pred = 2
    def fam(name):
        ln = name.lower()
        if "triton" in ln:
            return "triton"
        if "wmma" in ln or "tensorop" in ln or "cutlass" in ln:
            return "cutlass_tc"
        if "sgemm" in ln or "magma" in ln or "simt" in ln:
            return "sgemm"
        return "other"
    fams = defaultdict(lambda: [0, 0.0])
    for k, v in agg.items():
        f = fams[fam(k)]
        f[0] += v[0]
        f[1] += v[1]
    top = sorted(agg.items(), key=lambda kv: -kv[1][1])[:8]
    return {"kernel_launches_per_predict": round(len(kernels) / n_pred, 1),
            "kernel_gpu_ms_per_predict": round(
                sum(e.get("dur", 0) for e in kernels) / 1000.0 / n_pred, 3),
            "families": {f: {"launches": round(v[0] / n_pred, 1),
                             "ms": round(v[1] / n_pred, 3)}
                         for f, v in fams.items()},
            "top_kernels": [{"name": k[:90],
                             "count": round(v[0] / n_pred, 1),
                             "ms": round(v[1] / n_pred, 3)}
                            for k, v in top]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--tag", default="t25bma")
    args = ap.parse_args()
    assert torch.cuda.is_available(), "GPU node required"
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    policy = load_policy()

    obs = {}
    for name, off in (("A", 0), ("B", 101), ("C", 202)):
        g = torch.Generator().manual_seed(1000 + off)
        obs[name] = build_batch(policy, "cuda", g, B=args.batch)

    out = {"protocol": {
               "phase": "task25b_maxautotune_paired",
               "rounds": args.rounds, "iters": args.iters,
               "warmup": args.warmup, "batch": args.batch,
               "design": "paired rotated rounds; ONLY denoise.mode differs "
                         "(reduce-overhead vs max-autotune) on the full best "
                         "system",
               "base_system": "fs_msB_nokv + fuse + fp32_precision=high + "
                              "vision_batch_cameras + attention_qk_dtype=bf16",
               "numerics_note": "max-autotune picks per-shape kernel "
                                "winners => not bit-identical; gate = obs-A "
                                "max_abs < 0.03 vs eager ref; ma-vs-base "
                                "delta recorded separately",
               "decision_rule": "WIN <= -0.3ms median + gate + mechanism; "
                                "BLOCKED = gate fail; NEG = close"},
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

    arm_mode = {"base": "reduce-overhead", "base_dup": "reduce-overhead",
                "ma": "max-autotune", "ma_dup": "max-autotune"}
    names = list(arm_mode)
    plans = {m: _plan(m) for m in set(arm_mode.values())}

    base_outs = {}   # arm -> last-round outputs (for ma-vs-base delta)

    for rnd in range(args.rounds):
        order = names[rnd % len(names):] + names[:rnd % len(names)]
        rrec = {"order": order, "arms": {}}
        for aname in order:
            mode = arm_mode[aname]
            rec = {"round": rnd, "denoise_mode": mode}
            t0 = time.perf_counter()
            try:
                with torch.inference_mode():
                    _s, report, cleanup = execute_plan(
                        policy, obs["A"][0], obs["A"][1], plans[mode])
                    try:
                        rec["install_s"] = round(
                            time.perf_counter() - t0, 1)
                        fp = report.get("fingerprint") or \
                            report.get("plan_fingerprint")
                        rec["report_fingerprint"] = str(fp)[:32] if fp else None
                        worst, finite = 0.0, True
                        obs_max = {}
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
                        rec["obs_max_abs_vs_eager"] = obs_max
                        rec["stale_max_abs"] = round(
                            (outs["A2"] - outs["A"]).abs().max().item(), 6)
                        # arm-to-arm numerics: ma outputs vs the base arm's
                        # most recent outputs (same process, same obs)
                        if aname.startswith("ma") and base_outs.get("base") \
                                is not None:
                            rec["max_abs_vs_base_arm"] = round(
                                (outs["A"] - base_outs["base"]["A"]).abs()
                                .max().item(), 6)
                        if aname.startswith("base"):
                            base_outs["base"] = outs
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
            print(f"[t25b r{rnd}] {aname:9s} p50A={rec.get('p50A', 'ERR')} "
                  f"install_s={rec.get('install_s')} "
                  f"correct={rec.get('correct')} "
                  f"max_abs={rec.get('max_abs_diff')} "
                  f"vs_base={rec.get('max_abs_vs_base_arm')} "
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

    ana = {"paired_ma_minus_base": _paired("ma", "base"),
           "paired_noise_base_dup": _paired("base_dup", "base"),
           "paired_noise_ma_dup": _paired("ma_dup", "ma")}
    for k in ("paired_ma_minus_base", "paired_noise_base_dup",
              "paired_noise_ma_dup"):
        ana[f"median_{k}"] = (round(statistics.median(ana[k]), 3)
                              if ana[k] else None)
    med = ana["median_paired_ma_minus_base"]
    all_ma_correct = all(
        r["arms"].get(a, {}).get("correct") is True
        for r in out["rounds"] for a in ("ma", "ma_dup"))
    ana["all_ma_arms_correct"] = all_ma_correct
    ana["verdict"] = ("WIN" if (med is not None and med <= -0.3
                                and all_ma_correct)
                      else "BLOCKED" if (med is not None and med <= -0.3)
                      else "NEG" if med is not None else "NO_DATA")
    ana["p50A_per_round"] = {n: [r["arms"].get(n, {}).get("p50A")
                                 for r in out["rounds"]] for n in names}
    ana["install_s_per_round"] = {n: [r["arms"].get(n, {}).get("install_s")
                                      for r in out["rounds"]] for n in names}
    ana["correctness"] = {
        n: {"max_abs_diff_A": r["arms"].get(n, {}).get("max_abs_diff"),
            "obs_max_abs_vs_eager": r["arms"].get(n, {}).get("obs_max_abs_vs_eager"),
            "stale_max_abs": r["arms"].get(n, {}).get("stale_max_abs"),
            "correct": r["arms"].get(n, {}).get("correct"),
            "error": r["arms"].get(n, {}).get("error")}
        for r in [out["rounds"][-1]] for n in names}
    out["analysis"] = ana

    # ---- mechanism census (final, per arm) -------------------------------
    ev = {}
    tdir = _artifacts_root() / "task25b" / "traces"
    tdir.mkdir(parents=True, exist_ok=True)
    for aname in names:
        try:
            with torch.inference_mode():
                _s, _r, cleanup = execute_plan(
                    policy, obs["A"][0], obs["A"][1], plans[arm_mode[aname]])
                try:
                    ev[aname] = _kernel_census(policy.predict_action_chunk,
                                               obs["A"][0], obs["A"][1],
                                               tdir / f"{aname}.json")
                finally:
                    cleanup(); gc.collect(); torch.cuda.empty_cache()
        except Exception as e:
            ev[aname] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
        print(f"[t25b census {aname}] gpu_ms="
              f"{ev[aname].get('kernel_gpu_ms_per_predict')} "
              f"fams={ev[aname].get('families')}", flush=True)
    out["census"] = ev

    op = ROOT / "results" / f"task25b_maxautotune_{args.tag}.json"
    op.parent.mkdir(parents=True, exist_ok=True)
    op.write_text(json.dumps(out, indent=2))
    print("wrote", op)
    print("VERDICT:", ana["verdict"],
          "| median_ma_minus_base:", ana["median_paired_ma_minus_base"],
          "| noise floors:", ana["median_paired_noise_base_dup"],
          ana["median_paired_noise_ma_dup"])


if __name__ == "__main__":
    main()