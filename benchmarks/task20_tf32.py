"""Phase VI Task 20: TF32 probe for the fp32-attention stragglers (~2.5ms).

§10.27 root cause: smolvlm_with_expert.eager_attention_forward upcasts Q/K
to fp32 ("match original eager implementation") and runs QK^T as an fp32
batched GEMM — 16/step x 10 steps, uniform through the denoise loop; the
Task-16/18 census shows these as magma_sgemmEx/simt_sgemm (non-tensor-core,
~2.5ms/predict at B=2). Nothing in the codebase sets allow_tf32, so these
run true IEEE fp32 on cuBLAS.

Zero-code lever probe: torch.backends.cuda.matmul.allow_tf32 = True lets
cuBLAS use TF32 tensor cores for fp32 GEMMs. The flag is process-global, so
arms TOGGLE it around execute_plan (capture-time kernel choice is what the
CUDA graph freezes) and around the timed region.

Arms (paired rotated rounds, current best system = LICM+fuse+msB+nokv):
  tf32off / tf32off_dup   allow_tf32=False (reference)
  tf32on  / tf32on_dup    allow_tf32=True

NUMERICS CONVENTION CHANGE: TF32 has a 10-bit mantissa — outputs will
differ from the fp32-exact reference beyond bit-identity. Gate = the usual
obs-A max_abs < 0.03 convention; the delta vs the eager ref is recorded per
arm. (Downstream task success has never been measured in this project; every
"correct" verdict here is an output-difference convention.)

Census adds an sgemm-specific field (count + ms of *sgemm* kernels) so the
mechanism is directly visible: TF32 should REPLACE magma/simt sgemm kernels
with tensor-core kernels (picked up by the wmma/tensorop filter).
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


def _plan():
    d = {"graph_passes": ["per_request_licm", "fuse_shared_input_linears"],
         "prefill": {"compile": True, "mode": "reduce-overhead",
                     "scope": "prefill", "vision": "cg_consolidated",
                     "kv_clone": False},
         "denoise": {"compile": True, "mode": "reduce-overhead",
                     "cudagraph": True, "granularity": 1,
                     "cudagraph_scope": "per-unit"},
         "cache": "static_cache", "kernel_tier": "default",
         "source": "rules", "mark_step_begin": True}
    p = CompilePlan.from_dict(d)
    problems = p.validate()
    assert not problems, f"plan illegal: {problems}"
    return p


def _artifacts_root():
    import os
    return Path(os.environ.get(
        "FLOWSPEC_ARTIFACTS", "/cluster/data/users/yjy/FlowSpec/artifacts"))


def _set_tf32(on):
    torch.backends.cuda.matmul.allow_tf32 = bool(on)
    return torch.backends.cuda.matmul.allow_tf32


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
    from collections import defaultdict
    agg = defaultdict(lambda: [0, 0.0])
    for e in kernels:
        a = agg[e["name"]]
        a[0] += 1; a[1] += e.get("dur", 0) / 1000.0
    tc = {k: v for k, v in agg.items() if "wmma" in k or "tensorop" in k}
    sg = {k: v for k, v in agg.items() if "sgemm" in k.lower()}
    return {"kernel_launches": len(kernels),
            "kernel_gpu_time_ms": round(sum(e.get("dur", 0) for e in kernels) / 1000.0, 3),
            "gemm_kernel_launches": sum(v[0] for v in tc.values()),
            "gemm_kernel_gpu_ms": round(sum(v[1] for v in tc.values()), 3),
            "sgemm_kernel_launches": sum(v[0] for v in sg.values()),
            "sgemm_kernel_gpu_ms": round(sum(v[1] for v in sg.values()), 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--tag", default="t20tf32")
    args = ap.parse_args()
    assert torch.cuda.is_available(), "GPU node required"
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    print("allow_tf32 default:",
          torch.backends.cuda.matmul.allow_tf32, flush=True)
    policy = load_policy()

    obs = {}
    for name, off in (("A", 0), ("B", 101), ("C", 202)):
        g = torch.Generator().manual_seed(1000 + off)
        obs[name] = build_batch(policy, "cuda", g, B=args.batch)

    out = {"protocol": {"phase": "task20_tf32_paired", "rounds": args.rounds,
                        "iters": args.iters, "warmup": args.warmup,
                        "batch": args.batch,
                        "design": "paired rotated rounds; ONLY "
                                  "allow_tf32 toggles around execute_plan "
                                  "(capture) + timed region",
                        "numerics_note": "TF32 = convention change, gate = "
                                         "obs-A max_abs < 0.03"},
           "eager_ref": {}, "rounds": [], "analysis": {}}

    ref = {}
    try:
        with torch.inference_mode():
            _set_tf32(False)   # eager reference under the DEFAULT convention
            for nm, (b, n) in obs.items():
                ref[nm] = policy.predict_action_chunk(b, noise=n).cpu()
            p50, _ = _time_predict(policy, obs["A"][0], obs["A"][1],
                                   args.iters, args.warmup)
        out["eager_ref"] = {"p50_ms": p50, "ok": True,
                            "allow_tf32": False}
        print(f"[eager anchor] p50={p50}ms", flush=True)
    except Exception as e:
        out["eager_ref"] = {"error": f"{type(e).__name__}: {e}"}
        print("[eager anchor] ERROR", e, flush=True)

    arms = [("tf32off", False), ("tf32off_dup", False),
            ("tf32on", True), ("tf32on_dup", True)]
    names = [n for n, _ in arms]
    tf32_of = dict(arms)
    plan = _plan()

    for rnd in range(args.rounds):
        order = names[rnd % len(names):] + names[:rnd % len(names)]
        rrec = {"order": order, "arms": {}}
        for aname in order:
            on = tf32_of[aname]
            rec = {"round": rnd, "allow_tf32": on}
            t0 = time.perf_counter()
            try:
                _set_tf32(on)
                with torch.inference_mode():
                    _s, report, cleanup = execute_plan(policy, obs["A"][0],
                                                       obs["A"][1], plan)
                    try:
                        rec["install_s"] = round(time.perf_counter() - t0, 2)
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
            finally:
                _set_tf32(False)
            rrec["arms"][aname] = rec
            print(f"[t20 r{rnd}] {aname:12s} p50A={rec.get('p50A', 'ERR')} "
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

    ana = {"paired_on_minus_off": _paired("tf32on", "tf32off"),
           "paired_noise_off_dup": _paired("tf32off_dup", "tf32off"),
           "paired_noise_on_dup": _paired("tf32on_dup", "tf32on"),
           "p50A_per_round": {n: [r["arms"].get(n, {}).get("p50A")
                                  for r in out["rounds"]] for n in names}}
    for k in ("paired_on_minus_off", "paired_noise_off_dup",
              "paired_noise_on_dup"):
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
    tdir = _artifacts_root() / "task20" / "traces"
    tdir.mkdir(parents=True, exist_ok=True)
    for aname in names:
        try:
            _set_tf32(tf32_of[aname])
            with torch.inference_mode():
                _s, _r, cleanup = execute_plan(policy, obs["A"][0],
                                               obs["A"][1], plan)
                try:
                    ev[aname] = _kernel_census(policy.predict_action_chunk,
                                               obs["A"][0], obs["A"][1],
                                               tdir / f"{aname}.json")
                finally:
                    cleanup(); gc.collect(); torch.cuda.empty_cache()
        except Exception as e:
            ev[aname] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
        finally:
            _set_tf32(False)
        print(f"[t20 census {aname}] {ev[aname]}", flush=True)
    out["census"] = ev

    op = ROOT / "results" / f"task20_tf32_{args.tag}.json"
    op.parent.mkdir(parents=True, exist_ok=True)
    op.write_text(json.dumps(out, indent=2))
    print("wrote", op)
    print("median_on_minus_off:", ana["median_paired_on_minus_off"],
          "| noise floors:", ana["median_paired_noise_off_dup"],
          ana["median_paired_noise_on_dup"])


if __name__ == "__main__":
    main()