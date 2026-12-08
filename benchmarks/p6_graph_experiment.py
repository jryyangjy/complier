#!/usr/bin/env python
"""FlowSpec Phase VI Task 1.5: structure-aware graph compiler acceptance experiment.

Protocol (frozen BEFORE measuring):
  * arms, all under the SAME inductor backend + CUDA-graph scope (--mode, default
    reduce-overhead => per-call CG; --mode default => no CG; the LICM on/off
    comparison is only ever made between arms sharing --mode):
      - eager            official path, no FlowSpec transforms (numerics reference)
      - compiled_unopt   torch.compile(denoise_step) dynamo path (unoptimized compiled)
      - licm_promote_only  per_request_licm with hoist_chains=False: request-correct
                           explicit-input promotion, chains stay in the loop body
      - licm_full        per_request_licm with hoist_chains=True
  * >= --seeds (default 8) independent observations; per seed the SAME installed arm
    serves the interleaved request sequence A, B, A', C where A' repeats A:
      - stale detection: max_abs(A, A') must be ~0 (a stale-cache implementation
        would diverge here — this is exactly what ir_kv_hoist's constants fail)
      - numerics vs official eager AND vs the unoptimized compiled arm
  * compile-count tracking: dynamo counter deltas per request — requests 2..4 must
    add ~0 compiles when shapes are unchanged (same compiled graph reuse)
  * latency: per arm per observation, warmup + CUDA-event timed iters, median p50
  * kernel stats: one profiled predict per arm -> chrome trace -> kernel launches,
    GEMM-like kernel count, total kernel GPU time (name-filter regex reported with
    the run so the filter is auditable)
  * graph stats: FX node counts + FX GEMM node counts before/after passes, from the
    compiler report; before/after FX IR + deps + moved ops + legality reports are
    persisted by execute_plan under $FLOWSPEC_ARTIFACTS/fx_ir/task1/.

Usage (GPU node, flowspec env):
  python benchmarks/p6_graph_experiment.py --seeds 8 --mode reduce-overhead --iters 15
Output: results/p6_graph_experiment_<tag>.json
"""
from __future__ import annotations
import argparse, gc, json, os, re, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import torch
from p2_multilevel import load_policy
from run_smolvla import build_batch
from ai_compiler.plan import CompilePlan
from ai_compiler.compiler import execute_plan

ROOT = Path(__file__).resolve().parents[1]
MAX_ABS_GATE = 0.03          # same public correctness gate as P2
STALE_GATE = 1e-4            # A vs A' must be bit-close (identical computation)
GEMM_RE = re.compile(r"(gemm|sgemm|hgemm|cutlass|addmm|matmul|baddbmm|s16816|"
                     r"wgrad|dgrad|nn\.pack)", re.I)


# --------------------------------------------------------------- instrumentation
def _dynamo_counters():
    try:
        from torch._dynamo.utils import counters
        out = {}

        def walk(d, pre=""):
            for k, v in d.items():
                if isinstance(v, dict):
                    walk(v, f"{pre}{k}.")
                elif isinstance(v, (int, float)):
                    out[f"{pre}{k}"] = v
        walk(counters)
        return out
    except Exception:
        return {}


def _counter_delta(a, b):
    keys = set(a) | set(b)
    d = {k: b.get(k, 0) - a.get(k, 0) for k in keys}
    return {k: v for k, v in sorted(d.items()) if v != 0}


@torch.inference_mode()
def _max_abs(x, y):
    return round((x.float() - y.float()).abs().max().item(), 6)


@torch.inference_mode()
def _time_predict(policy, batch, noise, iters, warmup):
    for _ in range(warmup):
        policy.predict_action_chunk(batch, noise=noise)
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record()
        policy.predict_action_chunk(batch, noise=noise)
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    ts_sorted = sorted(ts)
    return round(ts_sorted[len(ts_sorted) // 2], 3), ts_sorted


@torch.inference_mode()
def _profile_predict(policy, batch, noise, trace_path):
    from torch.profiler import profile, ProfilerActivity
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        policy.predict_action_chunk(batch, noise=noise)
        torch.cuda.synchronize()
    prof.export_chrome_trace(str(trace_path))
    tr = json.loads(Path(trace_path).read_text())
    events = tr.get("traceEvents", tr) if isinstance(tr, dict) else tr
    kernels = [e for e in events if e.get("cat") == "kernel"]
    gemm = [e for e in kernels if GEMM_RE.search(e.get("name", ""))]
    return {"kernel_launches": len(kernels),
            "gemm_like_kernels": len(gemm),
            "kernel_gpu_time_ms": round(sum(e.get("dur", 0) for e in kernels) / 1000.0, 3),
            "gemm_regex": GEMM_RE.pattern}


# --------------------------------------------------------------- arms
def _plan_for(mode, passes, licm=None):
    return CompilePlan.from_dict({
        "graph_passes": passes,
        "prefill": {"compile": True, "mode": "default", "scope": "default"},
        "denoise": {"compile": True, "mode": mode,
                    "cudagraph": mode in ("reduce-overhead", "max-autotune"),
                    "granularity": 1, "cudagraph_scope": "per-unit"},
        "cache": "static_cache", "kernel_tier": "default",
        "licm": licm or {}, "source": "rules"})


def build_arms(mode):
    return [("compiled_unopt", _plan_for(mode, [])),
            ("licm_promote_only", _plan_for(mode, ["per_request_licm"],
                                           {"hoist_chains": False})),
            ("licm_full", _plan_for(mode, ["per_request_licm"],
                                    {"hoist_chains": True}))]


# --------------------------------------------------------------- driver
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--mode", default="reduce-overhead",
                    choices=["default", "reduce-overhead"])
    ap.add_argument("--iters", type=int, default=15)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()
    tag = args.tag or args.mode

    assert torch.cuda.is_available(), "GPU node required"
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    policy = load_policy()

    # observations: seed s -> A(s), B(s+101), C(s+202); shapes constant across obs
    obs = {}
    for s in range(args.seeds):
        for name, off in (("A", 0), ("B", 101), ("C", 202)):
            g = torch.Generator().manual_seed(1000 * s + off)
            obs[(s, name)] = build_batch(policy, "cuda", g, B=1)

    out = {"protocol": {"seeds": args.seeds, "mode": args.mode, "iters": args.iters,
                        "warmup": args.warmup, "max_abs_gate": MAX_ABS_GATE,
                        "stale_gate": STALE_GATE, "sequence": "A,B,A',C per seed",
                        "gemm_regex": GEMM_RE.pattern},
           "arms": {}, "fingerprints": {}}

    # ---- eager reference (official path, no transforms) -------------------------
    t0 = time.perf_counter()
    ref = {}
    try:
        with torch.inference_mode():
            for (s, name), (b, n) in obs.items():
                ref[(s, name)] = policy.predict_action_chunk(b, noise=n).cpu()
            p50, _ = _time_predict(policy, obs[(0, "A")][0], obs[(0, "A")][1],
                                   args.iters, args.warmup)
        out["arms"]["eager"] = {"p50_ms": p50,
                                "install_s": round(time.perf_counter() - t0, 2)}
        print(f"[eager] p50={p50}ms", flush=True)
    except Exception as e:
        out["arms"]["eager"] = {"error": f"{type(e).__name__}: {e}"}
        print("[eager] ERROR", e, flush=True)

    trace_dir = Path(os.environ.get(
        "FLOWSPEC_ARTIFACTS", "/cluster/data/users/yjy/FlowSpec/artifacts")) / "prof" / "task1"
    trace_dir.mkdir(parents=True, exist_ok=True)

    # ---- transformed arms -------------------------------------------------------
    has_eager = "eager" in out["arms"] and "error" not in out["arms"]["eager"]
    cross = {"compiled_outputs": {}}   # in-process, for cross-arm numerics
    for arm_name, plan in build_arms(args.mode):
        rec = {"fingerprint": plan.execution_fingerprint()}
        out["fingerprints"][arm_name] = rec["fingerprint"]
        t0 = time.perf_counter()
        try:
            _s, report, cleanup = execute_plan(policy, obs[(0, "A")][0],
                                               obs[(0, "A")][1], plan)
            rec["install_s"] = round(time.perf_counter() - t0, 2)
            rec["report"] = {k: report[k] for k in
                             ("fx_nodes_before", "fx_nodes_after",
                              "fx_gemm_nodes_before", "fx_gemm_nodes_after",
                              "passes", "licm", "per_request_licm", "fx_ir_dir")
                             if k in report}
            with torch.inference_mode():
                # ---- correctness: interleaved A,B,A',C per seed -----------------
                per_seed = []
                worst_ref, worst_stale = 0.0, 0.0
                worst_comp = 0.0 if arm_name != "compiled_unopt" else None
                reuse_deltas = []
                for s in range(args.seeds):
                    c_before = _dynamo_counters()
                    seq_out, seq_deltas = {}, []
                    prev = c_before
                    for rq in ("A", "B", "A2", "C"):
                        key = (s, "A" if rq.startswith("A") else rq)
                        b, n = obs[key]
                        o = policy.predict_action_chunk(b, noise=n).cpu()
                        seq_out[rq] = o
                        cur = _dynamo_counters()
                        seq_deltas.append(_counter_delta(prev, cur))
                        prev = cur
                    a, a2 = seq_out["A"], seq_out["A2"]
                    stale = _max_abs(a, a2)
                    r_a = _max_abs(a, ref[(s, "A")]) if has_eager else None
                    r_b = _max_abs(seq_out["B"], ref[(s, "B")]) if has_eager else None
                    r_c = _max_abs(seq_out["C"], ref[(s, "C")]) if has_eager else None
                    worst_stale = max(worst_stale, stale)
                    if has_eager:
                        worst_ref = max(worst_ref, r_a, r_b or 0, r_c or 0)
                    # cross-arm: vs the unoptimized compiled arm (filled below first)
                    r_comp = None
                    if arm_name == "compiled_unopt":
                        for rq, nm in (("A", "A"), ("B", "B"), ("C", "C")):
                            cross["compiled_outputs"][(s, nm)] = seq_out[rq]
                    elif cross["compiled_outputs"]:
                        r_comp = _max_abs(
                            a, cross["compiled_outputs"].get((s, "A"), a))
                        worst_comp = max(worst_comp or 0.0, r_comp)
                    # compile-count reuse: EXACT integer compile counters only —
                    # same-shape calls produce zero delta on these (verified on
                    # torch 2.9); float averages like "stats.graph cover" move on
                    # every call and would false-positive.
                    later = sum(d.get(k, 0) for d in seq_deltas[1:]
                                for k in ("frames.ok", "frames.total",
                                          "stats.unique_graphs", "aot_autograd.ok"))
                    reuse_deltas.append(later)
                    per_seed.append({"seed": s, "stale_max_abs": stale,
                                     "vs_eager_A": r_a, "vs_eager_B": r_b,
                                     "vs_eager_C": r_c, "vs_compiled_A": r_comp,
                                     "counter_delta_req1": seq_deltas[0],
                                     "counter_deltas_req2_4": seq_deltas[1:],
                                     "later_request_compile_delta": later})
                rec["correctness"] = {
                    "worst_stale_max_abs": worst_stale,
                    "worst_vs_eager_max_abs": worst_ref if has_eager else None,
                    "worst_vs_compiled_max_abs": worst_comp,
                    "stale_ok": worst_stale <= STALE_GATE,
                    "numerics_ok": (worst_ref <= MAX_ABS_GATE) if has_eager else None,
                    "max_later_request_compile_delta": max(reuse_deltas),
                    "same_graph_reuse_ok": max(reuse_deltas) == 0,
                    "per_seed": per_seed}
                # ---- latency per observation ------------------------------------
                lat = {}
                for name in ("A", "B", "C"):
                    b, n = obs[(0, name)]
                    p50, raw = _time_predict(policy, b, n, args.iters, args.warmup)
                    lat[name] = {"p50_ms": p50, "raw_ms": raw}
                rec["latency"] = lat
                # ---- one profiled predict ---------------------------------------
                try:
                    rec["profile"] = _profile_predict(
                        policy, obs[(0, "A")][0], obs[(0, "A")][1],
                        trace_dir / f"{arm_name}_{tag}.json")
                except Exception as e:
                    rec["profile"] = {"error": f"{type(e).__name__}: {e}"}
            cleanup()
            gc.collect(); torch.cuda.empty_cache()
            print(f"[{arm_name}] stale={rec['correctness']['worst_stale_max_abs']} "
                  f"vs_eager={rec['correctness']['worst_vs_eager_max_abs']} "
                  f"reuse_ok={rec['correctness']['same_graph_reuse_ok']} "
                  f"p50A={lat['A']['p50_ms']} installs={rec['install_s']}s", flush=True)
        except Exception as e:
            import traceback; traceback.print_exc()
            rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
            print(f"[{arm_name}] ERROR {rec['error']}", flush=True)
        out["arms"][arm_name] = rec

    op = ROOT / "results" / f"p6_graph_experiment_{tag}.json"
    op.parent.mkdir(parents=True, exist_ok=True)
    op.write_text(json.dumps(out, indent=2))
    print("wrote", op)


if __name__ == "__main__":
    main()