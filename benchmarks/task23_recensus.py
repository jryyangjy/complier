"""Phase VI Task 23: post-Task-22 census re-ranking on the NEW best system.

Task 22 (cross-camera vision batching) landed the largest single win of the
project (B=1 −2.118ms rep 29384/29385, B=2 −5.995ms, job 29386). The
methodology that found it: systematic kernel census -> largest remaining
item -> probe -> build. This job re-runs that census on the new best system
(fs_msB_nokv + fuse + fp32_precision=high + vision_batch_cameras=True):

  1. WARMUP FIRST. The Task-22 E2E census profiled the FIRST predict under
     a fresh execute_plan (no warmup) and the trace caught background
     autotuner activity (4.4s kernel span, StaticAutotunerFuture.warm_
     precompile x62) — the census aggregates were dup-consistent but the
     phase windows were unusable. Steady state requires unprofiled warmup
     predicts before the profiler window.
  2. Profile N predicts (default 3), normalize per predict.
  3. Top-K kernel ranking: name / count / total ms / avg / grid / occupancy
     — the direct "largest remaining single item" view.
  4. Phase attribution via gpu_user_annotation "Call CompiledFxGraph"
     windows (device-timeline): graph hashes classified by call count
     (most frequent = denoise loop; others = prefill-side graphs); each
     kernel attributed by device-ts containment; kernels outside all
     windows = eager glue / staging (prefill-side). Unattributed fraction
     reported; fail-soft if hash classification is ambiguous.
  5. Residual re-measurement: wall p50 (NO profiler) vs kernel GPU total —
     the new system's residual budget (Task 14 measured 5.2ms on the
     pre-fuse/pre-tf32/pre-batch system; Task 22 removed 2 CG replays).
  6. Launch census: cudaGraphLaunch count, cudaStreamSynchronize count/
     duration, memcpy/memset totals, eager (outside-graph) kernel count.

Output: results/task23_recensus_<tag>.json + traces under
$FLOWSPEC_ARTIFACTS/task23/. Read-only diagnostic — no optimization code,
no correctness gate. Decision input: the top phase + top kernels rank the
remaining items; the leader selects the next probe target.
"""
from __future__ import annotations
import argparse, gc, json, statistics, sys, time
from collections import Counter, defaultdict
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


def _plan():
    """The new best system (Task 22b, dual-scale confirmed)."""
    d = {"graph_passes": ["per_request_licm", "fuse_shared_input_linears"],
         "prefill": {"compile": True, "mode": "reduce-overhead",
                     "scope": "prefill", "vision": "cg_consolidated",
                     "kv_clone": False},
         "denoise": {"compile": True, "mode": "reduce-overhead",
                     "cudagraph": True, "granularity": 1,
                     "cudagraph_scope": "per-unit"},
         "cache": "static_cache", "kernel_tier": "default",
         "source": "rules", "mark_step_begin": True,
         "fp32_precision": "high",
         "vision_batch_cameras": True}
    p = CompilePlan.from_dict(d)
    problems = p.validate()
    assert not problems, f"plan illegal: {problems}"
    return p


def _artifacts_root():
    import os
    return Path(os.environ.get(
        "FLOWSPEC_ARTIFACTS", "/cluster/data/users/yjy/FlowSpec/artifacts"))


def _graph_hash(name):
    # "## Call CompiledFxGraph <hash> ##"
    try:
        return name.split("CompiledFxGraph ")[1].split(" ##")[0].strip()
    except (IndexError, KeyError):
        return "?"


def _analyze(trace_path, n_predicts, top_k=25):
    tr = json.loads(Path(trace_path).read_text())
    events = tr.get("traceEvents", tr) if isinstance(tr, dict) else tr

    kernels = [e for e in events if e.get("cat") == "kernel"]
    memcpy = [e for e in events if e.get("cat") in ("gpu_memcpy", "gpu_memset")]
    rt = [e for e in events if e.get("cat") in ("cuda_runtime", "cuda_driver")]
    graphs = [e for e in events if e.get("cat") == "gpu_user_annotation"
              and "Call CompiledFxGraph" in str(e.get("name", ""))]

    # ---- graph-hash classification (device-side windows) ---------------
    by_hash = defaultdict(list)
    for g in graphs:
        by_hash[_graph_hash(g["name"])].append((g["ts"], g["ts"] + g.get("dur", 0)))
    counts = {h: len(w) for h, w in by_hash.items()}
    total_graph_calls = sum(counts.values())
    # most-frequent hash = denoise loop; rest = prefill-side graphs
    ranked = sorted(counts.items(), key=lambda kv: -kv[1])
    phase_of = {}
    ambiguous = False
    if ranked:
        lead_hash, lead_n = ranked[0]
        if len(ranked) > 1 and ranked[1][1] * 2 > lead_n:
            ambiguous = True   # top-2 not cleanly separated
        for h, n in counts.items():
            phase_of[h] = ("denoise" if h == lead_hash and not ambiguous
                           else "prefill_graph")
    per_graph = {h: {"calls_per_predict": round(n / n_predicts, 2),
                     "windows_ms": round(sum(b - a for a, b in w) / 1000.0
                                         / n_predicts, 3)}
                 for h, (n, w) in ((h, (counts[h], by_hash[h]))
                                   for h in counts)}
    for h in per_graph:
        per_graph[h]["phase"] = phase_of.get(h, "?")

    # ---- kernel attribution by device-ts containment --------------------
    def phase_for_kernel(k):
        ts = k["ts"]
        for h, wins in by_hash.items():
            for a, b in wins:
                if a <= ts < b:
                    return phase_of.get(h, "?")
        return "eager_glue"

    phase_ms = defaultdict(float)
    phase_n = Counter()
    for k in kernels:
        ph = phase_for_kernel(k)
        phase_ms[ph] += k.get("dur", 0) / 1000.0
        phase_n[ph] += 1

    # ---- top-K kernels ---------------------------------------------------
    agg = defaultdict(lambda: [0, 0.0, None])
    for k in kernels:
        a = agg[k["name"]]
        a[0] += 1
        a[1] += k.get("dur", 0) / 1000.0
        if a[2] is None and k.get("args"):
            ga = k["args"]
            a[2] = {"grid": ga.get("grid"), "block": ga.get("block"),
                    "occ%": ga.get("est. achieved occupancy %")}
    top = sorted(agg.items(), key=lambda kv: -kv[1][1])[:top_k]
    top_k_out = [{"name": n, "count_per_predict": round(v[0] / n_predicts, 1),
                  "total_ms_per_predict": round(v[1] / n_predicts, 3),
                  "avg_us": round(v[1] * 1000.0 / v[0], 2), **v[2]}
                 for n, v in top]

    # ---- launch census ----------------------------------------------------
    def rt_census(name_sub):
        es = [e for e in rt if name_sub in str(e.get("name", ""))]
        return {"count_per_predict": round(len(es) / n_predicts, 1),
                "total_ms_per_predict": round(
                    sum(e.get("dur", 0) for e in es) / 1000.0 / n_predicts, 3)}

    sync = rt_census("Synchronize")
    return {
        "n_predicts": n_predicts,
        "kernel_launches_per_predict": round(len(kernels) / n_predicts, 1),
        "kernel_gpu_ms_per_predict": round(
            sum(k.get("dur", 0) for k in kernels) / 1000.0 / n_predicts, 3),
        "memcpy_ms_per_predict": round(
            sum(e.get("dur", 0) for e in memcpy) / 1000.0 / n_predicts, 3),
        "phase_attribution": {
            "ambiguous": ambiguous,
            "graph_classification": per_graph,
            "phase_ms_per_predict": {k2: round(v / n_predicts, 3)
                                     for k2, v in phase_ms.items()},
            "phase_launches_per_predict": {k2: round(v / n_predicts, 1)
                                           for k2, v in phase_n.items()},
        },
        "top_kernels": top_k_out,
        "graph_launches": rt_census("GraphLaunch"),
        "stream_syncs": sync,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predicts", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=8)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--tag", default="t23rec")
    args = ap.parse_args()
    assert torch.cuda.is_available(), "GPU node required"
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    policy = load_policy()
    g = torch.Generator().manual_seed(1000)
    b, n = build_batch(policy, "cuda", g, B=args.batch)

    out = {"protocol": {"phase": "task23_recensus", "predicts": args.predicts,
                        "warmup": args.warmup, "batch": args.batch,
                        "system": "new best: fs_msB_nokv + fuse + "
                                  "fp32_precision=high + "
                                  "vision_batch_cameras=True",
                        "note": "warmup-before-profile (Task-22 E2E census "
                                "caught background autotuner activity)"},
           "wall": {}, "census": {}}

    plan = _plan()
    with torch.inference_mode():
        _s, report, cleanup = execute_plan(policy, b, n, plan)
        try:
            assert report.get("vision_batch", {}).get("installed"), \
                "vision batching must be installed for this census"
            # 1. wall p50 WITHOUT the profiler (honest E2E + residual budget)
            p50, _ = _time_predict(policy, b, n, args.iters, args.warmup)
            out["wall"] = {"p50_ms": p50, "ok": True}
            print(f"[t23 wall] p50={p50}ms (B={args.batch})", flush=True)

            # 2. unprofiled warmup (absorbs capture/autotune stragglers)
            for _ in range(args.warmup):
                policy.predict_action_chunk(b, noise=n)
            torch.cuda.synchronize()

            # 3. profile N predicts
            from torch.profiler import profile, ProfilerActivity
            tdir = _artifacts_root() / "task23" / "traces"
            tdir.mkdir(parents=True, exist_ok=True)
            tpath = tdir / f"recensus_b{args.batch}.json"
            with profile(activities=[ProfilerActivity.CPU,
                                     ProfilerActivity.CUDA]) as prof:
                for _ in range(args.predicts):
                    policy.predict_action_chunk(b, noise=n)
                torch.cuda.synchronize()
            prof.export_chrome_trace(str(tpath))
            cen = _analyze(tpath, args.predicts)
            out["census"] = cen
            print(f"[t23 census] kernel_gpu={cen['kernel_gpu_ms_per_predict']}"
                  f"ms launches={cen['kernel_launches_per_predict']}",
                  flush=True)
            for ph, v in cen["phase_attribution"]["phase_ms_per_predict"].items():
                print(f"  phase {ph:14s} {v}ms", flush=True)
            for t in cen["top_kernels"][:10]:
                print(f"  TOP {t['total_ms_per_predict']}ms "
                      f"x{t['count_per_predict']} {t['name'][:60]}", flush=True)
            print(f"[t23 residual] wall {p50} - kernel GPU "
                  f"{cen['kernel_gpu_ms_per_predict']} = "
                  f"{round(p50 - cen['kernel_gpu_ms_per_predict'], 3)}ms",
                  flush=True)
        finally:
            cleanup(); gc.collect(); torch.cuda.empty_cache()

    op = ROOT / "results" / f"task23_recensus_{args.tag}.json"
    op.parent.mkdir(parents=True, exist_ok=True)
    op.write_text(json.dumps(out, indent=2))
    print("wrote", op)


if __name__ == "__main__":
    main()