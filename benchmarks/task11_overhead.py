"""Phase VI Task 11: denoise-side residual overhead profiling (frozen system).

Task 9 froze fs_ai at 23.6ms E2E; Task 10's profiler evidence measured its
kernel GPU time at 18.15ms (job 29312, same job as the ~24.3ms paired p50) —
a ~5-6ms NON-KERNEL residual on the frozen best system, and the largest
unexplained gap left after Phase VI. This job localizes it (read-only
profiling; no model code, no system changes):

  1. wall p50 of the frozen plan WITHOUT the profiler (the honest E2E number);
  2. profiler chrome traces of N predicts UNDER the frozen plan;
  3. device-timeline idle analysis: merge overlapping kernel intervals
     (multi-stream safe), idle = span - busy; per-predict normalization;
  4. gap attribution: for the largest device-idle gaps, the host ops
     (cpu_op / user_annotation events) whose time range covers the gap start;
  5. census: cudaGraphLaunch count/durations, cudaStream/DeviceSynchronize
     count/durations, total kernel count;
  6. reconciliation: wall_p50 vs kernel_total_per_predict vs device_idle —
     the residual budget split into "device waits on host" vs "inside-kernel".

Output: results/task11_overhead_<tag>.json + traces under
$FLOWSPEC_ARTIFACTS/task11/. The findings select the next lever (e.g.
host-bound inter-step overhead -> loop/host-side fixes; sync census -> the
sync source; region-transition gaps -> boundary work).
"""
from __future__ import annotations
import argparse, gc, json, statistics, sys, time
from collections import Counter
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


def _region_base():
    return {"graph_passes": [],
            "prefill": {"compile": True, "mode": "default", "scope": "default"},
            "denoise": {"compile": True, "mode": "reduce-overhead", "cudagraph": True,
                        "granularity": 1, "cudagraph_scope": "per-unit"},
            "cache": "static_cache", "kernel_tier": "default", "source": "rules"}


def _frozen_plan():
    d = _region_base()
    d["prefill"]["scope"] = "prefill"
    d["prefill"]["mode"] = "reduce-overhead"
    d["prefill"]["vision"] = "cg_consolidated"
    d["graph_passes"] = ["per_request_licm"]
    return CompilePlan.from_dict(d)


def _artifacts_root():
    import os
    return Path(os.environ.get(
        "FLOWSPEC_ARTIFACTS", "/cluster/data/users/yjy/FlowSpec/artifacts"))


def _merge_busy(intervals):
    """Merge overlapping [start, end] intervals; return merged list."""
    if not intervals:
        return []
    intervals = sorted(intervals)
    out = [list(intervals[0])]
    for s, e in intervals[1:]:
        if s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def _analyze_trace(trace_path, n_predicts):
    """Device-idle + census + gap attribution for one chrome trace."""
    tr = json.loads(Path(trace_path).read_text())
    events = tr.get("traceEvents", tr) if isinstance(tr, dict) else tr

    kernels = [e for e in events if e.get("cat") == "kernel"]
    intervals = [(e["ts"], e["ts"] + e.get("dur", 0)) for e in kernels
                 if "ts" in e and e.get("dur", 0) > 0]
    merged = _merge_busy(intervals)
    span = (merged[-1][1] - merged[0][0]) if merged else 0.0
    busy = sum(e - s for s, e in merged)
    kernel_dur_total = sum(e.get("dur", 0) for e in kernels)

    # device idle gaps between merged busy intervals
    gaps = []
    for i in range(len(merged) - 1):
        g = merged[i + 1][0] - merged[i][1]
        if g > 0:
            gaps.append((g, merged[i][1], merged[i + 1][0]))
    gaps.sort(reverse=True)

    # host-op attribution for the largest gaps (host events covering gap start)
    host_events = [e for e in events
                   if e.get("cat") in ("cpu_op", "user_annotation")
                   and "ts" in e and e.get("dur", 0) > 0]
    host_by_start = sorted(host_events, key=lambda e: e["ts"])

    def _covering(gap_start, limit=6):
        import bisect
        starts = [e["ts"] for e in host_by_start]
        i = bisect.bisect_right(starts, gap_start) - 1
        out = []
        j = i
        while j >= 0 and len(out) < limit:
            e = host_by_start[j]
            if e["ts"] <= gap_start <= e["ts"] + e["dur"]:
                out.append({"name": str(e.get("name"))[:80],
                            "cat": e.get("cat"),
                            "dur_us": round(e["dur"], 1)})
            j -= 1
        return out

    top_gaps = [{"gap_us": round(g, 1), "after_busy_end_us": round(a, 1),
                 "host_ops_covering": _covering(a)}
                for g, a, _b in gaps[:15]]

    # census
    def _census(name_sub, cat="cuda_runtime"):
        evs = [e for e in events if cat and e.get("cat") == cat
               and name_sub.lower() in str(e.get("name", "")).lower()]
        durs = [e.get("dur", 0) for e in evs]
        return {"count": len(evs),
                "total_ms": round(sum(durs) / 1000.0, 3),
                "max_ms": round(max(durs) / 1000.0, 3) if durs else 0.0}

    gl = _census("cudagraphlaunch")
    if gl["count"] == 0:
        gl = _census("graphlaunch")
    sync_s = _census("streamsync")
    sync_d = _census("devicesync")
    sync_ev = _census("event sync")
    if sync_ev["count"] == 0:
        sync_ev = _census("synchronizeevent")

    idle_per_predict = (span - busy) / max(n_predicts, 1) / 1000.0
    kernel_per_predict = kernel_dur_total / max(n_predicts, 1) / 1000.0
    return {"n_kernels_total": len(kernels),
            "kernel_gpu_time_ms_per_predict": round(kernel_per_predict, 3),
            "device_span_ms_per_predict": round(span / max(n_predicts, 1) / 1000.0, 3),
            "device_busy_ms_per_predict": round(busy / max(n_predicts, 1) / 1000.0, 3),
            "device_idle_ms_per_predict": round(idle_per_predict, 3),
            "device_idle_pct": round(100.0 * (span - busy) / span, 2) if span else None,
            "n_idle_gaps": len(gaps),
            "idle_gap_total_ms_per_predict": round(
                sum(g for g, _, _ in gaps) / max(n_predicts, 1) / 1000.0, 3),
            "top_idle_gaps": top_gaps,
            "cuda_graph_launch": gl,
            "sync_stream": sync_s, "sync_device": sync_d, "sync_event": sync_ev}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predicts", type=int, default=5,
                    help="profiled predicts per trace")
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--tag", default="t11ovh")
    args = ap.parse_args()
    assert torch.cuda.is_available(), "GPU node required"
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    policy = load_policy()
    g = torch.Generator().manual_seed(1000)
    obs = {"A": build_batch(policy, "cuda", g, B=1)}
    noise = obs["A"][1]
    batch = obs["A"][0]

    out = {"protocol": {"phase": "task11_overhead", "predicts": args.predicts,
                        "iters": args.iters, "warmup": args.warmup,
                        "plan": "frozen fs_ai (scope=prefill CG + KV clone + "
                                "LICM + vision=cg_consolidated)",
                        "design": "wall p50 without profiler; then N profiled "
                                  "predicts under the same install; device-idle "
                                  "merge-interval analysis + host-op gap "
                                  "attribution + sync/launch census"},
           "wall": {}, "trace_analysis": {}}

    plan = _frozen_plan()
    with torch.inference_mode():
        _s, report, cleanup = execute_plan(policy, batch, noise, plan)
        try:
            # 1) honest wall p50 WITHOUT the profiler
            p50, raw = _time_predict(policy, batch, noise, args.iters,
                                     args.warmup)
            out["wall"] = {"p50_ms": p50, "raw_ms": [round(x, 3) for x in raw],
                           "note": "no profiler; CUDA-event timing of the full "
                                   "predict_action_chunk call"}
            print(f"[t11 wall] p50={p50}ms", flush=True)

            # 2) profiled predicts (one trace covering all of them)
            from torch.profiler import profile, ProfilerActivity
            tdir = _artifacts_root() / "task11"
            tdir.mkdir(parents=True, exist_ok=True)
            tp = tdir / f"frozen_{args.tag}.json"
            with profile(activities=[ProfilerActivity.CPU,
                                     ProfilerActivity.CUDA]) as prof:
                for _ in range(args.predicts):
                    policy.predict_action_chunk(batch, noise=noise)
                torch.cuda.synchronize()
            prof.export_chrome_trace(str(tp))
            out["trace_file"] = str(tp)
            out["trace_size_mb"] = round(tp.stat().st_size / 1e6, 1)
            print(f"[t11 trace] {out['trace_size_mb']}MB -> {tp}", flush=True)
        finally:
            cleanup()
            gc.collect(); torch.cuda.empty_cache()

    ana = _analyze_trace(tp, args.predicts)
    out["trace_analysis"] = ana
    # 6) reconciliation
    rec = {"wall_p50_ms": out["wall"]["p50_ms"],
           "kernel_gpu_ms_per_predict": ana["kernel_gpu_time_ms_per_predict"],
           "device_idle_ms_per_predict": ana["device_idle_ms_per_predict"],
           "residual_ms": round(out["wall"]["p50_ms"]
                                - ana["kernel_gpu_time_ms_per_predict"], 3)}
    rec["residual_explained_by_device_idle"] = round(
        rec["residual_ms"] - ana["device_idle_ms_per_predict"], 3)
    out["reconciliation"] = rec
    print("[t11 reconciliation]", json.dumps(rec), flush=True)
    print("[t11 census] graph_launch:", json.dumps(ana["cuda_graph_launch"]),
          "sync_stream:", json.dumps(ana["sync_stream"]),
          "sync_device:", json.dumps(ana["sync_device"]), flush=True)
    print("[t11 top gaps]", json.dumps(ana["top_idle_gaps"][:5], indent=1)[:2000],
          flush=True)

    op = ROOT / "results" / f"task11_overhead_{args.tag}.json"
    op.parent.mkdir(parents=True, exist_ok=True)
    op.write_text(json.dumps(out, indent=2))
    print("wrote", op)


if __name__ == "__main__":
    main()