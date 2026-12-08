"""Phase VI Task 14: re-profile the NEW BEST system (fs_msB_nokv).

Task 13 (§10.20, confirmed jobs 29345/29346) established the new best:
frozen fs_ai + cudagraph_mark_step_begin() per predict + prefill.kv_clone=
False — paired -0.7~-1.1ms vs the frozen baseline with bit-identical outputs,
and the trees census changed structurally (cudaGraphLaunch 12 -> 4,
_foreach_copy_ staging 12 -> 4, kernels/GPU-time unchanged). Task 11's
residual map (§10.18) was measured on the OLD system; this job re-measures
it on the new best (read-only profiling, no system changes):

  1. wall p50 of fs_msB_nokv WITHOUT the profiler (honest E2E);
  2. chrome trace of N profiled predicts under the same install + wrapper;
  3. Task-11 device-idle merge-interval analysis + gap attribution + census
     (reused verbatim from task11_overhead);
  4. NEW: launch forensics — which compiled regions produce the remaining 4
     cudaGraphLaunch events (covering Torch-Compiled Region / CompiledFxGraph
     annotations), how many distinct compiled FX graphs run per predict;
  5. reconciliation: wall vs kernel GPU vs device idle on the new system.

The findings select the next lever (e.g. merge/eliminate remaining separate
regions; attack the residual syncs; or close the host-overhead direction if
the residual is now inside-kernel)."""
from __future__ import annotations
import argparse, gc, json, re, statistics, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import torch
from p2_multilevel import load_policy
from run_smolvla import build_batch
from p6_graph_experiment import _time_predict
from task11_overhead import _analyze_trace, _artifacts_root
from ai_compiler.plan import CompilePlan
from ai_compiler.compiler import execute_plan

ROOT = Path(__file__).resolve().parents[1]


def _best_plan():
    """fs_msB_nokv: frozen fs_ai + kv_clone=False (mark_step_begin is the
    harness-level wrapper, applied around every predict)."""
    return CompilePlan.from_dict({
        "graph_passes": ["per_request_licm"],
        "prefill": {"compile": True, "mode": "reduce-overhead",
                    "scope": "prefill", "vision": "cg_consolidated",
                    "kv_clone": False},
        "denoise": {"compile": True, "mode": "reduce-overhead", "cudagraph": True,
                    "granularity": 1, "cudagraph_scope": "per-unit"},
        "cache": "static_cache", "kernel_tier": "default", "source": "rules"})


def _wrap_msb(policy):
    orig = policy.predict_action_chunk

    def _wrapped(*a, __o=orig, **k):
        torch.compiler.cudagraph_mark_step_begin()
        return __o(*a, **k)

    policy.predict_action_chunk = _wrapped
    return orig


def _launch_forensics(trace_path, t0_us):
    """Which compiled regions produce the remaining graph launches."""
    tr = json.loads(Path(trace_path).read_text())
    events = tr.get("traceEvents", tr) if isinstance(tr, dict) else tr
    gl = [e for e in events if e.get("cat") == "cuda_runtime"
          and "graphlaunch" in str(e.get("name", "")).lower()
          and "ts" in e]
    annos = [e for e in events if e.get("cat") == "user_annotation"
             and "ts" in e and e.get("dur", 0) > 0]
    fx_ids = set()
    for e in annos:
        m = re.search(r"CompiledFxGraph (\w+)", str(e.get("name", "")))
        if m:
            fx_ids.add(m.group(1)[:16])
    launches = []
    for g in gl:
        cov = [str(e.get("name"))[:70] for e in annos
               if e["ts"] <= g["ts"] <= e["ts"] + e.get("dur", 0)]
        launches.append({"t_rel_ms": round((g["ts"] - t0_us) / 1000.0, 3),
                         "dur_us": round(g.get("dur", 0), 1),
                         "covering": cov[:4]})
    return {"n_graph_launches": len(gl),
            "distinct_compiled_fx_graphs": len(fx_ids),
            "fx_graph_ids": sorted(fx_ids),
            "launches": launches}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predicts", type=int, default=5)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--tag", default="t14rep")
    args = ap.parse_args()
    assert torch.cuda.is_available(), "GPU node required"
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    policy = load_policy()
    g = torch.Generator().manual_seed(1000)
    obs = {"A": build_batch(policy, "cuda", g, B=1)}
    noise = obs["A"][1]
    batch = obs["A"][0]

    out = {"protocol": {"phase": "task14_reprof_best", "predicts": args.predicts,
                        "iters": args.iters, "warmup": args.warmup,
                        "plan": "fs_msB_nokv (frozen fs_ai + kv_clone=False "
                                "+ mark_step_begin wrapper per predict)",
                        "design": "Task-11-style re-profiling of the NEW BEST "
                                  "system + launch forensics for the remaining "
                                  "4 graph launches"},
           "wall": {}, "trace_analysis": {}}

    plan = _best_plan()
    orig_pac = _wrap_msb(policy)
    try:
        with torch.inference_mode():
            _s, report, cleanup = execute_plan(policy, batch, noise, plan)
            try:
                assert report.get("regions", {}).get("prefill", {}).get(
                    "clone_kv") is False, "nokv arm must have clone disabled"
                p50, raw = _time_predict(policy, batch, noise, args.iters,
                                         args.warmup)
                out["wall"] = {"p50_ms": p50,
                               "raw_ms": [round(x, 3) for x in raw],
                               "note": "no profiler; CUDA-event timing, msB "
                                       "wrapper active (part of the arm)"}
                print(f"[t14 wall] p50={p50}ms", flush=True)

                from torch.profiler import profile, ProfilerActivity
                tdir = _artifacts_root() / "task14"
                tdir.mkdir(parents=True, exist_ok=True)
                tp = tdir / f"best_{args.tag}.json"
                with profile(activities=[ProfilerActivity.CPU,
                                         ProfilerActivity.CUDA]) as prof:
                    for _ in range(args.predicts):
                        policy.predict_action_chunk(batch, noise=noise)
                    torch.cuda.synchronize()
                prof.export_chrome_trace(str(tp))
                out["trace_file"] = str(tp)
                out["trace_size_mb"] = round(tp.stat().st_size / 1e6, 1)
                print(f"[t14 trace] {out['trace_size_mb']}MB -> {tp}", flush=True)
            finally:
                cleanup()
                gc.collect(); torch.cuda.empty_cache()
    finally:
        policy.predict_action_chunk = orig_pac

    ana = _analyze_trace(tp, args.predicts)
    out["trace_analysis"] = ana
    # launch forensics (relative to the first kernel's timestamp)
    tr = json.loads(Path(tp).read_text())
    events = tr.get("traceEvents", tr) if isinstance(tr, dict) else tr
    kernels = [e for e in events if e.get("cat") == "kernel" and "ts" in e]
    t0 = min(e["ts"] for e in kernels) if kernels else 0
    out["launch_forensics"] = _launch_forensics(tp, t0)
    print("[t14 forensics] launches:",
          out["launch_forensics"]["n_graph_launches"],
          "distinct_fx:", out["launch_forensics"]["distinct_compiled_fx_graphs"],
          flush=True)
    for L in out["launch_forensics"]["launches"][:8]:
        print("  ", L["t_rel_ms"], L["dur_us"], L["covering"][:2], flush=True)

    rec = {"wall_p50_ms": out["wall"]["p50_ms"],
           "kernel_gpu_ms_per_predict": ana["kernel_gpu_time_ms_per_predict"],
           "device_idle_ms_per_predict": ana["device_idle_ms_per_predict"],
           "residual_ms": round(out["wall"]["p50_ms"]
                                - ana["kernel_gpu_time_ms_per_predict"], 3)}
    rec["residual_explained_by_device_idle"] = round(
        rec["residual_ms"] - ana["device_idle_ms_per_predict"], 3)
    out["reconciliation"] = rec
    print("[t14 reconciliation]", json.dumps(rec), flush=True)
    print("[t14 census] graph_launch:", json.dumps(ana["cuda_graph_launch"]),
          "sync_stream:", json.dumps(ana["sync_stream"]), flush=True)
    print("[t14 top gaps]", json.dumps(ana["top_idle_gaps"][:5], indent=1)[:2000],
          flush=True)

    op = ROOT / "results" / f"task14_reprof_{args.tag}.json"
    op.parent.mkdir(parents=True, exist_ok=True)
    op.write_text(json.dumps(out, indent=2))
    print("wrote", op)


if __name__ == "__main__":
    main()