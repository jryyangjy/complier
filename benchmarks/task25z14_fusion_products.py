"""Task 25z14 — M=50 denoise Inductor fusion-product census (base vs max-autotune).

25z13 (static probe): ALL M=50 GEMM families carry fusible consumers —
q/k/v_proj -> head-split view, gate/up_proj -> silu/mul (SwiGLU),
o_proj/down_proj -> in-place residual add_ (+clone/to). NONE sits at a hard
GEMM boundary. But a static graph-structure census CANNOT tell whether
Inductor REALIZES these fusions or leaves them as separate kernels.

25b (runtime census): max-autotune replaces o_proj (160 launches) with a
triton_tem_fused mm+view/permute template (~2x/launch, median -0.84ms),
BUT its census kept only the top-8 kernels by time + family aggregates —
the fusion structure of the OTHER M=50 families is unresolved.

This probe closes that gap: paired base(reduce-overhead) vs max-autotune
at B=1 (= the M=50 protocol), capturing the FULL kernel-name census (not
top-8). Inductor kernel names ENCODE the fusion product:
  triton_tem_fused_<ops>...  = a GEMM fused with its epilogue via a
                               Triton template (a max-autotune mechanism);
  triton_poi_fused_<ops>...  = a pointwise fusion (elementwise chain);
  cutlass_*wmma*/cublas*     = an UNFUSED cuBLASLt GEMM;
  triton_red/triton_poi...   = other Triton kernels.
Diffing base vs ma reveals which M=50 GEMM consumers Inductor fuses under
each mode => are the 25z13 opportunities REALIZED or MISSED?

Read-only structural diagnostic: no timing gate, no optimization code, no
numerics gate (this is a fusion-structure census, not a perf/accuracy run).
B=1 = M=50. Output: results/task25z14_fusion_products_{tag}.json
"""
from __future__ import annotations
import argparse, gc, json, sys, time
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import torch
from p2_multilevel import load_policy
from run_smolvla import build_batch
from ai_compiler.plan import CompilePlan
from ai_compiler.compiler import execute_plan

ROOT = Path(__file__).resolve().parents[1]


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


def _pattern(name):
    """Classify an Inductor/Triton/cuBLAS kernel name by fusion product."""
    ln = name.lower()
    if ln.startswith("triton_tem_fused"):
        return "tem_fused"          # GEMM + epilogue via Triton template
    if ln.startswith("triton_poi_fused"):
        return "poi_fused"          # pointwise (elementwise chain) fusion
    if "triton" in ln:
        return "triton_other"       # reduction / copy / other Triton
    if "wmma" in ln or "tensorop" in ln or "cutlass" in ln:
        return "cutlass_tc"         # unfused cuBLASLt tensor-core GEMM
    if "sgemm" in ln or "magma" in ln or "simt" in ln:
        return "sgemm"
    return "other"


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
    pats = defaultdict(lambda: [0, 0.0, 0])  # launches, ms, distinct_names
    for k, v in agg.items():
        p = _pattern(k)
        pats[p][0] += v[0]
        pats[p][1] += v[1]
        pats[p][2] += 1

    def _lst(pat, cap=80):
        rows = [(k, v[0], v[1]) for k, v in agg.items()
                if _pattern(k) == pat]
        rows.sort(key=lambda x: (-x[1], x[0]))
        return [{"name": k[:140], "count": round(v / n_pred, 1),
                 "ms": round(m / n_pred, 3)} for k, v, m in rows[:cap]]

    return {
        "kernel_launches_per_predict": round(len(kernels) / n_pred, 1),
        "kernel_gpu_ms_per_predict": round(
            sum(e.get("dur", 0) for e in kernels) / 1000.0 / n_pred, 3),
        "patterns": {p: {"launches": round(v[0] / n_pred, 1),
                         "ms": round(v[1] / n_pred, 3),
                         "distinct_names": v[2]}
                     for p, v in pats.items()},
        "tem_fused_kernels": _lst("tem_fused"),
        "poi_fused_kernels": _lst("poi_fused"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--tag", default="t25z14")
    args = ap.parse_args()
    assert torch.cuda.is_available(), "GPU node required"
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    policy = load_policy()
    g = torch.Generator().manual_seed(1000)
    b, n = build_batch(policy, "cuda", g, B=args.batch)

    out = {"protocol": {
               "phase": "task25z14_fusion_products", "batch": args.batch,
               "design": "paired base(reduce-overhead) vs max-autotune at "
                         "B=1; FULL kernel-name census (not top-8); "
                         "Inductor kernel names encode the fusion product "
                         "(tem_fused=GEMM+epilogue template, poi_fused="
                         "pointwise chain, cutlass_tc=unfused cuBLASLt GEMM)",
               "question": "are the 25z13 M=50 fusion opportunities (q/k/v "
                           "head-split views, gate/up silu-mul, o/down "
                           "residual add_) realized by Inductor under each "
                           "mode, or missed?"},
           "census": {}}

    tdir = _artifacts_root() / "task25z14" / "traces"
    tdir.mkdir(parents=True, exist_ok=True)
    plans = {"base": _plan("reduce-overhead"),
             "ma": _plan("max-autotune")}
    for aname, mode in (("base", "reduce-overhead"),
                        ("ma", "max-autotune")):
        t0 = time.perf_counter()
        try:
            with torch.inference_mode():
                _s, _r, cleanup = execute_plan(policy, b, n, plans[aname])
                try:
                    out["census"][aname] = _kernel_census(
                        policy.predict_action_chunk, b, n,
                        tdir / f"{aname}.json")
                    out["census"][aname]["install_s"] = round(
                        time.perf_counter() - t0, 1)
                finally:
                    cleanup(); gc.collect(); torch.cuda.empty_cache()
            c = out["census"][aname]
            print(f"[t25z14 {aname}] launches="
                  f"{c['kernel_launches_per_predict']} "
                  f"gpu_ms={c['kernel_gpu_ms_per_predict']} "
                  f"install_s={c['install_s']} "
                  f"patterns="
                  f"{ {k: v['launches'] for k, v in c['patterns'].items()} }",
                  flush=True)
        except Exception as e:
            import traceback; traceback.print_exc()
            out["census"][aname] = {
                "error": f"{type(e).__name__}: {str(e)[:300]}"}

    # ---- diff readout ----------------------------------------------------
    bc = out["census"].get("base", {})
    mc = out["census"].get("ma", {})
    diff = {}
    if "patterns" in bc and "patterns" in mc:
        for p in sorted(set(bc["patterns"]) | set(mc["patterns"])):
            b_l = bc["patterns"].get(p, {}).get("launches", 0)
            m_l = mc["patterns"].get(p, {}).get("launches", 0)
            b_d = bc["patterns"].get(p, {}).get("distinct_names", 0)
            m_d = mc["patterns"].get(p, {}).get("distinct_names", 0)
            diff[p] = {"base_launches": b_l, "ma_launches": m_l,
                       "d_launches": round(m_l - b_l, 1),
                       "base_names": b_d, "ma_names": m_d,
                       "d_names": m_d - b_d}
    out["pattern_diff"] = diff
    b_tem = {k["name"] for k in bc.get("tem_fused_kernels", [])}
    m_tem = {k["name"] for k in mc.get("tem_fused_kernels", [])}
    out["tem_fused_only_in_ma"] = sorted(m_tem - b_tem)
    out["tem_fused_only_in_base"] = sorted(b_tem - m_tem)
    out["readout"] = (
        f"base launches={bc.get('kernel_launches_per_predict')} "
        f"ma launches={mc.get('kernel_launches_per_predict')}; "
        f"tem_fused distinct: base={len(b_tem)} ma={len(m_tem)}; "
        f"only-in-ma templates={len(out['tem_fused_only_in_ma'])} "
        f"only-in-base={len(out['tem_fused_only_in_base'])}")

    op_path = ROOT / "results" / f"task25z14_fusion_products_{args.tag}.json"
    op_path.parent.mkdir(parents=True, exist_ok=True)
    op_path.write_text(json.dumps(out, indent=1, default=str))
    print("[t25z14] pattern diff:", json.dumps(diff, indent=1))
    print("[t25z14] tem_fused only in ma:",
          json.dumps(out["tem_fused_only_in_ma"], indent=1))
    print("[t25z14] readout:", out["readout"])
    print("wrote", op_path)


if __name__ == "__main__":
    main()