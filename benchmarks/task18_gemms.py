"""Phase VI Task 18a: GEMM shape attribution on the current best system.

Task 16's B=2 kernel census showed 39% of GPU time in TINY wmma GEMMs
(832+72 launches, 32x32 tiles, ~7us each — launch/occupancy-bound) plus
~2.4ms of FP32 non-tensor-core GEMMs (magma_sgemmEx x176, simt_sgemm x80)
inside a bf16 pipeline. Flash attention is already fused (flash_fwd present),
so the SDPA-rewrite idea is dead; the classic fix for many small GEMMs that
share an input is HORIZONTAL LINEAR FUSION (concat weights: q/k/v, gate/up),
which Inductor does not do. Before writing such a pass we need the facts:
which modules/shapes consume the GPU time, and which GEMM pairs share an
input tensor (fusion candidates).

Method: profile N predicts of the fs_msB_nokv system (B=1/s10, the primary
workload) with record_shapes=True; join chrome-trace cpu_op events (which
carry Input Dims) to kernel durations via the correlation id; aggregate GPU
ms by (op, dims); then scan for same-first-operand GEMM pairs as fusion
candidates. Read-only profiling — no plan changes, no measurements of
performance claims (this is a scoping profile; the fusion pass gets its own
paired benchmark).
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
GEMM_OPS = {"aten::mm", "aten::addmm", "aten::bmm", "aten::matmul",
            "aten::linear", "aten::_int_mm", "aten::addmm_", "aten::mm_"}


def _plan_best():
    d = {"graph_passes": ["per_request_licm"],
         "prefill": {"compile": True, "mode": "reduce-overhead", "scope": "prefill",
                     "vision": "cg_consolidated", "kv_clone": False},
         "denoise": {"compile": True, "mode": "reduce-overhead", "cudagraph": True,
                     "granularity": 1, "cudagraph_scope": "per-unit"},
         "cache": "static_cache", "kernel_tier": "default", "source": "rules",
         "mark_step_begin": True}
    p = CompilePlan.from_dict(d)
    problems = p.validate()
    assert not problems, f"plan illegal: {problems}"
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predicts", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--tag", default="t18gemm")
    args = ap.parse_args()
    assert torch.cuda.is_available(), "GPU node required"
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    policy = load_policy()
    g = torch.Generator().manual_seed(1000)
    batch, noise = build_batch(policy, "cuda", g, B=args.batch)

    plan = _plan_best()
    with torch.inference_mode():
        _s, report, cleanup = execute_plan(policy, batch, noise, plan)
        try:
            for _ in range(args.warmup):
                policy.predict_action_chunk(batch, noise=noise)
            torch.cuda.synchronize()
            from torch.profiler import profile, ProfilerActivity
            tdir = Path("/cluster/data/users/yjy/FlowSpec/artifacts/task18")
            tdir.mkdir(parents=True, exist_ok=True)
            tpath = tdir / f"{args.tag}_trace.json"
            with profile(activities=[ProfilerActivity.CPU,
                                     ProfilerActivity.CUDA],
                         record_shapes=True) as prof:
                for _ in range(args.predicts):
                    policy.predict_action_chunk(batch, noise=noise)
                torch.cuda.synchronize()
            prof.export_chrome_trace(str(tpath))
        finally:
            cleanup(); gc.collect(); torch.cuda.empty_cache()

    tr = json.loads(tpath.read_text())
    events = tr.get("traceEvents", tr) if isinstance(tr, dict) else tr

    # Join key is "External id" (cpu_op events carry NO correlation field;
    # kernels carry both correlation and External id). Kernels inside CUDA
    # graph replays still carry the External id of the captured op.
    ext_ms = defaultdict(float)
    ext_knames = defaultdict(list)
    kern_by_name = defaultdict(lambda: [0, 0.0])
    for e in events:
        if e.get("cat") == "kernel":
            ext = e.get("args", {}).get("External id")
            ext_ms[ext] += e.get("dur", 0) / 1000.0
            ext_knames[ext].append(e["name"])
            k = kern_by_name[e["name"]]
            k[0] += 1; k[1] += e.get("dur", 0) / 1000.0

    # attribute GPU ms to gemm-shaped cpu ops; flag fp32 (non-tensor-core) kernels
    by_shape = defaultdict(lambda: {"count": 0, "gpu_ms": 0.0, "kernels": set()})
    FP32_PAT = ("sgemm", "sgemmEx")
    for e in events:
        if e.get("cat") != "cpu_op":
            continue
        nm = str(e.get("name", ""))
        if nm not in GEMM_OPS and "gemm" not in nm.lower() and "linalg" not in nm:
            continue
        a = e.get("args", {})
        dims = a.get("Input Dims") or a.get("Concrete Inputs")
        itypes = a.get("Input type")
        key = (nm, json.dumps(dims) if dims is not None else "?",
               json.dumps(itypes) if itypes else "?")
        rec = by_shape[key]
        rec["count"] += 1
        ext = a.get("External id")
        for kn in ext_knames.get(ext, ()):
            rec["kernels"].add("fp32" if any(p in kn.lower() for p in FP32_PAT)
                               else "tc")
        rec["gpu_ms"] += ext_ms.get(ext, 0.0)
    rows = []
    for (op, dims, itypes), rec in by_shape.items():
        rows.append({"op": op, "dims": dims, "input_types": itypes,
                     "count": rec["count"],
                     "gpu_ms_per_predict": round(rec["gpu_ms"] / args.predicts, 3),
                     "kernel_family": sorted(rec["kernels"])})
    rows.sort(key=lambda r: -r["gpu_ms_per_predict"])

    # fusion candidates: same op, same first-operand dims, >=2 distinct shapes
    by_first = defaultdict(list)
    for r in rows:
        try:
            dd = json.loads(r["dims"])
            if isinstance(dd, list) and len(dd) >= 2 and all(isinstance(x, list) for x in dd):
                by_first[(r["op"], json.dumps(dd[0]))].append(r)
        except Exception:
            continue
    candidates = []
    for key, group in by_first.items():
        if len(group) >= 2:
            tot = sum(r["gpu_ms_per_predict"] for r in group)
            candidates.append({"shared_input": key[1], "op": key[0],
                               "total_gpu_ms_per_predict": round(tot, 3),
                               "members": [(r["dims"], r["gpu_ms_per_predict"],
                                            r["count"]) for r in group]})
    candidates.sort(key=lambda c: -c["total_gpu_ms_per_predict"])

    out = {"phase": "task18a_gemm_shapes", "batch": args.batch,
           "predicts": args.predicts, "plan": plan.to_dict(),
           "total_kernel_gpu_ms_per_predict": round(
               sum(k[1] for k in kern_by_name.values()) / args.predicts, 3),
           "top_kernels": sorted(([n, c, round(d / args.predicts, 3)]
                                  for n, (c, d) in kern_by_name.items()),
                                 key=lambda x: -x[2])[:15],
           "gemm_by_shape": rows[:60],
           "fusion_candidates": candidates[:25]}
    op = ROOT / "results" / f"task18_gemm_{args.tag}.json"
    op.write_text(json.dumps(out, indent=1))
    print("total kernel GPU ms/predict:",
          out["total_kernel_gpu_ms_per_predict"])
    print("--- top GEMM shapes (gpu ms/predict) ---")
    for r in rows[:25]:
        print(f"{r['gpu_ms_per_predict']:8.3f} x{r['count']:5d} "
              f"{r['op']:16s} {r['dims'][:70]} {r['kernel_family']}")
    print("--- fusion candidates (shared first operand) ---")
    for c in candidates[:12]:
        print(f"{c['total_gpu_ms_per_predict']:8.3f}ms {c['op']} input={c['shared_input'][:40]}")
        for dims, ms, cnt in c["members"]:
            print(f"           {ms:7.3f} x{cnt:4d} {dims[:80]}")
    print("wrote", op)


if __name__ == "__main__":
    main()