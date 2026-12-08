"""Task 7: standalone KV boundary-clone D2D overhead microbench.

Reads the boundary-ownership record from a Task 7 combo result (the base arm's
KV entry: policy, bytes_per_request, shape_dtype), replicates the per-request
clone pattern (N eager D2D clones of the prefill KV boundary tensors), and
times it with CUDA events + wall clock. This quantifies the runtime cost of
the `clone_outside_capture` policy that Task 4b introduced as an implicit
compile-mode gate and Task 7 made explicit (ai_compiler/ownership.py): the
policy exists to dodge cudagraph_trees' "output overwritten by a subsequent
run" check on prefill-CG output KV; its price is one D2D copy per request.

Usage (GPU): python benchmarks/task7_clone_microbench.py [--src results/...]
Writes: results/task7_clone_microbench_<tag>.json
"""
from __future__ import annotations
import argparse, gc, json, math, re, statistics, time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]


def parse_shape_dtype(s: str):
    """'(1, 5, 241, 64):bfloat16' or '32 tensors, first (1, 5, 241, 64):bfloat16'."""
    m = re.search(r"\(([\d,\s]+)\):\s*([A-Za-z0-9_]+)", s or "")
    if not m:
        return None, None, 1
    shape = tuple(int(x) for x in m.group(1).split(","))
    dtype = getattr(torch, m.group(2).strip(), torch.bfloat16)
    head = (s or "").split()[0]
    n_ten = int(head) if head.isdigit() else 1
    return shape, dtype, n_ten


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="results/task7_licmcombo_t7combo2.json")
    ap.add_argument("--tag", default="t7clone")
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=20)
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("needs a CUDA device")

    d = json.loads((ROOT / args.src).read_text())
    bo = d["analysis"]["arms_summary"]["base"].get("boundary_ownership") or {}
    ents = [e for e in (bo.get("kv") or {}).get("entries", [])
            if e.get("bytes_per_request")]
    if not ents:
        raise SystemExit(f"no KV boundary entry with bytes in {args.src}")
    e0 = ents[0]
    shape, dtype, n_ten = parse_shape_dtype(e0.get("shape_dtype", ""))
    if shape is None:
        raise SystemExit(f"cannot parse shape_dtype {e0.get('shape_dtype')!r}")

    one_bytes = math.prod(shape) * torch.empty(0, dtype=dtype).element_size()
    total_bytes = e0["bytes_per_request"]
    assert one_bytes * n_ten == total_bytes, \
        f"bytes mismatch: {n_ten}x{one_bytes} != {total_bytes}"

    ts = [torch.empty(shape, dtype=dtype, device="cuda") for _ in range(n_ten)]
    dev = torch.cuda.current_device()

    def run_clones():
        return [t.clone() for t in ts]

    for _ in range(args.warmup):
        cl = run_clones(); del cl
    torch.cuda.synchronize()

    # wall-clock per request
    t0 = time.perf_counter()
    for _ in range(args.reps):
        cl = run_clones(); del cl
    torch.cuda.synchronize()
    wall_ms = (time.perf_counter() - t0) / args.reps * 1000.0

    # CUDA-event GPU time per request (per-rep events, median)
    ev_ms = []
    for _ in range(args.reps):
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record()
        cl = run_clones(); del cl
        e.record()
        torch.cuda.synchronize()
        ev_ms.append(s.elapsed_time(e))
    ev_med = statistics.median(ev_ms)
    ev_p95 = sorted(ev_ms)[int(0.95 * len(ev_ms))]

    # control: empty loop (event overhead floor)
    ctrl = []
    for _ in range(args.reps):
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record(); e.record()
        torch.cuda.synchronize()
        ctrl.append(s.elapsed_time(e))
    ctrl_med = statistics.median(ctrl)

    base_p50s = (d.get("analysis", {}).get("arms_summary", {})
                 .get("base", {}).get("p50A_per_round") or [])
    base_p50_med = statistics.median(base_p50s) if base_p50s else None
    overhead_pct = (round(ev_med / base_p50_med * 100, 3)
                    if base_p50_med else None)

    out = {
        "source": args.src,
        "policy": e0.get("policy"),
        "tensor": e0.get("tensor"),
        "n_tensors": n_ten,
        "shape": list(shape),
        "dtype": str(dtype),
        "bytes_per_request": total_bytes,
        "reps": args.reps, "warmup": args.warmup,
        "wall_ms_per_request": round(wall_ms, 4),
        "gpu_event_ms_median": round(ev_med, 4),
        "gpu_event_ms_p95": round(ev_p95, 4),
        "event_floor_ms_median": round(ctrl_med, 4),
        "effective_d2d_gbps": round(total_bytes / (ev_med / 1000.0) / 1e9, 1),
        "base_p50_median_ms": base_p50_med,
        "overhead_pct_of_base_request": overhead_pct,
        "note": ("clone_outside_capture policy cost: N eager D2D clones of the "
                 "prefill-CG KV boundary tensors per request; the policy exists "
                 "to avoid cudagraph_trees' 'output overwritten' check (Task 4). "
                 "mark_step_begin (alternative policy) not implemented — its per-call "
                 "overhead is not measurable in isolation here."),
        "provenance": "real measurement, standalone microbench (task7_clone_microbench.py)",
    }
    op = ROOT / "results" / f"task7_clone_microbench_{args.tag}.json"
    op.write_text(json.dumps(out, indent=2))
    print("wrote", op)
    print(json.dumps(out, indent=1))
    for t in ts:
        del t
    gc.collect(); torch.cuda.empty_cache()


if __name__ == "__main__":
    main()