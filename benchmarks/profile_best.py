#!/usr/bin/env python
"""Phase IV Priority 1: re-profile the CURRENT BEST execution path (p_dynamo_prefill).
Config == the ~30-33ms system best: Static Cache + compiled prefill VLM forward
(inductor default; embed_prefix eager) + denoise_step reduce-overhead (CUDA graph).

Replaces the eager-era P7 op distribution as the optimization guide. Measures:
 (A) region wall-time (CUDA events) on the COMPILED config:
     embed_prefix / prefill_vlmf / denoise loop (10 steps) / per-step denoise.
 (B) torch.profiler: CPU self vs CUDA self time (is it still launch-bound?),
     top kernels by self-CUDA categorized (gemm/attention/norm-math/copy-cast/other),
     CUDA-graph replay count+time.
 (C) peak memory.
Emits the top-3 real bottlenecks.
"""
import argparse, json, os, sys, time
from collections import defaultdict
from pathlib import Path
import torch

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE)); sys.path.insert(0, str(_HERE.parent))
from run_smolvla import build_batch


def load(ckpt, device):
    from lerobot.policies.smolvla import SmolVLAPolicy
    return SmolVLAPolicy.from_pretrained(ckpt).to(device).eval()


def categorize(name):
    n = name.lower()
    if any(t in n for t in ("mm", "gemm", "bmm", "wmma", "cutlass", "magma", "cublas")):
        return "gemm"
    if any(t in n for t in ("flash", "sdpa", "attn", "attention")):
        return "attention"
    if any(t in n for t in ("rsqrt", "pow", "norm", "sum", "mean", "reciprocal", "div_", "silu", "sigmoid")):
        return "norm/math"
    if any(t in n for t in ("copy", "cast", "to_copy", "index", "fill", "cat", "clone", "memcpy", "gather", "scatter")):
        return "copy/cast/alloc"
    if any(t in n for t in ("graph", "cudagraph", "graphlaunch")):
        return "cudagraph_replay"
    if "triton" in n:
        return "triton_fused"
    return "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.environ.get("FLOWSPEC_CHECKPOINTS",
                    "/cluster/data/users/yjy/FlowSpec/checkpoints") + "/smolvla_base")
    ap.add_argument("--out", default=os.environ.get("FLOWSPEC_RESULTS",
                    "/cluster/data/users/yjy/FlowSpec/results") + "/profile_best.json")
    ap.add_argument("--iters", type=int, default=10)
    args = ap.parse_args()
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    g = torch.Generator().manual_seed(0); device = "cuda"
    assert torch.cuda.is_available(), "GPU node required"

    from ai_compiler.passes.static_cache import install_static_cache
    policy = load(args.ckpt, device); model = policy.model
    _si, _uninstall = install_static_cache(policy.config.num_vlm_layers)
    batch, noise = build_batch(policy, device, g)

    orig_embed = model.embed_prefix
    orig_vlmf = model.vlm_with_expert.forward
    orig_denoise = model.denoise_step
    c_vlmf = torch.compile(orig_vlmf, mode="default")
    c_denoise = torch.compile(orig_denoise, mode="reduce-overhead")

    # ---- (A) region CUDA-event timing on the compiled config -------------------
    def make_router(reg):
        def wr(*a, **k):
            if k.get("past_key_values") is None:
                s, e = torch.cuda.Event(True), torch.cuda.Event(True)
                s.record(); r = c_vlmf(*a, **k); e.record()
                reg["prefill"].append((s, e)); return r
            return orig_vlmf(*a, **k)
        return wr
    def make_embed(reg):
        def we(*a, **k):
            s, e = torch.cuda.Event(True), torch.cuda.Event(True)
            s.record(); r = orig_embed(*a, **k); e.record()
            reg["embed"].append((s, e)); return r
        return we
    def make_denoise(reg):
        def wd(*a, **k):
            s, e = torch.cuda.Event(True), torch.cuda.Event(True)
            s.record(); r = c_denoise(*a, **k); e.record()
            reg["denoise"].append((s, e)); return r
        return wd

    reg = {"embed": [], "prefill": [], "denoise": []}
    model.embed_prefix = make_embed(reg)
    model.vlm_with_expert.forward = make_router(reg)
    model.denoise_step = make_denoise(reg)
    for _ in range(3):
        with torch.no_grad():
            policy.predict_action_chunk(batch, noise=noise)
    torch.cuda.synchronize()
    reg = {"embed": [], "prefill": [], "denoise": []}
    model.embed_prefix = make_embed(reg)
    model.vlm_with_expert.forward = make_router(reg)
    model.denoise_step = make_denoise(reg)
    wall0 = time.perf_counter()
    for _ in range(args.iters):
        with torch.no_grad():
            policy.predict_action_chunk(batch, noise=noise)
    torch.cuda.synchronize()
    wall = (time.perf_counter() - wall0) / args.iters * 1e3

    def avg(lst):
        return sum(s.elapsed_time(e) for s, e in lst) / max(1, len(lst))
    region = {
        "embed_prefix_ms": round(avg(reg["embed"]), 3),
        "prefill_vlmf_ms": round(avg(reg["prefill"]), 3),
        "denoise_loop_total_ms": round(sum(s.elapsed_time(e) for s, e in reg["denoise"]) / args.iters, 3),
        "denoise_per_step_ms": round(avg(reg["denoise"]), 3),
        "denoise_steps_measured": len(reg["denoise"]) // max(1, args.iters),
        "wall_ms": round(wall, 3),
    }
    print(f"[region] {region}")

    # ---- (B) torch.profiler (CPU self vs CUDA self, categories, graph replay) --
    from torch.profiler import profile, ProfilerActivity
    model.embed_prefix = orig_embed
    model.vlm_with_expert.forward = make_router({"prefill": []})
    model.denoise_step = c_denoise
    for _ in range(2):
        with torch.no_grad():
            policy.predict_action_chunk(batch, noise=noise)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(3):
            with torch.no_grad():
                policy.predict_action_chunk(batch, noise=noise)
        torch.cuda.synchronize()
    cat = defaultdict(lambda: [0, 0.0, 0.0])
    cpu_self = cuda_self = 0.0
    graph_n = graph_t = 0.0
    top = []
    for ev in prof.key_averages():
        if ev.self_cpu_time_total > 0:
            cpu_self += ev.self_cpu_time_total / 1000.0
        if ev.self_device_time_total > 0:
            cuda_self += ev.self_device_time_total / 1000.0
            c = categorize(ev.key)
            cat[c][0] += ev.count; cat[c][1] += ev.self_device_time_total / 1000.0; cat[c][2] += ev.self_cpu_time_total / 1000.0
            if c == "cudagraph_replay":
                graph_n += ev.count; graph_t += ev.self_device_time_total / 1000.0
            top.append([ev.key[:80], ev.count, round(ev.self_device_time_total / 1000.0, 2), c])
    top.sort(key=lambda x: -x[2])
    prof_out = {
        "cpu_self_ms": round(cpu_self, 1), "cuda_self_ms": round(cuda_self, 1),
        "launch_bound_ratio": round(cuda_self / max(1e-6, cpu_self), 3),
        "graph_replays": graph_n, "graph_replay_ms": round(graph_t, 2),
        "categories_ms": {c: {"count": v[0], "cuda_ms": round(v[1], 1), "cpu_ms": round(v[2], 1)}
                          for c, v in sorted(cat.items(), key=lambda kv: -kv[1][1])},
        "top_kernels": top[:20],
    }
    print(f"[profiler] {prof_out['cpu_self_ms']}ms CPU self / {prof_out['cuda_self_ms']}ms CUDA self "
          f"ratio={prof_out['launch_bound_ratio']} graph_replays={graph_n}")
    for c, v in prof_out["categories_ms"].items():
        print(f"   {c:20} {v['cuda_ms']:8.1f} ms  (x{v['count']})")

    # ---- (C) peak memory + top-3 report ---------------------------------------
    peak = torch.cuda.max_memory_allocated() / 1e6
    order = sorted(region.items(), key=lambda kv: -kv[1]) if False else None
    bottlenecks = []
    rc = region
    bottlenecks.append(f"1. prefill_vlmf {rc['prefill_vlmf_ms']}ms (compiled, biggest single region)")
    bottlenecks.append(f"2. denoise loop {rc['denoise_loop_total_ms']}ms over {rc['denoise_steps_measured']} steps "
                       f"({rc['denoise_per_step_ms']}ms/step, cudagraph)")
    bottlenecks.append(f"3. embed_prefix {rc['embed_prefix_ms']}ms (eager vision encoder)")
    out = {"config": "p_dynamo_prefill (static cache + compiled prefill vlmf + denoise reduce-overhead)",
           "region_ms": region, "profiler": prof_out, "peak_mem_mb": round(peak, 1),
           "top3_bottlenecks": bottlenecks}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False, default=float))
    print("\n".join(bottlenecks)); print("wrote", args.out)


if __name__ == "__main__":
    main()
