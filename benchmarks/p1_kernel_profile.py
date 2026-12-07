#!/usr/bin/env python
"""Phase V P1.1: kernel-level re-profiling of the CURRENT BEST config (flowspec_prefill).

Config == the ~29-30ms system best: Static Cache + compiled prefill VLM forward
(inductor default) + denoise_step reduce-overhead (per-unit CUDA graph); embed eager.

(A) region wall-time (CUDA events): embed_prefix / prefill vlmf / denoise loop
(B) E2E torch.profiler (record_shapes): top kernels + aten-op SHAPE inventory
    (the real hot-GEMM/conv/attention shapes that drive P1.3 kernel work)
(C) per-region isolated profiles: capture the REAL call args of each region during
    one predict, then loop that region standalone under the profiler -> per-region
    hot ops + shapes (embed vision encoder / prefill VLM / denoise step)

Output: results/p1_kernel_profile.json (git-tracked, small). GPU-only.
"""
from __future__ import annotations
import argparse, json, os, sys, time
from collections import defaultdict
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE)); sys.path.insert(0, str(_HERE.parent))
import torch
from run_smolvla import build_batch

ROOT = _HERE.parent
GEMM_OPS = {"aten::mm", "aten::addmm", "aten::bmm", "aten::matmul", "aten::baddbmm",
            "aten::convolution", "aten::conv2d", "aten::_convolution",
            "aten::_scaled_dot_product_flash_attention",
            "aten::scaled_dot_product_attention", "aten::_scaled_dot_product_cudnn_attention"}


def categorize(name):
    n = name.lower()
    if any(t in n for t in ("graph", "cudagraph", "graphlaunch")):
        return "cudagraph_replay"
    if "triton" in n or "compiledfxgraph" in n.replace(" ", "").lower():
        return "triton_or_compiled"
    if any(t in n for t in ("flash", "sdpa", "attn", "attention")):
        return "attention"
    if any(t in n for t in ("mm", "gemm", "wmma", "cutlass", "magma", "cublas")):
        return "gemm"
    if any(t in n for t in ("copy", "cast", "to_copy", "index", "fill", "cat", "clone",
                            "memcpy", "gather", "scatter", "elementwise")):
        return "copy/cast/alloc"
    if any(t in n for t in ("norm", "sum", "mean", "div", "silu", "sigmoid", "rsqrt")):
        return "norm/math"
    return "other"


def shape_inventory(prof, limit=50):
    """Aggregate aten GEMM/conv/attn ops by (op, input shapes) -> count/cpu_ms."""
    agg = defaultdict(lambda: [0, 0.0])
    for ev in prof.events():
        name = getattr(ev, "name", None) or getattr(ev, "key", "")
        if name not in GEMM_OPS:
            continue
        shapes = getattr(ev, "input_shapes", None)
        key = json.dumps(shapes, default=str) if shapes else "[]"
        a = agg[(name, key)]
        a[0] += 1
        a[1] += ev.self_cpu_time_total / 1000.0
    items = [{"op": k[0], "input_shapes": json.loads(k[1]), "count": v[0],
              "cpu_ms": round(v[1], 3)} for k, v in agg.items()]
    items.sort(key=lambda d: -d["count"])
    return items[:limit]


def top_kernels(prof, limit=25):
    rows = []
    for ev in prof.key_averages():
        if ev.self_device_time_total > 0:
            rows.append([ev.key[:90], ev.count,
                         round(ev.self_device_time_total / 1000.0, 3),
                         categorize(ev.key)])
    rows.sort(key=lambda r: -r[2])
    return rows[:limit]


def cat_totals(prof):
    cat = defaultdict(lambda: [0, 0.0])
    for ev in prof.key_averages():
        if ev.self_device_time_total > 0:
            c = categorize(ev.key)
            cat[c][0] += ev.count
            cat[c][1] += ev.self_device_time_total / 1000.0
    return {c: {"count": v[0], "cuda_ms": round(v[1], 2)}
            for c, v in sorted(cat.items(), key=lambda kv: -kv[1][1])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.environ.get("FLOWSPEC_CHECKPOINTS",
                    "/cluster/data/users/yjy/FlowSpec/checkpoints") + "/smolvla_base")
    ap.add_argument("--out", default=str(ROOT / "results" / "p1_kernel_profile.json"))
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--region-iters", type=int, default=20)
    args = ap.parse_args()
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    g = torch.Generator().manual_seed(0); device = "cuda"
    assert torch.cuda.is_available(), "GPU node required"
    print("device", torch.cuda.get_device_name(0),
          "cap", torch.cuda.get_device_capability(0), flush=True)

    from torch.profiler import profile, ProfilerActivity
    from ai_compiler.passes.static_cache import install_static_cache
    from lerobot.policies.smolvla import SmolVLAPolicy
    policy = SmolVLAPolicy.from_pretrained(args.ckpt).to(device).eval()
    model = policy.model
    _si, uninstall_cache = install_static_cache(policy.config.num_vlm_layers)
    batch, noise = build_batch(policy, device, g)

    orig_embed = model.embed_prefix
    orig_vlmf = model.vlm_with_expert.forward
    orig_denoise = model.denoise_step
    c_vlmf = torch.compile(orig_vlmf, mode="default")
    c_denoise = torch.compile(orig_denoise, mode="reduce-overhead")

    # ---- (A) region wall-time on the best config -------------------------------
    reg = {"embed": [], "prefill": [], "denoise": []}

    def wrap_embed(*a, **k):
        s, e = torch.cuda.Event(True), torch.cuda.Event(True); s.record()
        r = orig_embed(*a, **k); e.record(); reg["embed"].append((s, e)); return r

    def wrap_vlmf(*a, **k):
        if k.get("past_key_values") is None:
            s, e = torch.cuda.Event(True), torch.cuda.Event(True); s.record()
            r = c_vlmf(*a, **k); e.record(); reg["prefill"].append((s, e)); return r
        return orig_vlmf(*a, **k)

    def wrap_denoise(*a, **k):
        s, e = torch.cuda.Event(True), torch.cuda.Event(True); s.record()
        r = c_denoise(*a, **k); e.record(); reg["denoise"].append((s, e)); return r

    model.embed_prefix = wrap_embed
    model.vlm_with_expert.forward = wrap_vlmf
    model.denoise_step = wrap_denoise
    for _ in range(3):
        with torch.no_grad():
            policy.predict_action_chunk(batch, noise=noise)
    torch.cuda.synchronize()
    reg = {"embed": [], "prefill": [], "denoise": []}
    wall0 = time.perf_counter()
    for _ in range(args.iters):
        with torch.no_grad():
            policy.predict_action_chunk(batch, noise=noise)
    torch.cuda.synchronize()
    wall = (time.perf_counter() - wall0) / args.iters * 1e3
    avg = lambda lst: sum(s.elapsed_time(e) for s, e in lst) / max(1, len(lst))
    region_ms = {
        "embed_prefix_ms": round(avg(reg["embed"]), 3),
        "prefill_vlmf_ms": round(avg(reg["prefill"]), 3),
        "denoise_loop_total_ms": round(sum(s.elapsed_time(e) for s, e in reg["denoise"]) / args.iters, 3),
        "denoise_per_step_ms": round(avg(reg["denoise"]), 3),
        "wall_ms": round(wall, 3),
    }
    print("[region]", region_ms, flush=True)

    # ---- capture real call args for isolated region profiling ------------------
    cap = {}

    def cap_embed(*a, **k):
        cap.setdefault("embed", (a, k)); return orig_embed(*a, **k)

    def cap_vlmf(*a, **k):
        if "prefill" not in cap and k.get("past_key_values") is None:
            cap["prefill"] = (a, k)
        return orig_vlmf(*a, **k)

    def cap_denoise(*a, **k):
        cap.setdefault("denoise", (a, k)); return orig_denoise(*a, **k)

    model.embed_prefix = cap_embed
    model.vlm_with_expert.forward = cap_vlmf
    model.denoise_step = cap_denoise
    with torch.no_grad():
        policy.predict_action_chunk(batch, noise=noise)
    torch.cuda.synchronize()
    model.embed_prefix = orig_embed
    model.vlm_with_expert.forward = orig_vlmf
    model.denoise_step = orig_denoise
    assert set(cap) == {"embed", "prefill", "denoise"}, f"capture incomplete: {list(cap)}"

    # ---- (B) E2E profiler on the best config -----------------------------------
    model.vlm_with_expert.forward = (lambda *a, **k:
                                     (c_vlmf(*a, **k) if k.get("past_key_values") is None
                                      else orig_vlmf(*a, **k)))
    model.denoise_step = c_denoise
    for _ in range(2):
        with torch.no_grad():
            policy.predict_action_chunk(batch, noise=noise)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                 record_shapes=True) as prof:
        for _ in range(3):
            with torch.no_grad():
                policy.predict_action_chunk(batch, noise=noise)
        torch.cuda.synchronize()
    e2e = {"top_kernels": top_kernels(prof), "categories_ms": cat_totals(prof),
           "shape_inventory": shape_inventory(prof)}
    print("[e2e] categories:", json.dumps(e2e["categories_ms"]), flush=True)

    # ---- (C) isolated per-region profiles (eager args, real shapes) -------------
    isolated = {}
    for rname in ("embed", "prefill", "denoise"):
        a, k = cap[rname]
        fn = {"embed": orig_embed, "prefill": orig_vlmf, "denoise": orig_denoise}[rname]
        for _ in range(2):
            with torch.no_grad():
                fn(*a, **k)
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                     record_shapes=True) as rprof:
            with torch.no_grad():
                for _ in range(args.region_iters):
                    fn(*a, **k)
            torch.cuda.synchronize()
        isolated[rname] = {"iters": args.region_iters,
                           "top_kernels": top_kernels(rprof, 15),
                           "categories_ms": cat_totals(rprof),
                           "shape_inventory": shape_inventory(rprof, 40)}
        print(f"[region {rname}] cats:", json.dumps(isolated[rname]["categories_ms"]), flush=True)

    out = {"config": "flowspec_prefill (static cache + compiled prefill vlmf + denoise RO per-unit)",
           "region_ms": region_ms, "e2e_profiler": e2e, "isolated_regions": isolated,
           "peak_mem_mb": round(torch.cuda.max_memory_allocated() / 1e6, 1),
           "device": torch.cuda.get_device_name(0)}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False, default=float))
    print("wrote", args.out)
    if uninstall_cache is not None:
        uninstall_cache()


if __name__ == "__main__":
    main()