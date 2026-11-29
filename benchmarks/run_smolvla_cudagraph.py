#!/usr/bin/env python
"""CUDA-graph capture of the SmolVLA denoising loop via Static Cache.

Approach (Core Task 1): install the Static Cache (immutable prefix, no in-place
cache mutation), then compile ONLY `denoise_step` with mode="reduce-overhead"
(CUDA graphs). The model's own Euler loop drives 10 compiled denoise steps; the
eager prefill (run each call, uncompiled) (re)derives the immutable prefix from
the input, so per-request conditions are always recomputed (no stale reuse).

This confirms CUDA-graph capture actually happens (the full-predict_action_chunk
compile crashed on the in-cache mutation) and measures the full action-chunk
latency with the denoise loop graph-captured.

Usage (GPU node, flowspec env):
  python benchmarks/run_smolvla_cudagraph.py --iters 40 --warmup 5
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path
import torch
_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here); sys.path.insert(0, os.path.dirname(_here))
from run_smolvla import build_batch
from ai_compiler.passes.static_cache import install_static_cache


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=os.environ.get("FLOWSPEC_CHECKPOINTS",
                  "/cluster/data/users/yjy/FlowSpec/checkpoints") + "/smolvla_base")
    p.add_argument("--iters", type=int, default=40)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None)
    args = p.parse_args()
    torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    g = torch.Generator().manual_seed(args.seed)
    device = "cuda"
    assert torch.cuda.is_available(), "GPU node required"
    print("device:", torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))

    from lerobot.policies.smolvla import SmolVLAPolicy
    policy = SmolVLAPolicy.from_pretrained(args.ckpt).to(device).eval()
    model = policy.model
    nlayers = policy.config.num_vlm_layers
    batch, noise = build_batch(policy, device, g)

    with torch.inference_mode():
        ref = policy.predict_action_chunk(batch, noise=noise).cpu()

    _si, uninstall = install_static_cache(nlayers)
    res = {"num_layers": nlayers, "mode": "reduce-overhead(cudagraph) on denoise_step"}
    try:
        compiled_step = torch.compile(model.denoise_step, mode="reduce-overhead")
        model.denoise_step = compiled_step  # plain callable in instance dict (no re-self-bind)

        base = policy.predict_action_chunk
        import statistics
        with torch.inference_mode():
            t0 = time.perf_counter(); out = None
            for _ in range(args.warmup):
                out = base(batch, noise=noise)
            torch.cuda.synchronize()
            first_ms = (time.perf_counter() - t0) * 1e3 / max(1, args.warmup)
            xs = []
            for _ in range(args.iters):
                s, e = torch.cuda.Event(True), torch.cuda.Event(True)
                s.record(); out = base(batch, noise=noise); e.record()
                torch.cuda.synchronize(); xs.append(s.elapsed_time(e))
            xs.sort(); n = len(xs)
        res["result"] = {
            "first_pass_ms": round(first_ms, 2),
            "p50_ms": round(xs[n//2], 3), "mean_ms": round(statistics.mean(xs), 3),
            "p95_ms": round(xs[min(n-1, int(0.95*n))], 3),
            "finite": bool(torch.isfinite(out.cpu()).all().item()),
            "diff_vs_eager": (out.cpu() - ref).abs().max().item(),
            "peak_alloc_mb": round(torch.cuda.memory_allocated()/1e6, 1),
        }
        # kernel count over one full call (graph replay -> far fewer launches than eager)
        with torch.inference_mode():
            for _ in range(2): base(batch, noise=noise)
            torch.cuda.synchronize()
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
                base(batch, noise=noise); torch.cuda.synchronize()
        evs = [e for e in prof.key_averages() if e.self_device_time_total > 0]
        res["result"]["cuda_kernels_per_call"] = sum(e.count for e in evs)
        print("[cudagraph-denoise]", json.dumps(res["result"]))
    except Exception as e:
        import traceback; traceback.print_exc()
        res["error"] = f"{type(e).__name__}: {str(e)[:260]}"
    finally:
        uninstall()

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=2))
        print("wrote", args.out)


if __name__ == "__main__":
    main()
