#!/usr/bin/env python
"""Static Cache (IR Functionalization) harness.

Validates the static-cache denoising path is numerically identical to official
eager, then benchmarks:
  static-eager | static-inductor | static-cudagraph(reduce-overhead) | static-maxautotune
and confirms CUDA-graph capture actually happens (kernel-launch count via profiler).

Usage (GPU node, flowspec env):
  python benchmarks/run_smolvla_static.py --iters 30 --warmup 5
  python benchmarks/run_smolvla_static.py --validate-only
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path
import torch
_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)                                  # benchmarks/
sys.path.insert(0, os.path.dirname(_here))                 # project root (ai_compiler/)
from run_smolvla import build_batch
from ai_compiler.passes.static_cache import install_static_cache


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=os.environ.get("FLOWSPEC_CHECKPOINTS",
                  "/cluster/data/users/yjy/FlowSpec/checkpoints") + "/smolvla_base")
    p.add_argument("--iters", type=int, default=30)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None)
    p.add_argument("--validate-only", action="store_true")
    return p.parse_args()


def time_mode(call, batch, noise, args):
    with torch.inference_mode():
        t0 = time.perf_counter()
        out = None
        for _ in range(args.warmup):
            out = call(batch, noise=noise)
        torch.cuda.synchronize()
        first_ms = (time.perf_counter() - t0) * 1e3 / max(1, args.warmup)
        xs = []
        for _ in range(args.iters):
            s, e = torch.cuda.Event(True), torch.cuda.Event(True)
            s.record(); out = call(batch, noise=noise); e.record()
            torch.cuda.synchronize(); xs.append(s.elapsed_time(e))
    import statistics
    xs.sort(); n = len(xs)
    q = lambda f: xs[min(n - 1, int(f * n))]
    return out, {"first_pass_ms": round(first_ms, 2),
                 "p50": round(q(0.5), 3), "mean": round(statistics.mean(xs), 3),
                 "p95": round(q(0.95), 3), "std": round(statistics.pstdev(xs), 3)}


def kernel_count(call, batch, noise):
    """Count CUDA kernels over one call (to detect CUDA-graph replay)."""
    with torch.inference_mode():
        for _ in range(2):
            call(batch, noise=noise)
        torch.cuda.synchronize()
        with torch.profiler.profile(activities=[
                torch.profiler.ProfilerActivity.CUDA]) as prof:
            call(batch, noise=noise)
            torch.cuda.synchronize()
    evs = [e for e in prof.key_averages() if e.self_device_time_total > 0]
    return sum(e.count for e in evs)


def main():
    args = parse_args()
    torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    g = torch.Generator().manual_seed(args.seed)
    device = "cuda"
    assert torch.cuda.is_available(), "GPU node required"
    print("device:", torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))

    from lerobot.policies.smolvla import SmolVLAPolicy
    policy = SmolVLAPolicy.from_pretrained(args.ckpt).to(device).eval()
    nlayers = policy.config.num_vlm_layers
    batch, noise = build_batch(policy, device, g)

    # ---- official eager reference (unpatched) ----
    with torch.inference_mode():
        ref = policy.predict_action_chunk(batch, noise=noise).cpu()

    # ---- install static cache, validate ----
    _inst, uninstall = install_static_cache(nlayers)
    results = {"num_layers": nlayers, "modes": {}}
    try:
        with torch.inference_mode():
            out_st = policy.predict_action_chunk(batch, noise=noise)
        d = (out_st.cpu() - ref).abs()
        results["validation"] = {"max_abs_diff": d.max().item(),
                                 "mean_abs_diff": d.mean().item(),
                                 "allclose_1e-5": bool(torch.allclose(out_st.cpu(), ref, atol=1e-5)),
                                 "ref_finite": bool(torch.isfinite(ref).all().item()),
                                 "out_shape": list(ref.shape)}
        print("[validation]", results["validation"])
        if args.validate_only:
            if args.out:
                Path(args.out).parent.mkdir(parents=True, exist_ok=True)
                Path(args.out).write_text(json.dumps(results, indent=2))
                print("wrote", args.out)
            return

        # ---- benchmark modes ----
        base = policy.predict_action_chunk
        modes = {
            "static-eager": base,
            "static-inductor": torch.compile(base, mode="default"),
            "static-cudagraph": torch.compile(base, mode="reduce-overhead"),
            "static-maxautotune": torch.compile(base, mode="max-autotune-no-cudagraphs"),
        }
        for name, call in modes.items():
            try:
                out, res = time_mode(call, batch, noise, args)
                res["finite"] = bool(torch.isfinite(out.cpu()).all().item())
                res["diff_vs_eager"] = (out.cpu() - ref).abs().max().item()
                res["peak_alloc_mb"] = round(torch.cuda.memory_allocated() / 1e6, 1)
                if name in ("static-cudagraph", "static-inductor", "static-maxautotune"):
                    try:
                        res["cuda_kernels_per_call"] = kernel_count(call, batch, noise)
                    except Exception as e:
                        res["cuda_kernels_per_call"] = f"err:{type(e).__name__}"
                results["modes"][name] = res
                print(f"[{name}]", json.dumps(res))
            except Exception as e:
                results["modes"][name] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
                print(f"[{name}] FAILED {type(e).__name__}: {str(e)[:200]}", file=sys.stderr)
    finally:
        uninstall()

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, indent=2))
        print("wrote", args.out)


if __name__ == "__main__":
    main()
