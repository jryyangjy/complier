#!/usr/bin/env python
"""FlowSpec: validate + benchmark Static Cache + Pass A (KV Projection Hoisting).

ONE fixed input sample + consistent prefix -> the hoisted expert K/V always match,
so both speed and the numeric comparison (vs official eager) are valid.
Self-contained (only imports build_batch). Reference = official eager.
Configs (same sample): static_hoist_eager / static_hoist_inductor / static_hoist_cudagraph.
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path
import torch

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE)); sys.path.insert(0, str(_HERE.parent))
from run_smolvla import build_batch


def load(ckpt, device):
    from lerobot.policies.smolvla import SmolVLAPolicy
    return SmolVLAPolicy.from_pretrained(ckpt).to(device).eval()


def count_kernels(prof):
    return sum(e.count for e in prof.key_averages()
               if e.device_type == torch.autograd.DeviceType.CUDA or "cuda" in str(e.device_type).lower())


def time_inference(fn, warmup=1, iters=5):
    for _ in range(warmup): fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        s = time.perf_counter(); fn(); torch.cuda.synchronize(); ts.append((time.perf_counter()-s)*1e3)
    ts.sort()
    return {"p50": ts[len(ts)//2], "mean": sum(ts)/len(ts), "p95": ts[min(len(ts)-1, int(0.95*len(ts)))]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.environ.get("FLOWSPEC_CHECKPOINTS",
                    "/cluster/data/users/yjy/FlowSpec/checkpoints") + "/smolvla_base")
    ap.add_argument("--out", default=os.environ.get("FLOWSPEC_RESULTS",
                    "/cluster/data/users/yjy/FlowSpec/results") + "/kv_hoist/bench.json")
    ap.add_argument("--warmup", type=int, default=3); ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--static-graphs", action="store_true")
    args = ap.parse_args()
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    g = torch.Generator().manual_seed(0); device = "cuda"

    policy = load(args.ckpt, device); model = policy.model
    from ai_compiler.passes.static_cache import install_static_cache
    from ai_compiler.passes import kv_hoisting as P
    orig = model.denoise_step  # plain function

    batch, noise = build_batch(policy, device, g)

    # ---- official eager reference (all transforms OFF) -----------------------
    with torch.inference_mode():
        ref = policy.predict_action_chunk(batch, noise=noise).float().cpu()
    print(f"[ref] official eager {tuple(ref.shape)} finite={torch.isfinite(ref).all().item()}")

    # ---- static cache + capture THIS sample's prefix -------------------------
    _si, _u_sc = install_static_cache(policy.config.num_vlm_layers)
    cap = {}
    def hook(prefix_pad_masks, past_key_values, x_t, timestep):
        cap.setdefault("pkv", past_key_values)
        return orig(prefix_pad_masks, past_key_values, x_t, timestep)
    model.denoise_step = hook
    with torch.inference_mode():
        policy.predict_action_chunk(batch, noise=noise)
    model.denoise_step = orig
    pkv = cap["pkv"]; N = len(pkv.layers)
    prefix_k = {i: pkv.layers[i].keys.detach() for i in range(N)}
    prefix_v = {i: pkv.layers[i].values.detach() for i in range(N)}
    print(f"[prefix] {N} layers; L0 K={tuple(prefix_k[0].shape)} V={tuple(prefix_v[0].shape)}")

    # ---- Pass A: precompute + install (matches this sample's prefix) ---------
    with torch.inference_mode():
        ekey, evals = P.prepare_kv_hoisting(model, prefix_k, prefix_v)
    # promote inference tensors -> normal tensors (clone OUTSIDE inference mode) so
    # CUDA-graph's static-buffer copy_ (inplace) is allowed on them.
    def _n(t): return None if t is None else t.clone()
    ekey = tuple(_n(t) for t in ekey); evals = tuple(_n(t) for t in evals)
    uninstall_hoist = P.install_kv_hoisting(model, ekey, evals)
    _tensors = [t for t in list(ekey)+list(evals) if t is not None]
    extra_mb = sum(t.numel()*t.element_size() for t in _tensors)/1e6
    print(f"[hoist] {sum(1 for t in ekey if t is not None)} cross layers; extra cache {extra_mb:.1f} MB")

    res = {"n_cross_layers": sum(1 for t in ekey if t is not None), "extra_cache_mb": round(extra_mb, 2)}
    for name in ["static_hoist_eager", "static_hoist_inductor", "static_hoist_cudagraph"]:
        torch._dynamo.reset()
        model.denoise_step = orig
        if "inductor" in name:
            model.denoise_step = torch.compile(orig, mode="max-autotune-no-cudagraphs")
        elif "cudagraph" in name:
            model.denoise_step = torch.compile(orig, mode="reduce-overhead")
        for _ in range(args.warmup):
            with torch.inference_mode(): policy.predict_action_chunk(batch, noise=noise)
        torch.cuda.synchronize()
        times, cnts = [], []
        for _ in range(args.iters):
            times.append(time_inference(lambda: policy.predict_action_chunk(batch, noise=noise),
                                        warmup=0, iters=1)["p50"])
            if args.static_graphs:
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
                    with torch.inference_mode(): policy.predict_action_chunk(batch, noise=noise)
                cnts.append(count_kernels(prof))
        with torch.inference_mode():
            out = policy.predict_action_chunk(batch, noise=noise).float().cpu()
        diff = (out - ref).abs().max().item()
        res[name] = {"p50_ms": round(sum(times)/len(times), 3),
                     "vs_eager": round(151.284/(sum(times)/len(times)), 3),
                     "max_abs_diff": diff, "finite": bool(torch.isfinite(out).all().item()),
                     "kernels": int(sum(cnts)/len(cnts)) if cnts else None}
        print(f"[{name}] p50={res[name]['p50_ms']} ms diff={diff} kernels={res[name]['kernels']}")
        torch._dynamo.reset()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
