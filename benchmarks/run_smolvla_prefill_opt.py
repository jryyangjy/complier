#!/usr/bin/env python
"""FlowSpec: prefill optimization. The prefill (embed_prefix + prefill VLM forward)
is 61% of the Static+CUDA-Graph time and runs eager. Compile it (inductor, default
mode) while keeping denoise_step on reduce-overhead; measure + validate vs official.

Configs: base (denoise RO only) / +embed / +embed+pfwd. Reference = official eager.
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
                    "/cluster/data/users/yjy/FlowSpec/results") + "/prefill_opt.json")
    ap.add_argument("--warmup", type=int, default=4); ap.add_argument("--iters", type=int, default=8)
    args = ap.parse_args()
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    g = torch.Generator().manual_seed(0); device = "cuda"

    from ai_compiler.passes.static_cache import install_static_cache
    policy = load(args.ckpt, device); model = policy.model
    _si, _u = install_static_cache(policy.config.num_vlm_layers)
    orig_denoise = model.denoise_step
    orig_embed = model.embed_prefix
    orig_vlmf = model.vlm_with_expert.forward

    batch, noise = build_batch(policy, device, g)
    # official eager reference (all transforms off)
    _u()  # remove static cache -> official DynamicCache for the reference
    with torch.no_grad():
        ref = policy.predict_action_chunk(batch, noise=noise).float().cpu()
    _si, _u = install_static_cache(policy.config.num_vlm_layers)  # reinstall static cache
    print(f"[ref] official eager {tuple(ref.shape)} finite={torch.isfinite(ref).all().item()}")

    # compiled variants (built once)
    c_embed = torch.compile(orig_embed, mode="default")
    c_vlmf = torch.compile(orig_vlmf, mode="default")

    def set_prefill(use_embed, use_pfwd):
        model.embed_prefix = c_embed if use_embed else orig_embed
        if use_pfwd:
            def vhook(*a, **k):
                if k.get("past_key_values") is None:
                    return c_vlmf(*a, **k)
                return orig_vlmf(*a, **k)
            model.vlm_with_expert.forward = vhook
        else:
            model.vlm_with_expert.forward = orig_vlmf

    res = {}
    for name, (ue, up) in {"base": (False, False), "plus_embed": (True, False),
                           "plus_embed_plus_pfwd": (True, True)}.items():
        torch._dynamo.reset()
        model.denoise_step = torch.compile(orig_denoise, mode="reduce-overhead")
        set_prefill(ue, up)
        for _ in range(args.warmup):
            with torch.no_grad(): policy.predict_action_chunk(batch, noise=noise)
        torch.cuda.synchronize()
        times = [time_inference(lambda: policy.predict_action_chunk(batch, noise=noise),
                                warmup=0, iters=1)["p50"] for _ in range(args.iters)]
        with torch.no_grad():
            out = policy.predict_action_chunk(batch, noise=noise).float().cpu()
        diff = (out - ref).abs().max().item()
        p50 = sum(times)/len(times)
        res[name] = {"p50_ms": round(p50, 3), "max_abs_diff": diff,
                     "finite": bool(torch.isfinite(out).all().item())}
        print(f"[{name}] p50={p50:.3f} ms diff={diff}")
        torch._dynamo.reset()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
