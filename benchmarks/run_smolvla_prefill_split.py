#!/usr/bin/env python
"""FlowSpec: measure the prefill vs denoise split in the Static+CUDA-Graph config.

The 38.91ms config compiles ONLY denoise_step (reduce-overhead); the prefill
(embed_prefix + vlm_with_expert.forward with past_key_values=None) runs EAGER, so it
is hookable with CUDA events. We report: full / embed_prefix / prefill_vlm_forward /
denoise_region (= full - embed - prefill), to size the prefill optimization lever.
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
                    "/cluster/data/users/yjy/FlowSpec/results") + "/prefill_split.json")
    ap.add_argument("--warmup", type=int, default=3); ap.add_argument("--iters", type=int, default=10)
    args = ap.parse_args()
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    g = torch.Generator().manual_seed(0); device = "cuda"

    from ai_compiler.passes.static_cache import install_static_cache
    policy = load(args.ckpt, device); model = policy.model
    _si, _u = install_static_cache(policy.config.num_vlm_layers)
    orig = model.denoise_step
    # compile ONLY denoise_step (the 38.91ms config)
    model.denoise_step = torch.compile(orig, mode="reduce-overhead")

    # hooks (CUDA events) around the EAGER prefill region
    ev = {}
    embed_times, pfwd_times = [], []
    oe = model.embed_prefix
    def ehook(*a, **k):
        s = torch.cuda.Event(True); e = torch.cuda.Event(True); s.record()
        out = oe(*a, **k); e.record(); embed_times.append((s, e)); return out
    model.embed_prefix = ehook
    vlmf = model.vlm_with_expert.forward
    def vhook(*a, **k):
        if k.get("past_key_values") is None:   # prefill call
            s = torch.cuda.Event(True); e = torch.cuda.Event(True); s.record()
            out = vlmf(*a, **k); e.record(); pfwd_times.append((s, e))
            return out
        return vlmf(*a, **k)
    model.vlm_with_expert.forward = vhook

    batch, noise = build_batch(policy, device, g)
    # warm (compile + capture)
    for _ in range(args.warmup):
        with torch.no_grad(): policy.predict_action_chunk(batch, noise=noise)
    torch.cuda.synchronize()
    embed_times.clear(); pfwd_times.clear()

    full_times = []
    for _ in range(args.iters):
        s = torch.cuda.Event(True); e = torch.cuda.Event(True)
        s.record()
        with torch.no_grad(): policy.predict_action_chunk(batch, noise=noise)
        e.record(); torch.cuda.synchronize(); full_times.append(s.elapsed_time(e))
    embed_ms = [s.elapsed_time(e) for s, e in embed_times]
    pfwd_ms = [s.elapsed_time(e) for s, e in pfwd_times]

    full = sum(full_times)/len(full_times)
    emb = sum(embed_ms)/len(embed_ms) if embed_ms else 0.0
    pfw = sum(pfwd_ms)/len(pfwd_ms) if pfwd_ms else 0.0
    prefill = emb + pfw
    denoise = full - prefill
    res = {"iters": args.iters, "n_prefill_fwd": len(pfwd_ms), "n_embed": len(embed_ms),
           "full_ms": round(full, 3),
           "embed_prefix_ms": round(emb, 3), "prefill_vlm_forward_ms": round(pfw, 3),
           "prefill_total_ms": round(prefill, 3), "denoise_region_ms": round(denoise, 3),
           "prefill_frac": round(prefill/full, 3), "denoise_frac": round(denoise/full, 3)}
    for k, v in res.items(): print(f"  {k}: {v}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
