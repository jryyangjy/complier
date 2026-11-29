#!/usr/bin/env python
"""Reproducible SmolVLA inference + baseline harness (Phase 4).

Runs the *official* LeRobot SmolVLA inference path with a fixed, legal input and
fixed initial noise, under torch.inference_mode(), and reports deterministic
steady-state latency. Baselines:
  eager | compile-max-autotune | inductor-default | inductor-reduce-overhead
No change to the model's computation is made here.

Usage (inside the flowspec env, on a GPU node):
  python benchmarks/run_smolvla.py --mode eager --iters 50 --warmup 10
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path

import torch


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=os.environ.get("FLOWSPEC_CHECKPOINTS", "/cluster/data/users/yjy/FlowSpec/checkpoints") + "/smolvla_base")
    p.add_argument("--mode", default="eager",
                   choices=["eager", "compile", "inductor", "reduce-overhead"])
    p.add_argument("--iters", type=int, default=50)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None, help="write JSON results here")
    return p.parse_args()


def build_batch(policy, device, generator):
    """Build one fixed, legal input batch from the checkpoint's feature specs."""
    from lerobot.utils.constants import (
        OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS, OBS_STATE,
    )
    cfg = policy.config
    B = 1
    batch = {}

    # Images: one tensor per camera feature, shape [B, 1, 3, H, W] in [0,1].
    for key, feat in (cfg.image_features or {}).items():
        _, H, W = feat.shape  # (C, H, W)
        img = torch.rand(B, 1, 3, H, W, generator=generator, device="cpu")
        batch[key] = img.to(device=device)

    # Language: fixed tokens, padded to tokenizer_max_length with a real mask.
    # Token ids MUST be < the VLM embedding size, else the embedding gather is OOB.
    # Read the real vocab from the model (robust); fallback confirmed 49280.
    max_len = int(getattr(cfg, "tokenizer_max_length", 48))
    try:
        vocab = int(policy.model.vlm_with_expert.vlm.model.get_input_embeddings().num_embeddings)
    except Exception:
        vocab = 49280  # SmolVLM2-500M text_config.vocab_size (confirmed)
    n_real = 8
    tokens = torch.zeros(B, max_len, dtype=torch.long)
    # The language attention mask MUST be bool: SmolVLA cats it with the bool
    # image/state masks, and a Long mask makes make_att_2d_masks return Long,
    # which breaks torch.where() in eager_attention_forward.
    mask = torch.zeros(B, max_len, dtype=torch.bool)
    toks = torch.randint(0, vocab, (B, n_real), generator=generator)
    tokens[:, :n_real] = toks
    mask[:, :n_real] = True
    batch[OBS_LANGUAGE_TOKENS] = tokens.to(device)
    batch[OBS_LANGUAGE_ATTENTION_MASK] = mask.to(device)

    # State: from config state feature dim (padded to max_state_dim internally).
    state_feat = cfg.input_features.get(OBS_STATE)
    sd = int(state_feat.shape[0]) if state_feat is not None else int(cfg.max_state_dim)
    batch["observation.state"] = torch.rand(B, 1, sd, generator=generator, device="cpu").to(device)

    # Fixed initial noise for the denoising loop.
    noise = torch.randn(B, int(cfg.chunk_size), int(cfg.max_action_dim),
                        generator=generator, device="cpu").to(device=device, dtype=torch.float32)
    return batch, noise


@torch.inference_mode()
def time_inference(policy, batch, noise, args, device):
    cfg = policy.config
    policy.eval()

    call = policy.predict_action_chunk
    if args.mode != "eager":
        mode = {"compile": cfg.compile_mode, "inductor": "default",
                "reduce-overhead": "reduce-overhead"}[args.mode]
        call = torch.compile(policy.predict_action_chunk, mode=mode)

    # warmup (also absorbs cold-start compile)
    t0 = time.perf_counter()
    out = None
    for _ in range(args.warmup):
        out = call(batch, noise=noise)
    torch.cuda.synchronize()
    compile_or_first_ms = (time.perf_counter() - t0) * 1e3 / max(1, args.warmup)

    # timed runs with CUDA events
    times_ms = []
    for _ in range(args.iters):
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record()
        out = call(batch, noise=noise)
        e.record()
        torch.cuda.synchronize()
        times_ms.append(s.elapsed_time(e))

    out = out.cpu()
    finite = bool(torch.isfinite(out).all().item())
    import statistics
    xs = sorted(times_ms)
    n = len(xs)
    p = lambda q: xs[min(n - 1, int(q * n))]
    res = {
        "mode": args.mode,
        "iters": args.iters, "warmup": args.warmup, "seed": args.seed,
        "out_shape": list(out.shape), "finite": finite,
        "first_pass_ms": round(compile_or_first_ms, 3),
        "latency_ms": {
            "mean": round(statistics.mean(xs), 3),
            "p50": round(p(0.50), 3), "p95": round(p(0.95), 3),
            "min": round(xs[0], 3), "max": round(xs[-1], 3),
            "std": round(statistics.pstdev(xs), 3),
        },
        "peak_alloc_mb": round(torch.cuda.memory_allocated() / 1e6, 1),
        "peak_reserved_mb": round(torch.cuda.memory_reserved() / 1e6, 1),
    }
    return out, res


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    g = torch.Generator().manual_seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    assert torch.cuda.is_available(), "run on a GPU node"
    print("device:", torch.cuda.get_device_name(0),
          "cap", torch.cuda.get_device_capability(0))

    from lerobot.policies.smolvla import SmolVLAPolicy
    print("loading", args.ckpt)
    t0 = time.perf_counter()
    policy = SmolVLAPolicy.from_pretrained(args.ckpt).to(device)
    print(f"load {time.perf_counter()-t0:.1f}s; "
          f"num_steps={policy.config.num_steps} chunk={policy.config.chunk_size} "
          f"vlm_layers={policy.config.num_vlm_layers}")

    batch, noise = build_batch(policy, device, g)
    out, res = time_inference(policy, batch, noise, args, device)
    print(json.dumps(res, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=2))
        print("wrote", args.out)
    if not res["finite"]:
        print("WARNING: non-finite output", file=sys.stderr)


if __name__ == "__main__":
    main()
