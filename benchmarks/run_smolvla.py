#!/usr/bin/env python
"""Matched B0-B4 generic compiler baselines for the current SmolVLA checkpoint.

Each mode is intended to run in a fresh process with the same seed, batch,
checkpoint, input tensors, and initial action noise:
  eager
  compile                 official LeRobot configured torch.compile entrypoint
  inductor                torch.compile(mode="default")
  reduce-overhead         torch.compile(mode="reduce-overhead")
  stepwise                compile one denoise_step and loop it
  stepwise-reduce-overhead compile one denoise_step with CUDA-graph mode

No policy weights, action tokens, or solver steps are changed. Full action-chunk
numerical error is checked against eager before reporting latency.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "third_party" / "lerobot" / "src"))


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--ckpt",
        default=os.environ.get("FLOWSPEC_CHECKPOINTS", "/cluster/data/users/yjy/FlowSpec/checkpoints") + "/smolvla_base",
    )
    p.add_argument(
        "--mode",
        default="eager",
        choices=[
            "eager", "compile", "inductor", "reduce-overhead",
            "stepwise", "stepwise-reduce-overhead",
            "stepwise-max-autotune",
        ],
    )
    p.add_argument("--batch", type=int, choices=[1, 2], default=1)
    p.add_argument("--iters", type=int, default=200)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--language-length", type=int, default=48)
    p.add_argument("--real-language-tokens", type=int, default=8)
    p.add_argument("--out", default=None)
    return p.parse_args()


def build_batch(policy, device, generator, B=1, language_length=None, real_language_tokens=8):
    """Build one fixed legal batch; allow a matched synthetic prompt length."""
    from lerobot.utils.constants import (
        OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS, OBS_STATE,
    )
    cfg = policy.config
    batch = {}

    # Images: one tensor per camera feature, shape [B, 1, 3, H, W] in [0,1].
    for key, feat in (cfg.image_features or {}).items():
        _, H, W = feat.shape  # (C, H, W)
        img = torch.rand(B, 1, 3, H, W, generator=generator, device="cpu")
        batch[key] = img.to(device=device)

    # Language: fixed tokens, padded to tokenizer_max_length with a real mask.
    # Token ids MUST be < the VLM embedding size, else the embedding gather is OOB.
    # Read the real vocab from the model (robust); fallback confirmed 49280.
    max_len = int(
        language_length
        if language_length is not None
        else getattr(cfg, "tokenizer_max_length", 48)
    )
    if max_len < 1 or real_language_tokens < 1 or real_language_tokens > max_len:
        raise ValueError("language lengths must satisfy 1 <= real_language_tokens <= language_length")
    try:
        vocab = int(policy.model.vlm_with_expert.vlm.model.get_input_embeddings().num_embeddings)
    except Exception:
        vocab = 49280  # SmolVLM2-500M text_config.vocab_size (confirmed)
    n_real = int(real_language_tokens)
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



def _graph_break_count():
    try:
        from torch._dynamo.utils import counters
        return int(sum(counters.get("graph_break", {}).values()))
    except Exception:
        return None


def _reset_request(policy):
    reset = getattr(policy, "reset", None)
    if reset is not None:
        reset()


@torch.inference_mode()
def time_inference(policy, batch, noise, args, device):
    policy.eval()
    _reset_request(policy)
    reference = policy.predict_action_chunk(batch, noise=noise).detach()
    torch.cuda.synchronize()
    if not bool(torch.isfinite(reference).all()):
        raise RuntimeError("eager reference produced non-finite actions")

    call = policy.predict_action_chunk
    restore_denoise = None
    compile_target = "none"
    mode = args.mode
    if mode != "eager":
        torch._dynamo.reset()
        if mode == "compile":
            compile_mode = policy.config.compile_mode
            call = torch.compile(policy.predict_action_chunk, mode=compile_mode)
            compile_target = f"full_policy:{compile_mode}"
        elif mode == "inductor":
            call = torch.compile(policy.predict_action_chunk, mode="default")
            compile_target = "full_policy:default"
        elif mode == "reduce-overhead":
            call = torch.compile(policy.predict_action_chunk, mode="reduce-overhead")
            compile_target = "full_policy:reduce-overhead"
        elif mode in ("stepwise", "stepwise-reduce-overhead", "stepwise-max-autotune"):
            original = policy.model.denoise_step
            compile_mode = {
                "stepwise": "default",
                "stepwise-reduce-overhead": "reduce-overhead",
                "stepwise-max-autotune": "max-autotune",
            }[mode]
            policy.model.denoise_step = torch.compile(original, mode=compile_mode)
            restore_denoise = original
            compile_target = f"single_denoise_step:{compile_mode}"
            call = policy.predict_action_chunk

    times_ms = []
    wall_times_ms = []
    first_call_ms = None
    warm_start = time.perf_counter()
    graph_breaks_before = _graph_break_count()
    peak_alloc = 0
    peak_reserved = 0
    try:
        for i in range(args.warmup):
            _reset_request(policy)
            torch.cuda.synchronize()
            start = time.perf_counter()
            out = call(batch, noise=noise)
            torch.cuda.synchronize()
            elapsed = (time.perf_counter() - start) * 1e3
            if i == 0:
                first_call_ms = elapsed
            if not bool(torch.isfinite(out).all()):
                raise RuntimeError(f"warmup {i} produced non-finite actions")
        warmup_wall_ms = (time.perf_counter() - warm_start) * 1e3

        torch.cuda.reset_peak_memory_stats()
        for _ in range(args.iters):
            _reset_request(policy)
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            wall_start = time.perf_counter()
            start_event.record()
            out = call(batch, noise=noise)
            end_event.record()
            torch.cuda.synchronize()
            wall_times_ms.append((time.perf_counter() - wall_start) * 1e3)
            times_ms.append(float(start_event.elapsed_time(end_event)))
        peak_alloc = int(torch.cuda.max_memory_allocated())
        peak_reserved = int(torch.cuda.max_memory_reserved())
        graph_breaks_after = _graph_break_count()

        out_cpu = out.detach().cpu()
        ref_cpu = reference.detach().cpu()
        if out_cpu.shape != ref_cpu.shape:
            raise RuntimeError(
                f"output shape changed: {tuple(ref_cpu.shape)} -> {tuple(out_cpu.shape)}"
            )
        max_abs = float((out_cpu.float() - ref_cpu.float()).abs().max())
        xs = sorted(times_ms)
        n = len(xs)
        percentile = lambda q: xs[min(n - 1, int(q * n))]
        result = {
            "status": "COMPLETED",
            "baseline": args.mode,
            "compile_target": compile_target,
            "batch": args.batch,
            "iters": args.iters,
            "warmup": args.warmup,
            "seed": args.seed,
            "language_length": args.language_length,
            "real_language_tokens": args.real_language_tokens,
            "checkpoint": str(args.ckpt),
            "device": torch.cuda.get_device_name(0),
            "device_capability": list(torch.cuda.get_device_capability(0)),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "steps": int(policy.config.num_steps),
            "chunk_size": int(policy.config.chunk_size),
            "max_action_dim": int(policy.config.max_action_dim),
            "image_shapes": {
                k: list(v.shape) for k, v in batch.items()
                if torch.is_tensor(v) and v.ndim == 4
            },
            "language_active_tokens_per_sample": (
                next((v.sum(dim=-1).detach().cpu().tolist()
                      for k, v in batch.items()
                      if torch.is_tensor(v) and "attention_mask" in k), None)
            ),
            "state_shapes": {
                k: list(v.shape) for k, v in batch.items()
                if torch.is_tensor(v) and "state" in k
            },
            "output_shape": list(out_cpu.shape),
            "finite": bool(torch.isfinite(out_cpu).all()),
            "max_abs_diff_vs_eager": max_abs,
            "bit_exact_vs_eager": bool(torch.equal(out_cpu, ref_cpu)),
            "correctness_gate_pass": max_abs <= 0.03,
            "first_call_ms_including_compile": round(first_call_ms or 0.0, 4),
            "warmup_wall_ms": round(warmup_wall_ms, 4),
            "graph_breaks": (
                max(0, graph_breaks_after - graph_breaks_before)
                if graph_breaks_before is not None and graph_breaks_after is not None
                else None
            ),
            "latency_ms": {
                "mean": round(statistics.mean(xs), 4),
                "p50": round(statistics.median(xs), 4),
                "p95": round(percentile(0.95), 4),
                "min": round(xs[0], 4),
                "max": round(xs[-1], 4),
                "std": round(statistics.pstdev(xs), 4),
            },
            "host_wall_latency_ms": {
                "mean": round(statistics.mean(wall_times_ms), 4),
                "p50": round(statistics.median(wall_times_ms), 4),
                "p95": round(sorted(wall_times_ms)[min(len(wall_times_ms)-1, int(0.95*len(wall_times_ms)))], 4),
            },
            "peak_alloc_bytes": peak_alloc,
            "peak_reserved_bytes": peak_reserved,
            "timing_boundary": "policy.predict_action_chunk: prepared RGB/state/language tensors to full action chunk",
        }
        return out, result
    finally:
        if restore_denoise is not None:
            policy.model.denoise_step = restore_denoise
        _reset_request(policy)


def main():
    args = parse_args()
    assert torch.cuda.is_available(), "run this baseline on a GPU node"
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    generator = torch.Generator().manual_seed(args.seed)
    from lerobot.policies.smolvla import SmolVLAPolicy

    print("hostname:", os.uname().nodename, flush=True)
    print(
        "device:", torch.cuda.get_device_name(0),
        "capability:", torch.cuda.get_device_capability(0),
        flush=True,
    )
    print("loading:", args.ckpt, flush=True)
    load_start = time.perf_counter()
    policy = SmolVLAPolicy.from_pretrained(args.ckpt).to("cuda")
    policy.config.device = "cuda"
    print(
        f"load_s={time.perf_counter()-load_start:.3f} "
        f"steps={policy.config.num_steps} chunk={policy.config.chunk_size} "
        f"action_dim={policy.config.max_action_dim}",
        flush=True,
    )
    batch, noise = build_batch(
        policy, "cuda", generator, B=args.batch,
        language_length=args.language_length,
        real_language_tokens=args.real_language_tokens,
    )
    try:
        _, result = time_inference(policy, batch, noise, args, "cuda")
    except Exception as exc:
        result = {
            "status": "ERROR",
            "baseline": args.mode,
            "batch": args.batch,
            "seed": args.seed,
            "checkpoint": str(args.ckpt),
            "device": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "error": f"{type(exc).__name__}: {str(exc)[:1000]}",
        }
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=2, ensure_ascii=False))
        print("wrote:", path, flush=True)
    if result.get("status") != "COMPLETED" or not result.get("correctness_gate_pass", False):
        sys.exit(2)


if __name__ == "__main__":
    main()
