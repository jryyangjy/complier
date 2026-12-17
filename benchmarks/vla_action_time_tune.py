#!/usr/bin/env python
"""Tune the shared-timestep action-time kernel using the real SmolVLA checkpoint."""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F
from safetensors import safe_open

from ai_compiler.vla_triton import action_time_fused_from_weights


def bench(fn, inner=16, reps=7):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(inner):
            fn()
    for _ in range(3):
        graph.replay()
    torch.cuda.synchronize()
    values = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(reps):
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        values.append(start.elapsed_time(end) / inner)
    return statistics.median(values)


def _load_action_time_weights(ckpt: Path, device: torch.device):
    tensor_path = ckpt / "model.safetensors"
    required = (
        "model.action_in_proj.weight",
        "model.action_in_proj.bias",
        "model.action_time_mlp_in.weight",
        "model.action_time_mlp_in.bias",
    )
    with safe_open(str(tensor_path), framework="pt", device="cpu") as handle:
        missing = [key for key in required if key not in handle.keys()]
        if missing:
            raise KeyError(f"{tensor_path} missing required action-time tensors: {missing}")
        action_w, action_b, time_w, time_b = (
            handle.get_tensor(key).to(device=device) for key in required
        )
    if tuple(action_w.shape) != (720, 32):
        raise ValueError(f"unexpected action_in_proj weight shape: {tuple(action_w.shape)}")
    if tuple(time_w.shape) != (720, 1440):
        raise ValueError(f"unexpected action_time_mlp_in weight shape: {tuple(time_w.shape)}")
    if not (action_w.dtype == action_b.dtype == time_w.dtype == time_b.dtype):
        raise ValueError("action-time checkpoint tensors must share one dtype")
    return action_w, action_b, time_w, time_b


def _sinusoidal_time(batch, hidden, min_period, max_period, device, dtype):
    # SmolVLA's time embedding is sinusoidal over logarithmically spaced periods.
    # Match LeRobot's create_sinusoidal_pos_embedding (float64 frequencies).
    positions = torch.full((batch,), 0.5, device=device, dtype=torch.float64)
    half = hidden // 2
    fraction = torch.linspace(0.0, 1.0, half, device=device, dtype=torch.float64)
    periods = float(min_period) * (
        float(max_period) / float(min_period)
    ) ** fraction
    scaling = (1.0 / periods) * (2.0 * math.pi)
    phase = positions[:, None] * scaling[None, :]
    embedding = torch.cat((torch.sin(phase), torch.cos(phase)), dim=-1)
    if embedding.shape[-1] < hidden:
        embedding = F.pad(embedding, (0, hidden - embedding.shape[-1]))
    return embedding.to(dtype=dtype)


def run(batch: int, out_path: str | Path, ckpt: str | Path):
    torch.manual_seed(20261217 + batch)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda")
    checkpoint = Path(ckpt)
    action_w, action_b, weight, bias = _load_action_time_weights(checkpoint, device)
    B, C, H = int(batch), 50, int(weight.shape[0])
    noise = torch.randn(B, C, action_w.shape[1], device=device, dtype=action_w.dtype)
    # Use the checkpoint's real action input projection, not synthetic random
    # action-time weights. The input distribution matches action_in_proj(noise).
    action = F.linear(noise, action_w, action_b)
    config = json.loads((checkpoint / "config.json").read_text())
    time = _sinusoidal_time(
        B, H, config.get("min_period", 0.004), config.get("max_period", 4.0),
        device, weight.dtype,
    )
    expanded = time[:, None, :].expand(B, C, H)

    def reference():
        return F.silu(F.linear(torch.cat((action, expanded), dim=-1), weight, bias))

    reference_out = reference()
    baseline_ms = bench(reference)
    # Coarse 24-point search: enough to expose the M/N/K and warp tradeoffs
    # while fitting a short Slurm backfill window on the shared 5090 node.
    configs = [
        (bm, bn, bk, warps, 3)
        for bm in (16, 32, 64)
        for bn in (64, 128)
        for bk in (32, 64)
        for warps in (4, 8)
    ]
    rows, rejected = [], []
    for index, cfg in enumerate(configs, 1):
        bm, bn, bk, warps, stages = cfg

        def candidate():
            return action_time_fused_from_weights(
                action, time, weight, bias,
                block_m=bm, block_n=bn, block_k=bk,
                num_warps=warps, num_stages=stages,
            )

        try:
            output = candidate()
            torch.cuda.synchronize()
            difference = (output.float() - reference_out.float()).abs()
            max_diff = float(difference.max())
            mean_diff = float(difference.mean())
            if (not torch.isfinite(output).all()
                    or max_diff > 0.03 or mean_diff > 0.003):
                rejected.append({
                    "config": list(cfg), "rejected": "numeric",
                    "max_abs_diff": max_diff, "mean_abs_diff": mean_diff,
                })
                continue
            latency = bench(candidate)
            rows.append({
                "config": list(cfg), "ms": round(latency, 6),
                "speedup_vs_cat_linear_silu": round(baseline_ms / latency, 4),
                "max_abs_diff": max_diff, "mean_abs_diff": mean_diff,
            })
        except Exception as exc:
            rejected.append({
                "config": list(cfg),
                "error": f"{type(exc).__name__}: {str(exc)[:200]}",
            })
        if index % 12 == 0:
            print(f"batch={B} dtype={weight.dtype} tested={index}/{len(configs)}",
                  flush=True)

    rows.sort(key=lambda item: item["ms"])
    report = {
        "batch": B,
        "action_chunk": C,
        "hidden": H,
        "dtype": str(weight.dtype),
        "checkpoint": str(checkpoint),
        "weight_source": "model.safetensors:model.action_time_mlp_in",
        "activation_source": "model.action_in_proj(noise) + SmolVLA sinusoidal timestep",
        "device": torch.cuda.get_device_name(0),
        "reference_ms": round(baseline_ms, 6),
        "best": rows[0] if rows else None,
        "top10": rows[:10],
        "tested": len(configs),
        "rejected_count": len(rejected),
        "rejected_examples": rejected[:12],
    }
    Path(out_path).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, choices=[1, 2], required=True)
    parser.add_argument("--ckpt", default=None)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    data_root = Path(os.environ.get("FLOWSPEC_DATA", "/cluster/data/users/yjy/FlowSpec"))
    ckpt = Path(args.ckpt) if args.ckpt else data_root / "checkpoints" / "smolvla_base"
    output = args.out or ROOT / "results" / f"vla_action_time_tune_B{args.batch}.json"
    run(args.batch, output, ckpt)
