#!/usr/bin/env python3
"""One-candidate GPU worker for the VLA agentic compiler.

Each candidate gets a fresh Python/CUDA process. This prevents CUDA-graph,
Inductor and model monkeypatch state from leaking across candidate rollbacks.
The worker uses the same checkpoint, fixed seed, synthetic input recipe and
numerical gate as the parent agent.
"""
from __future__ import annotations

import argparse
import json
import math
import socket
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks"))

import torch
from ai_compiler.plan import CompilePlan
from p2_multilevel import CKPT, measure
from run_smolvla import build_batch
from vla_sota_matched import make_synthetic_cpu, make_inputs, make_input_refresher


def _json_safe(value, seen=None):
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if seen is None:
        seen = set()
    oid = id(value)
    if oid in seen:
        return "<recursive>"
    if isinstance(value, dict):
        seen.add(oid)
        out = {str(k): _json_safe(v, seen) for k, v in value.items()}
        seen.remove(oid)
        return out
    if isinstance(value, (list, tuple)):
        seen.add(oid)
        out = [_json_safe(v, seen) for v in value]
        seen.remove(oid)
        return out
    if hasattr(value, "to_dict") and callable(value.to_dict):
        try:
            return _json_safe(value.to_dict(), seen)
        except Exception:
            pass
    return str(value)


def _atomic_write(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(
        _json_safe(payload), indent=2, ensure_ascii=False, allow_nan=False))
    tmp.replace(path)


def aggregate_measurements(rows: list[dict], requested_reps: int) -> dict:
    """Aggregate only complete repetitions; partial workers are never accepted."""
    valid = [row for row in rows if "p50" in row and "max_abs_diff" in row]
    if len(valid) != int(requested_reps):
        errors = [row.get("error", "missing metrics") for row in rows
                  if "p50" not in row]
        raise RuntimeError(
            f"candidate worker completed {len(valid)}/{requested_reps} reps: {errors}")
    worst = max(valid, key=lambda row: float(row.get("max_abs_diff") or 0.0))
    wall_p50_values = [
        float(row["wall_p50_ms"]) for row in valid
        if row.get("wall_p50_ms") is not None
    ]
    return {
        "p50": round(statistics.median(float(row["p50"]) for row in valid), 3),
        "p95": round(statistics.median(float(row["p95"]) for row in valid), 3),
        "p50_min": min(float(row["p50"]) for row in valid),
        "p50_max": max(float(row["p50"]) for row in valid),
        "per_rep_p50": [float(row["p50"]) for row in valid],
        "reps": len(valid),
        "finite": all(bool(row.get("finite")) for row in valid),
        "max_abs_diff": worst.get("max_abs_diff"),
        "mae": worst.get("mae"),
        "comparison_scope": worst.get("comparison_scope", "full_chunk"),
        "output_shape": worst.get("output_shape"),
        "compared_shape": worst.get("compared_shape"),
        "peak_mem_mb": max(float(row.get("peak_mem_mb") or 0.0)
                           for row in valid),
        "wall_p50_ms": (
            round(statistics.median(wall_p50_values), 3)
            if wall_p50_values else None
        ),
        "compiler_report": _json_safe(valid[-1].get("compiler_report", {})),
        "timings": {
            "install_s_max": max(
                float(row["timings"]["install_s"]) for row in valid),
            "first_call_s_max": max(
                float(row["timings"]["first_call_s"]) for row in valid),
        },
    }


def _gpu_inventory():
    try:
        return subprocess.run(
            ["nvidia-smi", "--query-gpu=name,uuid,compute_cap",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=20,
        ).stdout.strip()
    except Exception as exc:
        return f"unavailable: {type(exc).__name__}: {exc}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, default=Path(CKPT))
    ap.add_argument("--plan", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--batch", type=int, choices=[1, 2], default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--candidate", default="unknown")
    ap.add_argument("--reference-output", type=Path)
    ap.add_argument("--save-reference-output", type=Path)
    args = ap.parse_args()

    result = {
        "status": "RUNNING",
        "candidate": args.candidate,
        "plan_path": str(args.plan),
        "device": None,
        "torch": torch.__version__,
        "hostname": socket.gethostname(),
        "gpu_inventory": _gpu_inventory(),
        "requested_reps": int(args.reps),
        "completed_reps": 0,
        "partial_reps": [],
    }
    _atomic_write(args.output, result)

    try:
        if not torch.cuda.is_available():
            raise RuntimeError("RTX 5090 CUDA device is unavailable")
        device_name = torch.cuda.get_device_name(0)
        if "5090" not in device_name:
            raise RuntimeError(f"expected RTX 5090, got {device_name}")
        result["device"] = device_name
        result["compute_capability"] = list(torch.cuda.get_device_capability(0))

        plan = CompilePlan.from_dict(json.loads(args.plan.read_text()))
        problems = plan.validate()
        if problems:
            raise ValueError("illegal candidate CompilePlan: " + "; ".join(problems))

        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        checkpoint = args.checkpoint.resolve(strict=True)
        from lerobot.policies.smolvla import SmolVLAPolicy
        policy = SmolVLAPolicy.from_pretrained(str(checkpoint)).to("cuda").eval()
        if args.batch == 1:
            # Exact deterministic recipe used by vla.cpp src/serving/vla-bench.cpp:
            # 2 x 512 RGB views, tokens 1..16, real state padded to max_state_dim,
            # and the same 50x32 fixed initial noise vector.
            synthetic = make_synthetic_cpu(policy)
            batch, noise = make_inputs(policy, synthetic)
            before_call = make_input_refresher(synthetic, batch, noise)
            include_output_transfer = True
            input_recipe = "vla.cpp src/serving/vla-bench.cpp exact synthetic recipe; host input refresh and CPU action handoff timed"
        else:
            generator = torch.Generator().manual_seed(args.seed)
            batch, noise = build_batch(policy, "cuda", generator, B=args.batch)
            before_call = None
            include_output_transfer = False
            input_recipe = "FlowSpec fixed-shape synthetic recipe (batch>1)"

        with torch.inference_mode():
            reset = getattr(policy, "reset", None)
            if args.reference_output is not None:
                if not args.reference_output.is_file():
                    raise FileNotFoundError(
                        f"frozen baseline reference is missing: {args.reference_output}")
                reference = torch.load(
                    args.reference_output, map_location="cpu")
                reference_kind = "frozen_baseline_plan"
            elif args.save_reference_output is not None:
                if callable(reset):
                    reset()
                reference = policy.predict_action_chunk(
                    batch, noise=noise).detach().cpu()
                reference_kind = "eager_diagnostic_for_baseline"
            else:
                raise ValueError(
                    "candidate worker requires --reference-output or --save-reference-output")

            horizon = (
                int(plan.architecture["executed_horizon_steps"])
                if plan.architecture.get("executed_horizon") == "causal_truncate"
                else None
            )
            rows = []
            baseline_plan_output = None
            for rep in range(args.reps):
                try:
                    if callable(reset):
                        reset()
                    metrics = measure(
                        policy, batch, noise, plan,
                        warm=args.warmup, iters=args.iters, ref=reference,
                        compare_prefix_length=horizon,
                        return_output=args.save_reference_output is not None,
                        before_call=before_call,
                        include_output_transfer=include_output_transfer,
                    )
                    candidate_output = metrics.pop("_output_cpu", None)
                    if candidate_output is not None:
                        baseline_plan_output = candidate_output
                    rows.append(metrics)
                    print(
                        f"candidate={args.candidate} rep={rep + 1}/{args.reps} "
                        f"p50={metrics['p50']:.3f}ms "
                        f"p95={metrics['p95']:.3f}ms "
                        f"max_abs={metrics['max_abs_diff']:.6f}",
                        flush=True,
                    )
                except Exception as exc:
                    rows.append({
                        "error": f"{type(exc).__name__}: {str(exc)[:600]}"
                    })
                    raise
                result["completed_reps"] = len(
                    [row for row in rows if "p50" in row])
                result["partial_reps"] = _json_safe(rows)
                _atomic_write(args.output, result)

        if args.save_reference_output is not None:
            if baseline_plan_output is None:
                raise RuntimeError("baseline plan produced no output tensor to freeze")
            args.save_reference_output.parent.mkdir(parents=True, exist_ok=True)
            reference_tmp = args.save_reference_output.with_suffix(
                args.save_reference_output.suffix + ".tmp")
            torch.save(baseline_plan_output, reference_tmp)
            reference_tmp.replace(args.save_reference_output)

        result["metrics"] = aggregate_measurements(rows, args.reps)
        result["reference_kind"] = reference_kind
        result["reference_output"] = (
            str(args.reference_output) if args.reference_output is not None
            else str(args.save_reference_output)
        )
        result["status"] = "COMPLETED"
        result["provenance"] = {
            "seed": int(args.seed),
            "checkpoint": str(checkpoint),
            "checkpoint_name": checkpoint.name,
            "batch": int(args.batch),
            "warmup": int(args.warmup),
            "iters": int(args.iters),
            "reps": int(args.reps),
            "device": device_name,
            "torch": torch.__version__,
            "hostname": socket.gethostname(),
            "input_recipe": input_recipe,
        }
        _atomic_write(args.output, result)
        print(json.dumps({
            "status": result["status"],
            "candidate": args.candidate,
            "metrics": result["metrics"],
            "output": str(args.output),
        }, indent=2), flush=True)
    except Exception as exc:
        result["status"] = "FAILED"
        result["error"] = f"{type(exc).__name__}: {str(exc)[:800]}"
        _atomic_write(args.output, result)
        raise


if __name__ == "__main__":
    main()
