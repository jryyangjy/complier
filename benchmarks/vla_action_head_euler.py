"""Paired recorded-LIBERO benchmark for SmolVLA action-head/Euler fusion.

Both arms use the same frozen checkpoint, recorded observations, initial noise,
solver-step count, and B1 compiler plan. The optimized arm changes only the
terminal action projection / Euler epilogue. Full 50-token output equivalence
is checked; no controller-prefix-only correctness shortcut is used.
"""
import argparse
import hashlib
import json
import random
import statistics
import time
from pathlib import Path

import torch

from ai_compiler.compiler import execute_plan
from ai_compiler.plan import CompilePlan
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy


def percentile(values, q):
    ordered = sorted(float(x) for x in values)
    return ordered[min(len(ordered) - 1, int(q * (len(ordered) - 1)))]


def load_samples(args):
    roots = [(args.replay, seed, task)
             for seed in (44, 45) for task in range(10)]
    for replay in args.extra_replay:
        roots.extend((replay, 46, task) for task in range(10))
    files = []
    for replay, seed, task in roots:
        root = replay / f"seed_{seed}" / f"task_{task}" / "eager"
        meta = json.loads((root / "flowspec_demo_metrics.json").read_text())
        assert meta["evaluation_completed"], root
        assert meta["reference_math"] == {
            "matmul_tf32": False, "cudnn_tf32": False}
        candidates = sorted((root / "calibration").glob("chunk_*.pt"))
        assert candidates, root
        files.extend(candidates)
    return files


def bootstrap_median_ci(values, rounds=2000, seed=0):
    rng = random.Random(seed)
    n = len(values)
    medians = []
    for _ in range(rounds):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        medians.append(statistics.median(sample))
    return [percentile(medians, 0.025), percentile(medians, 0.975)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--extra-replay", type=Path, action="append", default=[])
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reps", type=int, default=2)
    parser.add_argument("--tol", type=float, default=0.03)
    args = parser.parse_args()

    assert torch.cuda.is_available()
    assert "5090" in torch.cuda.get_device_name(0)
    torch.backends.cudnn.allow_tf32 = False

    files = load_samples(args)
    assert len(files) >= 100, f"expected a broad replay set, got {len(files)}"
    data = [torch.load(path, map_location="cpu", weights_only=False)
            for path in files]

    policy = SmolVLAPolicy.from_pretrained(args.policy).to("cuda").eval()
    policy.config.device = "cuda"
    model = policy.model
    model.config.num_steps = 10
    policy.config.num_steps = 10
    original_horizon = int(policy.config.n_action_steps)
    full_chunk = int(model.config.chunk_size)
    assert full_chunk == 50, f"expected C=50, got {full_chunk}"
    assert original_horizon == 10, f"expected H=10, got {original_horizon}"

    base = CompilePlan.from_dict(json.loads(args.plan.read_text()))
    base_dict = base.to_dict()
    base_dict["vla_optimizations"] = []
    base = CompilePlan.from_dict(base_dict)
    assert not base.validate(), base.validate()

    optimized_dict = base.to_dict()
    optimized_dict["vla_optimizations"] = ["action_head_euler_fusion"]
    optimized = CompilePlan.from_dict(optimized_dict, source="agentic-vla")
    assert not optimized.validate(), optimized.validate()

    def get_inputs(index):
        item = data[index]
        batch = {
            key: value.to("cuda").clone() if torch.is_tensor(value) else value
            for key, value in item["batch"].items()
        }
        return batch, item["noise"].to("cuda").clone()

    def predict(index, timed=False):
        batch, noise = get_inputs(index)
        policy.reset()
        torch.cuda.synchronize()
        if not timed:
            output = policy.predict_action_chunk(batch, noise=noise)
            torch.cuda.synchronize()
            return output.detach().cpu().clone()

        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        wall_start = time.perf_counter()
        start.record()
        output = policy.predict_action_chunk(batch, noise=noise)
        end.record()
        torch.cuda.synchronize()
        gpu_ms = float(start.elapsed_time(end))
        wall_ms = (time.perf_counter() - wall_start) * 1000.0
        return output.detach().cpu().clone(), gpu_ms, wall_ms

    def run_arm(plan, collect_outputs):
        _, report, cleanup = execute_plan(
            policy, *get_inputs(0), plan, grouped_preheader="off")
        try:
            torch.cuda.synchronize()
            for index in range(min(10, len(data))):
                predict(index)
            outputs = [predict(index) for index in range(len(data))] if collect_outputs else None
            per_sample_gpu = [[] for _ in data]
            per_sample_wall = [[] for _ in data]
            for _ in range(args.reps):
                for index in range(len(data)):
                    _, gpu_ms, wall_ms = predict(index, timed=True)
                    per_sample_gpu[index].append(gpu_ms)
                    per_sample_wall[index].append(wall_ms)
            return {
                "outputs": outputs,
                "gpu_by_sample": per_sample_gpu,
                "wall_by_sample": per_sample_wall,
                "report": report,
            }
        finally:
            cleanup()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "status": "RUNNING",
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "checkpoint": str(args.policy),
        "base_plan": str(args.plan),
        "samples": len(files),
        "full_action_chunk": full_chunk,
        "controller_horizon": original_horizon,
        "solver_steps": int(model.config.num_steps),
        "reps_per_sample": int(args.reps),
        "tolerance": float(args.tol),
        "sample_manifest": [
            {"path": str(path),
             "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            for path in files
        ],
        "arms": {},
    }

    def save():
        temp = args.output.with_suffix(".tmp")
        temp.write_text(json.dumps(
            result, indent=2, allow_nan=False, default=str))
        temp.replace(args.output)

    with torch.inference_mode():
        baseline_pre = run_arm(base, collect_outputs=True)
        result["arms"]["baseline_pre"] = {
            "p50_gpu_ms": statistics.median([
                x for row in baseline_pre["gpu_by_sample"] for x in row]),
            "p95_gpu_ms": percentile([
                x for row in baseline_pre["gpu_by_sample"] for x in row], 0.95),
            "compiler_report": {
                "kernel_tier": baseline_pre["report"].get("kernel_tier"),
                "regions": baseline_pre["report"].get("regions"),
            },
        }
        save()

        optimized_result = run_arm(optimized, collect_outputs=True)
        optimized_report = optimized_result["report"]
        pass_applied = bool(
            optimized_report.get("action_head_euler_fusion", {}).get("enabled")
            and any(
                item.get("name") == "action_head_euler_fusion" and item.get("legal")
                for item in optimized_report.get("vla_passes", [])
            )
        )
        result["arms"]["action_head_euler_fusion"] = {
            "p50_gpu_ms": statistics.median([
                x for row in optimized_result["gpu_by_sample"] for x in row]),
            "p95_gpu_ms": percentile([
                x for row in optimized_result["gpu_by_sample"] for x in row], 0.95),
            "pass_applied": pass_applied,
            "compiler_report": optimized_report.get("action_head_euler_fusion"),
        }
        save()

        baseline_post = run_arm(base, collect_outputs=False)
        baseline_pre_gpu = [
            statistics.median(row) for row in baseline_pre["gpu_by_sample"]]
        baseline_post_gpu = [
            statistics.median(row) for row in baseline_post["gpu_by_sample"]]
        optimized_gpu = [
            statistics.median(row) for row in optimized_result["gpu_by_sample"]]
        baseline_per_sample = [
            statistics.median([a, b])
            for a, b in zip(baseline_pre_gpu, baseline_post_gpu)
        ]
        paired_speedups = [
            (base_ms / opt_ms) - 1.0
            for base_ms, opt_ms in zip(baseline_per_sample, optimized_gpu)
            if opt_ms > 0
        ]
        baseline_all = [
            x for arm in (baseline_pre, baseline_post)
            for row in arm["gpu_by_sample"] for x in row
        ]
        optimized_all = [
            x for row in optimized_result["gpu_by_sample"] for x in row
        ]
        baseline_pre_p50 = statistics.median([
            x for row in baseline_pre["gpu_by_sample"] for x in row])
        baseline_post_p50 = statistics.median([
            x for row in baseline_post["gpu_by_sample"] for x in row])
        baseline_p50 = statistics.median(baseline_all)
        optimized_p50 = statistics.median(optimized_all)
        drift_pct = (
            abs(baseline_pre_p50 - baseline_post_p50)
            / max(1e-9, (baseline_pre_p50 + baseline_post_p50) / 2.0)
            * 100.0
        )

        differences = [
            (optimized_output.float() - baseline_output.float()).abs()
            for baseline_output, optimized_output
            in zip(baseline_pre["outputs"], optimized_result["outputs"])
        ]
        finite = all(torch.isfinite(x).all().item() for x in differences)
        all_diffs = torch.cat([x.reshape(-1) for x in differences])
        prefix_diffs = torch.cat([
            x[:, :original_horizon].reshape(-1) for x in differences
        ])
        max_full = max(float(x.max()) for x in differences)
        max_prefix = max(float(x[:, :original_horizon].max()) for x in differences)
        gate_pass = bool(pass_applied and finite and max_full <= args.tol)

        result["comparison"] = {
            "scope": "full_action_chunk",
            "compared_samples": len(differences),
            "output_shape": list(baseline_pre["outputs"][0].shape),
            "max_abs_diff_full": max_full,
            "p99_abs_diff_full": percentile(all_diffs.tolist(), 0.99),
            "mean_abs_diff_full": float(all_diffs.mean()),
            "max_abs_diff_controller_prefix": max_prefix,
            "p99_abs_diff_controller_prefix": percentile(prefix_diffs.tolist(), 0.99),
            "finite": finite,
            "pass_applied": pass_applied,
            "correctness_gate_pass": gate_pass,
        }
        result["paired_performance"] = {
            "baseline_p50_gpu_ms": baseline_p50,
            "baseline_p95_gpu_ms": percentile(baseline_all, 0.95),
            "optimized_p50_gpu_ms": optimized_p50,
            "optimized_p95_gpu_ms": percentile(optimized_all, 0.95),
            "speedup_percent": (baseline_p50 / optimized_p50 - 1.0) * 100.0,
            "paired_sample_speedup_percent_median": statistics.median(paired_speedups) * 100.0,
            "paired_sample_speedup_95pct_bootstrap_ci_percent": [
                x * 100.0 for x in bootstrap_median_ci(paired_speedups)
            ],
            "baseline_pre_p50_gpu_ms": baseline_pre_p50,
            "baseline_post_p50_gpu_ms": baseline_post_p50,
            "baseline_drift_percent": drift_pct,
            "baseline_pre_p50_wall_ms": statistics.median([
                x for row in baseline_pre["wall_by_sample"] for x in row]),
            "optimized_p50_wall_ms": statistics.median([
                x for row in optimized_result["wall_by_sample"] for x in row]),
        }
        result["status"] = "PASS" if gate_pass else "FAIL"
        save()

    print(json.dumps({
        "status": result["status"],
        "samples": result["samples"],
        "comparison": result["comparison"],
        "paired_performance": result["paired_performance"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
