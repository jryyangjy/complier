"""Paired 301-sample SmolVLA AEEF benchmark.

Compares the existing B1 per-unit compiler baseline with the same baseline
using action-head/Euler epilogue fusion, then repeats the comparison with a
single captured full-loop Euler graph. The full-loop fused arm places the
Triton epilogue inside the compiled CUDA graph through a registered custom op.
All 50 action tokens are checked against the matching execution-scope baseline.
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


def bootstrap_median_ci(values, rounds=2000, seed=0):
    rng = random.Random(seed)
    n = len(values)
    medians = []
    for _ in range(rounds):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        medians.append(statistics.median(sample))
    return [percentile(medians, 0.025), percentile(medians, 0.975)]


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

    base_dict = json.loads(args.plan.read_text())
    base_dict["vla_optimizations"] = []
    base = CompilePlan.from_dict(base_dict)
    assert not base.validate(), base.validate()

    per_unit_fused_dict = base.to_dict()
    per_unit_fused_dict["vla_optimizations"] = ["action_head_euler_fusion"]
    per_unit_fused = CompilePlan.from_dict(
        per_unit_fused_dict, source="agentic-vla")
    assert not per_unit_fused.validate(), per_unit_fused.validate()

    full_loop_dict = base.to_dict()
    # A per-unit autotune pin is not valid for a different full-loop graph.
    full_loop_dict["autotune_pin"] = ""
    full_loop_dict["denoise"]["cudagraph_scope"] = "full-loop"
    full_loop_dict["denoise"]["granularity"] = 10
    full_loop_dict["denoise"]["cudagraph"] = True
    full_loop = CompilePlan.from_dict(full_loop_dict, source="agentic-vla")
    assert not full_loop.validate(), full_loop.validate()

    full_loop_fused_dict = full_loop.to_dict()
    full_loop_fused_dict["vla_optimizations"] = ["action_head_euler_fusion"]
    full_loop_fused = CompilePlan.from_dict(
        full_loop_fused_dict, source="agentic-vla")
    assert not full_loop_fused.validate(), full_loop_fused.validate()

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

    def run_arm(plan, collect_outputs=True):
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

    def arm_metrics(arm):
        gpu = [x for row in arm["gpu_by_sample"] for x in row]
        wall = [x for row in arm["wall_by_sample"] for x in row]
        return {
            "p50_gpu_ms": statistics.median(gpu),
            "p95_gpu_ms": percentile(gpu, 0.95),
            "p50_wall_ms": statistics.median(wall),
            "p95_wall_ms": percentile(wall, 0.95),
        }

    def compare_pair(baseline_pre, optimized, baseline_post, name):
        base_pre_gpu = [statistics.median(row) for row in baseline_pre["gpu_by_sample"]]
        base_post_gpu = [statistics.median(row) for row in baseline_post["gpu_by_sample"]]
        opt_gpu = [statistics.median(row) for row in optimized["gpu_by_sample"]]
        base_by_sample = [statistics.median([a, b])
                          for a, b in zip(base_pre_gpu, base_post_gpu)]
        paired = [(b / o) - 1.0 for b, o in zip(base_by_sample, opt_gpu) if o > 0]
        diffs = [
            (opt.float() - ref.float()).abs()
            for ref, opt in zip(baseline_pre["outputs"], optimized["outputs"])
        ]
        all_diffs = torch.cat([x.reshape(-1) for x in diffs])
        prefix_diffs = torch.cat([
            x[:, :original_horizon].reshape(-1) for x in diffs
        ])
        baseline_all = [
            x for arm in (baseline_pre, baseline_post)
            for row in arm["gpu_by_sample"] for x in row
        ]
        optimized_all = [x for row in optimized["gpu_by_sample"] for x in row]
        base_pre_p50 = statistics.median([
            x for row in baseline_pre["gpu_by_sample"] for x in row])
        base_post_p50 = statistics.median([
            x for row in baseline_post["gpu_by_sample"] for x in row])
        base_p50 = statistics.median(baseline_all)
        opt_p50 = statistics.median(optimized_all)
        max_abs = max(float(x.max()) for x in diffs)
        finite = all(torch.isfinite(x).all().item() for x in diffs)
        report = optimized["report"]
        pass_applied = bool(
            report.get("action_head_euler_fusion", {}).get("enabled")
            and any(
                row.get("name") == "action_head_euler_fusion" and row.get("legal")
                for row in report.get("vla_passes", [])
            )
        )
        if name == "AEEF_full_loop":
            pass_applied = bool(
                pass_applied
                and report.get("action_head_euler_fusion", {}).get("custom_op_captured")
            )
        gate = bool(pass_applied and finite and max_abs <= args.tol)
        return {
            "candidate": name,
            "samples": len(diffs),
            "full_chunk_max_abs_diff": max_abs,
            "full_chunk_p99_abs_diff": percentile(all_diffs.tolist(), 0.99),
            "full_chunk_mean_abs_diff": float(all_diffs.mean()),
            "controller_prefix_max_abs_diff": max(
                float(x[:, :original_horizon].max()) for x in diffs),
            "controller_prefix_p99_abs_diff": percentile(prefix_diffs.tolist(), 0.99),
            "finite": finite,
            "pass_applied": pass_applied,
            "correctness_gate_pass": gate,
            "baseline_p50_gpu_ms": base_p50,
            "baseline_p95_gpu_ms": percentile(baseline_all, 0.95),
            "optimized_p50_gpu_ms": opt_p50,
            "optimized_p95_gpu_ms": percentile(optimized_all, 0.95),
            "speedup_percent": (base_p50 / opt_p50 - 1.0) * 100.0,
            "paired_sample_speedup_percent_median": statistics.median(paired) * 100.0,
            "paired_sample_speedup_95pct_bootstrap_ci_percent": [
                x * 100.0 for x in bootstrap_median_ci(paired)
            ],
            "baseline_pre_p50_gpu_ms": base_pre_p50,
            "baseline_post_p50_gpu_ms": base_post_p50,
            "baseline_drift_percent": (
                abs(base_pre_p50 - base_post_p50)
                / max(1e-9, (base_pre_p50 + base_post_p50) / 2.0) * 100.0
            ),
            "baseline_pre_p50_wall_ms": statistics.median([
                x for row in baseline_pre["wall_by_sample"] for x in row]),
            "optimized_p50_wall_ms": statistics.median([
                x for row in optimized["wall_by_sample"] for x in row]),
        }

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
        "comparisons": {},
    }

    def save():
        temp = args.output.with_suffix(".tmp")
        temp.write_text(json.dumps(
            result, indent=2, allow_nan=False, default=str))
        temp.replace(args.output)

    with torch.inference_mode():
        per_unit_pre = run_arm(base)
        result["arms"]["B1_per_unit_pre"] = arm_metrics(per_unit_pre)
        save()

        full_loop_pre = run_arm(full_loop)
        result["arms"]["full_loop_pre"] = arm_metrics(full_loop_pre)
        save()

        per_unit_fused = run_arm(per_unit_fused)
        result["arms"]["AEEF_per_unit"] = arm_metrics(per_unit_fused)
        result["arms"]["AEEF_per_unit"]["compiler_report"] = (
            per_unit_fused["report"].get("action_head_euler_fusion"))
        save()

        full_loop_fused = run_arm(full_loop_fused)
        result["arms"]["AEEF_full_loop"] = arm_metrics(full_loop_fused)
        result["arms"]["AEEF_full_loop"]["compiler_report"] = (
            full_loop_fused["report"].get("action_head_euler_fusion"))
        result["arms"]["AEEF_full_loop"]["denoise_region"] = (
            full_loop_fused["report"].get("regions", {}).get("denoise"))
        save()

        full_loop_post = run_arm(full_loop, collect_outputs=False)
        result["arms"]["full_loop_post"] = arm_metrics(full_loop_post)
        save()

        per_unit_post = run_arm(base, collect_outputs=False)
        result["arms"]["B1_per_unit_post"] = arm_metrics(per_unit_post)
        save()

        result["comparisons"]["AEEF_per_unit_vs_B1"] = compare_pair(
            per_unit_pre, per_unit_fused, per_unit_post, "AEEF_per_unit")
        result["comparisons"]["AEEF_full_loop_vs_full_loop_baseline"] = compare_pair(
            full_loop_pre, full_loop_fused, full_loop_post, "AEEF_full_loop")
        # The full-loop graph is the primary contribution; per-unit AEEF is
        # retained as an ablation and cannot veto a correct full-loop result.
        primary = result["comparisons"][
            "AEEF_full_loop_vs_full_loop_baseline"
        ]
        ci = primary["paired_sample_speedup_95pct_bootstrap_ci_percent"]
        primary["performance_gate_pass"] = bool(ci and ci[0] > 0.0)
        result["status"] = (
            "PASS" if (
                primary["correctness_gate_pass"]
                and primary["performance_gate_pass"]
            ) else "FAIL"
        )
        save()

    print(json.dumps({
        "status": result["status"],
        "samples": result["samples"],
        "comparisons": result["comparisons"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
