"""Matched RTX 5090 replay of the finite-step VLA compiler pass.

The native arm is the selected strong FlowSpec B1/B2 plan. The candidate adds
only finite-step action-time partial evaluation. Every arm uses identical
recorded observations, initial noise, checkpoint, solver steps, and TF32 policy.
Both full-chunk and controller-consumed-prefix equivalence are reported.
"""
import argparse
import copy
import hashlib
import json
import statistics
import time
from pathlib import Path

import torch

from ai_compiler.plan import CompilePlan
from ai_compiler.compiler import execute_plan
from ai_compiler.finite_step_action import capture_solver_steps
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy


def median(values):
    return statistics.median(values)


def percentile(values, q):
    return sorted(values)[min(len(values) - 1, int(q * (len(values) - 1)))]


def load_samples(args):
    roots = (
        [(args.replay, seed, task) for seed in (44, 45) for task in range(10)]
        if args.all_recorded else [(args.replay, 44, task) for task in range(6)]
    )
    if args.extra_replay:
        assert args.all_recorded
        roots.extend((path, 46, task) for path in args.extra_replay for task in range(10))
    files = []
    for replay, seed, task in roots:
        root = replay / f"seed_{seed}" / f"task_{task}" / "eager"
        meta = json.loads((root / "flowspec_demo_metrics.json").read_text())
        assert meta["evaluation_completed"]
        assert meta["reference_math"] == {"matmul_tf32": False, "cudnn_tf32": False}
        candidates = sorted((root / "calibration").glob("chunk_*.pt"))
        assert candidates, root
        if args.all_recorded:
            files.extend(candidates)
        else:
            ids = sorted({0, len(candidates) // 3, 2 * len(candidates) // 3, len(candidates) - 1})
            files.extend(candidates[i] for i in ids)
    if args.diagnostic:
        files.append(args.diagnostic)
    return files


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--extra-replay", type=Path, action="append", default=[])
    parser.add_argument("--diagnostic", type=Path)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--all-recorded", action="store_true")
    args = parser.parse_args()

    assert torch.cuda.is_available()
    assert "5090" in torch.cuda.get_device_name(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    files = load_samples(args)
    data = [torch.load(path, map_location="cpu", weights_only=False) for path in files]
    base_dict = json.loads(args.plan.read_text())
    base = CompilePlan.from_dict(base_dict)
    assert not base.validate(), base.validate()
    new_dict = base.to_dict()
    new_dict["architecture"] = {**base.architecture, "finite_step_action": "affine"}
    new_plan = CompilePlan.from_dict(new_dict)
    assert not new_plan.validate(), new_plan.validate()

    plans = {
        "native_control": base,
        "finite_step_action": new_plan,
    }

    policy = SmolVLAPolicy.from_pretrained(args.policy).to("cuda").eval()
    policy.config.device = "cuda"
    policy.config.num_steps = 10
    policy.model.config.num_steps = 10
    assert policy.model.config.num_steps == 10

    def inputs(index):
        item = data[index]
        batch = {
            key: value.to("cuda").clone() if torch.is_tensor(value) else copy.deepcopy(value)
            for key, value in item["batch"].items()
        }
        noise = item["noise"].to("cuda").clone()
        return batch, noise

    def predict(index, timed=False):
        batch, noise = inputs(index)
        policy.reset()
        torch.cuda.synchronize()
        if not timed:
            out = policy.predict_action_chunk(batch, noise=noise)
            return out.detach().cpu().clone()
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        wall_start = time.perf_counter()
        start_event.record()
        out = policy.predict_action_chunk(batch, noise=noise)
        end_event.record()
        torch.cuda.synchronize()
        return (
            out.detach().cpu().clone(),
            float(start_event.elapsed_time(end_event)),
            (time.perf_counter() - wall_start) * 1000,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "status": "RUNNING",
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "steps": 10,
        "tf32": {"matmul": False, "cudnn": False},
        "samples": [
            {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            for path in files
        ],
        "arms": {},
        "comparison": {
            "full_chunk_tolerance": 0.03,
            "controller_prefix_tolerance": 0.03,
            "controller_horizon": int(policy.config.n_action_steps),
            "reference": "eager original policy",
            "incremental_reference": "native selected FlowSpec plan",
        },
    }

    def save():
        tmp = args.output.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, indent=2, default=str, allow_nan=False))
        tmp.replace(args.output)

    outputs_by_arm = {}
    with torch.inference_mode():
        references = [predict(i) for i in range(len(data))]
        assert all(torch.isfinite(x).all() for x in references)
        horizon = int(policy.config.n_action_steps)
        assert 0 < horizon <= references[0].shape[1]

        arms = tuple(plans)
        for arm in arms:
            setup_start = time.perf_counter()
            first_batch, first_noise = inputs(0)
            torch.cuda.reset_peak_memory_stats()
            _, report, plan_cleanup = execute_plan(policy, first_batch, first_noise, plans[arm])
            try:
                for i in range(min(10, len(data))):
                    predict(i)
                outputs = [predict(i) for i in range(len(data))]
                errors = [
                    float((out.float() - ref.float()).abs().max())
                    if out.shape == ref.shape and torch.isfinite(out).all() else None
                    for out, ref in zip(outputs, references)
                ]
                horizon_errors = [
                    float((out[:, :horizon].float() - ref[:, :horizon].float()).abs().max())
                    if err is not None else None
                    for out, ref, err in zip(outputs, references, errors)
                ]
                baseline_outputs = outputs_by_arm.get("native_control")
                baseline_full_errors = (
                    [float((out.float() - ref.float()).abs().max())
                     for out, ref in zip(outputs, baseline_outputs)]
                    if baseline_outputs is not None else []
                )
                baseline_horizon_errors = (
                    [float((out[:, :horizon].float() - ref[:, :horizon].float()).abs().max())
                     for out, ref in zip(outputs, baseline_outputs)]
                    if baseline_outputs is not None else []
                )
                torch.cuda.reset_peak_memory_stats()
                times = [predict(i, timed=True) for _ in range(2) for i in range(len(data))]
                gpu_ms = [item[1] for item in times]
                wall_ms = [item[2] for item in times]
                row = {
                    "samples": len(data),
                    "horizon": horizon,
                    "full_pass_count": sum(e is not None and e <= 0.03 for e in errors),
                    "horizon_pass_count": sum(e is not None and e <= 0.03 for e in horizon_errors),
                    "gate_pass": all(e is not None and e <= 0.03 for e in errors),
                    "controller_prefix_gate_pass": (
                        all(e is not None and e <= 0.03 for e in horizon_errors)
                        and (
                            arm == "native_control"
                            or (
                                len(baseline_horizon_errors) == len(data)
                                and all(e <= 0.03 for e in baseline_horizon_errors)
                            )
                        )
                    ),
                    "incremental_full_gate_pass": (
                        arm == "native_control"
                        or (
                            len(baseline_full_errors) == len(data)
                            and all(e <= 0.03 for e in baseline_full_errors)
                        )
                    ),
                    "accepted_gate_pass": (
                        all(e is not None and e <= 0.03 for e in errors)
                        and all(e is not None and e <= 0.03 for e in horizon_errors)
                        and (
                            arm == "native_control"
                            or (
                                len(baseline_full_errors) == len(data)
                                and len(baseline_horizon_errors) == len(data)
                                and all(e <= 0.03 for e in baseline_full_errors)
                                and all(e <= 0.03 for e in baseline_horizon_errors)
                            )
                        )
                    ),
                    "bit_exact": all(e == 0 for e in errors),
                    "max_abs": max(e for e in errors if e is not None),
                    "horizon_max_abs": max(e for e in horizon_errors if e is not None),
                    "baseline_full_max_abs": (
                        max(baseline_full_errors) if baseline_full_errors else None
                    ),
                    "baseline_horizon_max_abs": (
                        max(baseline_horizon_errors) if baseline_horizon_errors else None
                    ),
                    "baseline_horizon_pass_count": (
                        sum(e <= 0.03 for e in baseline_horizon_errors)
                        if baseline_horizon_errors else None
                    ),
                    "p50_gpu_ms": median(gpu_ms),
                    "p95_gpu_ms": percentile(gpu_ms, 0.95),
                    "p50_wall_ms": median(wall_ms),
                    "p95_wall_ms": percentile(wall_ms, 0.95),
                    "peak_alloc_bytes": torch.cuda.max_memory_allocated(),
                    "compile_setup_s": time.perf_counter() - setup_start,
                    "report": report,
                }
            finally:
                plan_cleanup()
                torch.cuda.synchronize()
                torch.cuda.empty_cache()

            probe = predict((len(result["arms"]) * 17) % len(data))
            probe_ref = references[(len(result["arms"]) * 17) % len(data)]
            row["rollback_max_abs"] = float((probe.float() - probe_ref.float()).abs().max())
            assert row["rollback_max_abs"] == 0.0, (arm, row["rollback_max_abs"])
            outputs_by_arm[arm] = outputs
            result["arms"][arm] = row
            save()
            print(json.dumps({arm: row}, default=str), flush=True)

    baseline = result["arms"]["native_control"]
    candidate = result["arms"]["finite_step_action"]
    result["acceptance"] = {
        "baseline_full_chunk_gate": bool(baseline["gate_pass"]),
        "candidate_full_chunk_gate": bool(candidate["gate_pass"]),
        "candidate_vs_baseline_full_chunk_gate": bool(candidate["observable_gate_pass"]),
        "baseline_rollback_exact": baseline["rollback_max_abs"] == 0.0,
        "candidate_rollback_exact": candidate["rollback_max_abs"] == 0.0,
    }
    accepted = all(result["acceptance"].values())
    result["incremental_speedup"] = (
        1.0 - candidate["p50_gpu_ms"] / baseline["p50_gpu_ms"]
        if accepted else None
    )
    result["status"] = "COMPLETED_ACCEPTED" if accepted else "COMPLETED_REJECTED"
    save()
    print(json.dumps({
        "status": result["status"],
        "acceptance": result["acceptance"],
        "incremental_speedup": result["incremental_speedup"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
