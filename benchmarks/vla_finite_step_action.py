"""Matched RTX 5090 replay of the VLA action compiler candidates.

Arms: frozen FlowSpec plan, action-GEMM support tier, FS-APE alone, and their
interaction. Every arm uses identical recorded observations, initial noise,
checkpoint, solver steps, and TF32 policy. Full-chunk and controller-prefix
equivalence are both reported; plan selection uses host-wall P50.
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
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--only-fsape", action="store_true")
    parser.add_argument("--fail-fast-baseline", action="store_true")
    args = parser.parse_args()

    assert torch.cuda.is_available()
    assert "5090" in torch.cuda.get_device_name(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    files = load_samples(args)
    if args.max_samples > 0:
        files = files[:args.max_samples]
    if not files:
        raise RuntimeError("no replay samples selected")
    data = [torch.load(path, map_location="cpu", weights_only=False) for path in files]
    base_dict = json.loads(args.plan.read_text())
    base = CompilePlan.from_dict(base_dict)
    assert not base.validate(), base.validate()
    action_dict = base.to_dict()
    action_dict["kernel_tier"] = "triton_vla_action"
    action_plan = CompilePlan.from_dict(action_dict)
    assert not action_plan.validate(), action_plan.validate()

    fsape_dict = base.to_dict()
    fsape_dict["architecture"] = {
        **base.architecture, "finite_step_action": "affine"
    }
    fsape_plan = CompilePlan.from_dict(fsape_dict)
    assert not fsape_plan.validate(), fsape_plan.validate()

    combo_dict = action_plan.to_dict()
    combo_dict["architecture"] = {
        **action_plan.architecture, "finite_step_action": "affine"
    }
    combo_plan = CompilePlan.from_dict(combo_dict)
    assert not combo_plan.validate(), combo_plan.validate()

    plans = {"native_control": base}
    if not args.only_fsape:
        plans["action_gemm"] = action_plan
    plans["finite_step_action"] = fsape_plan
    if not args.only_fsape:
        plans["action_gemm_finite_step_action"] = combo_plan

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
            "selection_metric": "host_wall_p50_ms",
            "diagnostic_metric": "cuda_event_p50_gpu_ms",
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
                    "full_errors": errors,
                    "horizon_errors": horizon_errors,
                    "full_failed_samples": [
                        str(files[i]) for i, e in enumerate(errors)
                        if e is None or e > 0.03
                    ],
                    "horizon_failed_samples": [
                        str(files[i]) for i, e in enumerate(horizon_errors)
                        if e is None or e > 0.03
                    ],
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
                    "incremental_full_errors": baseline_full_errors,
                    "incremental_horizon_errors": baseline_horizon_errors,
                    "p50_gpu_ms": median(gpu_ms),
                    "p95_gpu_ms": percentile(gpu_ms, 0.95),
                    "p50_wall_ms": median(wall_ms),
                    "p95_wall_ms": percentile(wall_ms, 0.95),
                    "peak_alloc_bytes": torch.cuda.max_memory_allocated(),
                    "compile_setup_s": time.perf_counter() - setup_start,
                    "kernel_tier_patched": int(
                        (report.get("kernel_tier") or {}).get("patched", 0)
                    ),
                    "finite_step_action_enabled": bool(
                        (report.get("finite_step_action") or {}).get("enabled")
                    ),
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
            if arm == "native_control" and args.fail_fast_baseline and not row["gate_pass"]:
                result["status"] = "BASELINE_REJECTED"
                result["baseline_failure"] = {
                    "max_abs": row["max_abs"],
                    "full_pass_count": row["full_pass_count"],
                    "samples": row["full_failed_samples"],
                }
                save()
                raise SystemExit(3)

    baseline = result["arms"]["native_control"]
    candidate_names = tuple(
        name for name in (
            "action_gemm", "finite_step_action", "action_gemm_finite_step_action"
        ) if name in result["arms"]
    )
    result["acceptance"] = {
        "baseline_full_chunk_gate": bool(baseline["gate_pass"]),
        "baseline_rollback_exact": baseline["rollback_max_abs"] == 0.0,
        "candidates": {},
    }
    result["incremental_speedup"] = {}
    result["incremental_speedup_gpu"] = {}
    base_wall_ms = baseline["p50_wall_ms"]
    base_gpu_ms = baseline["p50_gpu_ms"]
    accepted_rows = (
        [("native_control", baseline)]
        if baseline["gate_pass"] and baseline["rollback_max_abs"] == 0.0
        else []
    )
    for name in candidate_names:
        row = result["arms"][name]
        accepted = bool(
            row["accepted_gate_pass"]
            and row["rollback_max_abs"] == 0.0
            and (
                not name.startswith("action_gemm")
                or row["kernel_tier_patched"] > 0
            )
            and (
                "finite_step_action" not in name
                or row["finite_step_action_enabled"]
            )
        )
        result["acceptance"]["candidates"][name] = {
            "accepted": accepted,
            "full_chunk_gate": bool(row["gate_pass"]),
            "incremental_full_gate": bool(row["incremental_full_gate_pass"]),
            "controller_prefix_gate": bool(row["controller_prefix_gate_pass"]),
            "rollback_exact": row["rollback_max_abs"] == 0.0,
            "max_abs": row["max_abs"],
            "baseline_full_max_abs": row["baseline_full_max_abs"],
        }
        result["incremental_speedup"][name + "_vs_native"] = (
            1.0 - row["p50_wall_ms"] / base_wall_ms
        )
        result["incremental_speedup_gpu"][name + "_vs_native"] = (
            1.0 - row["p50_gpu_ms"] / base_gpu_ms
        )
        if accepted:
            accepted_rows.append((name, row))
    if "action_gemm_finite_step_action" in result["arms"]:
        result["incremental_speedup"]["action_gemm_plus_fsape_vs_action_gemm"] = (
            1.0
            - result["arms"]["action_gemm_finite_step_action"]["p50_wall_ms"]
            / result["arms"]["action_gemm"]["p50_wall_ms"]
        )
        result["incremental_speedup_gpu"]["action_gemm_plus_fsape_vs_action_gemm"] = (
            1.0
            - result["arms"]["action_gemm_finite_step_action"]["p50_gpu_ms"]
            / result["arms"]["action_gemm"]["p50_gpu_ms"]
        )
    if accepted_rows:
        selected_name, selected_row = min(
            accepted_rows, key=lambda item: item[1]["p50_wall_ms"]
        )
        result["selected_candidate"] = selected_name
        result["selected_p50_wall_ms"] = selected_row["p50_wall_ms"]
        result["selected_p50_gpu_ms"] = selected_row["p50_gpu_ms"]
        result["status"] = "COMPLETED_ACCEPTED"
    else:
        result["selected_candidate"] = None
        result["selected_p50_wall_ms"] = None
        result["selected_p50_gpu_ms"] = None
        result["status"] = "COMPLETED_REJECTED"
    save()
    print(json.dumps({
        "status": result["status"],
        "acceptance": result["acceptance"],
        "selected_candidate": result["selected_candidate"],
        "selected_p50_wall_ms": result["selected_p50_wall_ms"],
        "selected_p50_gpu_ms": result["selected_p50_gpu_ms"],
        "incremental_speedup_wall": result["incremental_speedup"],
        "incremental_speedup_gpu": result["incremental_speedup_gpu"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
