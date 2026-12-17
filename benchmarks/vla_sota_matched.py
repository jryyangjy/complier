"""Matched 2026 runtime comparison: FlowSpec vs vla.cpp on SmolVLA.

The synthetic input recipe mirrors vla.cpp's src/serving/vla-bench.cpp:
two deterministic 512x512 RGB views, 16 token IDs, deterministic state, and
the same 50x32 initial noise vector. Both runtimes use the same HF checkpoint
(the C++ arm uses its GGUF conversion), 10 Euler steps, and the RTX 5090.
"""
import argparse
import json
import math
import os
import re
import statistics
import time
from pathlib import Path

import torch

from ai_compiler.agentic import VLAAgenticCompiler, analyze_vla
from ai_compiler.compiler import execute_plan
from ai_compiler.plan import CompilePlan
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy


def percentile(values, q):
    ordered = sorted(float(x) for x in values)
    return ordered[min(len(ordered) - 1, int(q * (len(ordered) - 1)))]


def safe_speedup_percent(reference_ms, candidate_ms):
    """Return relative latency improvement, or None when either arm is absent."""
    try:
        reference = float(reference_ms)
        candidate = float(candidate_ms)
    except (TypeError, ValueError):
        return None
    if (not math.isfinite(reference) or not math.isfinite(candidate)
            or reference <= 0.0 or candidate <= 0.0):
        return None
    return (reference / candidate - 1.0) * 100.0


def make_synthetic_cpu(policy):
    cfg = policy.config
    image_keys = list(cfg.image_features.keys())
    if len(image_keys) != 2:
        raise RuntimeError(f"vla.cpp comparison requires 2 camera inputs, got {image_keys}")

    side = 512
    yy = torch.arange(side, dtype=torch.int32).view(1, side, 1)
    xx = torch.arange(side, dtype=torch.int32).view(side, 1, 1)
    cc = torch.arange(3, dtype=torch.int32).view(1, 1, 3)
    raw_images = []
    for view in range(2):
        pixels = ((xx + 2 * yy + 40 * cc + 17 * view) & 255).to(torch.uint8)
        raw_images.append(pixels.permute(2, 0, 1).contiguous())

    state_dim = int(cfg.input_features["observation.state"].shape[0])
    state = torch.zeros((1, 1, state_dim), dtype=torch.float32)
    for index in range(state_dim):
        state[0, 0, index] = 0.01 * (index + 1)

    tokens = torch.arange(1, 17, dtype=torch.long).view(1, 16)
    token_mask = torch.ones((1, 16), dtype=torch.bool)

    chunk = int(policy.model.config.chunk_size)
    action_dim = int(policy.model.config.max_action_dim)
    noise_values = [
        0.001 * ((index * 2654435761) % 1000) - 0.5
        for index in range(chunk * action_dim)
    ]
    noise = torch.tensor(noise_values, dtype=torch.float32).view(
        1, chunk, action_dim)

    return {
        "image_keys": image_keys,
        "raw_images": raw_images,
        "state": state,
        "tokens": tokens,
        "token_mask": token_mask,
        "noise": noise,
        "state_dim": state_dim,
        "chunk": chunk,
        "action_dim": action_dim,
    }


def make_inputs(policy, synthetic):
    batch = {}
    for view, key in enumerate(synthetic["image_keys"]):
        image = synthetic["raw_images"][view].unsqueeze(0).unsqueeze(0)
        batch[key] = image.to(
            device="cuda", dtype=torch.float32).div_(255.0)
    batch["observation.language.tokens"] = synthetic["tokens"].to("cuda")
    batch["observation.language.attention_mask"] = synthetic["token_mask"].to("cuda")
    batch["observation.state"] = synthetic["state"].to("cuda")
    noise = synthetic["noise"].to("cuda")
    return batch, noise


def make_input_refresher(synthetic, batch, noise):
    """Refresh static graph inputs from the same host-side recipe as vla.cpp."""
    device = next(iter(batch.values())).device

    def refresh():
        for view, key in enumerate(synthetic["image_keys"]):
            image = synthetic["raw_images"][view].unsqueeze(0).unsqueeze(0)
            image = image.to(device=device, dtype=torch.float32).div_(255.0)
            batch[key].copy_(image)
        batch["observation.language.tokens"].copy_(
            synthetic["tokens"].to(device=device))
        batch["observation.language.attention_mask"].copy_(
            synthetic["token_mask"].to(device=device))
        batch["observation.state"].copy_(
            synthetic["state"].to(device=device))
        noise.copy_(synthetic["noise"].to(device=device))

    return refresh


def measure_arm(policy, synthetic, plan=None, reps=30, warmup=3):
    report = {}
    cleanup = None
    if plan is not None:
        _, report, cleanup = execute_plan(
            policy, *make_inputs(policy, synthetic), plan,
            grouped_preheader="off")
    try:
        for _ in range(warmup):
            batch, noise = make_inputs(policy, synthetic)
            policy.reset()
            policy.predict_action_chunk(batch, noise=noise)
        torch.cuda.synchronize()

        gpu_ms = []
        wall_ms = []
        last_output = None
        for _ in range(reps):
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            wall_start = time.perf_counter()
            start_event.record()
            batch, noise = make_inputs(policy, synthetic)
            policy.reset()
            output = policy.predict_action_chunk(batch, noise=noise)
            end_event.record()
            torch.cuda.synchronize()
            gpu_ms.append(float(start_event.elapsed_time(end_event)))
            wall_ms.append((time.perf_counter() - wall_start) * 1000.0)
            last_output = output.detach().cpu().clone()
        return {
            "p50_gpu_ms": statistics.median(gpu_ms),
            "p90_gpu_ms": percentile(gpu_ms, 0.90),
            "p50_wall_ms": statistics.median(wall_ms),
            "p90_wall_ms": percentile(wall_ms, 0.90),
            "gpu_ms": gpu_ms,
            "wall_ms": wall_ms,
            "output": last_output,
            "compiler_report": report,
        }
    finally:
        if cleanup is not None:
            cleanup()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def parse_vla_cpp(path):
    raw = Path(path).read_text()
    match = re.search(
        r"min\s+([0-9.]+)\s+ms\s+mean\s+([0-9.]+)\s+ms\s+"
        r"p50\s+([0-9.]+)\s+ms\s+p90\s+([0-9.]+)\s+ms\s+"
        r"vision\s+([0-9.]+)\s+ms",
        raw,
    )
    if not match:
        raise RuntimeError(f"cannot parse vla.cpp benchmark output: {raw}")
    values = [float(x) for x in match.groups()]
    return {
        "raw_output": raw.strip(),
        "min_ms": values[0],
        "mean_ms": values[1],
        "p50_ms": values[2],
        "p90_ms": values[3],
        "vision_ms": values[4],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--vla-cpp-output", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reps", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--tol", type=float, default=0.03)
    args = parser.parse_args()

    assert torch.cuda.is_available()
    assert "5090" in torch.cuda.get_device_name(0)
    torch.backends.cudnn.allow_tf32 = False

    policy = SmolVLAPolicy.from_pretrained(args.policy).to("cuda").eval()
    policy.config.device = "cuda"
    policy.model.config.num_steps = 10
    policy.config.num_steps = 10
    policy.config.n_action_steps = 10
    synthetic = make_synthetic_cpu(policy)
    assert synthetic["chunk"] == 50
    assert synthetic["action_dim"] == 32

    base_dict = json.loads(args.plan.read_text())
    # Preserve the frozen B1 autotune pin for the strongest per-unit baseline.
    # Full-loop candidates clear this pin because its capture-scope fingerprint
    # is intentionally different.
    base_dict["vla_optimizations"] = []
    base_dict["source"] = "ai-vla"
    base = CompilePlan.from_dict(base_dict)
    assert not base.validate(), base.validate()

    cpp = parse_vla_cpp(args.vla_cpp_output)
    architecture_facts = analyze_vla(policy)
    if not architecture_facts.get("action_head_euler_fusion_eligible"):
        raise RuntimeError(
            f"Agent rejected action-head fusion for this SmolVLA structure: {architecture_facts}")
    result = {
        "status": "RUNNING",
        "device": torch.cuda.get_device_name(0),
        "checkpoint": str(args.policy),
        "input_recipe": {
            "source": "vla.cpp src/serving/vla-bench.cpp",
            "views": 2,
            "image_size": 512,
            "language_tokens": 16,
            "state_dim": synthetic["state_dim"],
            "action_chunk": synthetic["chunk"],
            "max_action_dim": synthetic["action_dim"],
            "flow_matching_steps": 10,
            "same_deterministic_noise": True,
        },
        "reps": args.reps,
        "warmup": args.warmup,
        "external_vla_cpp": {
            **cpp,
            "commit": os.environ.get("FLOWSPEC_VLA_CPP_COMMIT"),
            "binary_sha256": os.environ.get("FLOWSPEC_VLA_CPP_BINARY_SHA256"),
            "gguf_sha256": os.environ.get("FLOWSPEC_VLA_CPP_GGUF_SHA256"),
        },
        "arms": {},
    }

    def save():
        args.output.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.output.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, indent=2, allow_nan=False, default=str))
        tmp.replace(args.output)

    with torch.inference_mode():
        eager = measure_arm(
            policy, synthetic, plan=None, reps=args.reps, warmup=args.warmup)
        result["arms"]["eager"] = {
            k: eager[k] for k in ("p50_gpu_ms", "p90_gpu_ms", "p50_wall_ms", "p90_wall_ms")
        }
        save()

        # The compiler agent analyzes the instantiated VLA, proposes its
        # structure-eligible transformation, compiles it, and accepts/rejects
        # the candidate from full-chunk correctness and measured latency.
        measured = {}
        baseline_outputs = {}
        measurements_by_fingerprint = {}
        horizon_measurement = None
        horizon_reference_measurement = None

        def evaluate(plan):
            nonlocal horizon_measurement, horizon_reference_measurement
            scope = plan.denoise.cudagraph_scope
            candidate = next((
                item for item in agent.candidates
                if item.plan.execution_fingerprint() == plan.execution_fingerprint()
            ), None)
            if candidate is None:
                raise RuntimeError("Agent evaluated a plan absent from its candidate set")
            key = candidate.name
            is_horizon = (
                plan.architecture.get("executed_horizon") == "causal_truncate"
            )
            if is_horizon:
                # Compare the H-token result with a full-C execution using the
                # exact same QKV/attention precision and compiler settings.
                # Comparing against B1 (different QK dtype and no FP32 action
                # accumulation) would confound causal truncation with numerics.
                reference_dict = plan.to_dict()
                reference_arch = dict(reference_dict.get("architecture") or {})
                for name in (
                    "executed_horizon", "executed_horizon_steps",
                    "executed_horizon_preserve_qkv_shape",
                    "executed_horizon_preserve_attention_shape",
                ):
                    reference_arch.pop(name, None)
                reference_dict["architecture"] = reference_arch
                reference_plan = CompilePlan.from_dict(
                    reference_dict, source="agentic-vla")
                problems = reference_plan.validate()
                if problems:
                    raise RuntimeError(
                        f"matched full-chunk horizon reference is illegal: {problems}")
                horizon_reference_measurement = measure_arm(
                    policy, synthetic, plan=reference_plan,
                    reps=args.reps, warmup=args.warmup)
                measurement = measure_arm(
                    policy, synthetic, plan=plan,
                    reps=args.reps, warmup=args.warmup)
                horizon_measurement = measurement
                measurements_by_fingerprint[plan.execution_fingerprint()] = measurement
                horizon = int(plan.architecture["executed_horizon_steps"])
                diff = (
                    measurement["output"][:, :horizon].float()
                    - horizon_reference_measurement["output"][:, :horizon].float()
                ).abs()
                max_abs_diff = float(diff.max())
                result["arms"]["FlowSpec_executed_horizon_reference"] = {
                    k: horizon_reference_measurement[k] for k in (
                        "p50_gpu_ms", "p90_gpu_ms", "p50_wall_ms", "p90_wall_ms"
                    )
                }
                result["arms"]["FlowSpec_executed_horizon_reference"][
                    "cross_step_expert_kv_cache"] = (
                        horizon_reference_measurement["compiler_report"].get(
                            "cross_step_expert_kv_cache"))
                result["arms"]["FlowSpec_executed_horizon"] = {
                    k: measurement[k] for k in (
                        "p50_gpu_ms", "p90_gpu_ms", "p50_wall_ms", "p90_wall_ms"
                    )
                }
                result["arms"]["FlowSpec_executed_horizon"].update({
                    "matched_prefix_max_abs_diff": max_abs_diff,
                    "controller_horizon": horizon,
                    "output_shape": list(measurement["output"].shape),
                    "matched_reference_shape": list(
                        horizon_reference_measurement["output"].shape),
                    "compiler_report": measurement["compiler_report"].get(
                        "executed_horizon"),
                    "cross_step_expert_kv_cache": (
                        measurement["compiler_report"].get(
                            "cross_step_expert_kv_cache")),
                    "vla_passes": measurement["compiler_report"].get("vla_passes", []),
                })
                save()
                return {
                    "p50": measurement["p50_wall_ms"],
                    "p95": measurement["p90_wall_ms"],
                    "finite": bool(torch.isfinite(measurement["output"]).all()),
                    "max_abs_diff": max_abs_diff,
                    "comparison_scope": "controller_executed_prefix",
                    "output_shape": list(measurement["output"].shape),
                    "compared_shape": list(
                        measurement["output"][:, :horizon].shape),
                    "compiler_report": measurement["compiler_report"],
                }

            measurement = measure_arm(
                policy, synthetic, plan=plan, reps=args.reps, warmup=args.warmup)
            measurements_by_fingerprint[plan.execution_fingerprint()] = measurement
            measured[key] = measurement
            if candidate.name in ("baseline", "vla_full_loop_euler"):
                baseline_outputs[scope] = measurement["output"]
                max_abs_diff = 0.0
            else:
                baseline_output = baseline_outputs.get(scope)
                if baseline_output is None:
                    raise RuntimeError(
                        f"Agent evaluated {key} before the matching {scope} baseline")
                max_abs_diff = float(
                    (measurement["output"].float() - baseline_output.float()).abs().max())
            return {
                "p50": measurement["p50_wall_ms"],
                "p95": measurement["p90_wall_ms"],
                "finite": bool(torch.isfinite(measurement["output"]).all()),
                "max_abs_diff": max_abs_diff,
                "compiler_report": measurement["compiler_report"],
            }

        planner_init_error = None
        try:
            from ai_compiler.llm_planner import planner_from_env
            llm_planner = planner_from_env()
        except Exception as exc:
            llm_planner = None
            planner_init_error = f"{type(exc).__name__}: {str(exc)[:300]}"
        agent = VLAAgenticCompiler(architecture_facts, base, planner=llm_planner, correctness_gate=args.tol)
        # Include both VLA-specific action-prefix candidates in every run;
        # otherwise the default budget stops immediately before the main result.
        agent_result = agent.run(evaluate, budget=10)
        result["agent_run"] = {
            "planner_status": agent_result.get("planner_status"),
            "best_candidate": agent_result.get("best_candidate"),
            "best_p50_ms": agent_result.get("best_p50_ms"),
            "evaluations": [
                {
                    "candidate": row.get("candidate"),
                    "status": row.get("status"),
                    "error": row.get("error"),
                    "p50_ms": row.get("p50"),
                    "p95_ms": row.get("p95"),
                    "correct": row.get("correct"),
                    "max_abs_diff": row.get("max_abs_diff"),
                }
                for row in agent_result.get("evaluations", [])
            ],
        }
        save()
        baseline = measured.get("baseline")
        full_loop_baseline = measured.get("vla_full_loop_euler")
        fused = measured.get("vla_action_head_euler_fusion")
        full_loop_fused = measured.get("vla_action_head_euler_fusion_full_loop")
        evaluations = {
            row["candidate"]: row for row in agent_result.get("evaluations", [])
        }
        baseline_eval = evaluations.get("baseline")
        fused_eval = evaluations.get("vla_action_head_euler_fusion_full_loop")
        best_name = agent_result.get("best_candidate")
        best_eval = evaluations.get(best_name)
        best_candidate = agent.by_name.get(best_name)
        best_measurement = (
            measurements_by_fingerprint.get(
                best_candidate.plan.execution_fingerprint())
            if best_candidate is not None else None
        )

        def save_arm(name, measurement, candidate_name=None):
            arm = dict(result["arms"].get(name, {}))
            if measurement is not None:
                arm.update({
                    k: measurement[k] for k in (
                        "p50_gpu_ms", "p90_gpu_ms", "p50_wall_ms", "p90_wall_ms"
                    )
                })
            else:
                row = evaluations.get(candidate_name, {})
                arm.update({
                    "status": row.get("status", "not_evaluated"),
                    "error": row.get("error", "candidate did not produce a measurement"),
                })
            result["arms"][name] = arm

        save_arm("FlowSpec_B1_per_unit", baseline, "baseline")
        save_arm("FlowSpec_AEEF_per_unit", fused, "vla_action_head_euler_fusion")
        save_arm("FlowSpec_full_loop", full_loop_baseline, "vla_full_loop_euler")
        save_arm(
            "FlowSpec_full_loop_AEEF", full_loop_fused,
            "vla_action_head_euler_fusion_full_loop",
        )
        save_arm(
            "FlowSpec_executed_horizon", horizon_measurement,
            "vla_executed_horizon",
        )
        save_arm(
            "FlowSpec_executed_horizon_reference", horizon_reference_measurement,
            "vla_executed_horizon",
        )

        pass_applied = bool(
            full_loop_fused is not None
            and full_loop_fused["compiler_report"].get(
                "action_head_euler_fusion", {}).get("enabled")
            and full_loop_fused["compiler_report"].get(
                "action_head_euler_fusion", {}).get("custom_op_captured")
            and any(
                row.get("name") == "action_head_euler_fusion" and row.get("legal")
                for row in full_loop_fused["compiler_report"].get("vla_passes", [])
            )
        )
        max_diff = (
            float((
                full_loop_fused["output"].float()
                - full_loop_baseline["output"].float()
            ).abs().max())
            if full_loop_fused is not None and full_loop_baseline is not None
            else (
                fused_eval.get("max_abs_diff")
                if fused_eval is not None else None
            )
        )
        if full_loop_fused is not None:
            result["arms"]["FlowSpec_full_loop_AEEF"]["pass_applied"] = pass_applied
            result["arms"]["FlowSpec_full_loop_AEEF"]["compiler_report"] = (
                full_loop_fused["compiler_report"].get("action_head_euler_fusion"))

        result["agent"] = {
            "architecture_facts": architecture_facts,
            "planner_status": agent_result.get("planner_status"),
            "planner_init_error": planner_init_error,
            "best_candidate": agent_result.get("best_candidate"),
            "best_p50_ms": agent_result.get("best_p50_ms"),
            "decisions": agent_result.get("decisions", []),
            "evaluations": [
                {
                    "candidate": row["candidate"],
                    "status": row.get("status"),
                    "error": row.get("error"),
                    "p50_ms": row.get("p50"),
                    "p95_ms": row.get("p95"),
                    "correct": row.get("correct"),
                    "compiler_report": row.get("compiler_report"),
                    "speedup_vs_baseline_percent": safe_speedup_percent(
                        baseline_eval.get("p50") if baseline_eval else None,
                        row.get("p50"),
                    ),
                }
                for row in agent_result.get("evaluations", [])
            ],
        }

        best_p50 = (
            best_measurement.get("p50_wall_ms")
            if best_measurement is not None else None
        )
        cpp_p50 = cpp.get("p50_ms")
        comparison = {
            "agent_best_candidate": best_name,
            "agent_best_correct": bool(best_eval and best_eval.get("correct")),
            "agent_best_max_abs_diff": (
                best_eval.get("max_abs_diff") if best_eval else None
            ),
            "agent_best_p50_wall_ms": best_p50,
            "correctness_gate_pass": bool(best_eval and best_eval.get("correct")),
            "performance_gate_pass": bool(
                best_p50 is not None and cpp_p50 is not None
                and float(best_p50) < float(cpp_p50)
            ),
            "tolerance": args.tol,
        }
        comparison["agent_best_speedup_vs_vla_cpp_p50_percent"] = (
            safe_speedup_percent(cpp_p50, best_p50)
        )
        if baseline is not None:
            comparison["B1_per_unit_speedup_vs_vla_cpp_p50_percent"] = (
                safe_speedup_percent(cpp_p50, baseline.get("p50_wall_ms"))
            )
            comparison["B1_speedup_vs_eager_wall_percent"] = (
                safe_speedup_percent(
                    eager.get("p50_wall_ms") if eager else None,
                    baseline.get("p50_wall_ms"),
                )
            )
        if full_loop_baseline is not None:
            comparison["full_loop_speedup_vs_vla_cpp_p50_percent"] = (
                safe_speedup_percent(
                    cpp_p50, full_loop_baseline.get("p50_wall_ms"))
            )
        if full_loop_fused is not None:
            comparison["full_loop_AEEF_speedup_vs_vla_cpp_p50_percent"] = (
                safe_speedup_percent(
                    cpp_p50, full_loop_fused.get("p50_wall_ms"))
            )
        if baseline is not None and fused is not None:
            comparison["AEEF_per_unit_incremental_vs_B1_percent"] = (
                safe_speedup_percent(
                    baseline.get("p50_wall_ms"), fused.get("p50_wall_ms"))
            )
        if full_loop_baseline is not None and full_loop_fused is not None:
            comparison["AEEF_full_loop_incremental_vs_full_loop_percent"] = (
                safe_speedup_percent(
                    full_loop_baseline.get("p50_wall_ms"),
                    full_loop_fused.get("p50_wall_ms"),
                )
            )
        if horizon_measurement is not None and horizon_reference_measurement is not None:
            comparison["executed_horizon_incremental_vs_matched_reference_percent"] = (
                safe_speedup_percent(
                    horizon_reference_measurement.get("p50_wall_ms"),
                    horizon_measurement.get("p50_wall_ms"),
                )
            )
            comparison["executed_horizon_prefix_max_abs_diff"] = (
                result["arms"]["FlowSpec_executed_horizon"].get(
                    "matched_prefix_max_abs_diff")
            )
        result["comparison"] = comparison
        result["status"] = (
            "PASS" if (
                comparison["correctness_gate_pass"]
                and comparison["performance_gate_pass"]
            ) else "FAIL"
        )
        save()

    print(json.dumps({
        "status": result["status"],
        "external_vla_cpp": cpp,
        "arms": result["arms"],
        "comparison": result["comparison"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
