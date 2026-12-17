"""Paired 5090 replay for causal action-horizon slicing in SmolVLA.

B4: full-chunk reference with exact VLM-prefix replay and compiled grouped
preheader, using the same frozen checkpoint and recorded inputs.
B5(H): the same plan, but specialize action computation to H causal tokens.

The reference is the first controller-consumed action prefix from B4 on the
same observation and initial noise. All Euler steps and checkpoint weight
values are unchanged. Optional action-QKV FP32 is applied symmetrically to B4
and B5 and is recorded as a separate precision axis.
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
        files.extend(candidates if args.all_recorded else [candidates[i] for i in sorted(
            {0, len(candidates)//3, 2*len(candidates)//3, len(candidates)-1}
        )])
    return files


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--extra-replay", type=Path, action="append", default=[])
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--all-recorded", action="store_true")
    parser.add_argument("--no-request-region", action="store_true")
    parser.add_argument("--horizons", default="10")
    parser.add_argument("--tol", type=float, default=1e-4)
    parser.add_argument("--action-expert-fp32", action="store_true")
    parser.add_argument("--fp32-attention", action="store_true")
    parser.add_argument("--fp32-qkv", action="store_true")
    parser.add_argument("--fp32-qkv-accum", action="store_true")
    parser.add_argument("--preserve-qkv-shape", action="store_true")
    parser.add_argument("--preserve-attention-shape", action="store_true")
    parser.add_argument("--include-cross-step-cache", action="store_true")
    parser.add_argument("--fp32-qkv-layers", default="")
    parser.add_argument("--compare-native-qkv", action="store_true")
    parser.add_argument("--exact-vlm-prefix", action="store_true")
    parser.add_argument("--grouped-preheader", choices=("off", "eager", "compiled"), default="off")
    args = parser.parse_args()
    if args.fp32_qkv and args.fp32_qkv_accum:
        raise ValueError("--fp32-qkv and --fp32-qkv-accum are mutually exclusive")
    if args.fp32_qkv_layers and not (args.fp32_qkv or args.fp32_qkv_accum):
        raise ValueError("--fp32-qkv-layers requires --fp32-qkv or --fp32-qkv-accum")
    if args.preserve_attention_shape and not args.preserve_qkv_shape:
        raise ValueError("--preserve-attention-shape requires --preserve-qkv-shape")

    assert torch.cuda.is_available()
    assert "5090" in torch.cuda.get_device_name(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    files = load_samples(args)
    data = [torch.load(path, map_location="cpu", weights_only=False) for path in files]
    policy = SmolVLAPolicy.from_pretrained(args.policy).to("cuda").eval()
    policy.config.device = "cuda"
    model = policy.model
    if args.action_expert_fp32:
        model.vlm_with_expert.lm_expert.float()
    model.config.num_steps = 10
    policy.config.num_steps = 10
    full_chunk = int(model.config.chunk_size)
    original_horizon = int(policy.config.n_action_steps)
    horizons = [int(x) for x in args.horizons.split(",")]
    assert all(0 < h <= full_chunk for h in horizons)
    assert full_chunk == 50, f"expected chunk_size=50, got {full_chunk}"
    assert original_horizon == 10, f"expected execution horizon=10, got {original_horizon}"

    base = CompilePlan.from_dict(json.loads(args.plan.read_text()))
    base_arch = dict(base.architecture)
    if args.no_request_region:
        base_arch.pop("request_region", None)
    else:
        base_arch["request_region"] = "exact_layout"
    if args.fp32_attention:
        base_arch["action_attention_fp32"] = True
    if args.fp32_qkv:
        base_arch["action_qkv_fp32"] = True
    if args.fp32_qkv_accum:
        base_arch["action_qkv_fp32_accum"] = True
    if args.fp32_qkv or args.fp32_qkv_accum:
        if args.fp32_qkv_layers:
            base_arch["action_qkv_fp32_layers"] = [
                int(x) for x in args.fp32_qkv_layers.split(",") if x
            ]
    base_dict = base.to_dict()
    base_dict["architecture"] = base_arch
    base = CompilePlan.from_dict(base_dict)
    assert not base.validate(), base.validate()

    def get_inputs(i):
        item = data[i]
        batch = {
            k: v.to("cuda").clone() if torch.is_tensor(v) else copy.deepcopy(v)
            for k, v in item["batch"].items()
        }
        return batch, item["noise"].to("cuda").clone()

    def predict(i, timed=False):
        batch, noise = get_inputs(i)
        policy.reset()
        torch.cuda.synchronize()
        if not timed:
            return policy.predict_action_chunk(batch, noise=noise).detach().cpu().clone()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        wall = time.perf_counter()
        start.record()
        out = policy.predict_action_chunk(batch, noise=noise)
        end.record()
        torch.cuda.synchronize()
        return out.detach().cpu().clone(), float(start.elapsed_time(end)), (time.perf_counter()-wall)*1000

    def install_plan(plan):
        _, report, cleanup = execute_plan(
            policy, *get_inputs(0), plan, grouped_preheader=args.grouped_preheader
        )
        prefix_cleanup = None
        try:
            if args.exact_vlm_prefix:
                from ai_compiler.exact_prefix_graph import install_exact_prefix
                stats, prefix_cleanup = install_exact_prefix(model, "vlm")
                report["exact_prefix_graph"] = stats
            return report, cleanup, prefix_cleanup
        except Exception:
            if prefix_cleanup is not None:
                prefix_cleanup()
            cleanup()
            raise

    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "status": "RUNNING",
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "checkpoint": str(args.policy),
        "full_chunk": full_chunk,
        "controller_horizon": original_horizon,
        "solver_steps": int(model.config.num_steps),
        "action_expert_fp32": args.action_expert_fp32,
        "fp32_attention": args.fp32_attention,
        "fp32_qkv": args.fp32_qkv,
        "fp32_qkv_accum": args.fp32_qkv_accum,
        "preserve_qkv_shape": args.preserve_qkv_shape,
        "preserve_attention_shape": args.preserve_attention_shape,
        "include_cross_step_cache": args.include_cross_step_cache,
        "compare_native_qkv": args.compare_native_qkv,
        "fp32_qkv_layers": (
            [int(x) for x in args.fp32_qkv_layers.split(",") if x]
            if args.fp32_qkv_layers else None
        ),
        "exact_vlm_prefix": args.exact_vlm_prefix,
        "grouped_preheader": args.grouped_preheader,
        "action_expert_qkv_dtype": (
            "mixed_fp32_accum_bf16_out" if args.fp32_qkv_accum else
            "mixed_fp32_out" if args.fp32_qkv_layers else
            "torch.float32" if args.fp32_qkv else
            str(model.vlm_with_expert.lm_expert.layers[0].self_attn.q_proj.weight.dtype)
        ),
        "action_embedding_dtype": str(model.action_in_proj.weight.dtype),
        "tf32": {"matmul": False, "cudnn": False},
        "tolerance": args.tol,
        "samples": [
            {"path": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
            for p in files
        ],
        "arms": {},
    }

    def save():
        tmp = args.output.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, indent=2, allow_nan=False, default=str))
        tmp.replace(args.output)

    with torch.inference_mode():
        native_refs = None
        if args.compare_native_qkv:
            if not (args.fp32_qkv or args.fp32_qkv_accum):
                raise ValueError("--compare-native-qkv requires --fp32-qkv or --fp32-qkv-accum")
            native_arch = dict(base.architecture)
            native_arch.pop("action_qkv_fp32", None)
            native_arch.pop("action_qkv_fp32_accum", None)
            native_arch.pop("action_qkv_fp32_layers", None)
            native_arch.pop("executed_horizon_preserve_qkv_shape", None)
            native_plan_dict = base.to_dict()
            native_plan_dict["architecture"] = native_arch
            native_plan = CompilePlan.from_dict(native_plan_dict)
            assert not native_plan.validate(), native_plan.validate()
            _, native_cleanup, native_prefix_cleanup = install_plan(native_plan)
            try:
                native_refs = [predict(i) for i in range(len(data))]
            finally:
                if native_prefix_cleanup is not None:
                    native_prefix_cleanup()
                native_cleanup()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

        # Full-chunk exact B4 reference; the action prefix is the only output
        # consumed under the frozen 10-step LIBERO controller protocol.
        policy.config.n_action_steps = original_horizon
        ref_report, ref_cleanup, ref_prefix_cleanup = install_plan(base)
        try:
            refs = [predict(i) for i in range(len(data))]
            for i in range(min(10, len(data))):
                predict(i)
            ref_times = [predict(i, timed=True) for _ in range(3) for i in range(len(data))]
            baseline_pre = {
                "p50_gpu_ms": statistics.median([x[1] for x in ref_times]),
                "p95_gpu_ms": percentile([x[1] for x in ref_times], 0.95),
                "p50_wall_ms": statistics.median([x[2] for x in ref_times]),
                "p95_wall_ms": percentile([x[2] for x in ref_times], 0.95),
            }
        finally:
            if ref_prefix_cleanup is not None:
                ref_prefix_cleanup()
            ref_cleanup()
        assert all(x.shape[1] == full_chunk and torch.isfinite(x).all() for x in refs)
        if native_refs is not None:
            native_diffs = [(a.float() - n.float()).abs() for a, n in zip(refs, native_refs)]
            native_prefix_diffs = [d[:, :original_horizon] for d in native_diffs]
            native_sample_max = [float(d.max()) for d in native_prefix_diffs]
            native_all = torch.cat([d.flatten() for d in native_diffs])
            native_prefix_all = torch.cat([d.flatten() for d in native_prefix_diffs])
            result["native_qkv_full_reference_drift"] = {
                "samples": len(native_refs),
                "max_abs": max(float(d.max()) for d in native_diffs),
                "p99_abs": percentile(native_all.tolist(), 0.99),
                "mean_abs": float(native_all.mean()),
                "consumed_prefix_max_abs": max(native_sample_max),
                "consumed_prefix_p99_abs": percentile(native_prefix_all.tolist(), 0.99),
                "consumed_prefix_mean_abs": float(native_prefix_all.mean()),
                "prefix_pass_at_tolerance": sum(x <= args.tol for x in native_sample_max),
                "prefix_total": len(native_sample_max),
                "worst_samples": sorted(
                    [
                        {"sample": str(files[i]), "max_abs": native_sample_max[i]}
                        for i in range(len(files))
                    ],
                    key=lambda x: x["max_abs"],
                    reverse=True,
                )[:10],
            }

        baseline_arm_key = (
            "B4_strong_exact_vlm_grouped"
            if args.exact_vlm_prefix and args.grouped_preheader == "compiled"
            else "B4_verified_best_plan"
        )
        result["baseline_arm"] = baseline_arm_key
        result["arms"][baseline_arm_key] = {
            "samples": len(data),
            "output_chunk": full_chunk,
            "compile_report": ref_report,
            "baseline_pre": baseline_pre,
        }
        save()

        def replay_cache_arm(plan, arm_name, output_horizon, reference_outputs,
                             comparison_horizon):
            setup_start = time.perf_counter()
            torch.cuda.reset_peak_memory_stats()
            report, cleanup, prefix_cleanup = install_plan(plan)
            try:
                for i in range(min(10, len(data))):
                    predict(i)
                outputs = [predict(i) for i in range(len(data))]
                assert all(x.shape[1] == output_horizon for x in outputs), [
                    tuple(x.shape) for x in outputs[:3]
                ]
                errors = []
                details = []
                for index, (out, ref) in enumerate(zip(outputs, reference_outputs)):
                    diff = (
                        out[:, :comparison_horizon].float()
                        - ref[:, :comparison_horizon].float()
                    ).abs()
                    err = float(diff.max()) if torch.isfinite(diff).all() else float("inf")
                    errors.append(err)
                    details.append({
                        "sample": str(files[index]), "max_abs": err,
                        "argmax": [int(x) for x in torch.unravel_index(
                            diff.argmax(), diff.shape)],
                    })
                torch.cuda.reset_peak_memory_stats()
                times = [
                    predict(i, timed=True)
                    for _ in range(3) for i in range(len(data))
                ]
                gpu = [x[1] for x in times]
                wall = [x[2] for x in times]
                row = {
                    "samples": len(data),
                    "output_horizon": output_horizon,
                    "comparison_horizon": comparison_horizon,
                    "prefix_equivalence_pass": sum(e <= args.tol for e in errors),
                    "prefix_equivalence_total": len(errors),
                    "prefix_equivalence": all(e <= args.tol for e in errors),
                    "prefix_strict_pass_1e4": sum(e <= 1e-4 for e in errors),
                    "prefix_strict_total": len(errors),
                    "bit_exact_prefix": all(e == 0.0 for e in errors),
                    "prefix_max_abs": max(errors),
                    "prefix_p99_abs": percentile(errors, 0.99),
                    "worst_samples": sorted(
                        details, key=lambda x: x["max_abs"], reverse=True)[:10],
                    "p50_gpu_ms": statistics.median(gpu),
                    "p95_gpu_ms": percentile(gpu, 0.95),
                    "p50_wall_ms": statistics.median(wall),
                    "p95_wall_ms": percentile(wall, 0.95),
                    "peak_alloc_bytes": torch.cuda.max_memory_allocated(),
                    "setup_s": time.perf_counter() - setup_start,
                    "compile_report": report,
                    "cross_step_expert_kv_cache": report.get(
                        "cross_step_expert_kv_cache"),
                }
            finally:
                if prefix_cleanup is not None:
                    prefix_cleanup()
                cleanup()
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                policy.config.n_action_steps = original_horizon

            rollback_index = (output_horizon + 7) % len(data)
            rollback_report, rollback_cleanup, rollback_prefix_cleanup = install_plan(base)
            try:
                for i in range(min(10, len(data))):
                    predict(i)
                rollback = predict(rollback_index)
            finally:
                if rollback_prefix_cleanup is not None:
                    rollback_prefix_cleanup()
                rollback_cleanup()
                torch.cuda.synchronize()
            rollback_ref = refs[rollback_index]
            row["rollback_max_abs"] = float(
                (rollback.float() - rollback_ref.float()).abs().max())
            row["rollback_bit_exact"] = row["rollback_max_abs"] == 0.0
            row["rollback_compile_report"] = rollback_report
            result["arms"][arm_name] = row
            save()
            print(json.dumps({arm_name: row}, default=str), flush=True)
            return outputs, row

        cache_refs = None
        if args.include_cross_step_cache:
            cache_dict = base.to_dict()
            cache_dict["vla_optimizations"] = ["cross_step_expert_kv_cache"]
            cache_plan = CompilePlan.from_dict(cache_dict)
            assert not cache_plan.validate(), cache_plan.validate()
            cache_refs, cache_row = replay_cache_arm(
                cache_plan, "B6_cross_step_expert_kv_cache",
                full_chunk, refs, full_chunk)

        for horizon in horizons:
            assert horizon >= original_horizon, (
                f"compute horizon {horizon} must cover controller horizon {original_horizon}"
            )
            plan_dict = base.to_dict()
            plan_dict["architecture"] = {
                **base.architecture,
                "executed_horizon": "causal_truncate",
                "executed_horizon_steps": horizon,
                **({"executed_horizon_preserve_qkv_shape": True}
                   if args.preserve_qkv_shape else {}),
                **({"executed_horizon_preserve_attention_shape": True}
                   if args.preserve_attention_shape else {}),
            }
            plan = CompilePlan.from_dict(plan_dict)
            assert not plan.validate(), plan.validate()

            setup_start = time.perf_counter()
            first_batch, first_noise = get_inputs(0)
            torch.cuda.reset_peak_memory_stats()
            report, cleanup, prefix_cleanup = install_plan(plan)
            try:
                for i in range(min(10, len(data))):
                    predict(i)
                outs = [predict(i) for i in range(len(data))]
                assert all(x.shape[1] == horizon for x in outs), [
                    tuple(x.shape) for x in outs[:3]
                ]
                errors = []
                error_details = []
                for index, (out, ref) in enumerate(zip(outs, refs)):
                    if not torch.isfinite(out).all():
                        err = float("inf")
                        loc = [-1, -1, -1]
                    else:
                        diff = (
                            out[:, :original_horizon].float()
                            - ref[:, :original_horizon].float()
                        ).abs()
                        err = float(diff.max())
                        loc = [int(x) for x in torch.unravel_index(diff.argmax(), diff.shape)]
                    errors.append(err)
                    error_details.append({"sample": str(files[index]), "max_abs": err, "argmax": loc})
                torch.cuda.reset_peak_memory_stats()
                times = [predict(i, timed=True) for _ in range(3) for i in range(len(data))]
                gpu = [x[1] for x in times]
                wall = [x[2] for x in times]
                row = {
                    "samples": len(data),
                    "full_chunk": full_chunk,
                    "compute_horizon": horizon,
                    "controller_horizon": original_horizon,
                    "executed_horizon": horizon,
                    "action_token_reduction": 1.0 - horizon/full_chunk,
                    "causal_self_attention_pair_reduction": 1.0 - (horizon/full_chunk)**2,
                    "prefix_equivalence_pass": sum(e <= args.tol for e in errors),
                    "prefix_equivalence_total": len(errors),
                    "prefix_equivalence": all(e <= args.tol for e in errors),
                    "prefix_strict_pass_1e4": sum(e <= 1e-4 for e in errors),
                    "prefix_strict_total": len(errors),
                    "bit_exact_prefix": all(e == 0.0 for e in errors),
                    "prefix_max_abs": max(errors),
                    "prefix_p99_abs": percentile(errors, 0.99),
                    "worst_samples": sorted(error_details, key=lambda x: x["max_abs"], reverse=True)[:10],
                    "request_region_enabled": not args.no_request_region,
                    "p50_gpu_ms": statistics.median(gpu),
                    "p95_gpu_ms": percentile(gpu, 0.95),
                    "p50_wall_ms": statistics.median(wall),
                    "p95_wall_ms": percentile(wall, 0.95),
                    "peak_alloc_bytes": torch.cuda.max_memory_allocated(),
                    "setup_s": time.perf_counter() - setup_start,
                    "compile_report": report,
                }
                if native_refs is not None:
                    native_prefix_errors = [
                        float(
                            (out[:, :original_horizon].float()
                             - native_ref[:, :original_horizon].float()).abs().max()
                        )
                        for out, native_ref in zip(outs, native_refs)
                    ]
                    row["native_full_prefix_max_abs"] = max(native_prefix_errors)
                    row["native_full_prefix_p99_abs"] = percentile(native_prefix_errors, 0.99)
                    row["native_full_prefix_pass"] = sum(
                        e <= args.tol for e in native_prefix_errors
                    )
                    row["native_full_prefix_total"] = len(native_prefix_errors)
            finally:
                if prefix_cleanup is not None:
                    prefix_cleanup()
                cleanup()
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                policy.config.n_action_steps = original_horizon

            # Reinstall the exact B4 plan after B5 cleanup, then verify that
            # its compiled full-chunk output is restored. Comparing eager output
            # to a compiled B4 reference would conflate cleanup with kernel drift.
            rollback_index = (horizon + 7) % len(data)
            rollback_report, rollback_cleanup, rollback_prefix_cleanup = install_plan(base)
            try:
                for i in range(min(10, len(data))):
                    predict(i)
                rollback = predict(rollback_index)
            finally:
                if rollback_prefix_cleanup is not None:
                    rollback_prefix_cleanup()
                rollback_cleanup()
                torch.cuda.synchronize()
            rollback_ref = refs[rollback_index]
            row["rollback_max_abs"] = float((rollback.float() - rollback_ref.float()).abs().max())
            row["rollback_bit_exact"] = row["rollback_max_abs"] == 0.0
            row["rollback_compile_report"] = rollback_report
            result["arms"][f"B5_causal_slice_H{horizon}"] = row
            save()
            print(json.dumps({f"H{horizon}": row}, default=str), flush=True)

            if cache_refs is not None:
                cache_horizon_dict = base.to_dict()
                cache_horizon_dict["architecture"] = {
                    **base.architecture,
                    "executed_horizon": "causal_truncate",
                    "executed_horizon_steps": horizon,
                    **({"executed_horizon_preserve_qkv_shape": True}
                       if args.preserve_qkv_shape else {}),
                    **({"executed_horizon_preserve_attention_shape": True}
                       if args.preserve_attention_shape else {}),
                }
                cache_horizon_dict["vla_optimizations"] = [
                    "cross_step_expert_kv_cache"]
                cache_horizon_plan = CompilePlan.from_dict(cache_horizon_dict)
                assert not cache_horizon_plan.validate(), cache_horizon_plan.validate()
                replay_cache_arm(
                    cache_horizon_plan,
                    f"B7_causal_slice_plus_cross_step_cache_H{horizon}",
                    horizon, cache_refs, original_horizon)

    # Re-measure the verified B4 plan after B5 to control for clock / thermal
    # drift. Use the mean of pre/post medians as the paired reference.
    policy.config.n_action_steps = original_horizon
    _, cleanup, prefix_cleanup = install_plan(base)
    try:
        for i in range(min(10, len(data))):
            predict(i)
        times = [predict(i, timed=True) for _ in range(3) for i in range(len(data))]
        baseline_post = {
            "p50_gpu_ms": statistics.median([x[1] for x in times]),
            "p95_gpu_ms": percentile([x[1] for x in times], 0.95),
            "p50_wall_ms": statistics.median([x[2] for x in times]),
            "p95_wall_ms": percentile([x[2] for x in times], 0.95),
        }
    finally:
        if prefix_cleanup is not None:
            prefix_cleanup()
        cleanup()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    baseline = result["arms"][result["baseline_arm"]]
    baseline["baseline_post"] = baseline_post
    for metric in ("p50_gpu_ms", "p95_gpu_ms", "p50_wall_ms", "p95_wall_ms"):
        baseline[metric] = 0.5 * (
            baseline["baseline_pre"][metric] + baseline_post[metric]
        )

    result["incremental_vs_B4"] = {
        k: 1.0 - row["p50_gpu_ms"] / baseline["p50_gpu_ms"]
        for k, row in result["arms"].items()
        if k.startswith(("B5_", "B6_", "B7_"))
    }
    if "B6_cross_step_expert_kv_cache" in result["arms"]:
        cache_baseline = result["arms"]["B6_cross_step_expert_kv_cache"]
        result["incremental_vs_B6_cache"] = {
            k: 1.0 - row["p50_gpu_ms"] / cache_baseline["p50_gpu_ms"]
            for k, row in result["arms"].items() if k.startswith("B7_")
        }
    verified = [
        (name, row) for name, row in result["arms"].items()
        if name.startswith(("B5_", "B6_", "B7_"))
        and row.get("prefix_equivalence_pass") == row.get("prefix_equivalence_total")
        and row.get("rollback_bit_exact") is True
    ]
    if verified:
        name, row = min(verified, key=lambda item: item[1]["p50_gpu_ms"])
        result["best_verified_arm"] = {
            "arm": name,
            "p50_gpu_ms": row["p50_gpu_ms"],
            "p50_wall_ms": row["p50_wall_ms"],
            "speedup_vs_B4": result["incremental_vs_B4"].get(name),
            "prefix_max_abs": row["prefix_max_abs"],
        }
    else:
        result["best_verified_arm"] = None
    result["status"] = "COMPLETED"
    save()
    print(json.dumps({
        "incremental_vs_B4": result["incremental_vs_B4"],
        "incremental_vs_B6_cache": result.get("incremental_vs_B6_cache"),
        "best_verified_arm": result["best_verified_arm"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
