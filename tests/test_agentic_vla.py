"""CPU tests for the focused VLA-aware autonomous compiler agent."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ai_compiler.agentic import VLAAgenticCompiler
from ai_compiler.plan import CompilePlan
from ai_compiler.ai_strategy import parse_plan


def _baseline():
    return CompilePlan.from_dict({
        "cache": "static_cache",
        "prefill": {"compile": True, "mode": "default", "scope": "prefill"},
        "denoise": {
            "compile": True, "mode": "reduce-overhead",
            "cudagraph": True, "granularity": 1,
            "cudagraph_scope": "per-unit",
        },
        "graph_passes": [],
    })


def _facts():
    return {
        "flow_matching_steps": 10,
        "action_chunk_tokens": 50,
        "controller_horizon": 50,
        "action_hidden": 720,
        "action_time_mlp": {
            "partial_eval_eligible": True,
            "estimated_linear_flop_reduction": 0.3285,
            "action_suffix_linear_macs_saved_per_chunk": 259_200_000,
        },
        "cross_step_kv_cache_eligible": False,
        "vision_gemm_available": True,
    }


def _compiler_report(plan, *, cache_populated=True):
    report = {
        "vla_passes": [
            {"name": name, "legal": True} for name in plan.vla_optimizations
        ],
        "kernel_tier": {
            "tier": plan.kernel_tier,
            "patched": int(plan.kernel_tier.startswith("triton_vla")),
        },
    }
    if plan.architecture.get("finite_step_action") == "affine":
        report["finite_step_action"] = {
            "enabled": True,
            "runtime_timestep_index_lookup": True,
            "action_input_projection_preserved": True,
            "time_branch_precomputed": True,
            "solver_steps_preserved": True,
            "full_action_chunk_preserved": True,
            "weights_changed": False,
            "steps": 10,
            "controller_horizon": 50,
            "action_suffix_linear_macs_saved_per_chunk": 259_200_000,
        }
    if "cross_step_expert_kv_cache" in plan.vla_optimizations:
        report["cross_step_expert_kv_cache"] = {
            "enabled": True,
            "runtime_populated": cache_populated,
            "n_cached_layers": 2 if cache_populated else 0,
        }
    return report


def test_default_agent_search_is_small_and_vla_specific():
    agent = VLAAgenticCompiler(_facts(), _baseline())
    names = {candidate.name for candidate in agent.candidates}
    assert names == {
        "baseline",
        "vla_action_gemm",
        "vla_finite_step_action",
        "vla_action_gemm+finite_step_action",
    }
    assert agent.by_name["vla_finite_step_action"].plan.architecture[
        "finite_step_action"
    ] == "affine"
    assert all(not candidate.plan.validate() for candidate in agent.candidates)
    assert all(not candidate.plan.autotune_pin for candidate in agent.candidates)


def test_agent_feedback_selects_the_measured_action_gemm_fsape_interaction():
    agent = VLAAgenticCompiler(_facts(), _baseline())
    synthetic = {
        "baseline": (20.0, 0.0),
        "vla_action_gemm": (18.0, 0.001),
        "vla_finite_step_action": (19.0, 0.001),
        "vla_action_gemm+finite_step_action": (17.8, 0.001),
    }

    def evaluator(plan):
        candidate = next(c for c in agent.candidates if c.plan is plan)
        p50, diff = synthetic[candidate.name]
        return {
            "p50": p50,
            "p95": p50 + 1,
            "finite": True,
            "max_abs_diff": diff,
            "comparison_scope": "full_chunk",
            "compiler_report": _compiler_report(plan),
        }

    result = agent.run(evaluator, budget=4)
    assert [row["candidate"] for row in result["evaluations"]] == [
        "baseline",
        "vla_action_gemm",
        "vla_finite_step_action",
        "vla_action_gemm+finite_step_action",
    ]
    assert result["best_candidate"] == "vla_action_gemm+finite_step_action"
    assert result["best_p50_ms"] == 17.8


def test_agent_rejects_numerically_invalid_action_kernel():
    facts = dict(_facts())
    facts["action_time_mlp"]["partial_eval_eligible"] = False
    agent = VLAAgenticCompiler(facts, _baseline())

    def evaluator(plan):
        is_action = plan.kernel_tier.startswith("triton_vla")
        return {
            "p50": 10.0 if is_action else 20.0,
            "finite": True,
            "max_abs_diff": 0.5 if is_action else 0.0,
            "compiler_report": _compiler_report(plan),
        }

    result = agent.run(evaluator, budget=2)
    assert result["best_candidate"] == "baseline"
    assert result["evaluations"][1]["correct"] is False


def test_cross_step_cache_is_only_generated_for_eligible_vla_structure():
    facts = dict(_facts())
    facts["cross_step_kv_cache_eligible"] = True
    facts["cross_attention_expert_layers"] = [2, 6, 10, 14]
    baseline = _baseline()
    baseline.graph_passes = ["per_request_licm", "fuse_shared_input_linears"]
    agent = VLAAgenticCompiler(facts, baseline)
    assert "cross_step_expert_kv_cache" in agent.by_name
    assert "vla_action_gemm+cross_step_expert_kv_cache" in agent.by_name

    cache_plan = agent.by_name["cross_step_expert_kv_cache"].plan
    assert cache_plan.vla_optimizations == ["cross_step_expert_kv_cache"]
    assert "per_request_licm" in cache_plan.graph_passes
    assert cache_plan.licm.hoist_chains is False
    assert "fuse_shared_input_linears" in cache_plan.graph_passes
    assert not cache_plan.validate()

    facts["cross_step_kv_cache_eligible"] = False
    agent_without_cross = VLAAgenticCompiler(facts, _baseline())
    assert "cross_step_expert_kv_cache" not in agent_without_cross.by_name


def test_agent_rejects_cross_step_cache_when_runtime_cache_was_not_populated():
    facts = dict(_facts())
    facts["action_time_mlp"]["partial_eval_eligible"] = False
    facts["cross_step_kv_cache_eligible"] = True
    agent = VLAAgenticCompiler(facts, _baseline())

    def evaluator(plan):
        return {
            "p50": 10.0,
            "finite": True,
            "max_abs_diff": 0.0,
            "compiler_report": _compiler_report(plan, cache_populated=False),
        }

    result = agent.run(evaluator, budget=3)
    cache_eval = next(
        row for row in result["evaluations"]
        if row["candidate"] == "cross_step_expert_kv_cache"
    )
    assert cache_eval["correct"] is False


def test_agent_measures_cross_step_cache_and_its_action_gemm_interaction():
    facts = dict(_facts())
    facts["action_time_mlp"]["partial_eval_eligible"] = False
    facts["cross_step_kv_cache_eligible"] = True
    facts["cross_attention_expert_layers"] = [1, 3]
    agent = VLAAgenticCompiler(facts, _baseline())
    values = {
        "baseline": 20.0,
        "vla_action_gemm": 18.0,
        "cross_step_expert_kv_cache": 20.1,
        "vla_action_gemm+cross_step_expert_kv_cache": 15.0,
    }

    def evaluator(plan):
        candidate = next(c for c in agent.candidates if c.plan is plan)
        return {
            "p50": values[candidate.name],
            "finite": True,
            "max_abs_diff": 0.001,
            "comparison_scope": "full_chunk",
            "compiler_report": _compiler_report(plan),
        }

    result = agent.run(evaluator, budget=4)
    assert [row["candidate"] for row in result["evaluations"]] == [
        "baseline",
        "vla_action_gemm",
        "cross_step_expert_kv_cache",
        "vla_action_gemm+cross_step_expert_kv_cache",
    ]
    assert result["best_candidate"] == "vla_action_gemm+cross_step_expert_kv_cache"


def test_plan_roundtrip_carries_vla_pass():
    plan = _baseline()
    plan.vla_optimizations = ["action_time_partial_eval"]
    restored = CompilePlan.from_dict(plan.to_dict())
    assert restored.vla_optimizations == ["action_time_partial_eval"]
    assert restored.execution_fingerprint() == plan.execution_fingerprint()
    restored.vla_optimizations = ["made_up"]
    assert any("unregistered vla_optimizations" in item for item in restored.validate())


def test_ai_vla_arm_accepts_vla_kernel_lowerings_and_semantic_passes():
    plan = parse_plan(
        {
            "kernel_tier": "triton_vla_action",
            "vla_optimizations": ["action_time_partial_eval"],
        },
        "ai-vla",
        _baseline(),
    )
    assert plan.kernel_tier == "triton_vla_action"
    assert plan.vla_optimizations == ["action_time_partial_eval"]
    try:
        parse_plan({"kernel_tier": "triton_vision"}, "ai-vla", _baseline())
        raise AssertionError("ai-vla must reject generic vision-only kernel tiers")
    except ValueError as exc:
        assert "VLA-specific" in str(exc)


def test_agent_prefers_simpler_plan_within_noise_band():
    agent = VLAAgenticCompiler(_facts(), _baseline())
    values = {
        "baseline": 20.0,
        "vla_action_gemm": 18.0,
        "vla_finite_step_action": 18.5,
        "vla_action_gemm+finite_step_action": 17.95,
    }

    def evaluator(plan):
        candidate = next(c for c in agent.candidates if c.plan is plan)
        return {
            "p50": values[candidate.name],
            "p95": values[candidate.name] + 1,
            "finite": True,
            "max_abs_diff": 0.001,
            "comparison_scope": "full_chunk",
            "compiler_report": _compiler_report(plan),
        }

    result = agent.run(evaluator, budget=4)
    assert result["best_candidate"] == "vla_action_gemm"
    assert result["selection_policy"]["near_tie_relative_tolerance"] == 0.005


def test_agent_never_truncates_the_full_action_chunk():
    facts = dict(_facts())
    facts["controller_horizon"] = 10
    agent = VLAAgenticCompiler(facts, _baseline())
    names = {candidate.name for candidate in agent.candidates}
    assert "vla_executed_horizon" not in names
    assert "vla_finite_step_action" in names
    assert "vla_action_gemm+finite_step_action" in names


def test_agent_accepts_finite_step_specialization_only_with_full_chunk_proof():
    facts = dict(_facts())
    facts["controller_horizon"] = 10
    facts["action_chunk_tokens"] = 10
    facts["vision_gemm_available"] = False
    agent = VLAAgenticCompiler(facts, _baseline())

    def evaluator(plan):
        candidate = next(c for c in agent.candidates if c.plan is plan)
        report = _compiler_report(plan)
        if candidate.name == "vla_finite_step_action":
            report["finite_step_action"]["controller_horizon"] = 10
        if candidate.name == "vla_action_gemm+finite_step_action":
            report["finite_step_action"]["controller_horizon"] = 10
        return {
            "p50": {
                "baseline": 20.0,
                "vla_action_gemm": 18.0,
                "vla_finite_step_action": 16.5,
                "vla_action_gemm+finite_step_action": 16.0,
            }[candidate.name],
            "finite": True,
            "max_abs_diff": 0.001,
            "comparison_scope": "full_chunk",
            "compiler_report": report,
        }

    result = agent.run(evaluator, budget=3)
    fsape = next(
        row for row in result["evaluations"]
        if row["candidate"] == "vla_finite_step_action"
    )
    assert fsape["correct"] is True
    assert fsape["comparison_scope"] == "full_chunk"
    assert result["best_candidate"] == "vla_finite_step_action"


def test_agent_rejects_finite_step_specialization_with_prefix_only_proof():
    facts = dict(_facts())
    facts["controller_horizon"] = 10
    facts["action_chunk_tokens"] = 10
    facts["vision_gemm_available"] = False
    agent = VLAAgenticCompiler(facts, _baseline())

    def evaluator(plan):
        candidate = next(c for c in agent.candidates if c.plan is plan)
        report = _compiler_report(plan)
        if candidate.name == "vla_finite_step_action":
            report["finite_step_action"]["controller_horizon"] = 10
        scope = (
            "controller_executed_prefix"
            if candidate.name == "vla_finite_step_action"
            else "full_chunk"
        )
        return {
            "p50": 16.0,
            "finite": True,
            "max_abs_diff": 0.001,
            "comparison_scope": scope,
            "compiler_report": report,
        }

    result = agent.run(evaluator, budget=3)
    fsape = next(
        row for row in result["evaluations"]
        if row["candidate"] == "vla_finite_step_action"
    )
    assert fsape["correct"] is False
    assert fsape["status"] == "pass_not_observed"


def test_agent_checkpoints_each_completed_round():
    facts = dict(_facts())
    facts["controller_horizon"] = 10
    facts["action_chunk_tokens"] = 10
    agent = VLAAgenticCompiler(facts, _baseline())
    snapshots = []

    def evaluator(plan):
        candidate = next(c for c in agent.candidates
                         if c.plan.execution_fingerprint() == plan.execution_fingerprint())
        report = _compiler_report(plan)
        if "finite_step_action" in report:
            report["finite_step_action"]["controller_horizon"] = 10
        return {
            "p50": {
                "baseline": 20.0,
                "vla_action_gemm": 19.0,
                "vla_finite_step_action": 18.0,
                "vla_action_gemm+finite_step_action": 17.0,
            }[candidate.name],
            "wall_p50_ms": {
                "baseline": 20.0,
                "vla_action_gemm": 19.0,
                "vla_finite_step_action": 18.0,
                "vla_action_gemm+finite_step_action": 17.0,
            }[candidate.name],
            "p50_gpu_ms": {
                "baseline": 18.0,
                "vla_action_gemm": 17.0,
                "vla_finite_step_action": 17.9,
                "vla_action_gemm+finite_step_action": 16.8,
            }[candidate.name],
            "p95_gpu_ms": 19.0,
            "per_rep_p50_gpu_ms": [18.0, 18.1, 17.9],
            "finite": True,
            "max_abs_diff": 0.0,
            "comparison_scope": "full_chunk",
            "compiler_report": report,
        }

    result = agent.run(evaluator, budget=3, on_round=snapshots.append)
    assert len(snapshots) == 3
    assert [len(snapshot["evaluations"]) for snapshot in snapshots] == [1, 2, 3]
    assert all(snapshot["status"] == "RUNNING" for snapshot in snapshots)
    assert result["best_candidate"] == "vla_finite_step_action"
    assert result["evaluations"][0]["p50_gpu_ms"] == 18.0
    assert result["evaluations"][0]["wall_p50_ms"] == 20.0
    assert result["evaluations"][0]["per_rep_p50_gpu_ms"] == [18.0, 18.1, 17.9]
    assert snapshots[-1]["best_p50_gpu_ms"] == 17.9


def test_agent_accepts_action_time_fusion_only_with_tuning_and_export_proof():
    facts = dict(_facts())
    facts["batch_size"] = 1
    facts["action_time_mlp"]["fused_kernel_eligible"] = True
    agent = VLAAgenticCompiler(facts, _baseline())
    assert "vla_action_time_fused" in agent.by_name

    def evaluator(plan):
        candidate = next(c for c in agent.candidates if c.plan is plan)
        report = _compiler_report(plan)
        if candidate.name == "vla_action_time_fused":
            report["vla_action_time_fused"] = {
                "n_patched": 1,
                "batch_size": 1,
                "patched": [{"shared_time_proven_by_export": True, "shape_proven_by_export": True, "dtype_proven_by_export": True, "action_dtype": "torch.float32", "time_dtype": "torch.float32", "weight_dtype": "torch.float32", "bias_dtype": "torch.float32"}],
                "tuning": {"used": True, "dtype": "torch.float32"},
            }
        return {
            "p50": 15.0 if candidate.name == "vla_action_time_fused" else 20.0,
            "finite": True,
            "max_abs_diff": 0.001,
            "comparison_scope": "full_chunk",
            "compiler_report": report,
        }

    result = agent.run(evaluator, budget=3)
    fused = next(
        row for row in result["evaluations"]
        if row["candidate"] == "vla_action_time_fused"
    )
    assert fused["correct"] is True
    assert result["best_candidate"] == "vla_action_time_fused"


def test_agent_rejects_action_time_fusion_without_tuned_runtime_dispatch():
    facts = dict(_facts())
    facts["batch_size"] = 1
    facts["action_time_mlp"]["fused_kernel_eligible"] = True
    agent = VLAAgenticCompiler(facts, _baseline())

    def evaluator(plan):
        candidate = next(c for c in agent.candidates if c.plan is plan)
        report = _compiler_report(plan)
        if candidate.name == "vla_action_time_fused":
            report["vla_action_time_fused"] = {
                "n_patched": 1,
                "batch_size": 1,
                "patched": [{"shared_time_proven_by_export": True, "shape_proven_by_export": True, "dtype_proven_by_export": True, "action_dtype": "torch.float32", "time_dtype": "torch.float32", "weight_dtype": "torch.float32", "bias_dtype": "torch.float32"}],
                "tuning": {"used": False, "dtype": "torch.float32"},
            }
        return {
            "p50": 10.0,
            "finite": True,
            "max_abs_diff": 0.001,
            "comparison_scope": "full_chunk",
            "compiler_report": report,
        }

    result = agent.run(evaluator, budget=3)
    fused = next(
        row for row in result["evaluations"]
        if row["candidate"] == "vla_action_time_fused"
    )
    assert fused["correct"] is False
    assert fused["status"] == "pass_not_observed"
