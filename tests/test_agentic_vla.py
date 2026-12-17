"""CPU tests for the VLA-aware autonomous compiler agent."""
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
        "denoise": {"compile": True, "mode": "reduce-overhead",
                    "cudagraph": True, "granularity": 1,
                    "cudagraph_scope": "per-unit"},
        "graph_passes": [],
    })


def _facts():
    return {
        "flow_matching_steps": 10,
        "action_chunk_tokens": 50,
        "controller_horizon": 50,
        "action_hidden": 16,
        "action_time_mlp": {
            "partial_eval_eligible": True,
            "estimated_linear_flop_reduction": 0.49,
        },
        "profile": {"denoise_share_of_e2e": 0.4},
        "vision_gemm_available": True,
    }


def test_candidate_plans_are_vla_specific_and_legal():
    agent = VLAAgenticCompiler(_facts(), _baseline())
    names = {c.name for c in agent.candidates}
    assert "vla_action_gemm" in names
    assert "vla_action_time_fused" in names
    assert "vla_finite_step_action" in names
    assert agent.by_name["vla_finite_step_action"].plan.architecture["finite_step_action"] == "affine"
    assert "vla_action_time_fused+grouped_5" in names
    assert "vla_vision_gemm" in names
    assert "vla_combined_gemm" in names
    assert "vla_action_gemm+grouped_5" in names
    assert "vla_combined_gemm+grouped_5" in names
    assert "action_projection_collapse" in names
    assert "vla_action_gemm+projection_collapse" in names
    assert "vla_action_gemm+projection_collapse+grouped_5" in names
    assert "vla_action_suffix_fused" in names
    assert "vla_action_suffix_fused+grouped_5" in names
    assert "action_time_partial_eval" in names
    assert all(not c.plan.validate() for c in agent.candidates)
    assert all(not c.plan.autotune_pin for c in agent.candidates)


def test_agent_feedback_changes_next_action():
    agent = VLAAgenticCompiler(_facts(), _baseline())
    synthetic = {
        "baseline": (20.0, 0.0),
        "vla_action_gemm": (18.0, 0.001),
        "vla_action_time_fused": (16.8, 0.001),
        "vla_finite_step_action": (15.5, 0.001),
        "vla_action_gemm+finite_step_action": (14.8, 0.001),
        "vla_vision_gemm": (19.0, 0.001),
        "vla_combined_gemm": (17.0, 0.001),
        "vla_action_gemm+grouped_5": (18.5, 0.002),
        "vla_action_time_fused+grouped_5": (16.0, 0.002),
        "vla_vision_gemm+grouped_5": (18.8, 0.002),
        "vla_combined_gemm+grouped_5": (16.0, 0.002),
        "action_projection_collapse": (17.0, 0.001),
        "action_time_partial_eval": (18.0, 0.001),
    }
    def evaluator(plan):
        name = next(c.name for c in agent.candidates
                    if c.plan is plan)
        p50, diff = synthetic[name]
        report = {"vla_passes": [
            {"name": opt, "legal": True} for opt in plan.vla_optimizations],
            "kernel_tier": {"tier": plan.kernel_tier,
                            "patched": 1 if plan.kernel_tier.startswith("triton_vla") else 0}}
        if "finite_step_action" in name:
            report["finite_step_action"] = {
                "enabled": True, "runtime_timestep_index_lookup": True,
                "action_input_projection_preserved": True,
                "time_branch_precomputed": True, "solver_steps_preserved": True,
                "full_action_chunk_preserved": True, "weights_changed": False,
                "steps": 10, "controller_horizon": 50,
            }
        return {"p50": p50, "p95": p50 + 1, "finite": True,
                "max_abs_diff": diff, "mae": diff / 2,
                "comparison_scope": "full_chunk",
                "compiler_report": report}
    result = agent.run(evaluator, budget=7)
    assert [x["candidate"] for x in result["evaluations"]] == [
        "baseline", "vla_action_gemm", "vla_finite_step_action",
        "vla_action_gemm+finite_step_action", "vla_action_time_fused",
        "vla_vision_gemm", "vla_combined_gemm"]
    assert result["best_candidate"] == "vla_action_gemm+finite_step_action"
    assert result["best_p50_ms"] == 14.8


def test_agent_rejects_numerically_invalid_candidate():
    facts = dict(_facts())
    facts["vision_gemm_available"] = False
    agent = VLAAgenticCompiler(facts, _baseline())
    def evaluator(plan):
        is_optimized = (bool(plan.vla_optimizations)
                        or plan.kernel_tier.startswith("triton_vla"))
        report = {"vla_passes": [
            {"name": name, "legal": True} for name in plan.vla_optimizations],
            "kernel_tier": {"patched": 1 if plan.kernel_tier.startswith("triton_vla") else 0}}
        return {"p50": 10.0 if is_optimized else 20.0,
                "finite": True, "max_abs_diff": 0.5 if is_optimized else 0.0,
                "compiler_report": report}
    result = agent.run(evaluator, budget=2)
    assert result["best_candidate"] == "baseline"
    assert result["evaluations"][1]["correct"] is False




def test_agent_adds_cross_denoise_kv_cache_only_for_vla_cross_attention():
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
    assert cache_plan.vla_optimizations == ["cross_step_expert_kv_cache"]
    assert "fuse_shared_input_linears" in cache_plan.graph_passes
    combo_plan = agent.by_name["vla_action_gemm+cross_step_expert_kv_cache"].plan
    assert "per_request_licm" in combo_plan.graph_passes
    assert combo_plan.licm.hoist_chains is False
    assert "fuse_shared_input_linears" in combo_plan.graph_passes
    assert "fuse_shared_input_linears" in combo_plan.graph_passes
    assert not cache_plan.validate()

    facts["cross_step_kv_cache_eligible"] = False
    agent_without_cross = VLAAgenticCompiler(facts, _baseline())
    assert "cross_step_expert_kv_cache" not in agent_without_cross.by_name



def test_agent_rejects_cross_step_cache_when_runtime_cache_was_not_populated():
    facts = dict(_facts())
    facts["cross_step_kv_cache_eligible"] = True
    facts["cross_attention_expert_layers"] = [1, 3]
    facts["action_time_mlp"]["partial_eval_eligible"] = False
    agent = VLAAgenticCompiler(facts, _baseline())

    def evaluator(plan):
        report = {
            "vla_passes": [{"name": "cross_step_expert_kv_cache", "legal": True}],
            "cross_step_expert_kv_cache": {
                "enabled": True, "runtime_populated": False,
                "n_cached_layers": 2},
        }
        return {"p50": 10.0, "finite": True, "max_abs_diff": 0.0,
                "compiler_report": report}

    result = agent.run(evaluator, budget=3)
    cache_eval = next(x for x in result["evaluations"]
                      if x["candidate"] == "cross_step_expert_kv_cache")
    assert cache_eval["correct"] is False



def test_agent_measures_cross_step_cache_and_its_action_gemm_interaction():
    facts = dict(_facts())
    facts["vision_gemm_available"] = False
    facts["cross_step_kv_cache_eligible"] = True
    facts["cross_attention_expert_layers"] = [1, 3]
    facts["action_time_mlp"]["partial_eval_eligible"] = False
    agent = VLAAgenticCompiler(facts, _baseline())
    values = {
        "baseline": 20.0,
        "vla_action_gemm": 18.0,
        # Cache alone can be neutral/slightly slower due one-time setup,
        # yet combine with the action GEMM schedule may still win.
        "cross_step_expert_kv_cache": 20.1,
        "vla_action_gemm+cross_step_expert_kv_cache": 15.0,
    }

    def evaluator(plan):
        candidate = next(c for c in agent.candidates
                         if c.plan is plan)
        report = {
            "vla_passes": [{"name": name, "legal": True}
                           for name in plan.vla_optimizations],
            "kernel_tier": {"patched": 1 if plan.kernel_tier.startswith("triton_vla") else 0},
            "cross_step_expert_kv_cache": {
                "enabled": True, "runtime_populated": True,
                "n_cached_layers": 2},
        }
        return {"p50": values[candidate.name], "finite": True,
                "max_abs_diff": 0.001, "compiler_report": report}

    result = agent.run(evaluator, budget=4)
    names = [x["candidate"] for x in result["evaluations"]]
    assert names == [
        "baseline", "vla_action_gemm", "cross_step_expert_kv_cache",
        "vla_action_gemm+cross_step_expert_kv_cache"]
    assert result["best_candidate"] == "vla_action_gemm+cross_step_expert_kv_cache"

def test_plan_roundtrip_carries_vla_pass():
    p = _baseline()
    p.vla_optimizations = ["action_time_partial_eval"]
    q = CompilePlan.from_dict(p.to_dict())
    assert q.vla_optimizations == ["action_time_partial_eval"]
    assert q.execution_fingerprint() == p.execution_fingerprint()
    q.vla_optimizations = ["made_up"]
    assert any("unregistered vla_optimizations" in x for x in q.validate())


def test_ai_vla_arm_accepts_vla_kernel_lowerings_and_semantic_passes():
    plan = parse_plan(
        {"kernel_tier": "triton_vla_action",
         "vla_optimizations": ["action_time_partial_eval"]},
        "ai-vla", _baseline())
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
        "vla_action_time_fused": 19.0,
        "vla_vision_gemm": 19.0,
        "vla_combined_gemm": 17.95,
    }
    def evaluator(plan):
        name = next(c.name for c in agent.candidates
                    if c.plan is plan)
        report = {"vla_passes": [
            {"name": opt, "legal": True} for opt in plan.vla_optimizations],
            "kernel_tier": {"patched": 1 if plan.kernel_tier.startswith("triton_vla") else 0}}
        return {"p50": values[name], "p95": values[name] + 1,
                "finite": True, "max_abs_diff": 0.001,
                "compiler_report": report}
    result = agent.run(evaluator, budget=5)
    assert result["best_candidate"] == "vla_action_gemm"
    assert result["selection_policy"]["near_tie_relative_tolerance"] == 0.005


def test_agent_discovers_controller_horizon_candidate_and_checks_proof():
    facts = dict(_facts())
    facts["controller_horizon"] = 10
    agent = VLAAgenticCompiler(facts, _baseline())
    horizon = agent.by_name["vla_executed_horizon"]
    assert horizon.plan.architecture["executed_horizon"] == "causal_truncate"
    assert horizon.plan.architecture["executed_horizon_steps"] == 10
    assert horizon.plan.architecture["executed_horizon_preserve_qkv_shape"] is True
    assert horizon.plan.attention_qk_dtype == "fp32"
    assert horizon.plan.prefill.compile is True
    assert not horizon.plan.validate()

    def evaluator(plan):
        report = {"executed_horizon": {
            "enabled": True, "causal_mask_verified": True,
            "executed_horizon": 10, "controller_horizon": 10,
            "solver_steps_preserved": 10,
            "removed_action_tokens_per_solver_step": 40,
            "rtc_enabled": False, "expert_weights_changed": False,
            "action_weights_changed": False}}
        return {"p50": 15.0 if plan.architecture.get("executed_horizon") else 20.0,
                "p95": 16.0, "finite": True, "max_abs_diff": 0.001,
                "comparison_scope": "controller_executed_prefix",
                "output_shape": [1, 10, 7], "compared_shape": [1, 10, 7],
                "compiler_report": report}
    result = agent.run(evaluator, budget=2)
    assert [r["candidate"] for r in result["evaluations"]] == [
        "baseline", "vla_executed_horizon"]
    assert result["evaluations"][1]["correct"] is True
    assert result["evaluations"][1]["comparison_scope"] == "controller_executed_prefix"
    assert result["best_candidate"] == "vla_executed_horizon"


def test_agent_rejects_horizon_without_causal_mask_proof():
    facts = dict(_facts())
    facts["controller_horizon"] = 10
    agent = VLAAgenticCompiler(facts, _baseline())
    def evaluator(plan):
        report = {"executed_horizon": {
            "enabled": True, "causal_mask_verified": False,
            "executed_horizon": 10, "controller_horizon": 10,
            "solver_steps_preserved": 10}}
        return {"p50": 10.0, "p95": 11.0, "finite": True,
                "max_abs_diff": 0.001, "compiler_report": report}
    result = agent.run(evaluator, budget=2)
    assert result["evaluations"][1]["correct"] is False
    assert result["best_candidate"] == "baseline"



def test_agent_explores_projection_collapse_gemm_interaction():
    facts = dict(_facts())
    facts["vision_gemm_available"] = False
    agent = VLAAgenticCompiler(facts, _baseline())
    values = {
        "baseline": (20.0, 0.0),
        "vla_action_gemm": (18.0, 0.001),
        "vla_finite_step_action": (19.0, 0.001),
        "vla_action_gemm+finite_step_action": (17.8, 0.001),
        "vla_action_time_fused": (18.5, 0.001),
        "vla_action_gemm+grouped_5": (18.2, 0.001),
        "action_projection_collapse": (19.9, 0.001),
        "vla_action_gemm+projection_collapse": (16.5, 0.002),
        "vla_action_suffix_fused": (16.6, 0.002),
        "vla_action_gemm+projection_collapse+grouped_5": (16.4, 0.002),
    }
    def evaluator(plan):
        candidate = next(c for c in agent.candidates
                         if c.plan is plan)
        p50, diff = values[candidate.name]
        report = {
            "vla_passes": [{"name": name, "legal": True}
                           for name in plan.vla_optimizations],
            "kernel_tier": {"patched": 1 if plan.kernel_tier.startswith("triton_vla") else 0},
        }
        if "finite_step_action" in candidate.name:
            report["finite_step_action"] = {
                "enabled": True, "runtime_timestep_index_lookup": True,
                "action_input_projection_preserved": True,
                "time_branch_precomputed": True, "solver_steps_preserved": True,
                "full_action_chunk_preserved": True, "weights_changed": False,
                "steps": 10, "controller_horizon": 50,
            }
        return {"p50": p50, "p95": p50 + 1, "finite": True,
                "max_abs_diff": diff, "comparison_scope": "full_chunk",
                "compiler_report": report}
    result = agent.run(evaluator, budget=10)
    names = [r["candidate"] for r in result["evaluations"]]
    assert "vla_action_gemm+projection_collapse" in names
    assert "vla_action_suffix_fused" in names
    assert "vla_action_gemm+projection_collapse+grouped_5" in names
    assert result["best_candidate"] == "vla_action_gemm+projection_collapse+grouped_5"


def test_agent_accepts_finite_step_specialization_only_with_full_chunk_proof():
    facts = dict(_facts())
    facts["controller_horizon"] = 10
    facts["action_chunk_tokens"] = 10
    facts["vision_gemm_available"] = False
    agent = VLAAgenticCompiler(facts, _baseline())

    def evaluator(plan):
        candidate = next(c for c in agent.candidates
                         if c.plan is plan)
        report = {
            "vla_passes": [],
            "kernel_tier": {"patched": 1 if plan.kernel_tier.startswith("triton_vla") else 0},
        }
        scope = "full_chunk"
        if candidate.name == "vla_finite_step_action":
            report["finite_step_action"] = {
                "enabled": True, "runtime_timestep_index_lookup": True,
                "action_input_projection_preserved": True,
                "time_branch_precomputed": True, "solver_steps_preserved": True,
                "full_action_chunk_preserved": True, "weights_changed": False,
                "steps": 10, "controller_horizon": 10,
            }
            scope = "full_chunk"
        return {
            "p50": {"baseline": 20.0, "vla_action_gemm": 18.0,
                    "vla_finite_step_action": 16.5}[candidate.name],
            "finite": True, "max_abs_diff": 0.001,
            "comparison_scope": scope, "compiler_report": report,
        }

    result = agent.run(evaluator, budget=3)
    fsape = next(x for x in result["evaluations"]
                 if x["candidate"] == "vla_finite_step_action")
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
        candidate = next(c for c in agent.candidates
                         if c.plan is plan)
        report = {"vla_passes": [], "kernel_tier": {"patched": 1}}
        scope = "full_chunk"
        if candidate.name == "vla_finite_step_action":
            report["finite_step_action"] = {
                "enabled": True, "runtime_timestep_index_lookup": True,
                "action_input_projection_preserved": True,
                "time_branch_precomputed": True, "solver_steps_preserved": True,
                "full_action_chunk_preserved": True, "weights_changed": False,
                "steps": 10, "controller_horizon": 10,
            }
            scope = "controller_executed_prefix"
        return {
            "p50": 16.0, "finite": True, "max_abs_diff": 0.001,
            "comparison_scope": scope, "compiler_report": report,
        }

    result = agent.run(evaluator, budget=3)
    fsape = next(x for x in result["evaluations"]
                 if x["candidate"] == "vla_finite_step_action")
    assert fsape["correct"] is False
    assert fsape["status"] == "pass_not_observed"


def test_agent_checkpoints_each_completed_round():
    facts = dict(_facts())
    facts["controller_horizon"] = 10
    facts["action_chunk_tokens"] = 10
    facts["vision_gemm_available"] = False
    facts["cross_step_kv_cache_eligible"] = False
    agent = VLAAgenticCompiler(facts, _baseline())
    snapshots = []

    def evaluator(plan):
        candidate = next(c for c in agent.candidates
                         if c.plan.execution_fingerprint() == plan.execution_fingerprint())
        report = {"vla_passes": [], "kernel_tier": {"patched": 1}}
        if candidate.name == "vla_finite_step_action":
            report["finite_step_action"] = {
                "enabled": True, "runtime_timestep_index_lookup": True,
                "action_input_projection_preserved": True,
                "time_branch_precomputed": True, "solver_steps_preserved": True,
                "full_action_chunk_preserved": True, "weights_changed": False,
                "steps": 10, "controller_horizon": 10,
            }
        return {
            "p50": {"baseline": 20.0, "vla_action_gemm": 19.0,
                    "vla_finite_step_action": 18.0}[candidate.name],
            "finite": True, "max_abs_diff": 0.0,
            "comparison_scope": "full_chunk", "compiler_report": report,
        }

    result = agent.run(evaluator, budget=3, on_round=snapshots.append)
    assert len(snapshots) == 3
    assert [len(s["evaluations"]) for s in snapshots] == [1, 2, 3]
    assert all(s["status"] == "RUNNING" for s in snapshots)
    assert result["best_candidate"] == "vla_finite_step_action"
