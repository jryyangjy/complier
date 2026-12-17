"""CPU tests for the VLA-aware autonomous compiler agent."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ai_compiler.agentic import VLAAgenticCompiler, analyze_vla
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
        "action_hidden": 16,
        "cross_attention_expert_layers": list(range(8, 16)),
        "action_time_mlp": {
            "partial_eval_eligible": True,
            "estimated_linear_flop_reduction": 0.49,
        },
        "profile": {"denoise_share_of_e2e": 0.4},
        "vision_gemm_available": True,
    }


def test_analyze_vla_gates_action_head_fusion_on_real_parameter_dtype():
    import torch
    from torch import nn
    from types import SimpleNamespace

    vision = SimpleNamespace(config=SimpleNamespace(
        model_type="siglip_vision_model",
        num_hidden_layers=1,
        hidden_size=8,
        patch_size=16,
    ))
    ve = SimpleNamespace(
        expert_hidden_size=8,
        config=SimpleNamespace(text_config=SimpleNamespace(hidden_size=4)),
        attention_mode="self",
        num_vlm_layers=2,
        num_expert_layers=2,
        self_attn_every_n_layers=0,
        lm_expert=nn.Sequential(nn.Linear(4, 8)),
        get_vlm_model=lambda: SimpleNamespace(vision_model=vision),
    )
    model = SimpleNamespace(
        vlm_with_expert=ve,
        action_time_mlp_in=nn.Linear(16, 8),
        action_in_proj=nn.Linear(7, 8),
        action_out_proj=nn.Linear(8, 7),
        training=False,
        rtc_processor=SimpleNamespace(is_debug_enabled=lambda: False),
        _rtc_enabled=lambda: False,
    )
    policy = SimpleNamespace(
        model=model,
        config=SimpleNamespace(
            max_action_dim=7,
            chunk_size=5,
            n_action_steps=3,
            num_steps=10,
            use_cache=False,
            image_features={"cam": torch.zeros(1, 3, 64, 64)},
        ),
    )

    facts = analyze_vla(policy)
    assert facts["action_head_euler_fusion_eligible"] is True
    # The compiler may receive the unwrapped VLAFlowMatching module directly.
    model.config = policy.config
    raw_model_facts = analyze_vla(model)
    assert raw_model_facts["action_head_euler_fusion_eligible"] is True
    assert facts["action_head"]["fp32_kernel_eligible"] is True
    assert facts["action_head"]["weight_dtype"] == "torch.float32"

    model.action_out_proj = nn.Linear(8, 7).to(dtype=torch.bfloat16)
    facts = analyze_vla(policy)
    assert facts["action_head_euler_fusion_eligible"] is False
    assert facts["action_head"]["fp32_kernel_eligible"] is False


def test_agent_builds_progressively_compact_causal_action_variants():
    facts = {
        **_facts(),
        "controller_horizon": 10,
        "cross_step_kv_cache_eligible": True,
    }
    agent = VLAAgenticCompiler(facts, _baseline())
    attention = agent.by_name["vla_executed_horizon_compact_attention"].plan
    compact = agent.by_name["vla_executed_horizon_compact_qkv_attention"].plan

    assert attention.architecture["executed_horizon_steps"] == 10
    assert attention.architecture["executed_horizon_preserve_qkv_shape"] is True
    assert attention.architecture["executed_horizon_preserve_attention_shape"] is False
    assert compact.architecture["executed_horizon_preserve_qkv_shape"] is False
    assert compact.architecture["executed_horizon_preserve_attention_shape"] is False
    assert compact.architecture["action_qkv_fp32_accum"] is True
    assert compact.architecture["action_attention_fp32"] is True
    assert not attention.validate()
    assert not compact.validate()

    agent.history.append({"candidate": "baseline", "correct": True, "p50": 20.0})
    candidate, _ = agent._next_candidate()
    assert candidate.name == "vla_executed_horizon"
    agent.history.append({"candidate": "vla_executed_horizon", "correct": True, "p50": 19.0})
    candidate, _ = agent._next_candidate()
    assert candidate.name == "vla_executed_horizon_compact_attention"
    agent.history.append({
        "candidate": "vla_executed_horizon_compact_attention",
        "correct": True, "p50": 18.0,
    })
    candidate, _ = agent._next_candidate()
    assert candidate.name == "vla_executed_horizon_compact_qkv_attention"


def test_candidate_plans_are_vla_specific_and_legal():
    agent = VLAAgenticCompiler(_facts(), _baseline())
    names = {c.name for c in agent.candidates}
    assert "vla_action_gemm" in names
    assert "vla_action_time_fused" in names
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


def test_agent_discovers_full_loop_aeef_as_separate_vla_candidate():
    facts = dict(_facts())
    facts["action_head_euler_fusion_eligible"] = True
    facts["action_head"] = {"hidden_width": 16, "action_dim": 7}
    agent = VLAAgenticCompiler(facts, _baseline())

    assert agent.by_name["vla_action_head_euler_fusion"].plan.denoise.cudagraph_scope == "per-unit"
    full_loop = agent.by_name["vla_full_loop_euler"].plan
    fused = agent.by_name["vla_action_head_euler_fusion_full_loop"].plan
    assert full_loop.denoise.cudagraph_scope == "full-loop"
    assert full_loop.denoise.granularity == 10
    assert fused.denoise.cudagraph_scope == "full-loop"
    assert fused.vla_optimizations == ["action_head_euler_fusion"]
    assert not full_loop.autotune_pin
    assert not full_loop.validate()
    assert not fused.validate()

    values = {
        "baseline": 20.0,
        "vla_action_gemm": 19.8,
        "vla_action_head_euler_fusion": 19.5,
        "vla_full_loop_euler": 15.0,
        "vla_action_head_euler_fusion_full_loop": 13.5,
    }

    def evaluator(plan):
        candidate = next(
            c for c in agent.candidates
            if c.plan.execution_fingerprint() == plan.execution_fingerprint())
        report = {
            "vla_passes": [
                {"name": name, "legal": True} for name in plan.vla_optimizations
            ],
            "action_head_euler_fusion": {
                "enabled": "action_head_euler_fusion" in plan.vla_optimizations,
                "custom_op_captured": plan.denoise.cudagraph_scope == "full-loop",
            },
        }
        return {
            "p50": values[candidate.name],
            "p95": values[candidate.name] + 1.0,
            "finite": True,
            "max_abs_diff": 0.001,
            "compiler_report": report,
        }

    result = agent.run(evaluator, budget=5)
    assert [row["candidate"] for row in result["evaluations"]] == [
        "baseline",
        "vla_action_gemm",
        "vla_action_head_euler_fusion",
        "vla_full_loop_euler",
        "vla_action_head_euler_fusion_full_loop",
    ]
    assert result["evaluations"][-1]["correct"] is True
    assert result["best_candidate"] == "vla_action_head_euler_fusion_full_loop"


def test_agent_feedback_changes_next_action():
    agent = VLAAgenticCompiler(_facts(), _baseline())
    synthetic = {
        "baseline": (20.0, 0.0),
        "vla_action_gemm": (18.0, 0.001),
        "vla_action_gemm+projection_collapse": (16.5, 0.001),
        "vla_action_time_fused": (16.8, 0.001),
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
                    if c.plan.execution_fingerprint() == plan.execution_fingerprint())
        p50, diff = synthetic[name]
        report = {"vla_passes": [
            {"name": opt, "legal": True} for opt in plan.vla_optimizations],
            "kernel_tier": {"tier": plan.kernel_tier,
                            "patched": 1 if plan.kernel_tier.startswith("triton_vla") else 0}}
        return {"p50": p50, "p95": p50 + 1, "finite": True,
                "max_abs_diff": diff, "mae": diff / 2,
                "compiler_report": report}
    result = agent.run(evaluator, budget=7)
    assert [x["candidate"] for x in result["evaluations"]] == [
        "baseline", "vla_action_gemm", "vla_action_gemm+projection_collapse",
        "vla_action_time_fused", "vla_vision_gemm", "vla_combined_gemm",
        "vla_action_time_fused+grouped_5"]
    assert result["best_candidate"] == "vla_action_time_fused+grouped_5"
    assert result["best_p50_ms"] == 16.0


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
    assert "per_request_licm" not in cache_plan.graph_passes
    assert cache_plan.vla_optimizations == ["cross_step_expert_kv_cache"]
    assert "fuse_shared_input_linears" in cache_plan.graph_passes
    combo_plan = agent.by_name["vla_action_gemm+cross_step_expert_kv_cache"].plan
    assert "per_request_licm" not in combo_plan.graph_passes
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
    agent = VLAAgenticCompiler(facts, _baseline())
    values = {
        "baseline": 20.0,
        "vla_action_gemm": 18.0,
        "vla_action_gemm+projection_collapse": 17.5,
        # Cache alone can be neutral/slightly slower due one-time setup,
        # yet combine with the action GEMM schedule may still win.
        "cross_step_expert_kv_cache": 20.1,
        "vla_action_time_fused": 19.0,
        "vla_action_gemm+cross_step_expert_kv_cache": 15.0,
    }

    def evaluator(plan):
        candidate = next(c for c in agent.candidates
                         if c.plan.execution_fingerprint() == plan.execution_fingerprint())
        report = {
            "vla_passes": [{"name": name, "legal": True}
                           for name in plan.vla_optimizations],
            "kernel_tier": {"patched": 1 if plan.kernel_tier.startswith("triton_vla") else 0},
            "cross_step_expert_kv_cache": {
                "enabled": True, "runtime_populated": True,
                "n_cached_layers": 2, "prefix_tokens": 7,
                "cache_bytes": 128},
        }
        return {"p50": values[candidate.name], "finite": True,
                "max_abs_diff": 0.001, "compiler_report": report}

    result = agent.run(evaluator, budget=6)
    names = [x["candidate"] for x in result["evaluations"]]
    assert names == [
        "baseline", "vla_action_gemm", "vla_action_gemm+projection_collapse",
        "cross_step_expert_kv_cache", "vla_action_time_fused",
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
        "vla_action_time_fused": 19.0,
        "vla_vision_gemm": 19.0,
        "vla_combined_gemm": 17.95,
    }
    def evaluator(plan):
        name = next(c.name for c in agent.candidates
                    if c.plan.execution_fingerprint() == plan.execution_fingerprint())
        report = {"vla_passes": [
            {"name": opt, "legal": True} for opt in plan.vla_optimizations],
            "kernel_tier": {"patched": 1 if plan.kernel_tier.startswith("triton_vla") else 0}}
        return {"p50": values[name], "p95": values[name] + 1,
                "finite": True, "max_abs_diff": 0.001,
                "compiler_report": report}
    result = agent.run(evaluator, budget=5)
    assert result["best_candidate"] == "vla_action_gemm"
    assert result["selection_policy"]["near_tie_relative_tolerance"] == 0.005


def test_agent_composes_causal_horizon_with_exact_cross_step_prefix_cache():
    facts = dict(_facts())
    facts.update({
        "controller_horizon": 10,
        "cross_step_kv_cache_eligible": True,
        "cross_attention_expert_layers": list(range(8, 16)),
    })
    agent = VLAAgenticCompiler(facts, _baseline())
    candidate = agent.by_name[
        "vla_executed_horizon+cross_step_expert_kv_cache"]
    plan = candidate.plan
    assert plan.architecture["executed_horizon"] == "causal_truncate"
    assert plan.architecture["executed_horizon_steps"] == 10
    assert plan.vla_optimizations == ["cross_step_expert_kv_cache"]
    assert plan.denoise.cudagraph_scope == "per-unit"
    assert not plan.validate()


def test_agent_composes_causal_horizon_with_full_loop_euler_fusion():
    facts = dict(_facts())
    facts.update({
        "controller_horizon": 10,
        "action_head_euler_fusion_eligible": True,
        "action_head": {"hidden_width": 16, "action_dim": 7},
    })
    agent = VLAAgenticCompiler(facts, _baseline())
    candidate = agent.by_name["vla_executed_horizon_AEEF"]
    plan = candidate.plan
    assert plan.architecture["executed_horizon"] == "causal_truncate"
    assert plan.architecture["executed_horizon_steps"] == 10
    assert plan.denoise.cudagraph_scope == "full-loop"
    assert plan.vla_optimizations == ["action_head_euler_fusion"]
    assert not plan.validate()

    per_unit = plan.to_dict()
    per_unit["denoise"]["cudagraph_scope"] = "per-unit"
    assert CompilePlan.from_dict(per_unit).validate()


def test_agent_discovers_controller_horizon_candidate_and_checks_proof():
    facts = dict(_facts())
    facts["controller_horizon"] = 10
    agent = VLAAgenticCompiler(facts, _baseline())
    horizon = agent.by_name["vla_executed_horizon"]
    assert horizon.plan.architecture["executed_horizon"] == "causal_truncate"
    assert horizon.plan.architecture["executed_horizon_steps"] == 10
    assert horizon.plan.architecture["executed_horizon_preserve_qkv_shape"] is True
    assert horizon.plan.architecture["executed_horizon_preserve_attention_shape"] is True
    assert horizon.plan.architecture["action_attention_fp32"] is True
    assert horizon.plan.architecture["action_qkv_fp32_accum"] is True
    assert horizon.plan.architecture["action_qkv_fp32_layers"] == list(range(8, 16))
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
            "action_weights_changed": False,
            "attention_shape_preserved": True}}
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


def test_agent_does_not_propose_unverified_horizon_without_action_expert_layers():
    facts = dict(_facts())
    facts["controller_horizon"] = 10
    facts["cross_attention_expert_layers"] = []
    agent = VLAAgenticCompiler(facts, _baseline())
    assert "vla_executed_horizon" not in agent.by_name


def test_agent_widens_causal_horizon_only_when_minimum_prefix_fails():
    facts = dict(_facts())
    facts["controller_horizon"] = 10
    agent = VLAAgenticCompiler(facts, _baseline())
    assert agent.by_name["vla_executed_horizon_H16"].plan.architecture[
        "executed_horizon_steps"] == 16
    assert agent.by_name["vla_executed_horizon_H20"].plan.architecture[
        "executed_horizon_steps"] == 20

    def evaluator(plan):
        horizon = plan.architecture.get("executed_horizon_steps")
        if horizon is None:
            return {"p50": 20.0, "p95": 21.0, "finite": True,
                    "max_abs_diff": 0.0, "compiler_report": {}}
        diff = 0.02 if horizon == 10 else 0.005 if horizon == 16 else 0.002
        report = {"executed_horizon": {
            "enabled": True, "causal_mask_verified": True,
            "executed_horizon": horizon, "controller_horizon": 10,
            "solver_steps_preserved": 10,
            "removed_action_tokens_per_solver_step": 50 - horizon,
            "rtc_enabled": False, "expert_weights_changed": False,
            "action_weights_changed": False,
            "attention_shape_preserved": True}}
        return {
            "p50": 17.0 if horizon == 10 else 17.5,
            "p95": 18.0, "finite": True, "max_abs_diff": diff,
            "comparison_scope": "controller_executed_prefix",
            "output_shape": [1, horizon, 7],
            "compared_shape": [1, 10, 7],
            "compiler_report": report,
        }

    result = agent.run(evaluator, budget=3)
    assert [row["candidate"] for row in result["evaluations"]] == [
        "baseline", "vla_executed_horizon", "vla_executed_horizon_H16"]
    assert result["evaluations"][1]["correct"] is False
    assert result["evaluations"][2]["correct"] is True
    assert result["best_candidate"] == "vla_executed_horizon_H16"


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
        "vla_action_time_fused": (18.5, 0.001),
        "vla_action_gemm+grouped_5": (18.2, 0.001),
        "action_projection_collapse": (19.9, 0.001),
        "vla_action_gemm+projection_collapse": (16.5, 0.002),
        "vla_action_suffix_fused": (16.6, 0.002),
        "vla_action_gemm+projection_collapse+grouped_5": (16.4, 0.002),
    }
    def evaluator(plan):
        candidate = next(c for c in agent.candidates
                         if c.plan.execution_fingerprint() == plan.execution_fingerprint())
        p50, diff = values[candidate.name]
        report = {
            "vla_passes": [{"name": name, "legal": True}
                           for name in plan.vla_optimizations],
            "kernel_tier": {"patched": 1 if plan.kernel_tier.startswith("triton_vla") else 0},
        }
        return {"p50": p50, "p95": p50 + 1, "finite": True,
                "max_abs_diff": diff, "compiler_report": report}
    result = agent.run(evaluator, budget=8)
    names = [r["candidate"] for r in result["evaluations"]]
    assert "vla_action_gemm+projection_collapse" in names
    assert "vla_action_suffix_fused" in names
    assert "vla_action_gemm+projection_collapse+grouped_5" in names
    assert result["best_candidate"] == "vla_action_gemm+projection_collapse+grouped_5"

def test_agent_integrates_scoped_llm_proposal_and_measured_critic():
    facts = dict(_facts())
    facts["action_time_mlp"] = {"partial_eval_eligible": False}
    prompts = []

    def fake_llm(prompt):
        prompts.append(prompt)
        return {"vla_optimizations": ["action_time_partial_eval"]}

    agent = VLAAgenticCompiler(facts, _baseline(), planner=fake_llm)

    def evaluator(plan):
        applied = list(plan.vla_optimizations)
        report = {"vla_passes": [
            {"name": name, "legal": True} for name in applied
        ]}
        is_llm = bool(applied)
        return {
            "p50": 17.0 if is_llm else 20.0,
            "p95": 18.0 if is_llm else 21.0,
            "finite": True,
            "max_abs_diff": 0.001 if is_llm else 0.0,
            "compiler_report": report,
        }

    result = agent.run(evaluator, budget=2)
    assert len(prompts) == 1
    assert "action_head_euler_fusion" in prompts[0]
    assert result["planner_status"]["enabled"] is True
    assert result["planner_status"]["attempted"] is True
    assert result["planner_status"]["used"] is True
    assert result["evaluations"][1]["candidate"] == "llm_vla_plan"
    assert result["evaluations"][1]["correct"] is True
    assert result["best_candidate"] == "llm_vla_plan"


def test_agent_rejects_out_of_scope_llm_plan_and_falls_back_to_structural_candidate():
    facts = dict(_facts())
    facts["action_head_euler_fusion_eligible"] = True

    def invalid_llm(_prompt):
        return {"graph_passes": ["per_request_licm"]}

    agent = VLAAgenticCompiler(facts, _baseline(), planner=invalid_llm)

    def evaluator(plan):
        report = {"vla_passes": [
            {"name": name, "legal": True} for name in plan.vla_optimizations
        ]}
        return {
            "p50": 18.0 if plan.vla_optimizations else 20.0,
            "p95": 19.0 if plan.vla_optimizations else 21.0,
            "finite": True,
            "max_abs_diff": 0.001 if plan.vla_optimizations else 0.0,
            "compiler_report": report,
        }

    result = agent.run(evaluator, budget=2)
    assert result["planner_status"]["attempted"] is True
    assert result["planner_status"]["used"] is False
    assert "ValueError" in result["planner_status"]["error"]
    assert [row["candidate"] for row in result["evaluations"]] == [
        "baseline", "vla_action_gemm"
    ]

