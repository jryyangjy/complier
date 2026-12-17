"""Autonomous, VLA-structure-aware compiler agent.

The agent is not a generic hyperparameter sampler. It derives candidate
transformations from SmolVLA's program semantics (shared timestep across a
50-token action chunk and repeated flow-matching denoise iterations), invokes
the deterministic compiler as a tool, and lets a correctness/performance critic
decide which branch to explore next. Every decision is conditioned on measured
compiler feedback; no oracle or test-set best is consumed.
"""
from __future__ import annotations

import copy
import json
import time
from dataclasses import dataclass
from typing import Callable

from .plan import CompilePlan


def _json_safe(value, seen=None):
    """Convert compiler diagnostics to bounded JSON-compatible data."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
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


def analyze_vla(policy, profile=None):
    """Extract the actual instantiated VLA graph structure and measured bottleneck."""
    # Accept either the public policy wrapper or its already-unwrapped
    # VLAFlowMatching model. Benchmark entrypoints often hold the latter.
    model = getattr(policy, "model", policy)
    cfg = getattr(policy, "config", getattr(model, "config", None))
    if cfg is None:
        raise TypeError("analyze_vla expects a policy or VLA model with a config")
    ve = model.vlm_with_expert
    action_linear = model.action_time_mlp_in
    hidden = int(ve.expert_hidden_size)
    action_dim = int(model.action_in_proj.in_features)
    out_projection = getattr(model, "action_out_proj", None)
    try:
        import torch
        import torch.nn as nn
        rtc_enabled = bool(model._rtc_enabled()) if callable(
            getattr(model, "_rtc_enabled", None)) else False
        rtc_processor = getattr(model, "rtc_processor", None)
        rtc_debug = bool(
            rtc_processor is not None
            and callable(getattr(rtc_processor, "is_debug_enabled", None))
            and rtc_processor.is_debug_enabled())
        action_head_weight_fp32 = bool(
            isinstance(out_projection, nn.Linear)
            and out_projection.weight.dtype == torch.float32
            and (out_projection.bias is None
                 or out_projection.bias.dtype == torch.float32)
        )
        action_head_euler_eligible = bool(
            isinstance(out_projection, nn.Linear)
            and int(out_projection.in_features) == hidden
            and int(out_projection.out_features) == int(
                getattr(cfg, "max_action_dim", out_projection.out_features))
            and action_head_weight_fp32
            and not bool(getattr(model, "training", False))
            and not rtc_enabled and not rtc_debug)
        action_head_shape = {
            "hidden_width": int(out_projection.in_features),
            "action_dim": int(out_projection.out_features),
            "weight_dtype": str(out_projection.weight.dtype),
            "bias_dtype": (
                str(out_projection.bias.dtype) if out_projection.bias is not None else None
            ),
            "fp32_kernel_eligible": action_head_weight_fp32,
        } if isinstance(out_projection, nn.Linear) else None
    except Exception:
        action_head_euler_eligible = False
        action_head_shape = None
    chunk = int(getattr(cfg, "chunk_size", 1))
    raw_controller_horizon = getattr(cfg, "n_action_steps", None)
    controller_horizon = int(raw_controller_horizon if raw_controller_horizon is not None else chunk)
    steps = int(getattr(cfg, "num_steps", 1))
    in_features = int(getattr(action_linear, "in_features", -1))
    out_features = int(getattr(action_linear, "out_features", -1))
    eligible = (chunk > 1 and in_features == 2 * hidden
                and out_features == hidden)
    profile_arm = (profile or {}).get("arms", {}).get("pinned_best", {})
    regions = profile_arm.get("region_ms") or {}
    denoise_step_ms = regions.get("denoise_step")
    e2e_obj = profile_arm.get("e2e") or profile_arm.get("e2e_ms") or {}
    e2e_ms = e2e_obj.get("p50_ms") if isinstance(e2e_obj, dict) else None
    denoise_total_ms = (float(denoise_step_ms) * steps
                        if denoise_step_ms is not None else None)
    denoise_share = (denoise_total_ms / float(e2e_ms)
                     if denoise_total_ms is not None and e2e_ms else None)
    vision = ve.get_vlm_model().vision_model
    vision_cfg = getattr(vision, "config", None)
    cross_expert_layers = []
    if "cross" in str(getattr(ve, "attention_mode", "")):
        models = [ve.get_vlm_model().text_model, ve.lm_expert]
        model_layers = ve.get_model_layers(models)
        every = int(getattr(ve, "self_attn_every_n_layers", 0))
        for i in range(int(getattr(ve, "num_vlm_layers", 0))):
            if every > 0 and i % every == 0:
                continue
            if model_layers[1][i] is not None:
                cross_expert_layers.append(i)
    image_features = getattr(cfg, "image_features", {}) or {}
    cameras = len(image_features)
    camera_shapes = [list(v.shape) for v in image_features.values()]
    try:
        import torch.nn as nn
        from collections import Counter
        expert_linears = [(name, mod) for name, mod in ve.lm_expert.named_modules()
                          if isinstance(mod, nn.Linear)]
        shape_counts = Counter((int(mod.out_features), int(mod.in_features))
                               for _, mod in expert_linears)
        expert_shapes = [
            {"out_features": n, "in_features": k, "count": count,
             "examples": [name for name, mod in expert_linears
                          if (int(mod.out_features), int(mod.in_features)) == (n, k)][:3]}
            for (n, k), count in sorted(shape_counts.items())
        ]
    except Exception:
        expert_shapes = []
    return {
        "model_family": "SmolVLA",
        "vision_language_layers": int(getattr(ve, "num_vlm_layers", 0)),
        "action_expert_layers": int(getattr(ve, "num_expert_layers", 0)),
        "action_expert_linear_shapes": expert_shapes,
        "attention_mode": str(getattr(ve, "attention_mode", "unknown")),
        "use_cache": bool(getattr(cfg, "use_cache", False)),
        "self_attention_every_n_layers": int(
            getattr(ve, "self_attn_every_n_layers", 0)),
        "cross_attention_expert_layers": cross_expert_layers,
        "cross_step_kv_cache_eligible": bool(
            cross_expert_layers and getattr(cfg, "use_cache", False)),
        "vlm_hidden": int(ve.config.text_config.hidden_size),
        "action_hidden": hidden,
        "action_chunk_tokens": chunk,
        "controller_horizon": controller_horizon,
        "unused_action_suffix_tokens": max(0, chunk - controller_horizon),
        "causal_horizon_eligible": 0 < controller_horizon < chunk,
        "action_dim": action_dim,
        "action_head_euler_fusion_eligible": action_head_euler_eligible,
        "action_head": action_head_shape,
        "flow_matching_steps": steps,
        "expert_width_multiplier": round(
            hidden / max(1, int(ve.config.text_config.hidden_size)), 4),
        "vision": {
            "model_type": getattr(vision_cfg, "model_type", None),
            "layers": int(getattr(vision_cfg, "num_hidden_layers", 0)),
            "hidden": int(getattr(vision_cfg, "hidden_size", 0)),
            "patch_size": int(getattr(vision_cfg, "patch_size", 0)),
            "cameras": cameras,
            "camera_shapes_chw": camera_shapes,
        },
        "action_time_mlp": {
            "in_features": in_features, "out_features": out_features,
            "shared_timestep_per_action_chunk": True,
            "partial_eval_eligible": eligible,
            "estimated_linear_flop_reduction": (
                round((chunk - 1) / (2 * chunk), 4) if eligible else 0.0),
        },
        "profile": {
            "source": (profile or {}).get("artifact"),
            "denoise_step_ms": denoise_step_ms,
            "denoise_total_ms": (round(denoise_total_ms, 4)
                                 if denoise_total_ms is not None else None),
            "denoise_share_of_e2e": (round(denoise_share, 4)
                                     if denoise_share is not None else None),
        },
    }


@dataclass
class Candidate:
    name: str
    plan: CompilePlan
    rationale: str


class VLAAgenticCompiler:
    """Closed-loop VLA compiler agent: analyze -> plan -> compile -> critique -> replan."""

    def __init__(self, architecture: dict, baseline: CompilePlan,
                 correctness_gate: float = 0.01,
                 planner: Callable[[str], str | dict] | None = None):
        self.architecture = copy.deepcopy(architecture)
        self.correctness_gate = float(correctness_gate)
        self.planner = planner
        self.planner_status = {
            "enabled": planner is not None,
            "backend": getattr(planner, "name", "custom_callback") if planner is not None else "structural",
            "attempted": False,
            "used": False,
        }
        self.history = []
        self.decisions = []
        self.candidates = self._build_candidates(baseline)
        self.by_name = {c.name: c for c in self.candidates}
        self.best = None

    def _build_candidates(self, baseline):
        # Preserve the frozen strongest per-batch plan and its adopted pin table.
        base_dict = baseline.to_dict()
        base_dict["vla_optimizations"] = []
        base = CompilePlan.from_dict(base_dict, source="agentic-vla")
        candidates = [Candidate(
            "baseline", base,
            "Frozen FlowSpec strongest per-batch deliverable, including adopted autotune pins.")]
        facts = self.architecture

        if facts.get("action_head_euler_fusion_eligible"):
            head_d = base.to_dict()
            head_d["vla_optimizations"] = ["action_head_euler_fusion"]
            head_p = CompilePlan.from_dict(head_d, source="agentic-vla")
            candidates.append(Candidate(
                "vla_action_head_euler_fusion", head_p,
                "Fuse the SmolVLA action projection into the fixed NOISE_AT_ONE Euler epilogue and hoist its shared timestep schedule; preserve all solver steps and all 50 action tokens."))

            # Full-loop capture moves the Triton epilogue into the same CUDA
            # graph as all 10 dependent denoise steps. A per-unit pin table is
            # not valid for this different capture scope, so do not reuse it.
            if (base.denoise.compile
                    and base.denoise.mode in ("reduce-overhead", "max-autotune")):
                loop_d = base.to_dict()
                loop_d["autotune_pin"] = ""
                loop_d["denoise"]["cudagraph_scope"] = "full-loop"
                loop_d["denoise"]["granularity"] = int(
                    facts.get("flow_matching_steps", 0) or 1)
                loop_d["denoise"]["cudagraph"] = True
                loop_p = CompilePlan.from_dict(loop_d, source="agentic-vla")
                if not loop_p.validate():
                    candidates.append(Candidate(
                        "vla_full_loop_euler", loop_p,
                        "Capture the complete fixed-step SmolVLA Euler dependency chain in one CUDA graph; retain the original action projection and update arithmetic."))

                    loop_fused_d = loop_p.to_dict()
                    loop_fused_d["vla_optimizations"] = ["action_head_euler_fusion"]
                    loop_fused_p = CompilePlan.from_dict(
                        loop_fused_d, source="agentic-vla")
                    if not loop_fused_p.validate():
                        candidates.append(Candidate(
                            "vla_action_head_euler_fusion_full_loop",
                            loop_fused_p,
                            "Place the fused action projection/Euler Triton custom op inside the captured full-loop graph, eliminating the separate velocity/update materializations and host launches."))

        # VLA-specific semantic specialization: the controller consumes only
        # H actions from a C-token causal action chunk. Keep the VLM/prefill
        # stack from the strongest plan; specialize only the action suffix.
        horizon = int(facts.get("controller_horizon", 0))
        chunk = int(facts.get("action_chunk_tokens", 0))
        action_qkv_layers = [
            int(i) for i in facts.get("cross_attention_expert_layers", [])
        ]
        if 0 < horizon < chunk and action_qkv_layers:
            hd = base.to_dict()
            hd["autotune_pin"] = ""  # the B1 pin does not certify FP32/H-token shapes
            hd["attention_qk_dtype"] = "fp32"
            hd["denoise"]["cudagraph_scope"] = "per-unit"
            arch = dict(hd.get("architecture") or {})
            for key in ("prefix_graph", "camera_body", "exact_action",
                        "request_region", "finite_step_action", "grouped_preheader"):
                arch.pop(key, None)
            arch.update({
                "action_attention_fp32": True,
                "action_qkv_fp32_accum": True,
                "action_qkv_fp32_layers": action_qkv_layers,
                "executed_horizon": "causal_truncate",
                "executed_horizon_steps": horizon,
                "executed_horizon_preserve_qkv_shape": True,
                "executed_horizon_preserve_attention_shape": True,
            })
            hd["architecture"] = arch
            hp = CompilePlan.from_dict(hd, source="agentic-vla")
            candidates.append(Candidate(
                "vla_executed_horizon", hp,
                f"Exploit SmolVLA's causal action suffix: compute only controller-consumed H={horizon} of C={chunk} tokens, while retaining native QKV/attention reduction shapes and FP32 accumulation on the actual action-expert layers; preserve all Euler steps and verify every consumed action against a matched full-chunk reference."))

            # The two VLA-specific rewrites are algebraically compatible:
            # truncate only the causally unused action suffix, then fuse the
            # terminal FP32 action projection with each Euler residual update.
            combo_dict = hp.to_dict()
            combo_dict["vla_optimizations"] = list(dict.fromkeys(
                list(combo_dict.get("vla_optimizations") or [])
                + ["action_head_euler_fusion"]
            ))
            combo_dict["denoise"]["cudagraph_scope"] = "full-loop"
            combo_plan = CompilePlan.from_dict(
                combo_dict, source="agentic-vla")
            candidates.append(Candidate(
                "vla_executed_horizon_AEEF", combo_plan,
                f"Compose causal H={horizon}/C={chunk} action truncation with the fused FP32 action-head/Euler epilogue inside one full-loop CUDA graph; accept only if the matched full-chunk AEEF reference agrees on every consumed action."))

            if facts.get("cross_step_kv_cache_eligible"):
                cache_dict = hp.to_dict()
                cache_dict["vla_optimizations"] = ["cross_step_expert_kv_cache"]
                cache_plan = CompilePlan.from_dict(
                    cache_dict, source="agentic-vla")
                candidates.append(Candidate(
                    "vla_executed_horizon+cross_step_expert_kv_cache",
                    cache_plan,
                    f"Compose causal H={horizon}/C={chunk} action-prefix execution with exact reuse of the unchanged VLM-prefix K/V across all flow-matching steps; compare against a full-C reference with the same cache and precision settings."))

            # If the minimum controller prefix misses the strict numerical
            # gate, try the next Tensor-Core-friendly width and then 2H.
            # The agent stops at the first horizon that passes.
            aligned_horizon = min(chunk, ((horizon + 15) // 16) * 16)
            doubled_horizon = min(chunk, 2 * horizon)
            for wider_horizon in sorted({aligned_horizon, doubled_horizon} - {horizon}):
                wider_dict = hp.to_dict()
                wider_dict["architecture"]["executed_horizon_steps"] = wider_horizon
                wider_plan = CompilePlan.from_dict(
                    wider_dict, source="agentic-vla")
                wider_name = f"vla_executed_horizon_H{wider_horizon}"
                candidates.append(Candidate(
                    wider_name, wider_plan,
                    f"Fallback causal prefix H={wider_horizon}/C={chunk} when the minimum H={horizon} prefix does not meet the strict consumed-action error gate."))

                if facts.get("cross_step_kv_cache_eligible"):
                    wider_cache_dict = wider_plan.to_dict()
                    wider_cache_dict["vla_optimizations"] = [
                        "cross_step_expert_kv_cache"]
                    wider_cache_plan = CompilePlan.from_dict(
                        wider_cache_dict, source="agentic-vla")
                    candidates.append(Candidate(
                        f"{wider_name}+cross_step_expert_kv_cache",
                        wider_cache_plan,
                        f"Compose the verified H={wider_horizon} causal prefix with exact cross-step VLM-prefix K/V reuse."))

            # More aggressive causal lowering: keep the controller-visible
            # H-token prefix, but allow the attention reduction itself to shrink.
            # The first variant retains native QKV GEMM rows to isolate attention;
            # the second also lowers QKV to H rows with FP32 accumulation.
            compact_attention_dict = hp.to_dict()
            compact_attention_dict["architecture"][
                "executed_horizon_preserve_attention_shape"] = False
            compact_attention_plan = CompilePlan.from_dict(
                compact_attention_dict, source="agentic-vla")
            candidates.append(Candidate(
                "vla_executed_horizon_compact_attention",
                compact_attention_plan,
                f"Exploit causal independence of future action tokens: shrink self/cross-attention query work to H={horizon}, retain full-row QKV GEMM shape as the numerical control, and keep FP32 action attention."))

            compact_qkv_dict = compact_attention_plan.to_dict()
            compact_qkv_dict["architecture"][
                "executed_horizon_preserve_qkv_shape"] = False
            compact_qkv_plan = CompilePlan.from_dict(
                compact_qkv_dict, source="agentic-vla")
            candidates.append(Candidate(
                "vla_executed_horizon_compact_qkv_attention",
                compact_qkv_plan,
                f"Lower causal action QKV and attention to H={horizon} rows/queries; FP32 QKV accumulation and action attention protect the consumed prefix while removing future-token projection and attention work."))

        action_d = base.to_dict()
        action_d["kernel_tier"] = "triton_vla_action"
        action_p = CompilePlan.from_dict(action_d, source="agentic-vla")
        candidates.append(Candidate(
            "vla_action_gemm", action_p,
            "Lower only action-expert BF16 small-M GEMMs after export and shared-input fusion."))

        if facts.get("cross_step_kv_cache_eligible"):
            cache_d = base.to_dict()
            # Keep per-request promotion, but disable generic projection-chain
            # hoisting: the VLA pass has already computed expert K/V once at
            # prefix time. Promotion-only mode makes both raw and projected
            # prefix tensors explicit inputs, preventing capture-time staleness.
            # The cache is installed at the model runtime boundary, not by
            # generic LICM. Keeping per_request_licm here makes the FX pass
            # demand separate k_proj/v_proj users after shared-input fusion,
            # where those projections may already be represented differently.
            cache_d["graph_passes"] = [
                name for name in cache_d.get("graph_passes", [])
                if name != "per_request_licm"]
            cache_d["vla_optimizations"] = ["cross_step_expert_kv_cache"]
            cache_p = CompilePlan.from_dict(cache_d, source="agentic-vla")
            candidates.append(Candidate(
                "cross_step_expert_kv_cache", cache_p,
                "Precompute the fixed VLM-prefix K/V in each action-expert cross-attention layer once per observation, then reuse it across all flow-matching steps."))
            cache_combo_d = base.to_dict()
            cache_combo_d["graph_passes"] = [
                name for name in cache_combo_d.get("graph_passes", [])
                if name != "per_request_licm"]
            cache_combo_d["kernel_tier"] = "triton_vla_action"
            cache_combo_d["vla_optimizations"] = ["cross_step_expert_kv_cache"]
            cache_combo_p = CompilePlan.from_dict(
                cache_combo_d, source="agentic-vla")
            candidates.append(Candidate(
                "vla_action_gemm+cross_step_expert_kv_cache",
                cache_combo_p,
                "Combine exact cross-denoise prefix K/V reuse with action-chunk-specific GEMM lowering."))

        facts = self.architecture
        if (facts.get("action_time_mlp") or {}).get("partial_eval_eligible"):
            action_time_d = base.to_dict()
            action_time_d["kernel_tier"] = "triton_vla_action"
            action_time_d["vla_optimizations"] = ["action_time_fused_triton"]
            action_time_p = CompilePlan.from_dict(action_time_d, source="agentic-vla")
            candidates.append(Candidate(
                "vla_action_time_fused", action_time_p,
                "Fuse shared timestep projection, action-time linear and SiLU into one Triton kernel; retain action GEMM lowering."))

        if bool(facts.get("vision_gemm_available", False)):
            vision_d = base.to_dict()
            vision_d["kernel_tier"] = "triton_vla_vision"
            vision_p = CompilePlan.from_dict(vision_d, source="agentic-vla")
            candidates.append(Candidate(
                "vla_vision_gemm", vision_p,
                "Patch only camera-batched SigLIP BF16 GEMMs using exact B*camera*patch-token tuning."))

            combined_d = base.to_dict()
            combined_d["kernel_tier"] = "triton_vla"
            combined_p = CompilePlan.from_dict(combined_d, source="agentic-vla")
            candidates.append(Candidate(
                "vla_combined_gemm", combined_p,
                "Combine measured action-expert and camera-batched vision GEMM tiers."))

        # Grouped-5 is tested only after the best single VLA tier is known.
        for tier_name, tier in (
            ("vla_action_gemm", "triton_vla_action"),
            ("vla_action_time_fused", "triton_vla_action"),
            ("vla_vision_gemm", "triton_vla_vision"),
            ("vla_combined_gemm", "triton_vla"),
        ):
            if tier_name not in {c.name for c in candidates}:
                continue
            source_plan = next(c.plan for c in candidates if c.name == tier_name)
            gd = source_plan.to_dict()
            gd["kernel_tier"] = tier
            gd["denoise"]["cudagraph_scope"] = "grouped"
            gd["denoise"]["granularity"] = 5
            gp = CompilePlan.from_dict(gd, source="agentic-vla")
            candidates.append(Candidate(
                f"{tier_name}+grouped_5", gp,
                "Test grouped-5 flow capture only after this VLA GEMM tier is measured."))

        if (facts.get("action_time_mlp") or {}).get("partial_eval_eligible"):
            d_collapse = base.to_dict()
            d_collapse["vla_optimizations"] = ["action_projection_collapse"]
            p_collapse = CompilePlan.from_dict(d_collapse, source="agentic-vla")
            candidates.append(Candidate(
                "action_projection_collapse", p_collapse,
                "Compose adjacent action input projections to remove a per-token H->H action branch."))
            d = base.to_dict()
            d["vla_optimizations"] = ["action_time_partial_eval"]
            p = CompilePlan.from_dict(d, source="agentic-vla")
            candidates.append(Candidate(
                "action_time_partial_eval", p,
                "Factor the shared timestep projection before denoise compilation."))

            # Cross the two independently validated VLA-specific transformations:
            # collapse the action/time input algebra, then lower the resulting
            # action-token GEMMs using the exact B*C small-M schedule. This is
            # not a generic pass cocktail: both rewrites target the same
            # SmolVLA action-suffix dataflow and are only legal together when
            # the numerical gate confirms the changed accumulation order.
            combo = base.to_dict()
            combo["kernel_tier"] = "triton_vla_action"
            combo["vla_optimizations"] = ["action_projection_collapse"]
            combo_plan = CompilePlan.from_dict(combo, source="agentic-vla")
            candidates.append(Candidate(
                "vla_action_gemm+projection_collapse", combo_plan,
                "Compose SmolVLA action/time projections and apply measured small-M GEMM lowering to the resulting action-token graph."))
            grouped_combo = combo_plan.to_dict()
            grouped_combo["denoise"]["cudagraph_scope"] = "grouped"
            grouped_combo["denoise"]["granularity"] = 5
            grouped_combo_plan = CompilePlan.from_dict(grouped_combo, source="agentic-vla")
            candidates.append(Candidate(
                "vla_action_gemm+projection_collapse+grouped_5",
                grouped_combo_plan,
                "Test grouped-5 flow capture only after the combined VLA action projection/GEMM rewrite clears correctness."))

            fused_suffix = base.to_dict()
            fused_suffix["kernel_tier"] = "triton_vla_action"
            fused_suffix["vla_optimizations"] = [
                "action_projection_collapse_fused_triton"]
            fused_suffix_plan = CompilePlan.from_dict(
                fused_suffix, source="agentic-vla")
            candidates.append(Candidate(
                "vla_action_suffix_fused", fused_suffix_plan,
                "Compose SmolVLA's adjacent action/time affine maps and lower the shared-timestep action suffix to one Triton kernel; retain action-expert GEMM lowering."))
            fused_grouped = fused_suffix_plan.to_dict()
            fused_grouped["denoise"]["cudagraph_scope"] = "grouped"
            fused_grouped["denoise"]["granularity"] = 5
            fused_grouped_plan = CompilePlan.from_dict(
                fused_grouped, source="agentic-vla")
            candidates.append(Candidate(
                "vla_action_suffix_fused+grouped_5", fused_grouped_plan,
                "Test grouped-5 flow capture only after the one-kernel VLA action-suffix rewrite clears correctness."))

        legal = []
        for c in candidates:
            problems = c.plan.validate()
            if not problems:
                legal.append(c)
            else:
                self.decisions.append({
                    "candidate": c.name, "decision": "pruned",
                    "reason": "CompilePlan legality: " + "; ".join(problems)})
        return legal

    def _propose_llm_candidate(self):
        """Ask the scoped ai-vla strategy planner for one legal plan after baseline.

        The callback is injectable: production may use an OpenAI-compatible
        Responses client, while tests can use a deterministic fake. The LLM
        never executes code; its JSON is scope-masked and validated before the
        deterministic compiler sees it.
        """
        if self.planner is None or self.planner_status.get("attempted"):
            return
        self.planner_status["attempted"] = True
        try:
            from .ai_strategy import build_context, parse_plan, render_prompt

            facts = self.architecture
            baseline = self.by_name["baseline"].plan
            baseline_record = self._record("baseline") or {}
            chunk = int(facts.get("action_chunk_tokens", facts.get("chunk_size", 50)) or 50)
            action_dim = int(facts.get("max_action_dim", facts.get("action_dim", 32)) or 32)
            expert_hidden = int(facts.get("expert_hidden_size", facts.get("hidden_size", 0)) or 0)
            shapes = {
                "action_chunk": [1, chunk, action_dim],
                "action_head": [expert_hidden, action_dim],
            }
            context = build_context(
                ir_summary={
                    "model": facts.get("model", "SmolVLA"),
                    "vla_architecture": facts,
                    "repeated_region": "flow_matching_action_denoise",
                },
                shapes=shapes,
                region_times_ms={
                    "baseline_p50_ms": baseline_record.get("p50"),
                    "baseline_p95_ms": baseline_record.get("p95"),
                },
                hw=facts.get("hardware", {}),
                historical_perf=[
                    {
                        "candidate": row.get("candidate"),
                        "p50_ms": row.get("p50"),
                        "correct": row.get("correct"),
                        "status": row.get("status"),
                    }
                    for row in self.history
                ],
            )
            prompt = render_prompt(context, "ai-vla", baseline)
            raw = self.planner(prompt)
            payload = json.loads(raw) if isinstance(raw, str) else raw
            plan = parse_plan(payload, "ai-vla", baseline)
            errors = plan.validate()
            if errors:
                raise ValueError(f"LLM plan failed CompilePlan validation: {errors}")
            if len(plan.vla_optimizations) > 1:
                raise ValueError(
                    "LLM candidate must test one VLA semantic rewrite at a time "
                    "so the numerical and latency critic can attribute its effect"
                )

            def plan_key(candidate_plan):
                data = candidate_plan.to_dict()
                data.pop("source", None)
                data.pop("name", None)
                return json.dumps(data, sort_keys=True, default=str)

            proposed_key = plan_key(plan)
            duplicate = next(
                (candidate for candidate in self.candidates
                 if plan_key(candidate.plan) == proposed_key),
                None,
            )
            if duplicate is not None:
                self.planner_status.update({
                    "used": False,
                    "duplicate_of": duplicate.name,
                    "prompt_chars": len(prompt),
                })
                return

            candidate = Candidate(
                "llm_vla_plan",
                plan,
                "Scoped ai-vla LLM proposal; legality and measured acceptance remain the compiler agent's responsibility.",
            )
            self.candidates.append(candidate)
            self.by_name[candidate.name] = candidate
            self.planner_status.update({
                "used": True,
                "candidate": candidate.name,
                "prompt_chars": len(prompt),
            })
        except Exception as exc:
            self.planner_status.update({
                "used": False,
                "error": f"{type(exc).__name__}: {str(exc)[:400]}",
            })

    def _record(self, name):
        return next((r for r in self.history if r["candidate"] == name), None)

    def _next_candidate(self):
        if not self.history:
            return self.by_name.get("baseline"), "Establish same-process VLA baseline."

        if self.planner is not None and not self.planner_status.get("attempted"):
            self._propose_llm_candidate()
        llm_candidate = self.by_name.get("llm_vla_plan")
        if llm_candidate and self._record(llm_candidate.name) is None:
            return llm_candidate, (
                "Evaluate the scoped LLM proposal against the measured same-process baseline; "
                "the deterministic critic still owns legality, numerical correctness and adoption.")

        horizon_candidates = sorted(
            [
                c for c in self.candidates
                if (c.name == "vla_executed_horizon"
                    or c.name.startswith("vla_executed_horizon_H"))
            ],
            key=lambda c: int(c.plan.architecture.get(
                "executed_horizon_steps", 0)),
        )
        # Adaptive precision search: start with the controller prefix. Only
        # widen to H16/H20 if the preceding candidate fails the strict gate.
        for index, candidate in enumerate(horizon_candidates):
            if self._record(candidate.name) is None:
                if index == 0:
                    return candidate, (
                        "Test the minimum causal action prefix with full-shape "
                        "attention and the strict consumed-prefix correctness gate.")
                previous = self._record(horizon_candidates[index - 1].name)
                if previous is not None and not previous.get("correct"):
                    return candidate, (
                        "The smaller causal prefix missed numerical equivalence; "
                        "widen the executed action tile while retaining the same controller prefix.")
                break

        # After the conservative shape-preserving horizon, test two exact
        # causal specializations that progressively shrink attention and QKV.
        for name in (
            "vla_executed_horizon_compact_attention",
            "vla_executed_horizon_compact_qkv_attention",
        ):
            candidate = self.by_name.get(name)
            if candidate and self._record(name) is None:
                return candidate, (
                    f"Measure {name}: future action tokens are causally irrelevant "
                    "to the controller-consumed prefix; the numerical critic decides adoption.")

        # Reproduce the strongest previously paired FlowSpec interaction
        # early: action-expert GEMM lowering plus the VLA action/time affine
        # collapse. It must pass the same frozen-baseline critic.
        action_gemm = self.by_name.get("vla_action_gemm")
        if action_gemm and self._record("vla_action_gemm") is None:
            return action_gemm, (
                "Measure the VLA action-expert small-M GEMM lowering independently.")
        base = self._record("baseline")
        action_row = self._record("vla_action_gemm")
        known_interaction = self.by_name.get("vla_action_gemm+projection_collapse")
        if (known_interaction and self._record(known_interaction.name) is None
                and base and base.get("correct")
                and action_row and action_row.get("correct")
                and action_row.get("p50") is not None
                and base.get("p50") is not None
                and action_row["p50"] < base["p50"] * 0.995):
            return known_interaction, (
                "Cross the measured VLA action-GEMM lowering with the previously "
                "validated action/time projection-collapse rewrite.")

        cache_candidate = self.by_name.get("cross_step_expert_kv_cache")
        if cache_candidate and self._record(cache_candidate.name) is None:
            return cache_candidate, (
                "Measure exact request-scoped expert prefix K/V reuse independently.")

        cache_row = self._record("cross_step_expert_kv_cache")
        if cache_row and cache_row.get("correct"):
            for horizon_candidate in horizon_candidates:
                horizon_row = self._record(horizon_candidate.name)
                if horizon_row and horizon_row.get("correct"):
                    compute_horizon = int(
                        horizon_candidate.plan.architecture["executed_horizon_steps"])
                    cache_name = (
                        "vla_executed_horizon+cross_step_expert_kv_cache"
                        if horizon_candidate.name == "vla_executed_horizon"
                        else f"{horizon_candidate.name}+cross_step_expert_kv_cache")
                    cache_candidate = self.by_name.get(cache_name)
                    if cache_candidate and self._record(cache_name) is None:
                        return cache_candidate, (
                            f"Compose the verified H={compute_horizon} causal prefix "
                            "with exact cross-denoise prefix K/V reuse.")
                    break

        # Keep AEEF and full-loop Euler as secondary ablations. They must not
        # consume the search budget before the causal-prefix/cache contribution.
        head_candidate = self.by_name.get("vla_action_head_euler_fusion")
        if head_candidate and self._record(head_candidate.name) is None:
            return head_candidate, (
                "Measure the terminal action-projection/Euler epilogue as a secondary VLA ablation.")

        for name in ("vla_full_loop_euler",
                     "vla_action_head_euler_fusion_full_loop"):
            candidate = self.by_name.get(name)
            if candidate and self._record(candidate.name) is None:
                return candidate, (
                    "Compare the full-loop CUDA-graph solver and its fused epilogue "
                    "against the same-scope baseline.")

        horizon_fused = self.by_name.get("vla_executed_horizon_AEEF")
        minimum_horizon_row = self._record("vla_executed_horizon")
        if (horizon_fused and minimum_horizon_row
                and minimum_horizon_row.get("correct")
                and self._record(horizon_fused.name) is None):
            return horizon_fused, (
                "Measure causal-prefix execution with the action-head/Euler epilogue "
                "only after the standalone prefix and cache mechanisms.")

        for name in ("vla_action_time_fused", "vla_vision_gemm",
                     "vla_combined_gemm"):
            candidate = self.by_name.get(name)
            if candidate and self._record(name) is None:
                return candidate, f"Measure the {name} component against the frozen same-batch baseline."

        base = self._record("baseline")
        singles = [
            r for r in self.history
            if r["candidate"] in ("vla_action_gemm", "vla_action_time_fused",
                                  "vla_vision_gemm", "vla_combined_gemm")
            and r.get("correct") and r.get("p50") is not None
        ]
        if base and base.get("correct"):
            action_row = self._record("vla_action_gemm")
            cache_row = self._record("cross_step_expert_kv_cache")
            combo = self.by_name.get("vla_action_gemm+cross_step_expert_kv_cache")
            if (combo and self._record(combo.name) is None
                    and action_row and cache_row
                    and action_row.get("correct") and cache_row.get("correct")
                    and action_row.get("p50") is not None
                    and cache_row.get("p50") is not None
                    and action_row["p50"] < base["p50"] * 0.995):
                return combo, "The action GEMM arm beats baseline and exact cross-denoise prefix K/V reuse is numerically valid; measure their interaction even if standalone cache launch overhead masks its benefit."
        if singles and base and base.get("correct"):
            best_single = min(singles, key=lambda r: r["p50"])
            grouped_name = best_single["candidate"] + "+grouped_5"
            grouped = self.by_name.get(grouped_name)
            if grouped and self._record(grouped_name) is None:
                return grouped, f"Test grouped-5 only on the best measured VLA tier ({best_single['candidate']})."

        collapse = self.by_name.get("action_projection_collapse")
        if collapse and self._record(collapse.name) is None:
            return collapse, "Test the algebraically composed action-input path after the measured VLA GEMM candidates."

        combo = self.by_name.get("vla_action_gemm+projection_collapse")
        if combo and self._record(combo.name) is None:
            return combo, "Cross the independently measured VLA action-GEMM lowering with the action/time projection-collapse rewrite."
        combo_row = self._record("vla_action_gemm+projection_collapse")

        fused_suffix = self.by_name.get("vla_action_suffix_fused")
        if fused_suffix and self._record(fused_suffix.name) is None:
            return fused_suffix, "Test the one-kernel collapsed action/time suffix against the separately measured multi-kernel rewrite."
        fused_row = self._record("vla_action_suffix_fused")

        # Let the critic choose which VLA suffix/GEMM combination deserves a
        # grouped-capture trial; do not privilege the first hand-written branch.
        interaction_rows = [
            r for r in (combo_row, fused_row)
            if r and r.get("correct") and r.get("p50") is not None
            and base and base.get("correct") and base.get("p50") is not None
            and r["p50"] < base["p50"] * 0.995
        ]
        if interaction_rows:
            best_interaction = min(interaction_rows, key=lambda r: r["p50"])
            grouped_name = best_interaction["candidate"] + "+grouped_5"
            grouped_interaction = self.by_name.get(grouped_name)
            if grouped_interaction and self._record(grouped_name) is None:
                return grouped_interaction, (
                    f"Group the best measured interaction ({best_interaction['candidate']}) "
                    "only after it independently beats baseline.")
        temporal = self.by_name.get("action_time_partial_eval")
        if temporal and self._record(temporal.name) is None:
            return temporal, "Test the shared-timestep projection rewrite as the remaining low-risk VLA alternative."
        return None, "All architecture-matched VLA candidates have been evaluated."

    def run(self, evaluator: Callable[[CompilePlan], dict], budget: int = 4):
        """Run bounded autonomous compile/measure/verify rounds."""
        started = time.perf_counter()
        for round_index in range(max(0, int(budget))):
            candidate, reason = self._next_candidate()
            if candidate is None:
                break
            self.decisions.append({
                "round": round_index + 1, "candidate": candidate.name,
                "decision": "compile_and_evaluate", "reason": reason})
            t0 = time.perf_counter()
            try:
                metrics = evaluator(candidate.plan) or {}
                metrics = dict(metrics)
                status = "measured"
            except Exception as exc:
                metrics = {"error": f"{type(exc).__name__}: {str(exc)[:400]}"}
                status = "compile_error"
            finite = bool(metrics.get("finite", False))
            diff = metrics.get("max_abs_diff")
            correct = (status == "measured" and finite and diff is not None
                       and float(diff) <= self.correctness_gate)
            compiler_report = metrics.get("compiler_report") or {}
            if candidate.plan.architecture.get("executed_horizon") == "causal_truncate":
                horizon_report = compiler_report.get("executed_horizon") or {}
                applied = bool(
                    horizon_report.get("enabled")
                    and horizon_report.get("causal_mask_verified")
                    and int(horizon_report.get("executed_horizon", -1))
                        == int(candidate.plan.architecture.get("executed_horizon_steps", -2))
                    and int(horizon_report.get("controller_horizon", -1))
                        == int(self.architecture.get("controller_horizon", -2))
                    and int(horizon_report.get("solver_steps_preserved", -1))
                        == int(self.architecture.get("flow_matching_steps", -2))
                    and int(horizon_report.get("removed_action_tokens_per_solver_step", -1))
                        == int(self.architecture.get("action_chunk_tokens", -2))
                           - int(candidate.plan.architecture.get(
                               "executed_horizon_steps", -3))
                    and horizon_report.get("rtc_enabled") is False
                    and horizon_report.get("expert_weights_changed") is False
                    and horizon_report.get("action_weights_changed") is False
                    and (
                        not candidate.plan.architecture.get(
                            "executed_horizon_preserve_attention_shape", False)
                        or horizon_report.get("attention_shape_preserved") is True
                    )
                    and metrics.get("comparison_scope") == "controller_executed_prefix"
                )
                correct = correct and applied
                if not applied and status == "measured":
                    status = "pass_not_observed"
            if candidate.plan.kernel_tier.startswith("triton_vla"):
                applied = int(compiler_report.get("kernel_tier", {}).get("patched", 0)) > 0
                correct = correct and applied
                if not applied and status == "measured":
                    status = "pass_not_observed"
            if candidate.plan.vla_optimizations:
                expected_pass = candidate.plan.vla_optimizations[0]
                applied = any(
                    p.get("name") == expected_pass and p.get("legal")
                    for p in compiler_report.get("vla_passes", []))
                if expected_pass == "cross_step_expert_kv_cache":
                    cache_report = compiler_report.get("cross_step_expert_kv_cache") or {}
                    applied = bool(
                        applied and cache_report.get("enabled")
                        and cache_report.get("runtime_populated")
                        and int(cache_report.get("n_cached_layers", 0)) > 0
                        and int(cache_report.get("prefix_tokens") or 0) > 0
                        and int(cache_report.get("cache_bytes") or 0) > 0)
                if (expected_pass == "action_head_euler_fusion"
                        and candidate.plan.denoise.cudagraph_scope in (
                            "grouped", "full-loop", "full-chunk")):
                    head_report = compiler_report.get("action_head_euler_fusion") or {}
                    applied = bool(applied and head_report.get("custom_op_captured"))
                correct = correct and applied
                if not applied and status == "measured":
                    status = "pass_not_observed"
            p50 = metrics.get("p50")
            rec = {
                "round": round_index + 1, "candidate": candidate.name,
                "status": status, "correct": bool(correct),
                "error": metrics.get("error"),
                "max_abs_diff": diff, "finite": finite, "p50": p50,
                "p95": metrics.get("p95"),
                "wall_p50_ms": metrics.get("wall_p50_ms"),
                "mae": metrics.get("mae"),
                "comparison_scope": metrics.get("comparison_scope", "full_chunk"),
                "output_shape": metrics.get("output_shape"),
                "compared_shape": metrics.get("compared_shape"),
                "p50_min": metrics.get("p50_min"),
                "p50_max": metrics.get("p50_max"),
                "per_rep_p50": metrics.get("per_rep_p50"),
                "reps": metrics.get("reps"),
                "peak_mem_mb": metrics.get("peak_mem_mb"),
                "timings": metrics.get("timings"),
                "compiler_report": _json_safe({
                    "source": compiler_report.get("source"),
                    "vla_passes": compiler_report.get("vla_passes", []),
                    "regions": compiler_report.get("regions", {}),
                    "kernel_tier": compiler_report.get("kernel_tier"),
                    "vla_fx_gemm": compiler_report.get("vla_fx_gemm"),
                    "vla_action_time_fused": compiler_report.get("vla_action_time_fused"),
                    "cross_step_expert_kv_cache": compiler_report.get("cross_step_expert_kv_cache"),
                    "vla_vision_gemm": compiler_report.get("vla_vision_gemm"),
                    "fx_linear_inventory": compiler_report.get("fx_linear_inventory"),
                    "vision_batch": compiler_report.get("vision_batch"),
                    "executed_horizon": compiler_report.get("executed_horizon"),
                    "action_qkv_fp32_accum": compiler_report.get("action_qkv_fp32_accum"),
                    "mark_step_begin": compiler_report.get("mark_step_begin"),
                    "action_head_euler_fusion": compiler_report.get("action_head_euler_fusion"),
                }),
                "plan": candidate.plan.to_dict(),
                "execution_fingerprint": candidate.plan.execution_fingerprint(),
                "evaluation_wall_s": round(time.perf_counter() - t0, 3),
                "rationale": candidate.rationale,
            }
            self.history.append(rec)
            if correct and p50 is not None:
                if self.best is None or float(p50) < float(self.best["p50"]):
                    self.best = rec
            self.decisions.append({
                "round": round_index + 1, "candidate": candidate.name,
                "decision": "accept" if correct else "reject",
                "reason": ("numeric gate passed" if correct else
                           f"correctness gate failed: finite={finite}, max_abs_diff={diff}, "
                           f"gate={self.correctness_gate}, status={status}"),
                "measured_p50_ms": p50,
                "best_so_far_ms": self.best["p50"] if self.best else None,
            })
        baseline = self._record("baseline")
        valid = [r for r in self.history if r.get("correct") and r.get("p50") is not None]
        wall_valid = [
            r for r in self.history
            if r.get("correct") and r.get("wall_p50_ms") is not None
        ]
        wall_best = min(
            wall_valid, key=lambda row: float(row["wall_p50_ms"])
        ) if wall_valid else None
        best = self.best
        selection_policy = {
            "near_tie_relative_tolerance": 0.005,
            "tie_breaker": "prefer fewer/less invasive rewrites within the 0.5% noise band",
        }
        if valid:
            raw_min = min(float(r["p50"]) for r in valid)
            near = [r for r in valid if float(r["p50"]) <= raw_min * 1.005]
            def _complexity(row):
                name = row["candidate"]
                base_name = name.replace("+grouped_5", "")
                rank = {
                    "baseline": 0,
                    "vla_executed_horizon": 1,
                    "vla_action_gemm": 1,
                    "cross_step_expert_kv_cache": 1,
                    "vla_action_gemm+cross_step_expert_kv_cache": 2,
                    "vla_action_time_fused": 2,
                    "vla_vision_gemm": 2,
                    "vla_combined_gemm": 3,
                    "action_projection_collapse": 2,
                    "vla_action_gemm+projection_collapse": 3,
                    "vla_action_suffix_fused": 2,
                    "action_time_partial_eval": 2,
                }.get(base_name, 4)
                if name.endswith("+grouped_5"):
                    rank += 1
                return (rank, float(row["p50"]))
            best = min(near, key=_complexity)
            selection_policy["raw_min_p50_ms"] = raw_min
            selection_policy["selected_p50_ms"] = float(best["p50"])
        return {
            "format": "flowspec-agentic-vla-v1",
            "architecture": self.architecture,
            "correctness_gate_max_abs": self.correctness_gate,
            "budget": int(budget),
            "evaluations": self.history,
            "decisions": self.decisions,
            "planner_status": self.planner_status,
            "baseline_p50_ms": baseline.get("p50") if baseline else None,
            "baseline_wall_p50_ms": baseline.get("wall_p50_ms") if baseline else None,
            "best_candidate": best.get("candidate") if best else None,
            "best_p50_ms": best.get("p50") if best else None,
            "best_wall_candidate": wall_best.get("candidate") if wall_best else None,
            "best_wall_p50_ms": wall_best.get("wall_p50_ms") if wall_best else None,
            "best_plan": best.get("plan") if best else None,
            "selection_policy": selection_policy,
            "search_wall_s": round(time.perf_counter() - started, 3),
            "pin_policy": "frozen per-batch adopted pin table retained across every arm; newly introduced GEMM shapes are independently autotuned",
        }


__all__ = ["analyze_vla", "VLAAgenticCompiler", "Candidate"]
