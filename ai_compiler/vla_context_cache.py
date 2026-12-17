"""Cross-denoise reuse of static VLM-to-action-expert K/V projections.

SmolVLA computes the VLM prefix once, stores its self-attention K/V, and then
runs the action expert for every flow-matching solver step. In cross-attention
layers, the expert re-projects those unchanged prefix K/V through its own
k_proj/v_proj on every solver step. This pass moves those projections to the
prefix-prefill boundary and reuses them across the entire denoise trajectory.

No action step, weight, attention mask, or model output is approximated.
"""
from __future__ import annotations
from types import MethodType

_CACHE_ATTR = "_flowspec_expert_cross_kv"


def _cross_layer_indices(model):
    if "cross" not in str(getattr(model, "attention_mode", "")):
        return []
    every = int(getattr(model, "self_attn_every_n_layers", 0))
    n = int(getattr(model, "num_vlm_layers", 0))
    models = [model.get_vlm_model().text_model, model.lm_expert]
    model_layers = model.get_model_layers(models)
    indices = []
    for i in range(n):
        if every > 0 and i % every == 0:
            continue
        if model_layers[1][i] is not None:
            indices.append(i)
    return indices


def _precompute_expert_cross_kv(model, past_key_values, indices):
    projected = {}
    models = [model.get_vlm_model().text_model, model.lm_expert]
    model_layers = model.get_model_layers(models)
    for layer_idx in indices:
        expert_layer = model_layers[1][layer_idx]
        kv = past_key_values.layers[layer_idx]
        key_states = kv.keys.transpose(1, 2)
        value_states = kv.values.transpose(1, 2)
        k_proj = expert_layer.self_attn.k_proj
        v_proj = expert_layer.self_attn.v_proj
        key_input = key_states.to(dtype=k_proj.weight.dtype).reshape(
            *key_states.shape[:2], -1)
        value_input = value_states.to(dtype=v_proj.weight.dtype).reshape(
            *value_states.shape[:2], -1)
        head_dim = int(expert_layer.self_attn.head_dim)
        expert_key = k_proj(key_input).view(
            *key_input.shape[:-1], -1, head_dim)
        expert_value = v_proj(value_input).view(
            *value_input.shape[:-1], -1, head_dim)
        projected[layer_idx] = (expert_key, expert_value)
    setattr(past_key_values, _CACHE_ATTR, projected)
    return projected


def install_cross_step_expert_kv_cache(model, report, solver_steps=1):
    """Install an exact per-request cross-attention K/V cache and return rollback."""
    vlm = model.vlm_with_expert
    original_forward = vlm.forward
    original_cross = vlm.forward_cross_attn_layer
    indices = _cross_layer_indices(vlm)
    if not indices:
        report["cross_step_expert_kv_cache"] = {
            "enabled": False, "reason": "no eligible cross-attention expert layers",
            "cached_layers": [], "n_cached_layers": 0,
        }
        report.setdefault("vla_passes", []).append({
            "name": "cross_step_expert_kv_cache", "legal": False,
            "reason": "no eligible cross-attention expert layers"})
        return lambda: None

    state = {
        "enabled": True, "cached_layers": list(indices),
        "n_cached_layers": len(indices), "solver_steps": int(solver_steps),
        "prefix_tokens": None, "cache_bytes": 0,
        "expert_kv_projection_calls_per_step": 2 * len(indices),
        "projection_calls_avoided_per_action_chunk":
            2 * len(indices) * max(0, int(solver_steps) - 1),
        "cache_scope": "one DynamicCache object / one observation request",
        "semantics": "exact cached expert K/V; no solver-step reduction or weight change",
    }
    report["cross_step_expert_kv_cache"] = state
    report.setdefault("vla_passes", []).append({
        "name": "cross_step_expert_kv_cache", "legal": True,
        "target": "SmolVLMWithExpertModel.forward_cross_attn_layer",
        "layers": list(indices),
        "reuse_scope": "same VLM prefix across all flow-matching solver steps",
        "projection_calls_avoided_per_action_chunk":
            state["projection_calls_avoided_per_action_chunk"],
    })

    def forward_with_prefill_cache(
        self, attention_mask=None, position_ids=None, past_key_values=None,
        inputs_embeds=None, use_cache=None,
    ):
        result = original_forward(
            attention_mask=attention_mask, position_ids=position_ids,
            past_key_values=past_key_values, inputs_embeds=inputs_embeds,
            use_cache=use_cache,
        )
        is_prefix_prefill = (
            bool(use_cache) and past_key_values is None
            and inputs_embeds is not None and len(inputs_embeds) == 2
            and inputs_embeds[0] is not None and inputs_embeds[1] is None
        )
        if is_prefix_prefill:
            cache = result[1]
            if cache is not None:
                projected = _precompute_expert_cross_kv(self, cache, indices)
                state["prefix_tokens"] = int(projected[indices[0]][0].shape[1])
                state["cache_bytes"] = int(sum(
                    k.numel() * k.element_size() + v.numel() * v.element_size()
                    for k, v in projected.values()))
                state["runtime_populated"] = True
            else:
                state["runtime_populated"] = False
                state["skip_reason"] = "prefix prefill returned no DynamicCache"
        return result

    def cross_attn_with_cached_kv(
        self, model_layers, inputs_embeds, layer_idx, position_ids,
        attention_mask, batch_size, head_dim, use_cache=True,
        past_key_values=None,
    ):
        cache = (getattr(past_key_values, _CACHE_ATTR, None)
                 if past_key_values is not None else None)
        pair = cache.get(layer_idx) if cache is not None else None
        if pair is None or not use_cache or inputs_embeds[1] is None:
            return original_cross(
                model_layers, inputs_embeds, layer_idx, position_ids,
                attention_mask, batch_size, head_dim, use_cache=use_cache,
                past_key_values=past_key_values,
            )

        expert_layer = model_layers[1][layer_idx]
        if expert_layer is None:
            return [None], past_key_values
        expert_hidden_states = expert_layer.input_layernorm(inputs_embeds[1])
        expert_input_shape = expert_hidden_states.shape[:-1]
        expert_hidden_shape = (
            *expert_input_shape, -1, expert_layer.self_attn.head_dim)
        expert_hidden_states = expert_hidden_states.to(
            dtype=expert_layer.self_attn.q_proj.weight.dtype)
        expert_query_state = expert_layer.self_attn.q_proj(
            expert_hidden_states).view(expert_hidden_shape)

        expert_key_states, expert_value_states = pair
        apply_rope = original_cross.__func__.__globals__["apply_rope"]
        expert_position_id = (
            position_ids - position_ids.min(dim=1, keepdim=True).values)
        expert_attention_mask = attention_mask[
            :, -inputs_embeds[1].shape[1]:, :expert_key_states.shape[1]]
        expert_query_states = apply_rope(
            expert_query_state, expert_position_id)
        att_output = self.get_attention_interface()(
            expert_attention_mask, batch_size, head_dim,
            expert_query_states, expert_key_states, expert_value_states,
        )
        return [att_output], past_key_values

    vlm.forward = MethodType(forward_with_prefill_cache, vlm)
    vlm.forward_cross_attn_layer = MethodType(cross_attn_with_cached_kv, vlm)

    def restore():
        vlm.forward = original_forward
        vlm.forward_cross_attn_layer = original_cross

    return restore


__all__ = ["install_cross_step_expert_kv_cache"]
