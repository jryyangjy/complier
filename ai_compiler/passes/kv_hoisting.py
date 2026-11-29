"""FlowSpec Pass A: Cross-Attention KV Projection Hoisting (LICM).

In SmolVLA's denoising loop, every cross-attention layer recomputes
    expert_key   = expert_k_proj(prefix_K)
    expert_value = expert_v_proj(prefix_V)
on each of the 10 Euler steps. prefix_K/V is invariant across the steps and the
expert weights are frozen, so this projection is loop-invariant. This pass hoists
it: compute expert K/V ONCE per action-chunk and have forward_cross_attn_layer
read the precomputed tensors. Targeted program transform (monkeypatch), consistent
with the Static Cache lowering. Numerically identical (same k_proj/v_proj/inputs).
"""
from __future__ import annotations
import torch


def _vlm(model):
    # model is VLAFlowMatching; the VLM (with expert) is `vlm_with_expert`.
    return model.vlm_with_expert


def _cross_layer_indices(model):
    # Cross-attention layers are those that do NOT run self-attention:
    #   routing: layer_idx % self_attn_every_n_layers == 0 -> self-attn (forward_attn_layer)
    #            otherwise                                  -> cross-attn (forward_cross_attn_layer)
    # Only those read the fixed VLM prefix K/V through the expert k_proj/v_proj (in_features
    # = VLM prefix hidden), so ONLY those are hoistable. Self-attn layers' experts take the
    # expert hidden size as input and must be left untouched.
    vlm = _vlm(model)
    n = vlm.self_attn_every_n_layers
    return [li for li in range(vlm.num_vlm_layers) if n <= 0 or (li % n) != 0]


def prepare_kv_hoisting(model, prefix_k_by_layer, prefix_v_by_layer):
    """Precompute expert K/V for each cross-attn layer from the (fixed) prefix.

    Mirrors smolvlm_with_expert.forward_cross_attn_layer exactly:
        _k = prefix_k.transpose(1,2).to(dtype).reshape(B, seq, H*D)
        expert_k = k_proj(_k).view(B, seq, H', D')
    """
    vlm = _vlm(model)
    models = [vlm.get_vlm_model().text_model, vlm.lm_expert]
    model_layers = vlm.get_model_layers(models)
    n = vlm.num_vlm_layers
    ekey = [None]*n; evals = [None]*n
    cross = set(_cross_layer_indices(model))
    for li in range(n):
        if li not in cross:
            continue
        el = model_layers[1][li]
        ks = prefix_k_by_layer[li].transpose(1, 2)
        _k = ks.to(el.self_attn.k_proj.weight.dtype).reshape(*ks.shape[:2], -1)
        ekey[li] = el.self_attn.k_proj(_k).view(*_k.shape[:-1], -1, el.self_attn.head_dim).clone()
        vs = prefix_v_by_layer[li].transpose(1, 2)
        _v = vs.to(el.self_attn.v_proj.weight.dtype).reshape(*vs.shape[:2], -1)
        evals[li] = el.self_attn.v_proj(_v).view(*_v.shape[:-1], -1, el.self_attn.head_dim).clone()
    # Tuples (not dict) so a loop-unrolled `layer_idx` indexes a static position -> the
    # tensors trace as constant graph inputs instead of forcing a data-dependent graph break.
    # .clone() promotes inference tensors to normal tensors (keeps CUDA-graph capture happy).
    return tuple(ekey), tuple(evals)


def install_kv_hoisting(model, ekey, evals):
    """Monkeypatch forward_cross_attn_layer to use precomputed expert K/V.

    Faithful copy of the original with ONLY the two k_proj/v_proj lines replaced
    by the hoisted tensors. `self` here is the SmolVLMWithExpertModel instance.
    Returns uninstall().
    """
    import lerobot.policies.smolvla.smolvlm_with_expert as m
    CLS = m.SmolVLMWithExpertModel
    apply_rope = m.apply_rope
    original = CLS.forward_cross_attn_layer
    # Store hoisted K/V as module attributes on each cross expert layer's self_attn,
    # mirroring how weights are read (stable constants under CUDA-graph capture).
    vlm = _vlm(model)
    models = [vlm.get_vlm_model().text_model, vlm.lm_expert]
    model_layers = vlm.get_model_layers(models)
    for li in _cross_layer_indices(model):
        sa = model_layers[1][li].self_attn
        sa._flowspec_hoisted_k = ekey[li]
        sa._flowspec_hoisted_v = evals[li]

    def patched(self, model_layers, inputs_embeds, layer_idx, position_ids,
                attention_mask, batch_size, head_dim, use_cache=True,
                past_key_values=None):
        attention_interface = self.get_attention_interface()
        att_outputs = []
        if len(inputs_embeds) == 2 and not past_key_values:
            seq_len = inputs_embeds[0].shape[1]
            position_id, expert_position_id = position_ids[:, :seq_len], position_ids[:, seq_len:]
            prefix_attention_mask = attention_mask[:, :seq_len, :seq_len]
            layer = model_layers[0][layer_idx]
            hidden_states = layer.input_layernorm(inputs_embeds[0])
            input_shape = hidden_states.shape[:-1]
            hidden_shape = (*input_shape, -1, layer.self_attn.head_dim)
            hidden_states = hidden_states.to(dtype=layer.self_attn.q_proj.weight.dtype)
            query_state = layer.self_attn.q_proj(hidden_states).view(hidden_shape)
            key_state = layer.self_attn.k_proj(hidden_states).view(hidden_shape)
            value_states = layer.self_attn.v_proj(hidden_states).view(hidden_shape)
            query_states = apply_rope(query_state, position_id)
            key_states = apply_rope(key_state, position_id)
            att_output = attention_interface(prefix_attention_mask, batch_size, head_dim,
                                             query_states, key_states, value_states)
            att_outputs.append(att_output)
        else:
            expert_position_id = position_ids
        if use_cache and past_key_values is not None:
            key_states = past_key_values.layers[layer_idx].keys.transpose(1, 2)
            value_states = past_key_values.layers[layer_idx].values.transpose(1, 2)
        expert_layer = model_layers[1][layer_idx]
        if expert_layer is not None:
            expert_hidden_states = expert_layer.input_layernorm(inputs_embeds[1])
            expert_input_shape = expert_hidden_states.shape[:-1]
            expert_hidden_shape = (*expert_input_shape, -1, expert_layer.self_attn.head_dim)
            expert_hidden_states = expert_hidden_states.to(
                dtype=expert_layer.self_attn.q_proj.weight.dtype)
            expert_query_state = expert_layer.self_attn.q_proj(expert_hidden_states).view(expert_hidden_shape)
            # ===== HOISTED: precomputed expert K/V (was k_proj/v_proj per step) =====
            # Read from the layer module (stable constant under CUDA-graph capture).
            expert_key_states = expert_layer.self_attn._flowspec_hoisted_k
            expert_value_states = expert_layer.self_attn._flowspec_hoisted_v
            expert_position_id = expert_position_id - torch.min(expert_position_id, dim=1, keepdim=True).values
            expert_attention_mask = attention_mask[:, -inputs_embeds[1].shape[1]:, :expert_key_states.shape[1]:]
            expert_query_states = apply_rope(expert_query_state, expert_position_id)
            att_output = attention_interface(expert_attention_mask, batch_size, head_dim,
                                             expert_query_states, expert_key_states, expert_value_states)
            att_outputs.append(att_output)
        else:
            att_outputs.append(None)
        return att_outputs, past_key_values

    CLS.forward_cross_attn_layer = patched

    def uninstall():
        CLS.forward_cross_attn_layer = original
        for li in _cross_layer_indices(model):
            sa = model_layers[1][li].self_attn
            sa.__dict__.pop("_flowspec_hoisted_k", None)
            sa.__dict__.pop("_flowspec_hoisted_v", None)
    return uninstall
