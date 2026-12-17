"""Executed-horizon causal truncation for action-chunk VLA inference.

SmolVLA marks every action suffix token as a new causal-attention block. Thus
action query i can attend to the multimodal prefix and action tokens <= i, but
never to future action tokens. If the controller executes only the first H
actions of a chunk of length C, the first H outputs are independent of tokens
H..C-1. This pass executes the exact original model on H action tokens rather
than C, preserving all flow-matching steps and all weights.
"""
from __future__ import annotations


def _resolve_horizons(controller_horizon, full_chunk, compute_horizon=None):
    controller_horizon = int(controller_horizon)
    full_chunk = int(full_chunk)
    compute_horizon = controller_horizon if compute_horizon is None else compute_horizon
    if type(compute_horizon) is not int:
        raise TypeError(f"compute horizon must be an integer, got {type(compute_horizon).__name__}")
    if not 0 < controller_horizon <= full_chunk:
        raise ValueError(
            f"invalid controller horizon {controller_horizon} for chunk {full_chunk}"
        )
    if not controller_horizon <= compute_horizon <= full_chunk:
        raise ValueError(
            f"compute horizon {compute_horizon} must cover controller horizon "
            f"{controller_horizon} and fit chunk {full_chunk}"
        )
    return controller_horizon, compute_horizon


def install_executed_horizon(
    policy, model, horizon=None, preserve_projection_shape=False,
    preserve_qkv_shape=False, preserve_attention_shape=False,
):
    from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks

    full_chunk = int(model.config.chunk_size)
    controller_horizon = int(getattr(
        policy.config, "n_action_steps",
        getattr(model.config, "n_action_steps", full_chunk),
    ))
    controller_horizon, horizon = _resolve_horizons(
        controller_horizon, full_chunk, horizon
    )
    if horizon == full_chunk:
        return {
            "method": "executed_horizon_causal_truncation",
            "enabled": False,
            "reason": "compute horizon equals model chunk size",
            "full_chunk": full_chunk,
            "compute_horizon": horizon,
            "executed_horizon": horizon,
            "controller_horizon": controller_horizon,
        }, (lambda: None)
    if preserve_attention_shape and not preserve_qkv_shape:
        raise ValueError(
            "shape-preserving attention requires shape-preserving QKV projections"
        )
    if model.training:
        raise RuntimeError("executed-horizon truncation requires eval mode")
    if getattr(model, "_rtc_enabled", lambda: False)():
        raise RuntimeError("executed-horizon truncation does not support RTC")

    device = model.action_in_proj.weight.device
    dtype = model.action_in_proj.weight.dtype
    probe = model.action_in_proj.weight.new_zeros(
        (1, full_chunk, model.config.max_action_dim)
    )
    timestep = probe.new_ones((1,), dtype=__import__("torch").float32)
    _, pad, att = model.embed_suffix(probe, timestep)
    mask = make_att_2d_masks(pad, att)
    expected = __import__("torch").tril(
        __import__("torch").ones((full_chunk, full_chunk), dtype=__import__("torch").bool, device=device)
    )[None, :, :]
    if not __import__("torch").equal(mask, expected):
        raise RuntimeError("action suffix is not a fully valid causal prefix; refusing truncation")

    original_sample = model.sample_actions
    original_chunk = full_chunk
    state = {"active": False}

    # Keep the BF16 GEMM row count identical to the full-chunk reference while
    # trimming the quadratic attention itself to HxH. This prevents cuBLAS from
    # selecting a different BF16 kernel for H versus C rows, which otherwise
    # causes shape-dependent rounding drift in the action prefix.
    import torch
    import torch
import torch.nn.functional as F

    expert = model.vlm_with_expert.lm_expert
    restored_forwards = []
    if preserve_projection_shape:
        projection_modules = [
            model.action_in_proj,
            model.action_time_mlp_in,
            model.action_time_mlp_out,
            model.action_out_proj,
            *[m for m in expert.modules() if isinstance(m, torch.nn.Linear)],
        ]
        projection_mode = "all"
    elif preserve_qkv_shape:
        projection_modules = [
            module
            for layer in expert.layers
            for module in (
                layer.self_attn.q_proj,
                layer.self_attn.k_proj,
                layer.self_attn.v_proj,
            )
        ]
        projection_mode = "qkv"
    else:
        projection_modules = []
        projection_mode = "none"

    seen = set()
    for module in projection_modules:
        if id(module) in seen:
            continue
        seen.add(id(module))
        original_forward = module.forward

        def padded_forward(x, *args, _original=original_forward, **kwargs):
            if x.ndim >= 3 and x.shape[1] < full_chunk:
                seq_len = x.shape[1]
                x = F.pad(x, (0, 0, 0, full_chunk - seq_len))
                y = _original(x, *args, **kwargs)
                return y[:, :seq_len]
            return _original(x, *args, **kwargs)

        module.forward = padded_forward
        restored_forwards.append((module, original_forward))

    def truncate_noise(noise):
        if noise is None:
            return None
        if noise.ndim != 3 or noise.shape[1] not in (full_chunk, horizon):
            raise ValueError(
                f"noise must have action length {full_chunk} or {horizon}, got {tuple(noise.shape)}"
            )
        return noise[:, :horizon, :]

    # Preserve the native Cx(prefix+C) attention reduction when strict
    # prefix equivalence requires it. QKV projections are padded separately
    # above; this wrapper restores the original attention operands and mask
    # shape, then discards only the unused future-query outputs.
    attention_cleanup = (
        install_shape_preserving_attention(model, full_chunk=full_chunk)
        if preserve_attention_shape else None
    )

    # Make the action horizon a plan-time shape contract so FX/Inductor
    # capture sees H rather than tracing the full chunk and recompiling later.
    model.config.chunk_size = horizon

    def sample_actions(*args, **kwargs):
        if state["active"]:
            raise RuntimeError("concurrent/re-entrant action requests are unsupported by static horizon slicing")
        if int(model.config.chunk_size) != horizon:
            raise RuntimeError("model chunk_size changed after causal-horizon specialization")
        if any(kwargs.get(key) is not None for key in
               ("execution_horizon", "inference_delay", "prev_chunk_left_over")):
            raise RuntimeError("static horizon slicing does not support per-request RTC horizon overrides")
        if "noise" in kwargs:
            kwargs = dict(kwargs)
            kwargs["noise"] = truncate_noise(kwargs["noise"])
        elif len(args) >= 6:
            args = list(args)
            args[5] = truncate_noise(args[5])
            args = tuple(args)
        state["active"] = True
        try:
            return original_sample(*args, **kwargs)
        finally:
            state["active"] = False

    model.sample_actions = sample_actions
    model._flowspec_executed_horizon = {
        "full_chunk": full_chunk,
        "horizon": horizon,
        "removed_tokens": full_chunk - horizon,
    }

    stats = {
        "method": "executed_horizon_causal_truncation",
        "enabled": True,
        "full_chunk": full_chunk,
        "executed_horizon": horizon,
        "compute_horizon": horizon,
        "controller_horizon": controller_horizon,
        "removed_action_tokens_per_solver_step": full_chunk - horizon,
        "token_reduction": 1.0 - horizon / full_chunk,
        "self_attention_pair_reduction": 1.0 - (horizon * horizon) / (full_chunk * full_chunk),
        "causal_mask_verified": True,
        "projection_padding_length": full_chunk if projection_mode != "none" else None,
        "projection_padding_mode": projection_mode,
        "attention_shape_preserved": bool(preserve_attention_shape),
        "attention_query_padding_length": full_chunk if preserve_attention_shape else None,
        "solver_steps_preserved": int(model.config.num_steps),
        "expert_weights_changed": False,
        "action_weights_changed": False,
        "rtc_enabled": False,
    }

    def cleanup():
        if attention_cleanup is not None:
            attention_cleanup()
        model.sample_actions = original_sample
        for module, original_forward in restored_forwards:
            module.forward = original_forward
        model.config.chunk_size = original_chunk
        if hasattr(model, "_flowspec_executed_horizon"):
            delattr(model, "_flowspec_executed_horizon")

    return stats, cleanup



def install_shape_preserving_attention(model, full_chunk=None):
    """Keep the native full-chunk attention kernel shape while returning only H queries.

    The causal mask makes padded future K/V columns invisible to the consumed
    prefix. Q/K/V projection and attention work is still bounded by the caller's
    selected policy; this wrapper only pads the attention operands to the
    original chunk shape so BF16 value accumulation uses the same kernel shape
    as the full-chunk reference.
    """
    import torch.nn.functional as F

    vlm = model.vlm_with_expert
    original_attention = vlm.eager_attention_forward
    original_forward_attn = vlm.forward_attn_layer
    had_forward_attn_override = "forward_attn_layer" in vlm.__dict__
    original_forward_attn_override = vlm.__dict__.get("forward_attn_layer")
    full_chunk = int(model.config.chunk_size if full_chunk is None else full_chunk)
    call_state = {"kind": None}

    def shape_preserving_attention(
        attention_mask, batch_size, head_dim, query_states, key_states, value_states
    ):
        query_len = int(query_states.shape[1])
        key_len = int(key_states.shape[1])
        pad_len = full_chunk - query_len
        if 0 < query_len < full_chunk and pad_len > 0 and attention_mask is not None:
            # The SmolVLA forward path distinguishes two different attention
            # contracts. Self-attention appends the current action suffix to
            # the cached VLM prefix (K/V = [prefix, H]); cross-attention reads
            # only the fixed VLM prefix (K/V = [prefix]). The caller tag comes
            # from forward_attn_layer, not a shape heuristic: both paths have
            # key_len > query_len when the prefix is longer than H.
            query_states = F.pad(query_states, (0, 0, 0, 0, 0, pad_len))
            is_self_attention = (
                call_state["kind"] == "self" or key_len == query_len
            )
            if is_self_attention:
                prefix_len = key_len - query_len
                key_prefix = key_states[:, :prefix_len]
                key_suffix = key_states[:, prefix_len:]
                value_prefix = value_states[:, :prefix_len]
                value_suffix = value_states[:, prefix_len:]
                key_suffix = F.pad(
                    key_suffix, (0, 0, 0, 0, 0, pad_len)
                )
                value_suffix = F.pad(
                    value_suffix, (0, 0, 0, 0, 0, pad_len)
                )
                key_states = torch.cat((key_prefix, key_suffix), dim=1)
                value_states = torch.cat((value_prefix, value_suffix), dim=1)
                attention_mask = F.pad(
                    attention_mask, (0, pad_len, 0, pad_len), value=False
                )
            else:
                # Cross-attention's prefix K/V are already identical in B4
                # and B5; pad query rows only, preserving the prefix reduction.
                attention_mask = F.pad(
                    attention_mask, (0, 0, 0, pad_len), value=False
                )
            output = original_attention(
                attention_mask, batch_size, head_dim,
                query_states, key_states, value_states
            )
            return output[:, :query_len]
        return original_attention(
            attention_mask, batch_size, head_dim,
            query_states, key_states, value_states
        )

    def self_attention_forward(*args, **kwargs):
        previous = call_state["kind"]
        call_state["kind"] = "self"
        try:
            return original_forward_attn(*args, **kwargs)
        finally:
            call_state["kind"] = previous

    vlm.eager_attention_forward = shape_preserving_attention
    vlm.forward_attn_layer = self_attention_forward

    def cleanup():
        vlm.eager_attention_forward = original_attention
        if had_forward_attn_override:
            vlm.forward_attn_layer = original_forward_attn_override
        else:
            vlm.__dict__.pop("forward_attn_layer", None)

    return cleanup


def install_fp32_action_qkv_accum(model, layer_indices=None):
    """Use FP32 accumulation for selected Q/K/V linears, then round back to native dtype."""
    import torch.nn.functional as F

    layers = model.vlm_with_expert.lm_expert.layers
    selected = set(range(len(layers))) if layer_indices is None else {
        int(index) for index in layer_indices
    }
    invalid = sorted(index for index in selected if index < 0 or index >= len(layers))
    if invalid:
        raise ValueError(f"action-QKV accumulation layer indices out of range: {invalid}")
    restored = []
    for layer_index, layer in enumerate(layers):
        if layer_index not in selected:
            continue
        for module in (
            layer.self_attn.q_proj,
            layer.self_attn.k_proj,
            layer.self_attn.v_proj,
        ):
            original_forward = module.forward
            output_dtype = module.weight.dtype
            weight_fp32 = module.weight.detach().float()
            bias_fp32 = (
                module.bias.detach().float() if module.bias is not None else None
            )

            def fp32_accum_forward(
                x, _weight=weight_fp32, _bias=bias_fp32, _dtype=output_dtype
            ):
                return F.linear(x.float(), _weight, _bias).to(dtype=_dtype)

            module.forward = fp32_accum_forward
            restored.append((module, original_forward))

    def cleanup():
        for module, original_forward in restored:
            module.forward = original_forward

    return cleanup


def install_fp32_action_qkv(model, layer_indices=None):
    """Upcast selected action-expert Q/K/V projections; preserve other BF16 layers."""
    layers = model.vlm_with_expert.lm_expert.layers
    selected = set(range(len(layers))) if layer_indices is None else {
        int(index) for index in layer_indices
    }
    invalid = sorted(index for index in selected if index < 0 or index >= len(layers))
    if invalid:
        raise ValueError(f"action-QKV layer indices out of range: {invalid}")
    modules = []
    for layer_index, layer in enumerate(layers):
        if layer_index not in selected:
            continue
        for module in (
            layer.self_attn.q_proj,
            layer.self_attn.k_proj,
            layer.self_attn.v_proj,
        ):
            original_dtype = module.weight.dtype
            if original_dtype != __import__("torch").float32:
                module.float()
                modules.append((module, original_dtype))

    def cleanup():
        for module, dtype in modules:
            module.to(dtype=dtype)

    return cleanup

def install_fp32_attention(model):
    """Upcast V only for short action-query attention; leave VLM prefill unchanged."""
    original_attention = model.vlm_with_expert.eager_attention_forward
    action_query_limit = int(model.config.chunk_size)

    def fp32_attention(attention_mask, batch_size, head_dim, query_states, key_states, value_states):
        if query_states.shape[1] <= action_query_limit:
            value_states = value_states.float()
        return original_attention(
            attention_mask, batch_size, head_dim,
            query_states, key_states, value_states
        )

    model.vlm_with_expert.eager_attention_forward = fp32_attention

    def cleanup():
        model.vlm_with_expert.eager_attention_forward = original_attention

    return cleanup

def self_test():
    import torch

    full_chunk, horizon = 50, 10
    att = torch.ones((1, full_chunk), dtype=torch.bool)
    pad = torch.ones((1, full_chunk), dtype=torch.bool)
    mask = torch.cumsum(att, dim=1)[:, None, :] <= torch.cumsum(att, dim=1)[:, :, None]
    expected = torch.tril(torch.ones((1, full_chunk, full_chunk), dtype=torch.bool))
    assert torch.equal(mask, expected)
    assert torch.equal(mask[:, :horizon, :horizon],
                       torch.tril(torch.ones((1, horizon, horizon), dtype=torch.bool)))
    assert not bool(mask[:, :horizon, horizon:].any())
    assert _resolve_horizons(10, 50, 10) == (10, 10)
    assert _resolve_horizons(10, 50, 16) == (10, 16)
    assert _resolve_horizons(10, 50, 20) == (10, 20)
    try:
        _resolve_horizons(10, 50, 8)
    except ValueError:
        pass
    else:
        raise AssertionError("compute horizon shorter than controller horizon was accepted")
    try:
        _resolve_horizons(10, 50, 51)
    except ValueError:
        pass
    else:
        raise AssertionError("compute horizon larger than chunk was accepted")

    class _Attention:
        def eager_attention_forward(self, attention_mask, batch_size, head_dim, query, key, value):
            return value

    class _Config:
        chunk_size = full_chunk

    class _Model:
        config = _Config()
        vlm_with_expert = _Attention()

    dummy = _Model()
    original = dummy.vlm_with_expert.eager_attention_forward
    undo = install_fp32_attention(dummy)
    action = dummy.vlm_with_expert.eager_attention_forward(
        None, 1, 1,
        torch.zeros((1, horizon, 1), dtype=torch.bfloat16),
        torch.zeros((1, horizon, 1), dtype=torch.bfloat16),
        torch.zeros((1, horizon, 1), dtype=torch.bfloat16),
    )
    prefix = dummy.vlm_with_expert.eager_attention_forward(
        None, 1, 1,
        torch.zeros((1, full_chunk + 1, 1), dtype=torch.bfloat16),
        torch.zeros((1, full_chunk + 1, 1), dtype=torch.bfloat16),
        torch.zeros((1, full_chunk + 1, 1), dtype=torch.bfloat16),
    )
    assert action.dtype == torch.float32
    assert prefix.dtype == torch.bfloat16
    undo()
    assert dummy.vlm_with_expert.eager_attention_forward == original

    class _SelfAttention:
        def __init__(self):
            self.q_proj = torch.nn.Linear(2, 2, bias=False).to(torch.bfloat16)
            self.k_proj = torch.nn.Linear(2, 2, bias=False).to(torch.bfloat16)
            self.v_proj = torch.nn.Linear(2, 2, bias=False).to(torch.bfloat16)

    class _Layer:
        def __init__(self):
            self.self_attn = _SelfAttention()

    class _Expert:
        def __init__(self):
            self.layers = [_Layer(), _Layer()]

    class _VLMWithExpert:
        def __init__(self):
            self.lm_expert = _Expert()

    class _QKVModel:
        def __init__(self):
            self.vlm_with_expert = _VLMWithExpert()

    qkv_model = _QKVModel()
    qkv_modules = [
        module
        for layer in qkv_model.vlm_with_expert.lm_expert.layers
        for module in (
            layer.self_attn.q_proj,
            layer.self_attn.k_proj,
            layer.self_attn.v_proj,
        )
    ]
    assert all(module.weight.dtype == torch.bfloat16 for module in qkv_modules)
    qkv_undo = install_fp32_action_qkv(qkv_model)
    assert all(module.weight.dtype == torch.float32 for module in qkv_modules)
    qkv_undo()
    assert all(module.weight.dtype == torch.bfloat16 for module in qkv_modules)
    qkv_partial_undo = install_fp32_action_qkv(qkv_model, layer_indices=[1])
    assert all(module.weight.dtype == torch.bfloat16 for module in qkv_modules[:3])
    assert all(module.weight.dtype == torch.float32 for module in qkv_modules[3:])
    qkv_partial_undo()
    assert all(module.weight.dtype == torch.bfloat16 for module in qkv_modules)

    qkv_forward_before = [module.forward for module in qkv_modules]
    qkv_accum_undo = install_fp32_action_qkv_accum(qkv_model, layer_indices=[1])
    assert all(module.weight.dtype == torch.bfloat16 for module in qkv_modules)
    assert all(module.forward == qkv_forward_before[i] for i, module in enumerate(qkv_modules[:3]))
    assert all(module.forward != qkv_forward_before[i + 3] for i, module in enumerate(qkv_modules[3:]))
    qkv_accum_undo()
    assert all(module.forward == qkv_forward_before[i] for i, module in enumerate(qkv_modules))
    print("executed-horizon + selective QKV precision/accumulation rollback self-test PASS", flush=True)


if __name__ == "__main__":
    self_test()
