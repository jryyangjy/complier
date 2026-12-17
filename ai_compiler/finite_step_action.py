"""Finite-step action-time partial evaluation for flow-matching VLA policies.

SmolVLA's inference solver uses a fixed, finite Euler timestep schedule. The
action latent changes at every solver step, but the sinusoidal timestep branch
does not. Its projection can be evaluated once per legal schedule point and
selected from a small bias table at runtime. The action input projection is
kept intact; only the shared timestep branch is partially evaluated.

This preserves every solver evaluation, the full action chunk, and model
weights. The transformation is legal only when the captured timestep schedule
is unique, descending, and shared across each batch.
"""
from __future__ import annotations

import torch
from torch.nn import functional as F


class FiniteStepActionAffine:
    """Action-dependent linear plus a finite table of timestep biases."""

    def __init__(self, action_in, action_weight, bias_table, schedule, output,
                 steps, chunk_size):
        self.action_in = action_in
        self.action_weight = action_weight
        self.bias_table = bias_table
        self.schedule = schedule
        self.output = output
        self.steps = int(steps)
        self.chunk_size = int(chunk_size)

    def _indices(self, timestep, batch_size):
        t = timestep.reshape(-1).to(device=self.schedule.device, dtype=self.schedule.dtype)
        if t.numel() == 1 and batch_size > 1:
            t = t.expand(batch_size)
        if t.numel() != batch_size:
            raise ValueError(
                f"timestep batch {t.numel()} does not match action batch {batch_size}"
            )
        return (self.schedule[:, None] - t[None, :]).abs().argmin(dim=0)

    def forward_timestep(self, noisy_actions, timestep):
        batch_size, token_count = noisy_actions.shape[:2]
        action_emb = self.action_in(noisy_actions)
        indices = self._indices(timestep, batch_size)
        bias = self.bias_table.index_select(0, indices).unsqueeze(1)
        action_term = F.linear(action_emb.float(), self.action_weight.float(), None)
        hidden = (action_term + bias.float()).to(action_emb.dtype)
        embs = self.output(F.silu(hidden))
        pad = torch.ones(batch_size, token_count, dtype=torch.bool, device=embs.device)
        att = torch.ones(batch_size, token_count, dtype=embs.dtype, device=embs.device)
        return embs, pad, att


def capture_solver_steps(policy, model, batch, noise):
    """Capture the actual Euler schedule without changing model outputs."""
    captured = []
    original = model.denoise_step
    reset = getattr(policy, "reset", None)

    def observe(prefix_pad_masks, past_key_values, x_t, timestep, *args, **kwargs):
        captured.append((x_t.detach().clone(), timestep.detach().clone()))
        return original(prefix_pad_masks, past_key_values, x_t, timestep, *args, **kwargs)

    if reset is not None:
        reset()
    model.denoise_step = observe
    try:
        with torch.inference_mode():
            policy.predict_action_chunk(batch, noise=noise)
    finally:
        model.denoise_step = original
        if reset is not None:
            reset()

    steps = int(model.config.num_steps)
    if len(captured) != steps:
        raise RuntimeError(f"expected {steps} solver evaluations, captured {len(captured)}")
    return captured


def install_finite_step_action(
    model, captured_steps, max_abs_tolerance=0.03, controller_horizon=None
):
    """Install schedule-aware action-time partial evaluation; return stats and undo."""
    from lerobot.policies.smolvla.modeling_smolvla import create_sinusoidal_pos_embedding

    steps = int(model.config.num_steps)
    if model.training:
        raise RuntimeError("finite-step action lowering requires eval mode")
    if getattr(model, "_rtc_enabled", lambda: False)():
        raise RuntimeError("finite-step action lowering does not support RTC")
    if len(captured_steps) != steps:
        raise ValueError(f"captured {len(captured_steps)} steps, model expects {steps}")

    ts = [t.detach().reshape(-1) for _, t in captured_steps]
    if not all(t.numel() >= 1 and bool(torch.all(t == t[0])) for t in ts):
        raise ValueError("solver timestep must be scalar and shared across the batch")
    schedule = torch.stack([t[0].float() for t in ts])
    if len(torch.unique(schedule)) != steps or not bool(torch.all(schedule[:-1] > schedule[1:])):
        raise ValueError("solver schedule must be unique and strictly descending")

    action_in = model.action_in_proj
    time_in = model.action_time_mlp_in
    time_out = model.action_time_mlp_out
    hidden, action_dim = action_in.weight.shape
    if time_in.weight.shape != (hidden, 2 * hidden):
        raise ValueError("unsupported action-time projection shape")
    if action_in.weight.dtype != time_in.weight.dtype:
        raise ValueError("action and time projections must have the same dtype")

    dtype = action_in.weight.dtype
    action_weight, time_weight = time_in.weight.detach().float().split(hidden, dim=1)
    time_bias = (
        time_in.bias.detach().float()
        if time_in.bias is not None
        else torch.zeros(hidden, device=time_weight.device, dtype=torch.float32)
    )
    time_emb = create_sinusoidal_pos_embedding(
        schedule, hidden, model.config.min_period, model.config.max_period,
        device=schedule.device,
    ).to(dtype=dtype)

    # The timestep branch is constant for each solver stage and shared by all
    # action tokens. Evaluate it once per stage; preserve action_in_proj and its
    # native rounding boundary, then add the selected bias in FP32.
    # Keep the precomputed branch in FP32 until it is added to the
    # action-dependent FP32 accumulator. Casting this table to BF16 first
    # would introduce an extra rounding boundary absent from the original
    # concatenated action/time linear.
    bias_table = F.linear(time_emb.float(), time_weight, time_bias).contiguous()
    action_weight = action_weight.contiguous()
    lowered = FiniteStepActionAffine(
        action_in, action_weight, bias_table, schedule, time_out,
        steps, model.config.chunk_size,
    )

    buffer_names = (
        "_flowspec_finite_step_weight",
        "_flowspec_finite_step_bias_table",
        "_flowspec_finite_step_schedule",
    )
    if any(hasattr(model, name) for name in buffer_names):
        raise RuntimeError("finite-step action buffers are already installed")
    model.register_buffer(buffer_names[0], action_weight, persistent=False)
    model.register_buffer(buffer_names[1], bias_table, persistent=False)
    model.register_buffer(buffer_names[2], schedule, persistent=False)

    original_suffix = model.embed_suffix
    per_step_errors = []

    def embed_suffix(noisy_actions, timestep, *args, **kwargs):
        if args or kwargs:
            return original_suffix(noisy_actions, timestep, *args, **kwargs)
        batch_size, token_count = noisy_actions.shape[:2]
        action_emb = model.action_in_proj(noisy_actions)
        t = timestep.reshape(-1).to(
            device=model._flowspec_finite_step_schedule.device,
            dtype=model._flowspec_finite_step_schedule.dtype,
        )
        if t.numel() == 1 and batch_size > 1:
            t = t.expand(batch_size)
        if t.numel() != batch_size:
            raise ValueError(
                f"timestep batch {t.numel()} does not match action batch {batch_size}"
            )
        indices = (
            model._flowspec_finite_step_schedule[:, None] - t[None, :]
        ).abs().argmin(dim=0)
        bias = model._flowspec_finite_step_bias_table.index_select(
            0, indices
        ).unsqueeze(1)
        action_term = F.linear(
            action_emb.float(), model._flowspec_finite_step_weight.float(), None
        )
        hidden = (action_term + bias.float()).to(action_emb.dtype)
        action_time_emb = model.action_time_mlp_out(F.silu(hidden))
        device = action_time_emb.device
        pad_masks = torch.ones(
            batch_size, token_count, dtype=torch.bool, device=device
        )
        att_masks = torch.ones(
            batch_size, token_count, dtype=action_time_emb.dtype, device=device
        )
        return action_time_emb, pad_masks, att_masks

    with torch.inference_mode():
        for index, (x, timestep) in enumerate(captured_steps):
            ref, ref_pad, ref_att = original_suffix(x, timestep)
            out, pad, att = lowered.forward_timestep(x, timestep)
            if (out.shape != ref.shape or out.dtype != ref.dtype
                    or not torch.equal(pad, ref_pad)
                    or not torch.equal(att, ref_att)
                    or not bool(torch.isfinite(out).all())):
                for name in buffer_names:
                    delattr(model, name)
                raise RuntimeError(
                    f"finite-step action lowering shape/dtype/mask failure at step {index}"
                )
            per_step_errors.append(float((out.float() - ref.float()).abs().max()))

    max_error = max(per_step_errors, default=0.0)
    if max_error > max_abs_tolerance:
        for name in buffer_names:
            delattr(model, name)
        raise RuntimeError(
            f"finite-step action lowering numerical gate failed: "
            f"{max_error:.8g} > {max_abs_tolerance:.8g}"
        )

    model.embed_suffix = embed_suffix
    model._flowspec_finite_step_action = lowered
    chunk = int(model.config.chunk_size)
    old_macs = chunk * (action_dim * hidden + 2 * hidden * hidden)
    new_macs = chunk * (action_dim * hidden + hidden * hidden)
    suffix_before = steps * chunk * (
        action_dim * hidden + 3 * hidden * hidden
    )
    suffix_after = steps * chunk * (
        action_dim * hidden + 2 * hidden * hidden
    )
    stats = {
        "enabled": True,
        "method": "finite_step_action_time_partial_evaluation",
        "steps": steps,
        "schedule": schedule.tolist(),
        "action_dim": int(action_dim),
        "hidden_dim": int(hidden),
        "chunk_size": chunk,
        "controller_horizon": (
            int(controller_horizon) if controller_horizon is not None else None
        ),
        "static_step_dispatch": False,
        "runtime_timestep_index_lookup": True,
        "lookup": "device-side nearest index over the captured fixed Euler schedule",
        "action_input_projection_preserved": True,
        "time_branch_precomputed": True,
        "solver_steps_preserved": True,
        "full_action_chunk_preserved": True,
        "weights_changed": False,
        "per_step_suffix_max_abs": per_step_errors,
        "max_abs": max_error,
        "max_abs_tolerance": max_abs_tolerance,
        "affine_macs_before_per_step": old_macs,
        "affine_macs_after_per_step": new_macs,
        "affine_macs_saved_per_chunk": steps * (old_macs - new_macs),
        "action_suffix_linear_macs_before_per_chunk": suffix_before,
        "action_suffix_linear_macs_after_per_chunk": suffix_after,
        "action_suffix_linear_macs_saved_per_chunk": suffix_before - suffix_after,
        "action_suffix_linear_macs_reduction": (
            (suffix_before - suffix_after) / suffix_before
            if suffix_before else 0.0
        ),
        "bias_table_bytes": bias_table.numel() * bias_table.element_size(),
    }

    def cleanup():
        model.embed_suffix = original_suffix
        for name in (*buffer_names, "_flowspec_finite_step_action"):
            if hasattr(model, name):
                delattr(model, name)

    return stats, cleanup


def self_test():
    from torch import nn
    from lerobot.policies.smolvla.modeling_smolvla import create_sinusoidal_pos_embedding

    torch.manual_seed(13)
    steps, batch, chunk, action_dim, hidden = 10, 2, 50, 32, 64
    for dtype in (torch.float32, torch.bfloat16):
        action_in = nn.Linear(action_dim, hidden, dtype=dtype)
        time_in = nn.Linear(2 * hidden, hidden, dtype=dtype)
        time_out = nn.Linear(hidden, hidden, dtype=dtype)
        schedule = torch.linspace(1.0, 0.1, steps)
        time_emb = create_sinusoidal_pos_embedding(
            schedule, hidden, 4e-3, 4.0, device=schedule.device
        ).to(dtype=dtype)
        action_weight, time_weight = time_in.weight.detach().float().split(
            hidden, dim=1
        )
        bias_table = F.linear(
            time_emb.float(), time_weight,
            time_in.bias.detach().float(),
        )
        lowered = FiniteStepActionAffine(
            action_in, action_weight, bias_table, schedule, time_out, steps, chunk
        )

        max_error = 0.0
        for index in range(steps):
            x = torch.randn(batch, chunk, action_dim, dtype=dtype)
            t = schedule[index].expand(batch)
            action_emb = action_in(x)
            time = create_sinusoidal_pos_embedding(
                t, hidden, 4e-3, 4.0, device=t.device
            ).to(dtype=action_emb.dtype).unsqueeze(1).expand_as(action_emb)
            ref = time_out(F.silu(time_in(torch.cat((action_emb, time), dim=-1))))
            out, pad, att = lowered.forward_timestep(x, t)
            error = float((out.float() - ref.float()).abs().max().detach())
            max_error = max(max_error, error)
            assert pad.all() and att.all()
        assert max_error <= 0.03, (dtype, max_error)
        print(f"finite-step action partial-eval {dtype} max_abs={max_error:.6g}", flush=True)


if __name__ == "__main__":
    self_test()
