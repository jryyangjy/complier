"""Finite-step action-time partial evaluation for flow-matching VLA policies.

The official SmolVLA solver uses a fixed finite Euler time grid. At each step,
the action latent changes but the sinusoidal timestep embedding is known from
the step index. This pass partially evaluates the timestep branch and folds
the two consecutive action/time affine maps into a step-indexed affine map.

Unlike DP-Cache or solver reuse, it does not skip an expert evaluation, reuse
an approximate velocity, change the Euler grid, or alter the model weights.
Only the action-time input projection is specialized. Numerical reassociation
is gated against the original suffix embedding on every captured solver step.
"""
from __future__ import annotations

import torch
from torch.nn import functional as F


class FiniteStepActionAffine:
    """Stage-indexed action/time lowering with two precision modes.

    The affine mode is the older fully composed action projection. The
    time_branch mode preserves action projection rounding boundaries while
    evaluating the shared timestep half once per Euler stage.
    """

    def __init__(
        self, output, steps, chunk_size, *, mode,
        weight=None, bias_table=None,
        action_in=None, action_weight=None, time_table=None, bias=None,
    ):
        self.mode = mode
        self.output = output
        self.steps = int(steps)
        self.chunk_size = int(chunk_size)
        self.weight = weight
        self.bias_table = bias_table
        self.action_in = action_in
        self.action_weight = action_weight
        self.time_table = time_table
        self.bias = bias

    def forward_step(self, noisy_actions, step_index):
        index = int(step_index)
        if not 0 <= index < self.steps:
            raise IndexError(f"solver step {index} outside [0,{self.steps})")
        if self.mode == "affine":
            bias = self.bias_table[index].view(1, 1, -1)
            hidden = F.linear(noisy_actions, self.weight) + bias
        elif self.mode == "time_branch":
            # Preserve the original action_in_proj rounding boundary. Only the
            # timestep half is stage-specialized and shared across all C tokens.
            action_emb = self.action_in(noisy_actions)
            action_term = F.linear(action_emb, self.action_weight, None)
            time_term = self.time_table[index].view(1, 1, -1)
            hidden = action_term + time_term
            if self.bias is not None:
                hidden = hidden + self.bias.view(1, 1, -1)
        else:
            raise RuntimeError(f"unknown finite-step lowering mode: {self.mode}")
        embs = self.output(F.silu(hidden))
        b, n, _ = embs.shape
        pad = torch.ones(b, n, dtype=torch.bool, device=embs.device)
        att = torch.ones(b, n, dtype=embs.dtype, device=embs.device)
        return embs, pad, att

def capture_solver_steps(policy, model, batch, noise):
    """Capture the actual fixed Euler schedule without changing model outputs."""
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
    model, captured_steps, max_abs_tolerance=0.03, mode="affine"
):
    """Install the step-indexed action affine lowering and return (stats, undo)."""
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
    h, action_dim = action_in.weight.shape
    if time_in.weight.shape != (h, 2 * h):
        raise ValueError("unsupported action-time projection shape")
    if action_in.weight.dtype != time_in.weight.dtype:
        raise ValueError("action and time projections must have the same dtype")

    dtype = action_in.weight.dtype
    if mode not in ("affine", "time_branch"):
        raise ValueError(f"unsupported finite-step action mode: {mode}")

    time_emb = create_sinusoidal_pos_embedding(
        schedule, h, model.config.min_period, model.config.max_period,
        device=schedule.device,
    ).to(dtype=dtype)

    if mode == "affine":
        # Legacy fully composed action projection; retained as an ablation.
        wa, wt = time_in.weight.detach().float().split(h, dim=1)
        wi = action_in.weight.detach().float()
        bi = (action_in.bias.detach().float() if action_in.bias is not None
              else torch.zeros(h, device=wi.device, dtype=torch.float32))
        bt = (time_in.bias.detach().float() if time_in.bias is not None
              else torch.zeros(h, device=wi.device, dtype=torch.float32))
        weight = (wa @ wi).to(dtype).contiguous()
        bias_table = (F.linear(time_emb.float(), wt, bt) + wa @ bi).to(dtype).contiguous()
        lowered = FiniteStepActionAffine(
            time_out, steps, model.config.chunk_size,
            mode="affine", weight=weight, bias_table=bias_table,
        )
        static_precompute_macs = steps * 2 * h * h
        time_table_bytes = int(bias_table.numel() * bias_table.element_size())
    else:
        # FS-APE time-branch hoisting: retain the original dynamic action
        # projections and their rounding boundaries. Precompute only W_t phi(t_k);
        # the time branch is then broadcast over all C action tokens.
        action_weight = time_in.weight.detach()[:, :h].contiguous()
        time_weight = time_in.weight.detach()[:, h:].contiguous()
        time_table = F.linear(time_emb, time_weight, None).detach().contiguous()
        bias = time_in.bias.detach().clone() if time_in.bias is not None else None
        lowered = FiniteStepActionAffine(
            time_out, steps, model.config.chunk_size,
            mode="time_branch", action_in=action_in,
            action_weight=action_weight, time_table=time_table, bias=bias,
        )
        static_precompute_macs = steps * h * h
        time_table_bytes = int(time_table.numel() * time_table.element_size())

    original_sample = model.sample_actions
    original_step = model.denoise_step
    original_suffix = model.embed_suffix
    state = {"active": False, "step": 0, "current_step": -1}

    per_step_errors = []
    with torch.inference_mode():
        for index, (x, timestep) in enumerate(captured_steps):
            ref, ref_pad, ref_att = original_suffix(x, timestep)
            out, pad, att = lowered.forward_step(x, index)
            if (out.shape != ref.shape or out.dtype != ref.dtype
                    or not torch.equal(pad, ref_pad)
                    or not torch.equal(att, ref_att)
                    or not bool(torch.isfinite(out).all())):
                raise RuntimeError(f"finite-step action lowering shape/dtype/mask failure at step {index}")
            error = float((out.float() - ref.float()).abs().max())
            per_step_errors.append(error)
    max_error = max(per_step_errors, default=0.0)
    if max_error > max_abs_tolerance:
        raise RuntimeError(
            f"finite-step action lowering numerical gate failed: {max_error:.8g} "
            f"> {max_abs_tolerance:.8g}"
        )

    def begin_request():
        if state["active"]:
            raise RuntimeError("re-entrant SmolVLA action request is unsupported")
        state["active"] = True
        state["step"] = 0
        state["current_step"] = -1

    def end_request(validate=True):
        count = state["step"]
        state["active"] = False
        state["step"] = 0
        state["current_step"] = -1
        if validate and count != steps:
            raise RuntimeError(f"solver executed {count} steps, expected {steps}")

    def sample_actions(*args, **kwargs):
        begin_request()
        try:
            result = original_sample(*args, **kwargs)
            end_request(validate=True)
            return result
        finally:
            if state["active"]:
                end_request(validate=False)

    def denoise_step(prefix_pad_masks, past_key_values, x_t, timestep, *args, **kwargs):
        if state["active"]:
            index = state["step"]
            if index >= steps:
                raise RuntimeError("solver exceeded its compiled finite-step schedule")
            state["current_step"] = index
            state["step"] = index + 1
        return original_step(prefix_pad_masks, past_key_values, x_t, timestep, *args, **kwargs)

    def embed_suffix(noisy_actions, timestep, *args, **kwargs):
        if state["active"] and not args and not kwargs:
            return lowered.forward_step(noisy_actions, state["current_step"])
        return original_suffix(noisy_actions, timestep, *args, **kwargs)

    model.sample_actions = sample_actions
    model.denoise_step = denoise_step
    model.embed_suffix = embed_suffix
    model._flowspec_finite_step_action = lowered
    model._flowspec_begin_action_request = begin_request
    model._flowspec_end_action_request = end_request

    chunk = int(model.config.chunk_size)
    old_macs = chunk * (action_dim * h + 2 * h * h)
    if mode == "affine":
        new_macs = chunk * action_dim * h
    else:
        new_macs = chunk * (action_dim * h + h * h)
    stats = {
        "method": "finite_step_action_time_partial_evaluation",
        "mode": mode,
        "action_projection_composed": mode == "affine",
        "time_branch_precomputed": mode == "time_branch",
        "steps": steps,
        "schedule": schedule.tolist(),
        "action_dim": action_dim,
        "hidden_dim": h,
        "chunk_size": chunk,
        "static_step_dispatch": True,
        "runtime_timestep_index_lookup": False,
        "per_step_suffix_max_abs": per_step_errors,
        "max_abs": max_error,
        "max_abs_tolerance": max_abs_tolerance,
        "affine_macs_before_per_step": old_macs,
        "affine_macs_after_per_step": new_macs,
        "affine_macs_saved_per_chunk": steps * (old_macs - new_macs),
        "static_precompute_macs": static_precompute_macs,
        "time_table_bytes": time_table_bytes,
    }

    def cleanup():
        model.sample_actions = original_sample
        model.denoise_step = original_step
        model.embed_suffix = original_suffix
        for name in ("_flowspec_finite_step_action", "_flowspec_begin_action_request",
                     "_flowspec_end_action_request"):
            if hasattr(model, name):
                delattr(model, name)

    return stats, cleanup


def self_test():
    import torch
    from torch import nn
    from lerobot.policies.smolvla.modeling_smolvla import create_sinusoidal_pos_embedding

    torch.manual_seed(13)
    steps, batch, chunk, action_dim, hidden = 10, 2, 50, 32, 64
    action_in = nn.Linear(action_dim, hidden, dtype=torch.float32)
    time_in = nn.Linear(2 * hidden, hidden, dtype=torch.float32)
    time_out = nn.Linear(hidden, hidden, dtype=torch.float32)
    schedule = torch.linspace(1.0, 0.1, steps)
    time_emb = create_sinusoidal_pos_embedding(
        schedule, hidden, 4e-3, 4.0, device=schedule.device
    ).to(dtype=action_in.weight.dtype)
    wa, wt = time_in.weight.detach().float().split(hidden, dim=1)
    bi = action_in.bias.detach().float()
    bt = time_in.bias.detach().float()
    w = (wa @ action_in.weight.detach().float()).contiguous()
    bias_table = (F.linear(time_emb.float(), wt, bt) + wa @ bi).contiguous()
    legacy = FiniteStepActionAffine(
        time_out, steps, chunk, mode="affine",
        weight=w, bias_table=bias_table,
    )
    action_weight = time_in.weight.detach()[:, :hidden].contiguous()
    time_weight = time_in.weight.detach()[:, hidden:].contiguous()
    time_table = F.linear(time_emb, time_weight, None)
    time_branch = FiniteStepActionAffine(
        time_out, steps, chunk, mode="time_branch",
        action_in=action_in, action_weight=action_weight,
        time_table=time_table, bias=time_in.bias.detach(),
    )

    for index in range(steps):
        x = torch.randn(batch, chunk, action_dim)
        t = schedule[index].expand(batch)
        a = action_in(x)
        te = create_sinusoidal_pos_embedding(
            t, hidden, 4e-3, 4.0, device=t.device
        ).to(dtype=a.dtype).unsqueeze(1).expand_as(a)
        ref = time_out(F.silu(time_in(torch.cat((a, te), dim=-1))))
        for lowered in (legacy, time_branch):
            out, pad, att = lowered.forward_step(x, index)
            torch.testing.assert_close(out, ref, atol=2e-5, rtol=2e-5)
            assert pad.all() and att.all()
    print("finite-step affine + time-branch self-test PASS", flush=True)


if __name__ == "__main__":
    self_test()
