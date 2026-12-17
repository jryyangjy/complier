"""VLA-specific semantic rewrites installed before FX capture/compilation.

SmolVLA repeats one timestep vector across the action chunk, concatenates it
with every action token, then executes one 2H->H Linear. This adapter applies
linearity before expansion:
    W [a_i ; t] + b = W_a a_i + (W_t t + b)
The timestep projection is computed once per denoising step and reused by all
action tokens. No parameters or model semantics are changed; the patch is
inference-only and rolled back by execute_plan.
"""
from __future__ import annotations
from types import MethodType


def action_time_partial_eval(action_emb, time_emb, linear):
    """Factor Linear(cat(action, repeated_time)) without expand/cat allocations."""
    import torch.nn.functional as F
    if action_emb.ndim != 3 or time_emb.ndim != 2:
        raise ValueError("expected action [B,C,H] and time [B,H]")
    batch, chunk, hidden = action_emb.shape
    if tuple(time_emb.shape) != (batch, hidden):
        raise ValueError(f"time shape {tuple(time_emb.shape)} != {(batch, hidden)}")
    if tuple(linear.weight.shape) != (hidden, 2 * hidden):
        raise ValueError(f"weight must be {(hidden, 2 * hidden)}, got {tuple(linear.weight.shape)}")
    action_term = F.linear(action_emb, linear.weight[:, :hidden], None)
    time_term = F.linear(time_emb, linear.weight[:, hidden:], linear.bias)
    return action_term + time_term.unsqueeze(1)



def compose_action_projections(action_in_proj, action_time_mlp_in):
    """Return FP32 composed action weight/bias and separate shared-time weight."""
    import torch
    hidden = int(action_in_proj.out_features)
    if (int(action_time_mlp_in.in_features) != 2 * hidden
            or int(action_time_mlp_in.out_features) != hidden):
        raise ValueError("incompatible SmolVLA action/time projection dimensions")
    w1 = action_in_proj.weight.detach().float()
    b1 = (action_in_proj.bias.detach().float()
          if action_in_proj.bias is not None
          else torch.zeros(hidden, device=w1.device, dtype=torch.float32))
    w2 = action_time_mlp_in.weight.detach().float()
    b2 = (action_time_mlp_in.bias.detach().float()
          if action_time_mlp_in.bias is not None
          else torch.zeros(hidden, device=w1.device, dtype=torch.float32))
    return (torch.matmul(w2[:, :hidden], w1).contiguous(),
            (torch.matmul(w2[:, :hidden], b1) + b2).contiguous(),
            w2[:, hidden:].contiguous())


def install_action_projection_collapse(model, report):
    """Compose SmolVLA's adjacent action-input and action-time linears.

    In embed_suffix there is no nonlinear op between:
        noisy_actions --action_in_proj--> H
        action_emb --slice(W_time_action)--> H
    Therefore W_eff = W_time_action @ W_action_in and
    b_eff = W_time_action @ b_action + b_time are static inference-time
    parameters. The 50-token action chunk now uses one A->H GEMM instead of
    A->H followed by H->H; the shared timestep branch remains one 1xH GEMM.
    """
    import torch
    import torch.nn.functional as F
    from types import MethodType

    original = model.embed_suffix
    fn = getattr(original, "__func__", None)
    namespace = getattr(fn, "__globals__", {})
    sinusoidal = namespace.get("create_sinusoidal_pos_embedding")
    if sinusoidal is None:
        raise RuntimeError("cannot locate SmolVLA create_sinusoidal_pos_embedding")
    action_proj = model.action_in_proj
    time_proj = model.action_time_mlp_in
    hidden = int(model.vlm_with_expert.expert_hidden_size)
    action_dim = int(action_proj.in_features)
    if (int(action_proj.out_features) != hidden
            or int(time_proj.in_features) != 2 * hidden
            or int(time_proj.out_features) != hidden):
        raise RuntimeError("unsupported SmolVLA adjacent action projection shapes")
    # Compose once in FP32; keep constants FP32 for accurate accumulation.
    # The fused path removes the intermediate H-wide activation and the
    # per-action-token HxH projection, while retaining the original BF16
    # rounding boundary immediately before SiLU.
    with torch.no_grad():
        w_eff, b_eff, w_time = compose_action_projections(action_proj, time_proj)

    def optimized_embed_suffix(self, noisy_actions, timestep):
        action_term = F.linear(noisy_actions.float(), w_eff, b_eff)
        time_emb = sinusoidal(
            timestep, self.vlm_with_expert.expert_hidden_size,
            self.config.min_period, self.config.max_period,
            device=noisy_actions.device,
        ).to(dtype=noisy_actions.dtype).float()
        time_term = F.linear(time_emb, w_time, None)
        pre_activation = (action_term + time_term[:, None, :]).to(
            dtype=noisy_actions.dtype)
        action_time_emb = F.silu(pre_activation)
        action_time_emb = self.action_time_mlp_out(action_time_emb)
        batch = action_time_emb.shape[0]
        action_time_mask = torch.ones(
            batch, action_time_emb.shape[1], dtype=torch.bool,
            device=action_time_emb.device)
        att_masks = torch.ones(
            batch, self.config.chunk_size, dtype=action_time_emb.dtype,
            device=action_time_emb.device)
        return action_time_emb, action_time_mask, att_masks

    model.embed_suffix = MethodType(optimized_embed_suffix, model)
    report.setdefault("vla_passes", []).append({
        "name": "action_projection_collapse", "legal": True,
        "target": "SmolVLA.embed_suffix/action_in_proj->action_time_mlp_in",
        "action_chunk": int(getattr(model.config, "chunk_size", 1)),
        "action_dim": action_dim, "hidden": hidden,
        "original_action_linears": [[action_dim, hidden], [hidden, hidden]],
        "rewritten_action_linear": [action_dim, hidden],
        "composition": "W_eff=W_time_action@W_action; b_eff=W_time_action@b_action+b_time",
        "static_weight_bytes": int(w_eff.numel() * w_eff.element_size()
                                   + b_eff.numel() * b_eff.element_size()),
        "time_branch": "one shared [B,H] projection per denoise step",
        "rollback": "model.embed_suffix restored by execute_plan",
    })




def install_action_projection_collapse_fused_triton(model, report, batch_size=1):
    """Compose SmolVLA's adjacent action projections and use the measured chunk kernel."""
    import json
    from pathlib import Path
    import torch
    from types import MethodType
    from .vla_triton import vla_action_projection_collapse_fused_op

    root = Path(__file__).resolve().parents[1]
    tune_path = root / "results" / f"vla_suffix_fused_B{int(batch_size)}.json"
    tile = (16, 64, 32, 64, 4, 3)
    tune_meta = {"source": "safe_default", "speedup": None, "max_abs_diff": None}
    if tune_path.exists():
        tuned = json.loads(tune_path.read_text())
        best = tuned.get("best") or {}
        cfg = best.get("config")
        if (int(tuned.get("batch", -1)) == int(batch_size)
                and cfg and len(cfg) == 6
                and float(best.get("speedup", 0.0)) >= 1.02
                and float(best.get("max_abs_diff", 1.0)) <= 0.03):
            tile = tuple(int(x) for x in cfg)
            tune_meta = {"source": str(tune_path.relative_to(root)),
                         "speedup": float(best["speedup"]),
                         "max_abs_diff": float(best["max_abs_diff"])}

    original = model.embed_suffix
    fn = getattr(original, "__func__", None)
    namespace = getattr(fn, "__globals__", {})
    sinusoidal = namespace.get("create_sinusoidal_pos_embedding")
    if sinusoidal is None:
        raise RuntimeError("cannot locate SmolVLA create_sinusoidal_pos_embedding")
    action_proj = model.action_in_proj
    time_proj = model.action_time_mlp_in
    hidden = int(model.vlm_with_expert.expert_hidden_size)
    action_dim = int(action_proj.in_features)
    if (int(action_proj.out_features) != hidden
            or int(time_proj.in_features) != 2 * hidden
            or int(time_proj.out_features) != hidden):
        raise RuntimeError("unsupported SmolVLA adjacent action projection shapes")
    with torch.no_grad():
        w_eff, b_eff, w_time = compose_action_projections(action_proj, time_proj)
        # Preserve the model's native dtype. SmolVLA's public inference
        # harness uses FP32 noise; BF16/FP16 checkpoints retain their dtype.
        w_eff = w_eff.to(dtype=action_proj.weight.dtype).contiguous()
        b_eff = b_eff.to(dtype=action_proj.weight.dtype).contiguous()
        w_time = w_time.to(dtype=action_proj.weight.dtype).contiguous()

    def optimized_embed_suffix(self, noisy_actions, timestep):
        time_emb = sinusoidal(
            timestep, self.vlm_with_expert.expert_hidden_size,
            self.config.min_period, self.config.max_period,
            device=noisy_actions.device,
        ).to(dtype=noisy_actions.dtype)
        action_time_emb = vla_action_projection_collapse_fused_op(
            noisy_actions, time_emb, w_eff, w_time, b_eff, *tile)
        action_time_emb = self.action_time_mlp_out(action_time_emb)
        batch = action_time_emb.shape[0]
        action_time_mask = torch.ones(
            batch, action_time_emb.shape[1], dtype=torch.bool,
            device=action_time_emb.device)
        att_masks = torch.ones(
            batch, self.config.chunk_size, dtype=action_time_emb.dtype,
            device=action_time_emb.device)
        return action_time_emb, action_time_mask, att_masks

    model.embed_suffix = MethodType(optimized_embed_suffix, model)
    report.setdefault("vla_passes", []).append({
        "name": "action_projection_collapse_fused_triton", "legal": True,
        "target": "SmolVLA.embed_suffix/noisy_action+shared_timestep->affine->SiLU",
        "action_chunk": int(getattr(model.config, "chunk_size", 1)),
        "action_dim": action_dim, "hidden": hidden,
        "affine_composition": "W_eff=W_time_action@W_action; b_eff=W_time_action@b_action+b_time",
        "kernel_count": 1, "intermediate_action_hidden_removed": True,
        "tile": list(tile), "microbench": tune_meta,
        "shared_timestep_projection_redundancy": "computed per action-token tile, not per token",
        "accumulation": "FP32; native-dtype rounding before SiLU",
        "rollback": "model.embed_suffix restored by execute_plan",
    })

def install_action_time_fused_triton(model, report):
    """Install fused action/time GEMM + SiLU as a VLA-specific Triton op."""
    import torch.nn.functional as F
    from .vla_triton import action_time_fused_triton
    original = model.embed_suffix
    fn = getattr(original, "__func__", None)
    namespace = getattr(fn, "__globals__", {})
    sinusoidal = namespace.get("create_sinusoidal_pos_embedding")
    if sinusoidal is None:
        raise RuntimeError("cannot locate SmolVLA create_sinusoidal_pos_embedding")
    hidden = int(model.vlm_with_expert.expert_hidden_size)
    linear = model.action_time_mlp_in
    if int(linear.in_features) != 2 * hidden or int(linear.out_features) != hidden:
        raise RuntimeError("unsupported SmolVLA action_time_mlp_in shape")

    def optimized_embed_suffix(self, noisy_actions, timestep):
        import torch
        action_emb = self.action_in_proj(noisy_actions)
        time_emb = sinusoidal(
            timestep, self.vlm_with_expert.expert_hidden_size,
            self.config.min_period, self.config.max_period,
            device=action_emb.device,
        ).type(dtype=action_emb.dtype)
        action_time_emb = action_time_fused_triton(
            action_emb.contiguous(), time_emb.contiguous(), self.action_time_mlp_in)
        action_time_emb = self.action_time_mlp_out(action_time_emb)
        batch = action_time_emb.shape[0]
        action_time_dim = action_time_emb.shape[1]
        action_time_mask = torch.ones(
            batch, action_time_dim, dtype=torch.bool, device=action_time_emb.device)
        att_masks = torch.ones(
            batch, self.config.chunk_size, dtype=action_time_emb.dtype,
            device=action_time_emb.device)
        return action_time_emb, action_time_mask, att_masks

    model.embed_suffix = MethodType(optimized_embed_suffix, model)
    report.setdefault("vla_passes", []).append({
        "name": "action_time_fused_triton", "legal": True,
        "target": "SmolVLA.embed_suffix/action_time_mlp_in+SiLU",
        "action_chunk": int(getattr(model.config, "chunk_size", 1)),
        "hidden": hidden,
        "fusion": "shared-timestep projection + action GEMM + SiLU",
        "kernels_replaced": 4,
        "kernel_count": 1,
        "materialized_time_expand": False,
        "materialized_action_time_cat": False,
        "rollback": "model.embed_suffix restored by execute_plan",
    })


def install_action_time_partial_eval(model, report):
    """Install the SmolVLA action-time rewrite and return exact rollback."""
    import torch
    import torch.nn.functional as F
    original = model.embed_suffix
    fn = getattr(original, "__func__", None)
    namespace = getattr(fn, "__globals__", {})
    sinusoidal = namespace.get("create_sinusoidal_pos_embedding")
    if sinusoidal is None:
        raise RuntimeError("cannot locate SmolVLA create_sinusoidal_pos_embedding")
    hidden = int(model.vlm_with_expert.expert_hidden_size)
    linear = model.action_time_mlp_in
    if int(linear.in_features) != 2 * hidden or int(linear.out_features) != hidden:
        raise RuntimeError(
            f"unsupported action_time_mlp_in: {linear.in_features}->{linear.out_features}, H={hidden}")

    def optimized_embed_suffix(self, noisy_actions, timestep):
        embs, pad_masks, att_masks = [], [], []
        action_emb = self.action_in_proj(noisy_actions)
        device = action_emb.device
        batch = action_emb.shape[0]
        dtype = action_emb.dtype
        time_emb = sinusoidal(
            timestep, self.vlm_with_expert.expert_hidden_size,
            self.config.min_period, self.config.max_period, device=device,
        ).type(dtype=dtype)
        # One timestep is shared by every action token in this flow-matching step.
        action_time_emb = action_time_partial_eval(action_emb, time_emb, self.action_time_mlp_in)
        action_time_emb = F.silu(action_time_emb)
        action_time_emb = self.action_time_mlp_out(action_time_emb)
        embs.append(action_time_emb)
        action_time_dim = action_time_emb.shape[1]
        action_time_mask = torch.ones(batch, action_time_dim, dtype=torch.bool, device=device)
        pad_masks.append(action_time_mask)
        att_masks += [1] * self.config.chunk_size
        embs = torch.cat(embs, dim=1)
        pad_masks = torch.cat(pad_masks, dim=1)
        att_masks = torch.tensor(att_masks, dtype=embs.dtype, device=embs.device)
        att_masks = att_masks[None, :].expand(batch, len(att_masks))
        return embs, pad_masks, att_masks

    model.embed_suffix = MethodType(optimized_embed_suffix, model)
    chunk = int(getattr(model.config, "chunk_size", 1))
    report.setdefault("vla_passes", []).append({
        "name": "action_time_partial_eval", "legal": True,
        "target": "SmolVLA.embed_suffix/action_time_mlp_in",
        "action_chunk": chunk, "hidden": hidden,
        "original_linear": [2 * hidden, hidden],
        "rewritten_linears": [[hidden, hidden], [hidden, hidden]],
        "time_projection_reuse": chunk,
        "estimated_linear_flop_reduction": round((chunk - 1) / (2 * chunk), 4),
        "materialized_time_expand": False, "materialized_action_time_cat": False,
        "rollback": "model.embed_suffix restored by execute_plan",
    })
    def restore():
        model.embed_suffix = original
    return restore


__all__ = ["action_time_partial_eval", "install_action_time_partial_eval",
           "install_action_time_fused_triton",
           "install_action_projection_collapse", "compose_action_projections"]
