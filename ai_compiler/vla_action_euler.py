"""SmolVLA action-head / flow-integrator fusion.

The last operation in every SmolVLA denoise step is
    v_t = action_out_proj(suffix_hidden)
and the fixed NOISE_AT_ONE solver immediately performs
    x_t = x_t + dt * v_t.

The action velocity has no other consumer. This pass moves the projection out
of the compiled denoise body and fuses its GEMM epilogue with the Euler update.
It removes the materialized velocity and update tensors and two elementwise
launches per solver step, while retaining the original number of solver steps,
weights, action tokens, and controller-visible output.
"""
from __future__ import annotations

import sys
from types import MethodType

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _action_head_euler_kernel(
    HIDDEN, X, WEIGHT, BIAS, OUT,
    CHUNK: tl.constexpr,
    WIDTH: tl.constexpr,
    ACTION_DIM: tl.constexpr,
    SH0: tl.constexpr, SH1: tl.constexpr, SH2: tl.constexpr,
    SX0: tl.constexpr, SX1: tl.constexpr, SX2: tl.constexpr,
    SW0: tl.constexpr, SW1: tl.constexpr,
    SO0: tl.constexpr, SO1: tl.constexpr, SO2: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    DT: tl.constexpr,
    PRECISION: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for kk in range(tl.cdiv(WIDTH, BK)):
        k = kk * BK + rk
        h = tl.load(
            HIDDEN + pid_b * SH0 + rm[:, None] * SH1 + k[None, :] * SH2,
            mask=(rm[:, None] < CHUNK) & (k[None, :] < WIDTH),
            other=0.0,
        )
        w = tl.load(
            WEIGHT + rn[:, None] * SW0 + k[None, :] * SW1,
            mask=(rn[:, None] < ACTION_DIM) & (k[None, :] < WIDTH),
            other=0.0,
        )
        acc += tl.dot(h, tl.trans(w), input_precision=PRECISION)

    if HAS_BIAS:
        bias = tl.load(BIAS + rn, mask=rn < ACTION_DIM, other=0.0).to(tl.float32)
        acc += bias[None, :]

    current = tl.load(
        X + pid_b * SX0 + rm[:, None] * SX1 + rn[None, :] * SX2,
        mask=(rm[:, None] < CHUNK) & (rn[None, :] < ACTION_DIM),
        other=0.0,
    ).to(tl.float32)
    # Keep the two original FP32 operations distinct (update = dt * velocity;
    # x = x + update), rather than allowing an epilogue FMA to change rounding.
    update = DT * acc
    result = current + update
    tl.store(
        OUT + pid_b * SO0 + rm[:, None] * SO1 + rn[None, :] * SO2,
        result,
        mask=(rm[:, None] < CHUNK) & (rn[None, :] < ACTION_DIM),
    )


def action_head_euler_reference(hidden, x_t, weight, bias, dt):
    """Reference semantics used by CPU tests and the non-CUDA fallback."""
    velocity = F.linear(hidden, weight, bias)
    update = float(dt) * velocity
    return x_t + update


def fused_action_head_euler(
    hidden,
    x_t,
    weight,
    bias,
    dt,
    *,
    precision=None,
    block_m=16,
    block_n=16,
    block_k=32,
    num_warps=4,
    num_stages=3,
):
    """Compute x_t + dt * Linear(hidden) in one CUDA kernel."""
    if hidden.ndim != 3 or x_t.ndim != 3:
        raise ValueError("expected hidden and x_t to be rank-3 [B,C,D] tensors")
    if tuple(hidden.shape[:2]) != tuple(x_t.shape[:2]):
        raise ValueError("hidden and x_t batch/chunk dimensions differ")
    if weight.ndim != 2 or int(weight.shape[1]) != int(hidden.shape[-1]):
        raise ValueError("action_out_proj weight does not match hidden width")
    if int(weight.shape[0]) != int(x_t.shape[-1]):
        raise ValueError("action_out_proj output width does not match action tensor")
    if hidden.device != x_t.device or hidden.device != weight.device:
        raise ValueError("hidden, x_t and action_out_proj weight must share a device")

    if not hidden.is_cuda:
        return action_head_euler_reference(hidden, x_t, weight, bias, dt)

    if hidden.dtype != torch.float32 or x_t.dtype != torch.float32:
        raise ValueError("SmolVLA action-head fusion requires FP32 hidden/action tensors")
    if weight.dtype != torch.float32 or (bias is not None and bias.dtype != torch.float32):
        raise ValueError("SmolVLA action_out_proj parameters must be FP32")

    # All three operands already have explicit stride parameters in the
    # kernel. In particular, the action suffix is often a view of a larger
    # expert hidden tensor, with a gap between batches. Do not materialize
    # it at every Euler step: lower the original view directly.
    h, x, w = hidden, x_t, weight
    # HAS_BIAS is constexpr, so the weight pointer is never read as bias
    # in the bias-free case; avoid a separate empty CUDA allocation.
    b = weight if bias is None else (
        bias if bias.is_contiguous() else bias.contiguous())

    batch, chunk, width = h.shape
    action_dim = int(w.shape[0])
    out = torch.empty_like(x)
    if precision is None:
        precision = "tf32" if torch.backends.cuda.matmul.allow_tf32 else "ieee"
    if precision not in ("ieee", "tf32", "tf32x3"):
        raise ValueError(f"unsupported FP32 dot precision: {precision}")

    _action_head_euler_kernel[
        (triton.cdiv(chunk, block_m), triton.cdiv(action_dim, block_n), batch)
    ](
        h, x, w, b, out,
        chunk, width, action_dim,
        *h.stride(), *x.stride(), *w.stride(), *out.stride(),
        bias is not None, float(dt), precision,
        block_m, block_n, block_k,
        num_warps=num_warps, num_stages=num_stages,
        enable_fp_fusion=False,
    )
    return out


def _action_head_euler_custom_impl(
    hidden: torch.Tensor,
    x_t: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    dt: float,
) -> torch.Tensor:
    return fused_action_head_euler(hidden, x_t, weight, bias, dt)


def _action_head_euler_fake(
    hidden: torch.Tensor,
    x_t: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    dt: float,
) -> torch.Tensor:
    return torch.empty_like(x_t)


try:
    _action_head_euler_custom_op = torch.library.custom_op(
        "flowspec::action_head_euler",
        _action_head_euler_custom_impl,
        mutates_args=(),
    )
    _action_head_euler_custom_op.register_fake(_action_head_euler_fake)
except RuntimeError:
    # Module reloads in notebook/agent workers reuse the process-wide dispatcher op.
    _action_head_euler_custom_op = torch.ops.flowspec.action_head_euler.default
except AttributeError:
    _action_head_euler_custom_op = None


def install_action_head_euler_fusion(model, report, modeling_module=None):
    """Install the exact SmolVLA action-head/Euler fusion and return rollback."""
    if modeling_module is None:
        modeling_module = sys.modules.get(
            "lerobot.policies.smolvla.modeling_smolvla")
        if modeling_module is None:
            import lerobot.policies.smolvla.modeling_smolvla as modeling_module

    FlowConvention = getattr(modeling_module, "FlowConvention", None)
    if FlowConvention is None:
        from lerobot.policies.common.flow_matching import FlowConvention

    projection = getattr(model, "action_out_proj", None)
    if not isinstance(projection, torch.nn.Linear):
        raise RuntimeError("action_head_euler_fusion requires nn.Linear action_out_proj")
    if bool(getattr(model, "training", False)):
        raise RuntimeError("action_head_euler_fusion is inference-only")
    if not callable(getattr(modeling_module, "euler_integrate", None)):
        raise RuntimeError("cannot locate SmolVLA euler_integrate binding")

    rtc_enabled = bool(model._rtc_enabled()) if callable(
        getattr(model, "_rtc_enabled", None)) else False
    rtc_processor = getattr(model, "rtc_processor", None)
    rtc_debug = bool(
        rtc_processor is not None
        and callable(getattr(rtc_processor, "is_debug_enabled", None))
        and rtc_processor.is_debug_enabled()
    )
    if rtc_enabled or rtc_debug:
        raise RuntimeError("action_head_euler_fusion requires RTC guidance/debug to be disabled")

    had_forward_override = "forward" in projection.__dict__
    original_forward_override = projection.__dict__.get("forward")
    original_forward = projection.forward
    original_integrate = modeling_module.euler_integrate
    schedule_cache = {}
    if getattr(model, "_flowspec_action_head_euler_fusion", False):
        raise RuntimeError("action_head_euler_fusion is already installed")

    weight = projection.weight.detach()
    bias = projection.bias.detach() if projection.bias is not None else None

    def identity_projection(self, suffix_hidden):
        # Keep the Linear parameters registered on the module; the fused
        # integrator consumes them directly after the compiled denoise body.
        return suffix_hidden

    projection.forward = MethodType(identity_projection, projection)

    def fused_euler_integrate(
        denoise_fn,
        noise,
        num_steps=None,
        *,
        convention=FlowConvention.NOISE_AT_ONE,
        step_aware=False,
        time_grid=None,
        velocity_scale=None,
        rtc_processor=None,
        rtc_enabled=False,
        inference_delay=None,
        prev_chunk_left_over=None,
        execution_horizon=None,
        hard_prefix=None,
        hard_prefix_mask=None,
        precompute_times=False,
    ):
        if convention is not FlowConvention.NOISE_AT_ONE:
            raise RuntimeError("action_head_euler_fusion supports NOISE_AT_ONE only")
        if step_aware or time_grid is not None or velocity_scale is not None:
            raise RuntimeError("non-uniform/step-aware Euler schedules are unsupported")
        if rtc_enabled or inference_delay is not None or prev_chunk_left_over is not None:
            raise RuntimeError("RTC-guided Euler integration is unsupported")
        if execution_horizon is not None or hard_prefix is not None or hard_prefix_mask is not None:
            raise RuntimeError("hard-prefix/execution-horizon integration is unsupported")
        if (rtc_processor is not None
                and callable(getattr(rtc_processor, "is_debug_enabled", None))
                and rtc_processor.is_debug_enabled()):
            raise RuntimeError("RTC debug tracking is unsupported")
        if num_steps is None or int(num_steps) < 1:
            raise ValueError("num_steps must be a positive integer")

        steps = int(num_steps)
        dt = -1.0 / steps
        x_t = noise
        batch_size = int(noise.shape[0])
        # The NOISE_AT_ONE schedule is uniform and shared across the batch.
        # Materialize it once, matching LeRobot's precompute_times semantics,
        # instead of launching one torch.full kernel for every Euler step.
        schedule_key = (str(noise.device), steps)
        times = schedule_cache.get(schedule_key)
        if times is None:
            times = torch.tensor(
                [1.0 + step * dt for step in range(steps)],
                dtype=torch.float32,
                device=noise.device,
            )
            schedule_cache[schedule_key] = times
        for step in range(steps):
            timestep = times[step].expand(batch_size)
            suffix_hidden = denoise_fn(x_t, timestep)
            x_t = fused_action_head_euler(
                suffix_hidden, x_t, weight, bias, dt)
        return x_t

    # The chunk-Euler compiler consumes this descriptor and places the same
    # fused Triton epilogue inside its captured full-loop graph.
    fused_euler_integrate._flowspec_action_head_euler = {
        "op": _action_head_euler_custom_op,
        "weight": weight,
        "bias": bias,
    }
    modeling_module.euler_integrate = fused_euler_integrate
    model._flowspec_action_head_euler_fusion = True

    solver_steps = int(getattr(getattr(model, "config", None), "num_steps", 0))
    report["action_head_euler_fusion"] = {
        "enabled": True,
        "solver_steps": solver_steps,
        "action_chunk_tokens": int(getattr(getattr(model, "config", None), "chunk_size", 0)),
        "hidden_width": int(projection.in_features),
        "action_dim": int(projection.out_features),
        "fused_operations": [
            "action_out_proj GEMM",
            "Euler dt scaling",
            "action latent residual add",
        ],
        "removed_intermediates": ["velocity tensor", "scaled velocity tensor"],
        "layout": "stride-aware input views; no hidden/action/weight contiguous materialization",
        "time_schedule": "precomputed once on target device; shared timestep view per batch",
        "time_fill_kernels_removed_per_inference": solver_steps,
        "kernel": "Triton FP32 GEMM+Euler epilogue; direct per-unit or opaque custom-op inside full-loop capture",
        "precision": "matches torch.backends.cuda.matmul.allow_tf32 at execution time",
        "semantics": "all action tokens and all solver steps retained; no weight or schedule change",
        "rtc_enabled": False,
        "rollback": "action_out_proj.forward and modeling_smolvla.euler_integrate restored",
    }
    report.setdefault("vla_passes", []).append({
        "name": "action_head_euler_fusion",
        "legal": True,
        "target": "SmolVLA.action_out_proj -> flow_matching.euler_integrate",
        "solver_steps": solver_steps,
        "fused_operations": 3,
        "launches_removed_per_solver_step": 2,
        "time_schedule_precomputed": True,
    })

    def restore():
        if had_forward_override:
            projection.forward = original_forward_override
        else:
            projection.__dict__.pop("forward", None)
        modeling_module.euler_integrate = original_integrate
        if hasattr(model, "_flowspec_action_head_euler_fusion"):
            delattr(model, "_flowspec_action_head_euler_fusion")

    return restore


__all__ = [
    "action_head_euler_reference",
    "fused_action_head_euler",
    "_action_head_euler_custom_op",
    "install_action_head_euler_fusion",
]
