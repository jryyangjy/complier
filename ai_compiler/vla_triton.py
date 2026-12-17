"""VLA action-time fused temporal projection kernels.

SmolVLA's suffix input is [action_token, shared_timestep] -> Linear -> SiLU.
The timestep is identical for all 50 action tokens at one flow-matching step.
This kernel computes the action GEMM and shared timestep projection in one
CTA tile, broadcasts the timestep contribution, and fuses the SiLU epilogue.
It avoids the expanded [B,C,2H] concatenation and launches one kernel instead
of two GEMMs plus pointwise add/SiLU.
"""
from __future__ import annotations
import torch
import triton
import triton.language as tl


@triton.jit
def _action_time_fused_kernel(
    A, T, W, BIAS, OUT,
    C: tl.constexpr, H: tl.constexpr,
    sa0: tl.constexpr, sa1: tl.constexpr, sa2: tl.constexpr,
    st0: tl.constexpr, st1: tl.constexpr,
    sw0: tl.constexpr, sw1: tl.constexpr,
    so0: tl.constexpr, so1: tl.constexpr, so2: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    acc_action = tl.zeros((BM, BN), dtype=tl.float32)
    acc_time = tl.zeros((BN,), dtype=tl.float32)

    for kk in range(tl.cdiv(H, BK)):
        k = kk * BK + rk
        a = tl.load(
            A + pid_b * sa0 + rm[:, None] * sa1 + k[None, :] * sa2,
            mask=(rm[:, None] < C) & (k[None, :] < H), other=0.0)
        # nn.Linear weight is [out, 2H]; load [N,K] then transpose for dot.
        wa = tl.load(
            W + rn[:, None] * sw0 + k[None, :] * sw1,
            mask=(rn[:, None] < H) & (k[None, :] < H), other=0.0)
        wt = tl.load(
            W + rn[:, None] * sw0 + (H + k[None, :]) * sw1,
            mask=(rn[:, None] < H) & (k[None, :] < H), other=0.0)
        t = tl.load(T + pid_b * st0 + k * st1, mask=k < H, other=0.0)
        if A.dtype.element_ty == tl.float32:
            # SmolVLA's checkpoint stores action-time projection weights in
            # FP32. tf32x3 keeps the fused action matmul close to IEEE FP32
            # while still using Blackwell Tensor Cores.
            acc_action += tl.dot(a, tl.trans(wa), input_precision="tf32x3")
        else:
            acc_action += tl.dot(a, tl.trans(wa))
        acc_time += tl.sum(wt.to(tl.float32) * t[None, :].to(tl.float32), axis=1)

    z = acc_action + acc_time[None, :]
    if HAS_BIAS:
        bias = tl.load(BIAS + rn, mask=rn < H, other=0.0).to(tl.float32)
        z += bias[None, :]
    # SiLU epilogue: x * sigmoid(x)
    y = z / (1.0 + tl.exp(-z))
    tl.store(
        OUT + pid_b * so0 + rm[:, None] * so1 + rn[None, :] * so2,
        y, mask=(rm[:, None] < C) & (rn[None, :] < H))


def action_time_fused_from_weights(
    action_emb, time_emb, weight, bias=None,
    block_m=16, block_n=64, block_k=32, num_warps=4, num_stages=3,
):
    """Compute SiLU(Linear([action, shared_time])) from explicit tensors."""
    if not action_emb.is_cuda or not time_emb.is_cuda or not weight.is_cuda:
        raise ValueError("action_time_fused_from_weights requires CUDA tensors")
    if action_emb.ndim != 3 or time_emb.ndim != 2:
        raise ValueError("expected action [B,C,H] and time [B,H]")
    batch, chunk, hidden = action_emb.shape
    if tuple(time_emb.shape) != (batch, hidden):
        raise ValueError(f"time shape {tuple(time_emb.shape)} != {(batch, hidden)}")
    if tuple(weight.shape) != (hidden, 2 * hidden):
        raise ValueError(f"weight must be {(hidden, 2 * hidden)}, got {tuple(weight.shape)}")
    if action_emb.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError(f"unsupported action dtype: {action_emb.dtype}")
    if time_emb.dtype != action_emb.dtype or weight.dtype != action_emb.dtype:
        raise ValueError("action, time and weight must share fp16/bf16/fp32 dtype")
    if bias is not None and bias.dtype != action_emb.dtype:
        raise ValueError("bias dtype must match action dtype")
    if not action_emb.is_contiguous():
        action_emb = action_emb.contiguous()
    if not time_emb.is_contiguous():
        time_emb = time_emb.contiguous()
    if not weight.is_contiguous():
        weight = weight.contiguous()
    out = torch.empty((batch, chunk, hidden), device=action_emb.device,
                      dtype=action_emb.dtype)
    _action_time_fused_kernel[
        (triton.cdiv(chunk, block_m), triton.cdiv(hidden, block_n), batch)
    ](
        action_emb, time_emb, weight, bias if bias is not None else weight,
        out, chunk, hidden,
        *action_emb.stride(), *time_emb.stride(),
        *weight.stride(), *out.stride(),
        bias is not None, block_m, block_n, block_k,
        num_warps=num_warps, num_stages=num_stages,
    )
    return out


def action_time_fused_triton(action_emb, time_emb, linear):
    """Compatibility wrapper accepting an nn.Linear module."""
    return action_time_fused_from_weights(
        action_emb, time_emb, linear.weight, linear.bias)




@triton.jit
def _action_projection_collapse_kernel(
    A, T, W_ACTION, W_TIME, BIAS, OUT,
    C: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
    sa0: tl.constexpr, sa1: tl.constexpr, sa2: tl.constexpr,
    st0: tl.constexpr, st1: tl.constexpr,
    swa0: tl.constexpr, swa1: tl.constexpr,
    swt0: tl.constexpr, swt1: tl.constexpr,
    so0: tl.constexpr, so1: tl.constexpr, so2: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr,
    BKA: tl.constexpr, BKT: tl.constexpr,
):
    """One CTA tile computes collapsed action map + shared time map + SiLU."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rka = tl.arange(0, BKA)
    rkt = tl.arange(0, BKT)

    acc_action = tl.zeros((BM, BN), dtype=tl.float32)
    for kk in range(tl.cdiv(D, BKA)):
        k = kk * BKA + rka
        a = tl.load(
            A + pid_b * sa0 + rm[:, None] * sa1 + k[None, :] * sa2,
            mask=(rm[:, None] < C) & (k[None, :] < D), other=0.0)
        wa = tl.load(
            W_ACTION + rn[:, None] * swa0 + k[None, :] * swa1,
            mask=(rn[:, None] < H) & (k[None, :] < D), other=0.0)
        if A.dtype.element_ty == tl.float32:
            # SmolVLA's official inference path supplies FP32 action noise.
            # tf32x3 preserves the FP32 affine semantics while using Tensor Cores.
            acc_action += tl.dot(a, tl.trans(wa), input_precision="tf32x3")
        else:
            acc_action += tl.dot(a, tl.trans(wa))

    acc_time = tl.zeros((BN,), dtype=tl.float32)
    for kk in range(tl.cdiv(H, BKT)):
        k = kk * BKT + rkt
        t = tl.load(T + pid_b * st0 + k * st1,
                    mask=k < H, other=0.0).to(tl.float32)
        wt = tl.load(
            W_TIME + rn[:, None] * swt0 + k[None, :] * swt1,
            mask=(rn[:, None] < H) & (k[None, :] < H), other=0.0)
        acc_time += tl.sum(wt.to(tl.float32) * t[None, :], axis=1)

    bias = tl.load(BIAS + rn, mask=rn < H, other=0.0).to(tl.float32)
    z = acc_action + acc_time[None, :] + bias[None, :]
    # Match the original activation dtype boundary: BF16/FP16 round before
    # SiLU; the official FP32 SmolVLA path must remain FP32 throughout.
    if A.dtype.element_ty == tl.bfloat16:
        z = z.to(tl.bfloat16).to(tl.float32)
    elif A.dtype.element_ty == tl.float16:
        z = z.to(tl.float16).to(tl.float32)
    y = z / (1.0 + tl.exp(-z))
    tl.store(
        OUT + pid_b * so0 + rm[:, None] * so1 + rn[None, :] * so2,
        y, mask=(rm[:, None] < C) & (rn[None, :] < H))


def action_projection_collapse_fused_triton(
    noisy_actions, time_emb, w_action, w_time, bias,
    block_m=16, block_n=64, block_k_action=32, block_k_time=64,
    num_warps=4, num_stages=3,
):
    """Fused SmolVLA collapsed action/time affine maps plus SiLU."""
    if not (noisy_actions.is_cuda and time_emb.is_cuda):
        raise ValueError("VLA collapsed action-time kernel requires CUDA")
    if noisy_actions.ndim != 3 or time_emb.ndim != 2:
        raise ValueError("expected noisy_actions [B,C,D], time_emb [B,H]")
    batch, chunk, action_dim = noisy_actions.shape
    hidden = int(w_action.shape[0])
    if tuple(time_emb.shape) != (batch, hidden):
        raise ValueError("time embedding shape mismatch")
    if tuple(w_action.shape) != (hidden, action_dim):
        raise ValueError("collapsed action weight shape mismatch")
    if tuple(w_time.shape) != (hidden, hidden) or tuple(bias.shape) != (hidden,):
        raise ValueError("collapsed time weight/bias shape mismatch")
    if noisy_actions.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        raise ValueError(f"unsupported VLA action dtype: {noisy_actions.dtype}")
    if any(x.dtype != noisy_actions.dtype for x in (time_emb,w_action,w_time,bias)):
        raise ValueError("VLA collapsed action/time operands must share the action dtype")
    A=noisy_actions.contiguous(); T=time_emb.contiguous()
    WA=w_action.contiguous(); WT=w_time.contiguous(); B=bias.contiguous()
    out=torch.empty((batch,chunk,hidden),device=A.device,dtype=A.dtype)
    _action_projection_collapse_kernel[
        (triton.cdiv(chunk,block_m),triton.cdiv(hidden,block_n),batch)
    ](
        A,T,WA,WT,B,out,chunk,hidden,action_dim,
        *A.stride(),*T.stride(),*WA.stride(),*WT.stride(),*out.stride(),
        block_m,block_n,block_k_action,block_k_time,
        num_warps=num_warps,num_stages=num_stages,
    )
    return out


@torch.library.custom_op(
    "flowspec::vla_action_projection_collapse_fused", mutates_args=())
def vla_action_projection_collapse_fused_op(
    noisy_actions: torch.Tensor, time_emb: torch.Tensor,
    w_action: torch.Tensor, w_time: torch.Tensor, bias: torch.Tensor,
    block_m: int, block_n: int, block_k_action: int, block_k_time: int,
    num_warps: int, num_stages: int,
) -> torch.Tensor:
    """Opaque export-safe wrapper around the tuned VLA action-suffix Triton kernel."""
    return action_projection_collapse_fused_triton(
        noisy_actions, time_emb, w_action, w_time, bias,
        block_m=int(block_m), block_n=int(block_n),
        block_k_action=int(block_k_action), block_k_time=int(block_k_time),
        num_warps=int(num_warps), num_stages=int(num_stages))


@vla_action_projection_collapse_fused_op.register_fake
def _vla_action_projection_collapse_fused_fake(
    noisy_actions, time_emb, w_action, w_time, bias,
    block_m, block_n, block_k_action, block_k_time, num_warps, num_stages,
):
    return noisy_actions.new_empty(
        (*noisy_actions.shape[:-1], w_action.shape[0]))


__all__ = ["action_time_fused_triton", "action_time_fused_from_weights",
           "action_projection_collapse_fused_triton",
           "vla_action_projection_collapse_fused_op"]
