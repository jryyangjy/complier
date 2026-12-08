"""FlowSpec Phase V: Triton GEMM kernels used by the kernel-tier lever.

Two layout variants (P1.3 measured which wins per shape — results/p1_triton_gemm.json):
  gemm_kn: B stored (K,N) row-major          -> winning layout for all 4 hot shapes
  gemm_nk: B stored (N,K) row-major (nn.Linear native, in-kernel transpose)
Both: bf16 in/out, fp32 accumulate, optional fused bias epilogue (HAS_BIAS).
Swept configs live in benchmarks/p1_triton_gemm.py; this module is the kernel source
of truth imported by the deterministic compiler (ai_compiler.kernel_patch).
"""
from __future__ import annotations
import triton
import triton.language as tl


@triton.jit
def gemm_kn(A_ptr, B_ptr, C_ptr, Bias_ptr,
            M, N, K,
            sam, sak, sbk, sbn, scm, scn,
            HAS_BIAS: tl.constexpr,
            BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    """C[M,N] = A[M,K] @ B[K,N] (+ bias[N]); B is (K,N) row-major."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    A_p = A_ptr + rm[:, None] * sam + rk[None, :] * sak
    B_p = B_ptr + rk[:, None] * sbk + rn[None, :] * sbn
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _k in range(0, tl.cdiv(K, BLOCK_K)):
        kmask = _k * BLOCK_K + rk < K
        a = tl.load(A_p, mask=(rm[:, None] < M) & kmask[None, :], other=0.0)
        b = tl.load(B_p, mask=kmask[:, None] & (rn[None, :] < N), other=0.0)
        acc += tl.dot(a, b)
        A_p += BLOCK_K * sak
        B_p += BLOCK_K * sbk
    if HAS_BIAS:
        bias = tl.load(Bias_ptr + rn, mask=rn < N, other=0.0).to(tl.float32)
        acc += bias[None, :]
    C_p = C_ptr + rm[:, None] * scm + rn[None, :] * scn
    tl.store(C_p, acc.to(tl.bfloat16), mask=(rm[:, None] < M) & (rn[None, :] < N))


@triton.jit
def gemm_nk(A_ptr, B_ptr, C_ptr, Bias_ptr,
            M, N, K,
            sam, sak, sbn, sbk, scm, scn,
            HAS_BIAS: tl.constexpr,
            BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    """C[M,N] = A[M,K] @ B^T with B stored (N,K) row-major (nn.Linear native layout)."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    A_p = A_ptr + rm[:, None] * sam + rk[None, :] * sak
    B_p = B_ptr + rn[:, None] * sbn + rk[None, :] * sbk
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _k in range(0, tl.cdiv(K, BLOCK_K)):
        kmask = _k * BLOCK_K + rk < K
        a = tl.load(A_p, mask=(rm[:, None] < M) & kmask[None, :], other=0.0)
        b = tl.load(B_p, mask=(rn[:, None] < N) & kmask[None, :], other=0.0)
        acc += tl.dot(a, tl.trans(b))
        A_p += BLOCK_K * sak
        B_p += BLOCK_K * sbk
    if HAS_BIAS:
        bias = tl.load(Bias_ptr + rn, mask=rn < N, other=0.0).to(tl.float32)
        acc += bias[None, :]
    C_p = C_ptr + rm[:, None] * scm + rn[None, :] * scn
    tl.store(C_p, acc.to(tl.bfloat16), mask=(rm[:, None] < M) & (rn[None, :] < N))


__all__ = ["gemm_kn", "gemm_nk"]