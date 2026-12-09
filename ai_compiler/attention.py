"""Phase VI Task 24: bf16 QK^T attention (plan axis ``attention_qk_dtype``).

Mechanism
---------
``SmolVLMWithExpertModel.eager_attention_forward`` (shared by the text VLM
AND the LM expert) upcasts Q/K to fp32 ONLY for the QK^T matmul — the PV
bmm is already bf16 tensorop, and mask/softmax are fp32 elementwise. The
Task-23 phase-split census (§10.31) attributed 160 of the 176 fp32 sgemm
launches per predict (91%, ~1.02ms @ B=1) to the EXPERT attention inside
the denoise graph: with fp32_precision=high, cuBLASLt still picks full-fp32
CUDA-core kernels for these bmm shapes (z=B*heads, small M).

This module swaps ``vlm_with_expert.get_attention_interface`` for the SAME
eager chain structure with ONLY the QK^T inputs in bf16 (tensorop, fp32
accumulate inside; scale/mask/softmax stay fp32). Measured (job 29415,
paired on the Task-22b best system): kernel GPU 15.27 -> 14.52ms (-0.75,
dup-tight), sgemm 176 -> 0 launches, total launches 3318 -> 3318 (chain
preserved — the Task-21 fmha overhead differential), wall median -0.54ms
5/5 negative. Numerics: obs-A 0.0288 -> 0.0294 (gate 0.03, thin 2% margin
— disclosed), obs-B/obs-C IMPROVED; bf16 input rounding is not uniformly
worse vs the fp32 reference.

Task-21 precedent: the bf16 SDPA arm passed the gate with BETTER margin
than base — its loss was fmha per-call overhead at tiny seq, NOT the bf16
scores. This variant isolates the dtype.

Preconditions (checked at install; skips with a report reason otherwise):
  * ``vlm_with_expert.get_attention_interface`` exists and returns a bound
    method whose ``__self__`` exposes num_attention_heads /
    num_key_value_heads (the head geometry the factory needs).

Numerics note
-------------
QK^T input rounding drops from fp32 (23-bit mantissa) to bf16 (8-bit);
accumulation stays fp32 (tensorop), softmax/mask stay fp32. NOT
bit-identical. Usual convention: gate obs-A max_abs < 0.03, recorded not
assumed.
"""
from __future__ import annotations

import torch
import torch.nn as nn

ATTENTION_QK_DTYPES = ("fp32", "bf16")


def make_bf16qk_forward(H, Hkv, groups):
    """Factory for the bf16-QK^T eager attention variant (pure function of
    the head geometry — unit-testable without the full policy).

    The eager chain structure is preserved EXACTLY (same launches, no fmha):
    GQA expansion, mask/softmax in fp32, PV bmm in the query dtype — only
    the QK^T matmul runs on bf16 inputs (tensorop, fp32 accumulate) instead
    of the fp32 upcast.
    """
    def bf16qk_forward(attention_mask, batch_size, head_dim,
                       query_states, key_states, value_states):
        # GQA expansion — identical to eager_attention_forward
        seq = key_states.shape[1]
        key_states = key_states[:, :, :, None, :].expand(
            batch_size, seq, Hkv, groups, head_dim
        ).reshape(batch_size, seq, H, head_dim)
        value_states = value_states[:, :, :, None, :].expand(
            batch_size, seq, Hkv, groups, head_dim
        ).reshape(batch_size, seq, H, head_dim)
        # dtype unification (Task-21 lesson): some call sites pass fp32 K/V
        # (prefix-cache readback) with bf16 Q — unify on the query's dtype.
        q = query_states.transpose(1, 2)
        k = key_states.transpose(1, 2).to(q.dtype)
        v = value_states.transpose(1, 2).to(q.dtype)
        # QK^T in bf16 tensorop (fp32 accumulate inside), upcast AFTER for
        # scale/mask/softmax stability (matches current fp32 softmax path).
        att_weights = torch.matmul(q, k.transpose(2, 3)).to(torch.float32)
        att_weights *= head_dim ** -0.5
        big_neg = torch.finfo(att_weights.dtype).min
        masked = torch.where(attention_mask[:, None], att_weights, big_neg)
        probs = nn.functional.softmax(masked, dim=-1)
        probs = probs.to(v.dtype)
        # v is already [B, H, seq, D] (transposed above) — PV matmul directly,
        # NO further permute (the original's value_states.permute(0,2,1,3)
        # converts its untransposed [B, seq, H, D] layout; permuting again
        # double-transposes -> broadcast failure, caught by dynamo job 29389).
        att_output = torch.matmul(probs, v)
        att_output = att_output.permute(0, 2, 1, 3)
        att_output = att_output.reshape(batch_size, -1, H * head_dim)
        return att_output

    return bf16qk_forward


def install_attention_qk_dtype(model, report, dtype="bf16"):
    """Swap ``model.vlm_with_expert.get_attention_interface`` for the bf16-
    QK^T eager variant when ``dtype == "bf16"``; ``"fp32"`` is the model
    default and installs nothing (recorded).

    Returns ``(installed: bool, reason: str)``. Rollback: execute_plan
    captures ``vlm_with_expert.get_attention_interface`` BEFORE any install
    and restores it in ``_rollback`` (same pattern as the msB wrapper and
    the vision-batch rebind).

    Install ORDER matters: this must run BEFORE the prefill-scope compile
    and the denoise IR capture — both trace through get_attention_interface,
    and the CUDA graph freezes the kernel choice at capture time.
    """
    if dtype not in ATTENTION_QK_DTYPES:
        reason = f"unsupported attention_qk_dtype {dtype!r}"
        report["attention_qk"] = {"installed": False, "dtype": dtype,
                                  "reason": reason}
        return False, reason

    if dtype == "fp32":
        report["attention_qk"] = {"installed": False, "dtype": "fp32",
                                  "reason": "model default (fp32 upcast "
                                            "QK^T); no swap installed"}
        return False, "fp32 is the model default; no swap installed"

    ve = getattr(model, "vlm_with_expert", None)
    if ve is None or not hasattr(ve, "get_attention_interface"):
        reason = "vlm_with_expert.get_attention_interface not found"
        report["attention_qk"] = {"installed": False, "dtype": dtype,
                                  "reason": reason}
        return False, reason

    try:
        orig = ve.get_attention_interface
        eager = orig()                    # bound eager_attention_forward
        owner = eager.__self__
        H = owner.num_attention_heads
        Hkv = owner.num_key_value_heads
        if H % Hkv != 0:
            raise ValueError(f"H={H} not divisible by Hkv={Hkv}")
    except Exception as e:
        reason = f"attention interface introspection failed: " \
                 f"{type(e).__name__}: {e}"
        report["attention_qk"] = {"installed": False, "dtype": dtype,
                                  "reason": reason}
        return False, reason

    groups = H // Hkv
    fn = make_bf16qk_forward(H, Hkv, groups)
    ve.get_attention_interface = lambda: fn
    report["attention_qk"] = {"installed": True, "dtype": "bf16",
                              "heads": H, "kv_heads": Hkv, "groups": groups}
    return True, (f"bf16 QK^T eager swap installed "
                  f"(H={H}, Hkv={Hkv}, groups={groups})")