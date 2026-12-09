"""CPU-only validation for the Task-24 bf16-QK^T attention swap
(benchmarks/task24_bf16qk.py::make_bf16qk_forward).

Job 29389's bf16qk arms failed at dynamo trace time: the PV matmul
double-transposed v ([B,seq,H,D] again after transpose -> broadcast error).
This test replicates the ORIGINAL eager_attention_forward chain (fp32 QK^T
upcast, from third_party/lerobot smolvlm_with_expert.py) as reference and
checks the bf16 variant against it at the real geometry (B=1, H=15, Hkv=5,
head_dim=64, seq=241 — the expert attention shapes from the Task-23 census),
including:

  1. shape contract: output [B, seq, H*head_dim], finite;
  2. numerics: bf16 QK^T (fp32 accumulate) stays close to the fp32 chain
     (~1e-2 relative — bf16 input rounding, the Task-21 gate-safe regime);
  3. dtype unification (Task-21 lesson): fp32 K/V (prefix-cache readback)
     with bf16 Q does not crash and stays close;
  4. torch.compile (CPU) traces the function without fake-tensor errors —
     the exact failure mode job 29389 hit, caught locally.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import torch
import torch.nn as nn
from task24_bf16qk import make_bf16qk_forward

H, HKV, D, SEQ, B = 15, 5, 64, 241, 1
GROUPS = H // HKV


def _ref_eager(attention_mask, batch_size, head_dim, query_states,
               key_states, value_states):
    """Reference: original eager_attention_forward chain (fp32 QK^T upcast,
    PV in value dtype) — transcribed from smolvlm_with_expert.py."""
    num_att_heads, num_key_value_heads = H, HKV
    groups = num_att_heads // num_key_value_heads
    sequence_length = key_states.shape[1]
    key_states = key_states[:, :, :, None, :].expand(
        batch_size, sequence_length, num_key_value_heads, groups, head_dim)
    key_states = key_states.reshape(
        batch_size, sequence_length, num_key_value_heads * groups, head_dim)
    value_states = value_states[:, :, :, None, :].expand(
        batch_size, sequence_length, num_key_value_heads, groups, head_dim)
    value_states = value_states.reshape(
        batch_size, sequence_length, num_key_value_heads * groups, head_dim)
    query_states = query_states.to(dtype=torch.float32)
    key_states = key_states.to(dtype=torch.float32)
    query_states = query_states.transpose(1, 2)
    key_states = key_states.transpose(1, 2)
    att_weights = torch.matmul(query_states, key_states.transpose(2, 3))
    att_weights *= head_dim ** -0.5
    att_weights = att_weights.to(dtype=torch.float32)
    big_neg = torch.finfo(att_weights.dtype).min
    masked_att_weights = torch.where(attention_mask[:, None], att_weights, big_neg)
    probs = nn.functional.softmax(masked_att_weights, dim=-1)
    probs = probs.to(dtype=value_states.dtype)
    att_output = torch.matmul(probs, value_states.permute(0, 2, 1, 3))
    att_output = att_output.permute(0, 2, 1, 3)
    att_output = att_output.reshape(
        batch_size, -1, num_key_value_heads * groups * head_dim)
    return att_output


def _inputs(seed=0):
    torch.manual_seed(seed)
    q = torch.randn(B, SEQ, H, D, dtype=torch.bfloat16)
    k = torch.randn(B, SEQ, HKV, D, dtype=torch.bfloat16)
    v = torch.randn(B, SEQ, HKV, D, dtype=torch.bfloat16)
    mask = torch.ones(B, SEQ, SEQ, dtype=torch.bool)
    return q, k, v, mask


def test_shape_and_numerics_vs_fp32_reference():
    fn = make_bf16qk_forward(H, HKV, GROUPS)
    q, k, v, mask = _inputs()
    with torch.inference_mode():
        ref = _ref_eager(mask, B, D, q, k, v)
        got = fn(mask, B, D, q, k, v)
    assert got.shape == ref.shape == (B, SEQ, H * D), (got.shape, ref.shape)
    assert torch.isfinite(got).all()
    rel = (got.float() - ref.float()).abs().max().item() / \
        ref.float().abs().max().item()
    # bf16 input rounding regime: ~1e-2 relative, NOT bitwise, NOT divergent
    assert rel < 5e-2, f"bf16 QK^T diverges from fp32 chain: rel={rel}"


def test_masked_rows_match_reference():
    # half the keys masked per query row: masked softmax must still match
    fn = make_bf16qk_forward(H, HKV, GROUPS)
    q, k, v, mask = _inputs(seed=1)
    mask = mask.clone()
    mask[:, :, SEQ // 2:] = False
    with torch.inference_mode():
        ref = _ref_eager(mask, B, D, q, k, v)
        got = fn(mask, B, D, q, k, v)
    rel = (got.float() - ref.float()).abs().max().item() / \
        ref.float().abs().max().item()
    assert rel < 5e-2, f"masked mismatch: rel={rel}"


def test_fp32_kv_with_bf16_q_unification():
    # Task-21 lesson: prefix-cache readback passes fp32 K/V with bf16 Q.
    fn = make_bf16qk_forward(H, HKV, GROUPS)
    q, k, v, mask = _inputs(seed=2)
    k32, v32 = k.float(), v.float()
    with torch.inference_mode():
        got = fn(mask, B, D, q, k32, v32)          # must not crash
        ref = _ref_eager(mask, B, D, q, k32, v32)  # ref upcasts all to fp32
    assert torch.isfinite(got).all()
    rel = (got.float() - ref.float()).abs().max().item() / \
        ref.float().abs().max().item()
    assert rel < 5e-2, f"unification mismatch: rel={rel}"


class _Wrap(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, attention_mask, batch_size, head_dim,
                query_states, key_states, value_states):
        return self.fn(attention_mask, batch_size, head_dim,
                       query_states, key_states, value_states)


def test_torch_compile_traces_without_fake_tensor_errors():
    # job 29389's failure mode: dynamo fake-tensor trace of the matmuls
    # (broadcast shape error). Export runs the same fake-tensor shape checks
    # on CPU; the real dynamo path is exercised on GPU in the E2E harness.
    fn = make_bf16qk_forward(H, HKV, GROUPS)
    q, k, v, mask = _inputs(seed=3)
    import torch.export as te
    with torch.inference_mode():
        ep = te.export(_Wrap(fn), (mask, B, D, q, k, v), strict=False)
        got = ep.module()(mask, B, D, q, k, v)
    ref = _ref_eager(mask, B, D, q, k, v)
    rel = (got.float() - ref.float()).abs().max().item() / \
        ref.float().abs().max().item()
    assert rel < 5e-2, f"export mismatch: rel={rel}"


if __name__ == "__main__":
    fails = 0
    names = ["test_shape_and_numerics_vs_fp32_reference",
             "test_masked_rows_match_reference",
             "test_fp32_kv_with_bf16_q_unification",
             "test_torch_compile_traces_without_fake_tensor_errors"]
    for name in names:
        try:
            globals()[name]()
            print("PASS", name)
        except Exception as e:
            fails += 1
            print("FAIL", name, "->", repr(e))
    print(f"\n{len(names) - fails}/{len(names)} passed")
    sys.exit(1 if fails else 0)