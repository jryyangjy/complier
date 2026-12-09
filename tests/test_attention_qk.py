"""CPU-only regression tests for the Task-24 attention QK^T dtype install
(ai_compiler/attention.py::install_attention_qk_dtype).

The install contract:
  1. dtype="bf16" swaps vlm_with_expert.get_attention_interface for the
     bf16-QK^T eager variant (head geometry read from the current interface's
     owner) and records heads/kv_heads/groups in the report;
  2. dtype="fp32" (model default) installs NOTHING but is recorded;
  3. unknown dtype / missing interface / introspection failure / H%Hkv != 0
     all skip with a report reason — never crash, never half-install
     (silent-skip lesson: every skip is loud in the report);
  4. execute_plan's rollback pattern (capture the bound method pre-install,
     restore in _rollback) fully reverses the swap.

The numerics of the swapped chain itself live in tests/test_bf16qk_swap.py
(fp32-reference closeness, masking, dtype unification, export trace); the
GPU E2E evidence is benchmarks/task24_bf16qk.py (job 29415)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from ai_compiler.attention import (install_attention_qk_dtype,
                                   make_bf16qk_forward)

H, HKV, D, SEQ, B = 6, 2, 16, 7, 1
GROUPS = H // HKV


class _FakeAttn:
    num_attention_heads = H
    num_key_value_heads = HKV

    def eager_attention_forward(self, attention_mask, batch_size, head_dim,
                                query_states, key_states, value_states):
        raise AssertionError("reference chain must not run after the swap")


class _FakeVE:
    def __init__(self):
        self.attn = _FakeAttn()

    def get_attention_interface(self):
        return self.attn.eager_attention_forward


class _FakeModel:
    def __init__(self):
        self.vlm_with_expert = _FakeVE()


def _inputs():
    torch.manual_seed(0)
    q = torch.randn(B, SEQ, H, D, dtype=torch.bfloat16)
    k = torch.randn(B, SEQ, HKV, D, dtype=torch.bfloat16)
    v = torch.randn(B, SEQ, HKV, D, dtype=torch.bfloat16)
    mask = torch.ones(B, SEQ, SEQ, dtype=torch.bool)
    return q, k, v, mask


def test_install_swaps_interface_and_reports():
    m = _FakeModel()
    rep = {}
    ok, reason = install_attention_qk_dtype(m, rep, dtype="bf16")
    assert ok, reason
    r = rep["attention_qk"]
    assert r["installed"] is True and r["dtype"] == "bf16"
    assert (r["heads"], r["kv_heads"], r["groups"]) == (H, HKV, GROUPS)
    # the swapped interface returns the bf16 variant, not the reference
    fn = m.vlm_with_expert.get_attention_interface()
    q, k, v, mask = _inputs()
    with torch.inference_mode():
        out = fn(mask, B, D, q, k, v)
    assert out.shape == (B, SEQ, H * D), out.shape
    assert torch.isfinite(out).all()


def test_fp32_is_noop_but_recorded():
    m = _FakeModel()
    rep = {}
    ok, reason = install_attention_qk_dtype(m, rep, dtype="fp32")
    assert not ok
    assert rep["attention_qk"]["installed"] is False
    assert rep["attention_qk"]["dtype"] == "fp32"
    # untouched: still the original bound method
    assert (m.vlm_with_expert.get_attention_interface().__func__
            is _FakeAttn.eager_attention_forward)


def test_invalid_dtype_rejected():
    m = _FakeModel()
    rep = {}
    ok, reason = install_attention_qk_dtype(m, rep, dtype="fp16")
    assert not ok and "unsupported" in reason
    assert rep["attention_qk"]["installed"] is False


def test_missing_interface_skips():
    class _NoVE:
        pass
    rep = {}
    ok, reason = install_attention_qk_dtype(_NoVE(), rep, dtype="bf16")
    assert not ok and "not found" in reason
    assert rep["attention_qk"]["installed"] is False

    class _VEWithoutIt:
        pass
    m2 = _FakeModel()
    m2.vlm_with_expert = _VEWithoutIt()
    ok, reason = install_attention_qk_dtype(m2, {}, dtype="bf16")
    assert not ok and "not found" in reason


def test_introspection_failure_skips_loudly():
    # interface returns None -> __self__ access fails -> skip with reason,
    # and the interface is left untouched (no half-install)
    class _BadVE:
        def get_attention_interface(self):
            return None
    m = _FakeModel()
    m.vlm_with_expert = _BadVE()
    rep = {}
    ok, reason = install_attention_qk_dtype(m, rep, dtype="bf16")
    assert not ok and "introspection failed" in reason
    assert rep["attention_qk"]["installed"] is False
    # no half-install: the interface still behaves exactly as before
    # (bound-method identity is meaningless — methods are recreated per
    # access — so the contract is checked behaviorally)
    assert m.vlm_with_expert.get_attention_interface() is None

    # H % Hkv != 0 -> ValueError caught -> skip
    class _OddAttn:
        num_attention_heads = 6
        num_key_value_heads = 4
        def eager_attention_forward(self):
            pass
    class _OddVE:
        def __init__(self):
            self.attn = _OddAttn()
        def get_attention_interface(self):
            return self.attn.eager_attention_forward
    m2 = _FakeModel()
    m2.vlm_with_expert = _OddVE()
    rep2 = {}
    ok, reason = install_attention_qk_dtype(m2, rep2, dtype="bf16")
    assert not ok and "introspection failed" in reason
    assert rep2["attention_qk"]["installed"] is False


def test_rollback_restores_original():
    m = _FakeModel()
    ve = m.vlm_with_expert
    orig = ve.get_attention_interface        # execute_plan captures this
    install_attention_qk_dtype(m, {}, dtype="bf16")
    assert ve.get_attention_interface() is not orig()   # swapped
    ve.get_attention_interface = orig        # execute_plan's _rollback
    assert ve.get_attention_interface().__func__ is _FakeAttn.eager_attention_forward


def test_installed_fn_matches_factory_exactly():
    # the swapped interface must run EXACTLY the promoted factory's chain
    # (single source of truth: benchmarks import this module too)
    m = _FakeModel()
    install_attention_qk_dtype(m, {}, dtype="bf16")
    fn = m.vlm_with_expert.get_attention_interface()
    ref = make_bf16qk_forward(H, HKV, GROUPS)
    q, k, v, mask = _inputs()
    with torch.inference_mode():
        a, b = fn(mask, B, D, q, k, v), ref(mask, B, D, q, k, v)
    assert torch.equal(a, b)


if __name__ == "__main__":
    fails = 0
    names = ["test_install_swaps_interface_and_reports",
             "test_fp32_is_noop_but_recorded",
             "test_invalid_dtype_rejected",
             "test_missing_interface_skips",
             "test_introspection_failure_skips_loudly",
             "test_rollback_restores_original",
             "test_installed_fn_matches_factory_exactly"]
    for name in names:
        try:
            globals()[name](); print("PASS", name)
        except Exception as e:
            fails += 1; print("FAIL", name, "->", repr(e))
    print(f"\n{len(names) - fails}/{len(names)} passed")
    sys.exit(1 if fails else 0)