"""CPU-only unit tests for CompilePlan + the unified pass registry (no torch/GPU).
Verifies Phase III sec 4 core: plan schema/legality, registry name set, and the
explicit separation of legality from measured performance benefit."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ai_compiler import plan as pl
from ai_compiler.passes import (REGISTERED_PASS_NAMES, CANDIDATE_PASSES, get_pass,
                                pass_info)


def test_registry_has_candidate_set():
    # Phase VI Task 1.4: candidates == implemented passes only (no stubs).
    # Task 6 added functionalize_index_put (real pass, un-capturable scatter rewrite).
    # Task 18 added fuse_shared_input_linears (shared-input linear fusion, §10.25).
    want = {"loop_invariant_hoisting", "per_request_licm",
            "redundant_cast_elimination", "cse", "functionalize_index_put",
            "fuse_shared_input_linears"}
    assert want == REGISTERED_PASS_NAMES, REGISTERED_PASS_NAMES


def test_vision_axis():
    # Phase VI Task 6: RegionSpec.vision is an additive, orthogonal axis.
    p = pl.CompilePlan()
    assert p.prefill.vision == "off"                      # default: unchanged behavior
    assert p.validate() == [], p.validate()
    d = p.to_dict()
    d["prefill"]["vision"] = "cg"
    p2 = pl.CompilePlan.from_dict(d)
    assert p2.prefill.vision == "cg"
    assert p2.validate() == [], p2.validate()
    # Task 6 probe (job 29198): both CG repairs are legal plan values
    for v in ("inductor", "cg_consolidated"):
        dd = p.to_dict()
        dd["prefill"]["vision"] = v
        pp = pl.CompilePlan.from_dict(dd)
        assert pp.prefill.vision == v and pp.validate() == [], pp.validate()
    # execution-affecting: vision changes the fingerprint (different program)
    p_off = pl.CompilePlan.from_dict(p.to_dict())   # fresh vision="off" plan
    assert p_off.execution_fingerprint() != p2.execution_fingerprint()
    # invalid vision value is rejected
    d3 = p.to_dict()
    d3["prefill"]["vision"] = "turbo"
    p3 = pl.CompilePlan.from_dict(d3)
    assert any("vision" in x for x in p3.validate()), p3.validate()
    # old plans without the field deserialize to "off" (backward compatible)
    old = {"prefill": {"compile": True, "mode": "reduce-overhead",
                       "scope": "prefill"}}
    p4 = pl.CompilePlan.from_dict(old)
    assert p4.prefill.vision == "off"
    assert p4.validate() == [], p4.validate()


def test_default_plan_is_legal():
    p = pl.CompilePlan()
    assert p.validate() == [], p.validate()
    assert p.denoise.mode == "reduce-overhead"
    assert p.denoise.cudagraph is True
    assert p.prefill.mode == "default"
    assert p.kernel_tier == "default"          # Phase V: kernel tier defaults to cuBLAS
    assert "triton_vision" in pl.KERNEL_TIERS


def test_roundtrip():
    d = {"graph_passes": ["loop_invariant_hoisting"],
         "prefill": {"compile": True, "mode": "default", "cudagraph": False},
         "denoise": {"compile": True, "mode": "reduce-overhead", "cudagraph": True,
                     "granularity": 5},
         "cache": "static_cache", "source": "ai-full",
         "kernel_tier": "triton_vision"}
    p = pl.CompilePlan.from_dict(d)
    assert p.validate() == [], p.validate()
    d2 = p.to_dict()
    assert d2["denoise"]["granularity"] == 5
    assert d2["source"] == "ai-full"
    assert d2["kernel_tier"] == "triton_vision"
    p2 = pl.CompilePlan.from_dict(d2)          # re-load the serialized plan
    assert p2.validate() == []
    assert p2.denoise.granularity == 5
    assert p2.kernel_tier == "triton_vision"


def test_validate_catches_problems():
    p = pl.CompilePlan.from_dict({
        "graph_passes": ["bogus_pass"],
        "denoise": {"mode": "warp-specialize", "granularity": 99},
        "prefill": {"mode": "default", "cudagraph": True},
        "cache": "quantized", "source": "magic",
        "kernel_tier": "warp-specialize",
    })
    probs = p.validate()
    assert any("unregistered" in x for x in probs)
    assert any("granularity" in x for x in probs)
    assert any("denoise.mode" in x for x in probs)
    assert any("cudagraph" in x for x in probs)           # prefill cg with default mode
    assert any("cache.functionalize" in x for x in probs)
    assert any("source" in x for x in probs)
    assert any("kernel_tier" in x for x in probs)


def test_fp32_precision_axis():
    # Phase VI Task 20: fp32_precision defaults to "highest" (IEEE, the
    # historical convention); "high" (TF32) is legal and MUST change the
    # execution fingerprint (different captured kernels AND numerics);
    # anything else is rejected by validation.
    p = pl.CompilePlan()
    assert p.fp32_precision == "highest"
    assert p.validate() == []
    assert "high" in pl.FP32_PRECISIONS and "highest" in pl.FP32_PRECISIONS
    d = {"fp32_precision": "high"}
    p_hi = pl.CompilePlan.from_dict(d)
    assert p_hi.validate() == [], p_hi.validate()
    assert p_hi.to_dict()["fp32_precision"] == "high"
    assert (p_hi.execution_fingerprint()
            != pl.CompilePlan.from_dict({}).execution_fingerprint())
    bad = pl.CompilePlan.from_dict({"fp32_precision": "tf32"})
    assert any("fp32_precision" in x for x in bad.validate())


def test_vision_batch_cameras_axis():
    # Phase VI Task 22: cross-camera vision batching axis. Default False
    # (backward compatible); True is legal, serializes, and MUST change the
    # execution fingerprint (restructured execution + batched-GEMM numerics).
    p = pl.CompilePlan()
    assert p.vision_batch_cameras is False
    assert p.validate() == [], p.validate()
    d = {"vision_batch_cameras": True}
    p_b = pl.CompilePlan.from_dict(d)
    assert p_b.vision_batch_cameras is True
    assert p_b.validate() == [], p_b.validate()
    assert p_b.to_dict()["vision_batch_cameras"] is True
    assert (p_b.execution_fingerprint()
            != pl.CompilePlan.from_dict({}).execution_fingerprint())
    # old plans without the field deserialize to False
    old = {"prefill": {"compile": True, "mode": "reduce-overhead",
                       "scope": "prefill"}}
    p_old = pl.CompilePlan.from_dict(old)
    assert p_old.vision_batch_cameras is False
    assert p_old.validate() == [], p_old.validate()


def test_attention_qk_dtype_axis():
    # Phase VI Task 24: attention QK^T dtype axis. Default "fp32" (the model
    # default, backward compatible); "bf16" is legal, serializes, and MUST
    # change the execution fingerprint (different captured kernels AND
    # numerics); anything else is rejected by validation.
    p = pl.CompilePlan()
    assert p.attention_qk_dtype == "fp32"
    assert p.validate() == [], p.validate()
    assert "fp32" in pl.ATTENTION_QK_DTYPES and "bf16" in pl.ATTENTION_QK_DTYPES
    p_b = pl.CompilePlan.from_dict({"attention_qk_dtype": "bf16"})
    assert p_b.attention_qk_dtype == "bf16"
    assert p_b.validate() == [], p_b.validate()
    assert p_b.to_dict()["attention_qk_dtype"] == "bf16"
    assert (p_b.execution_fingerprint()
            != pl.CompilePlan.from_dict({}).execution_fingerprint())
    # old plans without the field deserialize to "fp32"
    old = {"prefill": {"compile": True, "mode": "reduce-overhead",
                       "scope": "prefill"}}
    p_old = pl.CompilePlan.from_dict(old)
    assert p_old.attention_qk_dtype == "fp32"
    assert p_old.validate() == [], p_old.validate()
    bad = pl.CompilePlan.from_dict({"attention_qk_dtype": "fp16"})
    assert any("attention_qk_dtype" in x for x in bad.validate())


def test_autotune_pin_axis():
    # Phase VI Task 25c: deterministic autotune pinning axis. Default ""
    # (native behavior); a table path is legal ONLY with an autotuning
    # denoise mode (silent no-op elsewhere is rejected), serializes, and
    # MUST change the execution fingerprint (a pin freezes one captured
    # draw of the kernel selection — a different executed program).
    base = {"denoise": {"compile": True, "mode": "max-autotune",
                        "cudagraph": True},
            "prefill": {"compile": True, "mode": "reduce-overhead",
                        "scope": "prefill", "vision": "cg_consolidated",
                        "kv_clone": False},
            "mark_step_begin": True}
    p = pl.CompilePlan()
    assert p.autotune_pin == ""
    assert p.validate() == [], p.validate()
    q = pl.CompilePlan.from_dict(dict(base, autotune_pin="results/x.json"))
    assert q.autotune_pin == "results/x.json"
    assert q.validate() == [], q.validate()
    assert pl.CompilePlan.from_dict(
        q.to_dict()).autotune_pin == "results/x.json"
    assert (q.execution_fingerprint()
            != pl.CompilePlan.from_dict(base).execution_fingerprint())
    # pin + non-autotuning mode: rejected, not silently ignored
    r = pl.CompilePlan.from_dict(
        dict(base, autotune_pin="x.json",
             denoise={"compile": True, "mode": "reduce-overhead"}))
    assert any("autotune_pin" in s for s in r.validate())


def test_legal_vs_benefit_separation():
    # KV hoisting: a LEGAL, lossless transform whose measured E2E benefit is negative.
    info = pass_info()
    assert info["loop_invariant_hoisting"]["benefit_class"] == "negative"
    # Phase VI: no unimplemented stub may be offered as a candidate. The stdlib-only
    # contract is CANDIDATE_PASSES == the implemented-pass table; the registry's
    # login-node fallback (torch-import failure -> stub description) is documented
    # degradation in passes/base.py, so the stub-DESCRIPTION check only applies where
    # the real pass modules actually loaded (torch importable).
    from ai_compiler.passes.base import _IMPLEMENTED
    assert set(CANDIDATE_PASSES) == {n for n, _, _ in _IMPLEMENTED}
    try:
        import torch  # noqa: F401
        torch_available = True
    except ImportError:
        torch_available = False
    if torch_available:
        for name in REGISTERED_PASS_NAMES:
            assert "not yet implemented" not in info[name]["description"], name
    # removed stubs are rejected by validation (not silently accepted)
    p = pl.CompilePlan.from_dict({"graph_passes": ["pattern_rewrite"]})
    assert any("unregistered" in x for x in p.validate())


if __name__ == "__main__":
    fails = 0
    names = ["test_registry_has_candidate_set", "test_default_plan_is_legal",
             "test_roundtrip", "test_validate_catches_problems",
             "test_legal_vs_benefit_separation", "test_vision_axis",
             "test_fp32_precision_axis", "test_vision_batch_cameras_axis",
             "test_attention_qk_dtype_axis", "test_autotune_pin_axis"]
    for name in names:
        try:
            globals()[name](); print("PASS", name)
        except Exception as e:
            fails += 1; print("FAIL", name, "->", repr(e))
    print(f"\n{len(names) - fails}/{len(names)} passed")
    sys.exit(1 if fails else 0)
