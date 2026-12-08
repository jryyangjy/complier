"""CPU-only unit tests for CompilePlan + the unified pass registry (no torch/GPU).
Verifies Phase III sec 4 core: plan schema/legality, registry name set, and the
explicit separation of legality from measured performance benefit."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ai_compiler import plan as pl
from ai_compiler.passes import REGISTERED_PASS_NAMES, get_pass, pass_info


def test_registry_has_candidate_set():
    want = {"loop_invariant_hoisting", "temporal_partial_evaluation",
            "mask_position_specialization", "static_buffer_planning",
            "redundant_cast_elimination", "pattern_rewrite"}
    assert want <= REGISTERED_PASS_NAMES, REGISTERED_PASS_NAMES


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


def test_legal_vs_benefit_separation():
    # KV hoisting: a LEGAL, lossless transform whose measured E2E benefit is negative.
    info = pass_info()
    assert info["loop_invariant_hoisting"]["benefit_class"] == "negative"
    # A registered but unimplemented candidate reports not-legal (not an error).
    ok, reason = get_pass("temporal_partial_evaluation", {}).is_legal(None, {})
    assert ok is False and "not implemented" in reason


if __name__ == "__main__":
    fails = 0
    names = ["test_registry_has_candidate_set", "test_default_plan_is_legal",
             "test_roundtrip", "test_validate_catches_problems",
             "test_legal_vs_benefit_separation"]
    for name in names:
        try:
            globals()[name](); print("PASS", name)
        except Exception as e:
            fails += 1; print("FAIL", name, "->", repr(e))
    print(f"\n{len(names) - fails}/{len(names)} passed")
    sys.exit(1 if fails else 0)
