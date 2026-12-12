"""CPU-only tests for the AI-assisted strategy module (no torch/GPU)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ai_compiler import ai_strategy as ai
from ai_compiler.plan import CompilePlan


def _baseline():
    return CompilePlan.from_dict({
        "cache": "static_cache",
        "prefill": {"compile": True, "mode": "default"},
        "denoise": {"compile": True, "mode": "reduce-overhead", "cudagraph": True,
                    "granularity": 1},
        "graph_passes": []})


def test_ai_graph_applies_passes_only():
    b = _baseline()
    p = ai.parse_plan({"graph_passes": ["loop_invariant_hoisting"]}, "ai-graph", b)
    assert p.graph_passes == ["loop_invariant_hoisting"]
    assert p.prefill.mode == "default"          # baseline kept (out of scope)
    assert p.validate() == []


def test_scope_mask_rejects_out_of_scope():
    b = _baseline()
    try:
        ai.parse_plan({"prefill": {"compile": False}}, "ai-graph", b)
        raise SystemExit("expected out-of-scope rejection")
    except ValueError as e:
        assert "may only set" in str(e)


def test_ai_region_sets_regions():
    b = _baseline()
    p = ai.parse_plan({"denoise": {"granularity": 5, "cudagraph_scope": "full-loop"},
                       "prefill": {"mode": "max-autotune-no-cudagraphs",
                                   "scope": "full"}},
                      "ai-region", b)
    assert p.denoise.granularity == 5
    assert p.prefill.mode == "max-autotune-no-cudagraphs"
    # scope / cudagraph_scope must propagate too (P2 region-tier plans set them)
    assert p.prefill.scope == "full"
    assert p.denoise.cudagraph_scope == "full-loop"
    assert p.graph_passes == []                 # passes out of scope for ai-region
    assert p.validate() == []


def test_ai_kernel_sets_schedule():
    b = _baseline()
    p = ai.parse_plan({"kernel_schedule": {"block_M": 64, "block_N": 64,
                                           "block_K": 64, "threads": 128, "num_stages": 3}},
                      "ai-kernel", b)
    assert p.kernel_schedule.block_M == 64 and p.kernel_schedule.num_stages == 3
    assert p.kernel_tier == "default"          # tier untouched (not in the raw plan)
    assert p.validate() == []


def test_ai_kernel_sets_tier():
    b = _baseline()
    p = ai.parse_plan({"kernel_tier": "triton_vision"}, "ai-kernel", b)
    assert p.kernel_tier == "triton_vision"
    assert p.kernel_schedule.block_M == 128    # schedule untouched
    assert p.graph_passes == [] and p.validate() == []


def test_bad_kernel_tier_rejected():
    b = _baseline()
    try:
        ai.parse_plan({"kernel_tier": "warp-specialize"}, "ai-kernel", b)
        raise SystemExit("expected bad-tier rejection")
    except ValueError as e:
        assert "kernel_tier" in str(e)


def test_kernel_tier_out_of_scope_for_region():
    b = _baseline()
    try:
        ai.parse_plan({"kernel_tier": "triton_vision"}, "ai-region", b)
        raise SystemExit("expected out-of-scope rejection")
    except ValueError as e:
        assert "may only set" in str(e)


def test_ai_full_sets_everything():
    b = _baseline()
    p = ai.parse_plan({"graph_passes": ["loop_invariant_hoisting"],
                       "denoise": {"granularity": 10},
                       "kernel_schedule": {"block_M": 256, "block_N": 256},
                       "kernel_tier": "triton_vision"},
                      "ai-full", b)
    assert p.graph_passes and p.denoise.granularity == 10 and p.kernel_schedule.block_M == 256
    assert p.kernel_tier == "triton_vision"


def test_illegal_plan_rejected():
    b = _baseline()
    try:
        ai.parse_plan({"graph_passes": ["not_a_real_pass"]}, "ai-graph", b)
        raise SystemExit("expected illegal-pass rejection")
    except ValueError as e:
        assert "illegal plan" in str(e)


def test_prompt_scoped():
    b = _baseline()
    ctx = {"ir": {"nodes": 2592}, "legal_passes": {"loop_invariant_hoisting": {"benefit_class": "negative"}}}
    prompt = ai.render_prompt(ctx, "ai-graph", b)
    assert "ARM = ai-graph" in prompt
    # Phase VIII §2 (§10.89): ai-graph scope = graph_passes + licm (the
    # per_request_licm pass knob); the prompt must document the live scope.
    assert "You may ONLY set: ['graph_passes', 'licm']" in prompt
    assert "2592" in prompt and "negative" in prompt
    prompt2 = ai.render_prompt(ctx, "ai-kernel", b)
    assert "kernel_schedule" in prompt2 and "kernel_tier" in prompt2


if __name__ == "__main__":
    fails = 0
    names = ["test_ai_graph_applies_passes_only", "test_scope_mask_rejects_out_of_scope",
             "test_ai_region_sets_regions", "test_ai_kernel_sets_schedule",
             "test_ai_kernel_sets_tier", "test_bad_kernel_tier_rejected",
             "test_kernel_tier_out_of_scope_for_region",
             "test_ai_full_sets_everything", "test_illegal_plan_rejected",
             "test_prompt_scoped"]
    for name in names:
        try:
            globals()[name](); print("PASS", name)
        except Exception as e:
            fails += 1; print("FAIL", name, "->", repr(e))
    print(f"\n{len(names) - fails}/{len(names)} passed")
    sys.exit(1 if fails else 0)
