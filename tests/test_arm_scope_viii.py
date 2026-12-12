"""CPU-only tests for the Phase VIII §2 (§10.89) arm-scope alignment:
the ai-runtime arm, the new flat axes (mark_step_begin / kv_clone /
vision_batch_cameras / fp32_precision / attention_qk_dtype / licm),
prefill.vision parsing, and the no-decorative-field invariant (every arm
key is an execution-affecting CompilePlan capability with a real executor
site; cache/robust/source deliberately excluded — audit verdicts §10.89)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ai_compiler import ai_strategy as ai
from ai_compiler.plan import CompilePlan, PLAN_SOURCES


def _baseline():
    return CompilePlan.from_dict({
        "cache": "static_cache",
        "prefill": {"compile": True, "mode": "reduce-overhead",
                    "scope": "prefill", "vision": "cg_consolidated"},
        "denoise": {"compile": True, "mode": "reduce-overhead",
                    "cudagraph": True, "granularity": 1},
        "graph_passes": []})


def test_arm_scope_has_runtime_and_no_decorative_keys():
    assert "ai-runtime" in ai._ARM_SCOPE
    assert "ai-runtime" in PLAN_SOURCES
    # every arm key must be an execution-affecting capability of
    # CompilePlan: present in execution_dict (top level) or a known flat
    # alias ('kv_clone' -> prefill.kv_clone)
    flat_aliases = {"kv_clone"}
    ed = CompilePlan().execution_dict()
    for arm, keys in ai._ARM_SCOPE.items():
        for k in keys:
            assert k in ed or k in flat_aliases, (arm, k)
    # deliberate exclusions (audit verdicts, §10.89)
    all_keys = {k for keys in ai._ARM_SCOPE.values() for k in keys}
    assert "cache" not in all_keys     # fixed_buffer unimplemented; no value
    assert "robust" not in all_keys    # protocol contract, not a perf axis
    assert "source" not in all_keys    # metadata


def test_ai_runtime_sets_ms_and_kv_clone():
    b = _baseline()
    p = ai.parse_plan({"mark_step_begin": True, "kv_clone": False},
                      "ai-runtime", b)
    assert p.mark_step_begin is True
    assert p.prefill.kv_clone is False
    assert p.validate() == []
    # out-of-scope axes stay at baseline
    assert p.denoise.mode == "reduce-overhead"
    assert p.fp32_precision == "highest"


def test_kv_clone_without_ms_is_illegal():
    b = _baseline()   # prefill compiled reduce-overhead -> CG active
    try:
        ai.parse_plan({"kv_clone": False}, "ai-runtime", b)
        raise SystemExit("expected validate() rejection (kv_clone needs msB)")
    except ValueError as e:
        assert "mark_step_begin" in str(e)


def test_ai_kernel_numerics_axes():
    b = _baseline()
    p = ai.parse_plan({"fp32_precision": "high",
                       "attention_qk_dtype": "bf16"}, "ai-kernel", b)
    assert p.fp32_precision == "high"
    assert p.attention_qk_dtype == "bf16"
    assert p.validate() == []
    # membership enforced by validate()
    try:
        ai.parse_plan({"fp32_precision": "turbo"}, "ai-kernel", b)
        raise SystemExit("expected membership rejection")
    except ValueError:
        pass
    # numerics axes out of scope for ai-region
    try:
        ai.parse_plan({"fp32_precision": "high"}, "ai-region", b)
        raise SystemExit("expected scope rejection")
    except ValueError:
        pass


def test_ai_graph_licm_knob():
    b = _baseline()
    p = ai.parse_plan({"licm": {"hoist_chains": False}}, "ai-graph", b)
    assert p.licm.hoist_chains is False
    try:
        ai.parse_plan({"licm": {"hoist_all": True}}, "ai-graph", b)
        raise SystemExit("expected unknown-key rejection")
    except ValueError as e:
        assert "unknown" in str(e)
    # licm out of scope for ai-region
    try:
        ai.parse_plan({"licm": {"hoist_chains": False}}, "ai-region", b)
        raise SystemExit("expected scope rejection")
    except ValueError:
        pass


def test_ai_region_vision_and_vision_batch():
    b = _baseline()
    p = ai.parse_plan({"prefill": {"vision": "cg_consolidated_export_fuse",
                                   "scope": "prefill"},
                       "vision_batch_cameras": True}, "ai-region", b)
    assert p.prefill.vision == "cg_consolidated_export_fuse"
    assert p.vision_batch_cameras is True
    assert p.validate() == []
    # vision_batch out of scope for ai-kernel
    try:
        ai.parse_plan({"vision_batch_cameras": True}, "ai-kernel", b)
        raise SystemExit("expected scope rejection")
    except ValueError:
        pass


def test_ai_full_can_set_every_axis():
    b = _baseline()
    raw = {"graph_passes": [], "licm": {"hoist_chains": True},
           "prefill": {"mode": "reduce-overhead"},
           "denoise": {"mode": "max-autotune"},
           "vision_batch_cameras": True,
           "kernel_tier": "default",
           "fp32_precision": "high", "attention_qk_dtype": "bf16",
           "mark_step_begin": True, "kv_clone": False}
    p = ai.parse_plan(raw, "ai-full", b)
    assert p.mark_step_begin and not p.prefill.kv_clone
    assert p.denoise.mode == "max-autotune"
    assert p.fp32_precision == "high"
    assert p.attention_qk_dtype == "bf16"
    assert p.vision_batch_cameras is True
    assert p.validate() == []


def test_prompt_documents_runtime_and_numerics_axes():
    ctx = ai.build_context({}, {}, {}, {}, {})
    pr = ai.render_prompt(ctx, "ai-runtime", CompilePlan())
    assert "ARM = ai-runtime" in pr
    assert "mark_step_begin" in pr and "kv_clone" in pr
    pk = ai.render_prompt(ctx, "ai-kernel", CompilePlan())
    assert "fp32_precision" in pk and "attention_qk_dtype" in pk
    pg = ai.render_prompt(ctx, "ai-graph", CompilePlan())
    assert "hoist_chains" in pg
    prg = ai.render_prompt(ctx, "ai-region", CompilePlan())
    assert "vision_batch_cameras" in prg