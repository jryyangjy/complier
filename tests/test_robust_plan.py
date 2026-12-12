"""CPU-only unit tests for the Task 25z46 cache robustness contract
(§10.86): CompilePlan.RobustSpec, the validate() pin-requires-protocol
enforcement, the execution-fingerprint exclusion, and the ai_strategy
surfaces (parse_plan scope, pin_table_info robustness field, prompt
guidance). No torch/GPU — mirrors tests/test_plan.py."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ai_compiler import plan as pl
from ai_compiler import ai_strategy as ais


def test_robust_spec_defaults_complete():
    rb = pl.RobustSpec()
    assert rb.complete
    assert rb.private_fresh_cache_dir and rb.atlc_default and rb.bc_neutralized


def test_robust_spec_from_dict():
    assert pl.RobustSpec.from_dict(None).complete
    assert pl.RobustSpec.from_dict({}).complete          # defaults all-True
    d = pl.RobustSpec(private_fresh_cache_dir=True, atlc_default=True,
                      bc_neutralized=False).to_dict()
    rb = pl.RobustSpec.from_dict(d)
    assert not rb.complete and not rb.bc_neutralized
    assert pl.RobustSpec.from_dict(rb.to_dict()) == rb  # round-trip


def test_plan_defaults_carry_full_protocol():
    p = pl.CompilePlan()
    assert p.robust.complete
    assert p.validate() == [], p.validate()
    d = p.to_dict()
    assert d["robust"] == p.robust.to_dict()            # serialized
    p2 = pl.CompilePlan.from_dict(d)
    assert p2.robust == p.robust                        # round-trip


def test_unpinned_plan_protocol_is_inert():
    # Without a pin the protocol changes nothing: illegal-field checks
    # must NOT fire, and the fingerprint must not move (same execution).
    d = pl.CompilePlan().to_dict()
    d["robust"] = {"private_fresh_cache_dir": False, "atlc_default": False,
                   "bc_neutralized": False}
    p = pl.CompilePlan.from_dict(d)
    assert not p.robust.complete
    assert p.validate() == [], p.validate()             # inert without pin
    base = pl.CompilePlan()
    assert p.execution_fingerprint() == base.execution_fingerprint()


def test_pinned_plan_requires_full_protocol():
    d = pl.CompilePlan().to_dict()
    d["autotune_pin"] = "results/fake_table.json"
    d["denoise"]["mode"] = "max-autotune"               # mode coupling
    ok = pl.CompilePlan.from_dict(d)
    assert ok.validate() == [], ok.validate()           # full protocol: legal
    for field in ("private_fresh_cache_dir", "atlc_default", "bc_neutralized"):
        dd = dict(d, robust=dict(ok.robust.to_dict(), **{field: False}))
        p = pl.CompilePlan.from_dict(dd)
        probs = p.validate()
        assert any("robustness" in x for x in probs), (field, probs)
        assert field in probs[-1], (field, probs)       # named in the problem


def test_pinned_plan_fingerprint_unaffected_by_protocol_field():
    # Valid pinned plans are protocol-forced-complete => no two VALID
    # pinned plans differ in robust => the field cannot split one
    # measurement into two fingerprints.
    d = pl.CompilePlan().to_dict()
    d["autotune_pin"] = "results/fake_table.json"
    d["denoise"]["mode"] = "max-autotune"
    p = pl.CompilePlan.from_dict(d)
    assert p.validate() == []
    assert p.execution_dict().get("robust") is None     # excluded by design


def test_ai_strategy_parse_keeps_protocol_and_scope():
    base = pl.CompilePlan()
    base.denoise.mode = "max-autotune"
    base.autotune_pin = "results/fake_table.json"
    p = ais.parse_plan({"graph_passes": []}, "ai-graph", base)
    assert p.robust.complete                            # contract carried
    # the robust field is a compiler-side contract, NOT an AI-decidable
    # axis in any arm:
    for arm in ("ai-graph", "ai-region", "ai-kernel", "ai-runtime",
                "ai-full"):
        try:
            ais.parse_plan({"robust": {"atlc_default": False}}, arm, base)
            raise AssertionError(f"arm {arm} accepted out-of-scope 'robust'")
        except ValueError:
            pass


def test_ai_strategy_prompt_and_table_info():
    ctx = ais.build_context({}, {}, {}, {}, {})
    assert "ROBUSTNESS CONTRACT" in ais.render_prompt(
        ctx, "ai-region", pl.CompilePlan())
    # pin_table_info surfaces the robustness standing (None for tables
    # stamped before the t25z46 protocol marker existed).
    for info in ais.pin_table_info().values():
        assert "robustness" in info