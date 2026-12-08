"""CPU-only regression tests for Phase VI Task 15: mark_step_begin as a
plan-expressible CompilePlan axis (the Task-13 lever moved from harness-level
wrapper into the compiler), plus the measured kv_clone dependency:

  1. backward compatibility: plans WITHOUT mark_step_begin parse to False and
     every historical field still round-trips (frozen fs_ai plans unaffected);
  2. execution fingerprint: mark_step_begin on/off are distinct programs and
     get distinct fingerprints (execution_dict participation);
  3. the validate() dependency (Task 4 vs Task 13): prefill.kv_clone=False
     with a reduce-overhead/max-autotune prefill region REQUIRES
     mark_step_begin=True — the infeasible corner is rejected, the Task-13
     configuration (nokv + msB) is legal, and kv_clone=False without prefill
     CG (clone gate inactive) stays legal;
  4. compiler integration (static source check — the GPU behavior was
     measured by benchmarks/task13_msb.py and task15_search.py): execute_plan
     installs torch.compiler.cudagraph_mark_step_begin() around
     predict_action_chunk when the flag is set and _rollback restores it."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ai_compiler.plan import CompilePlan


def _frozen_fs_ai():
    """The frozen Phase-VI best (Task 9 fs_ai) as a plan dict."""
    return {"graph_passes": ["per_request_licm"],
            "prefill": {"compile": True, "mode": "reduce-overhead",
                        "scope": "prefill", "vision": "cg_consolidated"},
            "denoise": {"compile": True, "mode": "reduce-overhead", "cudagraph": True,
                        "granularity": 1, "cudagraph_scope": "per-unit"},
            "cache": "static_cache", "kernel_tier": "default", "source": "rules"}


def test_mark_step_begin_backward_compat_and_roundtrip():
    # no mark_step_begin key -> default False (historical plans unaffected)
    p = CompilePlan.from_dict(_frozen_fs_ai())
    assert p.mark_step_begin is False
    assert not p.validate(), p.validate()
    p2 = CompilePlan.from_dict(p.to_dict())
    assert p2.to_dict() == p.to_dict()
    assert p2.mark_step_begin is False
    # the Task-13 best system plan round-trips with the flag on
    d = _frozen_fs_ai()
    d["prefill"]["kv_clone"] = False
    d["mark_step_begin"] = True
    p3 = CompilePlan.from_dict(d)
    assert p3.mark_step_begin is True
    assert not p3.validate(), p3.validate()
    assert CompilePlan.from_dict(p3.to_dict()).to_dict() == p3.to_dict()


def test_mark_step_begin_fingerprint_separation():
    base = _frozen_fs_ai()
    off = CompilePlan.from_dict(base)
    on = CompilePlan.from_dict({**base, "mark_step_begin": True})
    assert off.execution_fingerprint() != on.execution_fingerprint(), (
        "mark_step_begin changes execution and MUST separate fingerprints")
    # to_dict carries the flag (not stripped as metadata)
    assert on.to_dict()["mark_step_begin"] is True
    assert off.to_dict()["mark_step_begin"] is False


def test_kv_clone_requires_mark_step_begin_under_prefill_cg():
    def mk(**prefill_over):
        d = _frozen_fs_ai()
        d["prefill"].update(prefill_over)
        return d
    # nokv + prefill reduce-overhead + NO msB = the Task-4 infeasible corner
    d = mk(kv_clone=False)
    assert not CompilePlan.from_dict(d).validate() == []  # must have problems
    probs = CompilePlan.from_dict(d).validate()
    assert any("mark_step_begin" in p for p in probs), probs
    # nokv + prefill reduce-overhead + msB = the Task-13 winning config: legal
    d["mark_step_begin"] = True
    p = CompilePlan.from_dict(d)
    assert not p.validate(), p.validate()
    # clone kept: legal with or without msB
    d2 = mk()
    assert not CompilePlan.from_dict(d2).validate(), "clone=True must stay legal"
    d2["mark_step_begin"] = True
    assert not CompilePlan.from_dict(d2).validate()
    # nokv with a NON-CG prefill (clone gate inactive): kv_clone is moot -> legal
    d3 = mk(mode="default", kv_clone=False)
    assert not CompilePlan.from_dict(d3).validate(), (
        "kv_clone=False without prefill CG must not be rejected (clone gate off)")
    # max-autotune counts as CG for the dependency too
    d4 = mk(mode="max-autotune", kv_clone=False)
    probs = CompilePlan.from_dict(d4).validate()
    assert any("mark_step_begin" in p for p in probs), probs


def test_compiler_installs_msb_wrapper_and_rolls_back():
    src = (Path(__file__).resolve().parents[1]
           / "ai_compiler" / "compiler.py").read_text()
    assert "if plan.mark_step_begin:" in src
    assert "torch.compiler.cudagraph_mark_step_begin()" in src
    # wrapper target captured before installs and restored by _rollback
    assert "orig_pac = policy.predict_action_chunk" in src
    assert "policy.predict_action_chunk = orig_pac" in src
    # report records the axis for the harness/evidence chain
    assert 'report["mark_step_begin"]' in src


if __name__ == "__main__":
    fails = 0
    names = ["test_mark_step_begin_backward_compat_and_roundtrip",
             "test_mark_step_begin_fingerprint_separation",
             "test_kv_clone_requires_mark_step_begin_under_prefill_cg",
             "test_compiler_installs_msb_wrapper_and_rolls_back"]
    for name in names:
        try:
            globals()[name]()
            print("PASS", name)
        except Exception as e:
            fails += 1
            print("FAIL", name, "->", repr(e))
    print(f"\n{len(names) - fails}/{len(names)} passed")
    sys.exit(1 if fails else 0)