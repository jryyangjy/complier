"""CPU-only regression tests for Phase VI Task 13 (cudagraph_mark_step_begin
lever + the prefill.kv_clone plan axis):

  1. backward compatibility: a plan dict WITHOUT kv_clone parses to kv_clone=
     True (the proven Task-4b behavior), and every historical field still
     round-trips;
  2. the kv_clone=False plan (the Task-4 configuration, expressed for the
     mark_step_begin experiment) validates and round-trips, and gets a
     distinct execution fingerprint from its kv_clone=True twin (the two
     execute different programs);
  3. the compiler's clone gate reads the flag (static source check — the GPU
     behavior is measured by benchmarks/task13_msb.py)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ai_compiler.plan import CompilePlan, RegionSpec


def _base():
    return {"graph_passes": ["per_request_licm"],
            "prefill": {"compile": True, "mode": "reduce-overhead",
                        "scope": "prefill", "vision": "cg_consolidated"},
            "denoise": {"compile": True, "mode": "reduce-overhead", "cudagraph": True,
                        "granularity": 1, "cudagraph_scope": "per-unit"},
            "cache": "static_cache", "kernel_tier": "default", "source": "rules"}


def test_kv_clone_backward_compat_and_roundtrip():
    # no kv_clone key -> default True (proven behavior, historical plans unaffected)
    p = CompilePlan.from_dict(_base())
    assert p.prefill.kv_clone is True
    assert not p.validate(), p.validate()
    # every historical field still round-trips
    p2 = CompilePlan.from_dict(p.to_dict())
    assert p2.to_dict() == p.to_dict()
    assert not p2.validate(), p2.validate()
    # RegionSpec defaults untouched
    r = RegionSpec()
    assert (r.compile, r.mode, r.cudagraph, r.granularity, r.scope,
            r.cudagraph_scope, r.vision, r.kv_clone) == (
        True, "default", False, 1, "default", "per-unit", "off", True)


def test_kv_clone_false_plan():
    # Task 15 update: kv_clone=False under prefill CG now requires the
    # plan-level mark_step_begin axis (the Task-13 winning configuration
    # expressed entirely in the plan). The nokv-only corner — what the
    # Task-13 harness expressed with an out-of-plan wrapper — is rejected by
    # validate() (Task 4 infeasible corner without explicit step boundaries).
    d = _base()
    d["prefill"]["kv_clone"] = False
    p_rej = CompilePlan.from_dict(d)
    assert p_rej.prefill.kv_clone is False
    assert any("mark_step_begin" in x for x in p_rej.validate())
    d["mark_step_begin"] = True
    p = CompilePlan.from_dict(d)
    assert p.prefill.kv_clone is False and p.mark_step_begin is True
    problems = p.validate()
    assert not problems, problems
    p2 = CompilePlan.from_dict(p.to_dict())
    assert p2.prefill.kv_clone is False
    assert not p2.validate(), p2.validate()
    # distinct execution fingerprints (different programs)
    p_on = CompilePlan.from_dict(_base())
    assert p.execution_fingerprint() != p_on.execution_fingerprint()


def test_compiler_reads_kv_clone_flag():
    src = (Path(__file__).resolve().parents[1]
           / "ai_compiler" / "compiler.py").read_text()
    assert 'getattr(spec, "kv_clone", True)' in src, (
        "compiler clone gate must consume the plan kv_clone flag")


if __name__ == "__main__":
    fails = 0
    names = ["test_kv_clone_backward_compat_and_roundtrip",
             "test_kv_clone_false_plan",
             "test_compiler_reads_kv_clone_flag"]
    for name in names:
        try:
            globals()[name]()
            print("PASS", name)
        except Exception as e:
            fails += 1
            print("FAIL", name, "->", repr(e))
    print(f"\n{len(names) - fails}/{len(names)} passed")
    sys.exit(1 if fails else 0)