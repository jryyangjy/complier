"""CPU-only tests for the Phase VI Task 0 experiment infrastructure:
execution fingerprints, measurement sharing, worst-case correctness summaries,
anchor drift detection, hard budget enforcement, and guaranteed cleanup when a
measurement fails. Runs on the login node (real torch, no GPU)."""
import sys
import types
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
_rs = types.ModuleType("run_smolvla")
_rs.build_batch = None
sys.modules.setdefault("run_smolvla", _rs)
import torch  # real torch; these tests only use CPU paths
import p2_multilevel as p2
import p3_search as p3
from ai_compiler.plan import CompilePlan


def _plan(**over):
    d = {"graph_passes": [],
         "prefill": {"compile": True, "mode": "default", "scope": "full"},
         "denoise": {"compile": True, "mode": "reduce-overhead", "cudagraph": True,
                     "granularity": 1, "cudagraph_scope": "per-unit"},
         "cache": "static_cache", "kernel_tier": "default"}
    d.update(over)
    return CompilePlan.from_dict(d)


def _ok_rec(p50, diff, install=5.0, first=20.0):
    return {"p50": p50, "p95": p50 + 4.0, "finite": True, "max_abs_diff": diff,
            "mae": diff / 5, "peak_mem_mb": 900.0, "kernel_tier": "default",
            "patched_linears": 0,
            "timings": {"install_s": install, "first_call_s": first}}


def test_fingerprint_ignores_metadata():
    a = _plan(source="rules")
    b = _plan(source="ai-full")
    assert a.execution_fingerprint() == b.execution_fingerprint()


def test_fingerprint_catches_execution_diffs():
    base = _plan().execution_fingerprint()
    assert base != _plan(kernel_tier="triton_vision").execution_fingerprint()
    assert base != _plan(graph_passes=["loop_invariant_hoisting"]).execution_fingerprint()
    p1 = _plan(graph_passes=["loop_invariant_hoisting", "redundant_cast_elimination"])
    p2p = _plan(graph_passes=["redundant_cast_elimination", "loop_invariant_hoisting"])
    assert p1.execution_fingerprint() != p2p.execution_fingerprint()   # order matters
    rt = CompilePlan.from_dict(_plan().to_dict())
    assert rt.execution_fingerprint() == base                          # roundtrip stable


def test_group_by_fingerprint_shares_same_program():
    units = [("default", _plan()), ("ai_graph", _plan()),
             ("ai_kernel", _plan(kernel_tier="triton_vision"))]
    groups = p2.group_by_fingerprint(units)
    assert sorted(len(v) for v in groups.values()) == [1, 2]
    shared = [v for v in groups.values() if len(v) == 2][0]
    assert set(shared) == {"default", "ai_graph"}


def test_summarize_worst_case_and_raw_order():
    recs = [_ok_rec(31.0, 0.010), _ok_rec(30.0, 0.025, install=4.0, first=18.0)]
    s = p2._summarize(recs)
    assert s["p50"] == 30.5                        # median
    assert s["max_abs_diff"] == 0.025              # WORST across reps, not first
    assert s["per_rep_p50_raw"] == [31.0, 30.0]    # raw rep order, unsorted
    assert s["p50_min"] == 30.0 and s["p50_max"] == 31.0
    assert s["timings"]["install_s_max"] == 5.0


def test_summarize_all_errors():
    s = p2._summarize([{"error": "boom"}])
    assert "error" in s


def test_summarize_partial_errors():
    s = p2._summarize([_ok_rec(30.0, 0.01), {"error": "boom"}])
    assert s["reps_ok"] == 1 and s["reps"] == 2
    assert any("boom" in e for e in s["errors"])


def test_anchor_drift_flag():
    assert p2.anchor_drift_report([30.0, 30.5, 31.0])["flag"] is False
    d = p2.anchor_drift_report([30.0, 38.0, 30.2])
    assert d["flag"] is True and d["rel_spread"] > 0.10
    assert p2.anchor_drift_report([30.0]) is None


def test_budget_hard_stop():
    assert p3.enforce_budget(4, 4, 8) == 8
    rejected = False
    try:
        p3.enforce_budget(8, 1, 8)
    except SystemExit as e:
        rejected = "budget exhausted" in str(e)
    assert rejected


def test_measure_guarantees_cleanup_on_failure():
    import ai_compiler.compiler as comp
    state = {"cleanup": 0}

    def fake_execute(policy, batch, noise, plan):
        def run_fn():
            raise RuntimeError("boom")
        def cleanup():
            state["cleanup"] += 1
        return run_fn, {}, cleanup

    orig = comp.execute_plan
    cuda = torch.cuda
    names = ("empty_cache", "synchronize", "reset_peak_memory_stats",
             "max_memory_allocated", "is_available", "Event")
    stubs = {n: getattr(cuda, n, None) for n in names}

    class FakeEvent:
        def __init__(self, *a, **k):
            pass
        def record(self):
            pass
        def elapsed_time(self, other):
            return 30.0

    comp.execute_plan = fake_execute
    cuda.empty_cache = lambda: None
    cuda.synchronize = lambda: None
    cuda.reset_peak_memory_stats = lambda: None
    cuda.max_memory_allocated = lambda: 0
    cuda.is_available = lambda: False
    cuda.Event = FakeEvent
    try:
        raised = False
        try:
            p2.measure(None, None, None, _plan())
        except RuntimeError:
            raised = True
        assert raised, "measure must propagate the failure"
    finally:
        comp.execute_plan = orig
        for n, v in stubs.items():
            if v is not None:
                setattr(cuda, n, v)
    assert state["cleanup"] == 1, "cleanup must run exactly once on failure"


if __name__ == "__main__":
    fails = 0
    names = ["test_fingerprint_ignores_metadata",
             "test_fingerprint_catches_execution_diffs",
             "test_group_by_fingerprint_shares_same_program",
             "test_summarize_worst_case_and_raw_order",
             "test_summarize_all_errors", "test_summarize_partial_errors",
             "test_anchor_drift_flag", "test_budget_hard_stop",
             "test_measure_guarantees_cleanup_on_failure"]
    for name in names:
        try:
            globals()[name](); print("PASS", name)
        except Exception as e:
            fails += 1; print("FAIL", name, "->", repr(e))
    print(f"\n{len(names) - fails}/{len(names)} passed")
    sys.exit(1 if fails else 0)