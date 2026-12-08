"""CPU-only tests for the Task 8 leak-free compilation search (p3_search.py).
No GPU / no real policy: the evaluator `_eval_one` is monkeypatched with a synthetic
latency table. Verifies the leak audit, the AI context carries only the TRANSFER prior
(calibration workload) + the AI's own target feedback, the axis helpers, the budget
readoff, and that coordinate descent improves over the default within budget."""
import sys
import types
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
_rs = types.ModuleType("run_smolvla")
_rs.build_batch = None
sys.modules.setdefault("run_smolvla", _rs)
import p3_search as p3
from p2_multilevel import GRAPH_TAGS, REGIONS, KERNEL_TAGS, DEFAULT_NAME


ALL_NAMES = [f"{g}__{r}__{k}" for g in GRAPH_TAGS for r in REGIONS for k in KERNEL_TAGS]


def _fake_space():
    return {n: None for n in ALL_NAMES}


def _fake_latency(name):
    g, r, k = p3._parse_axes(name)
    v = 40.0
    if r == "denoise_only":
        v -= 5.0
    if k == "triton_vision":
        v -= 2.0
    if g == "hoist":
        v += 3.0
    v += (sum(ord(c) for c in name) % 5) * 0.05      # deterministic tie-break jitter
    return round(v, 3)


def _mock_eval_named():
    """Evaluator keyed by candidate name; the runners are driven with space=name->name."""
    def _eval(policy, batch, noise, plan, ref):
        name = plan                       # fake space maps name -> name
        p50 = _fake_latency(name)
        return {"status": "ok", "p50": p50, "p95": p50 + 4, "finite": True,
                "max_abs_diff": 0.01, "mae": 0.005, "peak_mem_mb": 900.0,
                "kernel_tier": "default", "patched_linears": 0,
                "timings": {"install_s": 5.0, "first_call_s": 20.0}, "eval_seconds": 1.0}
    return _eval


def _named_space():
    return {n: n for n in ALL_NAMES}       # value == name so the mock can read it


# ------------------------------------------------------------------ leak audit
def test_leak_audit():
    p3._assert_no_leak({"a": {"b": [1, 2, {"c": "ok"}]}}, "clean")     # passes
    for bad in ({"grid_best_ms": 30.0}, {"x": {"gap_to_grid_best_ms": 1.0}},
                {"oracle": 1}, {"target_best_candidate": "n"}, {"gap_to_best": 2}):
        raised = False
        try:
            p3._assert_no_leak(bad, "bad")
        except AssertionError:
            raised = True
        assert raised, f"leak audit missed {bad}"


def test_build_context_carries_only_transfer_prior():
    cal = {"device": "RTX 5090", "capability": [12, 0],
           "region_times": {"embed_prefix_ms": 5.0},
           "kernel_verdicts": {}, "legal_passes": {}, "interaction": {},
           "historical_perf": {
               "no_hoist__full_perunit__default": {"p50": 34.0, "finite": True,
                                                    "max_abs_diff": 0.01},
               "hoist__full_perunit__default": {"p50": 99.0, "finite": True,
                                                 "max_abs_diff": 0.5}}}   # fails gate
    ctx = p3._build_context(cal, _fake_space(), "B2_s10")
    # carries the transfer prior (calibration workload), correctness-gated
    prior = ctx["calibration_history_B1_s10_TRANSFER_PRIOR"]
    assert "no_hoist__full_perunit__default" in prior
    assert "hoist__full_perunit__default" not in prior      # max_abs_diff > gate
    # carries structure + the AI's own feedback slot, and NOTHING about the target best
    assert set(ctx["candidate_names"]) == set(ALL_NAMES)
    assert ctx["target_feedback_so_far"] == []
    blob = str(ctx)
    for forbidden in p3.FORBIDDEN_KEYS:
        assert forbidden not in blob, f"context leaks '{forbidden}'"


def test_cal_ranking_gated_and_sorted():
    cal = {"historical_perf": {
        "a__x__default": {"p50": 30.0, "finite": True, "max_abs_diff": 0.0},
        "b__x__default": {"p50": 20.0, "finite": True, "max_abs_diff": 0.0},
        "c__x__default": {"p50": 10.0, "finite": True, "max_abs_diff": 0.9}}}  # gated out
    assert p3._cal_ranking(cal) == ["b__x__default", "a__x__default"]


# ------------------------------------------------------------------ axis helpers
def test_axis_helpers():
    assert p3._parse_axes("no_hoist__full_perunit__default") == \
        ("no_hoist", "full_perunit", "default")
    assert p3._with_axis("no_hoist__full_perunit__default", "kernel", "triton_vision") == \
        "no_hoist__full_perunit__triton_vision"
    assert p3._differs_only_in("no_hoist__prefill_perunit__default",
                               "no_hoist__full_perunit__default", "region")
    assert not p3._differs_only_in("hoist__prefill_perunit__default",
                                   "no_hoist__full_perunit__default", "region")
    assert not p3._differs_only_in("no_hoist__prefill_perunit__triton_vision",
                                   "no_hoist__full_perunit__default", "region")


# ------------------------------------------------------------------ readoff
def test_readoff():
    # readoff derives from the RAW per-eval data (status/p50), budget k INCLUDES
    # eval #k, and is clamped to the trajectory length.
    trace = [{"candidate": f"c{i}", "status": "ok", "p50": v}
             for i, v in enumerate((40.0, 38.0, 36.0, 35.0, 33.0, 33.0, 33.0))]
    ro = p3._readoff(trace)
    assert ro["1"] == 40.0 and ro["4"] == 35.0 and ro["8"] == 33.0   # 8 -> clamped to len
    # budget k includes eval #k itself (no off-by-one): a new best at eval 2 shows
    # up at budget 2, not budget 1.
    trace2 = [{"candidate": "a", "status": "ok", "p50": 50.0},
              {"candidate": "b", "status": "ok", "p50": 30.0}]
    ro2 = p3._readoff(trace2)
    assert ro2["1"] == 50.0 and ro2["4"] == 30.0
    # non-ok entries never count toward best-so-far
    trace3 = [{"candidate": "a", "status": "err", "p50": None},
              {"candidate": "b", "status": "ok", "p50": 30.0}]
    assert p3._readoff(trace3)["1"] is None and p3._readoff(trace3)["4"] == 30.0
    assert p3._readoff([]) == {str(b): None for b in p3.BUDGETS}


# ------------------------------------------------------------------ search runners
def test_random_respects_budget():
    orig = p3._eval_one
    p3._eval_one = _mock_eval_named()
    try:
        import random
        order = list(ALL_NAMES); random.Random(0).shuffle(order)
        trace = p3._run_budgeted(None, None, None, None, _named_space(), order, 4, "t")
        assert len(trace) == 4
        oks = [t["p50"] for t in trace]
        assert trace[-1]["best_so_far_ms"] == min(oks)
    finally:
        p3._eval_one = orig


def test_coordinate_improves_within_budget():
    orig = p3._eval_one
    p3._eval_one = _mock_eval_named()
    try:
        trace = p3._run_coordinate(None, None, None, None, _named_space(), 16, "t")
        assert 0 < len(trace) <= 16
        default_p50 = _fake_latency(DEFAULT_NAME)
        best = min(t["p50"] for t in trace if t["status"] == "ok")
        assert best < default_p50, "coordinate descent must beat the default"
        assert trace[-1]["best_so_far_ms"] == best
        # the final best must equal the true space best among evaluated candidates
        assert best == min(_fake_latency(t["candidate"]) for t in trace
                           if t["status"] == "ok")
    finally:
        p3._eval_one = orig


def test_coordinate_budget_clamp():
    orig = p3._eval_one
    p3._eval_one = _mock_eval_named()
    try:
        trace = p3._run_coordinate(None, None, None, None, _named_space(), 3, "t")
        assert len(trace) <= 3
    finally:
        p3._eval_one = orig


def test_fb_stem_normalizes_round_ids():
    # both round-id conventions normalize to one canonical stem (no double prefix)
    assert p3._fb_stem("oneshot") == "oneshot"
    assert p3._fb_stem("3") == "round_3"
    assert p3._fb_stem("round_3") == "round_3"
    assert p3._fb_stem("round_0") == "round_0"


if __name__ == "__main__":
    fails = 0
    names = ["test_leak_audit", "test_build_context_carries_only_transfer_prior",
             "test_cal_ranking_gated_and_sorted", "test_axis_helpers", "test_readoff",
             "test_random_respects_budget", "test_coordinate_improves_within_budget",
             "test_coordinate_budget_clamp", "test_fb_stem_normalizes_round_ids"]
    for name in names:
        try:
            globals()[name]()
            print("PASS", name)
        except Exception as e:
            fails += 1
            print("FAIL", name, "->", repr(e))
    print(f"\n{len(names) - fails}/{len(names)} passed")
    sys.exit(1 if fails else 0)