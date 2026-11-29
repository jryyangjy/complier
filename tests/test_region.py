"""CPU-only tests for the Compilation Region Selector (no torch/GPU)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ai_compiler.region import Candidate, select, auto_select, Scenario


def _cands():
    return [
        Candidate("eager", p50_ms=151.3, max_abs_diff=0.0, compile_s=0.0),
        Candidate("dynamo_30", p50_ms=30.2, max_abs_diff=0.02, compile_s=28.0),
        Candidate("dynamo_42", p50_ms=42.6, max_abs_diff=0.0, compile_s=28.0),
        Candidate("ir_hoist", p50_ms=45.8, max_abs_diff=0.0, compile_s=35.0),
        Candidate("nan_cfg", p50_ms=10.0, max_abs_diff=0.0, finite=False),
    ]


def test_picks_fastest_correct():
    best, ranking, _ = select(_cands(), n_runs=1000, max_diff=0.05)
    assert best == "dynamo_30"
    assert ranking[0][0] == "dynamo_30"


def test_correctness_gate_drops_nan_and_big_diff():
    best, ranking, problems = select(_cands(), n_runs=1000, max_diff=0.0)
    assert best == "dynamo_42"           # diff 0.02 config excluded
    assert any("nan_cfg" in p for p in problems)
    assert any("dynamo_30" in p for p in problems)


def test_no_candidate_passes():
    cands = [Candidate("big", p50_ms=10.0, max_abs_diff=0.5),
             Candidate("nan", p50_ms=10.0, max_abs_diff=0.0, finite=False)]
    best, ranking, problems = select(cands, max_diff=0.1)
    assert best is None and ranking == [] and problems


def test_compile_cost_matters_for_few_runs():
    # One-shot: the 28s cold compile dwarfs the 30ms latency -> eager wins.
    best, _, _ = select(_cands(), n_runs=1, max_diff=0.05)
    assert best == "eager"


def test_capture_cost_penalized():
    # A config whose CUDA-graph capture is expensive (12s) but same latency as a cheap one.
    a = Candidate("cheap_cg", p50_ms=30.0, max_abs_diff=0.0, compile_s=5.0, capture_s=1.0)
    b = Candidate("heavy_cg", p50_ms=30.0, max_abs_diff=0.0, compile_s=5.0, capture_s=12.0)
    # cold_start (n_runs=1): capture dominates -> cheap_cg wins
    best, _, _ = auto_select([a, b], Scenario.cold_start(n_runs=1))
    assert best == "cheap_cg"
    # capture cost is actually counted: heavy_cg rank is worse than cheap_cg
    _, ranking, _ = auto_select([a, b], Scenario.cold_start(n_runs=1))
    assert dict(ranking)["heavy_cg"] > dict(ranking)["cheap_cg"]


def test_scenario_changes_choice():
    # Same candidates, different deployment -> different pick (not hardcoded default-best).
    cands = [
        Candidate("eager", p50_ms=151.3, max_abs_diff=0.0, compile_s=0.0, capture_s=0.0),
        Candidate("cg30", p50_ms=30.2, max_abs_diff=0.02, compile_s=28.0, capture_s=4.0),
    ]
    b_lat, _, _ = auto_select(cands, Scenario.latency_bound(n_runs=1000, max_diff=0.05))
    b_cold, _, _ = auto_select(cands, Scenario.cold_start(n_runs=1, max_diff=0.05))
    assert b_lat == "cg30"      # many reuses: amortize compile, pick the fast CG config
    assert b_cold == "eager"    # one run: the 28s compile+4s capture dwarfs 30ms -> eager


def test_scenario_presets_valid():
    for preset in (Scenario.latency_bound(), Scenario.cold_start(), Scenario.memory_bound()):
        assert preset.n_runs >= 1
        assert preset.w_lat > 0
    # memory_bound actually penalizes peak mem
    a = Candidate("lowmem", p50_ms=30.0, max_abs_diff=0.0, peak_mem_mb=500.0)
    b = Candidate("highmem", p50_ms=30.0, max_abs_diff=0.0, peak_mem_mb=8000.0)
    best, _, _ = auto_select([a, b], Scenario.memory_bound())
    assert best == "lowmem"


if __name__ == "__main__":
    fails = 0
    for name in ["test_picks_fastest_correct", "test_correctness_gate_drops_nan_and_big_diff",
                 "test_no_candidate_passes", "test_compile_cost_matters_for_few_runs",
                 "test_capture_cost_penalized", "test_scenario_changes_choice",
                 "test_scenario_presets_valid"]:
        try:
            globals()[name](); print("PASS", name)
        except Exception as e:
            fails += 1; print("FAIL", name, "->", repr(e))
    print(f"\n{7 - fails}/7 passed")
    sys.exit(1 if fails else 0)
