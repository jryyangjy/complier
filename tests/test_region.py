"""CPU-only tests for the Compilation Region Selector (no torch/GPU)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ai_compiler.region import Candidate, select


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


if __name__ == "__main__":
    fails = 0
    for name in ["test_picks_fastest_correct", "test_correctness_gate_drops_nan_and_big_diff",
                 "test_no_candidate_passes", "test_compile_cost_matters_for_few_runs"]:
        try:
            globals()[name](); print("PASS", name)
        except Exception as e:
            fails += 1; print("FAIL", name, "->", repr(e))
    print(f"\n{4 - fails}/4 passed")
    sys.exit(1 if fails else 0)
