"""CPU-only unit tests for the strategy parser/legality (no torch/GPU)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ai_compiler import strategy as st  # noqa: E402


def test_example_loads():
    s = st.load_strategy(Path(__file__).resolve().parents[1] / "configs" / "strategy_example.json")
    assert s.compilation_granularity == 2
    assert s.graph_passes == ["loop_invariant_hoisting", "temporal_partial_evaluation"]
    assert s.kernel_schedule.block_N == 128


def test_roundtrip():
    s = st.Strategy.from_dict(
        {"graph_passes": ["pattern_rewrite"], "compilation_granularity": 5,
         "kernel_schedule": {"block_M": 64, "block_N": 64, "block_K": 32,
                             "threads": 128, "num_stages": 3}}
    )
    d = s.to_dict()
    assert d["compilation_granularity"] == 5
    assert st.validate(s) == []


def test_rejects_bad_schedule():
    s = st.Strategy.from_dict(
        {"graph_passes": ["nope"], "compilation_granularity": 99,
         "kernel_schedule": {"block_M": 33, "block_N": 64, "block_K": 32,
                             "threads": 100, "num_stages": 0}}
    )
    probs = st.validate(s)
    assert any("unregistered" in p for p in probs)
    assert any("granularity" in p for p in probs)
    assert any("block_M" in p for p in probs)      # 33 not power-of-two
    assert any("threads" in p for p in probs)      # 100 not power-of-two
    assert any("num_stages" in p for p in probs)


def test_hardware_smem_cap():
    # Tiny shared mem limit to force a failure on an oversized tile.
    s = st.Strategy.from_dict(
        {"graph_passes": [], "compilation_granularity": 1,
         "kernel_schedule": {"block_M": 256, "block_N": 256, "block_K": 128,
                             "threads": 256, "num_stages": 2}}
    )
    assert any("shared-memory" in p for p in st.validate(s, {"shared_mem_bytes_per_block": 1024}))
    assert st.validate(s, {"shared_mem_bytes_per_block": 10**9}) == []


if __name__ == "__main__":
    fails = 0
    for name in ["test_example_loads", "test_roundtrip", "test_rejects_bad_schedule", "test_hardware_smem_cap"]:
        try:
            globals()[name](); print("PASS", name)
        except Exception as e:
            fails += 1; print("FAIL", name, "->", repr(e))
    print(f"\n{4 - fails}/4 passed")
    sys.exit(1 if fails else 0)
