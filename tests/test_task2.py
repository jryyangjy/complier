"""CPU-only tests for Phase VI Task 2: executable per-op kernel_schedule.

Covers the KernelSchedule restructure (per-op `ops` map + backend/layout/fusion dims,
effective() resolution, validation), CompilePlan fingerprint/validate integration, the AI
strategy's per-op parse_plan, and the pure resolve_kernel_config resolution order
(ops[shape] > P1.3 winner [selective] > global tile). No torch/GPU required — runs on the
login node."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ai_compiler.strategy import (KernelSchedule, validate_kernel_schedule,
                                  KERNEL_BACKENDS, KERNEL_LAYOUTS, KERNEL_FUSIONS)
from ai_compiler.plan import CompilePlan
from ai_compiler import ai_strategy
from ai_compiler.kernel_patch import resolve_kernel_config, _NK_TO_SHAPE


# --------------------------------------------------------------- 1. KernelSchedule
def test_kernel_schedule_per_op_roundtrip():
    ks = KernelSchedule(ops={"vision_mlp_up": {"block_M": 64, "num_warps": 4,
                                               "layout": "kn", "fusion": "bias"}})
    d = ks.to_dict()
    assert d["layout"] == "kn" and d["fusion"] == "bias" and d["backend"] == "triton"
    assert d["ops"]["vision_mlp_up"]["block_M"] == 64
    ks2 = KernelSchedule.from_dict(d)
    assert ks2.to_dict() == d
    # empty ops omitted from to_dict (backward-compatible fingerprint surface)
    assert "ops" not in KernelSchedule().to_dict()


def test_kernel_schedule_effective_resolution():
    ks = KernelSchedule(block_M=128, threads=256, num_stages=2, layout="kn",
                        fusion="bias", backend="triton",
                        ops={"vision_mlp_up": {"block_M": 64, "num_warps": 4}})
    # op with entry: per-op overrides the global tile
    cfg = ks.effective("vision_mlp_up")
    assert cfg["block_M"] == 64 and cfg["num_warps"] == 4 and cfg["block_N"] == 128
    # op without entry: global defaults; threads normalized to warps
    cfg2 = ks.effective("vision_attn_proj")
    assert cfg2["block_M"] == 128 and cfg2["num_warps"] == 8      # threads 256 // 32
    # threads-only per-op override normalizes to num_warps
    ks3 = KernelSchedule(ops={"x": {"threads": 128}})
    assert ks3.effective("x")["num_warps"] == 4


def test_validate_kernel_schedule_new_dims():
    assert validate_kernel_schedule(KernelSchedule()) == []
    assert any("backend" in p for p in validate_kernel_schedule(
        KernelSchedule(backend="tilelang")))
    assert any("layout" in p for p in validate_kernel_schedule(KernelSchedule(layout="row")))
    assert any("fusion" in p for p in validate_kernel_schedule(KernelSchedule(fusion="relu")))
    # per-op entry validated
    probs = validate_kernel_schedule(KernelSchedule(ops={"vision_mlp_up": {"block_M": 100}}))
    assert any("ops[vision_mlp_up].block_M" in p for p in probs)
    # valid per-op entry (exploration dimensions) validates clean
    assert validate_kernel_schedule(KernelSchedule(
        ops={"vision_mlp_up": {"backend": "cublas", "layout": "nk", "fusion": "none",
                               "block_M": 64, "num_warps": 4, "num_stages": 3}})) == []


# --------------------------------------------------------------- 2. CompilePlan
def test_plan_per_op_schedule_fingerprint_and_validate():
    base = CompilePlan(kernel_tier="triton_vision")
    p_ops = CompilePlan.from_dict({"kernel_tier": "triton_vision",
                                   "kernel_schedule": {"ops": {"vision_mlp_up":
                                              {"block_M": 64, "num_warps": 4}}}})
    assert p_ops.kernel_schedule.ops["vision_mlp_up"]["block_M"] == 64
    # distinct schedule => distinct fingerprint (never merged into one measurement)
    assert p_ops.execution_fingerprint() != base.execution_fingerprint()
    # illegal per-op dim caught by validate
    bad = CompilePlan.from_dict({"kernel_tier": "triton_vision",
                                 "kernel_schedule": {"ops": {"vision_mlp_up":
                                            {"backend": "tilelang"}}}})
    assert any("backend" in p for p in bad.validate())
    # legal per-op schedule validates clean
    assert p_ops.validate() == []


# --------------------------------------------------------------- 3. AI strategy
def test_ai_strategy_parses_per_op_schedule():
    baseline = CompilePlan(kernel_tier="default")
    raw = {"kernel_schedule": {"ops": {"vision_mlp_up": {"block_M": 64, "num_warps": 4,
                                                         "layout": "kn"}},
                               "backend": "triton"},
           "kernel_tier": "triton_vision"}
    plan = ai_strategy.parse_plan(raw, "ai-kernel", baseline)
    assert plan.kernel_tier == "triton_vision"
    assert plan.kernel_schedule.ops["vision_mlp_up"]["block_M"] == 64
    assert plan.kernel_schedule.backend == "triton"
    # ai-kernel arm may NOT touch graph_passes (scope mask still enforced)
    try:
        ai_strategy.parse_plan({"graph_passes": ["cse"]}, "ai-kernel", baseline)
        assert False, "scope mask should reject out-of-scope key"
    except ValueError:
        pass


# --------------------------------------------------------------- 4. resolve_kernel_config
_WINNERS = {(3072, 768): {"config": [64, 64, 32, 4, 3], "speedup_vs_addmm": 1.15},
            (768, 768): {"config": [128, 32, 32, 8, 3], "speedup_vs_addmm": 0.53}}


def test_resolve_prefers_ops_over_winner():
    ks = KernelSchedule(ops={"vision_mlp_up": {"block_M": 32, "num_warps": 2}})
    cfg, source, skip = resolve_kernel_config(ks, _WINNERS, 3072, 768)
    assert source == "schedule_ops" and skip is None
    assert cfg["block_M"] == 32 and cfg["num_warps"] == 2    # AI override, not winner [64..]


def test_resolve_falls_back_to_winner_selective():
    ks = KernelSchedule()
    # mlp_up winner beats addmm -> patched with the winner config
    cfg, source, skip = resolve_kernel_config(ks, _WINNERS, 3072, 768)
    assert source == "p1_3_winner" and skip is None
    assert cfg["block_M"] == 64 and cfg["layout"] == "kn"
    # attn_proj winner LOSES (0.53) -> selective skip
    cfg2, source2, skip2 = resolve_kernel_config(ks, _WINNERS, 768, 768)
    assert cfg2 is None and source2 == "p1_3_winner" and "not_faster" in skip2


def test_resolve_ops_cublas_skips_and_explore_overrides_selective():
    ks = KernelSchedule(ops={"vision_attn_proj": {"backend": "cublas"}})
    cfg, source, skip = resolve_kernel_config(ks, _WINNERS, 768, 768)
    assert cfg is None and source == "schedule_ops" and "cublas" in skip
    # AI explicitly sets a config on a shape the winner rule would skip -> explored
    ks2 = KernelSchedule(ops={"vision_attn_proj": {"block_M": 64, "num_warps": 4}})
    cfg3, source3, skip3 = resolve_kernel_config(ks2, _WINNERS, 768, 768)
    assert cfg3 is not None and source3 == "schedule_ops" and skip3 is None
    assert cfg3["block_M"] == 64


if __name__ == "__main__":
    fails = 0
    names = ["test_kernel_schedule_per_op_roundtrip",
             "test_kernel_schedule_effective_resolution",
             "test_validate_kernel_schedule_new_dims",
             "test_plan_per_op_schedule_fingerprint_and_validate",
             "test_ai_strategy_parses_per_op_schedule",
             "test_resolve_prefers_ops_over_winner",
             "test_resolve_falls_back_to_winner_selective",
             "test_resolve_ops_cublas_skips_and_explore_overrides_selective"]
    for name in names:
        try:
            globals()[name](); print("PASS", name)
        except Exception as e:
            fails += 1; print("FAIL", name, "->", repr(e))
    print(f"\n{len(names) - fails}/{len(names)} passed")
    sys.exit(1 if fails else 0)