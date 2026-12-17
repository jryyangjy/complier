"""Checkpoint-matched conservative plan used by the SmolVLA-LIBERO FS-APE replay."""
import json
from pathlib import Path

from ai_compiler.plan import CompilePlan


def test_libero_stepwise_plan_is_valid_and_numerically_conservative():
    root = Path(__file__).resolve().parents[1]
    raw = json.loads((root / "configs/libero_stepwise_default.json").read_text())
    plan = CompilePlan.from_dict(raw)
    assert not plan.validate(), plan.validate()
    assert plan.graph_passes == []
    assert plan.prefill.compile is False
    assert plan.prefill.vision == "off"
    assert plan.denoise.compile is True
    assert plan.denoise.mode == "default"
    assert plan.denoise.cudagraph is False
    assert plan.fp32_precision == "highest"
    assert plan.attention_qk_dtype == "fp32"
    assert plan.vision_batch_cameras is False
    assert plan.autotune_pin == ""
