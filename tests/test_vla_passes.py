"""Numerical test for SmolVLA action-time partial evaluation."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from torch import nn
from ai_compiler.vla_passes import action_time_partial_eval


def test_action_time_partial_eval_matches_concat_linear_fp32():
    torch.manual_seed(7)
    batch, chunk, hidden = 2, 50, 32
    action = torch.randn(batch, chunk, hidden)
    time = torch.randn(batch, hidden)
    linear = nn.Linear(2 * hidden, hidden)
    reference = linear(torch.cat([action, time[:, None, :].expand_as(action)], dim=-1))
    actual = action_time_partial_eval(action, time, linear)
    assert actual.shape == reference.shape
    assert torch.isfinite(actual).all()
    assert (actual - reference).abs().max().item() < 2e-5


def test_action_time_partial_eval_rejects_bad_shapes():
    torch.manual_seed(8)
    linear = nn.Linear(64, 32)
    action = torch.randn(2, 50, 32)
    time = torch.randn(2, 31)
    try:
        action_time_partial_eval(action, time, linear)
        raise AssertionError("bad time shape should be rejected")
    except ValueError as exc:
        assert "time shape" in str(exc)
