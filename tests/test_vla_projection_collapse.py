"""Tests for exact algebraic composition of SmolVLA action projections."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from torch import nn
from ai_compiler.vla_passes import compose_action_projections


def test_composed_action_projection_matches_unfused_fp32():
    torch.manual_seed(23)
    batch, chunk, action_dim, hidden = 2, 50, 32, 64
    action = torch.randn(batch, chunk, action_dim)
    time = torch.randn(batch, hidden)
    action_in = nn.Linear(action_dim, hidden)
    time_in = nn.Linear(2 * hidden, hidden)
    w_eff, b_eff, w_time = compose_action_projections(action_in, time_in)
    original = torch.nn.functional.linear(
        torch.cat([action_in(action), time[:, None, :].expand(batch, chunk, hidden)], -1),
        time_in.weight, time_in.bias)
    collapsed = (torch.nn.functional.linear(action, w_eff, b_eff)
                 + torch.nn.functional.linear(time, w_time)[:, None, :])
    assert torch.allclose(collapsed, original, atol=2e-5, rtol=2e-5)


def test_composition_shapes_and_biasless_modules():
    action_in = nn.Linear(7, 16, bias=False)
    time_in = nn.Linear(32, 16, bias=False)
    w, b, wt = compose_action_projections(action_in, time_in)
    assert w.shape == (16, 7)
    assert b.shape == (16,)
    assert wt.shape == (16, 16)
