"""Numerical tests for fused SmolVLA action-time Triton projection."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from torch import nn
from ai_compiler.vla_triton import action_time_fused_triton


def test_fused_action_time_matches_reference():
    if not torch.cuda.is_available():
        return
    torch.manual_seed(19)
    for dtype in (torch.bfloat16, torch.float16):
        batch, chunk, hidden = 2, 50, 720
        action = torch.randn(batch, chunk, hidden, device="cuda", dtype=dtype)
        time = torch.randn(batch, hidden, device="cuda", dtype=dtype)
        linear = nn.Linear(2 * hidden, hidden, device="cuda", dtype=dtype)
        expanded = time[:, None, :].expand_as(action)
        expected = torch.nn.functional.silu(
            linear(torch.cat([action, expanded], dim=-1)))
        actual = action_time_fused_triton(action, time, linear)
        torch.cuda.synchronize()
        diff = (actual.float() - expected.float()).abs()
        assert torch.isfinite(actual).all()
        assert diff.max().item() < 0.08
        assert diff.mean().item() < 0.006



def test_collapsed_action_time_fused_matches_reference():
    if not torch.cuda.is_available():
        return
    from ai_compiler.vla_triton import vla_action_projection_collapse_fused_op
    torch.manual_seed(23)
    batch, chunk, action_dim, hidden = 2, 50, 32, 720
    action = torch.randn(batch, chunk, action_dim, device="cuda",
                         dtype=torch.bfloat16)
    time = torch.randn(batch, hidden, device="cuda", dtype=torch.bfloat16)
    w_action = torch.randn(hidden, action_dim, device="cuda",
                           dtype=torch.bfloat16)
    w_time = torch.randn(hidden, hidden, device="cuda",
                         dtype=torch.bfloat16)
    bias = torch.randn(hidden, device="cuda", dtype=torch.bfloat16)
    expected_pre = (torch.nn.functional.linear(
        action.float(), w_action.float(), bias.float()) +
        torch.nn.functional.linear(time.float(), w_time.float(), None)[:, None, :])
    expected = torch.nn.functional.silu(expected_pre.to(torch.bfloat16))
    actual = vla_action_projection_collapse_fused_op(
        action, time, w_action, w_time, bias)
    torch.cuda.synchronize()
    diff = (actual.float() - expected.float()).abs()
    assert torch.isfinite(actual).all()
    assert diff.max().item() <= 0.03
    assert diff.mean().item() <= 0.002


def test_collapsed_action_time_custom_op_has_fake_shape():
    from ai_compiler.vla_triton import vla_action_projection_collapse_fused_op
    action = torch.empty((2, 50, 32), device="meta", dtype=torch.bfloat16)
    time = torch.empty((2, 720), device="meta", dtype=torch.bfloat16)
    w_action = torch.empty((720, 32), device="meta", dtype=torch.bfloat16)
    w_time = torch.empty((720, 720), device="meta", dtype=torch.bfloat16)
    bias = torch.empty((720,), device="meta", dtype=torch.bfloat16)
    out = vla_action_projection_collapse_fused_op(
        action, time, w_action, w_time, bias, 16, 64, 32, 64, 4, 3)
    assert tuple(out.shape) == (2, 50, 720)


def test_collapsed_action_time_fused_supports_official_fp32_noise():
    if not torch.cuda.is_available():
        return
    from ai_compiler.vla_triton import vla_action_projection_collapse_fused_op
    torch.manual_seed(29)
    batch, chunk, action_dim, hidden = 2, 50, 32, 720
    action = torch.randn(batch, chunk, action_dim, device="cuda", dtype=torch.float32)
    time = torch.randn(batch, hidden, device="cuda", dtype=torch.float32)
    w_action = torch.randn(hidden, action_dim, device="cuda", dtype=torch.float32)
    w_time = torch.randn(hidden, hidden, device="cuda", dtype=torch.float32)
    bias = torch.randn(hidden, device="cuda", dtype=torch.float32)
    expected = torch.nn.functional.silu(
        torch.nn.functional.linear(action, w_action, bias)
        + torch.nn.functional.linear(time, w_time)[:, None, :])
    actual = vla_action_projection_collapse_fused_op(
        action, time, w_action, w_time, bias)
    torch.cuda.synchronize()
    diff = (actual.float() - expected.float()).abs()
    assert torch.isfinite(actual).all()
    assert diff.max().item() <= 0.03
    assert diff.mean().item() <= 0.002
