"""Correctness and agent-discovery tests for SmolVLA action-head/Euler fusion."""
import enum
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn
import torch.nn.functional as F

from ai_compiler.agentic import VLAAgenticCompiler
from ai_compiler.plan import CompilePlan
from ai_compiler.vla_action_euler import (
    action_head_euler_reference,
    fused_action_head_euler,
    install_action_head_euler_fusion,
    _action_head_euler_custom_op,
)


class _FlowConvention(enum.Enum):
    NOISE_AT_ONE = "noise_at_one"
    NOISE_AT_ZERO = "noise_at_zero"


def _baseline():
    return CompilePlan.from_dict({
        "cache": "static_cache",
        "prefill": {"compile": True, "mode": "default", "scope": "prefill"},
        "denoise": {
            "compile": True, "mode": "reduce-overhead",
            "cudagraph": True, "granularity": 1,
            "cudagraph_scope": "per-unit",
        },
        "graph_passes": [],
    })


def test_fused_action_head_euler_cpu_matches_original_operation_order():
    torch.manual_seed(17)
    hidden = torch.randn(2, 5, 16)
    x_t = torch.randn(2, 5, 4)
    weight = torch.randn(4, 16)
    bias = torch.randn(4)
    dt = -0.1

    expected = x_t + dt * F.linear(hidden, weight, bias)
    actual = action_head_euler_reference(hidden, x_t, weight, bias, dt)
    fallback = fused_action_head_euler(hidden, x_t, weight, bias, dt)

    assert torch.equal(actual, expected)
    assert torch.equal(fallback, expected)


def test_action_head_euler_custom_op_is_torch_compile_graphable():
    if _action_head_euler_custom_op is None:
        pytest.skip("PyTorch custom_op API unavailable")
    torch.manual_seed(171)
    hidden = torch.randn(2, 5, 16)
    x_t = torch.randn(2, 5, 4)
    weight = torch.randn(4, 16)
    bias = torch.randn(4)
    dt = -0.1

    expected = action_head_euler_reference(hidden, x_t, weight, bias, dt)
    direct = _action_head_euler_custom_op(hidden, x_t, weight, bias, dt)
    compiled = torch.compile(
        lambda h, x, w, b: _action_head_euler_custom_op(h, x, w, b, dt),
        backend="eager",
    )
    graph_result = compiled(hidden, x_t, weight, bias)
    assert torch.equal(direct, expected)
    assert torch.equal(graph_result, expected)


def test_full_loop_chunk_euler_runs_action_head_custom_op_inside_compiled_chunk(monkeypatch):
    if _action_head_euler_custom_op is None:
        pytest.skip("PyTorch custom_op API unavailable")
    from ai_compiler import chunk_euler

    if not chunk_euler._HAS:
        pytest.skip("LeRobot flow integrator unavailable")

    torch.manual_seed(172)
    weight = torch.randn(4, 8)
    bias = torch.randn(4)
    calls = {"original": 0}

    def original(*args, **kwargs):
        calls["original"] += 1
        raise AssertionError("full-loop compiler bypassed the original Python Euler loop")

    original._flowspec_action_head_euler = {
        "op": _action_head_euler_custom_op,
        "weight": weight,
        "bias": bias,
    }
    monkeypatch.setattr(chunk_euler._ms, "euler_integrate", original)

    # Keep the test CPU-only while still tracing the entire solver chunk.
    real_compile = torch.compile
    monkeypatch.setattr(
        torch, "compile",
        lambda fn, mode=None, **kwargs: real_compile(
            fn, backend="eager", mode=mode, **kwargs),
    )
    uninstall = chunk_euler.install_chunk_euler("eager", 10)
    try:
        noise = torch.randn(2, 5, 4)

        def denoise_fn(x_t, timestep):
            return torch.cat([x_t, x_t], dim=-1) + timestep[:, None, None]

        expected = noise.clone()
        dt = -0.1
        for step in range(10):
            timestep = torch.full((2,), 1.0 + step * dt)
            hidden = denoise_fn(expected, timestep)
            expected = expected + dt * F.linear(hidden, weight, bias)

        actual = chunk_euler._ms.euler_integrate(
            denoise_fn, noise, 10,
            convention=chunk_euler.FlowConvention.NOISE_AT_ONE,
        )
        assert torch.equal(actual, expected)
        assert calls["original"] == 0
    finally:
        uninstall()


def test_exported_denoise_graph_is_safe_to_inline_into_fullgraph():
    import torch
    from torch import nn
    from ai_compiler.compiler import _compile_safe_export_module

    torch.manual_seed(174)
    module = nn.Sequential(nn.Linear(8, 16), nn.SiLU(), nn.Linear(16, 8)).eval()
    sample = torch.randn(2, 8)
    exported = torch.export.export(module, (sample,))
    graph = _compile_safe_export_module(exported)

    assert len(graph._forward_pre_hooks) == 0
    assert len(graph._forward_hooks) == 0
    compiled = torch.compile(
        lambda x: graph(x), backend="eager", fullgraph=True)
    torch.testing.assert_close(compiled(sample), module(sample))


def test_full_loop_licm_context_is_prepared_outside_graph_and_passed_as_inputs(monkeypatch):
    if _action_head_euler_custom_op is None:
        pytest.skip("PyTorch custom_op API unavailable")
    from ai_compiler import chunk_euler

    if not chunk_euler._HAS:
        pytest.skip("LeRobot flow integrator unavailable")

    torch.manual_seed(173)
    weight = torch.randn(4, 8)
    bias = torch.randn(4)
    counters = {"prepare": 0, "compiled_step": 0, "wrapper": 0}

    def denoise_step(prefix_pad_masks, past_key_values, x_t, timestep):
        counters["wrapper"] += 1
        raise AssertionError("full-loop graph called the stateful LICM wrapper")

    def prepare_solver_context(prefix_pad_masks, past_key_values):
        counters["prepare"] += 1
        return (prefix_pad_masks, past_key_values["token"])

    class DenoiseGraph(nn.Module):
        def forward(self, x_t, timestep, prefix_pad_masks, token):
            return (
                torch.cat([x_t, x_t], dim=-1)
                + timestep[:, None, None]
                + 0.001 * prefix_pad_masks[:, None, None]
                + 0.002 * token[:, None, None]
            )

    prefix_pad_masks = torch.tensor([1.0, 0.0])
    past_key_values = {"token": torch.tensor([0.5, -0.5])}
    sample_x = torch.randn(2, 5, 4)
    sample_t = torch.ones(2)
    from ai_compiler.compiler import _compile_safe_export_module
    exported = torch.export.export(
        DenoiseGraph(), (sample_x, sample_t, prefix_pad_masks, past_key_values["token"]))
    denoise_graph = _compile_safe_export_module(exported)

    def compiled_solver_step(x_t, timestep, prefix_pad_masks, token):
        counters["compiled_step"] += 1
        return denoise_graph(x_t, timestep, prefix_pad_masks, token)

    denoise_step._flowspec_prepare_solver_context = prepare_solver_context
    denoise_step._flowspec_compiled_solver_step = compiled_solver_step
    model = SimpleNamespace(denoise_step=denoise_step)

    def make_denoise_fn(self, prefix_pad_masks, past_key_values):
        return lambda input_x_t, current_timestep: self.denoise_step(
            prefix_pad_masks=prefix_pad_masks,
            past_key_values=past_key_values,
            x_t=input_x_t,
            timestep=current_timestep,
        )

    denoise_fn = make_denoise_fn(model, prefix_pad_masks, past_key_values)

    def original(*args, **kwargs):
        raise AssertionError("compiled Euler path called the original integrator")

    original._flowspec_action_head_euler = {
        "op": _action_head_euler_custom_op,
        "weight": weight,
        "bias": bias,
    }
    monkeypatch.setattr(chunk_euler._ms, "euler_integrate", original)
    real_compile = torch.compile
    monkeypatch.setattr(
        torch, "compile",
        lambda fn, mode=None, **kwargs: real_compile(
            fn, backend="eager", mode=mode, **kwargs),
    )
    uninstall = chunk_euler.install_chunk_euler("eager", 10)
    try:
        noise = torch.randn(2, 5, 4)
        dt = -0.1

        def reference(prefix, cache):
            expected = noise.clone()
            for step in range(10):
                timestep = torch.full((2,), 1.0 + step * dt)
                hidden = compiled_solver_step(
                    expected, timestep, prefix, cache["token"])
                expected = expected + dt * F.linear(hidden, weight, bias)
            return expected

        expected = reference(prefix_pad_masks, past_key_values)
        actual = chunk_euler._ms.euler_integrate(
            denoise_fn, noise, 10,
            convention=chunk_euler.FlowConvention.NOISE_AT_ONE,
        )
        assert torch.equal(actual, expected)

        # A new observation gets a new prefix cache. The same compiled solver
        # must consume the new K/V-derived tensors rather than captured values.
        prefix_pad_masks_2 = torch.tensor([0.0, 1.0])
        past_key_values_2 = {"token": torch.tensor([-0.25, 0.75])}
        denoise_fn_2 = make_denoise_fn(
            model, prefix_pad_masks_2, past_key_values_2)
        expected_2 = reference(prefix_pad_masks_2, past_key_values_2)
        actual_2 = chunk_euler._ms.euler_integrate(
            denoise_fn_2, noise, 10,
            convention=chunk_euler.FlowConvention.NOISE_AT_ONE,
        )
        assert torch.equal(actual_2, expected_2)
        assert not torch.equal(actual_2, actual)
        assert counters == {"prepare": 2, "compiled_step": 40, "wrapper": 0}
    finally:
        uninstall()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph test requires an NVIDIA GPU")
def test_full_loop_cuda_graph_replays_fresh_licm_context_without_dynamo(monkeypatch):
    if _action_head_euler_custom_op is None:
        pytest.skip("PyTorch custom_op API unavailable")
    from ai_compiler import chunk_euler
    from ai_compiler.compiler import _compile_safe_export_module

    if not chunk_euler._HAS:
        pytest.skip("LeRobot flow integrator unavailable")

    torch.manual_seed(175)
    device = torch.device("cuda")
    weight = torch.randn(4, 8, device=device)
    bias = torch.randn(4, device=device)

    class DenoiseGraph(nn.Module):
        def forward(self, x_t, timestep, prefix, token):
            return (
                torch.cat([x_t, x_t], dim=-1)
                + timestep[:, None, None]
                + 0.001 * prefix[:, None, None]
                + 0.002 * token[:, None, None]
            )

    graph_module = DenoiseGraph().eval()
    sample_x = torch.randn(2, 5, 4, device=device)
    sample_t = torch.ones(2, device=device)
    sample_prefix = torch.tensor([1.0, 0.0], device=device)
    sample_token = torch.tensor([0.5, -0.5], device=device)
    exported = torch.export.export(
        graph_module, (sample_x, sample_t, sample_prefix, sample_token))
    denoise_graph = _compile_safe_export_module(exported)

    def denoise_step(prefix_pad_masks, past_key_values, x_t, timestep):
        raise AssertionError("full-loop graph entered the stateful Python wrapper")

    def prepare_solver_context(prefix_pad_masks, past_key_values):
        return (prefix_pad_masks, past_key_values["token"])

    def compiled_solver_step(x_t, timestep, prefix_pad_masks, token):
        return denoise_graph(x_t, timestep, prefix_pad_masks, token)

    denoise_step._flowspec_prepare_solver_context = prepare_solver_context
    denoise_step._flowspec_compiled_solver_step = compiled_solver_step
    model = SimpleNamespace(denoise_step=denoise_step)

    def make_denoise_fn(prefix, cache):
        return lambda x_t, timestep: model.denoise_step(
            prefix_pad_masks=prefix, past_key_values=cache,
            x_t=x_t, timestep=timestep)

    def original(*args, **kwargs):
        raise AssertionError("full-loop path called the original Python integrator")

    original._flowspec_action_head_euler = {
        "op": _action_head_euler_custom_op,
        "weight": weight,
        "bias": bias,
    }
    monkeypatch.setattr(chunk_euler._ms, "euler_integrate", original)
    monkeypatch.setattr(
        torch, "compile",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("full-loop CUDA graph must not invoke Dynamo")),
    )
    uninstall = chunk_euler.install_chunk_euler("reduce-overhead", 10)
    try:
        dt = -0.1

        def reference(noise, prefix, cache):
            out = noise.clone()
            for step in range(10):
                timestep = torch.full((2,), 1.0 + step * dt, device=device)
                hidden = compiled_solver_step(
                    out, timestep, prefix, cache["token"])
                out = out + dt * F.linear(hidden, weight, bias)
            return out

        noise_1 = torch.randn(2, 5, 4, device=device)
        prefix_1 = torch.tensor([1.0, 0.0], device=device)
        cache_1 = {"token": torch.tensor([0.5, -0.5], device=device)}
        actual_1 = chunk_euler._ms.euler_integrate(
            make_denoise_fn(prefix_1, cache_1), noise_1, 10,
            convention=chunk_euler.FlowConvention.NOISE_AT_ONE)
        expected_1 = reference(noise_1, prefix_1, cache_1)
        torch.cuda.synchronize()
        torch.testing.assert_close(actual_1, expected_1, rtol=1e-4, atol=1e-5)

        # Same shapes, different request cache and noise: graph replay must
        # consume the new static-buffer contents, not the first request.
        noise_2 = torch.randn(2, 5, 4, device=device)
        prefix_2 = torch.tensor([0.0, 1.0], device=device)
        cache_2 = {"token": torch.tensor([-0.25, 0.75], device=device)}
        actual_2 = chunk_euler._ms.euler_integrate(
            make_denoise_fn(prefix_2, cache_2), noise_2, 10,
            convention=chunk_euler.FlowConvention.NOISE_AT_ONE)
        expected_2 = reference(noise_2, prefix_2, cache_2)
        torch.cuda.synchronize()
        torch.testing.assert_close(actual_2, expected_2, rtol=1e-4, atol=1e-5)
        assert not torch.equal(actual_1, actual_2)
    finally:
        uninstall()


def test_installed_integrator_preserves_all_euler_steps_and_rolls_back():
    torch.manual_seed(18)
    module = SimpleNamespace(
        FlowConvention=_FlowConvention,
        euler_integrate=lambda *args, **kwargs: None,
    )
    model = SimpleNamespace(
        action_out_proj=nn.Linear(8, 4),
        training=False,
        config=SimpleNamespace(num_steps=2, chunk_size=5),
        rtc_processor=SimpleNamespace(is_debug_enabled=lambda: False),
        _rtc_enabled=lambda: False,
    )
    original_forward = model.action_out_proj.forward
    original_integrate = module.euler_integrate
    weight = model.action_out_proj.weight.detach().clone()
    bias = model.action_out_proj.bias.detach().clone()
    report = {}

    undo = install_action_head_euler_fusion(model, report, modeling_module=module)
    assert module.euler_integrate is not original_integrate
    assert report["action_head_euler_fusion"]["enabled"] is True
    assert report["vla_passes"][-1]["name"] == "action_head_euler_fusion"

    noise = torch.randn(2, 5, 4)

    def denoise_fn(x_t, timestep):
        return torch.cat([x_t, x_t], dim=-1) + timestep[:, None, None]

    expected = noise.clone()
    dt = -0.5
    for step in range(2):
        timestep = torch.full((2,), 1.0 + step * dt, dtype=torch.float32)
        hidden = denoise_fn(expected, timestep)
        expected = expected + dt * F.linear(hidden, weight, bias)

    actual = module.euler_integrate(
        denoise_fn,
        noise,
        2,
        rtc_processor=model.rtc_processor,
        rtc_enabled=False,
        inference_delay=None,
        prev_chunk_left_over=None,
        execution_horizon=None,
        precompute_times=True,
    )
    assert torch.equal(actual, expected)

    undo()
    assert module.euler_integrate is original_integrate
    assert "forward" not in model.action_out_proj.__dict__
    assert model.action_out_proj.forward.__func__ is original_forward.__func__
    assert not hasattr(model, "_flowspec_action_head_euler_fusion")


def test_action_head_fusion_rejects_rtc_guidance():
    model = SimpleNamespace(
        action_out_proj=nn.Linear(8, 4),
        training=False,
        config=SimpleNamespace(num_steps=10, chunk_size=50),
        rtc_processor=SimpleNamespace(is_debug_enabled=lambda: False),
        _rtc_enabled=lambda: True,
    )
    module = SimpleNamespace(
        FlowConvention=_FlowConvention,
        euler_integrate=lambda *args, **kwargs: None,
    )
    with pytest.raises(RuntimeError, match="RTC"):
        install_action_head_euler_fusion(model, {}, modeling_module=module)


def test_plan_accepts_chunked_and_full_loop_euler_capture_for_action_head_fusion():
    plan = _baseline()
    plan.vla_optimizations = ["action_head_euler_fusion"]
    assert not plan.validate()

    plan.denoise.cudagraph_scope = "grouped"
    plan.denoise.granularity = 5
    assert not plan.validate()

    plan.denoise.cudagraph_scope = "full-loop"
    plan.denoise.granularity = 10
    assert not plan.validate()


def test_final_b1_plan_accepts_full_loop_aef():
    root = Path(__file__).resolve().parents[1]
    base = CompilePlan.from_dict(
        json.loads((root / "configs/final_plans/B1.json").read_text()))
    loop_dict = base.to_dict()
    loop_dict["denoise"]["cudagraph_scope"] = "full-loop"
    loop_dict["denoise"]["granularity"] = 10
    loop_dict["denoise"]["cudagraph"] = True
    loop = CompilePlan.from_dict(loop_dict, source="agentic-vla")
    assert not loop.validate(), loop.validate()

    fused_dict = loop.to_dict()
    fused_dict["vla_optimizations"] = ["action_head_euler_fusion"]
    fused = CompilePlan.from_dict(fused_dict, source="agentic-vla")
    assert not fused.validate(), fused.validate()


def test_agent_discovers_and_measures_action_head_euler_fusion():
    facts = {
        "action_head_euler_fusion_eligible": True,
        "flow_matching_steps": 10,
        "action_chunk_tokens": 50,
        "controller_horizon": 10,
        "action_hidden": 720,
        "action_head": {"hidden_width": 720, "action_dim": 32},
        "action_time_mlp": {"partial_eval_eligible": True},
        "profile": {"denoise_share_of_e2e": 0.4},
        "vision_gemm_available": False,
    }
    agent = VLAAgenticCompiler(facts, _baseline())
    candidate = agent.by_name["vla_action_head_euler_fusion"]
    assert candidate.plan.vla_optimizations == ["action_head_euler_fusion"]
    assert not candidate.plan.validate()

    def evaluator(plan):
        name = next(
            c.name for c in agent.candidates
            if c.plan.execution_fingerprint() == plan.execution_fingerprint()
        )
        passes = [
            {"name": opt, "legal": True}
            for opt in plan.vla_optimizations
        ]
        return {
            "p50": (
                20.0 if name == "baseline" else
                19.5 if name == "vla_action_gemm" else 18.8
            ),
            "p95": 22.0 if name == "baseline" else 20.0,
            "finite": True,
            "max_abs_diff": 1e-5,
            "compiler_report": {"vla_passes": passes},
        }

    result = agent.run(evaluator, budget=3)
    assert [row["candidate"] for row in result["evaluations"]] == [
        "baseline", "vla_action_gemm", "vla_action_head_euler_fusion"
    ]
    assert result["evaluations"][-1]["correct"] is True
    assert result["best_candidate"] == "vla_action_head_euler_fusion"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_triton_action_head_euler_kernel_matches_fp32_reference():
    torch.manual_seed(19)
    hidden = torch.randn(2, 50, 720, device="cuda", dtype=torch.float32)
    x_t = torch.randn(2, 50, 32, device="cuda", dtype=torch.float32)
    weight = torch.randn(32, 720, device="cuda", dtype=torch.float32)
    bias = torch.randn(32, device="cuda", dtype=torch.float32)
    dt = -0.1

    expected = action_head_euler_reference(hidden, x_t, weight, bias, dt)
    actual = fused_action_head_euler(
        hidden, x_t, weight, bias, dt, precision="ieee"
    )
    torch.cuda.synchronize()
    assert torch.isfinite(actual).all()
    assert (actual - expected).abs().max().item() < 1e-3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("with_bias", [False, True])
def test_action_euler_compiles_strided_action_suffix_without_copies(with_bias):
    torch.manual_seed(71)
    # Slice the last 50 action tokens from a larger expert output. The batch
    # stride still includes the prefix, and the channel stride is non-unit.
    hidden = torch.randn(2, 63, 1440, device="cuda")[:, -50:, ::2]
    x_t = torch.randn(2, 50, 64, device="cuda")[..., ::2]
    weight = torch.randn(720, 32, device="cuda").t()
    bias = torch.randn(64, device="cuda")[::2] if with_bias else None
    assert not hidden.is_contiguous() and not x_t.is_contiguous()
    assert not weight.is_contiguous()
    expected = action_head_euler_reference(hidden, x_t, weight, bias, -0.1)
    actual = fused_action_head_euler(hidden, x_t, weight, bias, -0.1, precision="ieee")
    torch.cuda.synchronize()
    assert actual.shape == x_t.shape
    assert torch.isfinite(actual).all()
    assert (actual - expected).abs().max().item() < 1e-3
