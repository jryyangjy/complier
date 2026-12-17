"""CPU tests for measured VLA action-expert GEMM winner selection."""
import json
import tempfile
from pathlib import Path
from ai_compiler.vla_kernel_patch import load_vla_gemm_winners


def test_loader_keeps_only_profitable_numeric_winners():
    with tempfile.TemporaryDirectory() as td:
        _test_loader_keeps_only_profitable_numeric_winners(Path(td))


def _test_loader_keeps_only_profitable_numeric_winners(tmp_path):
    path = tmp_path / "winners.json"
    payload = {
        "batch": 1,
        "shapes": {
            "expert_q_proj_960x720": {
                "cublas_ms": 0.004,
                "best": {"layout": "nk", "config": [16,32,64,4,3],
                         "speedup": 1.3, "ms": 0.003, "max_abs_diff": 0.0}},
            "expert_mlp_up_2048": {
                "cublas_ms": 0.004,
                "best": {"layout": "kn", "config": [32,64,64,8,3],
                         "speedup": 0.99, "ms": 0.0041, "max_abs_diff": 0.0}},
            "expert_mlp_down_720": {
                "cublas_ms": 0.004,
                "best": {"layout": "kn", "config": [32,64,64,8,3],
                         "speedup": 1.2, "ms": 0.0033, "max_abs_diff": 0.08}},
        },
    }
    path.write_text(json.dumps(payload))
    winners = load_vla_gemm_winners(1, path)
    assert list(winners) == [(960, 720)]
    assert winners[(960,720)]["config"] == (16,32,64,4,3)


def test_loader_rejects_batch_mismatch():
    with tempfile.TemporaryDirectory() as td:
        _test_loader_rejects_batch_mismatch(Path(td))


def _test_loader_rejects_batch_mismatch(tmp_path):
    path = tmp_path / "winners.json"
    path.write_text(json.dumps({"batch": 2, "shapes": {}}))
    try:
        load_vla_gemm_winners(1, path)
        raise AssertionError("expected batch mismatch")
    except ValueError as exc:
        assert "batch mismatch" in str(exc)


def test_vla_smallm_custom_op_fake_shape():
    import torch
    from ai_compiler.vla_kernel_patch import vla_smallm_linear
    x = torch.empty((1, 50, 720), device="meta", dtype=torch.bfloat16)
    w = torch.empty((2048, 720), device="meta", dtype=torch.bfloat16)
    y = vla_smallm_linear(x, w, None, None, 16, 32, 64, 4, 3, "nk", 50)
    assert tuple(y.shape) == (1, 50, 2048)


def test_fx_lowering_replaces_only_measured_linear_shape():
    import tempfile
    import torch
    from torch import nn
    from ai_compiler.vla_kernel_patch import apply_vla_gemm_fx

    class Root(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(960, 720))
            self.bias = nn.Parameter(torch.randn(960))

    root = Root()
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    w = graph.get_attr("weight")
    b = graph.get_attr("bias")
    y = graph.call_function(torch.ops.aten.linear.default, args=(x, w, b))
    graph.output(y)
    gm = torch.fx.GraphModule(root, graph)

    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "vla_action_gemm_v2_B1.json"
        path.write_text(json.dumps({
            "batch": 1,
            "shapes": {
                "expert_q_proj_960x720": {
                    "cublas_ms": 0.004,
                    "best": {"layout": "nk", "config": [16,32,64,4,3],
                             "speedup": 1.4, "ms": 0.0028,
                             "max_abs_diff": 0.0}
                }
            }
        }))
        report = {}
        n = apply_vla_gemm_fx(gm, 1, 50, report, results_path=path)
        assert n == 1
        assert report["vla_fx_gemm"]["n_patched"] == 1
        assert any("vla_smallm_linear" in str(node.target)
                   for node in gm.graph.nodes if node.op == "call_function")


def test_action_time_fused_custom_op_fake_shape():
    import torch
    from ai_compiler.vla_kernel_patch import vla_action_time_fused
    action = torch.empty((1, 50, 720), device="meta", dtype=torch.bfloat16)
    time = torch.empty((1, 50, 720), device="meta", dtype=torch.bfloat16)
    weight = torch.empty((720, 1440), device="meta", dtype=torch.bfloat16)
    bias = torch.empty((720,), device="meta", dtype=torch.bfloat16)
    out = vla_action_time_fused(action, time, weight, bias, 16, 64, 32, 4, 3)
    assert tuple(out.shape) == (1, 50, 720)


def test_action_time_fx_fusion_replaces_cat_linear_silu():
    import torch
    from torch import nn
    from ai_compiler.vla_kernel_patch import apply_action_time_fused_fx

    class Root(nn.Module):
        def __init__(self):
            super().__init__()
            self.time_weight = nn.Parameter(torch.randn(720, 1440, dtype=torch.bfloat16))
            self.time_bias = nn.Parameter(torch.randn(720, dtype=torch.bfloat16))

    root = Root()
    graph = torch.fx.Graph()
    action = graph.placeholder("action_emb")
    action.meta["val"] = torch.empty((1, 50, 720), device="meta", dtype=torch.bfloat16)
    time = graph.placeholder("time_emb_expanded")
    time.meta["val"] = torch.empty((1, 1, 720), device="meta", dtype=torch.bfloat16).expand(1, 50, 720)
    weight = graph.get_attr("time_weight")
    bias = graph.get_attr("time_bias")
    cat = graph.call_function(torch.ops.aten.cat.default, args=([action, time], -1))
    linear = graph.call_function(torch.ops.aten.linear.default, args=(cat, weight, bias))
    silu = graph.call_function(torch.ops.aten.silu.default, args=(linear,))
    graph.output(silu)
    gm = torch.fx.GraphModule(root, graph)
    report = {}
    n = apply_action_time_fused_fx(gm, report)
    assert n == 1
    assert report["vla_action_time_fused"]["n_patched"] == 1
    assert any("vla_action_time_fused" in str(node.target)
               for node in gm.graph.nodes if node.op == "call_function")
    assert not any(node.name in {"cat", "linear", "silu"}
                   for node in gm.graph.nodes)


def test_action_time_fused_custom_op_matches_reference_cuda():
    import torch
    from torch import nn
    from ai_compiler.vla_kernel_patch import vla_action_time_fused
    if not torch.cuda.is_available():
        return
    torch.manual_seed(41)
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        action = torch.randn(2, 50, 720, device="cuda", dtype=dtype)
        time = torch.randn(2, 1, 720, device="cuda", dtype=dtype).expand(2, 50, 720)
        linear = nn.Linear(1440, 720, device="cuda", dtype=dtype)
        expected = torch.nn.functional.silu(
            linear(torch.cat([action, time], dim=-1)))
        actual = vla_action_time_fused(
            action, time, linear.weight, linear.bias, 16, 64, 32, 4, 3)
        torch.cuda.synchronize()
        diff = (actual.float() - expected.float()).abs()
        assert torch.isfinite(actual).all()
        assert diff.max().item() < 0.08
        assert diff.mean().item() < 0.006
        if dtype is torch.float32:
            assert diff.max().item() < 0.003


def test_action_time_fused_requires_broadcast_shared_time():
    import torch
    from torch import nn
    from ai_compiler.vla_kernel_patch import vla_action_time_fused
    # A contiguous per-token time tensor is not a shared timestep. The custom
    # op must fall back to the exact reference instead of silently using row 0.
    action = torch.randn(1, 4, 8, dtype=torch.bfloat16)
    time = torch.randn(1, 4, 8, dtype=torch.bfloat16)
    linear = nn.Linear(16, 8, dtype=torch.bfloat16)
    expected = torch.nn.functional.silu(linear(torch.cat([action, time], -1)))
    actual = vla_action_time_fused(action, time, linear.weight, linear.bias,
                                   16, 8, 8, 4, 3)
    assert torch.equal(actual, expected)


def test_shared_timestep_stride_detector():
    import torch
    from ai_compiler.vla_kernel_patch import _has_shared_time_stride
    base = torch.empty((2, 1, 8), device="meta")
    expanded = base.expand(2, 50, 8)
    materialized = torch.empty((2, 50, 8), device="meta")
    assert _has_shared_time_stride(expanded)
    assert not _has_shared_time_stride(materialized)


def test_action_time_fx_fusion_rejects_unproven_materialized_time():
    import torch
    from torch import nn
    from ai_compiler.vla_kernel_patch import apply_action_time_fused_fx

    class Root(nn.Module):
        def __init__(self):
            super().__init__()
            self.time_weight = nn.Parameter(torch.randn(8, 16))
            self.time_bias = nn.Parameter(torch.randn(8))

    root = Root()
    graph = torch.fx.Graph()
    action = graph.placeholder("action_emb")
    time = graph.placeholder("time_emb_expanded")
    time.meta["val"] = torch.empty((1, 4, 8), device="meta")
    weight = graph.get_attr("time_weight")
    bias = graph.get_attr("time_bias")
    cat = graph.call_function(torch.ops.aten.cat.default, args=([action, time], -1))
    linear = graph.call_function(torch.ops.aten.linear.default, args=(cat, weight, bias))
    silu = graph.call_function(torch.ops.aten.silu.default, args=(linear,))
    graph.output(silu)
    gm = torch.fx.GraphModule(root, graph)
    report = {}
    assert apply_action_time_fused_fx(gm, report) == 0
    assert report["vla_action_time_fused"]["n_patched"] == 0


def test_action_time_tuner_loads_batch_specific_measured_winner():
    import json, tempfile
    from pathlib import Path
    from ai_compiler.vla_kernel_patch import load_action_time_fused_config
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "tune.json"
        p.write_text(json.dumps({
            "batch": 2,
            "dtype": "torch.float32",
            "best": {"config": [32,32,64,8,3],
                     "speedup_vs_cat_linear_silu": 2.1,
                     "max_abs_diff": 0.0125, "mean_abs_diff": 0.0014}
        }))
        cfg, evidence = load_action_time_fused_config(
            2, results_path=p, dtype="torch.float32")
        assert cfg == (32,32,64,8,3)
        assert evidence["used"] is True
        assert evidence["dtype"] == "torch.float32"
        _, mismatch = load_action_time_fused_config(
            2, results_path=p, dtype="torch.bfloat16")
        assert mismatch["used"] is False
        assert mismatch["reason"] == "tuning dtype mismatch"
        try:
            load_action_time_fused_config(1, results_path=p)
            raise AssertionError("batch-mismatched tuning artifacts must be rejected")
        except ValueError as exc:
            assert "batch mismatch" in str(exc)


def test_action_time_fx_fusion_accepts_fp32_when_time_is_shared():
    import torch
    from torch import nn
    from ai_compiler.vla_kernel_patch import apply_action_time_fused_fx

    class Root(nn.Module):
        def __init__(self):
            super().__init__()
            self.time_weight = nn.Parameter(torch.randn(8, 16))
            self.time_bias = nn.Parameter(torch.randn(8))

    root = Root()
    graph = torch.fx.Graph()
    action = graph.placeholder("action_emb")
    action.meta["val"] = torch.empty((1, 4, 8), device="meta", dtype=torch.float32)
    time = graph.placeholder("time_emb_expanded")
    time.meta["val"] = torch.empty((1, 1, 8), device="meta", dtype=torch.float32).expand(1, 4, 8)
    weight = graph.get_attr("time_weight")
    bias = graph.get_attr("time_bias")
    cat = graph.call_function(torch.ops.aten.cat.default, args=([action, time], -1))
    linear = graph.call_function(torch.ops.aten.linear.default, args=(cat, weight, bias))
    silu = graph.call_function(torch.ops.aten.silu.default, args=(linear,))
    graph.output(silu)
    gm = torch.fx.GraphModule(root, graph)
    report = {}
    assert apply_action_time_fused_fx(gm, report) == 1
    assert report["vla_action_time_fused"]["n_patched"] == 1
    patched = report["vla_action_time_fused"]["patched"][0]
    assert patched["action_dtype"] == "torch.float32"
    assert patched["weight_dtype"] == "torch.float32"


def test_action_time_fx_fusion_rejects_batch_mismatch():
    import torch
    from torch import nn
    from ai_compiler.vla_kernel_patch import apply_action_time_fused_fx

    class Root(nn.Module):
        def __init__(self):
            super().__init__()
            self.time_weight = nn.Parameter(torch.randn(8, 16, dtype=torch.bfloat16))
            self.time_bias = nn.Parameter(torch.randn(8, dtype=torch.bfloat16))

    root = Root()
    graph = torch.fx.Graph()
    action = graph.placeholder("action_emb")
    action.meta["val"] = torch.empty((1, 4, 8), device="meta", dtype=torch.bfloat16)
    time = graph.placeholder("time_emb_expanded")
    time.meta["val"] = torch.empty((1, 1, 8), device="meta", dtype=torch.bfloat16).expand(1, 4, 8)
    weight = graph.get_attr("time_weight")
    bias = graph.get_attr("time_bias")
    cat = graph.call_function(torch.ops.aten.cat.default, args=([action, time], -1))
    linear = graph.call_function(torch.ops.aten.linear.default, args=(cat, weight, bias))
    silu = graph.call_function(torch.ops.aten.silu.default, args=(linear,))
    graph.output(silu)
    gm = torch.fx.GraphModule(root, graph)
    report = {}
    assert apply_action_time_fused_fx(gm, report, batch_size=2) == 0
    assert report["vla_action_time_fused"]["n_patched"] == 0
    assert "batch/hidden" in report["vla_action_time_fused_skipped"][0]["reason"]


def test_action_time_fx_fusion_rejects_mixed_activation_and_weight_dtypes():
    import torch
    from torch import nn
    from ai_compiler.vla_kernel_patch import apply_action_time_fused_fx

    class Root(nn.Module):
        def __init__(self):
            super().__init__()
            self.time_weight = nn.Parameter(torch.randn(8, 16, dtype=torch.bfloat16))
            self.time_bias = nn.Parameter(torch.randn(8, dtype=torch.bfloat16))

    root = Root()
    graph = torch.fx.Graph()
    action = graph.placeholder("action_emb")
    action.meta["val"] = torch.empty((1, 4, 8), device="meta", dtype=torch.float32)
    time = graph.placeholder("time_emb_expanded")
    time.meta["val"] = torch.empty((1, 1, 8), device="meta", dtype=torch.float32).expand(1, 4, 8)
    weight = graph.get_attr("time_weight")
    bias = graph.get_attr("time_bias")
    cat = graph.call_function(torch.ops.aten.cat.default, args=([action, time], -1))
    linear = graph.call_function(torch.ops.aten.linear.default, args=(cat, weight, bias))
    silu = graph.call_function(torch.ops.aten.silu.default, args=(linear,))
    graph.output(silu)
    gm = torch.fx.GraphModule(root, graph)
    report = {}
    assert apply_action_time_fused_fx(gm, report) == 0
    assert report["vla_action_time_fused"]["n_patched"] == 0
    assert "dtypes do not match" in report["vla_action_time_fused_skipped"][0]["reason"]
