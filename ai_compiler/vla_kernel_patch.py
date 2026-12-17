"""FX-level VLA small-M BF16 GEMM lowering.

The rewrite runs AFTER torch.export and after shared-input linear fusion. This
keeps the original model modules exportable and preserves the compiler's QKV /
gate-up fusion opportunities. The custom op is opaque to Dynamo/Inductor and
launches an exact BF16-input, FP32-accumulation Triton GEMM at runtime.
"""
from __future__ import annotations
import json
from pathlib import Path
from typing import Optional
import torch
import torch.nn.functional as F
import triton
from .triton_kernels import gemm_kn, gemm_nk

ROOT = Path(__file__).resolve().parents[1]
RESULT_TEMPLATE = "vla_action_gemm_v2_B{batch}.json"
ACTION_TIME_RESULT_TEMPLATE = "vla_action_time_tune_B{batch}.json"
SHAPE_TO_NK = {
    "expert_q_proj_960x720": (960, 720),
    "expert_o_proj_720x960": (720, 960),
    "expert_kv_320x720": (320, 720),
    "expert_kv_320x320": (320, 320),
    "expert_mlp_up_2048x720": (2048, 720),
    "expert_mlp_down_720x2048": (720, 2048),
    "expert_mlp_gateup_4096x720": (4096, 720),
    "expert_qkv_1600x720": (1600, 720),
    "expert_kv_pair_640x320": (640, 320),
    "expert_time_out_720x720": (720, 720),
    "expert_time_in_720x1440": (720, 1440),
    "expert_action_in_720x32": (720, 32),
    "expert_action_out_32x720": (32, 720),
}


@torch.library.custom_op("flowspec::vla_smallm_linear", mutates_args=())
def vla_smallm_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_t: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    block_m: int,
    block_n: int,
    block_k: int,
    num_warps: int,
    num_stages: int,
    layout: str,
    expected_m: int,
) -> torch.Tensor:
    """Opaque custom op: dispatch tuned Triton GEMM only for the action-token M."""
    if (x.dtype is not torch.bfloat16 or not x.is_contiguous()
            or x.shape[-1] != weight.shape[1]):
        return F.linear(x, weight, bias)
    K = int(weight.shape[1])
    N = int(weight.shape[0])
    x2 = x.reshape(-1, K)
    M = int(x2.shape[0])
    if M != int(expected_m):
        return F.linear(x, weight, bias)
    if layout == "kn":
        if weight_t is None:
            return F.linear(x, weight, bias)
        B = weight_t
        kernel = gemm_kn
    else:
        B = weight
        kernel = gemm_nk
    out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    grid = (triton.cdiv(M, int(block_m)), triton.cdiv(N, int(block_n)))
    kernel[grid](
        x2, B, out, bias if bias is not None else x2,
        M, N, K,
        x2.stride(0), x2.stride(1), B.stride(0), B.stride(1),
        out.stride(0), out.stride(1),
        HAS_BIAS=bias is not None,
        BLOCK_M=int(block_m), BLOCK_N=int(block_n), BLOCK_K=int(block_k),
        num_warps=int(num_warps), num_stages=int(num_stages),
    )
    return out.reshape(*x.shape[:-1], N)


@vla_smallm_linear.register_fake
def _vla_smallm_linear_fake(
    x, weight, weight_t, bias, block_m, block_n, block_k,
    num_warps, num_stages, layout, expected_m,
):
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


def _has_shared_time_stride(time_emb_expanded):
    """True only when every action token aliases the same timestep row."""
    return (time_emb_expanded.ndim == 3
            and time_emb_expanded.stride(1) == 0)


@torch.library.custom_op("flowspec::vla_action_time_fused", mutates_args=())
def vla_action_time_fused(
    action_emb: torch.Tensor,
    time_emb_expanded: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    block_m: int,
    block_n: int,
    block_k: int,
    num_warps: int,
    num_stages: int,
) -> torch.Tensor:
    """Fuse the shared-timestep action MLP projection and SiLU."""
    supported_dtypes = (torch.float16, torch.bfloat16, torch.float32)
    if (action_emb.dtype not in supported_dtypes
            or time_emb_expanded.dtype is not action_emb.dtype
            or weight.dtype is not action_emb.dtype
            or (bias is not None and bias.dtype is not action_emb.dtype)
            or not action_emb.is_cuda
            or action_emb.ndim != 3
            or time_emb_expanded.ndim != 3
            or tuple(action_emb.shape) != tuple(time_emb_expanded.shape)
            # This rewrite is legal only for a true broadcasted shared timestep.
            # If a caller materializes distinct per-token times, preserve stock semantics.
            or not _has_shared_time_stride(time_emb_expanded)
            or tuple(weight.shape) != (action_emb.shape[-1], 2 * action_emb.shape[-1])):
        return F.silu(F.linear(
            torch.cat([action_emb, time_emb_expanded], dim=-1), weight, bias))
    from .vla_triton import action_time_fused_from_weights
    shared_time = time_emb_expanded[:, 0, :].contiguous()
    return action_time_fused_from_weights(
        action_emb, shared_time, weight, bias,
        block_m=int(block_m), block_n=int(block_n), block_k=int(block_k),
        num_warps=int(num_warps), num_stages=int(num_stages),
    )


@vla_action_time_fused.register_fake
def _vla_action_time_fused_fake(
    action_emb, time_emb_expanded, weight, bias,
    block_m, block_n, block_k, num_warps, num_stages,
):
    return action_emb.new_empty(action_emb.shape)


def _fx_value(node):
    meta = getattr(node, "meta", {}) or {}
    value = meta.get("val")
    if value is None:
        value = meta.get("example_value")
    return value


def _fx_value_stride(node):
    value = _fx_value(node)
    if value is None or not hasattr(value, "stride"):
        return None
    try:
        return tuple(int(x) for x in value.stride())
    except Exception:
        return None


def load_action_time_fused_config(batch_size, results_path=None, dtype=None,
                                  min_speedup=1.05, max_abs_diff=0.03,
                                  max_mean_abs_diff=0.003):
    """Load a same-batch, numerically gated action-time kernel winner."""
    path = (Path(results_path) if results_path else
            ROOT / "results" / ACTION_TIME_RESULT_TEMPLATE.format(batch=int(batch_size)))
    if not path.exists():
        return (16, 64, 32, 4, 3), {"used": False, "reason": "missing tuning artifact",
                                  "artifact": str(path)}
    data = json.loads(path.read_text())
    if int(data.get("batch", -1)) != int(batch_size):
        raise ValueError(f"action-time tuning batch mismatch: {data.get('batch')} != {batch_size}")
    artifact_dtype = data.get("dtype")
    if dtype is not None and artifact_dtype != str(dtype):
        return (16, 64, 32, 4, 3), {
            "used": False, "reason": "tuning dtype mismatch",
            "artifact": str(path), "artifact_dtype": artifact_dtype,
            "required_dtype": str(dtype)}
    best = data.get("best") or {}
    speedup = float(best.get("speedup_vs_cat_linear_silu", 0.0))
    maxdiff = float(best.get("max_abs_diff", float("inf")))
    meandiff = float(best.get("mean_abs_diff", float("inf")))
    if (not best.get("config") or speedup < float(min_speedup)
            or maxdiff > float(max_abs_diff)
            or meandiff > float(max_mean_abs_diff)):
        return (16, 64, 32, 4, 3), {
            "used": False, "reason": "no profitable numeric winner",
            "artifact": str(path), "best_speedup": speedup,
            "best_max_abs_diff": maxdiff, "best_mean_abs_diff": meandiff}
    return tuple(int(x) for x in best["config"]), {
        "used": True, "artifact": str(path), "dtype": artifact_dtype,
        "speedup": speedup, "max_abs_diff": maxdiff,
        "mean_abs_diff": meandiff}


def apply_action_time_fused_fx(gm, report=None, config=None, batch_size=None,
                               results_path=None):
    """Replace cat -> action_time_mlp_in -> SiLU with one opaque Triton op."""
    report = report if report is not None else {}
    tuning = None
    tuning_required = config is None and batch_size is not None
    tuning_loaded = False
    if config is None:
        config = (16, 64, 32, 4, 3)
    bm, bn, bk, nw, ns = (int(x) for x in config)
    fused = []
    for silu_node in list(gm.graph.nodes):
        if (silu_node.op != "call_function"
                or "silu" not in str(silu_node.target).lower()
                or not silu_node.args):
            continue
        linear_node = silu_node.args[0]
        if (getattr(linear_node, "op", None) != "call_function"
                or linear_node.target != torch.ops.aten.linear.default
                or len(linear_node.args) < 2):
            continue
        cat_node = linear_node.args[0]
        if (getattr(cat_node, "op", None) != "call_function"
                or "cat" not in str(cat_node.target).lower()
                or not cat_node.args):
            continue
        parts = cat_node.args[0]
        if not isinstance(parts, (tuple, list)) or len(parts) != 2:
            continue
        action_node, time_node = parts
        action_value = _fx_value(action_node)
        time_value = _fx_value(time_node)
        shared_time_stride = _fx_value_stride(time_node)
        # Require export metadata to prove both VLA semantic invariants:
        # (1) the timestep is broadcast across the action chunk, and
        # (2) action/time/weights share a supported dtype with a matching tune.
        # Otherwise this rewrite could silently dispatch its exact eager
        # fallback and the agent could mistake a no-op for a kernel win.
        if (shared_time_stride is None or len(shared_time_stride) != 3
                or shared_time_stride[1] != 0):
            continue
        action_shape = tuple(action_value.shape) if action_value is not None else None
        time_shape = tuple(time_value.shape) if time_value is not None else None
        if (action_value is None or time_value is None
                or len(action_shape or ()) != 3 or action_shape != time_shape):
            report.setdefault("vla_action_time_fused_skipped", []).append({
                "action_node": action_node.name,
                "time_node": time_node.name,
                "reason": "exported action/time shape is not a matching [B,C,H] pair",
                "action_shape": list(action_shape) if action_shape is not None else None,
                "time_shape": list(time_shape) if time_shape is not None else None,
            })
            continue
        supported_dtypes = (torch.float16, torch.bfloat16, torch.float32)
        action_dtype = getattr(action_value, "dtype", None)
        time_dtype = getattr(time_value, "dtype", None)
        if action_dtype not in supported_dtypes or time_dtype is not action_dtype:
            report.setdefault("vla_action_time_fused_skipped", []).append({
                "action_node": action_node.name,
                "time_node": time_node.name,
                "reason": "exported action/time activation dtype is unsupported or mismatched",
                "action_dtype": str(action_dtype),
                "time_dtype": str(time_dtype),
            })
            continue
        weight_node = linear_node.args[1]
        if getattr(weight_node, "op", None) != "get_attr":
            continue
        try:
            weight = _resolve_attr(gm, weight_node.target)
        except Exception:
            continue
        if not isinstance(weight, torch.Tensor) or weight.ndim != 2:
            continue
        hidden = int(weight.shape[0])
        if tuple(weight.shape) != (hidden, 2 * hidden):
            continue
        expected_batch = int(batch_size) if batch_size is not None else None
        if (action_shape[-1] != hidden
                or (expected_batch is not None and action_shape[0] != expected_batch)):
            report.setdefault("vla_action_time_fused_skipped", []).append({
                "action_node": action_node.name,
                "time_node": time_node.name,
                "reason": "exported batch/hidden dimensions do not match the tuned kernel contract",
                "action_shape": list(action_shape),
                "expected_batch": expected_batch,
                "expected_hidden": hidden,
            })
            continue
        bias_node = linear_node.args[2] if len(linear_node.args) > 2 else None
        bias = None
        if bias_node is not None:
            if getattr(bias_node, "op", None) != "get_attr":
                continue
            try:
                bias = _resolve_attr(gm, bias_node.target)
            except Exception:
                continue
        if (bias is not None and tuple(bias.shape) != (hidden,)):
            report.setdefault("vla_action_time_fused_skipped", []).append({
                "action_node": action_node.name,
                "time_node": time_node.name,
                "reason": "exported action-time bias shape does not match hidden width",
                "bias_shape": list(bias.shape),
                "expected_hidden": hidden,
            })
            continue
        if (weight.dtype is not action_dtype
                or (bias is not None and bias.dtype is not action_dtype)):
            report.setdefault("vla_action_time_fused_skipped", []).append({
                "action_node": action_node.name,
                "time_node": time_node.name,
                "reason": "exported action-time activation/weight/bias dtypes do not match",
                "action_dtype": str(action_dtype),
                "weight_dtype": str(weight.dtype),
                "bias_dtype": str(bias.dtype if bias is not None else None),
            })
            continue
        if tuning_required and not tuning_loaded:
            config, tuning = load_action_time_fused_config(
                batch_size, results_path=results_path, dtype=str(action_dtype))
            tuning_loaded = True
            bm, bn, bk, nw, ns = (int(x) for x in config)
        if tuning is not None and not tuning.get("used"):
            report.setdefault("vla_action_time_fused_skipped", []).append({
                "action_node": action_node.name,
                "time_node": time_node.name,
                "reason": tuning.get("reason", "no validated tuning config"),
                "tuning": tuning,
            })
            continue
        with gm.graph.inserting_before(silu_node):
            replacement = gm.graph.call_function(
                torch.ops.flowspec.vla_action_time_fused.default,
                args=(action_node, time_node, weight_node, bias_node,
                      bm, bn, bk, nw, ns),
            )
        silu_node.replace_all_uses_with(replacement)
        gm.graph.erase_node(silu_node)
        if not linear_node.users:
            gm.graph.erase_node(linear_node)
        if not cat_node.users:
            gm.graph.erase_node(cat_node)
        fused.append({
            "linear_node": linear_node.name,
            "cat_node": cat_node.name,
            "silu_node": silu_node.name,
            "hidden": hidden,
            "action_input": action_node.name,
            "shared_time_input": time_node.name,
            "shared_time_stride": (list(shared_time_stride)
                                   if shared_time_stride is not None else None),
            "shared_time_proven_by_export": bool(
                shared_time_stride is not None and len(shared_time_stride) == 3
                and shared_time_stride[1] == 0),
            "dtype_proven_by_export": True,
            "shape_proven_by_export": bool(
                action_shape == time_shape
                and action_shape[-1] == hidden
                and (expected_batch is None or action_shape[0] == expected_batch)
                and (bias is None or tuple(bias.shape) == (hidden,))),
            "action_shape": list(action_shape),
            "time_shape": list(time_shape),
            "expected_batch": expected_batch,
            "action_dtype": str(action_value.dtype),
            "time_dtype": str(time_value.dtype),
            "weight_dtype": str(weight.dtype),
            "bias_dtype": str(bias.dtype if bias is not None else None),
            "tile": [bm, bn, bk, nw, ns],
            "time_projection_flop_reduction": 0.49,
            "semantics": f"shared {action_dtype} timestep projected once per CTA tile; FP32 accumulation; {action_dtype} output",
        })
    gm.graph.eliminate_dead_code()
    gm.graph.lint()
    gm.recompile()
    report["vla_action_time_fused"] = {
        "n_patched": len(fused), "patched": fused,
        "skipped": report.get("vla_action_time_fused_skipped", []),
        "config": [bm, bn, bk, nw, ns],
        "batch_size": int(batch_size) if batch_size is not None else None,
        "tuning": tuning,
        "shared_time_contract": "export stride(1)==0, matching [B,C,H], supported equal dtypes, and tuned batch/dtype required; runtime rechecks shape/stride/dtype",
        "fallback": "stock F.linear + SiLU if input shape/dtype/shared-time contract is unsupported",
    }
    report.setdefault("vla_passes", []).append({
        "name": "action_time_fused_triton",
        "legal": bool(fused),
        "target": "FX cat -> action_time_mlp_in -> SiLU",
        "kernels_replaced": 3 if fused else 0,
        "kernel_count": 1 if fused else 0,
        "rollback": "temporary exported FX graph discarded by execute_plan",
    })
    return len(fused)


def load_vla_gemm_winners(batch_size, results_path=None, min_speedup=1.05):
    path = (Path(results_path) if results_path else
            ROOT / "results" / RESULT_TEMPLATE.format(batch=int(batch_size)))
    if not path.exists():
        raise FileNotFoundError(f"missing measured VLA GEMM artifact: {path}")
    data = json.loads(path.read_text())
    if int(data.get("batch", -1)) != int(batch_size):
        raise ValueError(f"VLA GEMM artifact batch mismatch: {data.get('batch')} != {batch_size}")
    winners = {}
    for name, row in data.get("shapes", {}).items():
        best = row.get("best")
        key = SHAPE_TO_NK.get(name)
        if not best or key is None:
            continue
        speedup = float(best.get("speedup", 0.0))
        diff = float(best.get("max_abs_diff", float("inf")))
        if speedup < float(min_speedup) or diff > 0.03:
            continue
        winners[key] = {
            "name": name, "layout": best["layout"],
            "config": tuple(int(x) for x in best["config"]),
            "speedup": speedup, "max_abs_diff": diff,
            "kernel_ms": float(best["ms"]),
            "cublas_ms": float(row["cublas_ms"]),
        }
    return winners


def _resolve_attr(gm, target):
    obj = gm
    for part in str(target).split("."):
        obj = getattr(obj, part)
    return obj


def apply_vla_gemm_fx(gm, batch_size, chunk_size, report=None,
                      results_path=None, min_speedup=1.05):
    """Replace profitable action-expert aten.linear nodes after graph fusion."""
    report = report if report is not None else {}
    winners = load_vla_gemm_winners(batch_size, results_path, min_speedup)
    expected_m = int(batch_size) * int(chunk_size)
    patched, skipped = [], []
    counter = 0
    for node in list(gm.graph.nodes):
        if node.op != "call_function" or node.target != torch.ops.aten.linear.default:
            continue
        if len(node.args) < 2:
            continue
        x_node, weight_node = node.args[:2]
        bias_node = node.args[2] if len(node.args) > 2 else None
        if getattr(weight_node, "op", None) != "get_attr":
            continue
        try:
            weight = _resolve_attr(gm, weight_node.target)
        except Exception:
            continue
        if not isinstance(weight, torch.Tensor) or weight.ndim != 2:
            continue
        key = (int(weight.shape[0]), int(weight.shape[1]))
        win = winners.get(key)
        if win is None:
            continue
        layout = win["layout"]
        bm, bn, bk, nw, ns = win["config"]
        weight_t_node = None
        if layout == "kn":
            name = f"_flowspec_vla_wt_{counter}"
            gm.register_buffer(name, weight.detach().t().contiguous(), persistent=False)
            with gm.graph.inserting_before(node):
                weight_t_node = gm.graph.get_attr(name)
        with gm.graph.inserting_before(node):
            replacement = gm.graph.call_function(
                torch.ops.flowspec.vla_smallm_linear.default,
                args=(x_node, weight_node, weight_t_node, bias_node,
                      bm, bn, bk, nw, ns, layout, expected_m),
            )
        node.replace_all_uses_with(replacement)
        gm.graph.erase_node(node)
        patched.append({
            "fx_node": str(node.name), "shape_NK": [key[0], key[1]],
            "layout": layout, "tile": [bm, bn, bk, nw, ns],
            "microbench_speedup": win["speedup"],
            "max_abs_diff": win["max_abs_diff"],
            "expected_action_M": expected_m,
            "fallback": "stock F.linear for non-action M or unsupported layout",
        })
        counter += 1
    gm.graph.eliminate_dead_code()
    gm.graph.lint()
    gm.recompile()
    report["vla_fx_gemm"] = {
        "batch": int(batch_size), "chunk_size": int(chunk_size),
        "expected_action_M": expected_m, "patched": patched,
        "skipped": skipped, "n_patched": len(patched),
        "winners": {str(k): {kk: vv for kk, vv in v.items()}
                    for k, v in winners.items()},
        "min_speedup": float(min_speedup),
        "semantics": "BF16 input/output, FP32 accumulation; no quantization or parameter update",
        "placement": "after torch.export and fuse_shared_input_linears",
    }
    return len(patched)




ACTION_TIME_RESULT_TEMPLATE = "vla_action_time_tune_B{batch}.json"
VISION_RESULT_TEMPLATE = "vla_vision_gemm_B{batch}.json"
VISION_SHAPE_TO_NK = {
    "vision_attn_768x768": (768, 768),
    "vision_mlp_up_3072x768": (3072, 768),
    "vision_mlp_down_768x3072": (768, 3072),
}


def load_vla_vision_winners(batch_size, results_path=None, min_speedup=1.05):
    path = (Path(results_path) if results_path else
            ROOT / "results" / VISION_RESULT_TEMPLATE.format(batch=int(batch_size)))
    if not path.exists():
        raise FileNotFoundError(f"missing measured VLA vision GEMM artifact: {path}")
    data = json.loads(path.read_text())
    if int(data.get("batch", -1)) != int(batch_size):
        raise ValueError(f"VLA vision GEMM artifact batch mismatch: {data.get('batch')} != {batch_size}")
    winners = {}
    for name, row in data.get("shapes", {}).items():
        best = row.get("best")
        key = VISION_SHAPE_TO_NK.get(name)
        if not best or key is None:
            continue
        speedup = float(best.get("speedup", 0.0))
        diff = float(best.get("max_abs_diff", float("inf")))
        if speedup < float(min_speedup) or diff > 0.03:
            continue
        winners[key] = {
            "name": name, "layout": best["layout"],
            "config": tuple(int(x) for x in best["config"]),
            "speedup": speedup, "max_abs_diff": diff,
            "kernel_ms": float(best["ms"]),
            "cublas_ms": float(row["cublas_ms"]),
        }
    return winners


def patch_vla_vision_linears(model, batch_size, report=None,
                             results_path=None, min_speedup=1.05):
    """Patch SigLIP vision linears before torch.compile; preserve rollback."""
    import torch.nn as nn
    import torch.nn.functional as F
    import triton
    from .triton_kernels import gemm_kn, gemm_nk

    report = report if report is not None else {}
    winners = load_vla_vision_winners(batch_size, results_path, min_speedup)
    ve = getattr(model, "vlm_with_expert", None)
    if ve is None:
        raise RuntimeError("SmolVLA VLM-with-expert module not found")
    vision = ve.get_vlm_model().vision_model
    vcfg = vision.config
    patch = int(getattr(vcfg, "patch_size", 16))
    image_features = getattr(model.config, "image_features", {}) or {}
    camera_shapes = [tuple(v.shape) for v in image_features.values()]
    if camera_shapes:
        cams = len(camera_shapes)
        h, w = int(camera_shapes[0][-2]), int(camera_shapes[0][-1])
        expected_m = int(batch_size) * cams * (h // patch) * (w // patch)
    else:
        expected_m = int(batch_size) * 3 * 16 * 16

    patched, restores = [], []
    for name, mod in vision.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        key = (int(mod.out_features), int(mod.in_features))
        win = winners.get(key)
        if win is None:
            continue
        layout = win["layout"]
        bm, bn, bk, nw, ns = win["config"]
        N, K = key
        Wnk = mod.weight.detach()
        Wkn = Wnk.t().contiguous() if layout == "kn" else None
        bias = mod.bias.detach() if mod.bias is not None else None
        kernel = gemm_kn if layout == "kn" else gemm_nk

        def optimized_forward(x, _mod=mod, _Wnk=Wnk, _Wkn=Wkn,
                              _bias=bias, _layout=layout, _kernel=kernel,
                              _N=N, _K=K, _bm=bm, _bn=bn, _bk=bk,
                              _nw=nw, _ns=ns, _expected=expected_m):
            if (x.dtype is not torch.bfloat16 or not x.is_contiguous()
                    or x.shape[-1] != _K):
                return F.linear(x, _mod.weight, _mod.bias)
            x2 = x.reshape(-1, _K)
            M = int(x2.shape[0])
            if M != _expected:
                return F.linear(x, _mod.weight, _mod.bias)
            B = _Wkn if _layout == "kn" else _Wnk
            out = torch.empty((M, _N), dtype=torch.bfloat16, device=x.device)
            grid = (triton.cdiv(M, _bm), triton.cdiv(_N, _bn))
            _kernel[grid](
                x2, B, out, _bias if _bias is not None else x2,
                M, _N, _K,
                x2.stride(0), x2.stride(1), B.stride(0), B.stride(1),
                out.stride(0), out.stride(1),
                HAS_BIAS=_bias is not None,
                BLOCK_M=_bm, BLOCK_N=_bn, BLOCK_K=_bk,
                num_warps=_nw, num_stages=_ns,
            )
            return out.reshape(*x.shape[:-1], _N)

        restores.append((mod, mod.forward))
        mod.forward = optimized_forward
        patched.append({
            "module": name, "shape_NK": [N, K], "layout": layout,
            "tile": [bm, bn, bk, nw, ns],
            "microbench_speedup": win["speedup"],
            "max_abs_diff": win["max_abs_diff"],
            "expected_vision_M": expected_m,
        })

    def restore():
        for mod, original in restores:
            mod.forward = original

    report["vla_vision_gemm"] = {
        "batch": int(batch_size), "expected_vision_M": expected_m,
        "camera_shapes_chw": [list(x) for x in camera_shapes],
        "patched": patched, "n_patched": len(patched),
        "artifact": str(results_path or
                        ROOT / "results" / VISION_RESULT_TEMPLATE.format(batch=int(batch_size))),
        "semantics": "BF16 input/output, FP32 accumulation; no quantization or parameter update",
    }
    return len(patched), restore
__all__ = ["load_vla_gemm_winners", "apply_vla_gemm_fx", "vla_smallm_linear",
           "patch_vla_vision_linears", "load_vla_vision_winners",
           "vla_action_time_fused", "apply_action_time_fused_fx",
           "load_action_time_fused_config", "SHAPE_TO_NK", "VISION_SHAPE_TO_NK"]
