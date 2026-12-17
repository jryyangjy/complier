"""FlowSpec Phase V P1/P2: the kernel-tier lever — patch hot vision-tower Linears with
the P1.3-tuned Triton GEMM (adapter only; no model computation change).

P1.3 measured verdicts (results/p1_triton_gemm.json, 1356 configs, bf16, RTX 5090):
  vision_mlp_up   1.21x plain / 1.15x vs addmm  -> Triton WINS   (patch in selective mode)
  vision_mlp_down 1.00x vs addmm                -> parity
  vision_attn_proj 0.53x vs addmm               -> Triton loses  (never patched)
  vlm_prefill_proj 0.65x                        -> loses (compiled region; not touched)

This module is the deterministic compiler's kernel-tier executor:
  * load_winning_configs()  — read the tuned per-shape configs from the P1.3 results
  * patch_vision_linears()  — adapter-patch matched nn.Linear modules (weights
    pre-transposed to (K,N) once; fused bias epilogue; dtype/layout guards fall back
    to F.linear) and return a restore function (cleanup contract, like the cache/chunk
    installs). Modes: "selective" (only shapes where Triton beats addmm) / "all".

Pure adapter: F.linear semantics are preserved; the only change is WHICH kernel
computes the same GEMM. Numerics: bf16 reassociation-level diffs (measured in P1.4).
"""
from __future__ import annotations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
P13_RESULTS = ROOT / "results" / "p1_triton_gemm.json"
VISION_SHAPES_NK = ((768, 768), (3072, 768), (768, 3072))   # (out,in) = (N,K)
KERNEL_TIERS = {"default", "triton_vision", "triton_vla", "triton_vla_action", "triton_vla_vision"}


def load_winning_configs(results_path=None):
    """(N,K) -> winning Triton entry from the P1.3 results JSON.

    Prefers the best fused-bias config (Linear has bias); falls back to the plain
    winner. Carries speedup_vs_addmm so patching can be data-driven (selective mode).
    Returns {} when the P1.3 results are absent (kernel tier then degrades to default)."""
    p = Path(results_path) if results_path else P13_RESULTS
    if not p.exists():
        return {}
    d = json.loads(p.read_text())
    out = {}
    for name, row in d.get("summary", {}).items():
        if not isinstance(row, dict) or "M" not in row:
            continue
        N, K = row["N"], row["K"]
        cbs = row.get("cublas_bias_ms")
        bias_ok = [b for b in row.get("bias_fusion_results", [])
                   if b.get("rel_diff", 9) < 2e-2]
        if bias_ok:
            bb = min(bias_ok, key=lambda b: b["ms"])
            entry = {"config": bb["config"], "M_tuned": row["M"], "source": "bias_fusion",
                     "kernel_ms": bb["ms"], "cublas_bias_ms": cbs,
                     "speedup_vs_addmm": (round(cbs / bb["ms"], 3)
                                          if cbs and bb["ms"] else None)}
        else:
            b = row.get("best")
            if not b or not b.get("config"):
                continue
            entry = {"config": b["config"], "M_tuned": row["M"], "source": "plain",
                     "kernel_ms": b.get("ms"), "cublas_bias_ms": cbs,
                     "speedup_vs_addmm": None}
        out[(N, K)] = entry
    return out


def patch_vision_linears(model, winners, report=None, mode="selective",
                         results_path=None):
    """Patch matched vision-tower nn.Linear modules with the Triton kernel.

    Returns (n_patched, restore_fn). restore_fn puts every patched module.forward back.
    report (optional dict) receives patch_mode/patched_linears/skipped_linears."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import triton
    from .triton_kernels import gemm_kn

    if winners is None:
        winners = load_winning_configs(results_path)
    report = report if report is not None else {}
    patched, skipped, restores = [], [], []
    for name, mod in model.vlm_with_expert.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        key = (mod.out_features, mod.in_features)   # (N,K); weight (out,in)=(N,K)
        if key not in VISION_SHAPES_NK:
            continue
        win = winners.get(key)
        if win is None:
            skipped.append({"module": name, "shape": list(key),
                            "reason": "no_p1_3_winner"})
            continue
        if mode == "selective":
            sp = win.get("speedup_vs_addmm")
            if sp is None or sp < 1.0:
                skipped.append({"module": name, "shape": list(key),
                                "reason": f"triton_not_faster_vs_addmm(speedup={sp})"})
                continue
        bm, bn, bk, nw, ns = win["config"]
        Wt = mod.weight.detach().t().contiguous()      # (K,N) row-major, one-time
        bias = mod.bias.detach() if mod.bias is not None else None
        N, K = mod.out_features, mod.in_features

        def fwd(x, _m=mod, _Wt=Wt, _b=bias, _bm=bm, _bn=bn, _bk=bk, _nw=nw, _ns=ns,
                _N=N, _K=K):
            if (x.dtype is not torch.bfloat16 or _Wt.dtype is not torch.bfloat16
                    or not x.is_contiguous() or not _Wt.is_contiguous()):
                return F.linear(x, _m.weight, _m.bias)
            shp = x.shape
            x2 = x.reshape(-1, shp[-1])
            M = x2.shape[0]
            out = torch.empty((M, _N), dtype=torch.bfloat16, device=x.device)
            grid = (triton.cdiv(M, _bm), triton.cdiv(_N, _bn))
            gemm_kn[grid](x2, _Wt, out, _b if _b is not None else x2,
                          M, _N, _K,
                          x2.stride(0), x2.stride(1), _Wt.stride(0), _Wt.stride(1),
                          out.stride(0), out.stride(1),
                          HAS_BIAS=_b is not None,
                          BLOCK_M=_bm, BLOCK_N=_bn, BLOCK_K=_bk,
                          num_warps=_nw, num_stages=_ns)
            return out.reshape(*shp[:-1], _N)

        restores.append((mod, mod.forward))
        mod.forward = fwd
        patched.append({"module": name, "N": N, "K": K, "tile": [bm, bn, bk, nw, ns],
                        "source": win["source"],
                        "speedup_vs_addmm": win.get("speedup_vs_addmm")})

    def restore():
        for mod, orig in restores:
            mod.forward = orig

    report["patch_mode"] = mode
    report["patched_linears"] = patched
    report["skipped_linears"] = skipped
    return len(patched), restore


# ------------------------------------------------------- Phase VI Task 2 executor
# (N,K) -> P1.3 shape name, so a per-op kernel_schedule entry keyed by shape name
# resolves to the right vision-tower Linear.
_NK_TO_SHAPE = {(768, 768): "vision_attn_proj",
                (3072, 768): "vision_mlp_up",
                (768, 3072): "vision_mlp_down",
                (960, 960): "vlm_prefill_proj"}


def _task2_evidence_root():
    import os
    from pathlib import Path as _P
    return _P(os.environ.get(
        "FLOWSPEC_ARTIFACTS", "/cluster/data/users/yjy/FlowSpec/artifacts")) / "task2_kernels"


def _dump_kernel_evidence(kern_fn, layout, W, bias, M, N, K, cfg, shape_name):
    """Compile kern_fn at cfg (one launch on scratch bf16 tensors) and dump its
    ttir/ttgir/ptx + the resolving schedule under
    $FLOWSPEC_ARTIFACTS/task2_kernels/<shape_name>/. This is the TTIR/PTX evidence pair
    proving the schedule's config was really compiled (not just a label). Returns dict."""
    import json as _json
    import torch
    import triton
    out = {"shape": shape_name, "layout": layout,
           "config": {k: cfg[k] for k in ("block_M", "block_N", "block_K",
                                          "num_warps", "num_stages", "fusion")}}
    try:
        bm, bn, bk = cfg["block_M"], cfg["block_N"], cfg["block_K"]
        nw, ns = cfg["num_warps"], cfg["num_stages"]
        has_bias = cfg["fusion"] == "bias" and bias is not None
        B = W.t().contiguous() if layout == "kn" else W
        A = torch.zeros(M, K, dtype=torch.bfloat16, device=W.device)
        C = torch.empty(M, N, dtype=torch.bfloat16, device=W.device)
        grid = (triton.cdiv(M, bm), triton.cdiv(N, bn))
        kern = kern_fn[grid](A, B, C, bias if has_bias else A, M, N, K,
                             A.stride(0), A.stride(1), B.stride(0), B.stride(1),
                             C.stride(0), C.stride(1),
                             HAS_BIAS=has_bias, BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk,
                             num_warps=nw, num_stages=ns)
        asm = getattr(kern, "asm", {}) or {}
        d = _task2_evidence_root() / shape_name
        d.mkdir(parents=True, exist_ok=True)
        saved = []
        for ext in ("ttir", "ttgir", "ptx"):
            v = asm.get(ext)
            if isinstance(v, (str, bytes)):
                (d / f"kernel.{ext}").write_bytes(
                    v if isinstance(v, bytes) else v.encode())
                saved.append(ext)
        (d / "schedule.json").write_text(_json.dumps(out, indent=2))
        out["evidence_dir"] = str(d)
        out["saved"] = saved
    except Exception as ex:
        out["evidence_error"] = f"{type(ex).__name__}: {str(ex)[:120]}"
    return out


def resolve_kernel_config(schedule, winners, N, K):
    """Pure per-op config resolution (no torch/GPU — unit-testable on the login node).

    For a vision-tower Linear of shape (N,K) return (cfg, source, skip_reason):
      * ops[shape_name] present    -> cfg = schedule.effective(shape); source
                                      "schedule_ops"; backend!=triton => skip.
      * else P1.3 winner for (N,K) -> winner config; source "p1_3_winner"; the legacy
                                      selective rule skips shapes where Triton loses.
      * else                       -> cfg = schedule.effective(global); "schedule_global".
    cfg is None (with a skip_reason) when the op must keep stock addmm."""
    from .strategy import KernelSchedule
    if schedule is None:
        schedule = KernelSchedule()
    key = (N, K)
    shape_name = _NK_TO_SHAPE.get(key)
    if shape_name and shape_name in (schedule.ops or {}):
        cfg = schedule.effective(shape_name)
        source = "schedule_ops"
        if cfg.get("backend", "triton") != "triton":
            return None, source, f"backend={cfg.get('backend')} (stock addmm kept)"
        return cfg, source, None
    if key in (winners or {}):
        w = winners[key]
        bm, bn, bk, nw, ns = w["config"]
        cfg = {"backend": "triton", "block_M": bm, "block_N": bn, "block_K": bk,
               "num_warps": nw, "num_stages": ns, "layout": "kn", "fusion": "bias"}
        source = "p1_3_winner"
        sp = w.get("speedup_vs_addmm")          # legacy selective rule
        if sp is None or sp < 1.0:
            return None, source, f"triton_not_faster_vs_addmm(speedup={sp})"
        return cfg, source, None
    cfg = schedule.effective(shape_name or "")
    source = "schedule_global"
    if cfg.get("backend", "triton") != "triton":
        return None, source, f"backend={cfg.get('backend')} (stock addmm kept)"
    return cfg, source, None


def apply_kernel_schedule(model, schedule, report=None, winners=None, evidence=True):
    """Phase VI Task 2 executor — the REAL per-op kernel lever.

    For each hot vision-tower nn.Linear, resolve the effective Triton config:
        ops[shape_name]  >  P1.3 measured winner  >  the schedule's global tile
    then patch the module forward to launch gemm_kn / gemm_nk at that exact config and
    dump TTIR/PTX evidence. A per-op entry with backend "cublas" leaves stock addmm (a
    real, measurable decision). Shapes with NO per-op entry keep the P1.3 selective rule
    (patch only where the measured winner beats addmm), so an empty/default schedule
    reproduces the legacy triton_vision behavior exactly.

    Returns (n_patched, restore_fn). `report` receives the per-op resolution."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import triton
    from .triton_kernels import gemm_kn, gemm_nk
    from .strategy import KernelSchedule

    if schedule is None:
        schedule = KernelSchedule()
    if winners is None:
        winners = load_winning_configs()
    report = report if report is not None else {}
    patched, skipped, restores = [], [], []

    for name, mod in model.vlm_with_expert.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        key = (mod.out_features, mod.in_features)              # (N,K)
        if key not in VISION_SHAPES_NK:
            continue
        shape_name = _NK_TO_SHAPE.get(key)
        cfg, source, skip = resolve_kernel_config(schedule, winners, key[0], key[1])
        if cfg is None:
            skipped.append({"module": name, "shape": list(key),
                            "shape_name": shape_name, "source": source, "reason": skip})
            continue

        layout = cfg.get("layout", "kn")
        use_bias = cfg.get("fusion", "bias") == "bias" and mod.bias is not None
        bm, bn, bk = cfg["block_M"], cfg["block_N"], cfg["block_K"]
        nw, ns = cfg["num_warps"], cfg["num_stages"]
        Wt = (mod.weight.detach().t().contiguous() if layout == "kn"
              else mod.weight.detach().contiguous())
        bias = mod.bias.detach() if use_bias else None
        N, K = mod.out_features, mod.in_features
        kern_fn = gemm_kn if layout == "kn" else gemm_nk

        def fwd(x, _m=mod, _Wt=Wt, _b=bias, _bm=bm, _bn=bn, _bk=bk, _nw=nw, _ns=ns,
                _N=N, _K=K, _kern=kern_fn):
            if (x.dtype is not torch.bfloat16 or _Wt.dtype is not torch.bfloat16
                    or not x.is_contiguous() or not _Wt.is_contiguous()):
                return F.linear(x, _m.weight, _m.bias)
            shp = x.shape
            x2 = x.reshape(-1, shp[-1])
            M = x2.shape[0]
            out = torch.empty((M, _N), dtype=torch.bfloat16, device=x.device)
            grid = (triton.cdiv(M, _bm), triton.cdiv(_N, _bn))
            _kern[grid](x2, _Wt, out, _b if _b is not None else x2,
                        M, _N, _K,
                        x2.stride(0), x2.stride(1), _Wt.stride(0), _Wt.stride(1),
                        out.stride(0), out.stride(1),
                        HAS_BIAS=_b is not None,
                        BLOCK_M=_bm, BLOCK_N=_bn, BLOCK_K=_bk,
                        num_warps=_nw, num_stages=_ns)
            return out.reshape(*shp[:-1], _N)

        restores.append((mod, mod.forward))
        mod.forward = fwd
        rec = {"module": name, "shape": list(key), "shape_name": shape_name,
               "tile": [bm, bn, bk, nw, ns], "layout": layout,
               "fusion": cfg.get("fusion", "bias"), "source": source}
        if evidence:
            rec["evidence"] = _dump_kernel_evidence(
                kern_fn, layout, mod.weight.detach(),
                mod.bias.detach() if mod.bias is not None else None,
                1024, N, K, cfg, shape_name or f"nk_{key[0]}x{key[1]}")
        patched.append(rec)

    def restore():
        for mod, orig in restores:
            mod.forward = orig

    report["kernel_schedule_applied"] = {
        "patched": patched, "skipped": skipped, "n_patched": len(patched),
        "evidence_root": str(_task2_evidence_root())}
    return len(patched), restore


__all__ = ["load_winning_configs", "patch_vision_linears", "apply_kernel_schedule",
           "KERNEL_TIERS", "VISION_SHAPES_NK", "P13_RESULTS"]