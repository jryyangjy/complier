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
KERNEL_TIERS = {"default", "triton_vision"}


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


__all__ = ["load_winning_configs", "patch_vision_linears", "KERNEL_TIERS",
           "VISION_SHAPES_NK", "P13_RESULTS"]