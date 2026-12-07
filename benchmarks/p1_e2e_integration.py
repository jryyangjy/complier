#!/usr/bin/env python
"""Phase V P1.4: end-to-end integration of the P1.3 Triton GEMM into the real model.

Integration point: the vision tower's nn.Linear layers (P1.1 hot spot: addmm
[1024,768]@[768,768] x144/call etc., legacy cutlass_80 wmma kernels in the EAGER
embed_prefix region = 43% of the 30ms wall).

P1.3 measured verdicts (results/p1_triton_gemm.json, 1356 configs, bf16):
  vision_mlp_up   1.21x plain / 1.15x vs addmm  -> Triton WINS
  vision_mlp_down 1.00x vs addmm                -> parity
  vision_attn_proj 0.53x vs addmm               -> Triton loses
  vlm_prefill_proj 0.65x                        -> loses (and lives in a compiled region)

Method (adapter only, no model computation change):
  - walk model.vlm_with_expert submodules; patch nn.Linear modules whose (out,in)
    matches a tuned vision-tower shape (768/3072 only — VLM text/expert linears untouched)
  - two modes compared against unpatched:
      selective : patch only shapes where the fused-bias Triton kernel beats addmm
      all       : patch every matched shape (blanket application; shows the cost of
                  ignoring per-shape verdicts)
  - weights pre-transposed to (K,N) once at patch time (frozen inference weights);
    fused bias epilogue; dtype/layout guards fall back to F.linear
  - best config (flowspec_prefill) runs unpatched / selective / all in one job:
    E2E p50/p95 + numerics vs the official eager reference + embed-region timing.

Usage: python benchmarks/p1_e2e_integration.py [--iters 30]
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE)); sys.path.insert(0, str(_HERE.parent))
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton

from run_smolvla import build_batch
from p1_triton_gemm import gemm_kn

ROOT = _HERE.parent
CKPT = "/cluster/data/users/yjy/FlowSpec/checkpoints/smolvla_base"
P13 = ROOT / "results" / "p1_triton_gemm.json"
VISION_SHAPES_NK = ((768, 768), (3072, 768), (768, 3072))   # (out,in) = (N,K)


def load_winning_configs():
    """(N,K) -> winning Triton entry from P1.3 results.

    Prefers the best fused-bias config (Linear has bias); falls back to the plain winner.
    Carries the vs-addmm speedup so patching can be data-driven (selective mode)."""
    if not P13.exists():
        return {}
    d = json.loads(P13.read_text())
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


def patch_vision_linears(model, winners, report, mode):
    """Patch matched nn.Linear modules with the Triton kernel (mode: selective|all)."""
    patched, skipped = [], []
    for name, mod in model.vlm_with_expert.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        key = (mod.out_features, mod.in_features)   # (N,K); weight (out,in)=(N,K)
        if key not in VISION_SHAPES_NK:
            continue
        win = winners.get(key)
        if win is None:
            skipped.append({"module": name, "shape": list(key), "reason": "no_p1_3_winner"})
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

        mod.forward = fwd
        patched.append({"module": name, "N": N, "K": K, "tile": [bm, bn, bk, nw, ns],
                        "source": win["source"], "speedup_vs_addmm": win.get("speedup_vs_addmm")})
    report["patch_mode"] = mode
    report["patched_linears"] = patched
    report["skipped_linears"] = skipped
    return len(patched)


def _plan_best():
    from ai_compiler.plan import CompilePlan
    return CompilePlan.from_dict({
        "graph_passes": [], "prefill": {"scope": "prefill", "mode": "default"},
        "denoise": {"compile": True, "cudagraph": True, "mode": "reduce-overhead"},
        "cache": {"functionalize": "static_cache"}, "source": "rules"})


@torch.inference_mode()
def measure(policy, batch, noise, plan, ref, patch, iters, model, winners):
    from ai_compiler.compiler import execute_plan
    torch.cuda.empty_cache(); torch.cuda.synchronize()
    run_fn, report, cleanup = execute_plan(policy, batch, noise, plan)
    n_patched = 0
    if patch != "none":
        n_patched = patch_vision_linears(model, winners, report, patch)
    embed_times = []
    orig_embed = model.embed_prefix
    def wrap_embed(*a, **k):
        s, e = torch.cuda.Event(True), torch.cuda.Event(True); s.record()
        r = orig_embed(*a, **k); e.record(); embed_times.append((s, e)); return r
    model.embed_prefix = wrap_embed
    for _ in range(4):
        run_fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        s, e = torch.cuda.Event(True), torch.cuda.Event(True); s.record()
        out = run_fn(); e.record(); torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    o = out.detach().cpu().float()
    d = (o - ref.float()).abs()
    xs = sorted(ts)
    res = {"p50": round(xs[len(xs) // 2], 3), "p95": round(xs[int(0.95 * len(xs))], 3),
           "max_abs": round(float(d.max()), 6), "mae": round(float(d.mean()), 6),
           "finite": bool(torch.isfinite(o).all()),
           "peak_mem_mb": round(torch.cuda.max_memory_allocated() / 1e6, 1),
           "patched_linears": n_patched,
           "patched_detail": report.get("patched_linears"),
           "skipped_detail": report.get("skipped_linears"),
           "embed_ms": (round(sum(s.elapsed_time(e) for s, e in embed_times)
                              / max(1, len(embed_times)), 3) if embed_times else None)}
    model.embed_prefix = orig_embed
    cleanup(); torch.cuda.empty_cache()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--out", default=str(ROOT / "results" / "p1_e2e_integration.json"))
    args = ap.parse_args()
    assert torch.cuda.is_available(), "GPU node required"
    print("device", torch.cuda.get_device_name(0), "cap",
          torch.cuda.get_device_capability(0), flush=True)
    winners = load_winning_configs()
    print("winners:", json.dumps({str(k): v for k, v in winners.items()}), flush=True)
    if not winners:
        print("WARNING: no P1.3 winners found — run benchmarks/p1_triton_gemm.py first",
              file=sys.stderr)

    torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    g = torch.Generator().manual_seed(0)
    from lerobot.policies.smolvla import SmolVLAPolicy
    policy = SmolVLAPolicy.from_pretrained(CKPT).to("cuda"); policy.eval()
    model = policy.model
    batch, noise = build_batch(policy, "cuda", g, B=1)
    with torch.no_grad():
        ref = policy.predict_action_chunk(batch, noise=noise).cpu()

    plan = _plan_best()
    out = {"device": torch.cuda.get_device_name(0), "config": "flowspec_prefill",
           "winners": {str(k): v for k, v in winners.items()}, "runs": {}}
    for mode in ("none", "selective", "all"):
        out["runs"][mode] = measure(policy, batch, noise, plan, ref, mode,
                                    args.iters, model, winners)
        print(mode, json.dumps({k: out["runs"][mode][k] for k in
                                ("p50", "p95", "max_abs", "embed_ms", "patched_linears")}),
              flush=True)
    u = out["runs"]["none"]
    for m in ("selective", "all"):
        r = out["runs"][m]
        out.setdefault("delta", {})[m] = {
            "p50_ms": round(r["p50"] - u["p50"], 3),
            "embed_ms": (round(r["embed_ms"] - u["embed_ms"], 3)
                         if u["embed_ms"] and r["embed_ms"] else None)}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print("wrote", args.out)


if __name__ == "__main__":
    main()