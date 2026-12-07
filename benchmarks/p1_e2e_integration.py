#!/usr/bin/env python
"""Phase V P1.4: end-to-end integration of the P1.3 Triton GEMM into the real model.

Integration point: the vision tower's nn.Linear layers (the P1.1-identified hot spot:
addmm [1024,768]@[768,768] x144/call etc., currently served by legacy cutlass_80 wmma
32x32 kernels in the EAGER embed_prefix region = 43% of the 30ms wall).

Method (adapter only, no model computation change):
  - walk model.vlm_with_expert submodules; patch every nn.Linear whose (in,out) matches
    a tuned shape from results/p1_triton_gemm.json (vision tower shapes 768/3072 only —
    VLM text (960/2560) and expert (720/2048/320) linears are NOT touched)
  - patched forward = Triton gemm_nk kernel (B stored (N,K) row-major = nn.Linear native,
    fused bias epilogue), winning tile config read from the P1.3 results JSON
  - dtype/layout guard: any non-bf16 or non-contiguous case falls back to F.linear
  - best config (flowspec_prefill: static cache + compiled prefill + denoise RO) runs
    both UNPATCHED and PATCHED in one job; E2E p50/p95 + numerics vs the official eager
    reference + embed-region timing.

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
from p1_triton_gemm import gemm_nk

ROOT = _HERE.parent
CKPT = "/cluster/data/users/yjy/FlowSpec/checkpoints/smolvla_base"
P13 = ROOT / "results" / "p1_triton_gemm.json"


def load_winning_configs():
    """(N,K) -> {config:[bm,bn,bk,nw,ns], M, layout} from P1.3 results.
    Indexed by (N,K) because the patched Linear is M-agnostic (M is a runtime arg);
    the M of the tuned shape is kept for reference."""
    if not P13.exists():
        return {}
    d = json.loads(P13.read_text())
    out = {}
    for name, row in d.get("summary", {}).items():
        b = row.get("best")
        if not b or not b.get("config"):
            continue
        M, N, K = row["M"], row["N"], row["K"]
        out[(N, K)] = {"config": b["config"], "M_tuned": M,
                       "layout": b.get("layout", "nk"), "rel_diff": b.get("rel_diff")}
    return out


def patch_vision_linears(model, winners, report):
    """Patch nn.Linear modules whose (in,out) matches a winning Triton config."""
    patched, skipped = [], []
    for name, mod in model.vlm_with_expert.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        key = (mod.out_features, mod.in_features)   # (N,K); weight is (out,in) = (N,K)
        # vision-tower shapes only: 768x768 proj, MLP up (N=3072,K=768), MLP down (N=768,K=3072)
        if key not in ((768, 768), (3072, 768), (768, 3072)):
            continue
        win = winners.get(key)
        if win is None:
            skipped.append((name, key, "no winning Triton config"))
            continue
        bm, bn, bk, nw, ns = win["config"]
        W = mod.weight.detach()
        bias = mod.bias.detach() if mod.bias is not None else None
        N, K = mod.out_features, mod.in_features

        def fwd(x, _m=mod, _W=W, _b=bias, _bm=bm, _bn=bn, _bk=bk, _nw=nw, _ns=ns,
                _N=N, _K=K):
            if (x.dtype is not torch.bfloat16 or _W.dtype is not torch.bfloat16
                    or not x.is_contiguous() or not _W.is_contiguous()):
                return F.linear(x, _m.weight, _m.bias)
            shp = x.shape
            x2 = x.reshape(-1, shp[-1])
            M = x2.shape[0]
            out = torch.empty((M, _N), dtype=torch.bfloat16, device=x.device)
            grid = (triton.cdiv(M, _bm), triton.cdiv(_N, _bn))
            gemm_nk[grid](x2, _W, out, _b if _b is not None else x2,
                          M, _N, _K,
                          x2.stride(0), x2.stride(1), _W.stride(0), _W.stride(1),
                          out.stride(0), out.stride(1),
                          HAS_BIAS=_b is not None,
                          BLOCK_M=_bm, BLOCK_N=_bn, BLOCK_K=_bk,
                          num_warps=_nw, num_stages=_ns)
            return out.reshape(*shp[:-1], _N)

        mod.forward = fwd
        patched.append({"module": name, "in": key[0], "out": key[1],
                        "tile": [bm, bn, bk, nw, ns]})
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
def measure(policy, batch, noise, plan, ref, patch, iters, model=None):
    from ai_compiler.compiler import execute_plan
    torch.cuda.empty_cache(); torch.cuda.synchronize()
    run_fn, report, cleanup = execute_plan(policy, batch, noise, plan)
    n_patched = 0
    if patch == "vision":
        n_patched = patch_vision_linears(model, WINNERS, report)
    # embed-region timing wrapper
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
           "embed_ms": round(sum(s.elapsed_time(e) for s, e in embed_times)
                             / max(1, len(embed_times)), 3) if embed_times else None}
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
    global WINNERS
    WINNERS = load_winning_configs()
    print("winning Triton configs:", json.dumps({str(k): v for k, v in WINNERS.items()}),
          flush=True)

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
           "winners": {str(k): v for k, v in WINNERS.items()}, "runs": {}}
    out["runs"]["unpatched"] = measure(policy, batch, noise, plan, ref, "none",
                                       args.iters, model)
    print("unpatched:", json.dumps(out["runs"]["unpatched"]), flush=True)
    out["runs"]["triton_vision"] = measure(policy, batch, noise, plan, ref, "vision",
                                           args.iters, model)
    print("triton_vision:", json.dumps(out["runs"]["triton_vision"]), flush=True)
    u, p = out["runs"]["unpatched"], out["runs"]["triton_vision"]
    out["delta"] = {"p50_ms": round(p["p50"] - u["p50"], 3),
                    "embed_ms": (round(p["embed_ms"] - u["embed_ms"], 3)
                                 if u["embed_ms"] and p["embed_ms"] else None)}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print("wrote", args.out)


if __name__ == "__main__":
    main()