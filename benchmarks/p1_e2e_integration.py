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

The adapter itself lives in ai_compiler/kernel_patch.py (the compiler's kernel-tier
executor, shared with the P2/P3 drivers). This driver compares, in ONE job on the
best config (flowspec_prefill): unpatched vs selective patch (only shapes where
Triton beats addmm) vs blanket patch (every matched shape — shows the cost of
ignoring per-shape verdicts). Metrics: E2E p50/p95 + numerics vs the official eager
reference + embed-region timing.

Usage: python benchmarks/p1_e2e_integration.py [--iters 30]
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE)); sys.path.insert(0, str(_HERE.parent))
import torch

from run_smolvla import build_batch
from ai_compiler.kernel_patch import load_winning_configs, patch_vision_linears

ROOT = _HERE.parent
CKPT = "/cluster/data/users/yjy/FlowSpec/checkpoints/smolvla_base"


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
    n_patched, restore = 0, None
    if patch != "none":
        n_patched, restore = patch_vision_linears(model, winners, report, patch)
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
    if restore is not None:
        restore()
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