#!/usr/bin/env python
"""Phase III sec 2.1: numerics localization of the prefill-compile diff.
Tests 4 prefill-stage combos (base/embed_only/pfwd_only/embed_plus_pfwd) vs official
eager ref: warm P50/P95, max-abs diff, finiteness, and captures the embed output +
prefill last-hidden-state boundary to localize the divergence."""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path
import torch

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE)); sys.path.insert(0, str(_HERE.parent))
from run_smolvla import build_batch


def load(ckpt, device):
    from lerobot.policies.smolvla import SmolVLAPolicy
    return SmolVLAPolicy.from_pretrained(ckpt).to(device).eval()


def _first_tensor(x):
    if isinstance(x, torch.Tensor):
        return x
    for t in x:
        if isinstance(t, torch.Tensor):
            return t
    return None


def time_fn(fn, warmup, iters):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        s = time.perf_counter(); fn(); torch.cuda.synchronize()
        ts.append((time.perf_counter() - s) * 1e3)
    ts.sort()
    return {"p50": ts[len(ts) // 2],
            "p95": ts[min(len(ts) - 1, int(0.95 * len(ts)))],
            "mean": sum(ts) / len(ts)}


def make_embed(orig_embed, ue, cap):
    """Wrap embed_prefix; compile it when ue, and capture its output tensor."""
    fn = torch.compile(orig_embed, mode="default") if ue else orig_embed
    def w(*a, **k):
        out = fn(*a, **k)
        t = _first_tensor(out)
        if t is not None:
            cap["embed_out"] = t.detach().cpu()
        return out
    return w


def make_router(orig_vlmf, up, cap):
    """Wrap vlm_with_expert.forward. Compile the PREFILL call when up (embed stays
    eager regardless); suffix calls always go through the eager orig. Capture the
    prefill last-hidden-state boundary."""
    cfn = torch.compile(orig_vlmf, mode="default") if up else orig_vlmf
    def w(*a, **k):
        prefill = k.get("past_key_values") is None
        use_c = prefill and up
        out = (cfn if use_c else orig_vlmf)(*a, **k)
        oe, _pkv = out
        if prefill:
            t = _first_tensor(oe)
            if t is not None:
                cap["prefill_hidden"] = t.detach().cpu()
        return out
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.environ.get("FLOWSPEC_CHECKPOINTS",
                    "/cluster/data/users/yjy/FlowSpec/checkpoints") + "/smolvla_base")
    ap.add_argument("--out", default=os.environ.get("FLOWSPEC_RESULTS",
                    "/cluster/data/users/yjy/FlowSpec/results") + "/phase3_numerics.json")
    ap.add_argument("--warmup", type=int, default=4)
    ap.add_argument("--iters", type=int, default=8)
    args = ap.parse_args()
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    g = torch.Generator().manual_seed(0); device = "cuda"
    assert torch.cuda.is_available(), "GPU node required"
    from ai_compiler.passes.static_cache import install_static_cache
    policy = load(args.ckpt, device); model = policy.model
    n_layers = policy.config.num_vlm_layers
    _si, _uninstall = install_static_cache(n_layers)
    orig_denoise = model.denoise_step
    orig_embed = model.embed_prefix
    orig_vlmf = model.vlm_with_expert.forward
    batch, noise = build_batch(policy, device, g)

    # official eager reference (stock DynamicCache, nothing compiled)
    _uninstall()
    with torch.no_grad():
        ref = policy.predict_action_chunk(batch, noise=noise).float().cpu()
    _si, _uninstall = install_static_cache(n_layers)
    ref_finite = bool(torch.isfinite(ref).all().item())
    print(f"[ref] official eager {tuple(ref.shape)} finite={ref_finite}")

    def diff(out):
        return (out.float() - ref).abs().max().item()

    res = {"ref": {"shape": list(ref.shape), "finite": ref_finite}, "configs": {}}
    boundary = {}
    CONFIGS = [("base", False, False), ("embed_only", True, False),
               ("pfwd_only", False, True), ("embed_plus_pfwd", True, True)]
    for name, ue, up in CONFIGS:
        torch._dynamo.reset(); cap = {}
        try:
            model.denoise_step = torch.compile(orig_denoise, mode="reduce-overhead")
            model.embed_prefix = make_embed(orig_embed, ue, cap)
            model.vlm_with_expert.forward = make_router(orig_vlmf, up, cap)
            for _ in range(args.warmup):
                with torch.no_grad():
                    policy.predict_action_chunk(batch, noise=noise)
            torch.cuda.synchronize()
            with torch.no_grad():
                out = policy.predict_action_chunk(batch, noise=noise).float().cpu()
            finite = bool(torch.isfinite(out).all().item())
            d = diff(out)
            shots = [time_fn(lambda: policy.predict_action_chunk(batch, noise=noise),
                             warmup=1, iters=args.iters) for _ in range(3)]
            p50 = sum(s["p50"] for s in shots) / len(shots)
            p95 = sum(s["p95"] for s in shots) / len(shots)
            res["configs"][name] = {"p50_ms": round(p50, 3), "p95_ms": round(p95, 3),
                "max_abs_diff_vs_ref": d, "finite": finite,
                "embed_compiled": ue, "prefill_vlmf_compiled": up}
            boundary[name] = {kk: cap.get(kk) for kk in ("embed_out", "prefill_hidden")}
            print(f"[{name}] p50={p50:.3f} p95={p95:.3f} diff={d:.5f} finite={finite}")
        except Exception as e:
            import traceback; traceback.print_exc()
            res["configs"][name] = {"error": f"{type(e).__name__}: {str(e)[:300]}"}
            print(f"[{name}] FAILED: {type(e).__name__}: {str(e)[:200]}")
        finally:
            torch._dynamo.reset()
            model.denoise_step = orig_denoise
            model.embed_prefix = orig_embed
            model.vlm_with_expert.forward = orig_vlmf
    base_e = boundary.get("base", {}).get("embed_out")
    base_p = boundary.get("base", {}).get("prefill_hidden")
    loc = {}
    for name, _ue, _up in CONFIGS:
        e = boundary.get(name, {}).get("embed_out")
        h = boundary.get(name, {}).get("prefill_hidden")
        le = (base_e - e).abs().max().item() if (base_e is not None and e is not None) else None
        lp = (base_p - h).abs().max().item() if (base_p is not None and h is not None) else None
        loc[name] = {"embed_out_max_abs_vs_base": le, "prefill_hidden_max_abs_vs_base": lp,
            "embed_out_shape": list(base_e.shape) if base_e is not None else None,
            "prefill_hidden_shape": list(base_p.shape) if base_p is not None else None}
        print(f"[loc {name}] embed_out d={le} prefill_hidden d={lp}")
    res["localization"] = loc
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2, ensure_ascii=False, default=float))
    print("wrote", args.out)



if __name__ == "__main__":
    main()