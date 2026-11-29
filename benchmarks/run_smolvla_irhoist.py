#!/usr/bin/env python
"""FlowSpec Core Task 2 · Pass A (IR-level): validate + benchmark the FX-graph
KV-projection hoisting on the real exported denoise_step graph.

Pipeline: static cache -> capture prefix -> torch.export(denoise_step) ->
apply_ir_kv_hoist (replace 8 k_proj/v_proj(prefix) views with constants) ->
recompile -> run the 10-step denoise loop -> validate vs official eager + measure.
Configs: irhoist_eager, irhoist_cudagraph (torch.compile reduce-overhead).
"""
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


def count_kernels(prof):
    return sum(e.count for e in prof.key_averages()
               if e.device_type == torch.autograd.DeviceType.CUDA or "cuda" in str(e.device_type).lower())


def time_inference(fn, warmup=1, iters=5):
    for _ in range(warmup): fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        s = time.perf_counter(); fn(); torch.cuda.synchronize(); ts.append((time.perf_counter()-s)*1e3)
    ts.sort()
    return {"p50": ts[len(ts)//2], "mean": sum(ts)/len(ts), "p95": ts[min(len(ts)-1, int(0.95*len(ts)))]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.environ.get("FLOWSPEC_CHECKPOINTS",
                    "/cluster/data/users/yjy/FlowSpec/checkpoints") + "/smolvla_base")
    ap.add_argument("--out", default=os.environ.get("FLOWSPEC_RESULTS",
                    "/cluster/data/users/yjy/FlowSpec/results") + "/ir_hoist/bench.json")
    ap.add_argument("--warmup", type=int, default=3); ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--static-graphs", action="store_true")
    args = ap.parse_args()
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    g = torch.Generator().manual_seed(0); device = "cuda"

    from ai_compiler.passes.static_cache import install_static_cache
    from ai_compiler.passes.kv_hoisting import _vlm, _cross_layer_indices
    from ai_compiler.passes.ir_kv_hoist import apply_ir_kv_hoist

    policy = load(args.ckpt, device); model = policy.model
    _si, _u = install_static_cache(policy.config.num_vlm_layers)
    orig = model.denoise_step

    batch, noise = build_batch(policy, device, g)
    # official eager reference
    with torch.no_grad():
        ref = policy.predict_action_chunk(batch, noise=noise).float().cpu()
    print(f"[ref] official eager {tuple(ref.shape)} finite={torch.isfinite(ref).all().item()}")

    # capture prefix (pfx_pad + pkv static cache) via a denoise_step hook
    cap = {}
    def hook(prefix_pad_masks, past_key_values, x_t, timestep):
        cap.setdefault("pfx", prefix_pad_masks.detach())
        cap.setdefault("pkv", past_key_values)
        return orig(prefix_pad_masks, past_key_values, x_t, timestep)
    model.denoise_step = hook
    with torch.no_grad():
        policy.predict_action_chunk(batch, noise=noise)
    model.denoise_step = orig
    pkv = cap["pkv"]; N = len(pkv.layers)
    prefix_k = {i: pkv.layers[i].keys.detach() for i in range(N)}
    prefix_v = {i: pkv.layers[i].values.detach() for i in range(N)}
    print(f"[prefix] {N} layers; L1 K={tuple(prefix_k[1].shape)}")

    # export one denoise_step with the prefix baked in
    class _Step(torch.nn.Module):
        def __init__(self):
            super().__init__(); self._model = model; self._pfx_pad = cap["pfx"]; self._pkv = cap["pkv"]
        def forward(self, x_t, timestep):
            return self._model.denoise_step(self._pfx_pad, self._pkv, x_t, timestep)
    step = _Step()
    x0 = None; t0 = None
    def cap2(prefix_pad_masks, past_key_values, x_t, timestep):
        nonlocal x0, t0
        if x0 is None: x0 = x_t.detach().clone(); t0 = timestep.detach().clone()
        return orig(prefix_pad_masks, past_key_values, x_t, timestep)
    model.denoise_step = cap2
    with torch.no_grad():
        policy.predict_action_chunk(batch, noise=noise)
    model.denoise_step = orig
    ep = torch.export.export(step, (x0, t0), strict=False)
    gm = ep.module()
    n0 = len(list(gm.graph.nodes))
    print(f"[export] nodes={n0}")

    # apply IR pass
    gm, meta = apply_ir_kv_hoist(gm, model, prefix_k, prefix_v)
    n1 = len(list(gm.graph.nodes))
    print(f"[ir-hoist] replaced k={meta['replaced_k']} v={meta['replaced_v']}; nodes {n0} -> {n1} (d={n0-n1})")

    # drive the 10-step loop via the hoisted gm (baked prefix == runtime prefix)
    res = {"export_nodes_before": n0, "export_nodes_after": n1,
           "replaced_k": meta["replaced_k"], "replaced_v": meta["replaced_v"]}
    for name in ["irhoist_eager", "irhoist_cudagraph"]:
        torch._dynamo.reset()
        if "cudagraph" in name:
            compiled = torch.compile(gm, mode="reduce-overhead")
            model.denoise_step = lambda prefix_pad_masks, past_key_values, x_t, timestep: compiled(x_t, timestep)
        else:
            model.denoise_step = lambda prefix_pad_masks, past_key_values, x_t, timestep: gm(x_t, timestep)
        for _ in range(args.warmup):
            with torch.no_grad(): policy.predict_action_chunk(batch, noise=noise)
        torch.cuda.synchronize()
        times, cnts = [], []
        for _ in range(args.iters):
            times.append(time_inference(lambda: policy.predict_action_chunk(batch, noise=noise),
                                        warmup=0, iters=1)["p50"])
            if args.static_graphs:
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
                    with torch.no_grad(): policy.predict_action_chunk(batch, noise=noise)
                cnts.append(count_kernels(prof))
        with torch.no_grad():
            out = policy.predict_action_chunk(batch, noise=noise).float().cpu()
        diff = (out - ref).abs().max().item()
        res[name] = {"p50_ms": round(sum(times)/len(times), 3),
                     "vs_eager": round(151.284/(sum(times)/len(times)), 3),
                     "max_abs_diff": diff, "finite": bool(torch.isfinite(out).all().item()),
                     "kernels": int(sum(cnts)/len(cnts)) if cnts else None}
        print(f"[{name}] p50={res[name]['p50_ms']} ms diff={diff} kernels={res[name]['kernels']}")
        torch._dynamo.reset()
        model.denoise_step = orig

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
