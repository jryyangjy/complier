#!/usr/bin/env python
"""Phase 6: FX/Export IR extraction for SmolVLA's iterative denoise structure.

Approach: hook `denoise_step` during ONE real `predict_action_chunk` call to
capture the *actual* (correctly-shaped) loop-invariant context — prefix_pad_masks
and the prefix past_key_values — then capture the per-step subgraph
denoise_step(x_t, timestep) via torch.export (falling back to fx.symbolic_trace).

This avoids manually re-deriving the prefix (image resize / state projection /
time sampling), which is where hand-built tensors go wrong.

Emits: Data/artifacts/fx_ir/denoise_step_graph.py (+ ops CSV) + stdout summary.
"""
from __future__ import annotations
import argparse, csv, os, sys
from collections import Counter
from pathlib import Path
import torch, torch.fx as fx

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_here, "..", "..", "benchmarks"))
sys.path.insert(0, os.path.join(_here, "..", ".."))   # project root (ai_compiler/)
from run_smolvla import build_batch

CAPTURED = {}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=os.environ.get("FLOWSPEC_CHECKPOINTS",
                  "/cluster/data/users/yjy/FlowSpec/checkpoints") + "/smolvla_base")
    args = p.parse_args()
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    g = torch.Generator().manual_seed(0)
    device = "cuda"
    assert torch.cuda.is_available(), "GPU node required"

    from lerobot.policies.smolvla import SmolVLAPolicy
    policy = SmolVLAPolicy.from_pretrained(args.ckpt).to(device).eval()
    model = policy.model  # VLAFlowMatching: has denoise_step / vlm_with_expert
    batch, noise = build_batch(policy, device, g)

    # Install the Static Cache functionalization so denoise_step's KV handling has
    # no in-place / data-dependent mutation -> the per-step subgraph becomes exportable.
    from ai_compiler.passes.static_cache import install_static_cache
    _si, _uninstall_sc = install_static_cache(policy.config.num_vlm_layers)

    # --- capture real denoise_step context via a hook --------------------------
    # denoise_step is invoked as self.denoise_step(x_t=, prefix_pad_masks=, ...).
    # `orig` is the *bound* method; store a plain function as an instance attr
    # (no automatic self-binding) and delegate to orig WITHOUT passing self again.
    orig = model.denoise_step
    def hook(prefix_pad_masks, past_key_values, x_t, timestep):
        if "ctx" not in CAPTURED:
            CAPTURED["ctx"] = dict(pfx_pad=prefix_pad_masks.detach(),
                                   x_t=x_t.detach().clone(),
                                   timestep=timestep.detach().clone(),
                                   pkv=past_key_values)  # live cache object
        return orig(prefix_pad_masks, past_key_values, x_t, timestep)
    model.denoise_step = hook
    try:
        with torch.inference_mode():
            policy.predict_action_chunk(batch, noise=noise)
    finally:
        model.denoise_step = orig
    assert "ctx" in CAPTURED, "denoise_step hook never fired"
    ctx = CAPTURED["ctx"]
    print(f"[captured] pfx_pad={tuple(ctx['pfx_pad'].shape)} "
          f"x_t={tuple(ctx['x_t'].shape)} timestep={float(ctx['timestep'].item()):.4f}")

    # --- wrap the per-step compute as an nn.Module (export/trace require it) ---
    class _Step(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self._model = model
            self._pfx_pad = ctx["pfx_pad"]
            self._pkv = ctx["pkv"]
        def forward(self, x_t, timestep):
            return self._model.denoise_step(self._pfx_pad, self._pkv, x_t, timestep)
    step = _Step()

    x0 = ctx["x_t"].clone()
    t0 = ctx["timestep"].clone()

    outdir = Path(os.environ.get("FLOWSPEC_ARTIFACTS",
                                 "/cluster/data/users/yjy/FlowSpec/artifacts")) / "fx_ir"
    outdir.mkdir(parents=True, exist_ok=True)

    graph_mod = how = None
    try:
        print("== torch.export on one denoise_step ==")
        ep = torch.export.export(step, (x0, t0), strict=False)
        graph_mod, how = ep.module(), "torch.export"
    except Exception as e:
        print("torch.export FAILED (expected: in-place crop / data-dep shape):",
              type(e).__name__, str(e)[:240])
        try:
            print("== falling back to fx.symbolic_trace ==")
            graph_mod, how = fx.symbolic_trace(step), "fx.symbolic_trace"
        except Exception as e2:
            print("fx.symbolic_trace FAILED:", type(e2).__name__, str(e2)[:240])
            sys.exit(2)

    code = graph_mod.code
    (outdir / "denoise_step_graph.py").write_text(code)
    nodes = list(graph_mod.graph.nodes)
    print(f"[captured via {how}] nodes={len(nodes)}")
    print("---- first 55 lines ----"); print("\n".join(code.splitlines()[:55]))

    ops, calls = Counter(), Counter()
    for n in nodes:
        ops[n.op] += 1
        if n.op == "call_function":
            tgt = str(n.target).split(".")[-1]
            calls[tgt] += 1
    with open(outdir / "denoise_step_ops.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["node_op", "count"]); w.writerows(ops.most_common())
        w.writerow([]); w.writerow(["aten/op", "count"]); w.writerows(calls.most_common())
    print("node op histogram:", dict(ops))
    print("top aten ops:", calls.most_common(15))
    print("wrote", outdir / "denoise_step_graph.py"); print("wrote", outdir / "denoise_step_ops.csv")


if __name__ == "__main__":
    main()
