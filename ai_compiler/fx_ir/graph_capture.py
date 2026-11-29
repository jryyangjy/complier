#!/usr/bin/env python
"""Phase 6: FX/Export IR extraction for SmolVLA's iterative denoise structure.

Strategy (robust to the DynamicCache in-place crop + data-dependent shapes):
  1. Try torch.export on a single denoise_step (the per-step subgraph we would
     specialize) — gives a clean FX graph with node op/dtype/shape.
  2. Fall back to fx.symbolic_trace on a denoise_step wrapper.
Emits:
  - Data/artifacts/fx_ir/denoise_step_graph.py   (readable graph_module code)
  - Data/artifacts/fx_ir/denoise_step_ops.csv     (op histogram + dtypes)
  - prints an op summary to stdout
No computation of the model is changed; this only *captures* the graph.
"""
from __future__ import annotations
import argparse, csv, os, sys
from collections import Counter
from pathlib import Path
import torch, torch.fx as fx

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "..", "benchmarks"))
from run_smolvla import build_batch  # reuse legal input builder


def _denoise_wrapper(model):
    def wrapper(x_t, timestep):
        return model.denoise_step(
            prefix_pad_masks=wrapper._pfx_pad,
            past_key_values=wrapper._pkv,
            x_t=x_t, timestep=timestep,
        )
    return wrapper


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
    model = policy.model
    batch, noise = build_batch(policy, device, g)

    # One prefix pass -> real prefix_pad_masks + past_key_values to bind (loop-invariant).
    from lerobot.policies.common.vla_utils import make_att_2d_masks
    with torch.inference_mode():
        images = [batch[k] for k in policy.config.image_features]
        lang_tokens = batch["observation.language.tokens"]
        lang_masks = batch["observation.language.attention_mask"]
        state = batch["observation.state"]
        prefix_embs, pfx_pad, pfx_att = model.embed_prefix(images, None, lang_tokens, lang_masks, state=state)
        pfx_att_2d = make_att_2d_masks(pfx_pad, pfx_att)
        pfx_pos = torch.cumsum(pfx_pad, dim=1) - 1
        _, pkv = model.vlm_with_expert.forward(
            attention_mask=pfx_att_2d, position_ids=pfx_pos, past_key_values=None,
            inputs_embeds=[prefix_embs, None], use_cache=True)

    wrapper = _denoise_wrapper(model)
    wrapper._pfx_pad = pfx_pad
    wrapper._pkv = pkv
    x0 = noise
    t0 = torch.tensor(1.0, device=device)

    outdir = Path(os.environ.get("FLOWSPEC_ARTIFACTS",
                                 "/cluster/data/users/yjy/FlowSpec/artifacts")) / "fx_ir"
    outdir.mkdir(parents=True, exist_ok=True)

    graph_mod = how = None
    try:
        print("== torch.export on one denoise_step ==")
        ep = torch.export.export(wrapper, (x0, t0), strict=False)
        graph_mod, how = ep.module(), "torch.export"
    except Exception as e:
        print("torch.export failed:", type(e).__name__, str(e)[:300])
        try:
            graph_mod, how = fx.symbolic_trace(wrapper), "fx.symbolic_trace"
        except Exception as e2:
            print("fx.symbolic_trace failed:", type(e2).__name__, str(e2)[:300]); sys.exit(2)

    code = graph_mod.code
    (outdir / "denoise_step_graph.py").write_text(code)
    print(f"[captured via {how}] nodes={len(list(graph_mod.graph.nodes))}")
    print("---- first 60 lines ----"); print("\n".join(code.splitlines()[:60]))

    ops, dtypes = Counter(), Counter()
    for n in graph_mod.graph.nodes:
        ops[n.op] += 1
        for a in n.args:
            if isinstance(a, torch.Tensor):
                dtypes[str(a.dtype)] += 1
    with open(outdir / "denoise_step_ops.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["node_op", "count"]); w.writerows(ops.most_common())
        w.writerow([]); w.writerow(["dtype", "count"]); w.writerows(dtypes.most_common())
    print("node op histogram:", dict(ops)); print("dtypes seen:", dict(dtypes))
    print("wrote", outdir / "denoise_step_graph.py"); print("wrote", outdir / "denoise_step_ops.csv")


if __name__ == "__main__":
    main()
