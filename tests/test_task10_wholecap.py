"""CPU-only regression tests for Phase VI Task 10 (whole-vision-region
capture retry, vision mode cg_consolidated_full):

  1. plan validation accepts the new mode (VISION_MODES membership +
     CompilePlan round-trip);
  2. the full-tower export -> functionalize_index_put -> compile pipeline is
     feasible on the REAL transformers smolvlm classes (random weights, CPU):
     a _VisionFullRegion-shaped module (embeddings + create_bidirectional_mask
     + encoder + post_layernorm + connector) exports to one FX graph carrying
     exactly the position-id index_put_, the pass rewrites it to where, and
     the transformed graph is bit-identical to eager — both called directly
     and re-traced through dynamo (torch.compile backend="aot_eager"), which
     is what the compiler's torch.compile(gm, mode="reduce-overhead") step
     does on GPU.

The GPU-side behavior (stream capture of the pass-cleaned graph, E2E paired
timing) is measured by benchmarks/task10_wholecap.py; this file locks in the
CPU-provable prerequisites so a transformers/torch upgrade that breaks
exportability or the pass pattern fails loudly here first."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import torch.export as te
from ai_compiler.plan import CompilePlan, VISION_MODES
from ai_compiler.passes import get_pass


def _full_plan(vision="cg_consolidated_full"):
    return CompilePlan.from_dict({
        "graph_passes": ["per_request_licm"],
        "prefill": {"compile": True, "mode": "reduce-overhead",
                    "scope": "prefill", "vision": vision},
        "denoise": {"compile": True, "mode": "reduce-overhead", "cudagraph": True,
                    "granularity": 1, "cudagraph_scope": "per-unit"},
        "cache": "static_cache", "kernel_tier": "default", "source": "rules"})


def test_plan_accepts_full_vision_mode():
    assert "cg_consolidated_full" in VISION_MODES
    plan = _full_plan()
    assert plan.prefill.vision == "cg_consolidated_full"
    problems = plan.validate()
    assert not problems, problems
    # round-trip through dict preserves the mode
    plan2 = CompilePlan.from_dict(plan.to_dict())
    assert plan2.prefill.vision == "cg_consolidated_full"
    assert not plan2.validate(), plan2.validate()


def _mini_vision_full():
    """Random-weight stand-in with the REAL transformers smolvlm modules and
    the exact _VisionFullRegion forward shape used by the compiler branch."""
    from transformers.models.smolvlm.configuration_smolvlm import SmolVLMVisionConfig
    from transformers.models.smolvlm.modeling_smolvlm import (
        SmolVLMVisionEmbeddings, SmolVLMEncoder)
    from transformers.masking_utils import create_bidirectional_mask
    cfg = SmolVLMVisionConfig(num_channels=3, image_size=512, patch_size=16,
                              hidden_size=64, num_hidden_layers=2,
                              num_attention_heads=4, intermediate_size=128)
    cfg._attn_implementation = "sdpa"
    torch.manual_seed(0)

    class _VisionFullRegion(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embeddings = SmolVLMVisionEmbeddings(cfg).eval()
            self.encoder = SmolVLMEncoder(cfg).eval()
            self.post_layernorm = torch.nn.LayerNorm(
                cfg.hidden_size, eps=cfg.layer_norm_eps).eval()
            self.connector = torch.nn.Linear(64, 64)  # placeholder (shape-only)
            self.config = cfg

        def forward(self, pixel_values, patch_attention_mask):
            emb = self.embeddings(pixel_values=pixel_values,
                                  patch_attention_mask=patch_attention_mask)
            am = patch_attention_mask.view(emb.size(0), -1)
            am = create_bidirectional_mask(config=self.config, inputs_embeds=emb,
                                           attention_mask=am)
            out = self.encoder(inputs_embeds=emb, attention_mask=am)
            x = self.post_layernorm(out.last_hidden_state)
            return self.connector(x)

    pix = torch.randn(1, 3, 512, 512)
    mask = torch.ones(1, 32, 32, dtype=torch.bool)
    return _VisionFullRegion(), pix, mask


def test_vision_full_export_pass_pipeline():
    # prerequisite fact the workload specialization relies on: an all-ones mask
    # folds to None (bidirectional skip), so the traced encoder runs maskless.
    region, pix, mask = _mini_vision_full()
    with torch.inference_mode():
        ref = region(pix, mask)
    ep = te.export(region, (pix.clone(), mask.clone()), strict=False)
    gm = ep.module()
    n_ip = sum(1 for n in gm.graph.nodes if "index_put_" in str(n.target))
    assert n_ip == 1, f"expected exactly the position-id index_put_, got {n_ip}"

    p = get_pass("functionalize_index_put", {})
    legal, reason = p.is_legal(gm, {})
    assert legal, reason
    gm2, rep = p.apply(gm, {})
    assert sum(1 for n in gm2.graph.nodes
               if "index_put_" in str(n.target)) == 0
    assert rep.subgraphs_replaced == 1

    with torch.inference_mode():
        got = gm2(pix, mask)
    assert torch.equal(got, ref), "pass-rewritten graph must be bit-identical"

    # dynamo re-trace of the transformed graph (the torch.compile(gm) step):
    # aot_eager keeps it CPU/compiler-free while exercising the same tracing.
    cfn = torch.compile(gm2, backend="aot_eager")
    with torch.inference_mode():
        got2 = cfn(pix, mask)
    assert torch.equal(got2, ref), "dynamo re-trace must stay bit-identical"


if __name__ == "__main__":
    fails = 0
    names = ["test_plan_accepts_full_vision_mode",
             "test_vision_full_export_pass_pipeline"]
    for name in names:
        try:
            globals()[name]()
            print("PASS", name)
        except Exception as e:
            fails += 1
            print("FAIL", name, "->", repr(e))
    print(f"\n{len(names) - fails}/{len(names)} passed")
    sys.exit(1 if fails else 0)