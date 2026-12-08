"""CPU-only regression tests for Phase VI Task 12 (prefill-phase compile
strategies):

  1. plan validation accepts the new scope "embed_export" (PREFILL_SCOPES
     membership + CompilePlan round-trip) and both Task-12 arm configs
     (Arm A: scope=full + mode=default + vision=off; Arm B: scope=
     embed_export + mode=reduce-overhead + vision=off); unknown scopes are
     still rejected; the two arms get distinct execution fingerprints.
  2. the export -> functionalize_index_put -> re-trace pipeline is feasible
     on an embed_prefix-SHAPED module (per-image loop + bool-mask index_put_
     position scatter + language/state embeddings -> (embs, pad_masks,
     att_masks) 3-tuple): the graph carries the index_put_, the pass rewrites
     it, the transformed graph is bit-identical to eager — both called
     directly and re-traced through dynamo (backend="aot_eager"), the same
     tracing step torch.compile(gm, mode="reduce-overhead") performs on GPU.

The GPU-side behavior (export of the REAL embed_prefix with its captured call
args, stream capture, E2E paired timing) is measured by
benchmarks/task12_prefill.py; this file locks in the CPU-provable
prerequisites so a torch/transformers upgrade that breaks exportability or
the pass pattern fails loudly here first."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import torch.export as te
from ai_compiler.plan import CompilePlan, PREFILL_SCOPES
from ai_compiler.passes import get_pass


def _plan(scope, mode, vision="off"):
    return CompilePlan.from_dict({
        "graph_passes": ["per_request_licm"],
        "prefill": {"compile": True, "mode": mode, "scope": scope,
                    "vision": vision},
        "denoise": {"compile": True, "mode": "reduce-overhead", "cudagraph": True,
                    "granularity": 1, "cudagraph_scope": "per-unit"},
        "cache": "static_cache", "kernel_tier": "default", "source": "rules"})


def test_plan_accepts_embed_export_scope():
    assert "embed_export" in PREFILL_SCOPES
    plan_b = _plan("embed_export", "reduce-overhead")
    assert plan_b.prefill.scope == "embed_export"
    problems = plan_b.validate()
    assert not problems, problems
    plan_b2 = CompilePlan.from_dict(plan_b.to_dict())
    assert plan_b2.prefill.scope == "embed_export"
    assert not plan_b2.validate(), plan_b2.validate()
    # Arm A config (whole-prefill inductor, no CG) validates too
    plan_a = _plan("full", "default")
    assert not plan_a.validate(), plan_a.validate()
    # unknown scopes still rejected
    bad = _plan("embed_export_typo", "default")
    assert any("prefill.scope" in p for p in bad.validate())
    # the two arms execute different programs -> distinct fingerprints
    assert plan_a.execution_fingerprint() != plan_b.execution_fingerprint()


class _MiniEmbed(torch.nn.Module):
    """embed_prefix SHAPE: per-image loop + bool-mask index_put_ position
    scatter + language/state embeddings -> (embs, pad_masks, att_masks)."""
    def __init__(self):
        super().__init__()
        self.img_proj = torch.nn.Linear(16, 64)
        self.lang_emb = torch.nn.Embedding(32, 64)
        self.state_proj = torch.nn.Linear(8, 64)

    def forward(self, images, img_masks, lang_tokens, lang_masks, state):
        embs, pad_masks, att_masks = [], [], []
        for img, m in zip(images, img_masks):
            B, N = img.shape[0], img.shape[1]
            # the pass-accepted pattern: x[bool_mask] = y[bool_mask]
            pos = torch.zeros(B, N, dtype=torch.long)
            vals = torch.arange(N, dtype=torch.long).expand(B, -1)
            pos[m] = vals[m]  # aten.index_put_
            embs.append(self.img_proj(img.float()))
            # downstream use of the scattered tensor keeps it alive in the graph
            pad_masks.append((pos < N).all(dim=1, keepdim=True).expand(B, N))
            att_masks += [1] * N
        le = self.lang_emb(lang_tokens)
        embs.append(le)
        pad_masks.append(lang_masks)
        att_masks += [1] * lang_tokens.shape[1]
        se = self.state_proj(state.float())
        if se.ndim == 2:
            se = se[:, None, :]
        embs.append(se)
        pad_masks.append(torch.ones(se.shape[0], se.shape[1], dtype=torch.bool))
        att_masks += [1] * se.shape[1]
        embs = torch.cat(embs, dim=1)
        pad_masks = torch.cat(pad_masks, dim=1)
        am = torch.tensor(att_masks, dtype=torch.bool,
                          device=embs.device)[None, :]
        am = am.expand(embs.shape[0], -1)
        return embs, pad_masks, am


def _mini_inputs():
    g = torch.Generator().manual_seed(7)
    images = [torch.randn(1, 4, 16, generator=g).to(torch.bfloat16)]
    img_masks = [torch.ones(1, 4, dtype=torch.bool)]
    lang_tokens = torch.randint(0, 32, (1, 5), generator=g)
    lang_masks = torch.ones(1, 5, dtype=torch.bool)
    state = torch.randn(1, 8, generator=g).to(torch.bfloat16)
    return images, img_masks, lang_tokens, lang_masks, state


def test_embed_prefix_shape_export_pass_pipeline():
    torch.manual_seed(0)
    m = _MiniEmbed().eval()
    args = _mini_inputs()
    with torch.inference_mode():
        ref = m(*args)

    ep = te.export(m, args, strict=False)
    gm = ep.module()
    n_ip = sum(1 for n in gm.graph.nodes if "index_put_" in str(n.target))
    assert n_ip >= 1, "mini embed must carry the index_put_ scatter"

    p = get_pass("functionalize_index_put", {})
    legal, reason = p.is_legal(gm, {})
    assert legal, reason
    gm2, rep = p.apply(gm, {})
    assert sum(1 for n in gm2.graph.nodes
               if "index_put_" in str(n.target)) == 0
    assert rep.subgraphs_replaced == n_ip

    with torch.inference_mode():
        got = gm2(*args)
    for a, b in zip(got, ref):
        assert torch.equal(a, b), "pass-rewritten graph must be bit-identical"

    # dynamo re-trace of the transformed graph (the torch.compile(gm) step)
    cfn = torch.compile(gm2, backend="aot_eager")
    with torch.inference_mode():
        got2 = cfn(*args)
    for a, b in zip(got2, ref):
        assert torch.equal(a, b), "dynamo re-trace must stay bit-identical"


if __name__ == "__main__":
    fails = 0
    names = ["test_plan_accepts_embed_export_scope",
             "test_embed_prefix_shape_export_pass_pipeline"]
    for name in names:
        try:
            globals()[name]()
            print("PASS", name)
        except Exception as e:
            fails += 1
            print("FAIL", name, "->", repr(e))
    print(f"\n{len(names) - fails}/{len(names)} passed")
    sys.exit(1 if fails else 0)