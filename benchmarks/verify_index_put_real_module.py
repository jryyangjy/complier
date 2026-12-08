#!/usr/bin/env python
"""CPU-only verification of functionalize_index_put on the REAL
SmolVLMVisionEmbeddings class (random weights; structure identical to the
checkpoint: num_channels=3, image_size=512, patch_size=16 -> 32x32=1024 patches,
position_embedding 1024 rows). Mirrors the task6 step-0 demo without GPU.

Checks: export -> is_legal -> apply -> IR dump -> numerics vs eager on
(a) the benchmark all-ones mask and (b) a MIXED mask (NaViT padding case),
plus the before/after IR files under artifacts/task6/.
"""
import json
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import torch.export as te
from ai_compiler.passes import get_pass


def _artifacts_root():
    return Path(os.environ.get(
        "FLOWSPEC_ARTIFACTS", "/cluster/data/users/yjy/FlowSpec/artifacts"))


def main():
    from transformers.models.smolvlm.configuration_smolvlm import SmolVLMVisionConfig
    from transformers.models.smolvlm.modeling_smolvlm import SmolVLMVisionEmbeddings
    cfg = SmolVLMVisionConfig(num_channels=3, image_size=512, patch_size=16,
                              hidden_size=512, num_hidden_layers=0)
    torch.manual_seed(0)
    emb = SmolVLMVisionEmbeddings(cfg).eval()
    B, C, H, W = 1, 3, 512, 512
    pix = torch.randn(B, C, H, W, dtype=torch.float32)
    mask_ones = torch.ones(B, H // 16, W // 16, dtype=torch.bool)
    mask_mixed = torch.zeros(B, H // 16, W // 16, dtype=torch.bool)
    mask_mixed[:, :24, :24] = True                     # NaViT-style padding case

    rec = {"module": type(emb).__name__, "hidden_size": cfg.hidden_size,
           "num_patches": emb.num_patches,
           "num_positions": emb.num_positions}
    adir = _artifacts_root() / "task6"
    adir.mkdir(parents=True, exist_ok=True)

    ep = te.export(emb, (pix, mask_ones), strict=False)
    gm = ep.module()
    before = gm.code
    (adir / "index_put_before.py").write_text(before)
    rec["index_put_nodes_before"] = sum(
        1 for n in gm.graph.nodes if "index_put_" in str(n.target))
    p = get_pass("functionalize_index_put", {})
    legal, reason = p.is_legal(gm, {})
    rec["legal"] = legal
    rec["legality_reason"] = reason
    assert legal, reason
    gm2, rep = p.apply(gm, {})
    after = gm2.code
    (adir / "index_put_after.py").write_text(after)
    rec["pass_report"] = rep.to_dict()
    rec["index_put_nodes_after"] = sum(
        1 for n in gm2.graph.nodes if "index_put_" in str(n.target))
    assert rec["index_put_nodes_after"] == 0

    for tag, mask in (("all_ones", mask_ones), ("mixed", mask_mixed)):
        with torch.inference_mode():
            ref = emb(pixel_values=pix, patch_attention_mask=mask)
            got = gm2(pix, mask)
        md = (got.float() - ref.float()).abs().max().item()
        rec[f"max_abs_vs_eager_{tag}"] = md
        rec[f"bit_identical_{tag}"] = bool(torch.equal(got, ref))
        print(f"[{tag}] max_abs={md} bit_identical={rec[f'bit_identical_{tag}']}")
        assert md == 0.0, f"{tag}: max_abs={md}"

    rec["ir_dir"] = str(adir)
    (adir / "index_put_real_module_report.json").write_text(json.dumps(rec, indent=2))
    print(json.dumps({k: v for k, v in rec.items() if k != "pass_report"}, indent=1))
    print("REAL-MODULE VERIFICATION PASS")


if __name__ == "__main__":
    main()