#!/usr/bin/env python
"""CPU-only regression for functionalize_index_put (job 29199 step-0 bug:
'Argument where_self of Node embedding was used before it has been defined').

Two cases:
  1. synthetic x = zeros; x[m] = y[m] with a MIXED mask (not all-True) — the
     rewrite where(m, y, x) must be exact for any mask;
  2. the real SmolVLMVisionEmbeddings shape pattern: full=[1,1024],
     index = reshape[view(mask)], index_put_(full, [view(mask)], index).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import torch.export as te
from ai_compiler.passes import get_pass


class M1(torch.nn.Module):
    def forward(self, mask, y):
        x = torch.zeros(4, 8)
        x[mask] = y[mask]
        return x


class M2(torch.nn.Module):
    """Real-pattern: position_ids full[1,1024]; pos = bucketize-ish [1,1024];
    full[mask.view(1,-1)] = pos[mask.view(1,-1)]."""
    def __init__(self):
        super().__init__()
        self.register_buffer("pos", torch.arange(1024, dtype=torch.float32).reshape(1, 1024) * 0.5)

    def forward(self, patch_attention_mask):
        # patch_attention_mask: [B, h, w] bool
        pos = self.pos
        mask_flat = patch_attention_mask.view(patch_attention_mask.size(0), -1)
        selected = pos.view(1, -1)[mask_flat]          # [num_true]
        full = torch.zeros(1, 1024, dtype=torch.float32)
        full[mask_flat] = selected                      # the index_put_ pattern
        return full


def run_case(name, mod, args, ref_args):
    with torch.inference_mode():
        ref = mod(*ref_args)
    ep = te.export(mod, args, strict=False)
    gm = ep.module()
    p = get_pass("functionalize_index_put", {})
    legal, reason = p.is_legal(gm, {})
    assert legal, f"{name}: pass rejected: {reason}"
    gm2, rep = p.apply(gm, {})
    n_ip_after = sum(1 for n in gm2.graph.nodes if "index_put_" in str(n.target))
    assert n_ip_after == 0, f"{name}: index_put_ survived"
    with torch.inference_mode():
        got = gm2(*args)
    md = (got.float() - ref.float()).abs().max().item()
    ok = torch.equal(got, ref)
    print(f"[{name}] legal={legal} nodes {rep.nodes_before}->{rep.nodes_after} "
          f"max_abs={md} bit_identical={ok}")
    assert md == 0.0, f"{name}: max_abs={md}"
    return gm2


def main():
    torch.manual_seed(0)
    # case 0 (negative): ROW mask [4] against x [4,8] is not elementwise —
    # the pass must conservatively REFUSE (where() cannot broadcast it).
    rowmask = torch.tensor([True, False, True, False])
    y0 = torch.randn(4, 8)
    with torch.inference_mode():
        M1()(rowmask, y0)  # eager works fine (row selection)
    ep = te.export(M1(), (rowmask, y0), strict=False)
    p = get_pass("functionalize_index_put", {})
    legal, reason = p.is_legal(ep.module(), {})
    assert not legal, "row-mask case must be rejected"
    print(f"[row-mask-negative] correctly rejected: {reason[:80]}")
    # case 1: MIXED elementwise mask [4,8] (half True) — generality beyond all-ones
    mask = torch.rand(4, 8) > 0.5
    y = torch.randn(4, 8)
    run_case("mixed-mask", M1(), (mask, y), (mask, y))
    # case 1b: all-ones mask (the benchmark workload case)
    mask_ones = torch.ones(4, 8, dtype=torch.bool)
    run_case("all-ones-mask", M1(), (mask_ones, y), (mask_ones, y))
    # case 2: real SmolVLM shape pattern, mask [1,32,32] mixed
    pam = torch.zeros(1, 32, 32, dtype=torch.bool)
    pam[:, :16, :] = True                                # mixed mask
    gm2 = run_case("real-pattern-mixed", M2(), (pam,), (pam,))
    print(gm2.code)
    # case 2b: real-pattern all-ones (exact benchmark input)
    pam_ones = torch.ones(1, 32, 32, dtype=torch.bool)
    run_case("real-pattern-ones", M2(), (pam_ones,), (pam_ones,))
    print("\nALL CASES PASS")


if __name__ == "__main__":
    main()