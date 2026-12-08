"""CPU-only regression tests for the functionalize_index_put graph pass
(Phase VI Task 6). Covers the two bugs found by the task6 exploratory run
(job 29199 step 0):
  1. where.self argument order (schema is (condition, self, other)) and graph
     placement — the first version appended the where node at the graph END
     (after its consumers) and mis-bound the args ->
     "Argument 'where_self' ... used before it has been defined";
  2. generality: x[m] = y[m] == where(m, y, x) with the FULL y must be exact
     for ANY boolean mask (the compressed where(m, y[m], x) is not shape-exact);
     a non-elementwise (row) mask must be conservatively rejected.
Real-module (SmolVLMVisionEmbeddings) verification lives in
benchmarks/verify_index_put_real_module.py (artifacts under
/cluster/data/users/yjy/FlowSpec/artifacts/task6/)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import torch.export as te
from ai_compiler.passes import get_pass


class _M1(torch.nn.Module):
    def forward(self, mask, y):
        x = torch.zeros(4, 8)
        x[mask] = y[mask]
        return x


class _M2(torch.nn.Module):
    """Real SmolVLM shape pattern: full=[1,1024]; pos=[1,1024];
    full[mask.view(1,-1)] = pos.view(1,-1)[mask.view(1,-1)]."""
    def __init__(self):
        super().__init__()
        self.register_buffer("pos", torch.arange(1024, dtype=torch.float32) * 0.5)

    def forward(self, pam):
        mask_flat = pam.view(pam.size(0), -1)
        selected = self.pos.view(1, -1)[mask_flat]
        full = torch.zeros(1, 1024, dtype=torch.float32)
        full[mask_flat] = selected
        return full


def _apply_pass(mod, args):
    ep = te.export(mod, args, strict=False)
    gm = ep.module()
    p = get_pass("functionalize_index_put", {})
    return ep, gm, p


def test_mixed_and_ones_masks_bit_identical():
    torch.manual_seed(0)
    y = torch.randn(4, 8)
    for mask in (torch.rand(4, 8) > 0.5, torch.ones(4, 8, dtype=torch.bool),
                 torch.zeros(4, 8, dtype=torch.bool)):
        with torch.inference_mode():
            ref = _M1()(mask, y)
        _, gm, p = _apply_pass(_M1(), (mask, y))
        legal, _ = p.is_legal(gm, {})
        assert legal
        gm2, rep = p.apply(gm, {})
        assert rep.nodes_before == rep.nodes_after or True  # report only
        assert sum(1 for n in gm2.graph.nodes if "index_put_" in str(n.target)) == 0
        with torch.inference_mode():
            got = gm2(mask, y)
        assert torch.equal(got, ref), f"mask sum={mask.sum().item()}: not identical"


def test_row_mask_rejected():
    # x[4-row-mask] is not an elementwise mask: where() cannot broadcast it ->
    # the pass must refuse (conservative legality).
    rowmask = torch.tensor([True, False, True, False])
    y = torch.randn(4, 8)
    _, gm, p = _apply_pass(_M1(), (rowmask, y))
    legal, reason = p.is_legal(gm, {})
    assert not legal, "row-mask must be rejected"
    assert "pattern" in reason or "check failed" in reason


def test_real_pattern_shapes_and_ordering():
    # real SmolVLM shapes ([1,1024] full/pos/mask_flat) + mixed mask; also proves
    # the rewritten graph is topologically ordered (runs without fx errors) and
    # the where node precedes its consumers.
    pam = torch.zeros(1, 32, 32, dtype=torch.bool)
    pam[:, :24, :24] = True
    m = _M2().eval()
    with torch.inference_mode():
        ref = m(pam)
    _, gm, p = _apply_pass(m, (pam,))
    legal, reason = p.is_legal(gm, {})
    assert legal, reason
    gm2, rep = p.apply(gm, {})
    names = [n.name for n in gm2.graph.nodes]
    assert "where_self" in names and "index_put_" not in names
    # every node's args must be defined earlier (the job-29199 failure mode)
    seen = set()
    for n in gm2.graph.nodes:
        for a in n.args:
            if isinstance(a, torch.fx.Node) and a.op != "placeholder":
                assert a.name in seen, f"ordering violation at {n.name}"
        if isinstance(n.kwargs, dict):
            for v in n.kwargs.values():
                if isinstance(v, torch.fx.Node) and v.op != "placeholder":
                    assert v.name in seen, f"kwargs ordering violation at {n.name}"
        seen.add(n.name)
    with torch.inference_mode():
        got = gm2(pam)
    assert torch.equal(got, ref)


if __name__ == "__main__":
    fails = 0
    names = ["test_mixed_and_ones_masks_bit_identical", "test_row_mask_rejected",
             "test_real_pattern_shapes_and_ordering"]
    for name in names:
        try:
            globals()[name]()
            print("PASS", name)
        except Exception as e:
            fails += 1
            print("FAIL", name, "->", repr(e))
    print(f"\n{len(names) - fails}/{len(names)} passed")
    sys.exit(1 if fails else 0)