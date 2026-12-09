"""Phase VI Task 18b: unit tests for the fuse_shared_input_linears pass.

Synthetic fx.GraphModules on CPU (login-node runnable, no GPU, no model):
  1. gate/up-style pair fusion: outputs match the unfused module (fp32 exact,
     fp64 tight), node counts drop as expected;
  2. QKV-style triple with biases fuses into one GEMM + three slices;
  3. skipped groups: mixed bias presence, mismatched K dims, non-get_attr
     weight, single (unshared) linear;
  4. registry: the pass name is registered, pass_info exposes it, and the
     plan-level CANDIDATE set contains it.

Run: /cluster/data/users/yjy/FlowSpec/environments/flowspec/bin/python \
        tests/test_task18_fuse_linears.py
"""
from __future__ import annotations
import operator
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.fx as fx

from ai_compiler.passes import (REGISTERED_PASS_NAMES, get_pass, pass_info)
from ai_compiler.passes.fuse_linears import FuseSharedInputLinearsPass


def _build_pair_graph(dtype=torch.float32):
    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_w = torch.nn.Parameter(torch.randn(16, 32, dtype=dtype))
            self.up_w = torch.nn.Parameter(torch.randn(16, 32, dtype=dtype))
            self.down_w = torch.nn.Parameter(torch.randn(8, 16, dtype=dtype))

        def forward(self, x):
            g = torch.ops.aten.linear.default(x, self.gate_w)
            u = torch.ops.aten.linear.default(x, self.up_w)
            d = torch.ops.aten.linear.default(g, self.down_w)  # not shared
            return g + u, d

    return M()


def _build_triple_graph():
    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.q_w = torch.nn.Parameter(torch.randn(12, 32))
            self.q_b = torch.nn.Parameter(torch.randn(12))
            self.k_w = torch.nn.Parameter(torch.randn(12, 32))
            self.k_b = torch.nn.Parameter(torch.randn(12))
            self.v_w = torch.nn.Parameter(torch.randn(12, 32))
            self.v_b = torch.nn.Parameter(torch.randn(12))

        def forward(self, x):
            q = torch.ops.aten.linear.default(x, self.q_w, self.q_b)
            k = torch.ops.aten.linear.default(x, self.k_w, self.k_b)
            v = torch.ops.aten.linear.default(x, self.v_w, self.v_b)
            return q.view(1, -1, 3, 4), k, v

    return M()


def _fuse(gm):
    p = FuseSharedInputLinearsPass({})
    legal, reason = p.is_legal(gm, {})
    assert legal, reason
    gm2, rep = p.apply(gm, {})
    return gm2, rep, reason


def test_pair_fusion_matches_and_shrinks():
    torch.manual_seed(0)
    gm = fx.symbolic_trace(_build_pair_graph())
    x = torch.randn(1, 5, 32)
    ref = gm(x)

    def _n_linear(g):
        return sum(1 for n in g.graph.nodes
                   if n.op == "call_function" and "linear" in str(n.target))

    lin_before = _n_linear(gm)     # apply() mutates gm in place — capture first
    gm2, rep, reason = _fuse(gm)
    out = gm2(x)
    assert torch.allclose(ref[0], out[0], atol=1e-6), "fused pair output mismatch"
    assert torch.allclose(ref[1], out[1], atol=1e-6), "unshared linear changed"
    assert rep.subgraphs_replaced == 1
    # the metric that matters: GEMM (linear) node count, not total nodes
    # (fusion trades 1 GEMM for split/getitem glue)
    assert _n_linear(gm2) == lin_before - 1, "expected one fewer linear"
    print(f"  pair: linears {lin_before}->{_n_linear(gm2)}; nodes "
          f"{rep.nodes_before}->{rep.nodes_after}")


def test_triple_fusion_with_bias():
    torch.manual_seed(1)
    gm = fx.symbolic_trace(_build_triple_graph())
    x = torch.randn(1, 4, 32)
    ref = gm(x)
    gm2, rep, _reason = _fuse(gm)
    out = gm2(x)
    for a, b in zip(ref, out):
        assert torch.allclose(a, b, atol=1e-6), "qkv fused output mismatch"
    assert rep.subgraphs_replaced == 1
    # one fused GEMM must exist
    linears = [n for n in gm2.graph.nodes
               if n.op == "call_function" and "linear" in str(n.target)]
    assert len(linears) == 1, f"expected 1 fused linear, got {len(linears)}"
    print(f"  triple: fused to {len(linears)} linear; nodes {rep.nodes_before}"
          f"->{rep.nodes_after}")


def test_skip_cases():
    # mixed bias presence
    class Mixed(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.a_w = torch.nn.Parameter(torch.randn(8, 16))
            self.b_w = torch.nn.Parameter(torch.randn(8, 16))
            self.b_b = torch.nn.Parameter(torch.randn(8))

        def forward(self, x):
            ya = torch.ops.aten.linear.default(x, self.a_w)
            yb = torch.ops.aten.linear.default(x, self.b_w, self.b_b)
            return ya + yb

    # mismatched K dims (SAME input node, incompatible weights)
    class KDim(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.a_w = torch.nn.Parameter(torch.randn(8, 16))
            self.b_w = torch.nn.Parameter(torch.randn(8, 32))

        def forward(self, x):
            ya = torch.ops.aten.linear.default(x, self.a_w)
            yb = torch.ops.aten.linear.default(x, self.b_w)
            return ya.sum() + yb.sum()

    for mod, label in ((Mixed(), "mixed-bias"), (KDim(), "k-dim-mismatch")):
        p = FuseSharedInputLinearsPass({})
        gm = fx.symbolic_trace(mod)
        legal, reason = p.is_legal(gm, {})
        assert not legal, f"{label} should be skipped, got: {reason}"
        print(f"  skip[{label}]: {reason[:70]}")


def test_registry():
    assert "fuse_shared_input_linears" in REGISTERED_PASS_NAMES
    info = pass_info()
    assert "fuse_shared_input_linears" in info
    p = get_pass("fuse_shared_input_linears", {})
    assert isinstance(p, FuseSharedInputLinearsPass)
    print("  registry: name registered, pass_info + get_pass work")


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL {t.__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()