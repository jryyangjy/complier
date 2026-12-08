"""CPU-only tests for Phase VI Task 1: real loop-invariant analysis (use-def),
per-request LICM pass (explicit tensor inputs, preheader pre_gms), redundant-cast
elimination and CSE. Runs on the login node (real torch CPU, synthetic FX graphs)."""
import sys
import types
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
_rs = types.ModuleType("run_smolvla")
_rs.build_batch = None
sys.modules.setdefault("run_smolvla", _rs)

import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F

from ai_compiler.fx_ir.loop_structure import classify, transitive_deps
from ai_compiler.passes.per_request_licm import PerRequestLicmPass
from ai_compiler.passes.redundant_cast_elimination import RedundantCastEliminationPass
from ai_compiler.passes.common_subexpression_elimination import (
    CommonSubexpressionEliminationPass)


def _fake(dtype=torch.float32, shape=(4,)):
    return SimpleNamespace(dtype=dtype, shape=shape)


def _bind_dotted(base, dotted, tensor):
    """Create the nested module hierarchy so getattr(base, dotted) resolves to
    nn.Parameter(tensor) — mirrors how exported SmolVLA graphs address expert weights."""
    parts = dotted.split(".")
    obj = base
    for p in parts[:-1]:
        nxt = getattr(obj, p, None)
        if not isinstance(nxt, nn.Module):
            nxt = nn.Module()
            setattr(obj, p, nxt)
        obj = nxt
    setattr(obj, parts[-1], nn.Parameter(tensor))


# --------------------------------------------------------------- 1.2 dependency analysis
def test_loop_structure_classify():
    root = nn.Module()
    root.register_buffer("weight", torch.randn(4))
    root.register_buffer("pfx_const", torch.randn(4))
    g = fx.Graph()
    a = g.placeholder("a")                          # loop-carried
    w = g.create_node("get_attr", "weight")         # frozen weight
    c = g.create_node("get_attr", "pfx_const")      # per-request prefix constant
    y = g.create_node("call_function", torch.add, (a, w))
    z = g.create_node("call_function", torch.mul, (c, w))
    out = g.create_node("call_function", torch.add, (y, z))
    g.output(out)
    gm = fx.GraphModule(root, g, "T")
    # fx names nodes after their target: add=y, mul=z, add_1=out
    y, z, out = "add", "mul", "add_1"

    cls = classify(gm, {"a"})
    assert z in cls["invariant"] and y not in cls["invariant"]
    assert y in cls["per_iter"] and out in cls["per_iter"]

    # with the prefix known as a request source, z is a request-dependent invariant
    cls2 = classify(gm, {"a"}, {"pfx_const"})
    assert cls2["request_dep_invariants"].get(z) == {"pfx_const"}

    # transitive deps from out reach everything; from z only its own chain
    assert transitive_deps(gm, [out]) >= {"a", "weight", "pfx_const", y, z}
    assert transitive_deps(gm, [z]) == {z, "pfx_const", "weight"}


def test_side_effect_nodes_are_never_hoisted():
    root = nn.Module()
    root.register_buffer("weight", torch.randn(4))
    root.register_buffer("pfx_const", torch.randn(4))
    g = fx.Graph()
    c = g.create_node("get_attr", "pfx_const")
    w = g.create_node("get_attr", "weight")
    prod = g.create_node("call_function", torch.mul, (c, w))
    mut = g.create_node("call_method", "copy_", (prod, w))   # in-place mutation
    g.output(mut)
    gm = fx.GraphModule(root, g, "T")
    cls = classify(gm, set())
    assert mut.name in cls["per_iter"] and "side-effect" in cls["reasons"][mut.name]
    assert prod.name in cls["per_iter"], "purity must flow backwards through users"


# --------------------------------------------------------------- 1.3 per-request LICM
def _synthetic_licm_graph():
    """Denoise-step-like graph: 4 layers, cross = {1,3} (every 2nd), each cross layer
    has a k and v chain  prefix -> transpose -> reshape -> linear(w) -> view, feeding a
    consumer that also uses x_t. Layer 0's prefix constant is used directly (promotion
    test)."""
    torch.manual_seed(0)
    layers = {}
    pk = {li: torch.randn(1, 2, 4, 3) for li in range(4)}
    pv = {li: torch.randn(1, 2, 4, 3) for li in (1, 3)}
    ws = {(li, tag): torch.randn(6, 6) for li in (1, 3) for tag in ("k", "v")}
    xt = torch.randn(1, 4, 6)

    g = fx.Graph()
    xtn = g.placeholder("xt")
    attr_names = {}
    for li in range(4):
        attr_names[(li, "k")] = f"pkv_pfx_{li}_k"
    for li in (1, 3):
        attr_names[(li, "v")] = f"pkv_pfx_{li}_v"
    pfx_nodes = {(li, tag): g.create_node("get_attr", attr_names[(li, tag)])
                 for (li, tag) in attr_names}
    wnodes = {}
    sinks = []
    for li in (1, 3):
        for tag in ("k", "v"):
            wname = (f"_model.vlm_with_expert.lm_expert.layers.{li}"
                     f".self_attn.{tag}_proj.weight")
            wnodes[(li, tag)] = g.create_node("get_attr", wname)
            p = pfx_nodes[(li, tag)]
            tr = g.create_node("call_function", torch.transpose, (p, 1, 2))
            rs = g.create_node("call_function", torch.reshape, (tr, (1, 4, -1)))
            lin = g.create_node("call_function", F.linear, (rs, wnodes[(li, tag)]))
            V = g.create_node("call_function", torch.reshape, (lin, (1, 4, 6)))
            sinks.append(g.create_node("call_function", torch.add, (V, xtn)))
    # layer-0 prefix used directly in the body (must be promoted to an input)
    p0sum = g.create_node("call_function", torch.sum, (pfx_nodes[(0, "k")],))
    out = g.create_node("call_function", torch.add, (sinks[0], p0sum))
    for s in sinks[1:]:
        out = g.create_node("call_function", torch.add, (out, s))
    g.output(out)

    root = nn.Module()
    for (li, tag), vname in attr_names.items():
        root.register_buffer(vname, (pk[li] if tag == "k" else pv[li]))
    for (li, tag), w in ws.items():
        _bind_dotted(root, f"_model.vlm_with_expert.lm_expert.layers.{li}"
                           f".self_attn.{tag}_proj.weight", w)
    gm = fx.GraphModule(root, g, "SynStep")

    model = SimpleNamespace(vlm_with_expert=SimpleNamespace(
        num_vlm_layers=4, self_attn_every_n_layers=2))
    ctx = {"model": model, "prefix_k_by_layer": pk, "prefix_v_by_layer": pv}
    return gm, ctx, {"pk": pk, "pv": pv, "ws": ws, "xt": xt}


def test_per_request_licm_legal_and_rewrites():
    gm, ctx, ref = _synthetic_licm_graph()
    p = PerRequestLicmPass(ctx)
    legal, reason = p.is_legal(gm, ctx)
    assert legal, reason
    assert "4 hoist chains" in reason, reason

    gm2, rep = p.apply(gm, ctx)
    # no stale export input-spec plumbing may survive the rewrite
    assert getattr(gm2, "_in_spec", None) is None
    assert getattr(gm2, "_out_spec", None) is None
    assert not any(getattr(h, "__name__", "") == "_check_input_constraints_pre_hook"
                   for h in gm2._forward_pre_hooks.values())
    licm = ctx["licm"]
    assert licm["hoist_order"] == [(1, "k"), (1, "v"), (3, "k"), (3, "v")]
    assert (0, "k") in licm["prefix_order"]
    # new signature: x_t placeholder + promoted prefix inputs + hoisted outputs
    ph = [n.name for n in gm2.graph.nodes if n.op == "placeholder"]
    assert "xt" in ph
    for name in ("pfx_0_k", "pfx_1_k", "pfx_1_v", "h_1_k", "h_3_v"):
        assert name in ph, (name, ph)
    # NO per-request constant may remain in the loop-body graph
    banned = {f"pkv_pfx_{li}_{t}" for li in range(4) for t in ("k", "v")}
    for n in gm2.graph.nodes:
        if n.op == "get_attr":
            assert n.target not in banned, n.target
    # DCE kept: no dead nodes
    gm2.graph.eliminate_dead_code()
    assert rep.nodes_after <= rep.nodes_before


def test_per_request_licm_preheader_numerics():
    gm, ctx, ref = _synthetic_licm_graph()
    p = PerRequestLicmPass(ctx)
    assert p.is_legal(gm, ctx)[0]
    gm2, _ = p.apply(gm, ctx)
    licm = ctx["licm"]
    with torch.no_grad():
        for (li, tag), pre in licm["pre_gms"].items():
            w = ref["ws"][(li, tag)]
            # Feed a tensor DIFFERENT from the one baked at capture time: the preheader
            # must project its per-request INPUT. A preheader that accidentally baked the
            # prefix as a buffer would ignore this input and return the stale projection,
            # which is exactly the regression this guards against.
            src = torch.randn_like(ref["pk"][li] if tag == "k" else ref["pv"][li])
            got = pre(src)
            expect = F.linear(src.transpose(1, 2).reshape(1, 4, -1), w).reshape(1, 4, 6)
            assert torch.equal(got, expect), f"preheader mismatch at {(li, tag)}"


def test_per_request_licm_rejects_wrong_prefix_binding():
    """The dependency check must reject a chain whose prefix source is the WRONG
    (layer, k/v) tensor even when the name-based hint matches."""
    gm, ctx, ref = _synthetic_licm_graph()
    # swap the k and v prefix values for layer 1 -> chain (1,k) now consumes a v tensor
    ctx["prefix_k_by_layer"] = dict(ctx["prefix_k_by_layer"])
    ctx["prefix_k_by_layer"][1] = ref["pv"][1]
    p = PerRequestLicmPass(ctx)
    legal, reason = p.is_legal(gm, ctx)
    assert legal and "1 seeds rejected" in reason or not legal
    # chains for layer 1 k must be gone (or the whole pass illegal)
    if legal:
        p.apply(gm, ctx)
        assert (1, "k") not in ctx["licm"]["hoist_order"]


def test_per_request_licm_needs_model_and_prefix():
    p = PerRequestLicmPass({})
    ok, reason = p.is_legal(fx.GraphModule(nn.Module(), fx.Graph(), "E"), {})
    assert not ok and "model" in reason


def test_per_request_licm_exported_module_signature_grows():
    """Regression for the Task 1.5 GPU blocker: on a REAL torch.export module the
    forward is generated from the pinned _PyTreeCodeGen, so an in-place mutation that
    adds placeholders must also rebuild the codegen or recompile() never grows the
    signature ("forward() takes N args but M were given"). Promotion-only arm keeps
    this free of the model-specific chain-seed machinery. Uses the CPU login node."""
    torch.manual_seed(0)
    pfx = torch.randn(2, 8)

    class Step(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("pfx_const", pfx.clone())   # per-request constant
            self.w = nn.Parameter(torch.randn(8, 8))

        def forward(self, xt, t):
            return F.linear(xt, self.w) * t + self.pfx_const

    xt = torch.randn(2, 8); t = torch.randn(2, 8)
    ep = torch.export.export(Step(), (xt, t), strict=False)
    gm = ep.module()
    assert type(gm.graph._codegen).__name__ == "_PyTreeCodeGen"
    assert [n.name for n in gm.graph.nodes if n.op == "placeholder"] == ["xt", "t"]

    ctx = {"model": SimpleNamespace(),
           "prefix_k_by_layer": {0: pfx},
           "prefix_v_by_layer": {0: torch.randn(2, 8)},   # non-empty; no matching attr
           "licm_hoist_chains": False}
    p = PerRequestLicmPass(ctx)
    legal, reason = p.is_legal(gm, ctx)
    assert legal, reason
    gm2, _ = p.apply(gm, ctx)

    # signature grew: original loop vars first, then the promoted prefix input
    assert [n.name for n in gm2.graph.nodes if n.op == "placeholder"] == \
        ["xt", "t", "pfx_0_k"]
    assert gm2._in_spec.children_specs[0].num_children == 3
    assert not any(getattr(h, "__name__", "") == "_check_input_constraints_pre_hook"
                   for h in gm2._forward_pre_hooks.values())

    # callable with the new signature and numerically exact vs the promoted input
    pfx_new = torch.randn(2, 8)
    with torch.no_grad():
        out = gm2(xt, t, pfx_new)
    w = next(gm2.parameters())
    ref = F.linear(xt, w) * t + pfx_new
    assert torch.allclose(out, ref, atol=1e-5), (out - ref).abs().max().item()


# --------------------------------------------------------------- 1.4 extra real passes
def test_redundant_cast_elimination():
    root = nn.Module()
    g = fx.Graph()
    ATEN_TO = torch.ops.aten.to.dtype
    x = g.placeholder("x")
    m1 = g.create_node("call_function", torch.mul, (x, 2.0))
    m1.meta["val"] = _fake(torch.float32)
    c1 = g.create_node("call_function", ATEN_TO, (m1,), {"dtype": torch.float32})
    c1.meta["val"] = _fake(torch.float32)
    c2 = g.create_node("call_function", ATEN_TO, (c1,), {"dtype": torch.float64})
    c2.meta["val"] = _fake(torch.float64)
    g.output(c2)
    gm = fx.GraphModule(root, g, "C")

    p = RedundantCastEliminationPass({})
    legal, reason = p.is_legal(gm, {})
    assert legal and "1/2" in reason, reason
    gm2, rep = p.apply(gm, {})
    assert rep.subgraphs_replaced == 1 and rep.nodes_after < rep.nodes_before
    remaining = [n for n in gm2.graph.nodes if n.op == "call_function"]
    assert len(remaining) == 2          # mul + the genuine float64 cast


def test_redundant_cast_elimination_noop_when_all_genuine():
    root = nn.Module()
    g = fx.Graph()
    x = g.placeholder("x")
    x.meta["val"] = _fake(torch.float32)
    c1 = g.create_node("call_function", torch.ops.aten.to.dtype, (x,),
                       {"dtype": torch.float64})
    c1.meta["val"] = _fake(torch.float64)
    g.output(c1)
    gm = fx.GraphModule(root, g, "C")
    ok, reason = RedundantCastEliminationPass({}).is_legal(gm, {})
    assert not ok and "none removable" in reason


def test_cse_merges_identical_computations():
    root = nn.Module()
    g = fx.Graph()
    x = g.placeholder("x")
    one = g.create_node("call_function", torch.mul, (x, 1.0))
    two = g.create_node("call_function", torch.mul, (x, 1.0))   # identical duplicate
    s = g.create_node("call_function", torch.add, (one, two))
    g.output(s)
    gm = fx.GraphModule(root, g, "C")

    p = CommonSubexpressionEliminationPass({})
    legal, reason = p.is_legal(gm, {})
    assert legal and "1 duplicate" in reason, reason
    gm2, rep = p.apply(gm, {})
    assert rep.subgraphs_replaced == 1
    adds = [n for n in gm2.graph.nodes if n.op == "call_function"]
    assert len(adds) == 2               # one mul + the add
    # the add must now consume the SAME node twice
    add = adds[-1]
    assert add.args[0] is add.args[1]


def test_cse_no_duplicates():
    root = nn.Module()
    g = fx.Graph()
    x = g.placeholder("x")
    a = g.create_node("call_function", torch.mul, (x, 1.0))
    b = g.create_node("call_function", torch.mul, (x, 2.0))
    g.output(g.create_node("call_function", torch.add, (a, b)))
    gm = fx.GraphModule(root, g, "C")
    ok, reason = CommonSubexpressionEliminationPass({}).is_legal(gm, {})
    assert not ok and "no mergeable" in reason


if __name__ == "__main__":
    fails = 0
    names = ["test_loop_structure_classify", "test_side_effect_nodes_are_never_hoisted",
             "test_per_request_licm_legal_and_rewrites",
             "test_per_request_licm_preheader_numerics",
             "test_per_request_licm_rejects_wrong_prefix_binding",
             "test_per_request_licm_needs_model_and_prefix",
             "test_per_request_licm_exported_module_signature_grows",
             "test_redundant_cast_elimination",
             "test_redundant_cast_elimination_noop_when_all_genuine",
             "test_cse_merges_identical_computations", "test_cse_no_duplicates"]
    for name in names:
        try:
            globals()[name](); print("PASS", name)
        except Exception as e:
            fails += 1; print("FAIL", name, "->", repr(e))
    print(f"\n{len(names) - fails}/{len(names)} passed")
    sys.exit(1 if fails else 0)