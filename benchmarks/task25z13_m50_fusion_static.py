"""Task 25z13 — M=50 denoise GEMM fusion-opportunity STATIC probe (B=1).

Task 25b (§10.34): max-autotune replaces only 160 of the 704 M=50 wmma
launches — the o_proj family — with a triton_tem_fused mm+view/permute
template (~2x/launch, median -0.84ms wall), leaving 544 wmma (down/QKV/
q/gate_up, ~3.25ms) as the largest residual M=50 mass. The o_proj template
NAME encodes mm+permute+view => o_proj has a permute/view consumer that
Inductor fuses into the GEMM template. Task 25z12 (§10.41) proved the
isolated per-shape microbenchmark is a dead end (dispatch-overhead
confounded, no in-graph fusion), and runtime kernel->source attribution is
structurally broken under CUDA graphs (Task 19/25: 0.6% External-id join).

So this probe answers the fusion-opportunity question STATICALLY (the
Task-25 precedent): reproduce the best-system denoise IR path EXACTLY as
execute_plan does (static cache -> tf32 high -> bf16 QK^T attention swap ->
_capture_ir -> per_request_licm), then for EVERY M=50 bf16 GEMM node walk
its CONSUMER chain (up to 2 levels) and classify the post-GEMM ops:

  view      (view/permute/reshape/transpose/slice/split/chunk/...) =
            fusible into a GEMM epilogue/template — the o_proj pattern;
  elem      (silu/gelu/mul/add/...)                                =
            epilogue-fusible elementwise;
  gemm      (mm/addmm/bmm/matmul/linear)                           = a hard
            kernel boundary (NOT fusible into this GEMM);
  ctrl/other.

Readout: which M=50 GEMM module families carry view-like / elementwise
consumers (fusion opportunities Inductor's max-autotune may have missed =>
actionable levers) versus which sit immediately at a GEMM boundary
(already at the fusion limit => the residual wmma mass is structural).
This grounds the remaining-544 optimization decision WITHOUT a confounded
microbenchmark, and is the static complement to Task 25b's runtime census.

Read-only diagnostic: no timing, no correctness gate, no optimization code.
B=1 = the M=50 protocol (denoise linear GEMM M = B*50).
Output: results/task25z13_m50_fusion_static_{tag}.json
"""
from __future__ import annotations
import argparse, json, re, sys
from collections import Counter, defaultdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import torch
import torch.fx as fx
from p2_multilevel import load_policy
from run_smolvla import build_batch
from ai_compiler.compiler import _capture_ir
from ai_compiler.passes import get_pass
from ai_compiler.passes.static_cache import install_static_cache
from ai_compiler.attention import install_attention_qk_dtype
import task25_denoise_census as t25

ROOT = Path(__file__).resolve().parents[1]

_VIEW_LIKE = {"view", "permute", "reshape", "transpose", "t", "slice",
              "split", "chunk", "unsqueeze", "squeeze", "expand", "alias",
              "detach", "contiguous", "as_strided"}
# add_ = in-place residual add (o_proj/down_proj output -> residual stream);
# it is an epilogue-fusible elementwise op, so it must count (v1 missed it
# because only the non-in-place "add" was listed => o_proj/down_proj looked
# consumer-free). clone/to/_assert_tensor_metadata are memory/metadata ops,
# not arithmetic fusion targets, and stay in "other".
_ELEMENTWISE = {"silu", "gelu", "mul", "add", "add_", "sub", "div",
                "sigmoid", "tanh", "relu", "neg", "exp", "clamp", "where",
                "masked_fill", "rsub", "reciprocal", "sqrt", "abs"}
_GEMM = {"mm", "addmm", "bmm", "matmul", "linear"}
# Captured-graph targets are torch.ops.<ns>.<op>[.<overload>] (e.g.
# torch.ops.aten.view.default) or aten.<op>[.<overload>]; the op NAME is
# the segment before the overload, NOT the last segment. (Task 25z13 v1
# bug: parts[-1] returned the "default" overload => EVERY consumer was
# misclassified as other:default, masking the real fusion opportunities.)
_ATEN_OP_RE = re.compile(
    r"^(?:torch\.ops\.)?(?:aten|prims)\.([A-Za-z_][A-Za-z0-9_]*)")


def _base_op(target):
    s = str(target)
    m = _ATEN_OP_RE.match(s)
    if m:
        return m.group(1)
    parts = s.split(".")
    return parts[-1] if parts else s


def _classify(node):
    op = node.op
    if op == "placeholder":
        return "placeholder"
    if op == "output":
        return "output"
    if op == "get_attr":
        return "attr"
    if op == "call_module":
        return "module"
    if op == "call_function":
        b = _base_op(node.target)
        if b in _VIEW_LIKE:
            return "view"
        if b in _GEMM:
            return "gemm"
        if b in _ELEMENTWISE:
            return "elem"
        return "other:" + b
    if op == "getitem":
        return "getitem"
    return "other:" + str(op)


def _walk(node, depth=2):
    """BFS consumers up to `depth`: list of (rel_depth, class, basename)."""
    out, seen = [], {node.name}
    frontier = [(node, 0)]
    while frontier:
        cur, d = frontier.pop(0)
        if d >= depth:
            continue
        for u in cur.users:
            if u.name in seen:
                continue
            seen.add(u.name)
            out.append((d + 1, _classify(u), _base_op(u.target)
                        if u.op == "call_function" else u.op))
            frontier.append((u, d + 1))
    return out


def _fam_key(module):
    """'lm_expert.layers.3.self_attn.o_proj' -> 'lm_expert.layers.*.
    self_attn.o_proj' (aggregate the 16 expert layers by op family)."""
    if not module:
        return "?"
    return re.sub(r"\.layers\.\d+\.", ".layers.*.", module)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--tag", default="t25z13")
    args = ap.parse_args()
    assert torch.cuda.is_available(), "GPU node required"
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    policy = load_policy()
    g = torch.Generator().manual_seed(1000)
    batch, noise = build_batch(policy, "cuda", g, B=args.batch)
    model = policy.model

    out = {"protocol": {
               "phase": "task25z13_m50_fusion_static", "batch": args.batch,
               "system": "best-system denoise IR path (static_cache + tf32 "
                         "high + bf16 QK^T + per_request_licm)",
               "note": "read-only static consumer-chain census of M=50 bf16 "
                       "GEMM fusion opportunities; B=1 = M=50 protocol"}}
    report = {}
    uninstall_cache = None
    try:
        # ---- mirror execute_plan install order (task25 precedent) --------
        _s, uninstall_cache = install_static_cache(
            policy.config.num_vlm_layers)
        torch.backends.cuda.matmul.allow_tf32 = True
        install_attention_qk_dtype(model, report, dtype="bf16")

        cap = {}
        gm, pk_by, pv_by = _capture_ir(policy, batch, noise,
                                       explicit_pfm=True, capture_out=cap)
        pkv = cap["pkv"]
        ctx = {"model": model, "prefix_k_by_layer": pk_by,
               "prefix_v_by_layer": pv_by, "licm_hoist_chains": True}
        licm_pass = get_pass("per_request_licm", ctx)
        legal, reason = licm_pass.is_legal(gm, ctx)
        out["licm"] = {"legal": legal, "reason": reason}
        assert legal, f"per_request_licm rejected: {reason}"
        gm, _ = licm_pass.apply(gm, ctx)
        licm = ctx["licm"]

        # ---- shape-prop the post-LICM graph (task25 method) --------------
        prefix_vals = []
        for li, tag in licm["prefix_order"]:
            layer = pkv.layers[li]
            prefix_vals.append(layer.keys if tag == "k" else layer.values)
        hoist_vals = []
        for key in licm["hoist_order"]:
            li, tag = key
            src = pkv.layers[li].keys if tag == "k" else pkv.layers[li].values
            hoist_vals.append(licm["pre_gms"][key](src))
        graph_args = (cap["x_t"], cap["ts"], cap["pfm"],
                      *prefix_vals, *hoist_vals)
        metas, method = t25._shape_prop(gm, graph_args)
        out["shape_prop"] = {"method": method,
                             "n_nodes_with_meta": len(metas)}

        rows = t25._census_nodes(gm, metas)
        node_by_name = {n.name: n for n in gm.graph.nodes}
        m50 = [r for r in rows
               if r["M"] == 50 and str(r["dtype"]).endswith("bfloat16")]
        out["n_gemm_post_licm"] = len(rows)
        out["n_m50_bf16_gemm"] = len(m50)
        out["m50_shape_mix"] = dict(Counter(
            f"N={r['N']},K={r['K']}" for r in m50))

        per_node = []
        fam_agg = defaultdict(Counter)
        for r in m50:
            n = node_by_name.get(r["node"])
            if n is None:
                continue
            walks = _walk(n, depth=2)
            cls = Counter(c for (_d, c, _b) in walks)
            # direct (depth-1) classes only, for the boundary readout
            direct = Counter(c for (d, c, _b) in walks if d == 1)
            fk = _fam_key(r.get("module"))
            fam_agg[fk].update(cls)
            per_node.append({
                "node": r["node"], "module": r.get("module"),
                "N": r["N"], "K": r["K"], "op": r["op"],
                "consumer_classes_all": dict(cls),
                "consumer_classes_direct": dict(direct),
                "consumers": [{"d": d, "cls": c, "op": b}
                              for (d, c, b) in walks]})
        out["m50_gemm_consumer_census"] = per_node

        # ---- family-level fusion-opportunity readout ---------------------
        readout = {}
        for fk, v in sorted(fam_agg.items()):
            readout[fk] = {
                "view": v.get("view", 0), "elem": v.get("elem", 0),
                "gemm": v.get("gemm", 0), "getitem": v.get("getitem", 0),
                "other": sum(c for k, c in v.items()
                             if k.startswith("other")),
                "has_view_opp": v.get("view", 0) > 0,
                "has_elem_opp": v.get("elem", 0) > 0,
                "at_gemm_boundary": v.get("gemm", 0) > 0,
            }
        out["family_fusion_readout"] = readout

        actionable = [fk for fk, v in readout.items() if v["has_view_opp"]]
        boundary = [fk for fk, v in readout.items()
                    if not v["has_view_opp"] and v["at_gemm_boundary"]]
        out["summary"] = {
            "families_with_view_opportunity": actionable,
            "families_at_gemm_boundary": boundary,
            "readout": ("ACTIONABLE: the listed families carry view-like "
                        "consumers => potential fusion Inductor may have "
                        "missed" if actionable else
                        "NO_VIEW_OPP: no M=50 family has a view-like "
                        "consumer beyond o_proj => the residual wmma mass is "
                        "at a structural GEMM boundary")}
    finally:
        if uninstall_cache is not None:
            uninstall_cache()

    op_path = ROOT / "results" / f"task25z13_m50_fusion_static_{args.tag}.json"
    op_path.parent.mkdir(parents=True, exist_ok=True)
    op_path.write_text(json.dumps(out, indent=1, default=str))
    print(f"[t25z13] B={args.batch} shape_prop={method} "
          f"gemm_post_licm={len(rows)} m50_bf16={len(m50)}")
    print("[t25z13] m50 shape mix:", json.dumps(out["m50_shape_mix"]))
    for fk, v in out["family_fusion_readout"].items():
        print(f"[t25z13] {fk}: view={v['view']} elem={v['elem']} "
              f"gemm={v['gemm']} view_opp={v['has_view_opp']}")
    print("[t25z13] summary:", json.dumps(out["summary"], indent=1))
    print("wrote", op_path)


if __name__ == "__main__":
    main()