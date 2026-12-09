"""Phase VI Task 25: static per-GEMM census of the DENOISE graph.

Task 23 phase-split: denoise = 55% of GPU time (8.36ms @ B=1); after Task 24
removed the 1.02ms fp32 sgemm block, the denoise GEMM mass (~7.3ms, 2550
launches/predict = ~255/step) is the largest remaining single item. The
dominant kernel family is a 32x32-tile wmma bf16 GEMM (704 launches @ avg
6.1us, 13% occupancy) — tiny, latency/occupancy-bound matrix multiplies.
Kernel->source attribution via External-id join is structurally broken under
CUDA graphs (Task 19: 0.6% attribution), so the per-GEMM picture must come
from STATIC graph analysis (the Task-18 precedent for the fuse pass).

This job reproduces the best-system denoise IR path EXACTLY as execute_plan
does (static cache -> tf32 high -> bf16 QK^T attention swap -> _capture_ir
-> per_request_licm -> fuse_shared_input_linears) and then:

  1. Shape-propagates the POST-LICM (pre-fuse, clean module attribution)
     graph with ShapeProp on the real captured inputs; fallback: re-export
     with torch.export and read fake-tensor node metas.
  2. Censuses every matmul-family node: op / module path (weight dotted
     target) / M,N,K / dtype / FLOPs-per-step.
  3. Simulates the fuse pass grouping with the pass's OWN legality code
     (_find_groups/_fuseable) to rebuild the DEPLOYED launch structure:
     each fuseable group -> one GEMM (N = sum of member Ns) + split.
  4. Cross-checks static GEMM launches/step against the Task-23 observed
     ~255/step and records lever-ranking inputs: remaining same-shape
     groups, bmm z/M/N/K detail, awkward dims (M=241 prime), small-N
     shapes (split-K reduce risk — Task-23 saw 209 splitKreduce launches).

Read-only diagnostic: no optimization code, no timing, no correctness gate.
Output: results/task25_denoise_census_<tag>.json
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
from ai_compiler.passes.per_request_licm import _resolve, _collect_attr_tensors
from ai_compiler.passes.fuse_linears import (_find_groups, _fuseable,
                                             _linear_info)

ROOT = Path(__file__).resolve().parents[1]

_GEMM_OPS = {"mm", "addmm", "bmm", "matmul", "linear"}


def _opname(target):
    parts = str(target).split(".")
    return parts[-2] if len(parts) >= 2 else str(target)


def _rec_shape(o):
    if isinstance(o, torch.Tensor):
        return (tuple(o.shape), str(o.dtype))
    if isinstance(o, (list, tuple)):
        return [_rec_shape(x) for x in o]
    return None


def _shape_prop(gm, args):
    """PRIMARY: torch.fx.interpreter.Interpreter runs the graph node-by-node
    on the REAL captured inputs (GPU) and records every node output
    (shape, dtype) as it executes — most faithful. torch 2.9 notes:
    GraphModule.run_node no longer exists (jobs 29500/29502), and
    ShapeProp's map_aggregate dies on export graphs' immutable_list
    constants; plain Interpreter executes fine."""
    """Return ({node_name: shape-record}, method_str)."""
    from torch.fx.interpreter import Interpreter

    class _Rec(Interpreter):
        def __init__(self, gm_):
            super().__init__(gm_)
            self.shapes = {}

        def run_node(self, n):
            out = super().run_node(n)
            self.shapes[n.name] = _rec_shape(out)
            return out

    errs = []
    try:
        rec = _Rec(gm)
        rec.run(*args)
        n_tensor = sum(1 for v in rec.shapes.values() if isinstance(v, tuple))
        if n_tensor:
            return rec.shapes, "interpreter-real-run"
        errs.append("interpreter: no tensor outputs recorded")
    except Exception as e:  # noqa: BLE001 — diagnostic fallback chain
        errs.append(f"interpreter: {type(e).__name__}: {e}")
    try:
        from torch.fx.passes.shape_prop import ShapeProp
        sp = ShapeProp(gm)
        sp.run(*args)
        metas = {}
        for n in gm.graph.nodes:
            tm = n.meta.get("tensor_meta")
            if tm is not None:
                metas[n.name] = (tuple(tm.shape), str(tm.dtype))
        if metas:
            return metas, "shapeprop (" + "; ".join(errs) + ")"
        errs.append("shapeprop: no tensor_meta")
    except Exception as e:  # noqa: BLE001
        errs.append(f"shapeprop: {type(e).__name__}: {e}")
    # Last resort (LOW CONFIDENCE — mark the result): re-export metas.
    import torch.export as te
    ep = te.export(gm, args, strict=False)
    metas = {}
    for n in ep.graph.nodes:
        v = n.meta.get("val")
        if isinstance(v, torch.Tensor):
            metas[n.name] = (tuple(v.shape), str(v.dtype))
    return metas, "re-export-LOWCONF (" + "; ".join(errs) + ")"


def _module_family(weight_target):
    """'_m.vlm_with_expert.lm_expert.layers.3.self_attn.o_proj.weight'
    -> 'lm_expert.layers.3.self_attn.o_proj' (None if not a module weight)."""
    t = str(weight_target)
    m = re.match(r"^_m\.(.+)\.(weight|bias)$", t)
    if not m:
        return None
    return m.group(1)


def _census_nodes(gm, metas):
    """Per-node GEMM census. Returns list of dicts."""
    attr_map = _collect_attr_tensors(gm)
    rows = []
    for n in gm.graph.nodes:
        if n.op != "call_function":
            continue
        op = _opname(n.target)
        if op not in _GEMM_OPS:
            continue
        row = {"node": n.name, "op": op, "target": str(n.target),
               "module": None, "weight_target": None,
               "M": None, "N": None, "K": None, "z": None, "dtype": None,
               "in_nodes": [a.name for a in n.args if isinstance(a, fx.Node)],
               "in_shapes": None}
        args = [a for a in n.args if isinstance(a, fx.Node)]

        def meta_of(a):
            return metas.get(a.name) if isinstance(a, fx.Node) else None

        if op == "linear":
            x, w = n.args[0], n.args[1]
            wm = _resolve(gm, attr_map, w.target) if w.op == "get_attr" else None
            if wm is not None and wm.dim() == 2:
                row["N"], row["K"] = int(wm.shape[0]), int(wm.shape[1])
                row["weight_target"] = str(w.target)
                row["module"] = _module_family(w.target)
                row["dtype"] = str(wm.dtype)
            xm = meta_of(x)
            if xm:
                xs = xm[0]
                row["M"] = int(torch.prod(torch.tensor(xs[:-1]))) if len(xs) > 1 \
                    else int(xs[0])
                row.setdefault("dtype", xm[1])
        elif op in ("mm", "addmm", "matmul"):
            a, b = (n.args[0], n.args[1]) if op != "addmm" else \
                   (n.args[1], n.args[2])
            am, bm = meta_of(a), meta_of(b)
            row["in_shapes"] = {"a": am[0] if am else None,
                                "b": bm[0] if bm else None}
            # 3-D matmul = batched (attention QK^T / PV): z,M,K x z,K,N
            if op == "matmul" and am and bm and am[0] and bm[0] \
                    and len(am[0]) == 3 and len(bm[0]) == 3:
                row["z"], row["M"], row["K"] = am[0]
                row["z"], row["K"], row["N"] = bm[0]
            elif am and am[0] and len(am[0]) == 2:
                row["M"], row["K"] = am[0]
                if bm and bm[0] and len(bm[0]) == 2:
                    row["K"], row["N"] = bm[0]
            row["dtype"] = (bm or am or (None, None))[1]
            # constant-weight attribution when b is get_attr
            if isinstance(b, fx.Node) and b.op == "get_attr":
                wm = _resolve(gm, attr_map, b.target)
                if wm is not None:
                    row["weight_target"] = str(b.target)
                    row["module"] = _module_family(b.target)
        elif op == "bmm":
            a, b = n.args[0], n.args[1]
            am, bm = meta_of(a), meta_of(b)
            if am and am[0] and len(am[0]) == 3:
                row["z"], row["M"], row["K"] = am[0]
            if bm and bm[0] and len(bm[0]) == 3:
                row["z"], row["K"], row["N"] = bm[0][0], bm[0][1], bm[0][2]
            row["dtype"] = (bm or am or (None, None))[1]
            if isinstance(b, fx.Node) and b.op == "get_attr":
                wm = _resolve(gm, attr_map, b.target)
                if wm is not None:
                    row["weight_target"] = str(b.target)
                    row["module"] = _module_family(b.target)
        rows.append(row)
    return rows


def _fuse_groups(gm):
    """Deployed-view fuse mapping using the pass's own legality code."""
    attr_map = _collect_attr_tensors(gm)
    out = []
    for x, members in _find_groups(gm):
        ok, why = _fuseable(gm, members, attr_map)
        if not ok:
            out.append({"fuseable": False, "reason": why,
                        "members": [m.name for m in members]})
            continue
        infos = [_linear_info(m) for m in members]
        ws = [_resolve(gm, attr_map, w.target) for (_x, w, _b) in infos]
        mods = [_module_family(w.target) for (_x, w, _b) in infos]
        out.append({"fuseable": True, "input": x.name,
                    "members": [m.name for m in members],
                    "modules": mods,
                    "N_each": [int(w.shape[0]) for w in ws],
                    "K": int(ws[0].shape[1])})
    return out


def _agg(rows):
    """Aggregate by (op, M, N, K, z, dtype)."""
    agg = defaultdict(lambda: {"count": 0, "modules": Counter()})
    for r in rows:
        key = (r["op"], r["M"], r["N"], r["K"], r["z"], r["dtype"])
        a = agg[key]
        a["count"] += 1
        a["modules"][r.get("module") or r.get("weight_target")
                     or "+".join(m or "?" for m in r.get("modules") or ["?"])] += 1
    out = []
    for (op, M, N, K, z, dt), a in agg.items():
        flops = (2 * M * N * K * (z or 1)) if None not in (M, N, K) else None
        out.append({"op": op, "M": M, "N": N, "K": K, "z": z, "dtype": dt,
                    "count_per_step": a["count"], "flops_per_step": flops,
                    "modules": dict(a["modules"].most_common(6))})
    out.sort(key=lambda r: -(r["flops_per_step"] or 0))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--tag", default="t25cen")
    args = ap.parse_args()
    assert torch.cuda.is_available(), "GPU node required"
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    policy = load_policy()
    g = torch.Generator().manual_seed(1000)
    batch, noise = build_batch(policy, "cuda", g, B=args.batch)
    model = policy.model

    out = {"protocol": {"phase": "task25_denoise_census", "batch": args.batch,
                        "system": "best system denoise IR path: static_cache "
                                  "+ tf32 high + bf16 QK^T + LICM + fuse",
                        "note": "read-only static census; no timing"}}
    report = {}
    uninstall_cache = None
    try:
        # ---- mirror execute_plan install order --------------------------
        _s, uninstall_cache = install_static_cache(policy.config.num_vlm_layers)
        torch.backends.cuda.matmul.allow_tf32 = True
        install_attention_qk_dtype(model, report, dtype="bf16")

        cap = {}
        gm, pk_by, pv_by = _capture_ir(policy, batch, noise,
                                       explicit_pfm=True, capture_out=cap)
        out["capture"] = {"n_nodes": len(list(gm.graph.nodes))}
        pkv = cap["pkv"]

        ctx = {"model": model, "prefix_k_by_layer": pk_by,
               "prefix_v_by_layer": pv_by, "licm_hoist_chains": True}
        licm_pass = get_pass("per_request_licm", ctx)
        legal, reason = licm_pass.is_legal(gm, ctx)
        out["licm"] = {"legal": legal, "reason": reason}
        assert legal, f"per_request_licm rejected: {reason}"
        gm, licm_rep = licm_pass.apply(gm, ctx)
        out["licm"]["report"] = licm_rep.to_dict()
        licm = ctx["licm"]

        # ---- shape propagation of the post-LICM graph -------------------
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
        placeholders = [n.name for n in gm.graph.nodes if n.op == "placeholder"]
        metas, method = _shape_prop(gm, graph_args)
        out["shape_prop"] = {"method": method, "n_nodes_with_meta": len(metas),
                             "placeholders": placeholders,
                             "n_args": len(graph_args)}

        # ---- pre-fuse census (clean module attribution) ------------------
        rows_prefuse = _census_nodes(gm, metas)
        out["gemm_nodes_post_licm"] = len(rows_prefuse)

        # ---- fuse simulation (deployed view) -----------------------------
        groups = _fuse_groups(gm)
        fused_rows = []
        fused_member_nodes = set()
        for gi, gr in enumerate(groups):
            if not gr["fuseable"]:
                continue
            for mn in gr["members"]:
                fused_member_nodes.add(mn)
            row = next(r for r in rows_prefuse if r["node"] == gr["members"][0])
            fused_rows.append({
                "node": f"_fused_{gi}", "op": "linear(fused)",
                "module": None, "weight_target": None,
                "M": row["M"], "N": sum(gr["N_each"]), "K": gr["K"],
                "z": None, "dtype": row["dtype"],
                "count_per_step": 1, "modules": gr["modules"],
                "N_each": gr["N_each"]})
        rows_deployed = [r for r in rows_prefuse
                         if r["node"] not in fused_member_nodes] + fused_rows
        out["fuse_groups"] = groups
        out["fuse_summary"] = {
            "n_groups": len(groups),
            "n_fuseable": sum(1 for gr in groups if gr["fuseable"]),
            "members_fused": len(fused_member_nodes)}

        # ---- cross-checks & lever inputs ---------------------------------
        n_gemm_deployed = len(rows_deployed)
        out["static_gemm_launches_per_step"] = {
            "post_licm": len(rows_prefuse), "deployed_post_fuse": n_gemm_deployed,
            "observed_task23_gemm_bucket_per_step": 255,
            "note": "inductor may split/fuse further; splitK adds reduce "
                    "launches (Task-23: 209/predict)"}

        agg_prefuse = _agg(rows_prefuse)
        agg_deployed = _agg(rows_deployed)
        out["census_by_shape_post_licm"] = agg_prefuse
        out["census_by_shape_deployed"] = agg_deployed

        # same-shape groups remaining after fuse (batching candidates)
        shape_count = Counter((r["op"], r["M"], r["N"], r["K"], r["z"])
                              for r in rows_deployed)
        out["same_shape_groups_post_fuse"] = [
            {"shape": list(map(str, k)), "count": v}
            for k, v in shape_count.most_common(20) if v > 1]

        # attention matmuls arrive as aten.matmul (3-D batched), not bmm
        bmms = [r for r in rows_deployed if r["op"] in ("bmm", "matmul")]
        out["bmm_detail"] = bmms
        out["rows_deployed_raw"] = rows_deployed
    finally:
        if uninstall_cache is not None:
            uninstall_cache()

    op_path = ROOT / "results" / f"task25_denoise_census_{args.tag}.json"
    op_path.parent.mkdir(parents=True, exist_ok=True)
    op_path.write_text(json.dumps(out, indent=1, default=str))

    # ---- readable stdout summary ----------------------------------------
    print(f"[t25] B={args.batch} shape_prop={out['shape_prop']['method']} "
          f"placeholders={out['shape_prop']['placeholders']}")
    print(f"[t25] GEMM nodes/step: post-LICM={len(rows_prefuse)} "
          f"deployed(post-fuse)={n_gemm_deployed} "
          f"(observed task23 bucket ~255/step)")
    print("[t25] deployed census by shape (top by FLOPs):")
    for r in agg_deployed[:25]:
        print(f"  {r['op']:12s} M={r['M']} N={r['N']} K={r['K']} z={r['z']} "
              f"{r['dtype']} x{r['count_per_step']} "
              f"flops={r['flops_per_step']} mods={list(r['modules'])[:3]}")
    print("[t25] same-shape groups post-fuse:",
          json.dumps(out["same_shape_groups_post_fuse"][:8]))
    print("wrote", op_path)


if __name__ == "__main__":
    main()