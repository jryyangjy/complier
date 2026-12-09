"""Task 18d: diagnose WHY fuse_shared_input_linears finds no groups on the
real pipeline graph. Runs the exact compiler sequence offline:

  1. _capture_ir(explicit_pfm=True)                -> raw export graph
  2. fuse.is_legal(raw)                            -> groups BEFORE LICM
  3. PerRequestLicmPass.apply(raw, ctx)            -> the LICM mutation
  4. fuse.is_legal(after_licm)                     -> groups AFTER LICM
  5. detailed per-group census on whichever graph has groups

Prints + saves results/task18_fuse_diag.json. Read-only w.r.t. the policy.
"""
from __future__ import annotations
import json, sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import torch
from p2_multilevel import load_policy
from run_smolvla import build_batch
from ai_compiler.compiler import _capture_ir
from ai_compiler.passes.fuse_linears import (_find_groups, _fuseable,
                                             _linear_info)
from ai_compiler.passes.per_request_licm import (PerRequestLicmPass,
                                                 _resolve, _collect_attr_tensors)

ROOT = Path(__file__).resolve().parents[1]


def _census(gm, tag):
    attr_map = _collect_attr_tensors(gm)
    groups = _find_groups(gm)
    out = {"tag": tag, "n_groups": len(groups), "fuseable": 0,
           "group_sizes": [], "reject_reasons": defaultdict(int),
           "sample_rejects": [], "sample_fuseables": []}
    for x, ms in groups:
        ok, why = _fuseable(gm, ms, attr_map)
        out["group_sizes"].append(len(ms))
        if ok:
            out["fuseable"] += 1
            if len(out["sample_fuseables"]) < 4:
                shapes = []
                for m in ms:
                    li = _linear_info(m)
                    wt = _resolve(gm, attr_map, li[1].target)
                    shapes.append(f"{tuple(wt.shape)}/{wt.dtype}")
                out["sample_fuseables"].append(
                    {"input": x.name, "members": shapes})
        else:
            out["reject_reasons"][why] += 1
            if len(out["sample_rejects"]) < 5:
                out["sample_rejects"].append({"reason": why,
                                              "linears": [m.name for m in ms]})
    out["reject_reasons"] = dict(out["reject_reasons"])
    return out


def main():
    assert torch.cuda.is_available(), "GPU node required"
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    policy = load_policy()
    g = torch.Generator().manual_seed(1000)
    batch, noise = build_batch(policy, "cuda", g, B=1)
    gm, pk, pv = _capture_ir(policy, batch, noise, explicit_pfm=True)

    out = {"raw_nodes": len(list(gm.graph.nodes))}
    out["before_licm"] = _census(gm, "raw export graph")
    print("BEFORE LICM:", json.dumps(out["before_licm"], indent=1)[:1500],
          flush=True)

    ctx = {"model": policy.model, "prefix_k_by_layer": pk,
           "prefix_v_by_layer": pv, "licm_hoist_chains": True}
    licm = PerRequestLicmPass(ctx)
    legal, reason = licm.is_legal(gm, ctx)
    out["licm_legal"] = [legal, reason]
    if legal:
        gm, _rep = licm.apply(gm, ctx)
    out["after_licm_nodes"] = len(list(gm.graph.nodes))
    out["after_licm"] = _census(gm, "post-LICM graph")
    print("AFTER LICM:", json.dumps(out["after_licm"], indent=1)[:2500],
          flush=True)

    op = ROOT / "results" / "task18_fuse_diag.json"
    op.write_text(json.dumps(out, indent=1, default=str))
    print("wrote", op)


if __name__ == "__main__":
    main()