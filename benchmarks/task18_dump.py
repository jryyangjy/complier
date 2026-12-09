"""Task 18c: dump the REAL exported denoise-step graph structure (post-LICM
input shape) so the fuse pass can be matched to what the graph actually
contains. Read-only: capture + histograms + a readable dump to artifacts.
"""
from __future__ import annotations
import json, sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import torch
from p2_multilevel import load_policy
from run_smolvla import build_batch
from ai_compiler.compiler import _capture_ir

ROOT = Path(__file__).resolve().parents[1]


def main():
    assert torch.cuda.is_available(), "GPU node required"
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    policy = load_policy()
    g = torch.Generator().manual_seed(1000)
    batch, noise = build_batch(policy, "cuda", g, B=1)
    gm, pk, pv = _capture_ir(policy, batch, noise, explicit_pfm=True)

    hist = Counter()
    matlike = []
    for n in gm.graph.nodes:
        if n.op == "call_function":
            hist[str(n.target)] += 1
            t = str(n.target).lower()
            if any(k in t for k in ("mm", "linear", "matmul", "addmm")):
                matlike.append(n)
    out = {"n_nodes": len(list(gm.graph.nodes)),
           "placeholders": [n.target if not hasattr(n.target, "name") else
                            n.target.name for n in gm.graph.nodes
                            if n.op == "placeholder"],
           "target_histogram": dict(hist.most_common(40)),
           "matlike_count": len(matlike)}
    samples = []
    for n in matlike[:12]:
        samples.append({"name": n.name, "target": str(n.target),
                        "args": [str(a)[:80] for a in n.args],
                        "arg_ops": [a.op if hasattr(a, "op") else type(a).__name__
                                    for a in n.args]})
    out["matlike_samples"] = samples
    # weight-node style census for matmul-like nodes
    wstyle = Counter()
    for n in matlike:
        for a in n.args:
            if hasattr(a, "op"):
                wstyle[a.op] += 1
    out["matlike_arg_op_census"] = dict(wstyle)

    adir = Path("/cluster/data/users/yjy/FlowSpec/artifacts/task18")
    adir.mkdir(parents=True, exist_ok=True)
    (adir / "denoise_step_export_graph.txt").write_text(gm.print_readable())
    op = ROOT / "results" / "task18_graph_dump.json"
    op.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1)[:4000])
    print("wrote", op, "and", adir / "denoise_step_export_graph.txt")


if __name__ == "__main__":
    main()