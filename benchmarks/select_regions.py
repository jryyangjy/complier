#!/usr/bin/env python
"""FlowSpec P3: run the performance-aware Region Selector on REAL measured candidates.

Reads the measured P2 scope candidates (results/phase4_regions.json) + the eager baseline,
builds Candidates (p50, diff, peak mem, cold-compile), and runs auto_select across
deployment scenarios (latency-bound long service / cold-start few-run / memory-bound).
CPU-only; runs on the login node. NOTE: the P2 driver absorbed cold-compile into warmup
(so cold~0 there); isolating cold-compile + CG-capture per scope is a P6 cold-start harness.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ai_compiler.region import Candidate, Scenario, auto_select


def load_candidates():
    f = Path(__file__).resolve().parents[1] / "results" / "phase4_regions.json"
    if not f.exists():
        f = Path("/cluster/data/users/yjy/FlowSpec/results/phase4_regions.json")
    cands = []
    for x in json.load(open(f)):
        if x.get("error") or x.get("p50") is None:
            continue
        cands.append(Candidate(name=x["name"], p50_ms=float(x["p50"]),
                               max_abs_diff=float(x.get("max_abs_diff", 0.0)),
                               compile_s=float(x.get("cold_compile_s", 0.0) or 0.0),
                               peak_mem_mb=float(x.get("peak_mem_mb", 0.0) or 0.0)))
    # eager baseline (real, from P1/Phase III): no compile, 168.8ms
    cands.append(Candidate(name="eager_baseline", p50_ms=168.8, max_abs_diff=0.0,
                           compile_s=0.0, capture_s=0.0, peak_mem_mb=974.0))
    return cands


def main():
    cands = load_candidates()
    print(f"{len(cands)} real candidates: " + ", ".join(c.name for c in cands))
    scenarios = {
        "latency_bound (n=1000)": Scenario.latency_bound(n_runs=1000, max_diff=0.03),
        "latency_strict (n=1000, diff<=0.01)": Scenario.latency_bound(n_runs=1000, max_diff=0.01),
        "cold_start (n=1)": Scenario.cold_start(n_runs=1, max_diff=0.03),
        "memory_bound (n=100)": Scenario.memory_bound(n_runs=100, max_diff=0.03),
    }
    out = {}
    for label, sc in scenarios.items():
        best, ranking, problems = auto_select(cands, sc)
        out[label] = {"best": best, "ranking": ranking, "problems": problems}
        print(f"\n[{label}] -> best = {best}")
        for nm, cst in ranking:
            print(f"    {nm:22s} cost={cst}")
        for p in problems:
            print("    !", p)
    (Path(__file__).resolve().parents[1] / "results" / "phase3_selector.json").write_text(
        json.dumps(out, indent=2))
    print("\nwrote results/phase3_selector.json")


if __name__ == "__main__":
    main()
