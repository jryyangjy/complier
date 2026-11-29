"""FlowSpec Phase III sec 3: Compilation Region Selector (rule-based).

Given a set of MEASURED candidate configurations (each with its real metrics), select the
best one under a correctness gate (finite + max allowed numerical diff) and a cost
objective that trades off steady-state latency, cold-compile cost (amortized over the
expected run count), and peak memory.

This is the deterministic policy the compiler uses to pick a compilation strategy. It is
pure-python (no torch/GPU) so it runs on the login node and in unit tests. The AI
module (sec 5) *proposes* plans; this selector *chooses* among what was actually measured.
"""
from __future__ import annotations
from dataclasses import dataclass, field


@dataclass
class Candidate:
    name: str
    p50_ms: float
    max_abs_diff: float
    finite: bool = True
    compile_s: float = 0.0        # cold compilation / first-capture time
    peak_mem_mb: float = 0.0
    kernels: int = 0
    fx_nodes: int = 0
    extra: dict = field(default_factory=dict)

    def to_dict(self):
        return {"name": self.name, "p50_ms": self.p50_ms,
                "max_abs_diff": self.max_abs_diff, "finite": self.finite,
                "compile_s": self.compile_s, "peak_mem_mb": self.peak_mem_mb,
                "kernels": self.kernels, "fx_nodes": self.fx_nodes,
                **self.extra}


def select(candidates, n_runs=100, max_diff=None,
           w_lat=1.0, w_comp=1.0, w_mem=0.0, mem_scale=1000.0):
    """Return (best_name, ranking, problems).

    cost(c) = w_comp * compile_s                   # one-shot cold-compile (seconds)
             + w_lat  * (p50_ms/1000) * n_runs     # steady-state latency over n_runs
             + w_mem  * (peak_mem_mb / mem_scale)  # memory-pressure penalty
    A candidate is eligible only if finite and (max_diff is None or diff <= max_diff).
    """
    problems = []
    eligible = [c for c in candidates
                if c.finite and (max_diff is None or c.max_abs_diff <= max_diff)]
    dropped = [c.name for c in candidates if c not in eligible]
    if dropped:
        problems.append("dropped (correctness gate): " + ",".join(dropped))
    if not eligible:
        return None, [], problems

    def cost(c):
        return (w_comp * c.compile_s
                + w_lat * (c.p50_ms / 1000.0) * n_runs
                + w_mem * (c.peak_mem_mb / mem_scale))
    ranked = sorted(eligible, key=cost)
    return ranked[0].name, [(c.name, round(cost(c), 6)) for c in ranked], problems


__all__ = ["Candidate", "select"]
