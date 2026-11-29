"""FlowSpec P3: Performance-aware Compilation Region Selector (executable cost model).

Given MEASURED candidate configurations (real metrics from the compiler runs), select the
best one under a correctness gate (finite + max allowed numerical diff) and a cost
objective that trades off:
  cold-compile (one-shot, amortized over the expected run count),
  CUDA-graph capture time (one-shot, distinct from cold-compile),
  steady-state latency (over the expected run count),
  peak memory (pressure penalty).

A ``Scenario`` encodes a DEPLOYMENT (expected number of runs + weights + budget), so the
same candidate set yields DIFFERENT choices for different deployments (a latency-bound
long-running service vs. a cold-start / few-run batch job). Pure-python (no torch/GPU):
runs on the login node and in unit tests. The AI module *proposes* plans; this selector
*chooses* among what was actually measured.
"""
from __future__ import annotations
from dataclasses import dataclass, field


@dataclass
class Candidate:
    name: str
    p50_ms: float
    max_abs_diff: float
    finite: bool = True
    compile_s: float = 0.0        # cold compilation / first-dynamo time (seconds)
    capture_s: float = 0.0        # CUDA-graph capture time (seconds), distinct from compile_s
    peak_mem_mb: float = 0.0
    kernels: int = 0
    fx_nodes: int = 0
    extra: dict = field(default_factory=dict)

    def to_dict(self):
        return {"name": self.name, "p50_ms": self.p50_ms,
                "max_abs_diff": self.max_abs_diff, "finite": self.finite,
                "compile_s": self.compile_s, "capture_s": self.capture_s,
                "peak_mem_mb": self.peak_mem_mb, "kernels": self.kernels,
                "fx_nodes": self.fx_nodes, **self.extra}


@dataclass
class Scenario:
    """A deployment scenario: how many times the compiled artifact will be reused,
    the correctness budget, and the cost weights. Different scenarios -> different picks."""
    n_runs: int = 100
    max_diff: float | None = None
    w_lat: float = 1.0
    w_comp: float = 1.0
    w_cap: float = 1.0            # weight on CUDA-graph capture (one-shot)
    w_mem: float = 0.0
    mem_scale: float = 1000.0     # divide peak_mem_mb by this before weighting

    @classmethod
    def latency_bound(cls, n_runs=1000, max_diff=None):
        """Long-running service: many reuses -> amortize one-shot costs, weight latency."""
        return cls(n_runs=n_runs, max_diff=max_diff, w_lat=1.0, w_comp=0.05, w_cap=0.05)

    @classmethod
    def cold_start(cls, n_runs=1, max_diff=None):
        """Few-run / interactive: one-shot compile+capture dominate -> minimize them."""
        return cls(n_runs=n_runs, max_diff=max_diff, w_lat=0.05, w_comp=1.0, w_cap=1.0)

    @classmethod
    def memory_bound(cls, n_runs=100, max_diff=None, mem_scale=1000.0):
        """Memory-tight deployment: penalize peak memory."""
        return cls(n_runs=n_runs, max_diff=max_diff, w_lat=1.0, w_comp=1.0,
                   w_cap=1.0, w_mem=1.0, mem_scale=mem_scale)


def _cost(c, s: Scenario):
    return (s.w_comp * c.compile_s
            + s.w_cap * c.capture_s
            + s.w_lat * (c.p50_ms / 1000.0) * s.n_runs
            + s.w_mem * (c.peak_mem_mb / s.mem_scale))


def auto_select(candidates, scenario: Scenario):
    """Return (best_name, ranking, problems) for a deployment scenario.

    cost(c) = w_comp*compile_s + w_cap*capture_s
             + w_lat*(p50_ms/1000)*n_runs + w_mem*(peak_mem_mb/mem_scale)
    Eligibility: finite and (max_diff is None or max_abs_diff <= max_diff).
    """
    problems = []
    eligible = [c for c in candidates
                if c.finite and (scenario.max_diff is None or c.max_abs_diff <= scenario.max_diff)]
    dropped = [c.name for c in candidates if c not in eligible]
    if dropped:
        problems.append("dropped (correctness gate): " + ",".join(dropped))
    if not eligible:
        return None, [], problems
    ranked = sorted(eligible, key=lambda c: _cost(c, scenario))
    return ranked[0].name, [(c.name, round(_cost(c, scenario), 6)) for c in ranked], problems


def select(candidates, n_runs=100, max_diff=None,
           w_lat=1.0, w_comp=1.0, w_mem=0.0, mem_scale=1000.0, w_cap=0.0):
    """Backward-compatible wrapper: build a Scenario and call auto_select."""
    return auto_select(candidates, Scenario(n_runs=n_runs, max_diff=max_diff,
                                            w_lat=w_lat, w_comp=w_comp, w_mem=w_mem,
                                            mem_scale=mem_scale, w_cap=w_cap))


__all__ = ["Candidate", "Scenario", "auto_select", "select"]
