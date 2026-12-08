"""One-shot compilation strategy: schema, parser, legality checks.

Design contract (AGENTS.md): the AI emits this JSON *once*, offline. A
deterministic compiler then executes it. There is no agentic loop.

Keep this dependency-light (stdlib only) so it runs on the login node and in
unit tests without GPU/torch.
"""
from __future__ import annotations
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Registered graph passes the deterministic compiler knows how to run.
# Phase VI Task 1.4: only IMPLEMENTED passes — stubs were removed so the AI cannot
# pick a candidate that validates but does nothing.
REGISTERED_PASSES = {
    "loop_invariant_hoisting",
    "per_request_licm",
    "redundant_cast_elimination",
    "cse",
}

# Default denoising steps for SmolVLA (verified against source later).
DEFAULT_DENOISE_STEPS = 10


@dataclass
class KernelSchedule:
    block_M: int = 128
    block_N: int = 128
    block_K: int = 32
    threads: int = 256
    num_stages: int = 2

    def to_dict(self) -> dict:
        return {
            "block_M": self.block_M, "block_N": self.block_N,
            "block_K": self.block_K, "threads": self.threads,
            "num_stages": self.num_stages,
        }


@dataclass
class Strategy:
    graph_passes: list = field(default_factory=list)
    compilation_granularity: int = 1
    kernel_schedule: KernelSchedule = field(default_factory=KernelSchedule)
    source_path: str | None = None

    @classmethod
    def from_dict(cls, d: dict, source_path: str | None = None) -> "Strategy":
        ks = d.get("kernel_schedule", {})
        return cls(
            graph_passes=list(d.get("graph_passes", [])),
            compilation_granularity=int(d.get("compilation_granularity", 1)),
            kernel_schedule=KernelSchedule(
                block_M=int(ks.get("block_M", 128)),
                block_N=int(ks.get("block_N", 128)),
                block_K=int(ks.get("block_K", 32)),
                threads=int(ks.get("threads", 256)),
                num_stages=int(ks.get("num_stages", 2)),
            ),
            source_path=source_path,
        )

    def to_dict(self) -> dict:
        return {
            "graph_passes": self.graph_passes,
            "compilation_granularity": self.compilation_granularity,
            "kernel_schedule": self.kernel_schedule.to_dict(),
        }


class StrategyError(ValueError):
    pass


def validate(s: Strategy, hardware: dict | None = None) -> list[str]:
    """Return a list of problems (empty == legal). Cheap, stdlib-only."""
    problems: list[str] = []
    unknown = [p for p in s.graph_passes if p not in REGISTERED_PASSES]
    if unknown:
        problems.append(f"unregistered graph_passes: {unknown}")
    if not 1 <= s.compilation_granularity <= DEFAULT_DENOISE_STEPS:
        problems.append(
            f"compilation_granularity {s.compilation_granularity} outside "
            f"[1, {DEFAULT_DENOISE_STEPS}]"
        )
    ks = s.kernel_schedule
    for name in ("block_M", "block_N", "block_K"):
        v = getattr(ks, name)
        if v < 8 or v > 256 or (v & (v - 1)) != 0:
            problems.append(f"kernel_schedule.{name}={v} must be power-of-two in [8,256]")
    if ks.threads < 32 or ks.threads > 1024 or (ks.threads & (ks.threads - 1)) != 0:
        problems.append(f"kernel_schedule.threads={ks.threads} must be power-of-two in [32,1024]")
    if not 1 <= ks.num_stages <= 8:
        problems.append(f"kernel_schedule.num_stages={ks.num_stages} must be in [1,8]")
    # Optional hardware-aware checks (RTX 5090 / Blackwell).
    if hardware:
        smem = hardware.get("shared_mem_bytes_per_block")
        if smem:
            # Rough shared-memory estimate for the main GEMM tile (A + B + C partial).
            est = (ks.block_M * ks.block_K + ks.block_K * ks.block_N + ks.block_M * ks.block_N) * 4
            if est > smem:
                problems.append(
                    f"tile shared-memory estimate {est}B exceeds "
                    f"per-block limit {smem}B"
                )
    return problems


def load_strategy(path: str | Path, hardware: dict | None = None) -> Strategy:
    path = Path(path)
    raw: dict[str, Any] = json.loads(path.read_text())
    s = Strategy.from_dict(raw, source_path=str(path))
    problems = validate(s, hardware=hardware)
    if problems:
        raise StrategyError("; ".join(problems))
    return s


if __name__ == "__main__":
    import sys
    p = sys.argv[1] if len(sys.argv) > 1 else "configs/strategy_example.json"
    s = load_strategy(p)
    print("OK strategy:", json.dumps(s.to_dict()))
