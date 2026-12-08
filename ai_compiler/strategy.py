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

# Phase VI Task 2: the executable kernel-schedule dimensions. The deterministic
# compiler (ai_compiler.kernel_patch.apply_kernel_schedule) consumes these to pick,
# per hot op, the exact Triton config to compile/launch. backend "cublas" = leave the
# stock addmm path alone (a real, measurable choice, not a no-op label).
KERNEL_BACKENDS = {"triton", "cublas"}
KERNEL_LAYOUTS = {"kn", "nk"}          # B as (K,N) row-major vs nn.Linear-native (N,K)
KERNEL_FUSIONS = {"bias", "none"}      # fused bias epilogue vs separate


@dataclass
class KernelSchedule:
    """Per-op Triton GEMM schedule — the REAL kernel-level lever (Phase VI Task 2).

    Pre-Task-2 this was a decorative global tile the executor ignored (the kernel tier
    read the P1.3 winners instead). Now the executor consumes it: for each hot op the
    effective schedule resolves as  ops[shape_name] > P1.3 measured winner > the global
    tile below, and the winning config is compiled/launched verbatim with TTIR/PTX
    evidence dumped. The global fields are the default tile for any op with no per-op
    entry and no P1.3 winner (backward compat with the old global schedule). Per-op
    entries in `ops` (keyed by P1.3 shape name, e.g. "vision_mlp_up") control that op:
    backend / block_M / block_N / block_K / num_warps(or threads) / num_stages /
    layout / fusion.
    """
    block_M: int = 128
    block_N: int = 128
    block_K: int = 32
    threads: int = 256
    num_stages: int = 2
    layout: str = "kn"
    fusion: str = "bias"
    backend: str = "triton"
    ops: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = {"block_M": self.block_M, "block_N": self.block_N,
             "block_K": self.block_K, "threads": self.threads,
             "num_stages": self.num_stages, "layout": self.layout,
             "fusion": self.fusion, "backend": self.backend}
        if self.ops:
            d["ops"] = {str(k): dict(v) for k, v in self.ops.items()}
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "KernelSchedule":
        d = d or {}
        return cls(block_M=int(d.get("block_M", 128)),
                   block_N=int(d.get("block_N", 128)),
                   block_K=int(d.get("block_K", 32)),
                   threads=int(d.get("threads", 256)),
                   num_stages=int(d.get("num_stages", 2)),
                   layout=str(d.get("layout", "kn")),
                   fusion=str(d.get("fusion", "bias")),
                   backend=str(d.get("backend", "triton")),
                   ops={str(k): dict(v) for k, v in (d.get("ops") or {}).items()})

    def effective(self, shape_name: str) -> dict:
        """Resolved flat schedule for one op: global defaults < ops[shape_name].
        num_warps normalized (explicit num_warps > threads//32 > global threads//32)."""
        op = dict(self.ops.get(shape_name) or {})
        base = {"backend": self.backend, "block_M": self.block_M,
                "block_N": self.block_N, "block_K": self.block_K,
                "num_stages": self.num_stages, "layout": self.layout,
                "fusion": self.fusion}
        base.update(op)
        if "num_warps" in op:
            base["num_warps"] = int(op["num_warps"])
        elif "threads" in op:
            base["num_warps"] = max(1, int(op["threads"]) // 32)
        else:
            base["num_warps"] = max(1, self.threads // 32)
        base.pop("threads", None)
        for f in ("block_M", "block_N", "block_K", "num_stages", "num_warps"):
            base[f] = int(base[f])
        return base


def validate_kernel_schedule(ks: "KernelSchedule") -> list:
    """Problems for the Task-2 executable dimensions (layout/fusion/backend + per-op
    `ops`). The legacy global tile fields keep their existing caller-side checks; this
    adds the new surface so Strategy.validate and CompilePlan.validate stay consistent
    without duplicating the legacy messages."""
    problems = []
    if ks.backend not in KERNEL_BACKENDS:
        problems.append(f"kernel_schedule.backend={ks.backend!r} "
                        f"not in {sorted(KERNEL_BACKENDS)}")
    if ks.layout not in KERNEL_LAYOUTS:
        problems.append(f"kernel_schedule.layout={ks.layout!r} "
                        f"not in {sorted(KERNEL_LAYOUTS)}")
    if ks.fusion not in KERNEL_FUSIONS:
        problems.append(f"kernel_schedule.fusion={ks.fusion!r} "
                        f"not in {sorted(KERNEL_FUSIONS)}")
    for shape, op in (ks.ops or {}).items():
        if not isinstance(op, dict):
            problems.append(f"kernel_schedule.ops[{shape!r}] must be an object")
            continue
        if "backend" in op and op["backend"] not in KERNEL_BACKENDS:
            problems.append(f"kernel_schedule.ops[{shape}].backend={op['backend']!r} "
                            f"not in {sorted(KERNEL_BACKENDS)}")
        if "layout" in op and op["layout"] not in KERNEL_LAYOUTS:
            problems.append(f"kernel_schedule.ops[{shape}].layout={op['layout']!r} "
                            f"not in {sorted(KERNEL_LAYOUTS)}")
        if "fusion" in op and op["fusion"] not in KERNEL_FUSIONS:
            problems.append(f"kernel_schedule.ops[{shape}].fusion={op['fusion']!r} "
                            f"not in {sorted(KERNEL_FUSIONS)}")
        for name in ("block_M", "block_N", "block_K"):
            if name in op:
                v = int(op[name])
                if v < 8 or v > 256 or (v & (v - 1)) != 0:
                    problems.append(f"kernel_schedule.ops[{shape}].{name}={v} must be "
                                    f"power-of-two in [8,256]")
        if "num_warps" in op:
            nw = int(op["num_warps"])
            if not 1 <= nw <= 32:
                problems.append(f"kernel_schedule.ops[{shape}].num_warps={nw} outside [1,32]")
        if "num_stages" in op:
            ns = int(op["num_stages"])
            if not 1 <= ns <= 8:
                problems.append(f"kernel_schedule.ops[{shape}].num_stages={ns} must be in [1,8]")
    return problems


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
            kernel_schedule=KernelSchedule.from_dict(ks),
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
    problems.extend(validate_kernel_schedule(ks))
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
