"""FlowSpec Phase III sec 4: unified graph-pass interface + registry.

A GraphPass transforms the REAL exported denoise-step FX graph (torch.fx.GraphModule).
The deterministic compiler drives each pass as:

    p = get_pass(name, ctx)
    legal, reason = p.is_legal(gm, ctx)     # semantics-preserving? structural match?
    if legal:
        gm, report = p.apply(gm, ctx)       # returns a TransformReport

This deliberately separates LEGALITY (does the transform preserve semantics?) from
PERFORMANCE BENEFIT (benefit_class, qualitative until measured end-to-end). A pass can
be legal-but-negatively-valued (e.g. loop-invariant KV hoisting on this launch-bound
model) and still remain a registered candidate (spec sec 4/5 keep it as a legal option
the AI may choose or reject).

Import is pure-stdlib (no top-level torch) so the registry + metadata are usable on the
login node and in unit tests; concrete passes import torch lazily inside their methods.
"""
from __future__ import annotations
from dataclasses import dataclass, field, asdict


@dataclass
class TransformReport:
    name: str
    legal: bool = True
    legality_reason: str = ""
    nodes_before: int = 0
    nodes_after: int = 0
    subgraphs_replaced: int = 0
    cache_mem_delta_bytes: int = 0
    benefit_class: str = "unknown"          # positive | neutral | negative | unknown
    benefit_evidence: str = ""
    def to_dict(self):
        return asdict(self)


class GraphPass:
    """Base interface for a graph pass over the exported denoise-step IR."""
    name = "abstract"
    benefit_class = "unknown"               # measured or a priori expectation
    description = ""

    def __init__(self, ctx):
        self.ctx = ctx or {}

    def is_legal(self, gm, ctx):
        """Return (bool, reason). Legal == semantics-preserving and applicable."""
        raise NotImplementedError

    def apply(self, gm, ctx):
        """Return (gm, TransformReport). Must preserve numerics/semantics."""
        raise NotImplementedError


def _make_not_impl(name):
    cls = type(name.title().replace("_", "") + "Pass", (GraphPass,), {})
    cls.name = name
    cls.benefit_class = "unknown"
    cls.description = "registered candidate; not yet implemented"
    cls.is_legal = lambda self, gm, ctx: (False, "not implemented")
    return cls


# Candidate passes the compiler KNOWS about (spec sec 4 pass set). The AI may only pick
# from this set; anything else is rejected by CompilePlan.validate.
CANDIDATE_PASSES = [
    "loop_invariant_hoisting",
    "temporal_partial_evaluation",
    "mask_position_specialization",
    "static_buffer_planning",
    "redundant_cast_elimination",
    "pattern_rewrite",
]


def build_registry():
    """name -> pass class. torch-dependent passes fall back to a stub when torch is
    unavailable (login node), keeping the registered NAME set stable everywhere."""
    reg = {}
    try:
        from .loop_invariant_hoisting import LoopInvariantHoistingPass
        reg["loop_invariant_hoisting"] = LoopInvariantHoistingPass
    except Exception:
        reg["loop_invariant_hoisting"] = _make_not_impl("loop_invariant_hoisting")
    for n in CANDIDATE_PASSES:
        reg.setdefault(n, _make_not_impl(n))
    return reg
