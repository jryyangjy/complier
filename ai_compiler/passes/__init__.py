"""Unified pass registry (Phase III sec 4).

`REGISTERED` maps a plan pass-name -> its GraphPass class. `get_pass(name, ctx)` builds
an instance. `REGISTERED_PASS_NAMES` is the legal set the AI may choose from. The
torch-dependent passes degrade to a registered stub (is_legal -> "not implemented")
when torch is unavailable, so the NAME set is stable on the login node and in unit tests.
"""
from .base import GraphPass, TransformReport, build_registry, CANDIDATE_PASSES

REGISTERED = build_registry()
REGISTERED_PASS_NAMES = set(REGISTERED)


def get_pass(name, ctx):
    return REGISTERED[name](ctx)


def pass_info():
    """name -> {benefit_class, description} for the plan/AI to inspect (no torch run)."""
    return {n: {"benefit_class": c.benefit_class, "description": c.description}
            for n, c in REGISTERED.items()}


__all__ = ["GraphPass", "TransformReport", "REGISTERED", "REGISTERED_PASS_NAMES",
           "CANDIDATE_PASSES", "get_pass", "pass_info"]
