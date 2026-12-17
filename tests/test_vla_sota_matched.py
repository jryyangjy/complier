"""Regression tests for missing timing values in matched runtime comparisons."""
from __future__ import annotations

import math

import pytest

from benchmarks.vla_sota_matched import safe_speedup_percent


def test_safe_speedup_percent_computes_relative_improvement():
    assert safe_speedup_percent(23.5, 100.0) == pytest.approx(-76.5)
    assert safe_speedup_percent(100.0, 80.0) == pytest.approx(25.0)


@pytest.mark.parametrize(
    "reference,candidate",
    [
        (None, 10.0),
        (10.0, None),
        (0.0, 10.0),
        (10.0, 0.0),
        (float("nan"), 10.0),
        (10.0, float("inf")),
        ("missing", 10.0),
    ],
)
def test_safe_speedup_percent_returns_none_for_missing_or_invalid_values(
    reference, candidate
):
    assert safe_speedup_percent(reference, candidate) is None
