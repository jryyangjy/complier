"""Regression tests for missing timing values in matched runtime comparisons."""
from __future__ import annotations

import math

import pytest

from types import SimpleNamespace

import torch

from benchmarks.vla_sota_matched import (
    make_synthetic_cpu, safe_speedup_percent,
)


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



def test_matched_input_state_and_noise_use_float32_arithmetic():
    policy = SimpleNamespace(
        config=SimpleNamespace(
            image_features={"observation.images.front": None, "observation.images.wrist": None},
            input_features={"observation.state": SimpleNamespace(shape=(8,))},
        ),
        model=SimpleNamespace(config=SimpleNamespace(
            chunk_size=50, max_action_dim=32,
        )),
    )
    synthetic = make_synthetic_cpu(policy)
    expected_state = torch.arange(1, 9, dtype=torch.float32).mul_(0.01).view(1, 1, 8)
    indices = torch.arange(50 * 32, dtype=torch.int64)
    expected_noise = (
        (indices * 2654435761 % 1000).to(torch.float32)
        .mul_(0.001).sub_(0.5).view(1, 50, 32)
    )
    assert torch.equal(synthetic["state"], expected_state)
    assert torch.equal(synthetic["noise"], expected_noise)
    assert synthetic["tokens"].tolist() == [list(range(1, 17))]
    assert synthetic["raw_images"][0].dtype == torch.uint8
    assert synthetic["raw_images"][1].shape == (3, 512, 512)
