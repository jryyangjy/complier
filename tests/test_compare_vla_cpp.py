"""Tests for the matched vla.cpp / FlowSpec VLA latency comparison."""
from __future__ import annotations

import pytest

from benchmarks.compare_vla_cpp import build_comparison, parse_cpp_p50s


def test_parse_cpp_p50s_accepts_multiple_repeated_runs():
    text = (
        "vla.cpp: min 38.2 ms mean 39.1 ms p50 38.7 ms p90 41.0 ms\n"
        "vla.cpp: min 37.9 ms mean 38.9 ms p50 38.4 ms p90 40.8 ms\n"
        "vla.cpp: min 38.0 ms mean 39.0 ms p50 38.6 ms p90 41.2 ms\n"
    )
    assert parse_cpp_p50s(text) == [38.7, 38.4, 38.6]


def test_comparison_uses_correct_wall_time_candidate_and_checks_protocol():
    agentic = {
        "correctness_gate_max_abs": 0.03,
        "best_candidate": "gpu_best",
        "best_p50_ms": 12.0,
        "evaluations": [
            {
                "candidate": "baseline", "correct": True, "p50": 15.0,
                "wall_p50_ms": 18.0, "max_abs_diff": 0.02,
                "comparison_scope": "full_chunk",
            },
            {
                "candidate": "gpu_best", "correct": True, "p50": 12.0,
                "wall_p50_ms": 17.0, "max_abs_diff": 0.001,
                "comparison_scope": "full_chunk",
            },
            {
                "candidate": "wall_best", "correct": True, "p50": 13.0,
                "wall_p50_ms": 16.0, "max_abs_diff": 0.002,
                "comparison_scope": "controller_executed_prefix",
            },
            {
                "candidate": "invalid_fast", "correct": False, "p50": 8.0,
                "wall_p50_ms": 9.0, "max_abs_diff": 0.2,
                "comparison_scope": "controller_executed_prefix",
            },
        ],
        "provenance": {
            "batch": 1, "steps": 10,
            "checkpoint_name": "smolvla_libero",
            "checkpoint": "/checkpoints/smolvla_libero",
            "input_recipe": "vla.cpp src/serving/vla-bench.cpp exact synthetic recipe",
            "device": "NVIDIA GeForce RTX 5090",
            "repo_commit": "abc123",
        },
    }
    result = build_comparison([38.7, 38.4, 38.6], agentic, "cpp123", "binsha", "ggufsha")
    assert result["matched_protocol"] is True
    assert result["flowspec"]["best_full_chunk_candidate"] == "gpu_best"
    assert result["flowspec"]["best_full_chunk_wall_p50_ms"] == 17.0
    assert result["flowspec"]["best_controller_horizon_candidate"] == "wall_best"
    assert result["flowspec"]["best_controller_horizon_wall_p50_ms"] == 16.0
    assert result["comparison"]["flowspec_best_full_chunk_speedup_vs_vla_cpp_percent"] == pytest.approx(
        (38.6 / 17.0 - 1.0) * 100.0
    )
    assert result["comparison"]["measured_latency_win_on_declared_full_chunk_protocol"] is True
    assert result["comparison"]["beats_vla_cpp_on_matched_full_chunk_wall_latency"] is False
    assert result["cross_runtime_action_equivalence_verified"] is False
    assert result["comparison"]["controller_horizon_result_excluded_from_full_chunk_sota_claim"] is True
    assert result["vla_cpp"]["commit"] == "cpp123"


def test_comparison_refuses_unmatched_input_recipe():
    agentic = {
        "evaluations": [],
        "provenance": {"batch": 2, "steps": 10, "input_recipe": "random input"},
    }
    result = build_comparison([40.0], agentic)
    assert result["matched_protocol"] is False
    assert result["comparison"]["beats_vla_cpp_on_matched_full_chunk_wall_latency"] is False


def test_base_checkpoint_cannot_be_reported_as_libero_match():
    agentic = {"provenance": {"batch": 1, "steps": 10,
        "checkpoint_name": "smolvla_base", "device": "RTX 5090",
        "input_recipe": "vla.cpp src/serving/vla-bench.cpp exact synthetic recipe"},
        "evaluations": [{"candidate": "baseline", "correct": True,
                         "wall_p50_ms": 10.0, "comparison_scope": "full_chunk"}]}
    result = build_comparison([25.0, 27.0], agentic)
    assert result["vla_cpp"]["p50_ms_median"] == 26.0
    assert not result["matched_protocol"]
    assert not result["comparison"]["measured_latency_win_on_declared_full_chunk_protocol"]
