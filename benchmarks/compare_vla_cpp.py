#!/usr/bin/env python3
"""Compare isolated FlowSpec agentic VLA results with matched vla.cpp timings."""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
from pathlib import Path


def parse_cpp_p50s(text: str) -> list[float]:
    values = [
        float(match.group(1))
        for match in re.finditer(r"\bp50\s+([0-9]+(?:\.[0-9]+)?)\s*ms\b", text)
    ]
    if not values:
        raise ValueError("vla.cpp output contains no p50 latency")
    return values


def _speedup_percent(reference_ms, candidate_ms):
    try:
        reference = float(reference_ms)
        candidate = float(candidate_ms)
    except (TypeError, ValueError):
        return None
    if (not math.isfinite(reference) or not math.isfinite(candidate)
            or reference <= 0 or candidate <= 0):
        return None
    return (reference / candidate - 1.0) * 100.0


def build_comparison(cpp_p50s: list[float], agentic: dict,
                     cpp_commit=None, cpp_binary_sha256=None,
                     gguf_sha256=None) -> dict:
    provenance = agentic.get("provenance") or {}
    evaluations = agentic.get("evaluations") or []
    baseline = next(
        (row for row in evaluations if row.get("candidate") == "baseline"),
        None,
    )
    wall_valid = [
        row for row in evaluations
        if row.get("correct") and row.get("wall_p50_ms") is not None
    ]
    # vla.cpp's published/runtime benchmark computes the full 50-token chunk.
    # Compare it only with FlowSpec candidates that also compute the full chunk.
    # Controller-horizon candidates execute fewer tokens and are reported
    # separately; they are not used to claim a full-chunk SOTA win.
    full_chunk_valid = [
        row for row in wall_valid
        if row.get("comparison_scope", "full_chunk") == "full_chunk"
    ]
    horizon_valid = [
        row for row in wall_valid
        if row.get("comparison_scope") == "controller_executed_prefix"
    ]
    best_full = min(
        full_chunk_valid, key=lambda row: float(row["wall_p50_ms"])
    ) if full_chunk_valid else None
    best_horizon = min(
        horizon_valid, key=lambda row: float(row["wall_p50_ms"])
    ) if horizon_valid else None

    if not cpp_p50s or not all(math.isfinite(float(x)) and float(x) > 0 for x in cpp_p50s):
        raise ValueError("vla.cpp latency must be finite and positive")
    cpp_median = statistics.median(float(x) for x in cpp_p50s)
    batch = provenance.get("batch")
    steps = provenance.get("steps")
    recipe = str(provenance.get("input_recipe") or "")
    matched = (
        batch == 1 and steps == 10
        and provenance.get("checkpoint_name") == "smolvla_libero"
        and "5090" in str(provenance.get("device") or "")
        and "vla.cpp src/serving/vla-bench.cpp exact synthetic recipe" in recipe
    )

    baseline_wall = baseline.get("wall_p50_ms") if baseline else None
    best_full_ms = best_full.get("wall_p50_ms") if best_full else None
    best_horizon_ms = best_horizon.get("wall_p50_ms") if best_horizon else None
    best_full_correct = bool(best_full and best_full.get("correct"))
    best_speedup = _speedup_percent(cpp_median, best_full_ms)
    baseline_speedup = _speedup_percent(cpp_median, baseline_wall)
    incremental = _speedup_percent(baseline_wall, best_full_ms)

    return {
        "format": "flowspec-vla-cpp-matched-comparison-v2",
        "status": "COMPLETED" if best_full else "INCOMPLETE",
        "matched_protocol": matched,
        "device": provenance.get("device"),
        "checkpoint": provenance.get("checkpoint"),
        "weight_equivalence_verified": False,
        "cross_runtime_action_equivalence_verified": False,
        "input_recipe": {
            "views": 2,
            "image_size": 512,
            "language_tokens": 16,
            "state_dim": 8,
            "action_chunk": 50,
            "max_action_dim": 32,
            "flow_matching_steps": 10,
            "initial_noise": "identical deterministic 50x32 vector",
            "wall_timing": "input refresh + policy call + CPU action handoff",
        },
        "vla_cpp": {
            "p50_ms_per_run": [round(float(x), 3) for x in cpp_p50s],
            "p50_ms_median": round(cpp_median, 3),
            "commit": cpp_commit,
            "binary_sha256": cpp_binary_sha256,
            "gguf_sha256": gguf_sha256,
        },
        "flowspec": {
            "repo_commit": provenance.get("repo_commit"),
            "input_recipe": recipe,
            "correctness_gate_max_abs": agentic.get("correctness_gate_max_abs"),
            "baseline": {
                "p50_wall_ms": baseline_wall,
                "p50_gpu_ms": baseline.get("p50") if baseline else None,
                "max_abs_diff_vs_eager": baseline.get("max_abs_diff") if baseline else None,
                "correct": bool(baseline and baseline.get("correct")),
            },
            "best_full_chunk_candidate": best_full.get("candidate") if best_full else None,
            "best_full_chunk_wall_p50_ms": best_full_ms,
            "best_full_chunk_gpu_p50_ms": best_full.get("p50") if best_full else None,
            "best_full_chunk_max_abs_diff_vs_baseline": (
                best_full.get("max_abs_diff") if best_full else None
            ),
            "best_full_chunk_correct": best_full_correct,
            "best_controller_horizon_candidate": (
                best_horizon.get("candidate") if best_horizon else None
            ),
            "best_controller_horizon_wall_p50_ms": best_horizon_ms,
            "best_controller_horizon_max_abs_diff_vs_baseline": (
                best_horizon.get("max_abs_diff") if best_horizon else None
            ),
            "agent_selected_candidate": agentic.get("best_candidate"),
            "agent_selected_p50_gpu_ms": agentic.get("best_p50_ms"),
        },
        "comparison": {
            "flowspec_baseline_speedup_vs_vla_cpp_percent": baseline_speedup,
            "flowspec_best_full_chunk_speedup_vs_vla_cpp_percent": best_speedup,
            "flowspec_incremental_full_chunk_speedup_vs_own_baseline_percent": incremental,
            "measured_latency_win_on_declared_full_chunk_protocol": bool(
                matched and best_full_correct and best_speedup is not None and best_speedup > 0
            ),
            # Identical checkpoint names and synthetic shapes are insufficient:
            # prove source-weight identity and cross-runtime action agreement
            # before promoting a speed result to a SOTA claim.
            "beats_vla_cpp_on_matched_full_chunk_wall_latency": False,
            "controller_horizon_result_excluded_from_full_chunk_sota_claim": True,
        },
        "limitations": [
            "Synthetic engine-only latency; this is not LIBERO closed-loop task success.",
            "Controller-horizon candidates execute fewer action tokens than the full-chunk vla.cpp baseline; they are reported separately and excluded from the full-chunk SOTA comparison.",
            "The checkpoint name alone does not establish source-weight identity, equivalent precision, or cross-runtime action correctness. Those checks are required before a SOTA claim.",
        ],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpp-output", type=Path, required=True)
    parser.add_argument("--agentic-output", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpp-commit")
    parser.add_argument("--cpp-binary-sha256")
    parser.add_argument("--gguf-sha256")
    args = parser.parse_args()

    cpp_p50s = parse_cpp_p50s(args.cpp_output.read_text())
    agentic = json.loads(args.agentic_output.read_text())
    result = build_comparison(
        cpp_p50s, agentic,
        cpp_commit=args.cpp_commit,
        cpp_binary_sha256=args.cpp_binary_sha256,
        gguf_sha256=args.gguf_sha256,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
