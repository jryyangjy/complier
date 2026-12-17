#!/usr/bin/env python3
"""Compare isolated FlowSpec agentic VLA results with matched vla.cpp timings."""
from __future__ import annotations

import argparse
import json
import math
import re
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
    best_wall = min(
        wall_valid, key=lambda row: float(row["wall_p50_ms"])
    ) if wall_valid else None

    cpp_median = sorted(float(x) for x in cpp_p50s)[len(cpp_p50s) // 2]
    batch = provenance.get("batch")
    steps = provenance.get("steps")
    recipe = str(provenance.get("input_recipe") or "")
    matched = (
        batch == 1 and steps == 10
        and "vla.cpp src/serving/vla-bench.cpp exact synthetic recipe" in recipe
    )

    baseline_wall = baseline.get("wall_p50_ms") if baseline else None
    best_wall_ms = best_wall.get("wall_p50_ms") if best_wall else None
    best_correct = bool(best_wall and best_wall.get("correct"))
    best_speedup = _speedup_percent(cpp_median, best_wall_ms)
    baseline_speedup = _speedup_percent(cpp_median, baseline_wall)
    incremental = _speedup_percent(baseline_wall, best_wall_ms)

    return {
        "format": "flowspec-vla-cpp-matched-comparison-v1",
        "status": "COMPLETED",
        "matched_protocol": matched,
        "device": provenance.get("device"),
        "checkpoint": "SmolVLA LIBERO checkpoint (same source checkpoint; GGUF conversion for vla.cpp)",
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
            "best_wall_candidate": best_wall.get("candidate") if best_wall else None,
            "best_wall_p50_ms": best_wall_ms,
            "best_wall_p50_gpu_ms": best_wall.get("p50") if best_wall else None,
            "best_wall_max_abs_diff_vs_baseline": (
                best_wall.get("max_abs_diff") if best_wall else None
            ),
            "best_wall_correct": best_correct,
            "agent_selected_candidate": agentic.get("best_candidate"),
            "agent_selected_p50_gpu_ms": agentic.get("best_p50_ms"),
        },
        "comparison": {
            "flowspec_baseline_speedup_vs_vla_cpp_percent": baseline_speedup,
            "flowspec_best_wall_speedup_vs_vla_cpp_percent": best_speedup,
            "flowspec_incremental_speedup_vs_own_baseline_percent": incremental,
            "beats_vla_cpp_on_matched_wall_latency": bool(
                matched and best_correct and best_speedup is not None and best_speedup > 0
            ),
        },
        "limitations": [
            "Synthetic engine-only latency; this is not LIBERO closed-loop task success.",
            "The vla.cpp checkpoint is a GGUF conversion of the same local SmolVLA checkpoint; its weight storage dtype must be reported with the GGUF metadata before making a same-precision claim.",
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
