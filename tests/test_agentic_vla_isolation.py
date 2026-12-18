"""CPU tests for isolated candidate execution and result aggregation."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ai_compiler.plan import CompilePlan
from benchmarks import agentic_vla as controller
from benchmarks.agentic_vla_worker import aggregate_measurements


def _plan():
    return CompilePlan.from_dict({
        "graph_passes": [],
        "prefill": {"compile": True, "mode": "default", "scope": "prefill"},
        "denoise": {
            "compile": True, "mode": "reduce-overhead", "cudagraph": True,
            "granularity": 1, "cudagraph_scope": "per-unit",
        },
        "cache": "static_cache",
    })


def _args():
    return SimpleNamespace(
        batch=1, seed=17, warmup=2, iters=3, reps=2, worker_timeout=60,
        checkpoint=Path("/test/checkpoints/smolvla_libero"),
    )


def test_aggregate_measurements_uses_median_and_worst_numerical_error():
    rows = [
        {
            "p50": 10.0, "p95": 12.0, "wall_p50_ms": 10.5, "finite": True,
            "max_abs_diff": 0.001, "mae": 0.0001,
            "comparison_scope": "full_chunk",
            "output_shape": [1, 50, 32], "compared_shape": [1, 50, 32],
            "peak_mem_mb": 500.0,
            "compiler_report": {"vla_passes": [{"name": "pass_a", "legal": True}]},
            "timings": {"install_s": 1.0, "first_call_s": 2.0},
        },
        {
            "p50": 12.0, "p95": 14.0, "wall_p50_ms": 12.5, "finite": True,
            "max_abs_diff": 0.003, "mae": 0.0002,
            "comparison_scope": "full_chunk",
            "output_shape": [1, 50, 32], "compared_shape": [1, 50, 32],
            "peak_mem_mb": 550.0,
            "compiler_report": {"vla_passes": [{"name": "pass_a", "legal": True}]},
            "timings": {"install_s": 1.5, "first_call_s": 2.5},
        },
    ]
    result = aggregate_measurements(rows, requested_reps=2)
    assert result["p50"] == 11.0
    assert result["p95"] == 13.0
    assert result["wall_p50_ms"] == 11.5
    assert result["max_abs_diff"] == 0.003
    assert result["peak_mem_mb"] == 550.0
    assert result["reps"] == 2
    assert result["finite"] is True


def test_aggregate_measurements_rejects_partial_candidate_runs():
    rows = [{"p50": 10.0, "max_abs_diff": 0.001}, {"error": "CUDA graph failed"}]
    with pytest.raises(RuntimeError, match="completed 1/2 reps"):
        aggregate_measurements(rows, requested_reps=2)


def test_candidate_is_run_in_fresh_worker_and_result_is_read(monkeypatch, tmp_path):
    plan = _plan()
    worker_runs = []
    args = _args()

    def fake_run(command, cwd, env, stdout, stderr, text, timeout, check):
        assert command[0] == sys.executable
        assert command[1].endswith("agentic_vla_worker.py")
        assert "--candidate" in command
        assert command[command.index("--checkpoint") + 1] == str(args.checkpoint.resolve())
        assert "--reference-output" in command
        assert Path(command[command.index("--reference-output") + 1]).read_bytes() == b"frozen baseline"
        output_path = Path(command[command.index("--output") + 1])
        plan_path = Path(command[command.index("--plan") + 1])
        assert json.loads(plan_path.read_text())["denoise"]["cudagraph_scope"] == "per-unit"
        output_path.write_text(json.dumps({
            "status": "COMPLETED",
            "provenance": {"checkpoint": str(_args().checkpoint.resolve())},
            "metrics": {
                "p50": 9.5, "p95": 10.5, "finite": True,
                "max_abs_diff": 0.002, "compiler_report": {},
            },
        }))
        return SimpleNamespace(returncode=0)

    worker_dir = tmp_path / "workers"
    worker_dir.mkdir()
    (worker_dir / "baseline_reference.pt").write_bytes(b"frozen baseline")
    monkeypatch.setattr(controller.subprocess, "run", fake_run)
    metrics = controller.run_isolated_candidate(
        plan, "candidate_a", args, worker_dir, worker_runs)
    assert metrics["p50"] == 9.5
    assert metrics["max_abs_diff"] == 0.002
    assert worker_runs[0]["return_code"] == 0
    assert worker_runs[0]["worker_status"] == "COMPLETED"
    assert Path(worker_runs[0]["log"]).exists()


def test_baseline_worker_freezes_compiled_reference_for_later_candidates(monkeypatch, tmp_path):
    plan = _plan()
    worker_runs = []
    worker_dir = tmp_path / "workers"

    def fake_run(command, cwd, env, stdout, stderr, text, timeout, check):
        assert "--save-reference-output" in command
        reference_path = Path(command[command.index("--save-reference-output") + 1])
        reference_path.write_bytes(b"compiled baseline tensor")
        output_path = Path(command[command.index("--output") + 1])
        output_path.write_text(json.dumps({
            "status": "COMPLETED",
            "provenance": {"checkpoint": str(_args().checkpoint.resolve())},
            "reference_kind": "eager_diagnostic_for_baseline",
            "metrics": {
                "p50": 10.0, "p95": 11.0, "finite": True,
                "max_abs_diff": 0.02, "compiler_report": {},
            },
        }))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(controller.subprocess, "run", fake_run)
    metrics = controller.run_isolated_candidate(
        plan, "baseline", _args(), worker_dir, worker_runs)
    assert metrics["p50"] == 10.0
    assert (worker_dir / "baseline_reference.pt").read_bytes() == b"compiled baseline tensor"
    assert worker_runs[0]["reference_kind"] == "eager_diagnostic_for_baseline"


def test_candidate_worker_failure_is_not_silently_accepted(monkeypatch, tmp_path):
    plan = _plan()
    worker_runs = []

    def fake_run(command, cwd, env, stdout, stderr, text, timeout, check):
        output_path = Path(command[command.index("--output") + 1])
        output_path.write_text(json.dumps({
            "status": "FAILED", "error": "CUDA graph capture failed",
        }))
        return SimpleNamespace(returncode=139)

    worker_dir = tmp_path / "workers"
    worker_dir.mkdir()
    (worker_dir / "baseline_reference.pt").write_bytes(b"frozen baseline")
    monkeypatch.setattr(controller.subprocess, "run", fake_run)
    with pytest.raises(RuntimeError, match="isolated worker failed"):
        controller.run_isolated_candidate(
            plan, "candidate_bad", _args(), worker_dir, worker_runs)
    assert worker_runs[0]["return_code"] == 139
    assert worker_runs[0]["worker_status"] == "FAILED"


def test_isolated_worker_rejects_a_checkpoint_mismatch(monkeypatch, tmp_path):
    worker_dir = tmp_path / "workers"
    worker_dir.mkdir()
    (worker_dir / "baseline_reference.pt").write_bytes(b"frozen")
    def fake_run(command, **kwargs):
        output_path = Path(command[command.index("--output") + 1])
        output_path.write_text(json.dumps({
            "status": "COMPLETED", "metrics": {"p50": 9.0},
            "provenance": {"checkpoint": "/test/checkpoints/smolvla_base"},
        }))
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(controller.subprocess, "run", fake_run)
    with pytest.raises(RuntimeError, match="checkpoint mismatch"):
        controller.run_isolated_candidate(_plan(), "candidate", _args(), worker_dir, [])
