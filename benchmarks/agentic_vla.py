#!/usr/bin/env python3
"""Run the VLA-aware compiler agent with one isolated GPU process per candidate."""
from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks"))

from ai_compiler.agentic import analyze_vla, VLAAgenticCompiler
from ai_compiler.ai_strategy import profile_context_info
from ai_compiler.llm_planner import planner_from_env
from ai_compiler.plan import CompilePlan
from p2_multilevel import CKPT


def _slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("_")[:80] or "candidate"


def run_isolated_candidate(plan, candidate_name, args, worker_dir, worker_runs):
    """Execute one CompilePlan in a fresh process and return its measured metrics."""
    sequence = len(worker_runs) + 1
    stem = f"{sequence:02d}_{_slug(candidate_name)}"
    plan_path = worker_dir / f"{stem}.plan.json"
    output_path = worker_dir / f"{stem}.result.json"
    log_path = worker_dir / f"{stem}.log"
    worker_script = ROOT / "benchmarks" / "agentic_vla_worker.py"

    worker_dir.mkdir(parents=True, exist_ok=True)
    plan_path.write_text(json.dumps(
        plan.to_dict(), indent=2, ensure_ascii=False, default=str))
    if output_path.exists():
        output_path.unlink()

    command = [
        sys.executable, str(worker_script),
        "--plan", str(plan_path),
        "--output", str(output_path),
        "--candidate", str(candidate_name),
        "--checkpoint", str(Path(args.checkpoint).resolve()),
        "--batch", str(args.batch),
        "--seed", str(args.seed),
        "--warmup", str(args.warmup),
        "--iters", str(args.iters),
        "--reps", str(args.reps),
    ]
    reference_output_path = worker_dir / "baseline_reference.pt"
    if candidate_name == "baseline":
        command.extend(["--save-reference-output", str(reference_output_path)])
    else:
        if not reference_output_path.is_file():
            raise RuntimeError(
                f"candidate {candidate_name} cannot run before the frozen baseline output exists")
        command.extend(["--reference-output", str(reference_output_path)])
    env = os.environ.copy()
    env["PYTHONFAULTHANDLER"] = "1"
    cache_dir = worker_dir / "inductor_cache" / stem
    pin_dir = worker_dir / "pin_cache" / stem
    ir_dir = worker_dir / "ir" / stem
    for path in (cache_dir, pin_dir, ir_dir):
        path.mkdir(parents=True, exist_ok=True)
    env["TORCHINDUCTOR_CACHE_DIR"] = str(cache_dir)
    env["FLOWSPEC_PIN_CACHE_BASE"] = str(pin_dir)
    env["FLOWSPEC_ARTIFACTS"] = str(ir_dir)
    started = time.perf_counter()
    return_code = None
    timed_out = False
    try:
        with log_path.open("w") as log:
            completed = subprocess.run(
                command, cwd=ROOT, env=env, stdout=log,
                stderr=subprocess.STDOUT, text=True,
                timeout=args.worker_timeout, check=False)
        return_code = int(completed.returncode)
    except subprocess.TimeoutExpired:
        timed_out = True

    elapsed = round(time.perf_counter() - started, 3)
    payload = {}
    if output_path.exists():
        try:
            payload = json.loads(output_path.read_text())
        except Exception as exc:
            payload = {"status": "INVALID_RESULT",
                       "error": f"{type(exc).__name__}: {exc}"}

    record = {
        "candidate": candidate_name,
        "sequence": sequence,
        "return_code": return_code,
        "timed_out": timed_out,
        "elapsed_s": elapsed,
        "plan": str(plan_path),
        "result": str(output_path),
        "log": str(log_path),
        "inductor_cache": str(cache_dir),
        "pin_cache": str(pin_dir),
        "ir": str(ir_dir),
        "worker_status": payload.get("status"),
        "reference_output": str(reference_output_path),
        "reference_kind": payload.get("reference_kind"),
    }
    worker_runs.append(record)

    if timed_out:
        raise RuntimeError(
            f"isolated worker timed out after {args.worker_timeout}s; log={log_path}")
    if return_code != 0 or payload.get("status") != "COMPLETED":
        try:
            tail = log_path.read_text(errors="replace")[-3000:]
        except Exception:
            tail = ""
        raise RuntimeError(
            f"isolated worker failed: exit={return_code}, "
            f"status={payload.get('status')}, result={output_path}, "
            f"log={log_path}\n{tail}")

    worker_checkpoint = (payload.get("provenance") or {}).get("checkpoint")
    if worker_checkpoint != str(Path(args.checkpoint).resolve()):
        raise RuntimeError(f"isolated worker checkpoint mismatch: {worker_checkpoint!r}")
    metrics = payload.get("metrics")
    if not isinstance(metrics, dict):
        raise RuntimeError(f"isolated worker returned no metrics: {output_path}")
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, default=Path(CKPT))
    ap.add_argument("--batch", type=int, choices=[1, 2], default=1)
    ap.add_argument("--budget", type=int, default=11)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--worker-timeout", type=int, default=3600)
    ap.add_argument("--tol", type=float, default=0.03)
    args = ap.parse_args()

    print("hostname:", socket.gethostname(), flush=True)
    try:
        print("nvidia-smi:", subprocess.run(
            ["nvidia-smi", "--query-gpu=name,uuid,compute_cap",
             "--format=csv,noheader"], capture_output=True, text=True,
            timeout=20).stdout.strip(), flush=True)
    except Exception as exc:
        print("nvidia-smi unavailable:", exc, flush=True)
    gpu_inventory = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,uuid,compute_cap",
         "--format=csv,noheader"], capture_output=True, text=True,
        timeout=20).stdout.strip()
    if "5090" not in gpu_inventory:
        raise RuntimeError(f"RTX 5090 GPU allocation required, got: {gpu_inventory}")
    plan_path = ROOT / "configs" / "final_plans" / f"B{args.batch}.json"
    raw = json.loads(plan_path.read_text())
    baseline = CompilePlan.from_dict(raw, source="agentic-vla")

    # The controller only needs module structure and tensor metadata. Keep its
    # model on CPU; every measured candidate gets a fresh CUDA-owning worker.
    from lerobot.policies.smolvla import SmolVLAPolicy
    checkpoint = args.checkpoint.resolve(strict=True)
    is_base_checkpoint = checkpoint == Path(CKPT).resolve()
    policy = SmolVLAPolicy.from_pretrained(str(checkpoint)).to('cpu').eval()
    architecture = analyze_vla(policy, profile=profile_context_info() if is_base_checkpoint else None)
    architecture["batch_size"] = int(args.batch)
    try:
        from ai_compiler.vla_kernel_patch import load_vla_vision_winners
        architecture["vision_gemm_available"] = bool(
            load_vla_vision_winners(args.batch))
    except Exception:
        architecture["vision_gemm_available"] = False

    # Reuse prior paired E2E evidence: the B=1 vision-only tier did not beat
    # baseline, and vision+action was within the 0.5% noise band of action-only.
    vision_e2e_path = (
        ROOT / "results" / f"agentic_vla_B{args.batch}_vla_split_v1.json")
    if is_base_checkpoint and architecture["vision_gemm_available"] and vision_e2e_path.exists():
        prior = json.loads(vision_e2e_path.read_text())
        rows = {r.get("candidate"): r for r in prior.get("evaluations", [])}
        base = rows.get("baseline", {}).get("p50")
        action = rows.get("vla_action_gemm", {}).get("p50")
        vision = rows.get("vla_vision_gemm", {}).get("p50")
        combined = rows.get("vla_combined_gemm", {}).get("p50")
        if (base is not None and action is not None and vision is not None
                and combined is not None
                and vision >= base * 0.995
                and combined >= action * 0.995):
            architecture["vision_gemm_available"] = False
            architecture["vision_gemm_e2e_rejected"] = {
                "evidence": str(vision_e2e_path.relative_to(ROOT)),
                "baseline_p50_ms": base, "action_p50_ms": action,
                "vision_only_p50_ms": vision, "combined_p50_ms": combined,
                "reason": "vision-only did not beat baseline; combined gain over action-only was below 0.5%",
            }

    print("VLA architecture:", json.dumps(
        architecture, indent=2, default=str), flush=True)
    del policy

    planner_init_error = None
    try:
        planner = planner_from_env()
    except Exception as exc:
        planner = None
        planner_init_error = f"{type(exc).__name__}: {str(exc)[:300]}"
    planner_name = getattr(planner, "name", "structural") if planner else "structural"
    agent = VLAAgenticCompiler(
        architecture, baseline, planner=planner,
        correctness_gate=float(args.tol))
    tag = args.tag or f"B{args.batch}_s{architecture['flow_matching_steps']}"
    run_stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    worker_dir = (
        ROOT / "results" / "agentic_vla_workers" / f"{tag}_{run_stamp}")
    worker_runs = []

    def evaluate(plan):
        candidate = next(
            (c for c in agent.candidates
             if c.plan.execution_fingerprint() == plan.execution_fingerprint()),
            None)
        name = candidate.name if candidate is not None else "unregistered_candidate"
        return run_isolated_candidate(
            plan, name, args, worker_dir, worker_runs)

    result = agent.run(evaluate, budget=args.budget)
    repo_commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
        text=True).stdout.strip()
    if not repo_commit and (ROOT / "commit.sha").exists():
        repo_commit = (ROOT / "commit.sha").read_text().strip()
    result["provenance"] = {
        "repo_commit": repo_commit,
        "plan_source": str(plan_path.relative_to(ROOT)),
        "checkpoint": str(checkpoint),
        "checkpoint_name": checkpoint.name,
        "batch": args.batch,
        "steps": int(architecture["flow_matching_steps"]),
        "seed": args.seed,
        "warmup": args.warmup,
        "iters": args.iters,
        "reps": args.reps,
        "device": gpu_inventory,
        "correctness_tolerance": float(args.tol),
        "planner": planner_name,
        "planner_init_error": planner_init_error,
        "candidate_process_isolation": True,
        "input_recipe": (
            "vla.cpp src/serving/vla-bench.cpp exact synthetic recipe"
            if args.batch == 1 else "FlowSpec fixed-shape synthetic recipe (batch>1)"
        ),
        "worker_timeout_s": int(args.worker_timeout),
        "worker_dir": str(worker_dir.relative_to(ROOT)),
    }
    result["worker_runs"] = worker_runs

    out = ROOT / "results" / f"agentic_vla_{tag}.json"
    out.write_text(json.dumps(
        result, indent=2, ensure_ascii=False, default=str))
    print(json.dumps({
        "best_candidate": result["best_candidate"],
        "baseline_p50_ms": result["baseline_p50_ms"],
        "best_p50_ms": result["best_p50_ms"],
        "best_wall_candidate": result.get("best_wall_candidate"),
        "best_wall_p50_ms": result.get("best_wall_p50_ms"),
        "baseline_wall_p50_ms": result.get("baseline_wall_p50_ms"),
        "worker_runs": worker_runs,
        "evaluations": [
            {k: row.get(k) for k in (
                "candidate", "status", "correct", "max_abs_diff", "p50",
                "p95", "wall_p50_ms", "p50_min", "p50_max", "per_rep_p50")}
            for row in result["evaluations"]],
        "output": str(out),
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
