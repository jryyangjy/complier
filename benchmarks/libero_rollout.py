"""Closed-loop LIBERO demonstration, separate from the frozen course benchmark.

Uses the official LeRobot evaluator, checkpoint, preprocessing, action queue
and renderer. The FlowSpec arm installs an unpinned, workload-adapted plan
on its first real observation; it must pass a same-input numerical check
before issuing actions. Never reuse the synthetic-input pin table.
"""
import atexit
import json
import os
import statistics
import sys
import time
from pathlib import Path

import torch
from lerobot.scripts import lerobot_eval as ev

ROOT = Path(os.environ["FLOWSPEC_HOME"])
ARM = os.environ["FLOWSPEC_DEMO_ARM"]
OUT = Path(os.environ["FLOWSPEC_DEMO_OUTPUT"])
record = {"arm": ARM, "checkpoint": "lerobot/smolvla_libero",
          "task": "libero_spatial", "task_id": 0, "seed": 42,
          "latency_ms": [], "scope": "closed-loop simulation; independent demo workload"}
cleanup = None
def save():
    ts = sorted(record["latency_ms"])
    if ts:
        record["n_chunks"] = len(ts)
        record["p50_ms"] = statistics.median(ts)
        record["p95_ms"] = ts[min(len(ts)-1, int(.95*len(ts)))]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "flowspec_demo_metrics.json").write_text(json.dumps(record, indent=2))
atexit.register(save)

def demo_plan():
    from ai_compiler.plan import CompilePlan
    d = json.loads((ROOT / "configs/final_plans/B1.json").read_text())
    d.pop("_comment", None)
    d.pop("autotune_pin", None)
    d.pop("robust", None)
    # LIBERO has different observation/feature shapes and a different checkpoint.
    # Reuse transformations, not the base-model tuning table or its speed claim.
    d["prefill"]["mode"] = "reduce-overhead"
    d["prefill"]["vision"] = "cg_consolidated"
    d["denoise"]["mode"] = "reduce-overhead"
    d["attention_qk_dtype"] = "fp32"
    d["fp32_precision"] = "highest"
    p = CompilePlan.from_dict(d)
    return p

make_policy_orig = ev.make_policy
def make_policy(*args, **kwargs):
    global cleanup
    policy = make_policy_orig(*args, **kwargs)
    original_chunk = policy._get_action_chunk
    device = torch.device(policy.config.device)
    rng = torch.Generator(device=device).manual_seed(2026)
    installed = False

    def chunk(batch, *, noise=None, **kw):
        nonlocal installed
        global cleanup
        if noise is None:
            b = batch["observation.state"].shape[0]
            noise = torch.randn((b, policy.config.chunk_size, policy.config.max_action_dim),
                                generator=rng, device=device, dtype=torch.float32)
        with torch.inference_mode():
            if ARM == "flowspec" and not installed:
                from ai_compiler.compiler import execute_plan
                p = demo_plan()
                record["plan"] = p.to_dict()
                policy._get_action_chunk = original_chunk
                try:
                    ref = original_chunk(dict(batch), noise=noise, **kw).detach().clone()
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    _, report, cleanup = execute_plan(policy, dict(batch), noise, p)
                    torch.compiler.cudagraph_mark_step_begin()
                    result = original_chunk(dict(batch), noise=noise, **kw)
                    torch.cuda.synchronize()
                    error = float((result.float() - ref.float()).abs().max().item())
                    finite = bool(torch.isfinite(result).all())
                    passed = result.shape == ref.shape and finite and error <= 0.03
                    record["first_observation_check"] = {"shape": list(result.shape),
                        "max_abs": error, "finite": finite, "threshold": 0.03, "pass": passed}
                    record["install_and_first_call_s"] = time.perf_counter()-t0
                    record["installed_passes"] = report.get("passes", [])
                    save()
                    if not passed:
                        raise RuntimeError(f"LIBERO first-observation numerical gate failed: {error}")
                    # Exclude setup and first-call compilation from steady-state latency.
                    for _ in range(3):
                        torch.compiler.cudagraph_mark_step_begin()
                        original_chunk(dict(batch), noise=noise, **kw)
                    torch.cuda.synchronize()
                    installed = True
                finally:
                    policy._get_action_chunk = chunk
            if ARM == "flowspec":
                torch.compiler.cudagraph_mark_step_begin()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            out = original_chunk(batch, noise=noise, **kw)
            end.record()
            torch.cuda.synchronize()
            record["latency_ms"].append(start.elapsed_time(end))
            return out

    policy._get_action_chunk = chunk
    return policy

if __name__ == "__main__":
    if ARM not in {"eager", "flowspec"}:
        raise ValueError(ARM)
    print("GPU:", torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0), flush=True)
    assert torch.cuda.is_available() and "5090" in torch.cuda.get_device_name(0)
    ev.make_policy = make_policy
    try:
        ev.main()
        record["evaluation_completed"] = True
    except BaseException as exc:
        record["error"] = repr(exc)
        raise
    finally:
        if cleanup is not None:
            cleanup()
        save()
