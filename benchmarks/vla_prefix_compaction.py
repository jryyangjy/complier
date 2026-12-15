#!/usr/bin/env python3
"""Matched real-LIBERO ablation for request-prefix compaction.

Run eager first, then graph and compact in independent fresh processes.
Both optimized arms use exactly the same explicit-input LICM / fusion plan;
the sole added transformation in compact is request-scoped prefix packing.
"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import statistics
import time

import torch
from ai_compiler.compiler import execute_plan
from ai_compiler.plan import CompilePlan
from ai_compiler.prefix_compaction import install_request_compaction
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--policy", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--plan", type=Path, required=True)
    ap.add_argument("--arm", choices=["eager", "graph", "compact"], required=True)
    ap.add_argument("--iters", type=int, default=60)
    args = ap.parse_args()
    assert torch.cuda.is_available() and "5090" in torch.cuda.get_device_name(0)
    assert args.iters >= 20
    files = [f for t in sorted(args.run.glob("task_[012]"))
             for f in sorted((t / "eager/calibration").glob("chunk_*.pt"))[:4]]
    assert len(files) >= 6 and len({f.parent.parent.parent.name for f in files}) >= 2
    data = [torch.load(f, map_location="cpu", weights_only=False) for f in files]
    sample_ids = [str(f.relative_to(args.run)) for f in files]
    # Fixed controls: full model, weights, inputs, initial noise, Euler steps.
    # No alternate precision or shortened solver.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    policy = SmolVLAPolicy.from_pretrained(args.policy).to("cuda").eval()
    policy.config.device = "cuda"
    assert policy.config.num_steps == 10
    model = policy.model
    raw_step = model.denoise_step

    def inputs(i):
        d = data[i]
        return ({k: v.to("cuda").clone() if torch.is_tensor(v) else copy.deepcopy(v)
                 for k, v in d["batch"].items()}, d["noise"].to("cuda").clone())

    def predict(i):
        b, n = inputs(i)
        policy.reset()
        return policy.predict_action_chunk(b, noise=n)

    results = {"arm": args.arm, "sample_ids": sample_ids, "threshold": 0.03,
               "hardware": torch.cuda.get_device_name(0),
               "device_capability": torch.cuda.get_device_capability(0),
               "torch": torch.__version__, "num_steps": policy.config.num_steps,
               "plan_sha256": hashlib.sha256(args.plan.read_bytes()).hexdigest()}
    cleanup = None
    compact_cleanup = None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.reference.parent.mkdir(parents=True, exist_ok=True)
    try:
        with torch.inference_mode():
            if args.arm == "eager":
                counts, lengths = [], []
                def observe(prefix_pad_masks, past_key_values, x_t, timestep):
                    counts.extend(prefix_pad_masks.sum(1).tolist())
                    lengths.append(prefix_pad_masks.shape[1])
                    return raw_step(prefix_pad_masks, past_key_values, x_t, timestep)
                model.denoise_step = observe
                try:
                    refs = [predict(i).cpu().clone() for i in range(len(data))]
                finally:
                    model.denoise_step = raw_step
                assert all(bool(torch.isfinite(x).all()) for x in refs)
                assert len(set(lengths)) == 1, "This experiment uses one fixed input shape"
                max_valid = max(counts)
                bucket = min(lengths[0], ((max_valid + 15) // 16) * 16)
                results.update(prefix_length=lengths[0], valid_counts=counts,
                               bucket=bucket, gate_pass=True)
                torch.save({"sample_ids": sample_ids, "outputs": refs,
                            "prefix_length": lengths[0], "valid_counts": counts,
                            "bucket": bucket}, args.reference)
            else:
                reference = torch.load(args.reference, map_location="cpu", weights_only=True)
                assert reference["sample_ids"] == sample_ids
                p = CompilePlan.from_dict(json.loads(args.plan.read_text()))
                assert not p.validate(), p.validate()
                assert p.cache.functionalize == "static_cache"
                assert "per_request_licm" in p.graph_passes
                assert p.denoise.cudagraph_scope == "per-unit" and not p.autotune_pin
                assert p.fp32_precision == "highest"
                results.update(plan=p.to_dict(), bucket=reference["bucket"],
                               prefix_length=reference["prefix_length"])
                if args.arm == "compact":
                    if reference["bucket"] >= reference["prefix_length"]:
                        results["status"] = "NO_PADDING_BUCKET_REDUCTION"
                        return
                    ready, compact_cleanup, counters = install_request_compaction(
                        policy, reference["bucket"])
                    results["compaction"] = counters
                b, n = inputs(0)
                t0 = time.perf_counter()
                _, report, cleanup = execute_plan(policy, b, n, p)
                results["install_s"] = time.perf_counter() - t0
                results["passes"] = report.get("passes", [])
                results["regions"] = report.get("regions", {})
                assert report.get("per_request_licm") and not report.get("stale_cache_caveat")
                if args.arm == "compact":
                    ready()
                for i in range(len(data)):
                    predict(i)
                refs = [predict(i).cpu().clone() for i in range(len(data))]
                errors = [float((a.float() - b.float()).abs().max())
                          for a, b in zip(refs, reference["outputs"])]
                results["obs_max_abs"] = errors
                results["gate_pass"] = (all(bool(torch.isfinite(x).all()) for x in refs)
                                        and max(errors) <= results["threshold"])
            # Identical synchronized steady-state measurement. Guard, gather,
            # prefill, hoisted projections and all 10 iterations are timed.
            for i in range(len(data)):
                predict(i)
            torch.cuda.synchronize()
            timings, walls = [], []
            for j in range(args.iters):
                b, n = inputs(j % len(data))
                policy.reset()
                torch.cuda.synchronize()
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                w = time.perf_counter()
                start.record()
                policy.predict_action_chunk(b, noise=n)
                end.record()
                torch.cuda.synchronize()
                walls.append((time.perf_counter() - w) * 1000)
                timings.append(start.elapsed_time(end))
            results.update(p50_ms=statistics.median(timings),
                           p95_ms=sorted(timings)[int(.95*(len(timings)-1))],
                           wall_p50_ms=statistics.median(walls),
                           latency_ms=timings, wall_latency_ms=walls,
                           peak_alloc_bytes=torch.cuda.max_memory_allocated())
            if args.arm == "compact":
                assert counters["packed_requests"] > 0
                assert counters["fallback_requests"] == 0, "Calibration arm must actually use packed IR"
            results["status"] = "PASS" if results["gate_pass"] else "GATE_FAIL"
    except Exception as exc:
        results["error"] = repr(exc)
        raise
    finally:
        if cleanup is not None:
            cleanup()
        if compact_cleanup is not None:
            compact_cleanup()
        args.output.write_text(json.dumps(results, indent=2, default=str))
        print(json.dumps({k:v for k,v in results.items()
                          if k not in ("latency_ms","wall_latency_ms")}, indent=2, default=str))


if __name__ == "__main__":
    main()
