#!/usr/bin/env python
"""Run the autonomous VLA-aware compiler agent on a real SmolVLA workload."""
from __future__ import annotations
import argparse, json, os, socket, subprocess, sys, statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks"))

import torch
from ai_compiler.agentic import analyze_vla, VLAAgenticCompiler
from ai_compiler.ai_strategy import profile_context_info
from ai_compiler.plan import CompilePlan
from p2_multilevel import measure
from run_smolvla import build_batch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, choices=[1, 2], default=1)
    ap.add_argument("--budget", type=int, default=8)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--ckpt",
        default=os.path.join(
            os.environ.get("FLOWSPEC_DATA", "/cluster/data/users/yjy/FlowSpec"),
            "checkpoints", "smolvla_base",
        ),
    )
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    print("hostname:", socket.gethostname(), flush=True)
    try:
        print("nvidia-smi:", subprocess.run(
            ["nvidia-smi", "--query-gpu=name,uuid,compute_cap",
             "--format=csv,noheader"], capture_output=True, text=True,
            timeout=20).stdout.strip(), flush=True)
    except Exception as exc:
        print("nvidia-smi unavailable:", exc, flush=True)
    assert torch.cuda.is_available(), "RTX 5090 GPU node required"
    print("torch:", torch.__version__, "capability:",
          torch.cuda.get_device_capability(0), flush=True)

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    generator = torch.Generator().manual_seed(args.seed)
    from lerobot.policies.smolvla import SmolVLAPolicy
    policy = SmolVLAPolicy.from_pretrained(args.ckpt).to("cuda")
    policy.config.device = "cuda"
    policy.eval()
    checkpoint_name = Path(args.ckpt).name
    batch, noise = build_batch(policy, "cuda", generator, B=args.batch)
    with torch.inference_mode():
        reference = policy.predict_action_chunk(batch, noise=noise).detach().cpu()

    plan_path = ROOT / "configs" / "final_plans" / f"B{args.batch}.json"
    raw = json.loads(plan_path.read_text())
    baseline = CompilePlan.from_dict(raw, source="agentic-vla")
    profile = profile_context_info() if checkpoint_name == "smolvla_base" else None
    architecture = analyze_vla(policy, profile=profile)
    architecture["checkpoint_name"] = checkpoint_name
    image_inputs = {
        key: value for key, value in batch.items()
        if torch.is_tensor(value) and value.ndim == 5
    }
    architecture["runtime_input"] = {
        "image_tensors": {key: list(value.shape) for key, value in image_inputs.items()},
        "image_tensor_count": len(image_inputs),
        "state_tensors": {
            key: list(value.shape) for key, value in batch.items()
            if torch.is_tensor(value) and "state" in key
        },
        "language_tensors": {
            key: list(value.shape) for key, value in batch.items()
            if torch.is_tensor(value) and ("language" in key or "token" in key)
        },
        "language_active_tokens_per_sample": (
            next((value.sum(dim=-1).detach().cpu().tolist()
                  for key, value in batch.items()
                  if torch.is_tensor(value) and "attention_mask" in key), None)
        ),
        "noise_shape": list(noise.shape),
    }
    architecture["batch_size"] = int(args.batch)
    try:
        from ai_compiler.vla_kernel_patch import load_vla_vision_winners
        architecture["vision_gemm_available"] = (
            bool(load_vla_vision_winners(args.batch))
            if checkpoint_name == "smolvla_base" else False
        )
    except Exception:
        architecture["vision_gemm_available"] = False
    # Reuse prior paired E2E evidence: the B=1 vision-only tier did not beat
    # baseline, and vision+action was within the 0.5% noise band of action-only.
    # Keep the microbench artifact, but prune this component from the next search.
    vision_e2e_path = ROOT / "results" / f"agentic_vla_B{args.batch}_vla_split_v1.json"
    if (checkpoint_name == "smolvla_base"
            and architecture["vision_gemm_available"] and vision_e2e_path.exists()):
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
    print("VLA architecture:", json.dumps(architecture, indent=2), flush=True)

    agent = VLAAgenticCompiler(architecture, baseline)

    def evaluate(plan):
        # Repeated independent capture/measure/rollback rounds. The agent sees
        # the median, while raw repetitions and worst-case numerical drift stay
        # in the artifact so sub-percent noise cannot masquerade as a win.
        reps = []
        for rep in range(args.reps):
            try:
                # Finite-step partial evaluation does not truncate the action
                # chunk. It must preserve every predicted action, not merely the
                # controller-consumed prefix. Only causal truncation narrows the
                # comparison scope.
                horizon = (
                    int(plan.architecture["executed_horizon_steps"])
                    if plan.architecture.get("executed_horizon") == "causal_truncate"
                    else None
                )
                m = measure(policy, batch, noise, plan, warm=args.warmup,
                            iters=args.iters, ref=reference,
                            compare_prefix_length=horizon)
                reps.append(m)
                print(
                    f"  rep={rep+1}/{args.reps} wall_p50={m['wall_p50_ms']:.3f} "
                    f"gpu_p50={m['p50']:.3f} wall_p95={m['wall_p95_ms']:.3f} "
                    f"max_abs={m['max_abs_diff']:.6f}",
                    flush=True,
                )
            except Exception as exc:
                msg = f"{type(exc).__name__}: {str(exc)[:500]}"
                print(f"  rep={rep+1}/{args.reps} ERROR {msg}", flush=True)
                reps.append({"error": msg})
        ok = [m for m in reps if "p50" in m]
        if not ok:
            raise RuntimeError("all repeated measurements failed: " +
                               "; ".join(m["error"] for m in reps))
        worst = max(ok, key=lambda m: m.get("max_abs_diff") or 0.0)
        wall_p50s = [m["wall_p50_ms"] for m in ok]
        wall_p95s = [m["wall_p95_ms"] for m in ok]
        gpu_p50s = [m["p50"] for m in ok]
        gpu_p95s = [m["p95"] for m in ok]
        return {
            # Agent selection uses host wall latency, the end-to-end quantity
            # comparable with vla.cpp and user-visible control latency.
            "p50": round(statistics.median(wall_p50s), 3),
            "p95": round(statistics.median(wall_p95s), 3),
            "wall_p50_ms": round(statistics.median(wall_p50s), 3),
            "wall_p95_ms": round(statistics.median(wall_p95s), 3),
            "p50_min": min(wall_p50s),
            "p50_max": max(wall_p50s),
            "per_rep_p50": wall_p50s,
            "p50_gpu_ms": round(statistics.median(gpu_p50s), 3),
            "p95_gpu_ms": round(statistics.median(gpu_p95s), 3),
            "per_rep_p50_gpu_ms": gpu_p50s,
            "reps": len(ok), "finite": all(m["finite"] for m in ok),
            "max_abs_diff": worst.get("max_abs_diff"),
            "mae": worst.get("mae"),
            "comparison_scope": worst.get("comparison_scope"),
            "output_shape": worst.get("output_shape"),
            "compared_shape": worst.get("compared_shape"),
            "peak_mem_mb": max(m["peak_mem_mb"] for m in ok),
            "compiler_report": ok[-1].get("compiler_report", {}),
            "timings": {
                "install_s_max": max(m["timings"]["install_s"] for m in ok),
                "first_call_s_max": max(m["timings"]["first_call_s"] for m in ok),
            },
        }

    tag = args.tag or f"{checkpoint_name}_B{args.batch}_s{policy.config.num_steps}"
    out = ROOT / "results" / f"agentic_vla_{tag}.json"
    partial_out = out.with_name(out.stem + ".partial.json")
    provenance = {
        "repo_commit": subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
            text=True).stdout.strip(),
        "plan_source": str(plan_path.relative_to(ROOT)),
        "checkpoint": str(args.ckpt),
        "checkpoint_name": checkpoint_name,
        "batch": args.batch,
        "steps": int(policy.config.num_steps),
        "seed": args.seed,
        "warmup": args.warmup,
        "iters": args.iters,
        "reps": args.reps,
        "device": torch.cuda.get_device_name(0),
    }

    def checkpoint(snapshot):
        snapshot["provenance"] = provenance
        tmp = partial_out.with_suffix(".tmp")
        tmp.write_text(json.dumps(
            snapshot, indent=2, ensure_ascii=False, default=str
        ))
        tmp.replace(partial_out)

    result = agent.run(evaluate, budget=args.budget, on_round=checkpoint)
    result["provenance"] = provenance
    result["status"] = "COMPLETED"
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False, default=str))
    partial_out.unlink(missing_ok=True)
    print(json.dumps({
        "best_candidate": result["best_candidate"],
        "baseline_p50_wall_ms": result["baseline_p50_ms"],
        "best_p50_wall_ms": result["best_p50_ms"],
        "baseline_p50_gpu_ms": result.get("baseline_p50_gpu_ms"),
        "best_p50_gpu_ms": result.get("best_p50_gpu_ms"),
        "evaluations": [
            {k: r.get(k) for k in (
                "candidate", "status", "correct", "max_abs_diff",
                "p50", "p95", "p50_gpu_ms", "p95_gpu_ms",
                "p50_min", "p50_max", "per_rep_p50",
            )}
            for r in result["evaluations"]],
        "output": str(out),
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
