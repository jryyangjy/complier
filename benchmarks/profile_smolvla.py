#!/usr/bin/env python
"""Phase 5 per-op profiling of one SmolVLA inference call (torch.profiler).

Reuses run_smolvla.build_batch for an identical legal input. Produces:
  - a Chrome trace (JSON) under FLOWSPEC_PROFILING for chrome://tracing / Perfetto
  - a key_averages table (cuda_time) printed and saved as CSV

Usage (GPU node, flowspec env):
  python benchmarks/profile_smolvla.py --mode eager
"""
from __future__ import annotations
import argparse, csv, json, os, sys
from pathlib import Path
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_smolvla import build_batch, parse_args as _unused  # reuse batch builder


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=os.environ.get("FLOWSPEC_CHECKPOINTS",
                        "/cluster/data/users/yjy/FlowSpec/checkpoints") + "/smolvla_base")
    p.add_argument("--mode", default="eager",
                   choices=["eager", "compile", "inductor", "reduce-overhead"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=3, help="profiled denoising calls after warmup")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    g = torch.Generator().manual_seed(args.seed)
    device = "cuda"
    assert torch.cuda.is_available(), "GPU node required"
    print("device:", torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))

    from lerobot.policies.smolvla import SmolVLAPolicy
    policy = SmolVLAPolicy.from_pretrained(args.ckpt).to(device)
    batch, noise = build_batch(policy, device, g)
    policy.eval()
    call = policy.predict_action_chunk
    if args.mode != "eager":
        mode = {"compile": policy.config.compile_mode, "inductor": "default",
                "reduce-overhead": "reduce-overhead"}[args.mode]
        call = torch.compile(policy.predict_action_chunk, mode=mode)

    # warmup (absorbs compile) so profile captures steady state
    with torch.inference_mode():
        for _ in range(3):
            call(batch, noise=noise)
        torch.cuda.synchronize()

    with torch.inference_mode(), torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU,
                        torch.profiler.ProfilerActivity.CUDA],
            schedule=torch.profiler.schedule(wait=0, warmup=0, active=args.steps,
                                             repeat=1)) as prof:
        for _ in range(args.steps):
            call(batch, noise=noise)
            prof.step()
        torch.cuda.synchronize()

    tbl = prof.key_averages().table(sort_by="cuda_time_total", row_limit=40)
    print(tbl)

    # save csv of the top cuda-time ops
    outdir = Path(os.environ.get("FLOWSPEC_PROFILING",
                                 "/cluster/data/users/yjy/FlowSpec/profiling"))
    outdir.mkdir(parents=True, exist_ok=True)
    base = outdir / f"profile_{args.mode}"
    csvp = base.with_suffix(".csv")
    rows = []
    for ev in prof.key_averages():
        if ev.self_device_time_total > 0:
            rows.append([ev.key, ev.count, round(ev.self_device_time_total, 1),
                         round(ev.device_time_total, 1)])
    rows.sort(key=lambda r: -r[2])
    with open(csvp, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["op", "count", "self_cuda_us", "cuda_us"])
        w.writerows(rows[:200])
    prof.export_chrome_trace(str(base.with_suffix(".json")))
    print("wrote", csvp)
    print("wrote", base.with_suffix(".json"))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({"mode": args.mode,
            "top_cuda_ops": rows[:40]}, indent=2))
        print("wrote", args.out)


if __name__ == "__main__":
    main()
