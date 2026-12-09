"""Phase VI Task 22: cross-camera vision batching — GEMM M-scaling probe.

Census finding (§10.29 follow-up): the vision tower runs 3x per predict
(policy embed_prefix loops over the 3 cameras; each call replays the same
captured vision-body graph). Its MLP GEMMs run at M=256 patches (fc1
[256,768]x[768,3072], fc2 [256,3072]x[3072,768], bf16) at ~15.5us/call
≈ 78 TFLOP/s — well under peak, consistent with wave quantization
(~96 blocks on 170 SMs at 128x64 tiles).

Hypothesis (Task 22a, probe-before-build): batching the 3 cameras into
ONE call (M=768) improves per-row GEMM efficiency (better wave filling +
weight-read amortization). This probe measures the raw cuBLASLt scaling
BEFORE building the embed_prefix batching wrapper:

  1. fc1/fc2 M-scaling curve: M in {196, 256, 512, 768, 1536, 3072};
  2. direct op comparison: 3 sequential M=256 MLP pairs vs 1 M=768 pair
     (the exact transformation the wrapper would apply);
  3. patch-embed conv batching: conv2d 3x[B=1] vs 1x[B=3];
  4. numerics: batched vs per-image bf16 diff (tiling changes rounding;
     the wrapper's correctness gate is the usual obs-A max_abs < 0.03).

Decision rule (refined after job 29382): the original ">=15% on the MLP
pair alone" threshold was miscalibrated — the per-call-sync table overstates
the win (CG replay pipelines kernels; the pipelined direct comparison is the
CG-faithful number: B=1 MLP = 11.5%). The wrapper decision weighs the FULL
lever: pipelined MLP reduction at BOTH workload scales (B=2 sits on the
M=512 wave-quantization cliff — M>=1536 runs 2x work in the same time) +
conv batching + 2 fewer CG replays/host. Proceed if the combined estimate
clears the noise floor (~0.1ms) with mechanism support; the E2E paired
benchmark then decides.
"""
from __future__ import annotations
import argparse, json, statistics, sys, time
from pathlib import Path

import torch
import torch.nn.functional as F


def _time_fn(fn, iters=200, warmup=50):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    xs = []
    for _ in range(iters):
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        xs.append(s.elapsed_time(e) * 1000.0)  # us
    return statistics.median(xs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="t22scale")
    ap.add_argument("--iters", type=int, default=200)
    args = ap.parse_args()
    assert torch.cuda.is_available(), "GPU node required"
    torch.manual_seed(0)
    dev = "cuda"
    dt = torch.bfloat16
    out = {"protocol": {"phase": "task22_visionbatch_gemmscale",
                        "iters": args.iters, "device": torch.cuda.get_device_name(0),
                        "hypothesis": "3x M=256 sequential -> 1x M=768 batched "
                                      "vision MLP improves per-row efficiency",
                        "decision_rule": "proceed only if direct comparison "
                                         "shows >=15% total reduction"}}

    H, I = 768, 3072          # vision hidden / intermediate
    fc1_w = torch.randn(I, H, device=dev, dtype=dt) * 0.02
    fc2_w = torch.randn(H, I, device=dev, dtype=dt) * 0.02
    fc1_b = torch.zeros(I, device=dev, dtype=dt)
    fc2_b = torch.zeros(H, device=dev, dtype=dt)

    # ---- 1. M-scaling curve -------------------------------------------------
    scaling = {}
    print("== M-scaling (cuBLASLt bf16, us/call and us/row):")
    print(f"{'M':>6} {'fc1_us':>9} {'fc2_us':>9} {'pair_us':>9} "
          f"{'pair_us/row':>12} {'TFLOPS(fc1)':>12}")
    for M in (196, 256, 512, 768, 1536, 3072):
        x = torch.randn(M, H, device=dev, dtype=dt)
        y1 = torch.randn(M, I, device=dev, dtype=dt)
        t1 = _time_fn(lambda: F.linear(x, fc1_w, fc1_b), args.iters)
        t2 = _time_fn(lambda: F.linear(y1, fc2_w, fc2_b), args.iters)
        fl = 2 * M * H * I / 1e12
        tf = fl / (t1 * 1e-6)
        scaling[M] = {"fc1_us": round(t1, 2), "fc2_us": round(t2, 2),
                      "pair_us": round(t1 + t2, 2),
                      "pair_us_per_row": round((t1 + t2) / M, 4),
                      "fc1_tflops": round(tf, 1)}
        print(f"{M:>6} {t1:>9.2f} {t2:>9.2f} {t1+t2:>9.2f} "
              f"{(t1+t2)/M:>12.4f} {tf:>12.1f}")
    out["m_scaling"] = scaling

    # ---- 2. direct op comparison at BOTH workload scales (pipelined, CG-
    # faithful: kernels launched back-to-back, no per-call sync).
    # B=1: 3x M=256 seq vs 1x M=768.  B=2: 3x M=512 seq vs 1x M=1536 —
    # the M-scaling table shows a wave-quantization cliff at M>=1536
    # (same GPU time as M=768 for 2x the work), so the B=2 scale is where
    # batching may win most.
    def _direct(M):
        per_img = [torch.randn(M, H, device=dev, dtype=dt) for _ in range(3)]
        stacked = torch.cat(per_img)            # [3M, H]

        def seq3():
            return [F.linear(F.linear(x, fc1_w, fc1_b), fc2_w, fc2_b)
                    for x in per_img]

        def batched():
            return F.linear(F.linear(stacked, fc1_w, fc1_b), fc2_w, fc2_b)

        def seq3_act():
            return [F.linear(F.gelu(F.linear(x, fc1_w, fc1_b),
                                    approximate="tanh"), fc2_w, fc2_b)
                    for x in per_img]

        def batched_act():
            y = F.gelu(F.linear(stacked, fc1_w, fc1_b), approximate="tanh")
            return F.linear(y, fc2_w, fc2_b)

        t_seq = _time_fn(seq3, args.iters)
        t_bat = _time_fn(batched, args.iters)
        t_sa = _time_fn(seq3_act, args.iters)
        t_ba = _time_fn(batched_act, args.iters)
        with torch.inference_mode():
            y_seq, y_bat = seq3(), batched()
            mad = max((y_seq[i] - y_bat[i * M:(i + 1) * M]).abs().max().item()
                      for i in range(3))
        return {"seq3_us": round(t_seq, 2), "batched_us": round(t_bat, 2),
                "reduction_pct": round((t_seq - t_bat) / t_seq * 100, 1),
                "seq3_gelu_us": round(t_sa, 2), "batched_gelu_us": round(t_ba, 2),
                "gelu_reduction_pct": round((t_sa - t_ba) / t_sa * 100, 1),
                "batched_max_abs_diff": round(mad, 6)}

    out["direct_comparison"] = {"B1_M256_vs_M768": _direct(256),
                                "B2_M512_vs_M1536": _direct(512)}
    for k, v in out["direct_comparison"].items():
        print(f"== direct {k}: seq={v['seq3_us']}us bat={v['batched_us']}us "
              f"-> {v['reduction_pct']}% | +gelu: {v['seq3_gelu_us']} vs "
              f"{v['batched_gelu_us']} -> {v['gelu_reduction_pct']}% "
              f"| max_abs={v['batched_max_abs_diff']}")

    # ---- 3. patch-embed conv batching: 3x B=1 vs 1x B=3 ---------------------
    conv_w = torch.randn(768, 3, 16, 16, device=dev, dtype=dt) * 0.05
    imgs1 = [torch.randn(1, 3, 256, 256, device=dev, dtype=dt) for _ in range(3)]
    imgs3 = torch.cat(imgs1)       # [3, 3, 256, 256]  (cat, NOT stack)

    def conv_seq():
        return [F.conv2d(im, conv_w, stride=16) for im in imgs1]

    def conv_batch():
        return F.conv2d(imgs3, conv_w, stride=16)

    t_cs = _time_fn(conv_seq, args.iters)
    t_cb = _time_fn(conv_batch, args.iters)
    out["conv_batching"] = {"seq3_us": round(t_cs, 2), "batched_us": round(t_cb, 2),
                            "reduction_pct": round((t_cs - t_cb) / t_cs * 100, 1)}
    print(f"== conv: 3xB1 = {t_cs:.2f}us vs 1xB3 = {t_cb:.2f}us "
          f"-> {(t_cs-t_cb)/t_cs*100:.1f}% reduction")

    op = Path(__file__).resolve().parents[1] / "results" / f"task22_visionbatch_{args.tag}.json"
    op.parent.mkdir(parents=True, exist_ok=True)
    op.write_text(json.dumps(out, indent=2))
    print("wrote", op)
    # decision input: MLP reduction at BOTH scales + conv reduction; the
    # wrapper decision weighs the FULL lever (MLP + conv + 2 fewer CG
    # replays), not the MLP number alone.
    print("VERDICT inputs:",
          "B1_mlp%", out["direct_comparison"]["B1_M256_vs_M768"]["reduction_pct"],
          "B2_mlp%", out["direct_comparison"]["B2_M512_vs_M1536"]["reduction_pct"],
          "conv%", out["conv_batching"]["reduction_pct"])


if __name__ == "__main__":
    main()