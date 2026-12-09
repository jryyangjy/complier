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

Decision rule: proceed to the batching wrapper only if the direct op
comparison (2) shows >= 15% total-time reduction (the MLP pair is ~3.3ms
of the 16.4ms kernel budget; convs add ~0.56ms; 2 fewer CG replays add
a small host-side bonus). Otherwise record negative and close.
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

    # ---- 2. direct op comparison: 3x M=256 sequential vs 1x M=768 -----------
    # (exactly what the wrapper does: stack 3 camera images, one forward)
    per_img = [torch.randn(256, H, device=dev, dtype=dt) for _ in range(3)]

    def seq3():
        ys = []
        for x in per_img:
            y = F.linear(F.linear(x, fc1_w, fc1_b), fc2_w, fc2_b)
            ys.append(y)
        return ys

    stacked = torch.cat(per_img)    # [768, H]  (batch dim folded into M)

    def batched():
        return F.linear(F.linear(stacked, fc1_w, fc1_b), fc2_w, fc2_b)

    t_seq = _time_fn(seq3, args.iters)
    t_bat = _time_fn(batched, args.iters)
    # numerics: per-image vs batched slices
    with torch.inference_mode():
        y_seq = seq3()
        y_bat = batched()
        mad = max((y_seq[i] - y_bat[i * 256:(i + 1) * 256]).abs().max().item()
                  for i in range(3))
    red = (t_seq - t_bat) / t_seq
    out["direct_comparison"] = {
        "seq3_us": round(t_seq, 2), "batched_us": round(t_bat, 2),
        "reduction_pct": round(red * 100, 1),
        "batched_max_abs_diff": round(mad, 6),
        "proceed": bool(red >= 0.15)}
    print(f"== direct: 3xM256 seq = {t_seq:.2f}us vs 1xM768 = {t_bat:.2f}us "
          f"-> {red*100:.1f}% reduction (rule: >=15%) "
          f"max_abs={mad:.6f}")

    # also the true 3D-batch form [3, 256, H] (bmm-style batched linear)
    stacked3d = torch.stack(per_img).unsqueeze(0)  # [1, 768, H] ~ [3,256,H] flat
    t_bat3d = _time_fn(lambda: F.linear(stacked3d, fc1_w, fc1_b), args.iters)
    out["direct_comparison"]["batched3d_fc1_us"] = round(t_bat3d, 2)

    # ---- 3. patch-embed conv batching: 3x B=1 vs 1x B=3 ---------------------
    conv_w = torch.randn(768, 3, 16, 16, device=dev, dtype=dt) * 0.05
    imgs1 = [torch.randn(1, 3, 256, 256, device=dev, dtype=dt) for _ in range(3)]
    imgs3 = torch.stack(imgs1)  # [3, 3, 256, 256]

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

    # ---- 4. whole-MLP-pair x3 incl. activation (closer to real graph) -------
    def seq3_act():
        ys = []
        for x in per_img:
            y = F.gelu(F.linear(x, fc1_w, fc1_b), approximate="tanh")
            ys.append(F.linear(y, fc2_w, fc2_b))
        return ys

    def batched_act():
        y = F.gelu(F.linear(stacked, fc1_w, fc1_b), approximate="tanh")
        return F.linear(y, fc2_w, fc2_b)

    t_sa = _time_fn(seq3_act, args.iters)
    t_ba = _time_fn(batched_act, args.iters)
    out["mlp_pair_with_gelu"] = {"seq3_us": round(t_sa, 2), "batched_us": round(t_ba, 2),
                                 "reduction_pct": round((t_sa - t_ba) / t_sa * 100, 1)}
    print(f"== mlp+gelu: seq3 = {t_sa:.2f}us vs batched = {t_ba:.2f}us "
          f"-> {(t_sa-t_ba)/t_sa*100:.1f}% reduction")

    op = Path(__file__).resolve().parents[1] / "results" / f"task22_visionbatch_{args.tag}.json"
    op.parent.mkdir(parents=True, exist_ok=True)
    op.write_text(json.dumps(out, indent=2))
    print("wrote", op)
    print("VERDICT proceed_to_wrapper:", out["direct_comparison"]["proceed"])


if __name__ == "__main__":
    main()