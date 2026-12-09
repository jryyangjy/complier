"""Phase VI Task 24: bf16 QK^T for attention (eager chain preserved).

Task 23's phase attribution (first phase-split census, steady state) found
that 160 of the 176 fp32 sgemm launches per predict (~1.02ms @ B=1) run
INSIDE the denoise graph — the EXPERT attention QK^T — not the text side
as §10.27-10.29's aggregate census had attributed them. eager_attention_
forward upcasts Q/K to fp32 ONLY for the QK^T matmul (PV is already bf16
tensorop; softmax/mask are fp32 elementwise); with fp32_precision=high,
cuBLAS still picks full-fp32 kernels for these bmm shapes (~6.4us/launch,
CUDA cores only).

Task 21 tested the FUSED alternative (bf16 SDPA replacing the whole chain)
and lost +0.387ms — but its loss was the fmha per-call fixed cost at tiny
seq, NOT the bf16 scores: its arm passed the gate with BETTER margin than
base (0.0224 < 0.0239), i.e. bf16-input scores are empirically gate-safe
on this workload. Task 24 tests the untested variant: keep the eager chain
structure (same launches, no fmha overhead), swap ONLY the QK^T dtype to
bf16 (tensorop with fp32 accumulate; softmax stays fp32 for stability).

Mechanism target: sgemm 176/1.19ms -> ~0; bf16 tensorop QK^T ~2-3x faster
per Task 20's tf32-conversion effect. Expected ~0.7-0.9ms @ B=1.

Pre-registered decision rule:
  WIN    = paired median <= -0.3ms (>=3x B=1 noise floor) AND gate pass
           (obs-A max_abs < 0.03) AND mechanism visible (sgemm -> ~0)
           -> promote to a plan axis + B=2 validation;
  BLOCKED= paired <= -0.3ms but gate FAILS -> numerics-blocked (not a
           mechanism negative); follow-up = expert-only variant (91% of
           the sgemm mass; text side stays fp32);
  NEG    = paired > -0.3ms -> close the direction.

Arms (paired rotated; base = new best system, Task 22b):
  base / base_dup        plan as-is (fs_msB_nokv + fuse + fp32_precision
                         =high + vision_batch_cameras=True)
  bf16qk / bf16qk_dup    + get_attention_interface swapped to the bf16
                         QK^T eager variant (module-level, restored per arm)

Numerics note: bf16 QK^T input rounding (~8-bit mantissa) vs current full
fp32 (23-bit); accumulation stays fp32 (tensorop), softmax/mask stay fp32.
Task-21 precedent: the SDPA arm's bf16-input scores passed the gate with
better margin than base. Gate = obs-A max_abs < 0.03, recorded not assumed.
"""
from __future__ import annotations
import argparse, gc, json, statistics, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import torch
import torch.nn as nn
import torch.nn.functional as F
from p2_multilevel import load_policy
from run_smolvla import build_batch
from p6_graph_experiment import _time_predict
from ai_compiler.plan import CompilePlan
from ai_compiler.compiler import execute_plan

ROOT = Path(__file__).resolve().parents[1]
MAX_ABS_GATE = 0.03


def _plan():
    """The new best system (Task 22b, dual-scale confirmed)."""
    d = {"graph_passes": ["per_request_licm", "fuse_shared_input_linears"],
         "prefill": {"compile": True, "mode": "reduce-overhead",
                     "scope": "prefill", "vision": "cg_consolidated",
                     "kv_clone": False},
         "denoise": {"compile": True, "mode": "reduce-overhead",
                     "cudagraph": True, "granularity": 1,
                     "cudagraph_scope": "per-unit"},
         "cache": "static_cache", "kernel_tier": "default",
         "source": "rules", "mark_step_begin": True,
         "fp32_precision": "high",
         "vision_batch_cameras": True}
    p = CompilePlan.from_dict(d)
    problems = p.validate()
    assert not problems, f"plan illegal: {problems}"
    return p


def _artifacts_root():
    import os
    return Path(os.environ.get(
        "FLOWSPEC_ARTIFACTS", "/cluster/data/users/yjy/FlowSpec/artifacts"))


def make_bf16qk_forward(H, Hkv, groups):
    """Factory for the bf16-QK^T eager attention variant (pure function of
    the head geometry — unit-testable without the full policy).

    The eager chain structure is preserved EXACTLY (same launches, no fmha):
    GQA expansion, mask/softmax in fp32, PV bmm in the query dtype — only
    the QK^T matmul runs on bf16 inputs (tensorop, fp32 accumulate) instead
    of the fp32 upcast.
    """
    def bf16qk_forward(attention_mask, batch_size, head_dim,
                       query_states, key_states, value_states):
        # GQA expansion — identical to eager_attention_forward
        seq = key_states.shape[1]
        key_states = key_states[:, :, :, None, :].expand(
            batch_size, seq, Hkv, groups, head_dim
        ).reshape(batch_size, seq, H, head_dim)
        value_states = value_states[:, :, :, None, :].expand(
            batch_size, seq, Hkv, groups, head_dim
        ).reshape(batch_size, seq, H, head_dim)
        # dtype unification (Task-21 lesson): some call sites pass fp32 K/V
        # (prefix-cache readback) with bf16 Q — unify on the query's dtype.
        q = query_states.transpose(1, 2)
        k = key_states.transpose(1, 2).to(q.dtype)
        v = value_states.transpose(1, 2).to(q.dtype)
        # QK^T in bf16 tensorop (fp32 accumulate inside), upcast AFTER for
        # scale/mask/softmax stability (matches current fp32 softmax path).
        att_weights = torch.matmul(q, k.transpose(2, 3)).to(torch.float32)
        att_weights *= head_dim ** -0.5
        big_neg = torch.finfo(att_weights.dtype).min
        masked = torch.where(attention_mask[:, None], att_weights, big_neg)
        probs = nn.functional.softmax(masked, dim=-1)
        probs = probs.to(v.dtype)
        # v is already [B, H, seq, D] (transposed above) — PV matmul directly,
        # NO further permute (the original's value_states.permute(0,2,1,3)
        # converts its untransposed [B, seq, H, D] layout; permuting again
        # double-transposes -> broadcast failure, caught by dynamo job 29389).
        att_output = torch.matmul(probs, v)
        att_output = att_output.permute(0, 2, 1, 3)
        att_output = att_output.reshape(batch_size, -1, H * head_dim)
        return att_output

    return bf16qk_forward


def _swap_attention_to_bf16qk(policy):
    """Patch we.get_attention_interface -> bf16-QK^T eager variant.
    Returns the original bound method for rollback."""
    we = policy.model.vlm_with_expert
    orig = we.get_attention_interface
    eager = orig()                       # bound eager_attention_forward
    owner = eager.__self__
    H = owner.num_attention_heads
    Hkv = owner.num_key_value_heads
    fn = make_bf16qk_forward(H, Hkv, H // Hkv)
    we.get_attention_interface = lambda: fn
    return orig


def _kernel_census(predict_fn, b, n, trace_path):
    from torch.profiler import profile, ProfilerActivity
    with profile(activities=[ProfilerActivity.CPU,
                             ProfilerActivity.CUDA]) as prof:
        predict_fn(b, noise=n)
        torch.cuda.synchronize()
    prof.export_chrome_trace(str(trace_path))
    tr = json.loads(Path(trace_path).read_text())
    events = tr.get("traceEvents", tr) if isinstance(tr, dict) else tr
    kernels = [e for e in events if e.get("cat") == "kernel"]
    from collections import defaultdict
    agg = defaultdict(lambda: [0, 0.0])
    for e in kernels:
        a = agg[e["name"]]
        a[0] += 1; a[1] += e.get("dur", 0) / 1000.0
    tc = {k: v for k, v in agg.items() if "wmma" in k or "tensorop" in k}
    sg = {k: v for k, v in agg.items() if "sgemm" in k.lower()}
    fl = {k: v for k, v in agg.items() if "flash" in k.lower()
          or "fmha" in k.lower() or "mem_eff" in k.lower()}
    return {"kernel_launches": len(kernels),
            "kernel_gpu_time_ms": round(sum(e.get("dur", 0) for e in kernels) / 1000.0, 3),
            "gemm_kernel_launches": sum(v[0] for v in tc.values()),
            "gemm_kernel_gpu_ms": round(sum(v[1] for v in tc.values()), 3),
            "sgemm_kernel_launches": sum(v[0] for v in sg.values()),
            "sgemm_kernel_gpu_ms": round(sum(v[1] for v in sg.values()), 3),
            "flash_kernel_launches": sum(v[0] for v in fl.values()),
            "flash_kernel_gpu_ms": round(sum(v[1] for v in fl.values()), 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--tag", default="t24qk")
    args = ap.parse_args()
    assert torch.cuda.is_available(), "GPU node required"
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    policy = load_policy()

    obs = {}
    for name, off in (("A", 0), ("B", 101), ("C", 202)):
        g = torch.Generator().manual_seed(1000 + off)
        obs[name] = build_batch(policy, "cuda", g, B=args.batch)

    out = {"protocol": {"phase": "task24_bf16qk", "rounds": args.rounds,
                        "iters": args.iters, "warmup": args.warmup,
                        "batch": args.batch,
                        "design": "paired rotated rounds; module-level "
                                  "get_attention_interface -> bf16-QK^T "
                                  "eager swap (chain structure preserved) "
                                  "on top of the new best system",
                        "mechanism_target": "sgemm 176/1.19ms (160 of them "
                                            "in the denoise graph per Task-23 "
                                            "phase attribution) -> bf16 "
                                            "tensorop",
                        "decision_rule": "WIN if paired <= -0.3ms AND gate "
                                         "pass AND sgemm -> ~0; BLOCKED if "
                                         "win but gate fail (expert-only "
                                         "follow-up); NEG if paired > -0.3",
                        "numerics_note": "bf16 QK^T input rounding, fp32 "
                                         "accumulate + fp32 softmax; Task-21 "
                                         "precedent: bf16 scores passed gate "
                                         "with better margin than base"},
           "eager_ref": {}, "rounds": [], "analysis": {}}

    ref = {}
    try:
        with torch.inference_mode():
            torch.backends.cuda.matmul.allow_tf32 = False  # ref = historical convention
            for nm, (b, n) in obs.items():
                ref[nm] = policy.predict_action_chunk(b, noise=n).cpu()
            p50, _ = _time_predict(policy, obs["A"][0], obs["A"][1],
                                   args.iters, args.warmup)
        out["eager_ref"] = {"p50_ms": p50, "ok": True}
        print(f"[eager anchor] p50={p50}ms", flush=True)
    except Exception as e:
        out["eager_ref"] = {"error": f"{type(e).__name__}: {e}"}
        print("[eager anchor] ERROR", e, flush=True)

    plan = _plan()
    arms = ["base", "base_dup", "bf16qk", "bf16qk_dup"]

    for rnd in range(args.rounds):
        order = arms[rnd % len(arms):] + arms[:rnd % len(arms)]
        rrec = {"order": order, "arms": {}}
        for aname in order:
            swapped = aname.startswith("bf16qk")
            rec = {"round": rnd, "bf16qk_swap": swapped}
            restore = None
            t0 = time.perf_counter()
            try:
                if swapped:
                    restore = _swap_attention_to_bf16qk(policy)
                with torch.inference_mode():
                    _s, report, cleanup = execute_plan(policy, obs["A"][0],
                                                       obs["A"][1], plan)
                    try:
                        rec["install_s"] = round(time.perf_counter() - t0, 2)
                        finite = True
                        obs_max = {}
                        outs = {}
                        for rq in ("A", "B", "C", "A2"):
                            key = "A" if rq == "A2" else rq
                            b, n = obs[key]
                            o = policy.predict_action_chunk(b, noise=n).cpu()
                            outs[rq] = o
                            finite = finite and bool(torch.isfinite(o).all())
                            if rq != "A2" and rq in ref:
                                mad = (o - ref[rq]).abs().max().item()
                                obs_max[rq] = round(mad, 6)
                        rec["obs_max_abs_vs_eager"] = obs_max
                        rec["stale_max_abs"] = round(
                            (outs["A2"] - outs["A"]).abs().max().item(), 6)
                        p50, raw = _time_predict(policy, obs["A"][0],
                                                 obs["A"][1], args.iters,
                                                 args.warmup)
                        mad_a = obs_max.get("A")
                        rec.update({"p50A": p50,
                                    "raw_ms": [round(x, 3) for x in raw],
                                    "finite": finite,
                                    "max_abs_diff": mad_a,
                                    "correct": bool(finite
                                                    and (mad_a is None
                                                         or mad_a < MAX_ABS_GATE)
                                                    and rec["stale_max_abs"]
                                                    < MAX_ABS_GATE)})
                    finally:
                        cleanup()
                        gc.collect(); torch.cuda.empty_cache()
            except Exception as e:
                import traceback; traceback.print_exc()
                rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
            finally:
                if restore is not None:
                    policy.model.vlm_with_expert.get_attention_interface = restore
            rrec["arms"][aname] = rec
            print(f"[t24 r{rnd}] {aname:9s} p50A={rec.get('p50A', 'ERR')} "
                  f"correct={rec.get('correct')} max_abs={rec.get('max_abs_diff')} "
                  f"err={str(rec.get('error'))[:120]}", flush=True)
        out["rounds"].append(rrec)

    def _paired(a, b):
        vals = []
        for rrec in out["rounds"]:
            va = rrec["arms"].get(a, {}).get("p50A")
            vb = rrec["arms"].get(b, {}).get("p50A")
            if va is not None and vb is not None:
                vals.append(round(va - vb, 3))
        return vals

    ana = {"paired_bf16qk_minus_base": _paired("bf16qk", "base"),
           "paired_noise_base_dup": _paired("base_dup", "base"),
           "paired_noise_bf16qk_dup": _paired("bf16qk_dup", "bf16qk"),
           "p50A_per_round": {n: [r["arms"].get(n, {}).get("p50A")
                                  for r in out["rounds"]] for n in arms}}
    for k in ("paired_bf16qk_minus_base", "paired_noise_base_dup",
              "paired_noise_bf16qk_dup"):
        ana[f"median_{k}"] = (round(statistics.median(ana[k]), 3)
                              if ana[k] else None)
    ana["correctness"] = {
        n: {"max_abs_diff_A": r["arms"].get(n, {}).get("max_abs_diff"),
            "obs_max_abs_vs_eager": r["arms"].get(n, {}).get("obs_max_abs_vs_eager"),
            "stale_max_abs": r["arms"].get(n, {}).get("stale_max_abs"),
            "correct": r["arms"].get(n, {}).get("correct"),
            "error": r["arms"].get(n, {}).get("error")}
        for r in [out["rounds"][-1]] for n in arms}
    out["analysis"] = ana

    ev = {}
    tdir = _artifacts_root() / "task24" / "traces"
    tdir.mkdir(parents=True, exist_ok=True)
    for aname in arms:
        restore = None
        try:
            if aname.startswith("bf16qk"):
                restore = _swap_attention_to_bf16qk(policy)
            with torch.inference_mode():
                _s, _r, cleanup = execute_plan(policy, obs["A"][0],
                                               obs["A"][1], plan)
                try:
                    ev[aname] = _kernel_census(policy.predict_action_chunk,
                                               obs["A"][0], obs["A"][1],
                                               tdir / f"{aname}.json")
                finally:
                    cleanup(); gc.collect(); torch.cuda.empty_cache()
        except Exception as e:
            ev[aname] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
        finally:
            if restore is not None:
                policy.model.vlm_with_expert.get_attention_interface = restore
        print(f"[t24 census {aname}] {ev[aname]}", flush=True)
    out["census"] = ev

    op = ROOT / "results" / f"task24_bf16qk_{args.tag}.json"
    op.parent.mkdir(parents=True, exist_ok=True)
    op.write_text(json.dumps(out, indent=2))
    print("wrote", op)
    print("median_bf16qk_minus_base:", ana["median_paired_bf16qk_minus_base"],
          "| noise floors:", ana["median_paired_noise_base_dup"],
          ana["median_paired_noise_bf16qk_dup"])


if __name__ == "__main__":
    main()