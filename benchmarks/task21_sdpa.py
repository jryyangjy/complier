"""Phase VI Task 21: eager-attention -> SDPA ceiling probe (module-level swap).

§10.27/§10.28: after TF32, the remaining fp32 sgemms ARE the eager
attention QK^T bmm (magma_sgemmEx<true>, z=B*heads, M=50) plus the fp32
softmax/where/expand overhead around them. The formal fix would be an FX
pass rewriting the exported pattern; BEFORE building that, this probe
measures the CEILING with a module-level swap: replace
SmolVLMWithExpertModel.get_attention_interface's eager fp32 implementation
with an equivalent F.scaled_dot_product_attention call (bf16 inputs ->
flash/mem-efficient kernels). Everything downstream (export capture,
compile, CG) is unchanged — dynamo/export simply trace SDPA instead.

Semantic equivalence notes (eager_attention_forward, smolvlm_with_expert.py):
  * GQA head expansion: identical expand+reshape before the call;
  * mask: eager where(mask[:,None], scores, big_neg) == SDPA bool attn_mask
    (True = attend); benchmark masks are all-True so the all-masked-row
    edge (softmax uniform vs backend-defined) does not arise;
  * scale: eager `*= head_dim**-0.5` post-matmul == SDPA scale arg;
  * NUMERICS: eager scores are fp32(->tf32), SDPA-bf16 scores are bf16 —
    a BIGGER convention step than Task 20's TF32 (8-bit vs 10-bit
    mantissa). Output dtype also differs on the expert path (eager f32 PV
    -> SDPA bf16). Gate = obs-A max_abs < 0.03; recorded, not assumed.

Arms (paired rotated rounds; base = current best system incl.
fp32_precision="high"):
  base / base_dup    plan as-is (eager attention, tf32 on)
  sdpa / sdpa_dup    + get_attention_interface swapped to bf16 SDPA
Census gains flash-specific counts (flash kernels are not wmma/tensorop-
named) so the mechanism (sgemm -> flash) is directly visible.
"""
from __future__ import annotations
import argparse, gc, json, statistics, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import torch
import torch.nn.functional as F
from p2_multilevel import load_policy
from run_smolvla import build_batch
from p6_graph_experiment import _time_predict
from ai_compiler.plan import CompilePlan
from ai_compiler.compiler import execute_plan

ROOT = Path(__file__).resolve().parents[1]
MAX_ABS_GATE = 0.03


def _plan():
    d = {"graph_passes": ["per_request_licm", "fuse_shared_input_linears"],
         "prefill": {"compile": True, "mode": "reduce-overhead",
                     "scope": "prefill", "vision": "cg_consolidated",
                     "kv_clone": False},
         "denoise": {"compile": True, "mode": "reduce-overhead",
                     "cudagraph": True, "granularity": 1,
                     "cudagraph_scope": "per-unit"},
         "cache": "static_cache", "kernel_tier": "default",
         "source": "rules", "mark_step_begin": True,
         "fp32_precision": "high"}
    p = CompilePlan.from_dict(d)
    problems = p.validate()
    assert not problems, f"plan illegal: {problems}"
    return p


def _artifacts_root():
    import os
    return Path(os.environ.get(
        "FLOWSPEC_ARTIFACTS", "/cluster/data/users/yjy/FlowSpec/artifacts"))


def _swap_attention_to_sdpa(policy):
    """Patch we.get_attention_interface -> bf16 SDPA equivalent. Returns the
    original bound method for rollback."""
    we = policy.model.vlm_with_expert
    orig = we.get_attention_interface
    eager = orig()                       # bound eager_attention_forward
    owner = eager.__self__
    H = owner.num_attention_heads
    Hkv = owner.num_key_value_heads
    groups = H // Hkv

    def sdpa_forward(attention_mask, batch_size, head_dim,
                     query_states, key_states, value_states):
        # GQA expansion — identical to eager_attention_forward
        seq = key_states.shape[1]
        key_states = key_states[:, :, :, None, :].expand(
            batch_size, seq, Hkv, groups, head_dim
        ).reshape(batch_size, seq, H, head_dim)
        value_states = value_states[:, :, :, None, :].expand(
            batch_size, seq, Hkv, groups, head_dim
        ).reshape(batch_size, seq, H, head_dim)
        # The eager path's fp32 upcast MASKED a dtype inconsistency: some
        # call sites pass fp32 K/V (prefix-cache readback) with bf16 Q.
        # SDPA requires one dtype — unify on the query's (compute) dtype.
        q = query_states.transpose(1, 2)
        k = key_states.transpose(1, 2).to(q.dtype)
        v = value_states.transpose(1, 2).to(q.dtype)
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attention_mask[:, None],
            scale=head_dim ** -0.5)
        return out.transpose(1, 2).reshape(batch_size, -1, H * head_dim)

    we.get_attention_interface = lambda: sdpa_forward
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
    ap.add_argument("--tag", default="t21sdpa")
    args = ap.parse_args()
    assert torch.cuda.is_available(), "GPU node required"
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    policy = load_policy()

    obs = {}
    for name, off in (("A", 0), ("B", 101), ("C", 202)):
        g = torch.Generator().manual_seed(1000 + off)
        obs[name] = build_batch(policy, "cuda", g, B=args.batch)

    out = {"protocol": {"phase": "task21_sdpa_ceiling", "rounds": args.rounds,
                        "iters": args.iters, "warmup": args.warmup,
                        "batch": args.batch,
                        "design": "paired rotated rounds; module-level "
                                  "get_attention_interface -> bf16 SDPA swap "
                                  "on top of the current best system "
                                  "(tf32 on)",
                        "numerics_note": "bf16 scores = bigger convention "
                                         "step than Task-20 TF32; gate = "
                                         "obs-A max_abs < 0.03, recorded"},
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
    arms = ["base", "base_dup", "sdpa", "sdpa_dup"]

    for rnd in range(args.rounds):
        order = arms[rnd % len(arms):] + arms[:rnd % len(arms)]
        rrec = {"order": order, "arms": {}}
        for aname in order:
            swapped = aname.startswith("sdpa")
            rec = {"round": rnd, "sdpa_swap": swapped}
            restore = None
            t0 = time.perf_counter()
            try:
                if swapped:
                    restore = _swap_attention_to_sdpa(policy)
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
            print(f"[t21 r{rnd}] {aname:9s} p50A={rec.get('p50A', 'ERR')} "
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

    ana = {"paired_sdpa_minus_base": _paired("sdpa", "base"),
           "paired_noise_base_dup": _paired("base_dup", "base"),
           "paired_noise_sdpa_dup": _paired("sdpa_dup", "sdpa"),
           "p50A_per_round": {n: [r["arms"].get(n, {}).get("p50A")
                                  for r in out["rounds"]] for n in arms}}
    for k in ("paired_sdpa_minus_base", "paired_noise_base_dup",
              "paired_noise_sdpa_dup"):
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
    tdir = _artifacts_root() / "task21" / "traces"
    tdir.mkdir(parents=True, exist_ok=True)
    for aname in arms:
        restore = None
        try:
            if aname.startswith("sdpa"):
                restore = _swap_attention_to_sdpa(policy)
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
        print(f"[t21 census {aname}] {ev[aname]}", flush=True)
    out["census"] = ev

    op = ROOT / "results" / f"task21_sdpa_{args.tag}.json"
    op.parent.mkdir(parents=True, exist_ok=True)
    op.write_text(json.dumps(out, indent=2))
    print("wrote", op)
    print("median_sdpa_minus_base:", ana["median_paired_sdpa_minus_base"],
          "| noise floors:", ana["median_paired_noise_base_dup"],
          ana["median_paired_noise_sdpa_dup"])


if __name__ == "__main__":
    main()