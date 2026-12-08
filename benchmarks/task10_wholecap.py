"""Phase VI Task 10: whole-vision-region capture retry (paired, ONE job).

Task 5 (§10.12) hard-failed the scope=full whole-embed_prefix capture 15/15:
the Inductor-generated code contained aten.index_put_ (the vision embeddings'
NaViT position-id scatter), which invalidates CUDA stream capture. Task 6 built
the functionalize_index_put pass explicitly as this direction's "capability
reserve". This job retries the whole-region capture at VISION-TOWER granularity
with the pass enabled (new vision mode cg_consolidated_full): the ENTIRE vision
tower forward (embeddings + mask + encoder + post_layernorm + connector) is
exported to one FX graph, the pass rewrites index_put_ -> where, and the
transformed graph is compiled + CUDA-graph captured as a SINGLE region.

Arms (all on the frozen fs_ai base: scope=prefill CG + KV clone + LICM +
kernel default; vision is the ONLY single-axis difference):

  fs_ai        FROZEN baseline: vision=cg_consolidated (Task 6/7 best arm;
               ViT body fused+captured, embeddings eager)     [paired reference]
  fs_ai_dup    IDENTICAL plan to fs_ai (harness noise pair)
  fs_fullcap   fs_ai + vision=cg_consolidated_full (THE RETRY ARM)

Paired protocol (Task 9): rotated arm order per round, same job/policy/batches;
within-job paired diffs only (cross-job absolute values are not comparable).
Correctness gate max_abs < 0.03 vs the eager reference. Boundary ownership
snapshotted after measurement (Task 7 fix).

After the paired rounds:
  * CG mechanism evidence (cudaGraphLaunch count + kernel GPU time) collected
    once per vision arm under the profiler.
  * Negative control LAST (standalone): the same export WITHOUT the pass,
    compiled reduce-overhead, expected to fail capture with the Task-5-family
    cudaErrorStreamCaptureInvalidated — attributing the whole-region unlock to
    the pass. Run last because a failed capture can poison the mempool of
    whatever runs after it.
"""
from __future__ import annotations
import argparse, gc, json, statistics, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import torch
from p2_multilevel import load_policy
from run_smolvla import build_batch
from p6_graph_experiment import _dynamo_counters, _counter_delta, _time_predict
from ai_compiler.plan import CompilePlan
from ai_compiler.compiler import execute_plan

ROOT = Path(__file__).resolve().parents[1]
MAX_ABS_GATE = 0.03


def _region_base():
    """Task 1.5 compiled_unopt region spec (same as the task2/task9 harness)."""
    return {"graph_passes": [],
            "prefill": {"compile": True, "mode": "default", "scope": "default"},
            "denoise": {"compile": True, "mode": "reduce-overhead", "cudagraph": True,
                        "granularity": 1, "cudagraph_scope": "per-unit"},
            "cache": "static_cache", "kernel_tier": "default", "source": "rules"}


def _bsb(vision, passes=()):
    d = _region_base()
    d["prefill"]["scope"] = "prefill"
    d["prefill"]["mode"] = "reduce-overhead"
    d["prefill"]["vision"] = vision
    d["graph_passes"] = list(passes)
    return CompilePlan.from_dict(d)


def _artifacts_root():
    import os
    return Path(os.environ.get(
        "FLOWSPEC_ARTIFACTS", "/cluster/data/users/yjy/FlowSpec/artifacts"))


def _cg_evidence(policy, b, n, trace_path):
    """One profiled predict: cudaGraphLaunch count + kernel GPU time."""
    from torch.profiler import profile, ProfilerActivity
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        policy.predict_action_chunk(b, noise=n)
        torch.cuda.synchronize()
    prof.export_chrome_trace(str(trace_path))
    tr = json.loads(Path(trace_path).read_text())
    events = tr.get("traceEvents", tr) if isinstance(tr, dict) else tr
    gl = [e for e in events if "graphlaunch" in str(e.get("name", "")).lower()]
    kernels = [e for e in events if e.get("cat") == "kernel"]
    return {"cuda_graph_launch_events": len(gl),
            "kernel_launches": len(kernels),
            "kernel_gpu_time_ms": round(
                sum(e.get("dur", 0) for e in kernels) / 1000.0, 3)}


def _capture_pix_mask(policy, obs):
    """Hook vt.forward for one eager run; return (pixel_values, all-ones mask)."""
    ve = policy.model.vlm_with_expert
    vt = ve.get_vlm_model().vision_model
    cap = {}
    orig = vt.forward

    def hook(*a, **k):
        if "ctx" not in cap:
            cap["ctx"] = (a, k)
        return orig(*a, **k)

    vt.forward = hook
    try:
        with torch.inference_mode():
            policy.predict_action_chunk(obs["A"][0], noise=obs["A"][1])
    finally:
        vt.forward = orig
    a_args, a_kw = cap.get("ctx", ((), {}))
    pix = a_kw.get("pixel_values")
    if pix is None and a_args:
        pix = a_args[0]
    if pix is None:
        raise RuntimeError("vision-tower pixel_values not captured")
    pix = pix.detach().clone()
    ps = vt.patch_size
    mask = torch.ones((pix.size(0), pix.size(2) // ps, pix.size(3) // ps),
                      dtype=torch.bool, device=pix.device)
    return pix, mask


def _neg_control(policy, obs):
    """The same export WITHOUT functionalize_index_put, compiled reduce-overhead.

    Expected: the captured graph still contains aten.index_put_, so stream
    capture fails with the Task-5-family cudaErrorStreamCaptureInvalidated —
    attributing the whole-region unlock to the pass. The WITH-pass compiled
    callable is run FIRST (should succeed) so a poisoned mempool from the
    no-pass failure cannot produce a spurious negative here. Run LAST in the
    job: a failed capture can corrupt the mempool of whatever follows.
    """
    import torch.export as _te
    from ai_compiler.passes import get_pass
    from transformers.models.smolvlm.modeling_smolvlm import create_bidirectional_mask
    ve = policy.model.vlm_with_expert
    root = ve.get_vlm_model()
    vt, conn = root.vision_model, root.connector
    rec = {}
    pix, mask = _capture_pix_mask(policy, obs)

    class _Region(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embeddings = vt.embeddings
            self.encoder = vt.encoder
            self.post_layernorm = vt.post_layernorm
            self.connector = conn
            self.config = vt.config

        def forward(self, pixel_values, patch_attention_mask):
            emb = self.embeddings(pixel_values=pixel_values,
                                  patch_attention_mask=patch_attention_mask)
            am = patch_attention_mask.view(emb.size(0), -1)
            am = create_bidirectional_mask(config=self.config, inputs_embeds=emb,
                                           attention_mask=am)
            out = self.encoder(inputs_embeds=emb, attention_mask=am)
            x = self.post_layernorm(out.last_hidden_state)
            return self.connector(x)

    reg = _Region()
    ep = _te.export(reg, (pix.clone(), mask.clone()), strict=False)
    gm = ep.module()
    rec["index_put_nodes"] = sum(1 for n in gm.graph.nodes
                                 if "index_put_" in str(n.target))
    p = get_pass("functionalize_index_put", {})
    legal, reason = p.is_legal(gm, {})
    rec["pass_legal"] = legal
    rec["pass_reason"] = reason
    gm_pass, _rep = p.apply(gm, {}) if legal else (gm, None)

    tdir = _artifacts_root() / "task10" / "traces"
    tdir.mkdir(parents=True, exist_ok=True)

    def _try(label, g):
        # Profiler evidence distinguishes "capture really engaged"
        # (cudaGraphLaunch events > 0) from "silently ran eager" (= 0).
        cfn = torch.compile(g, mode="reduce-overhead")
        try:
            from torch.profiler import profile, ProfilerActivity
            with profile(activities=[ProfilerActivity.CPU,
                                     ProfilerActivity.CUDA]) as prof:
                with torch.inference_mode():
                    for _ in range(3):  # warmup + capture attempt
                        cfn(pix, mask)
                torch.cuda.synchronize()
            tp = tdir / f"neg_{label}.json"
            prof.export_chrome_trace(str(tp))
            tr = json.loads(tp.read_text())
            events = tr.get("traceEvents", tr) if isinstance(tr, dict) else tr
            gl = [e for e in events
                  if "graphlaunch" in str(e.get("name", "")).lower()]
            rec[label] = {"ok": True, "cuda_graph_launch_events": len(gl),
                          "captured": len(gl) > 0}
        except Exception as e:
            rec[label] = {"ok": False, "captured": False,
                          "error": f"{type(e).__name__}: {str(e)[:250]}"}

    _try("withpass", gm_pass)   # expected: captured OK
    _try("nopass", gm)          # Task 5 blocker check in the export path
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--tag", default="t10cap")
    args = ap.parse_args()
    assert torch.cuda.is_available(), "GPU node required"
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    policy = load_policy()

    # 3 noise observations on seed 0 (A measured; B/C correctness cross-checks)
    obs = {}
    for name, off in (("A", 0), ("B", 101), ("C", 202)):
        g = torch.Generator().manual_seed(1000 + off)
        obs[name] = build_batch(policy, "cuda", g, B=1)

    out = {"protocol": {"phase": "task10_wholecap", "rounds": args.rounds,
                        "iters": args.iters, "warmup": args.warmup,
                        "batch": 1, "steps": policy.config.num_steps,
                        "design": "paired rotated rounds, one job; single-axis "
                                  "vision diff (cg_consolidated -> "
                                  "cg_consolidated_full); fs_ai_dup is the "
                                  "reproducibility pair",
                        "region_base": _region_base()},
           "eager_ref": {}, "rounds": [], "analysis": {}}

    # eager reference (correctness ground truth) + eager timing anchor
    ref = {}
    try:
        with torch.inference_mode():
            for nm, (b, n) in obs.items():
                ref[nm] = policy.predict_action_chunk(b, noise=n).cpu()
            p50, _ = _time_predict(policy, obs["A"][0], obs["A"][1],
                                   args.iters, args.warmup)
        out["eager_ref"] = {"p50_ms": p50, "ok": True}
        print(f"[eager anchor] p50={p50}ms", flush=True)
    except Exception as e:
        out["eager_ref"] = {"error": f"{type(e).__name__}: {e}"}
        ref = {}
        print("[eager anchor] ERROR", e, flush=True)

    arms = [("fs_ai", _bsb("cg_consolidated", ["per_request_licm"])),
            ("fs_ai_dup", _bsb("cg_consolidated", ["per_request_licm"])),
            ("fs_fullcap", _bsb("cg_consolidated_full", ["per_request_licm"]))]
    names = [n for n, _ in arms]
    plan_of = {n: p for n, p in arms}

    for rnd in range(args.rounds):
        order = names[rnd % len(names):] + names[:rnd % len(names)]
        rrec = {"order": order, "arms": {}}
        for aname in order:
            rec = {"round": rnd}
            t0 = time.perf_counter()
            try:
                with torch.inference_mode():
                    _s, report, cleanup = execute_plan(policy, obs["A"][0],
                                                       obs["A"][1], plan_of[aname])
                    try:
                        bo = report.get("boundary_ownership")
                        bov = report.get("boundary_ownership_vision")
                        rec["install_s"] = round(time.perf_counter() - t0, 2)
                        rec["regions"] = report.get("regions_installed")
                        rec["vision_compiled"] = (report.get("regions", {})
                                                  .get("prefill", {})
                                                  .get("vision_compiled"))
                        rec["vision_full_caveat"] = report.get("vision_full_caveat")
                        # snapshot AFTER measurement predicts (Task 7 fix)
                        rec["boundary_ownership"] = {
                            "kv": bo.to_dict() if hasattr(bo, "to_dict") else bo,
                            "vision": bov.to_dict() if hasattr(bov, "to_dict")
                            else bov}
                        # correctness: 3 observations vs eager + stale re-run.
                        # Gate convention = Task 9: obs A ONLY, max_abs < 0.03.
                        # The other fixed batches B/C run numerically harder in
                        # ABSOLUTE bf16 error (an all-obs max gate failed even
                        # the frozen baseline in run 29311); they are recorded
                        # per-obs as informational evidence.
                        worst, finite = 0.0, True
                        obs_max = {}
                        c0 = _dynamo_counters()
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
                                worst = max(worst, mad)
                        c1 = _dynamo_counters()
                        rec["req2_4_compile_delta"] = sum(
                            v for k, v in _counter_delta(c0, c1).items()
                            if k in ("frames.ok", "frames.total",
                                     "stats.unique_graphs", "aot_autograd.ok"))
                        rec["obs_max_abs_vs_eager"] = obs_max
                        rec["worst_vs_eager"] = round(worst, 6)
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
            rrec["arms"][aname] = rec
            print(f"[t10 r{rnd}] {aname:12s} p50A={rec.get('p50A', 'ERR')} "
                  f"correct={rec.get('correct')} max_abs={rec.get('max_abs_diff')} "
                  f"err={str(rec.get('error'))[:120]}", flush=True)
        out["rounds"].append(rrec)

    # ---- analysis: same-round paired diffs ----
    def _paired(a, b):
        vals = []
        for rrec in out["rounds"]:
            va = rrec["arms"].get(a, {}).get("p50A")
            vb = rrec["arms"].get(b, {}).get("p50A")
            if va is not None and vb is not None:
                vals.append(round(va - vb, 3))
        return vals

    ana = {"paired_fullcap_minus_ai": _paired("fs_fullcap", "fs_ai"),
           "paired_noise_dup_minus_ai": _paired("fs_ai_dup", "fs_ai"),
           "p50A_per_round": {n: [r["arms"].get(n, {}).get("p50A")
                                  for r in out["rounds"]] for n in names}}
    for k in ("paired_fullcap_minus_ai", "paired_noise_dup_minus_ai"):
        ana[f"median_{k}"] = (round(statistics.median(ana[k]), 3)
                              if ana[k] else None)
    ana["correctness"] = {
        n: {"max_abs_diff_A": r["arms"].get(n, {}).get("max_abs_diff"),
            "obs_max_abs_vs_eager": r["arms"].get(n, {}).get("obs_max_abs_vs_eager"),
            "worst_vs_eager": r["arms"].get(n, {}).get("worst_vs_eager"),
            "stale_max_abs": r["arms"].get(n, {}).get("stale_max_abs"),
            "correct": r["arms"].get(n, {}).get("correct"),
            "error": r["arms"].get(n, {}).get("error")}
        for r in [out["rounds"][-1]] for n in names}
    out["analysis"] = ana

    # ---- CG mechanism evidence (after paired rounds; clean eager state) ----
    ev = {}
    tdir = _artifacts_root() / "task10" / "traces"
    tdir.mkdir(parents=True, exist_ok=True)
    for aname in ("fs_ai", "fs_fullcap"):
        try:
            with torch.inference_mode():
                _s, _r, cleanup = execute_plan(policy, obs["A"][0], obs["A"][1],
                                               plan_of[aname])
                try:
                    ev[aname] = _cg_evidence(policy, obs["A"][0], obs["A"][1],
                                             tdir / f"{aname}.json")
                finally:
                    cleanup(); gc.collect(); torch.cuda.empty_cache()
        except Exception as e:
            ev[aname] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
        print(f"[t10 cg_evidence {aname}] {ev[aname]}", flush=True)
    out["cg_evidence"] = ev

    # ---- negative control LAST (failed capture can poison the mempool) ----
    try:
        with torch.inference_mode():
            out["negative_control_no_pass"] = _neg_control(policy, obs)
        print("[t10 neg_control]", json.dumps(out["negative_control_no_pass"]),
              flush=True)
    except Exception as e:
        out["negative_control_no_pass"] = {"error": f"{type(e).__name__}: {str(e)[:250]}"}
        print("[t10 neg_control] ERROR", e, flush=True)

    op = ROOT / "results" / f"task10_wholecap_{args.tag}.json"
    op.parent.mkdir(parents=True, exist_ok=True)
    op.write_text(json.dumps(out, indent=2))
    print("wrote", op)
    print("median_fullcap_minus_ai:", ana["median_paired_fullcap_minus_ai"],
          "| noise floor:", ana["median_paired_noise_dup_minus_ai"])


if __name__ == "__main__":
    main()