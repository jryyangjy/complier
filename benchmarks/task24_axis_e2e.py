"""Phase VI Task 24 axis promotion: plan-level E2E smoke check.

The Task-24 wins (job 29415 B=1 median −0.537ms; job 29438 B=2 median
−0.252ms, clean rounds −0.25..−0.73) were measured with a MODULE-LEVEL
get_attention_interface swap in the harness. The promotion moved the swap
into the compiler (ai_compiler/attention.py + plan axis
attention_qk_dtype + execute_plan install/rollback). This script verifies
the PLAN-LEVEL path end-to-end on GPU — the Task-16-Q3 precedent:

  1. report["attention_qk"]["installed"] is True with the bf16 axis and
     False (model default) with the fp32 axis;
  2. correctness gate (obs-A max_abs < 0.03) passes under the axis;
  3. execute_plan's cleanup restores the original get_attention_interface
     (no leak into subsequent runs);
  4. paired timing fp32-axis vs bf16-axis is negative at smoke scale
     (3 rounds x 20 iters — a sanity check on the installed path, NOT a
     verdict re-run; the verdicts live in t24b1f/t24b2).

Arms: axis_fp32 / axis_bf16, paired rotated, on the Task-22b best system.
"""
from __future__ import annotations
import argparse, gc, json, statistics, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from p2_multilevel import load_policy
from run_smolvla import build_batch
from p6_graph_experiment import _time_predict
from ai_compiler.plan import CompilePlan
from ai_compiler.compiler import execute_plan

ROOT = Path(__file__).resolve().parents[1]
MAX_ABS_GATE = 0.03


def _plan(qk_dtype):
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
         "vision_batch_cameras": True,
         "attention_qk_dtype": qk_dtype}
    p = CompilePlan.from_dict(d)
    problems = p.validate()
    assert not problems, f"plan illegal: {problems}"
    return p


def _artifacts_root():
    import os
    return Path(os.environ.get(
        "FLOWSPEC_ARTIFACTS", "/cluster/data/users/yjy/FlowSpec/artifacts"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--tag", default="t24axis")
    args = ap.parse_args()
    assert torch.cuda.is_available(), "GPU node required"
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    policy = load_policy()

    obs = {}
    for name, off in (("A", 0), ("B", 101)):
        g = torch.Generator().manual_seed(1000 + off)
        obs[name] = build_batch(policy, "cuda", g, B=args.batch)

    # eager reference for the gate (historical convention: allow_tf32=False)
    ref = {}
    with torch.inference_mode():
        torch.backends.cuda.matmul.allow_tf32 = False
        for nm, (b, n) in obs.items():
            ref[nm] = policy.predict_action_chunk(b, noise=n).cpu()
        torch.backends.cuda.matmul.allow_tf32 = True   # restore process state

    iface_orig = policy.model.vlm_with_expert.get_attention_interface
    # stable identity for the rollback check: bound methods are recreated on
    # every attribute access, so compare __func__ (or the object itself for
    # a plain-function interface) — never `is` on the bound method itself.
    _orig_fn = iface_orig()
    _orig_id = getattr(_orig_fn, "__func__", _orig_fn)
    out = {"protocol": {"phase": "task24_axis_e2e", "rounds": args.rounds,
                        "iters": args.iters, "warmup": args.warmup,
                        "batch": args.batch,
                        "design": "plan-level attention_qk_dtype axis "
                                  "(fp32 vs bf16) through execute_plan; "
                                  "report-flag + gate + rollback + paired "
                                  "smoke timing"},
           "rounds": [], "analysis": {}}

    arms = ["axis_fp32", "axis_bf16"]
    for rnd in range(args.rounds):
        order = arms[rnd % 2:] + arms[:rnd % 2]
        rrec = {"order": order, "arms": {}}
        for aname in order:
            qk = "bf16" if aname == "axis_bf16" else "fp32"
            rec = {"round": rnd, "axis": qk}
            t0 = time.perf_counter()
            try:
                with torch.inference_mode():
                    _s, report, cleanup = execute_plan(
                        policy, obs["A"][0], obs["A"][1], _plan(qk))
                    try:
                        rec["install_s"] = round(time.perf_counter() - t0, 2)
                        rec["report_attention_qk"] = report.get("attention_qk")
                        o = policy.predict_action_chunk(
                            obs["A"][0], noise=obs["A"][1]).cpu()
                        rec["finite"] = bool(torch.isfinite(o).all())
                        mad = (o - ref["A"]).abs().max().item()
                        rec["obs_max_abs_vs_eager"] = round(mad, 6)
                        ob = policy.predict_action_chunk(
                            obs["B"][0], noise=obs["B"][1]).cpu()
                        rec["obs_B_max_abs_vs_eager"] = round(
                            (ob - ref["B"]).abs().max().item(), 6)
                        p50, raw = _time_predict(policy, obs["A"][0],
                                                 obs["A"][1], args.iters,
                                                 args.warmup)
                        rec.update({"p50A": p50,
                                    "raw_ms": [round(x, 3) for x in raw],
                                    "correct": bool(rec["finite"]
                                                    and mad < MAX_ABS_GATE)})
                    finally:
                        cleanup()
                        gc.collect(); torch.cuda.empty_cache()
            except Exception as e:
                import traceback; traceback.print_exc()
                rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
            # rollback check: the interface must be restored by cleanup()
            cur = policy.model.vlm_with_expert.get_attention_interface
            try:
                cur_fn = cur()
            except Exception:
                cur_fn = None
            rec["iface_restored"] = (
                getattr(cur_fn, "__func__", cur_fn) is _orig_id)
            rrec["arms"][aname] = rec
            print(f"[t24axis r{rnd}] {aname:9s} p50A={rec.get('p50A', 'ERR')} "
                  f"correct={rec.get('correct')} installed="
                  f"{(rec.get('report_attention_qk') or {}).get('installed')} "
                  f"iface_restored={rec['iface_restored']} "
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

    ana = {"paired_bf16_minus_fp32": _paired("axis_bf16", "axis_fp32"),
           "p50A_per_round": {n: [r["arms"].get(n, {}).get("p50A")
                                  for r in out["rounds"]] for n in arms}}
    ana["median_paired_bf16_minus_fp32"] = (
        round(statistics.median(ana["paired_bf16_minus_fp32"]), 3)
        if ana["paired_bf16_minus_fp32"] else None)
    ana["all_installed_flags"] = [
        r["arms"].get(n, {}).get("report_attention_qk", {}).get("installed")
        for r in out["rounds"] for n in arms]
    ana["all_iface_restored"] = [
        r["arms"].get(n, {}).get("iface_restored")
        for r in out["rounds"] for n in arms]
    ana["all_correct"] = [r["arms"].get(n, {}).get("correct")
                          for r in out["rounds"] for n in arms]
    out["analysis"] = ana

    checks = {
        "report_flags": ana["all_installed_flags"] ==
                        [False, True] * args.rounds,
        "iface_restored_all": all(ana["all_iface_restored"]),
        "correct_all": all(ana["all_correct"]),
        "paired_negative_majority": sum(
            1 for v in ana["paired_bf16_minus_fp32"] if v < 0) * 2
            > len(ana["paired_bf16_minus_fp32"]),
    }
    out["checks"] = checks
    print("checks:", checks)

    op = ROOT / "results" / f"task24_axis_e2e_{args.tag}.json"
    op.parent.mkdir(parents=True, exist_ok=True)
    op.write_text(json.dumps(out, indent=2))
    print("wrote", op)
    print("median bf16-fp32:", ana["median_paired_bf16_minus_fp32"],
          "| all checks:", all(checks.values()))
    sys.exit(0 if all(checks.values()) else 1)


if __name__ == "__main__":
    main()