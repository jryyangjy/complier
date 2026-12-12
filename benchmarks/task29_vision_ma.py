#!/usr/bin/env python
"""Phase VIII §4 task29: does max-autotune on the VISION region pay?

Pre-registered question (after task27/28, §10.100-101): the batched
vision-tower call is 92-95% of embed_prefix (B=1 5.64ms / B=2 8.57ms)
and its GEMMs use INDUCTOR HEURISTIC picks (cg_consolidated compiles
with reduce-overhead -> max_autotune OFF; no autotune search, so pin
coverage is moot). New scope "cg_consolidated_ma" enables
max_autotune=True for that region's compile (EXHAUSTIVE via env).

Protocol (capstone-pattern, B=1 first):
  arms   cur = deliverable plan, vision=cg_consolidated
         ma  = same plan + pin table, vision=cg_consolidated_ma
  rounds 5, alternating order; per round: E2E p50/p95 (CUDA events),
         embed_prefix region time (event wrapper on the INSTALLED
         callable), 6-obs bit hashes + never-relaxed gate (B=1
         envelope task25c_pin_probe_t25c.json), pin stats from the
         EXECUTOR report (no harness-level install — §10.98 lesson).
  verdict PRE-REGISTERED:
    VISION_MA_ADOPT_CANDIDATE : median(ma-cur) <= -0.5ms AND all
                                rounds gate-PASS on both arms
    NO_WIN                    : median > -0.5ms
    GATE_BLOCKED              : any gate FAIL (direction not closed —
                                report the max_abs, do not relax)
Sub-ms medians are execution-state dominated (§10.96): a "win" here
is a CANDIDATE requiring the full pin/determinism protocol before
adoption — max_autotune makes vision selection timing-dependent.
"""
from __future__ import annotations
import argparse, json, os, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks")); sys.path.insert(0, str(ROOT))
import torch


def _plan(vision: str, table: str | None) -> dict:
    d = {"graph_passes": ["per_request_licm", "fuse_shared_input_linears"],
         "prefill": {"compile": True, "mode": "reduce-overhead",
                     "scope": "prefill", "vision": vision,
                     "kv_clone": False},
         "denoise": {"compile": True, "mode": "max-autotune",
                     "cudagraph": True, "granularity": 1,
                     "cudagraph_scope": "per-unit"},
         "cache": "static_cache", "kernel_tier": "default",
         "source": "rules", "mark_step_begin": True,
         "fp32_precision": "high",
         "vision_batch_cameras": True,
         "attention_qk_dtype": "bf16"}
    if table:
        d["autotune_pin"] = table
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--table", default=str(
        ROOT / "results" / "autotune_pin_denoise_t25z33_realloc.json"))
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--tag", default="t29")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    print("hostname:", subprocess.run(["hostname"], capture_output=True,
                                      text=True).stdout.strip(), flush=True)
    print(subprocess.run(["nvidia-smi", "--query-gpu=name,uuid",
                          "--format=csv,noheader"],
                         capture_output=True, text=True
                         ).stdout.strip(), flush=True)
    assert torch.cuda.is_available()

    import tempfile as _tempfile
    _iso_base = os.environ.get("FLOWSPEC_PIN_CACHE_BASE",
                               "/cluster/data/users/yjy/FlowSpec/artifacts")
    os.makedirs(_iso_base, exist_ok=True)
    _ind = _tempfile.mkdtemp(prefix="flowspec_pin_ind_", dir=_iso_base)
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = _ind
    print("private inductor cache:", _ind, flush=True)

    # gate (never relaxed)
    import task25c_pin_probe as t25c
    t25c.torch = torch
    env_src = json.loads((ROOT / "results" /
                          "task25c_pin_probe_t25c.json").read_text())
    envelope = env_src["phases"]["A0_base"]["obs_max_abs"]

    from p2_multilevel import load_policy
    from run_smolvla import build_batch
    from ai_compiler.compiler import execute_plan
    from ai_compiler.plan import CompilePlan

    torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    g = torch.Generator().manual_seed(0)
    policy = load_policy()
    model = policy.model
    batch, noise = build_batch(policy, "cuda", g, B=args.batch)
    obs = {nm: build_batch(policy, "cuda",
                           torch.Generator().manual_seed(t25c.OBS_SEEDS[nm]),
                           B=args.batch)
           for nm in "ABCDEF"}
    with torch.inference_mode():
        ref = {nm: policy.predict_action_chunk(b, noise=n).cpu().clone()
               for nm, (b, n) in obs.items()}

    table = str(ROOT / args.table) if not os.path.isabs(args.table) \
        else args.table
    plans = {"cur": CompilePlan.from_dict(_plan("cg_consolidated", table)),
             "ma": CompilePlan.from_dict(
                 _plan("cg_consolidated_ma", table))}
    for p in plans.values():
        assert not p.validate(), p.validate()

    import itertools
    import torch._functorch.aot_autograd as aot_mod

    def one_arm(label, plan):
        aot_mod.AOT_COUNTER = itertools.count(0)
        torch.cuda.empty_cache()
        cleanup = None
        t0 = time.perf_counter()
        try:
            with torch.inference_mode():
                _s, rep, cleanup = execute_plan(policy, batch, noise, plan)
                install_s = round(time.perf_counter() - t0, 1)
                # embed region timing on the INSTALLED callable
                reg = []
                orig_embed = model.embed_prefix

                def wrapped(*a, **k):
                    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
                    s.record(); r = orig_embed(*a, **k); e.record()
                    reg.append((s, e)); return r

                model.embed_prefix = wrapped
                try:
                    for _ in range(args.warmup):
                        policy.predict_action_chunk(batch, noise=noise)
                    torch.cuda.synchronize()
                    reg.clear()      # IN-PLACE (closure)
                    ts = []
                    for _ in range(args.iters):
                        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
                        s.record()
                        policy.predict_action_chunk(batch, noise=noise)
                        e.record(); torch.cuda.synchronize()
                        ts.append(s.elapsed_time(e))
                    embed_ms = round(sum(x.elapsed_time(y)
                                         for x, y in reg) / max(1, len(reg)),
                                     3) if reg else None
                finally:
                    model.embed_prefix = orig_embed
                xs = sorted(ts)
                om, finite = {}, True
                for nm in "ABCDEF":
                    b, n = obs[nm]
                    with torch.inference_mode():
                        o = policy.predict_action_chunk(b, noise=n).cpu()
                    finite = finite and bool(torch.isfinite(o).all())
                    om[nm] = round((o - ref[nm]).abs().max().item(), 6)
                ok, reason = t25c.gate_check(
                    {"obs_max_abs": om, "finite": finite}, envelope)
                return {"label": label, "install_s": install_s,
                        "p50": round(xs[len(xs) // 2], 3),
                        "p95": round(xs[int(0.95 * len(xs)) - 1], 3),
                        "embed_ms": embed_ms, "obs_max_abs": om,
                        "finite": finite, "gate_pass": bool(ok),
                        "gate_reason": reason,
                        "pin_misses": ((rep.get("autotune_pin") or {})
                                       .get("final_stats") or {}).get(
                                           "misses")}
        finally:
            if cleanup is not None:
                cleanup()
            torch.cuda.empty_cache()

    rounds = []
    for r in range(args.rounds):
        order = ("cur", "ma") if r % 2 == 0 else ("ma", "cur")
        entry = {"round": r, "order": list(order), "arms": {}}
        for lbl in order:
            entry["arms"][lbl] = one_arm(lbl, plans[lbl])
            a = entry["arms"][lbl]
            print(f"[r{r} {lbl}] p50={a['p50']} embed={a['embed_ms']} "
                  f"gate={a['gate_pass']} install={a['install_s']}s "
                  f"misses={a['pin_misses']}", flush=True)
        d = entry["arms"]["ma"]["p50"] - entry["arms"]["cur"]["p50"]
        entry["diff_ma_minus_cur_ms"] = round(d, 3)
        rounds.append(entry)

    diffs = sorted(e["diff_ma_minus_cur_ms"] for e in rounds)
    med = diffs[len(diffs) // 2]
    gates_ok = all(e["arms"][l]["gate_pass"]
                   for e in rounds for l in ("cur", "ma"))
    if not gates_ok:
        verdict = "GATE_BLOCKED"
    elif med <= -0.5:
        verdict = "VISION_MA_ADOPT_CANDIDATE"
    else:
        verdict = "NO_WIN"
    out = {"format": "flowspec-task29-v1",
           "verdict_PRE_REGISTERED": verdict,
           "protocol": {"rounds": args.rounds, "iters": args.iters,
                        "gate": "task25c never-relaxed B=1 envelope",
                        "harness_pin_install": False},
           "median_diff_ms": round(med, 3),
           "diffs_ms": [e["diff_ma_minus_cur_ms"] for e in rounds],
           "wins": sum(1 for d in diffs if d < 0),
           "rounds": rounds,
           "provenance": {
               "code_version": subprocess.run(
                   ["git", "rev-parse", "HEAD"], cwd=ROOT,
                   capture_output=True, text=True).stdout.strip(),
               "device": torch.cuda.get_device_name(0),
               "batch": args.batch, "table": args.table,
               "cache_dir_private": _ind}}
    out_path = Path(args.out) if args.out else \
        ROOT / "results" / f"task29_vision_ma_{args.tag}.json"
    out_path.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print("VERDICT:", verdict, "median:", med, "diffs:",
          out["diffs_ms"], flush=True)
    print("wrote", out_path, flush=True)


if __name__ == "__main__":
    main()