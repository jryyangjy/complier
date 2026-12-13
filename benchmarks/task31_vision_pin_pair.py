#!/usr/bin/env python
"""Phase VIII §4 task31: IN-JOB paired confirmation of the task30 table.

task30 (§10.102, job 30857) produced a deterministic vision-slot pin
table (VISION_PIN_GATE_PASS: replays x2 bit-identical, 546/546 hits,
never-relaxed gate PASS) whose captured draw reproduces task29's
winning mixed selections. But task30 was REPLAY-ONLY: the -1.076ms
median 5/5 paired claim is task29's (§10.101, job 30766, unpinned ma
arm, GATE_BLOCKED by selection stochasticity). This job pairs the two
in ONE session/board state:

  arms   cur   = deliverable, vision=cg_consolidated + t25z33 table
         mapin = vision=cg_consolidated_ma + task30 table (t30b1)
  rounds 5 alternating; per install: E2E p50/p95 (CUDA events),
         embed region time, 6-obs bit hashes + never-relaxed gate
         (B=1 task25c envelope), pin misses from the EXECUTOR report
         (no harness-level install — §10.98 lesson).

  Extra in-job check task29 lacked: mapin bit hashes must be IDENTICAL
  across all 5 independent installs (the determinism claim under the
  paired harness, not just task30's two back-to-back replays).

PRE-REGISTERED verdicts:
  VISION_PIN_ROBUST_ADOPTED : median(mapin-cur) <= -0.5ms AND all
                              10 installs gate-PASS AND mapin bit
                              hashes identical across all rounds.
                              (Adoption then follows the 25z28
                              convention; the table already carries
                              workload + gate_verified meta.)
  DET_UNSTABLE              : gates pass but mapin bits differ
                              across rounds (the pin did NOT freeze
                              selection under the paired harness —
                              report; direction not closed).
  NO_REPRO                  : all gates pass, mapin deterministic,
                              but median > -0.5ms (task29's win did
                              not survive the deterministic table;
                              direction not closed, report diffs).
  GATE_BLOCKED              : any gate FAIL (never relax; report).
"""
from __future__ import annotations
import argparse, json, os, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks")); sys.path.insert(0, str(ROOT))
import torch


def _plan(vision: str, table: str | None,
          prefill_mode: str = "reduce-overhead") -> dict:
    d = {"graph_passes": ["per_request_licm", "fuse_shared_input_linears"],
         "prefill": {"compile": True, "mode": prefill_mode,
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
    ap.add_argument("--cur-table", default=str(
        ROOT / "results" / "autotune_pin_denoise_t25z33_realloc.json"))
    ap.add_argument("--pin-table", default=str(
        ROOT / "results" / "autotune_pin_vision_ma_t30b1.json"))
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--tag", default="t31")
    ap.add_argument("--out", default=None)
    # gate envelope is workload-specific (same convention as task30):
    # B=1 task25c phases.A0_base.obs_max_abs; B=2 task25m
    # phases.A0_base.envelope
    ap.add_argument("--envelope-src", default=str(
        ROOT / "results" / "task25c_pin_probe_t25c.json"))
    ap.add_argument("--envelope-path", default="phases.A0_base.obs_max_abs")
    # task34 (§10.109): the PIN arm may compile prefill with a different
    # mode than cur (e.g. max-autotune for the prefill-backbone lever);
    # default keeps the historical both-arms-reduce-overhead behaviour.
    ap.add_argument("--pin-prefill-mode", default="reduce-overhead")
    # task34b (§10.110): the CUR arm's vision mode must default to the
    # verified deliverable config; task34's first attempt used the
    # cg_consolidated default with a t30b1 table = an UNVERIFIED hybrid
    # (pointwise entries of the merged table shifted its numerics into
    # a gate FAIL). Default preserves the historical task31/31b2 arms.
    ap.add_argument("--cur-vision-mode", default="cg_consolidated")
    # §10.109: adoption threshold is lever-specific; default -0.5 keeps
    # the vision-line history, task34 passes -0.2 (task32 POTENTIAL level)
    ap.add_argument("--adopt-threshold", type=float, default=-0.5)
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

    import task25c_pin_probe as t25c
    t25c.torch = torch
    bit_hash = t25c._bit_hash
    _env_doc = json.loads(Path(args.envelope_src).read_text())
    for _k in args.envelope_path.split("."):
        _env_doc = _env_doc[_k]
    envelope = _env_doc
    print("envelope from", args.envelope_src, args.envelope_path,
          envelope, flush=True)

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

    def abspath(p):
        return str(ROOT / p) if not os.path.isabs(p) else p

    plans = {
        "cur": CompilePlan.from_dict(
            _plan(args.cur_vision_mode, abspath(args.cur_table))),
        "mapin": CompilePlan.from_dict(
            _plan("cg_consolidated_ma", abspath(args.pin_table),
                  prefill_mode=args.pin_prefill_mode)),
    }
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
                    reg.clear()      # IN-PLACE (closure gotcha)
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
                bits, om, finite = {}, {}, True
                for nm in "ABCDEF":
                    b, n = obs[nm]
                    with torch.inference_mode():
                        o = policy.predict_action_chunk(b, noise=n).cpu()
                    bits[nm] = bit_hash(o)
                    finite = finite and bool(torch.isfinite(o).all())
                    om[nm] = round((o - ref[nm]).abs().max().item(), 6)
                ok, reason = t25c.gate_check(
                    {"obs_max_abs": om, "finite": finite}, envelope)
                pin_stats = (rep.get("autotune_pin") or {}).get(
                    "final_stats") or {}
                return {"label": label, "install_s": install_s,
                        "p50": round(xs[len(xs) // 2], 3),
                        "p95": round(xs[int(0.95 * len(xs)) - 1], 3),
                        "embed_ms": embed_ms, "obs_bit_hashes": bits,
                        "obs_max_abs": om, "finite": finite,
                        "gate_pass": bool(ok), "gate_reason": reason,
                        "pin_misses": pin_stats.get("misses"),
                        "pin_hits": pin_stats.get("hits"),
                        "pin_lookups": pin_stats.get("lookups")}
        finally:
            if cleanup is not None:
                cleanup()
            torch.cuda.empty_cache()

    rounds = []
    for r in range(args.rounds):
        order = ("cur", "mapin") if r % 2 == 0 else ("mapin", "cur")
        entry = {"round": r, "order": list(order), "arms": {}}
        for lbl in order:
            entry["arms"][lbl] = one_arm(lbl, plans[lbl])
            a = entry["arms"][lbl]
            print(f"[r{r} {lbl}] p50={a['p50']} embed={a['embed_ms']} "
                  f"gate={a['gate_pass']} install={a['install_s']}s "
                  f"misses={a['pin_misses']}", flush=True)
        d = entry["arms"]["mapin"]["p50"] - entry["arms"]["cur"]["p50"]
        entry["diff_mapin_minus_cur_ms"] = round(d, 3)
        rounds.append(entry)

    diffs = sorted(e["diff_mapin_minus_cur_ms"] for e in rounds)
    med = diffs[len(diffs) // 2]
    gates_ok = all(e["arms"][l]["gate_pass"]
                   for e in rounds for l in ("cur", "mapin"))
    mapin_bits = [json.dumps(e["arms"]["mapin"]["obs_bit_hashes"],
                             sort_keys=True) for e in rounds]
    mapin_det = len(set(mapin_bits)) == 1
    cur_bits = [json.dumps(e["arms"]["cur"]["obs_bit_hashes"],
                           sort_keys=True) for e in rounds]
    cur_det = len(set(cur_bits)) == 1
    if not gates_ok:
        verdict = "GATE_BLOCKED"
    elif not mapin_det:
        verdict = "DET_UNSTABLE"
    elif med <= args.adopt_threshold:
        verdict = "VISION_PIN_ROBUST_ADOPTED"
    else:
        verdict = "NO_REPRO"
    out = {"format": "flowspec-task31-v1",
           "verdict_PRE_REGISTERED": verdict,
           "protocol": {"rounds": args.rounds, "iters": args.iters,
                        "gate": ("never-relaxed envelope from "
                                 + args.envelope_src + " @ "
                                 + args.envelope_path),
                        "harness_pin_install": False,
                        "cur_table": args.cur_table,
                        "pin_table": args.pin_table,
                        "envelope_src": args.envelope_src,
                        "envelope_path": args.envelope_path,
                        "pin_prefill_mode": args.pin_prefill_mode,
                        "adopt_threshold_ms": args.adopt_threshold},
           "median_diff_ms": round(med, 3),
           "diffs_ms": [e["diff_mapin_minus_cur_ms"] for e in rounds],
           "wins": sum(1 for d in diffs if d < 0),
           "mapin_bit_identical_across_rounds": mapin_det,
           "cur_bit_identical_across_rounds": cur_det,
           "rounds": rounds,
           "provenance": {
               "code_version": subprocess.run(
                   ["git", "rev-parse", "HEAD"], cwd=ROOT,
                   capture_output=True, text=True).stdout.strip(),
               "device": torch.cuda.get_device_name(0),
               "batch": args.batch,
               "cache_dir_private": _ind}}
    out_path = Path(args.out) if args.out else \
        ROOT / "results" / f"task31_vision_pin_pair_{args.tag}.json"
    out_path.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print("VERDICT:", verdict, "median:", med, "diffs:",
          out["diffs_ms"], "mapin_det:", mapin_det, flush=True)
    print("wrote", out_path, flush=True)


if __name__ == "__main__":
    main()