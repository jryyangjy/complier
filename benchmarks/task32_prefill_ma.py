#!/usr/bin/env python
"""Phase VIII §4 task32: PREFILL-backbone max-autotune probe (§10.107 line A).

§10.107 inventory: the prefill VLM backbone (region prefill_vlmf:
B=1 1.96ms / B=2 2.48ms per §10.93 profile) compiles with
prefill.mode="reduce-overhead" -> max_autotune OFF -> inductor
heuristic GEMM picks (compiler.py `torch.compile(vlmf, mode=spec.mode)`).
This is the SAME untapped pattern vision had before task29, and the
search space never included prefill max-autotune (_RAND_AXES
prefill_mode = {default, reduce-overhead} only). The vision recipe
proven transferable: region -18% (task29), deterministic via pin
protocol (tasks 30/31).

Probe design (potential-finding ONLY — adoption needs the full
capture/replay protocol like task30/31, that would be task33):

  arms  cur = current stack: t30b1 table + cg_consolidated_ma +
              prefill.mode=reduce-overhead  (§10.103 ROBUST_ADOPTED)
        pma = SAME + prefill.mode=max-autotune (backbone GEMMs get
              EXHAUSTIVE autotune at install; they MISS the table ->
              passthrough, selection stochastic per install like
              task29's ma arm; denoise+vision stay pinned/deterministic)
  5 alternating paired rounds; E2E p50 + embed region + PREFILL region
  (vlmf forward wrapped) + 6-obs gate (informational here: stochastic
  selection may fail the gate like task29 — the question is TIMING
  POTENTIAL, gate behavior gets solved by the pin protocol if so).

PRE-REGISTERED verdicts:
  PREFILL_MA_POTENTIAL : median(pma-cur) <= -0.15ms (~8% of the 1.96ms
                         region; above the §10.96 sub-ms noise floor)
                         -> proceed to task33 capture/replay on the
                         merged table (denoise U vision U prefill).
  NO_WIN               : median > -0.15ms -> line A closed with data
                         (prefill backbone GEMMs already near-optimal
                         under heuristic picks).
  ERROR                : infrastructure failure (reported, retried).
"""
from __future__ import annotations
import argparse, json, os, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks")); sys.path.insert(0, str(ROOT))
import torch


def _plan(table: str, prefill_mode: str) -> dict:
    return {"graph_passes": ["per_request_licm", "fuse_shared_input_linears"],
            "prefill": {"compile": True, "mode": prefill_mode,
                        "scope": "prefill", "vision": "cg_consolidated_ma",
                        "kv_clone": False},
            "denoise": {"compile": True, "mode": "max-autotune",
                        "cudagraph": True, "granularity": 1,
                        "cudagraph_scope": "per-unit"},
            "cache": "static_cache", "kernel_tier": "default",
            "source": "rules", "mark_step_begin": True,
            "fp32_precision": "high",
            "vision_batch_cameras": True,
            "attention_qk_dtype": "bf16",
            "autotune_pin": table}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--table", default=str(
        ROOT / "results" / "autotune_pin_vision_ma_t30b1.json"))
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--tag", default="t32")
    ap.add_argument("--out", default=None)
    ap.add_argument("--envelope-src", default=str(
        ROOT / "results" / "task25c_pin_probe_t25c.json"))
    ap.add_argument("--envelope-path", default="phases.A0_base.obs_max_abs")
    args = ap.parse_args()
    print("hostname:", subprocess.run(["hostname"], capture_output=True,
                                      text=True).stdout.strip(), flush=True)
    print(subprocess.run(["nvidia-smi", "--query-gpu=name,uuid",
                          "--format=csv,noheader"],
                         capture_output=True, text=True
                         ).stdout.strip(), flush=True)
    assert torch.cuda.is_available()

    import tempfile as _tempfile
    _iso = os.environ.get("FLOWSPEC_PIN_CACHE_BASE",
                          "/cluster/data/users/yjy/FlowSpec/artifacts")
    os.makedirs(_iso, exist_ok=True)
    _ind = _tempfile.mkdtemp(prefix="flowspec_pin_ind_", dir=_iso)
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
                           B=args.batch) for nm in "ABCDEF"}
    with torch.inference_mode():
        ref = {nm: policy.predict_action_chunk(b, noise=n).cpu().clone()
               for nm, (b, n) in obs.items()}

    plans = {
        "cur": CompilePlan.from_dict(_plan(args.table, "reduce-overhead")),
        "pma": CompilePlan.from_dict(_plan(args.table, "max-autotune")),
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
                reg_e, reg_p = [], []
                orig_embed = model.embed_prefix
                orig_vlmf = model.vlm_with_expert.forward

                def w_embed(*a, **k):
                    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
                    s.record(); r = orig_embed(*a, **k); e.record()
                    reg_e.append((s, e)); return r

                def w_vlmf(*a, **k):
                    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
                    s.record(); r = orig_vlmf(*a, **k); e.record()
                    reg_p.append((s, e)); return r

                model.embed_prefix = w_embed
                model.vlm_with_expert.forward = w_vlmf
                try:
                    for _ in range(args.warmup):
                        policy.predict_action_chunk(batch, noise=noise)
                    torch.cuda.synchronize()
                    reg_e.clear(); reg_p.clear()   # IN-PLACE
                    ts = []
                    for _ in range(args.iters):
                        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
                        s.record()
                        policy.predict_action_chunk(batch, noise=noise)
                        e.record(); torch.cuda.synchronize()
                        ts.append(s.elapsed_time(e))
                    embed_ms = round(sum(x.elapsed_time(y)
                                         for x, y in reg_e)
                                     / max(1, len(reg_e)), 3) if reg_e else None
                    prefill_ms = round(sum(x.elapsed_time(y)
                                           for x, y in reg_p)
                                       / max(1, len(reg_p)), 3) if reg_p else None
                finally:
                    model.embed_prefix = orig_embed
                    model.vlm_with_expert.forward = orig_vlmf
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
                ps = (rep.get("autotune_pin") or {}).get("final_stats") or {}
                return {"label": label, "install_s": install_s,
                        "p50": round(xs[len(xs) // 2], 3),
                        "p95": round(xs[int(0.95 * len(xs)) - 1], 3),
                        "embed_ms": embed_ms, "prefill_ms": prefill_ms,
                        "obs_bit_hashes": bits, "obs_max_abs": om,
                        "finite": finite, "gate_pass": bool(ok),
                        "gate_reason": reason,
                        "pin_misses": ps.get("misses"),
                        "pin_hits": ps.get("hits")}
        finally:
            if cleanup is not None:
                cleanup()
            torch.cuda.empty_cache()

    rounds = []
    for r in range(args.rounds):
        order = ("cur", "pma") if r % 2 == 0 else ("pma", "cur")
        entry = {"round": r, "order": list(order), "arms": {}}
        for lbl in order:
            entry["arms"][lbl] = one_arm(lbl, plans[lbl])
            a = entry["arms"][lbl]
            print(f"[r{r} {lbl}] p50={a['p50']} embed={a['embed_ms']} "
                  f"prefill={a['prefill_ms']} gate={a['gate_pass']} "
                  f"install={a['install_s']}s misses={a['pin_misses']}",
                  flush=True)
        entry["diff_pma_minus_cur_ms"] = round(
            entry["arms"]["pma"]["p50"] - entry["arms"]["cur"]["p50"], 3)
        rounds.append(entry)

    diffs = sorted(e["diff_pma_minus_cur_ms"] for e in rounds)
    med = diffs[len(diffs) // 2]
    pma_bits = [json.dumps(e["arms"]["pma"]["obs_bit_hashes"],
                           sort_keys=True) for e in rounds]
    pma_det = len(set(pma_bits)) == 1
    cur_det = len(set(json.dumps(e["arms"]["cur"]["obs_bit_hashes"],
                                 sort_keys=True) for e in rounds)) == 1
    gates = {l: sum(1 for e in rounds if e["arms"][l]["gate_pass"])
             for l in ("cur", "pma")}
    verdict = "PREFILL_MA_POTENTIAL" if med <= -0.15 else "NO_WIN"
    out = {"format": "flowspec-task32-v1",
           "verdict_PRE_REGISTERED": verdict,
           "protocol": {"rounds": args.rounds, "iters": args.iters,
                        "table": args.table,
                        "gate_informational": ("pma selection is stochastic "
                                               "(unpinned prefill misses); "
                                               "gate state reported, not part "
                                               "of the verdict"),
                        "envelope_src": args.envelope_src,
                        "envelope_path": args.envelope_path},
           "median_diff_ms": round(med, 3),
           "diffs_ms": [e["diff_pma_minus_cur_ms"] for e in rounds],
           "wins": sum(1 for d in diffs if d < 0),
           "gate_pass_rounds": gates,
           "pma_bit_identical_across_rounds": pma_det,
           "cur_bit_identical_across_rounds": cur_det,
           "rounds": rounds,
           "provenance": {
               "code_version": subprocess.run(
                   ["git", "rev-parse", "HEAD"], cwd=ROOT,
                   capture_output=True, text=True).stdout.strip(),
               "device": torch.cuda.get_device_name(0),
               "batch": args.batch, "cache_dir_private": _ind}}
    out_path = Path(args.out) if args.out else \
        ROOT / "results" / f"task32_prefill_ma_{args.tag}.json"
    out_path.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print("VERDICT:", verdict, "median:", med, "diffs:",
          out["diffs_ms"], "gates:", gates, "pma_det:", pma_det, flush=True)
    print("wrote", out_path, flush=True)


if __name__ == "__main__":
    main()