#!/usr/bin/env python
"""Phase VIII §4 task30: deterministic vision-slot pin capture/replay.

task29 (§10.101): vision-region max-autotune wins -1.076ms median 5/5
(embed 6.01->4.93, spread 0.03ms) but is GATE_BLOCKED by selection
stochasticity (obsC 0.043753 FAIL 4/5 installs, 1/5 pass). Same
failure family the PinPipeline solved for denoise (25z27-33). This
script extends the machinery to the VISION slots while FROZEN-preserving
the verified denoise table:

  capture : AutotunePin(t25z33_table, mode="capture", record=True) —
            denoise slots are SERVED from the frozen table (numerics
            preserved, no re-draw), vision slots miss -> EXHAUSTIVE
            autotune -> recorded. build_table() seeds from the live
            table and merges recorded events = frozen denoise U new
            vision slots by construction.
  replay  : pin mode + ma plan carrying the merged table ->
            deterministic vision selection; gate (never relaxed,
            B=1 t25c envelope) + determinism (2nd replay bit-identical).
  ladder  : if no attempt passes: attribute per NEW vision slot
            (force ATen via _penalize_family — the slot's non-triton
            "mm" candidate is choice[0]), rank by worst-obs delta,
            escalate forcing rungs (29550 lesson: ladders, not
            one-shots).

PRE-REGISTERED verdicts:
  VISION_PIN_GATE_PASS      : a replay (or ladder rung) passes the
                              gate clean (misses==0, all 6 obs) AND a
                              2nd replay is bit-identical on all obs.
                              Adoption still requires the full
                              robustness stamp + workload meta — this
                              script produces the CANDIDATE table.
  GATE_BLOCKED_AFTER_LADDER : nothing passes; per-slot attribution
                              reported (direction NOT closed).
  CAPTURE_ERROR             : infrastructure failure.
"""
from __future__ import annotations
import argparse, copy, itertools, json, os, subprocess, sys, time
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
    ap.add_argument("--base-table", default=str(
        ROOT / "results" / "autotune_pin_denoise_t25z33_realloc.json"))
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--attempts", type=int, default=3)
    ap.add_argument("--iters", type=int, default=15)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--tag", default="t30")
    ap.add_argument("--workdir", default=None)
    ap.add_argument("--out", default=None)
    # gate envelope is workload-specific: B=1 task25c nested under
    # phases.A0_base.obs_max_abs; B=2 task25m under phases.A0_base.envelope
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
    workdir = Path(args.workdir) if args.workdir else \
        Path(_iso) / f"task30_{args.tag}_tables"
    workdir.mkdir(parents=True, exist_ok=True)
    print("private inductor cache:", _ind, "| workdir:", workdir,
          flush=True)

    from ai_compiler.autotune_pin import AutotunePin
    from ai_compiler.pin_pipeline import PinPipeline, TRITON_PREFIX, \
        _penalize_family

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
    batch, noise = build_batch(policy, "cuda", g, B=args.batch)
    obs = {nm: build_batch(policy, "cuda",
                           torch.Generator().manual_seed(t25c.OBS_SEEDS[nm]),
                           B=args.batch) for nm in "ABCDEF"}
    with torch.inference_mode():
        ref = {nm: policy.predict_action_chunk(b, noise=n).cpu().clone()
               for nm, (b, n) in obs.items()}

    base_table = AutotunePin.load(args.base_table, strict_meta=False)
    base_keys = {op: set(cks) for op, cks in base_table["choices"].items()}

    plan_ma_notable = CompilePlan.from_dict(_plan("cg_consolidated_ma",
                                                  None))
    assert not plan_ma_notable.validate(), plan_ma_notable.validate()

    import torch._functorch.aot_autograd as aot_mod

    def numerics():
        bits, om, finite = {}, {}, True
        for nm in "ABCDEF":
            b, n = obs[nm]
            with torch.inference_mode():
                o = policy.predict_action_chunk(b, noise=n).cpu()
            bits[nm] = bit_hash(o)
            finite = finite and bool(torch.isfinite(o).all())
            om[nm] = round((o - ref[nm]).abs().max().item(), 6)
        ok, reason = t25c.gate_check({"obs_max_abs": om, "finite": finite},
                                     envelope)
        return bits, om, finite, bool(ok), reason

    def install(label, plan_dict, wrapper=None, iters=None):
        aot_mod.AOT_COUNTER = itertools.count(0)
        if wrapper is not None:
            wrapper.install()
        plan = CompilePlan.from_dict(plan_dict)
        assert not plan.validate(), plan.validate()
        rec = {"label": label}
        t0 = time.perf_counter()
        cleanup = None
        try:
            with torch.inference_mode():
                _s, rep, cleanup = execute_plan(policy, batch, noise, plan)
                rec["install_s"] = round(time.perf_counter() - t0, 1)
                for _ in range(args.warmup):
                    policy.predict_action_chunk(batch, noise=noise)
                torch.cuda.synchronize()
                ts = []
                n = iters if iters is not None else args.iters
                for _ in range(n):
                    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
                    s.record()
                    policy.predict_action_chunk(batch, noise=noise)
                    e.record(); torch.cuda.synchronize()
                    ts.append(s.elapsed_time(e))
                xs = sorted(ts)
                rec["p50"] = round(xs[len(xs) // 2], 3)
                bits, om, finite, ok, reason = numerics()
                rec.update(obs_bit_hashes=bits, obs_max_abs=om,
                           finite=finite, gate_pass=ok, gate_reason=reason)
                ap_r = (rep.get("autotune_pin") or {})
                if ap_r:
                    rec["pin_report"] = ap_r.get("final_stats")
                if wrapper is not None:
                    rec["wrapper_stats"] = dict(wrapper.stats)
                    rec["wrapper_misses"] = list(wrapper.miss_detail)[:20]
        except Exception as e:
            import traceback; traceback.print_exc()
            rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
        finally:
            if cleanup is not None:
                cleanup()
            if wrapper is not None:
                wrapper.uninstall()     # §10.98: ALWAYS uninstall
            torch.cuda.empty_cache()
        print(f"[{label}] " + (f"ERR {rec['error'][:120]}" if "error" in rec
              else f"p50={rec['p50']} gate={rec['gate_pass']} "
                   f"install={rec['install_s']}s"), flush=True)
        return rec

    def new_vision_slots(table):
        out = []
        for op, cks in table["choices"].items():
            for ck in cks:
                if ck not in base_keys.get(op, set()):
                    out.append({"op": op, "cache_key": list(ck)
                                if isinstance(ck, tuple) else ck,
                                "ck_repr": str(ck)[:120]})
        return out

    def gate_clean(rec):
        st = rec.get("wrapper_stats") or rec.get("pin_report") or {}
        return (not rec.get("error") and rec.get("gate_pass")
                and st.get("misses", 1) == 0
                and st.get("hits") == st.get("lookups"))

    report = {"format": "flowspec-task30-v1",
              "base_table": args.base_table,
              "batch": args.batch,
              "envelope_src": args.envelope_src,
              "envelope_path": args.envelope_path,
              "envelope": envelope,
              "attempts": [], "ladder": [], "provenance": {
                  "code_version": subprocess.run(
                      ["git", "rev-parse", "HEAD"], cwd=ROOT,
                      capture_output=True, text=True).stdout.strip(),
                  "device": torch.cuda.get_device_name(0),
                  "cache_dir_private": _ind, "workdir": str(workdir)}}

    # ---- phase 1: capture + replay attempts ----
    adopted = None
    for it in range(1, args.attempts + 1):
        cap = AutotunePin(copy.deepcopy(base_table), mode="capture",
                          record=True)
        rc = install(f"capture{it}", _plan("cg_consolidated_ma", None),
                     wrapper=cap)
        if rc.get("error"):
            report["verdict"] = "CAPTURE_ERROR"
            break
        table = cap.build_table(extra_meta={
            "policy": "vision_ma_augment", "pipeline_iter": it,
            "workload": f"B={args.batch}",
            "parent_table": args.base_table})
        path = workdir / f"table_iter{it}.json"
        AutotunePin.save(table, path)
        n_new = len(new_vision_slots(table))
        report["attempts"].append(
            {"iter": it, "capture": rc, "table": str(path),
             "new_vision_slots": n_new})
        print(f"[capture{it}] new vision slots: {n_new}", flush=True)
        # replay + determinism
        rp = install(f"replay{it}",
                     _plan("cg_consolidated_ma", str(path)), iters=10)
        rp2 = install(f"replay{it}_det",
                      _plan("cg_consolidated_ma", str(path)), iters=3)
        det = (not rp.get("error") and not rp2.get("error")
               and rp.get("obs_bit_hashes") == rp2.get("obs_bit_hashes"))
        report["attempts"][-1].update(replay=rp, replay2=rp2,
                                      bit_identical=det)
        print(f"[replay{it}] gate={rp.get('gate_pass')} det={det} "
              f"reason={str(rp.get('gate_reason'))[:90]}", flush=True)
        if gate_clean(rp) and det:
            adopted = (table, path, it)
            break

    # ---- phase 2: attribution ladder (only if nothing passed) ----
    if adopted is None and report["attempts"]:
        cands = [a for a in report["attempts"]
                 if a.get("replay") and not a["replay"].get("error")]
        if cands:
            # worst-obs margin rule: pick the attempt with the smallest
            # worst-obs overshoot (deterministic data-driven rule,
            # 29550 lesson: not simply the last)
            def worst(a):
                om = a["replay"]["obs_max_abs"]
                return max(om[nm] / envelope[nm] for nm in "ABCDEF")
            best = min(cands, key=worst)
            table = AutotunePin.load(best["table"], strict_meta=False)
            slots = new_vision_slots(table)
            print(f"[attrib] base=iter{best['iter']} "
                  f"{len(slots)} new vision slots", flush=True)
            ref_om = best["replay"]["obs_max_abs"]
            arms = []
            for i, s in enumerate(slots):
                t = copy.deepcopy(table)
                slot = t["choices"][s["op"]][s["cache_key"]]["high"] \
                    if "high" in t["choices"][s["op"]][s["cache_key"]] \
                    else next(iter(t["choices"][s["op"]][s["cache_key"]]
                                   .values()))
                has_triton = any(n.startswith(TRITON_PREFIX) for n in slot)
                has_alt = any(not n.startswith(TRITON_PREFIX)
                              for n in slot)
                if not (has_triton and has_alt):
                    arms.append({"i": i, **{k: v for k, v in s.items()
                                            if k != "ck_repr"},
                                 "noop": True})
                    continue
                _penalize_family(slot,
                                 lambda n: n.startswith(TRITON_PREFIX))
                tp = workdir / f"table_attrib_S{i:02d}.json"
                AutotunePin.save(t, tp)
                r = install(f"attrib_S{i:02d}",
                            _plan("cg_consolidated_ma", str(tp)),
                            iters=3)
                om = r.get("obs_max_abs") or {}
                arms.append({"i": i, "op": s["op"], "noop": False,
                             **{k: v for k, v in s.items()
                                if k != "ck_repr"},
                             "table": str(tp),
                             "obs_max_abs": om,
                             "worst_ratio": round(max(
                                 om[nm] / envelope[nm]
                                 for nm in "ABCDEF"), 4) if om else None,
                             "gate_pass": r.get("gate_pass")})
                print(f"[attrib S{i:02d}] worst={arms[-1]['worst_ratio']}"
                      f" gate={r.get('gate_pass')}", flush=True)
            report["ladder"].append({"base_iter": best["iter"],
                                     "arms": arms})
            # rung replay: force ALL forceable slots (full-ATen vision =
            # guaranteed numerics == cur) then escalate down
            forceable = [a for a in arms if not a.get("noop")]
            if forceable:
                t = copy.deepcopy(table)
                for a in forceable:
                    slot = t["choices"][a["op"]][a["cache_key"]]["high"] \
                        if "high" in t["choices"][a["op"]][a["cache_key"]] \
                        else next(iter(
                            t["choices"][a["op"]][a["cache_key"]].values()))
                    _penalize_family(slot, lambda n:
                                     n.startswith(TRITON_PREFIX))
                fp = workdir / "table_all_aten.json"
                AutotunePin.save(t, fp)
                r = install("rung_all_aten",
                            _plan("cg_consolidated_ma", str(fp)),
                            iters=10)
                r2 = install("rung_all_aten_det",
                             _plan("cg_consolidated_ma", str(fp)),
                             iters=3)
                det = r.get("obs_bit_hashes") == r2.get("obs_bit_hashes")
                report["ladder"][-1]["all_aten"] = {
                    "replay": r, "bit_identical": det}
                print(f"[rung all-aten] gate={r.get('gate_pass')} "
                      f"det={det}", flush=True)
                if gate_clean(r) and det:
                    adopted = (t, fp, "all_aten")

    if adopted is not None:
        table, path, src = adopted
        report["verdict"] = "VISION_PIN_GATE_PASS"
        report["adopted"] = {"table": str(path), "source": str(src)}
    elif report.get("verdict") == "CAPTURE_ERROR":
        pass
    else:
        report["verdict"] = "GATE_BLOCKED_AFTER_LADDER"

    report["provenance"]["torch"] = torch.__version__
    out_path = Path(args.out) if args.out else \
        ROOT / "results" / f"task30_vision_pin_{args.tag}.json"
    out_path.write_text(json.dumps(report, indent=1, ensure_ascii=False,
                                   default=str))
    print("VERDICT:", report["verdict"], flush=True)
    print("wrote", out_path, flush=True)


if __name__ == "__main__":
    main()