"""Task 25p — fidelity-aware hybrid pin tables at B=2: capture + adopt.

25n/25o: the B=2 MA obs-A bias comes from the triton GEMM templates,
spread over 4 slots (S01/S06/S07/S08, single-slot deltas +0.0019 to
+0.0037); S09-S12 templates are harmless (deltas <= 0). Forcing ALL
slots to cuBLAS passes the gate (0.0266) but forfeits the template
perf win.

Hybrid policy: force cuBLAS on the 4 biasing slots, keep the fast
templates elsewhere. Because switching a slot's family changes the
pointwise FUSION kernel set (25n: 29 unseen pw kernels), the pw side
must be re-captured under the hybrid GEMM selection — protocol:
capture with the TRANSFORMED table as base (GEMM served by hybrid
timings, pw recorded natively) -> build_table -> pin replay.

Tables (both derived from the 25m C5 capture by timing penalty):
  H1 = force {S01,S06,S07,S08} (25o delta >= 0.0015), keep templates
       on S09-S12 — the perf-preserving candidate;
  H2 = force ALL triton slots (25n cublas_gemm selection) — the
       known-gate-passing fallback (no template win).

Phases per table (H1 first; H2 only if H1's pin fails):
  capture -> table (artifacts/task25p/) -> pin replay -> gate.
Then on the FIRST gate-passing table:
  D  2 more pin replays: bit-identity + zero misses/freezes/rebmks;
  P  paired rotated perf vs base (reduce-overhead, B=2, no wrapper),
     5 rounds, CUDA-event p50.
Verdict:
  HYBRID_ADOPTED = gate + D bit-identical + zero misses;
  report median (hybrid - base) p50A (no pre-registered win threshold
  here — the question is the DETERMINISTIC-system cost/benefit at
  B=2, unlike 25k where the win was pre-registered).

Results -> results/task25p_hybrid_{tag}.json. Env:
TORCHINDUCTOR_FX_GRAPH_CACHE=0.
"""
from __future__ import annotations

import argparse, copy, gc, itertools, json, os, statistics, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

ROOT = Path(__file__).resolve().parents[1]
OBS_NAMES = ("A", "B", "C", "D", "E", "F")
BATCH = 2
TABLE_SRC = Path("/cluster/data/users/yjy/FlowSpec/artifacts/task25m/"
                 "table_iter5.json")
ENVELOPE_SRC = ROOT / "results" / "task25m_b2_t25m.json"
PERSLOT_SRC = ROOT / "results" / "task25o_perslot_t25o.json"
H1_DELTA_MIN = 0.0015  # 25o ranking cutoff


def _plan_dict(denoise_mode="max-autotune") -> dict:
    return {"graph_passes": ["per_request_licm", "fuse_shared_input_linears"],
            "prefill": {"compile": True, "mode": "reduce-overhead",
                        "scope": "prefill", "vision": "cg_consolidated",
                        "kv_clone": False},
            "denoise": {"compile": True, "mode": denoise_mode,
                        "cudagraph": True, "granularity": 1,
                        "cudagraph_scope": "per-unit"},
            "cache": "static_cache", "kernel_tier": "default",
            "source": "rules", "mark_step_begin": True,
            "fp32_precision": "high",
            "vision_batch_cameras": True,
            "attention_qk_dtype": "bf16"}


def _penalize(t: dict, op: str, ck: str, pred) -> None:
    slot = t["choices"][op][ck]["high"]
    mx = max(slot.values())
    for n in slot:
        if pred(n):
            slot[n] = mx * 10.0 + 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="t25p")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=5)
    args = ap.parse_args()

    global torch
    import torch
    assert torch.cuda.is_available(), "GPU node required"
    assert os.environ.get("TORCHINDUCTOR_FX_GRAPH_CACHE") == "0"
    print(f"hostname: {os.uname().nodename}", flush=True)
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)

    from p2_multilevel import load_policy
    from run_smolvla import build_batch
    from p6_graph_experiment import _time_predict
    from ai_compiler.autotune_pin import AutotunePin
    from ai_compiler.compiler import execute_plan
    from ai_compiler.plan import CompilePlan
    import task25c_pin_probe as t25c
    t25c.torch = torch
    _bit_hash, OBS_SEEDS = t25c._bit_hash, t25c.OBS_SEEDS
    ENVELOPE = (json.loads(ENVELOPE_SRC.read_text())
                ["phases"]["A0_base"]["envelope"])

    # hybrid slot sets from the committed 25o ranking. NOTE: 25o stored
    # cache_key truncated to 80 chars — match against the full keys by
    # prefix, never use the truncated key directly.
    base_table0 = json.loads(TABLE_SRC.read_text())
    ps = json.loads(PERSLOT_SRC.read_text())
    all_slots = [(op, ck) for op, ins in base_table0["choices"].items()
                 for ck in ins]
    h1_slots = []
    for a in ps["arms"]:
        if (a.get("delta_obsA") or 0) < H1_DELTA_MIN:
            continue
        match = [(op, ck) for op, ck in all_slots
                 if op == a["op"] and ck.startswith(a["cache_key"])]
        assert len(match) == 1, f"slot match ambiguity for {a}"
        h1_slots.append(match[0])
    print(f"H1 slots (delta>={H1_DELTA_MIN}): {len(h1_slots)}; "
          f"all slots: {len(all_slots)}", flush=True)

    def transform(slots):
        t = copy.deepcopy(base_table0)
        for op, ck in slots:
            _penalize(t, op, ck, lambda n: n.startswith("triton_"))
        return t

    tables = {"H1_top4": transform(h1_slots), "H2_all": transform(all_slots)}

    policy = load_policy()
    obs = {}
    for nm in OBS_NAMES:
        g = torch.Generator().manual_seed(OBS_SEEDS[nm])
        obs[nm] = build_batch(policy, "cuda", g, B=BATCH)
    ref = {}
    with torch.inference_mode():
        for nm in sorted(obs):
            b, n = obs[nm]
            ref[nm] = policy.predict_action_chunk(b, noise=n).cpu().clone()

    out = {"protocol": {"phase": "task25p_hybrid", "batch": BATCH,
                        "table_src": str(TABLE_SRC), "envelope": ENVELOPE,
                        "h1_slots": [ck[:48] for _op, ck in h1_slots],
                        "fx_graph_cache": "0 (forced)"},
           "phases": {}}
    res_path = ROOT / "results" / f"task25p_hybrid_{args.tag}.json"

    def persist():
        res_path.write_text(json.dumps(out, indent=1))

    import torch._functorch.aot_autograd as aot_mod
    orig_counter = aot_mod.AOT_COUNTER
    plans = {m: CompilePlan.from_dict(_plan_dict(m))
             for m in ("reduce-overhead", "max-autotune")}
    for p in plans.values():
        assert not p.validate()

    def one_install(label, mode, wrapper, time_it=False):
        aot_mod.AOT_COUNTER = itertools.count(0)
        if wrapper is not None:
            wrapper.install()
        rec = {"label": label, "mode": mode}
        t0 = time.perf_counter()
        try:
            with torch.inference_mode():
                _s, report, cleanup = execute_plan(
                    policy, obs["A"][0], obs["A"][1], plans[mode])
                rec["install_s"] = round(time.perf_counter() - t0, 1)
                if time_it:
                    p50, ts = _time_predict(policy, obs["A"][0],
                                            obs["A"][1], args.iters,
                                            args.warmup)
                    rec["p50A"] = p50
                    rec["p95A"] = round(
                        sorted(ts)[int(len(ts) * 0.95) - 1], 3)
                bits, om, finite = {}, {}, True
                for nm in OBS_NAMES:
                    b, n = obs[nm]
                    o = policy.predict_action_chunk(b, noise=n).cpu()
                    bits[nm] = _bit_hash(o)
                    finite = finite and bool(torch.isfinite(o).all())
                    om[nm] = round((o - ref[nm]).abs().max().item(), 6)
                rec["obs_bit_hashes"] = bits
                rec["obs_max_abs"] = om
                rec["finite"] = finite
                rec["gate_pass"], rec["gate_reason"] = t25c.gate_check(
                    rec, ENVELOPE)
        except Exception as e:
            import traceback; traceback.print_exc()
            rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
        finally:
            cleanup()
            if wrapper is not None:
                wrapper.uninstall()
            gc.collect(); torch.cuda.empty_cache()
        if wrapper is not None:
            rec["pin_stats"] = dict(wrapper.stats)
            rec["pwfp"] = t25c._fingerprint(wrapper.pw_winners())
        torch.cuda.synchronize()
        time.sleep(2)
        return rec

    t_start = time.perf_counter()
    tpath = Path(os.environ.get(
        "FLOWSPEC_ARTIFACTS",
        "/cluster/data/users/yjy/FlowSpec/artifacts")) / "task25p"
    tpath.mkdir(parents=True, exist_ok=True)
    try:
        adopted = None
        for tname, ttable in tables.items():
            out["phases"].setdefault(tname, {})
            ph = out["phases"][tname]
            cap = AutotunePin(ttable, mode="capture", record=True)
            rc = one_install(f"{tname}_capture", "max-autotune", cap)
            ph["capture"] = rc
            persist()
            print(f"[{tname}_capture] gate={rc.get('gate_pass')} "
                  f"({str(rc.get('gate_reason'))[:44]}) obsA="
                  f"{rc.get('obs_max_abs', {}).get('A')} "
                  f"pw={rc['pin_stats'].get('pw_lookups')} "
                  f"gemm={rc['pin_stats'].get('hits')}/"
                  f"{rc['pin_stats'].get('lookups')} "
                  f"passth={rc['pin_stats'].get('passthrough')} "
                  f"err={rc.get('error')}", flush=True)
            if rc.get("error"):
                break
            table = cap.build_table(extra_meta={"hybrid": tname,
                                                "from": str(TABLE_SRC)})
            AutotunePin.save(table, tpath / f"table_{tname}.json")
            ph["table_path"] = str(tpath / f"table_{tname}.json")
            pin = AutotunePin(AutotunePin.load(
                tpath / f"table_{tname}.json", strict_meta=False),
                mode="pin")
            rp = one_install(f"{tname}_pinreplay", "max-autotune", pin)
            ph["pinreplay"] = rp
            persist()
            ps_ = rp.get("pin_stats", {})
            print(f"[{tname}_pinreplay] gate={rp.get('gate_pass')} "
                  f"({str(rp.get('gate_reason'))[:44]}) obsA="
                  f"{rp.get('obs_max_abs', {}).get('A')} "
                  f"pw={ps_.get('pw_hits')}/{ps_.get('pw_lookups')} "
                  f"freeze={ps_.get('pw_freeze')} "
                  f"gemm={ps_.get('hits')}/{ps_.get('lookups')} "
                  f"misses={ps_.get('misses')}", flush=True)
            if rp.get("gate_pass") and not rp.get("error") \
                    and ps_.get("misses", 1) == 0 \
                    and ps_.get("pw_freeze", 1) == 0 \
                    and ps_.get("rebmk", 1) == 0:
                adopted = (tname, tpath / f"table_{tname}.json")
                out["phases"]["adopted"] = tname
                persist()
                break
        if adopted is None:
            out["verdict"] = {"HYBRID_ADOPTED": False,
                              "reason": "no gate-passing deterministic "
                                        "hybrid table"}
            persist()
            print("VERDICT:", json.dumps(out["verdict"]), flush=True)
            out["wall_s"] = round(time.perf_counter() - t_start, 1)
            persist()
            return 0

        # ---- D: determinism of the adopted hybrid table -------------------
        tname, tpath_f = adopted
        table = AutotunePin.load(tpath_f, strict_meta=False)
        adopting = out["phases"][tname]["pinreplay"]
        reps = []
        for i in (1, 2):
            pin = AutotunePin(table, mode="pin")
            r = one_install(f"D_pinrep{i}", "max-autotune", pin)
            reps.append(r)
            out["phases"]["D_reps"] = reps
            persist()
            # NOTE: single-line f-string on purpose — multi-line implicit
            # f-string concatenation with "[{i}]" in the first segment
            # trips a CPython 3.10/3.12 parser corner ("unmatched ']'").
            heq = r.get("obs_bit_hashes") == adopting.get("obs_bit_hashes")
            print(f"[D{i}] gate={r.get('gate_pass')} hash_eq={heq}", flush=True)
        h_ok = all(r.get("obs_bit_hashes") == adopting.get("obs_bit_hashes")
                   for r in reps)

        # ---- P: paired perf vs base ---------------------------------------
        pr = []
        for rnd in range(1, args.rounds + 1):
            order = (["base", "hybrid"] if rnd % 2
                     else ["hybrid", "base"])
            rrec = {"round": rnd, "order": order, "arms": {}}
            for aname in order:
                if aname == "base":
                    r = one_install(f"P{rnd}_base", "reduce-overhead",
                                    None, time_it=True)
                else:
                    pin = AutotunePin(table, mode="pin")
                    r = one_install(f"P{rnd}_hybrid", "max-autotune", pin,
                                    time_it=True)
                rrec["arms"][aname] = r
                persist()
                print(f"[P{rnd}_{aname}] p50={r.get('p50A')} "
                      f"gate={r.get('gate_pass')} "
                      f"err={r.get('error')}", flush=True)
            a = rrec["arms"]["base"].get("p50A")
            b = rrec["arms"]["hybrid"].get("p50A")
            rrec["diff_ms"] = round(b - a, 3) if (a and b) else None
            pr.append(rrec)
            out["phases"]["P_rounds"] = pr
            persist()
            print(f"[P{rnd}] base={a} hybrid={b} diff={rrec['diff_ms']}",
                  flush=True)
        diffs = [r["diff_ms"] for r in pr if r.get("diff_ms") is not None]
        med = statistics.median(diffs) if diffs else None
        out["verdict"] = {
            "HYBRID_ADOPTED": bool(h_ok),
            "table": tname, "D_bit_identical": h_ok,
            "median_diff_ms_vs_base": med,
            "note": "no pre-registered win threshold — cost/benefit "
                    "measurement of the deterministic hybrid at B=2"}
        persist()
        print("VERDICT:", json.dumps(out["verdict"]), flush=True)
    finally:
        aot_mod.AOT_COUNTER = orig_counter
    out["wall_s"] = round(time.perf_counter() - t_start, 1)
    persist()
    return 0


if __name__ == "__main__":
    sys.exit(main())