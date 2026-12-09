"""Task 25k — pinned-system adoption: cross-check + paired perf re-measure.

25j verdict (job 29535):
  * Q1 faithfulness ANSWERED: capture and pin replay resolve IDENTICAL
    decisions (gemm_fp + pwfp equal, 6/6 iterations) yet produce
    DIFFERENT bits (6/6) => the capture install's own autotune
    benchmarks perturbed its production numerics; the pin replay
    (zero benchmarks) is the CLEAN numerics of that selection;
  * Q2 adoption: pin-replay gate pass rate 1/6 (iter A4) — the adoption
    protocol is iterate {capture -> table -> pin replay} until the PIN
    passes the revised gate; table_iter4 is the golden candidate;
  * cross-process determinism CONFIRMED: fresh-process replay of the
    29534 golden table reproduced its pin hashes bit-for-bit (B0=True);
    per-table determinism: one table -> 3 bit-identical replays (B).

This job (fresh process, TORCHINDUCTOR_FX_GRAPH_CACHE=0):
  V  validation: load results/autotune_pin_denoise_t25jA4.json, two
     pin installs; require (a) bit hashes == 25j A4_pinreplay hashes,
     (b) revised gate pass, (c) zero pin misses / freezes / rebmks.
     This re-validates the golden table AND cross-process
     reproducibility of the A4 selection in one step.
  P  paired perf (rotated rounds): base = best system (denoise.mode=
     reduce-overhead, no wrapper) vs pin = MA plan + AutotunePin(A4,
     pin mode). Per arm: install_s (compile wall), CUDA-event timing
     (iters/warmup), then 6-obs numerics (gate + pin hash check).
     Pre-registered rule:
       ADOPTED = median round diff (pin - base) p50A <= -0.3ms
                 AND every pin arm bit-matches REF_A4_PIN_HASHES
                 AND passes the revised gate;
       PERF-NEG = pin slower/equal; BLOCKED = perf win but a pin arm
                 fails hashes/gate.
     (Task 25b native-MA win was median -0.879ms; pinned pointwise
     may shift it — this is the acceptance measurement.)

Results -> results/task25k_pin_adopt_{tag}.json.
"""
from __future__ import annotations

import argparse, gc, itertools, json, os, statistics, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

ROOT = Path(__file__).resolve().parents[1]
OBS_NAMES = ("A", "B", "C", "D", "E", "F")
TABLE_SRC = ROOT / "results" / "autotune_pin_denoise_t25jA4.json"
ENVELOPE_SRC = ROOT / "results" / "task25c_pin_probe_t25c.json"
# 25j A4_pinreplay bit hashes (the gate-passing pin replay of this table):
REF_A4_PIN_HASHES = {"A": "2da344061a2ff1b1", "B": "32bb98352f9dfe4a",
                     "C": "e1df933d3c941244", "D": "ce74fc9813e08b8f",
                     "E": "ed5e8b0b283026a4", "F": "e17efca27f583c1c"}
PERF_WIN_MS = -0.3  # Task 25b pre-registered win threshold (median diff)


def _plan(denoise_mode: str) -> dict:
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="t25k")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=5)
    args = ap.parse_args()

    global torch
    import torch
    assert torch.cuda.is_available(), "GPU node required"
    assert os.environ.get("TORCHINDUCTOR_FX_GRAPH_CACHE") == "0"
    print(f"hostname: {os.uname().nodename}", flush=True)
    print("torch", torch.__version__, flush=True)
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
                ["phases"]["A0_base"]["obs_max_abs"])

    policy = load_policy()
    obs = {}
    for nm in OBS_NAMES:
        g = torch.Generator().manual_seed(OBS_SEEDS[nm])
        obs[nm] = build_batch(policy, "cuda", g, B=1)
    ref = {}
    with torch.inference_mode():
        for nm in sorted(obs):
            b, n = obs[nm]
            ref[nm] = policy.predict_action_chunk(b, noise=n).cpu().clone()

    out = {"protocol": {"phase": "task25k_pin_adopt",
                        "table": str(TABLE_SRC),
                        "gate": "task25c.gate_check (revised)",
                        "win_rule": f"median (pin-base) p50A <= "
                                    f"{PERF_WIN_MS}ms AND all pin arms "
                                    "bit-match REF_A4_PIN_HASHES + gate",
                        "ref_a4_pin_hashes": REF_A4_PIN_HASHES,
                        "fx_graph_cache": "0 (forced)"},
           "phase_V": [], "phase_P": [], "arm_rec": {}}
    res_path = ROOT / "results" / f"task25k_pin_adopt_{args.tag}.json"

    def persist():
        res_path.write_text(json.dumps(out, indent=1))

    import torch._functorch.aot_autograd as aot_mod
    orig_counter = aot_mod.AOT_COUNTER
    plans = {m: CompilePlan.from_dict(_plan(m))
             for m in ("reduce-overhead", "max-autotune")}
    for p in plans.values():
        assert not p.validate()

    def numerics_check():
        bits, om, finite = {}, {}, True
        for nm in OBS_NAMES:
            b, n = obs[nm]
            o = policy.predict_action_chunk(b, noise=n).cpu()
            bits[nm] = _bit_hash(o)
            finite = finite and bool(torch.isfinite(o).all())
            om[nm] = round((o - ref[nm]).abs().max().item(), 6)
        return bits, om, finite

    def one_arm(label, mode, wrapper):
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
                p50, ts = _time_predict(policy, obs["A"][0], obs["A"][1],
                                        args.iters, args.warmup)
                rec["p50A"] = p50
                rec["p95A"] = round(sorted(ts)[int(len(ts) * 0.95) - 1], 3)
                bits, om, finite = numerics_check()
                rec["obs_bit_hashes"] = bits
                rec["obs_max_abs"] = om
                rec["finite"] = finite
                rec["gate_pass"], rec["gate_reason"] = t25c.gate_check(
                    {"obs_max_abs": om, "finite": finite}, ENVELOPE)
                rec["hashes_match_a4"] = bits == REF_A4_PIN_HASHES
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
            rec["gemm_fp"] = t25c._fingerprint(wrapper.effective_winners())
        torch.cuda.synchronize()
        time.sleep(2)
        return rec

    t_start = time.perf_counter()
    try:
        # ---- phase V: golden-table validation (2 installs) ---------------
        for i in (1, 2):
            pin = AutotunePin(AutotunePin.load(TABLE_SRC, strict_meta=False),
                              mode="pin")
            r = one_arm(f"V_pin{i}", "max-autotune", pin)
            out["phase_V"].append(r)
            persist()
            ps = r.get("pin_stats", {})
            print(f"[V{i}] gate={r.get('gate_pass')} "
                  f"({r.get('gate_reason', '')[:40]}) "
                  f"hashes_match={r.get('hashes_match_a4')} "
                  f"install_s={r.get('install_s')} p50A={r.get('p50A')} "
                  f"pw={ps.get('pw_hits')}/{ps.get('pw_lookups')} "
                  f"gemm={ps.get('hits')}/{ps.get('lookups')} "
                  f"misses={ps.get('misses')} freeze={ps.get('pw_freeze')} "
                  f"rebmk={ps.get('rebmk')} err={r.get('error')}",
                  flush=True)
        v_ok = (len(out["phase_V"]) == 2
                and all(r.get("gate_pass") and r.get("hashes_match_a4")
                        and not r.get("error")
                        and r["pin_stats"].get("misses", 1) == 0
                        and r["pin_stats"].get("pw_freeze", 1) == 0
                        and r["pin_stats"].get("rebmk", 1) == 0
                        for r in out["phase_V"])
                and out["phase_V"][0].get("obs_bit_hashes")
                == out["phase_V"][1].get("obs_bit_hashes"))
        out["phase_V_ok"] = v_ok
        persist()

        # ---- phase P: paired perf, rotated rounds -------------------------
        order0 = ["base", "pin"]
        for rnd in range(1, args.rounds + 1):
            order = order0 if rnd % 2 else order0[::-1]
            rrec = {"round": rnd, "order": order, "arms": {}}
            for aname in order:
                if aname == "base":
                    r = one_arm(f"P{rnd}_base", "reduce-overhead", None)
                else:
                    pin = AutotunePin(
                        AutotunePin.load(TABLE_SRC, strict_meta=False),
                        mode="pin")
                    r = one_arm(f"P{rnd}_pin", "max-autotune", pin)
                rrec["arms"][aname] = r
                out["arm_rec"][r["label"]] = True
                persist()
                print(f"[{r['label']}] p50={r.get('p50A')} p95={r.get('p95A')} "
                      f"install_s={r.get('install_s')} "
                      f"gate={r.get('gate_pass')} "
                      f"hash_a4={r.get('hashes_match_a4')} "
                      f"obsA={r.get('obs_max_abs', {}).get('A')} "
                      f"err={r.get('error')}", flush=True)
            a = rrec["arms"].get("base", {}).get("p50A")
            b = rrec["arms"].get("pin", {}).get("p50A")
            rrec["diff_ms"] = round(b - a, 3) if (a and b) else None
            out["phase_P"].append(rrec)
            persist()
            print(f"[P{rnd}] base={a} pin={b} diff={rrec['diff_ms']}",
                  flush=True)

        # ---- verdict -------------------------------------------------------
        diffs = [r["diff_ms"] for r in out["phase_P"]
                 if r.get("diff_ms") is not None]
        pin_arms = [r for rnd in out["phase_P"] for r in
                    [rnd["arms"].get("pin")] if r]
        all_pin_ok = all(r.get("hashes_match_a4") and r.get("gate_pass")
                         and not r.get("error") for r in pin_arms)
        med = statistics.median(diffs) if diffs else None
        verdict = {
            "phase_V_ok": v_ok,
            "n_rounds": len(diffs),
            "median_diff_ms": med,
            "all_pin_arms_bitmatch_and_gate": all_pin_ok,
        }
        if not v_ok:
            verdict["ADOPTED"] = False
            verdict["reason"] = "phase V validation failed"
        elif med is None:
            verdict["ADOPTED"] = False
            verdict["reason"] = "no paired rounds completed"
        elif not all_pin_ok:
            verdict["ADOPTED"] = False
            verdict["reason"] = ("BLOCKED: perf win but pin arm failed "
                                 "hashes/gate" if med <= PERF_WIN_MS
                                 else "BLOCKED")
        elif med <= PERF_WIN_MS:
            verdict["ADOPTED"] = True
            verdict["reason"] = "median perf win + full determinism + gate"
        else:
            verdict["ADOPTED"] = False
            verdict["reason"] = f"PERF-NEG: median diff {med}ms"
        out["verdict"] = verdict
        persist()
        print("VERDICT:", json.dumps(verdict), flush=True)
    finally:
        aot_mod.AOT_COUNTER = orig_counter
    out["wall_s"] = round(time.perf_counter() - t_start, 1)
    persist()
    return 0


if __name__ == "__main__":
    sys.exit(main())