"""Task 25j — pin-replay faithfulness + the adoption protocol question.

Job 29534 (task25i) results:
  * pin_i2 == pin_i3 BIT-IDENTICAL on all 6 obs (pw 51/51 hits, GEMM
    400/400 hits, zero freezes/rebmks) => the FULLY pinned system is
    in-process deterministic;
  * BUT the golden capture install's outputs differ from the pin replay
    (5/6 obs; pwfp IDENTICAL c47e87a2 => pointwise replay faithful, the
    gap is on the GEMM side or a non-selection factor), and the pin
    replay's own gate value FAILS (obs-A 0.0320 vs 0.03) while the
    capture install passed (0.0273).

Two questions:
  Q1 (faithfulness): does the pin replay resolve the SAME decisions the
     capture install made? Instrument check_autotune_cache (hit/miss
     states) + compare the capture table vs the pin-resolved decisions.
     If decisions are identical yet outputs differ, the capture install's
     numerics were perturbed by its OWN autotune benchmarks running
     inside the first production call (benchmark-harness side effects —
     initcheck 29531 proved the harness reads/writes real buffers), and
     the pin replay (zero benchmarks) is the CLEAN numerics of that
     selection.
  Q2 (adoption): the deliverable is the PINNED system, so the gate must
     be checked on the pin replay, not the capture install. Iterate
     {native capture -> table -> pin replay} and measure the pin-replay
     gate pass rate + per-table determinism (one table -> two pin
     replays bit-identical?).

Phases:
  A  6x {capture install (empty base table, native) -> build table ->
     pin replay install}; per iteration record: capture gate/hash, pin
     gate/hash, capture==pin hash?, pwfp equality, cache-state counts.
  B  determinism per table: the LAST iteration's table gets two more
     pin replays; require bit-identity with each other (and report
     vs the iteration-A replay — cross-state reproducibility within
     the process).

Verdict inputs: pin-replay gate pass rate, per-table bit-identity,
capture-vs-pin decision equality. Results ->
results/task25j_probe_{tag}.json. Env: TORCHINDUCTOR_FX_GRAPH_CACHE=0.
"""
from __future__ import annotations

import argparse, collections, copy, gc, itertools, json, os, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

ROOT = Path(__file__).resolve().parents[1]
OBS_NAMES = ("A", "B", "C", "D", "E", "F")
MAX_ABS_GATE = 0.03
BASE_ENVELOPE_SRC = ROOT / "results" / "task25c_pin_probe_t25c.json"
# 29534 pin_i2/pin_i3 hashes (cross-process comparison, offline step):
REF_PIN_HASHES = {"A": "98c14b824fa175ba", "B": "f58cd769cfeb911f",
                  "C": "ed777b2e280b6d2b", "D": "16f29fdd1597ce40",
                  "E": "7085b868d80e76f0", "F": "cacb018306c986c5"}


def _plan_dict() -> dict:
    return {"graph_passes": ["per_request_licm", "fuse_shared_input_linears"],
            "prefill": {"compile": True, "mode": "reduce-overhead",
                        "scope": "prefill", "vision": "cg_consolidated",
                        "kv_clone": False},
            "denoise": {"compile": True, "mode": "max-autotune",
                        "cudagraph": True, "granularity": 1,
                        "cudagraph_scope": "per-unit"},
            "cache": "static_cache", "kernel_tier": "default",
            "source": "rules", "mark_step_begin": True,
            "fp32_precision": "high",
            "vision_batch_cameras": True,
            "attention_qk_dtype": "bf16"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="t25j")
    ap.add_argument("--iters", type=int, default=6)
    args = ap.parse_args()

    global torch
    import torch
    assert torch.cuda.is_available(), "GPU node required"
    assert os.environ.get("TORCHINDUCTOR_FX_GRAPH_CACHE") == "0"
    print(f"hostname: {os.uname().nodename}", flush=True)
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)

    from p2_multilevel import load_policy
    from run_smolvla import build_batch
    from ai_compiler.autotune_pin import AutotunePin
    from ai_compiler.compiler import execute_plan
    from ai_compiler.plan import CompilePlan
    import task25c_pin_probe as t25c
    t25c.torch = torch
    _bit_hash, OBS_SEEDS = t25c._bit_hash, t25c.OBS_SEEDS
    ENVELOPE = (json.loads(BASE_ENVELOPE_SRC.read_text())
                ["phases"]["A0_base"]["obs_max_abs"])

    # ---- instrumentation: autotune-cache states (Q1) --------------------
    import torch._inductor.runtime.triton_heuristics as th
    CACHE_STATES = collections.Counter()
    _orig_check = th.check_autotune_cache

    def _check(*a, **k):
        configs, cache, info = _orig_check(*a, **k)
        CACHE_STATES[str(info.get("autotune_cache_state"))] += 1
        return configs, cache, info

    th.check_autotune_cache = _check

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

    out = {"protocol": {"phase": "task25j_probe", "iters": args.iters,
                        "gate": "task25c.gate_check (revised)",
                        "seeds": dict(OBS_SEEDS),
                        "fx_graph_cache": "0 (forced)"},
           "iterations": [], "phase_B": {}}
    res_path = ROOT / "results" / f"task25j_probe_{args.tag}.json"

    def persist():
        res_path.write_text(json.dumps(out, indent=1))

    import torch._functorch.aot_autograd as aot_mod
    orig_counter = aot_mod.AOT_COUNTER
    plan = CompilePlan.from_dict(_plan_dict())
    assert not plan.validate()

    def one_install(label, wrapper):
        aot_mod.AOT_COUNTER = itertools.count(0)
        CACHE_STATES.clear()
        wrapper.install()
        rec = {"label": label, "mode": wrapper.mode}
        t0 = time.perf_counter()
        try:
            with torch.inference_mode():
                _s, report, cleanup = execute_plan(
                    policy, obs["A"][0], obs["A"][1], plan)
                try:
                    rec["install_s"] = round(time.perf_counter() - t0, 1)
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
                finally:
                    cleanup(); gc.collect(); torch.cuda.empty_cache()
        except Exception as e:
            import traceback; traceback.print_exc()
            rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
        finally:
            wrapper.uninstall()
        rec["pin_stats"] = dict(wrapper.stats)
        rec["cache_states"] = dict(CACHE_STATES)
        rec["pwfp"] = t25c._fingerprint(wrapper.pw_winners())
        rec["gemm_fp"] = t25c._fingerprint(wrapper.effective_winners())
        torch.cuda.synchronize()
        time.sleep(2)
        return rec

    t_start = time.perf_counter()
    try:
        # ---- phase A: iterate capture -> table -> pin replay -----------
        for it in range(1, args.iters + 1):
            cap = AutotunePin(mode="capture", record=True)
            rc = one_install(f"A{it}_capture", cap)
            out["iterations"].append(rc)
            persist()
            if rc.get("error"):
                print(f"[A{it}] capture ERROR {rc['error']}", flush=True)
                break
            table = cap.build_table(extra_meta={"iter": it})
            tpath = Path(os.environ.get(
                "FLOWSPEC_ARTIFACTS",
                "/cluster/data/users/yjy/FlowSpec/artifacts")) / "task25j"
            tpath.mkdir(parents=True, exist_ok=True)
            AutotunePin.save(table, tpath / f"table_iter{it}.json")
            pin = AutotunePin(table, mode="pin")
            rp = one_install(f"A{it}_pinreplay", pin)
            out["iterations"].append(rp)
            persist()
            same = (not rc.get("error") and not rp.get("error")
                    and rc.get("obs_bit_hashes") == rp.get("obs_bit_hashes"))
            pw_same = rc.get("pwfp") == rp.get("pwfp")
            print(f"[A{it}] cap gate={rc.get('gate_pass')} "
                  f"({rc.get('gate_reason', '')[:40]}) "
                  f"pin gate={rp.get('gate_pass')} "
                  f"({rp.get('gate_reason', '')[:40]}) "
                  f"hash_eq={same} pwfp_eq={pw_same} "
                  f"gemmfp_eq={rc.get('gemm_fp') == rp.get('gemm_fp')} "
                  f"pin pw={rp.get('pin_stats', {}).get('pw_hits')}/"
                  f"{rp.get('pin_stats', {}).get('pw_lookups')} "
                  f"gemm={rp.get('pin_stats', {}).get('hits')}/"
                  f"{rp.get('pin_stats', {}).get('lookups')} "
                  f"cache_states(cap)={rc.get('cache_states')} "
                  f"cache_states(pin)={rp.get('cache_states')}", flush=True)

        # ---- phase B0: cross-process reproducibility of the 29534
        # golden table (results/autotune_pin_denoise_t25i.json) in this
        # FRESH process — the real cross-process determinism test ----
        t25i_table_path = ROOT / "results" / "autotune_pin_denoise_t25i.json"
        if t25i_table_path.exists():
            table = AutotunePin.load(t25i_table_path, strict_meta=False)
            pin = AutotunePin(table, mode="pin")
            r = one_install("B0_xproc_29534_table", pin)
            out["phase_B"] = {"xproc_29534": r,
                              "xproc_matches_29534_pin":
                                  r.get("obs_bit_hashes") == REF_PIN_HASHES}
            persist()
            print(f"[B0] xproc vs 29534 pin hashes: "
                  f"{out['phase_B']['xproc_matches_29534_pin']} "
                  f"gate={r.get('gate_pass')} ({r.get('gate_reason', '')[:40]})"
                  f" obsA={r.get('obs_max_abs', {}).get('A')}", flush=True)

        # ---- phase B: per-table determinism (last table, 2 replays) ----
        if out["iterations"]:
            last_cap = out["iterations"][-2]
            last_pin = out["iterations"][-1]
            if not last_cap.get("error") and not last_pin.get("error"):
                tpath = Path(os.environ.get(
                    "FLOWSPEC_ARTIFACTS",
                    "/cluster/data/users/yjy/FlowSpec/artifacts")) / "task25j"
                table = AutotunePin.load(tpath / f"table_iter{args.iters}.json",
                                         strict_meta=False)
                reps = []
                for i in (1, 2):
                    pin = AutotunePin(table, mode="pin")
                    r = one_install(f"B_pinrep{i}", pin)
                    reps.append(r)
                    out["phase_B"]["installs"] = reps
                    persist()
                h0 = last_pin.get("obs_bit_hashes")
                h1 = reps[0].get("obs_bit_hashes")
                h2 = reps[1].get("obs_bit_hashes")
                out["phase_B"] = {
                    "installs": reps,
                    "A_replay_vs_B1": h0 == h1,
                    "B1_vs_B2": h1 == h2,
                    "B_vs_29534_pin": h1 == REF_PIN_HASHES}
                persist()
                print(f"[B] A_replay==B1: {h0 == h1} B1==B2: {h1 == h2} "
                      f"B1==29534_pin: {h1 == REF_PIN_HASHES}", flush=True)

        # ---- summary ----------------------------------------------------
        caps = [r for r in out["iterations"] if r["label"].endswith("capture")
                and not r.get("error")]
        pins = [r for r in out["iterations"] if r["label"].endswith("pinreplay")
                and not r.get("error")]
        out["summary"] = {
            "n_iters": min(len(caps), len(pins)),
            "capture_gate_pass": [r["gate_pass"] for r in caps],
            "pinreplay_gate_pass": [r["gate_pass"] for r in pins],
            "capture_eq_pinreplay": [
                caps[i].get("obs_bit_hashes") == pins[i].get("obs_bit_hashes")
                for i in range(min(len(caps), len(pins)))],
            "pinreplay_obsA": [r.get("obs_max_abs", {}).get("A")
                               for r in pins],
        }
        persist()
        print("SUMMARY:", json.dumps(out["summary"]), flush=True)
    finally:
        th.check_autotune_cache = _orig_check
        aot_mod.AOT_COUNTER = orig_counter
    out["wall_s"] = round(time.perf_counter() - t_start, 1)
    persist()
    return 0


if __name__ == "__main__":
    sys.exit(main())