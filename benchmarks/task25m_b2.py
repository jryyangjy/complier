"""Task 25m — the deterministic-pinning protocol replayed on the B=2 workload.

User directive: validate numerics stability across independent inputs,
multiple seeds AND different workloads. Tasks 25i-25l validated the
protocol at B=1 (in-process + cross-process determinism, gate on pin
replay, -0.91ms paired win, production plan path). The B=2 workload
changes every GEMM shape (denoise token stream M=50 -> M=100, vision
batching B=1 -> B=2), so the A4 table CANNOT serve B=2 — new shapes
would miss and re-benchmark (non-deterministic freeze). The protocol
must be replayed: capture a B=2 table, pin it, validate.

Phases:
  A0  base system (reduce-overhead, no wrapper) at B=2: derive the
      per-obs envelope from THIS install's max_abs (the revised gate
      is parity-with-base; there is no committed B=2 envelope yet) and
      record its bit hashes (base determinism reference).
  C   adoption loop, <=6 attempts: native capture (empty table, MA
      plan) -> build_table (saved to artifacts/task25m/) -> pin replay.
      The gate is checked on the PIN REPLAY (25j: the capture install's
      own benchmarks perturb its numerics; the pin replay is the clean
      numerics of that selection, and the capture gate is not
      predictive). Adopt the FIRST table whose pin replay passes.
  D   the adopted table gets 2 more pin replays: require bit-identity
      with the adopting replay + zero misses/freezes/rebmks + gate.

Verdict: B2_PINNED_DETERMINISTIC = adopted ∧ D bit-identical ∧ zero
misses ∧ gates. Gate = task25c.gate_check with the A0-derived envelope
(revised semantics, NOT relaxed).

Results -> results/task25m_b2_{tag}.json. Env: TORCHINDUCTOR_FX_GRAPH_CACHE=0.
"""
from __future__ import annotations

import argparse, gc, itertools, json, os, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

ROOT = Path(__file__).resolve().parents[1]
OBS_NAMES = ("A", "B", "C", "D", "E", "F")
BATCH = 2
MAX_ATTEMPTS = 6
ENVELOPE_SRC = ROOT / "results" / "task25c_pin_probe_t25c.json"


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="t25m")
    ap.add_argument("--attempts", type=int, default=MAX_ATTEMPTS)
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
    B1_ENVELOPE = (json.loads(ENVELOPE_SRC.read_text())
                   ["phases"]["A0_base"]["obs_max_abs"])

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

    out = {"protocol": {"phase": "task25m_b2", "batch": BATCH,
                        "gate": "task25c.gate_check (revised) with the "
                                "A0-derived B=2 envelope",
                        "seeds": dict(OBS_SEEDS),
                        "b1_envelope_reference": B1_ENVELOPE,
                        "fx_graph_cache": "0 (forced)"},
           "phases": {}}
    res_path = ROOT / "results" / f"task25m_b2_{args.tag}.json"

    def persist():
        res_path.write_text(json.dumps(out, indent=1))

    import torch._functorch.aot_autograd as aot_mod
    orig_counter = aot_mod.AOT_COUNTER
    plans = {m: CompilePlan.from_dict(_plan_dict(m))
             for m in ("reduce-overhead", "max-autotune")}
    for p in plans.values():
        assert not p.validate()

    def one_install(label, mode, wrapper):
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
                    rec, out["phases"].get("A0_base", {}).get("envelope"))
                if out["phases"].get("A0_base", {}).get("envelope") is None:
                    rec["gate_pass"] = None  # A0 not yet recorded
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
    tpath = Path(os.environ.get(
        "FLOWSPEC_ARTIFACTS",
        "/cluster/data/users/yjy/FlowSpec/artifacts")) / "task25m"
    tpath.mkdir(parents=True, exist_ok=True)
    try:
        # ---- A0: base system at B=2 -> envelope --------------------------
        r0 = one_install("A0_base_b2", "reduce-overhead", None)
        out["phases"]["A0_base"] = {
            "install": r0,
            "envelope": r0.get("obs_max_abs")}
        persist()
        print(f"[A0] obsA={r0.get('obs_max_abs', {}).get('A')} "
              f"hashes={r0.get('obs_bit_hashes')} err={r0.get('error')}",
              flush=True)
        if r0.get("error"):
            out["verdict"] = {"B2_PINNED_DETERMINISTIC": False,
                              "reason": "A0 base install failed"}
            persist()
            return 1

        # ---- C: adoption loop (capture -> table -> pin replay) -----------
        adopted = None
        attempts = []
        for it in range(1, args.attempts + 1):
            cap = AutotunePin(mode="capture", record=True)
            rc = one_install(f"C{it}_capture", "max-autotune", cap)
            attempts.append(rc)
            out["phases"].setdefault("C_attempts", []).append(rc)
            persist()
            if rc.get("error"):
                print(f"[C{it}] capture ERROR {rc['error']}", flush=True)
                break
            table = cap.build_table(extra_meta={"workload": f"B={BATCH}",
                                                "iter": it})
            AutotunePin.save(table, tpath / f"table_iter{it}.json")
            pin = AutotunePin(AutotunePin.load(
                tpath / f"table_iter{it}.json", strict_meta=False),
                mode="pin")
            rp = one_install(f"C{it}_pinreplay", "max-autotune", pin)
            attempts.append(rp)
            out["phases"]["C_attempts"].append(rp)
            persist()
            ps = rp.get("pin_stats", {})
            print(f"[C{it}] cap gate={rc.get('gate_pass')} "
                  f"({str(rc.get('gate_reason'))[:40]}) "
                  f"pin gate={rp.get('gate_pass')} "
                  f"({str(rp.get('gate_reason'))[:40]}) "
                  f"pwfp_eq={rc.get('pwfp') == rp.get('pwfp')} "
                  f"gemmfp_eq={rc.get('gemm_fp') == rp.get('gemm_fp')} "
                  f"pin pw={ps.get('pw_hits')}/{ps.get('pw_lookups')} "
                  f"gemm={ps.get('hits')}/{ps.get('lookups')} "
                  f"misses={ps.get('misses')}", flush=True)
            if rp.get("gate_pass") and not rp.get("error") \
                    and ps.get("misses", 1) == 0 \
                    and ps.get("pw_freeze", 1) == 0:
                adopted = it
                out["phases"]["adopted_iter"] = it
                persist()
                break
        if adopted is None:
            out["verdict"] = {
                "B2_PINNED_DETERMINISTIC": False,
                "reason": f"no gate-passing pin replay in {args.attempts} "
                          "attempts"}
            persist()
            print("VERDICT: not adopted", flush=True)
            out["wall_s"] = round(time.perf_counter() - t_start, 1)
            persist()
            return 0

        # ---- D: determinism of the adopted table --------------------------
        table = AutotunePin.load(tpath / f"table_iter{adopted}.json",
                                 strict_meta=False)
        adopting = [r for r in out["phases"]["C_attempts"]
                    if r["label"] == f"C{adopted}_pinreplay"][0]
        reps = []
        for i in (1, 2):
            pin = AutotunePin(table, mode="pin")
            r = one_install(f"D_pinrep{i}", "max-autotune", pin)
            reps.append(r)
            out["phases"]["D_reps"] = reps
            persist()
            print(f"[D{i}] gate={r.get('gate_pass')} "
                  f"hash_eq_adopting={r.get('obs_bit_hashes') == adopting.get('obs_bit_hashes')} "
                  f"err={r.get('error')}", flush=True)
        h_ok = all(r.get("obs_bit_hashes") == adopting.get("obs_bit_hashes")
                   for r in reps)
        m_ok = all(r.get("pin_stats", {}).get("misses", 1) == 0
                   and r.get("pin_stats", {}).get("pw_freeze", 1) == 0
                   and r.get("pin_stats", {}).get("rebmk", 1) == 0
                   for r in reps)
        g_ok = all(r.get("gate_pass") for r in reps)
        out["verdict"] = {
            "B2_PINNED_DETERMINISTIC": bool(h_ok and m_ok and g_ok),
            "adopted_iter": adopted,
            "D_bit_identical": h_ok, "D_zero_misses": m_ok,
            "D_gates": g_ok}
        persist()
        print("VERDICT:", json.dumps(out["verdict"]), flush=True)
    finally:
        aot_mod.AOT_COUNTER = orig_counter
    out["wall_s"] = round(time.perf_counter() - t_start, 1)
    persist()
    return 0


if __name__ == "__main__":
    sys.exit(main())