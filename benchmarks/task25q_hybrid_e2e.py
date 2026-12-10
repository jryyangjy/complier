"""Task 25q — B=2 hybrid golden table: cross-process replication + plan E2E.

25p (job 29542) ADOPTED the fidelity-aware hybrid pin at B=2
(median -3.752ms, 5/5, D bit-identical) but only IN-PROCESS. The B=1
story had both: 25k phase V (fresh-process replay) and 25l phase E
(production plan path). This job closes the same two gaps for B=2:

  S  strategy-scope surface (CPU): pin_table_info() lists the hybrid
     golden table with its workload/policy meta keys (the selection-
     policy axis formalized in task25q).
  X  cross-process replication (fresh process, manual wrapper — the
     25k-phase-V / 25j-B0 mirror): 2 pin installs of
     results/autotune_pin_denoise_t25pB2H1.json must bit-match
     REF_B2H1_PIN_HASHES (the 29542 H1 pin replay), pass the revised
     gate (B=2 envelope from 25m A0), zero misses/freezes/rebmks,
     and the two installs must hash-identical to each other.
  E  production plan axis (the 25l mirror): best-system plan dict +
     autotune_pin=results/autotune_pin_denoise_t25pB2H1.json through
     execute_plan (STRICT meta load — this also validates the 25q
     meta fix 'highest'->'high'; the 25p table was captured via a
     manual wrapper whose install-time snapshot predated the
     fp32_precision axis). Require: bit-match REF, gate pass,
     report.autotune_pin present, zero misses/freezes/rebmks.

Verdict: B2_HYBRID_XPROC_E2E = S_ok and X_ok and E_ok.
Results -> results/task25q_hybrid_e2e_{tag}.json.
Env: TORCHINDUCTOR_FX_GRAPH_CACHE=0.
"""
from __future__ import annotations

import argparse, gc, itertools, json, os, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

ROOT = Path(__file__).resolve().parents[1]
OBS_NAMES = ("A", "B", "C", "D", "E", "F")
BATCH = 2
TABLE = "results/autotune_pin_denoise_t25pB2H1.json"
ENVELOPE_SRC = ROOT / "results" / "task25m_b2_t25m.json"
# 29542 H1_top4 pin replay (results/task25p_hybrid_t25p.json)
REF_B2H1_PIN_HASHES = {"A": "4e39c86cbd815505", "B": "b99dbaed2f303580",
                       "C": "9d5fc5c972687cd6", "D": "720c51f953c54514",
                       "E": "3a86ed8a95878ed9", "F": "6ca46f4a3a8e0253"}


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


def phase_s() -> dict:
    from ai_compiler.ai_strategy import pin_table_info
    info = pin_table_info()
    out = {"tables": info}
    h1 = info.get(TABLE)
    out["h1_listed"] = h1 is not None
    out["h1_workload"] = (h1 or {}).get("workload")
    out["h1_policy"] = (h1 or {}).get("policy")
    out["a4_listed"] = "results/autotune_pin_denoise_t25jA4.json" in info
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="t25q")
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
    ENVELOPE = (json.loads(ENVELOPE_SRC.read_text())
                ["phases"]["A0_base"]["envelope"])

    out = {"protocol": {"phase": "task25q_hybrid_e2e", "table": TABLE,
                        "batch": BATCH,
                        "ref_b2h1_pin_hashes": REF_B2H1_PIN_HASHES,
                        "fx_graph_cache": "0 (forced)"}}
    res_path = ROOT / "results" / f"task25q_hybrid_e2e_{args.tag}.json"

    def persist():
        res_path.write_text(json.dumps(out, indent=1))

    out["phase_S"] = phase_s()
    print("[S]", json.dumps({k: v for k, v in out["phase_S"].items()
                             if k != "tables"}), flush=True)
    persist()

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

    import torch._functorch.aot_autograd as aot_mod
    orig_counter = aot_mod.AOT_COUNTER
    assert not CompilePlan.from_dict(_plan_dict()).validate()

    def numerics_and_gate(rec):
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
        rec["gate_pass"], rec["gate_reason"] = t25c.gate_check(rec, ENVELOPE)
        rec["hashes_match_ref"] = bits == REF_B2H1_PIN_HASHES

    def pin_stats_clean(stats):
        return (stats.get("misses", 1) == 0
                and stats.get("rebmk", 1) == 0
                and stats.get("hits") == stats.get("lookups")
                and stats.get("pw_freeze", 1) == 0
                and stats.get("pw_hits") == stats.get("pw_lookups"))

    # ---- X: cross-process replication via manual wrapper (25k-V mirror) --
    # Manual-wrapper flow: load strict_meta=False (the outer stack predates
    # the fp32_precision axis, same as 25k/25p) + execute_plan for the MA
    # compile. The STRICT load is validated in phase E (plan path).
    x_recs = []
    plan_no_pin = CompilePlan.from_dict(_plan_dict())
    for i in (1, 2):
        pin = AutotunePin(AutotunePin.load(ROOT / TABLE,
                                           strict_meta=False), mode="pin")
        rec = {"label": f"X{i}"}
        try:
            aot_mod.AOT_COUNTER = itertools.count(0)
            pin.install()
            with torch.inference_mode():
                _s, _rep, cleanup = execute_plan(
                    policy, obs["A"][0], obs["A"][1], plan_no_pin)
                # numerics BEFORE cleanup (25p/25l order): the compiled
                # system is what must reproduce the REF hashes
                numerics_and_gate(rec)
                cleanup()
        except Exception as e:
            import traceback; traceback.print_exc()
            rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
        finally:
            pin.uninstall()
            gc.collect(); torch.cuda.empty_cache()
        rec["pin_stats"] = dict(pin.stats)
        rec["clean"] = pin_stats_clean(pin.stats)
        x_recs.append(rec)
        out["phases"] = out.get("phases", {})
        out["phases"]["X_reps"] = x_recs
        persist()
        hm = rec.get("hashes_match_ref")
        print(f"[X{i}] gate={rec.get('gate_pass')} hash_ref={hm} "
              f"clean={rec['clean']} obsA={rec.get('obs_max_abs', {}).get('A')} "
              f"err={rec.get('error')}", flush=True)
        time.sleep(2)
    x_ok = (all(not r.get("error") for r in x_recs)
            and all(r.get("hashes_match_ref") for r in x_recs)
            and all(r.get("gate_pass") for r in x_recs)
            and all(r["clean"] for r in x_recs)
            and x_recs[0].get("obs_bit_hashes") == x_recs[1].get("obs_bit_hashes"))
    out["phases"]["X_ok"] = x_ok
    persist()

    # ---- E: production plan axis (25l mirror, B=2) ------------------------
    pd = _plan_dict()
    pd["autotune_pin"] = TABLE
    plan = CompilePlan.from_dict(pd)
    assert not plan.validate()
    rec = {"label": "E_plan"}
    t0 = time.perf_counter()
    try:
        aot_mod.AOT_COUNTER = itertools.count(0)
        with torch.inference_mode():
            _s, report, cleanup = execute_plan(
                policy, obs["A"][0], obs["A"][1], plan)
            rec["install_s"] = round(time.perf_counter() - t0, 1)
            numerics_and_gate(rec)
            pin_rep = report.get("autotune_pin")
            rec["report_present"] = bool(pin_rep)
            if pin_rep:
                fs = pin_rep.get("final_stats", {})
                rec["final_stats"] = {k: fs.get(k) for k in
                                      ("lookups", "hits", "misses", "rebmk",
                                       "pw_lookups", "pw_hits", "pw_freeze",
                                       "pw_native", "pad_hits")}
                rec["zero_misses"] = pin_stats_clean(fs)
            try:
                cleanup()
            finally:
                gc.collect(); torch.cuda.empty_cache()
    except Exception as e:
        import traceback; traceback.print_exc()
        rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
    finally:
        aot_mod.AOT_COUNTER = orig_counter
    out["phases"]["E"] = rec
    persist()
    print(f"[E] gate={rec.get('gate_pass')} hash_ref={rec.get('hashes_match_ref')} "
          f"zero_misses={rec.get('zero_misses')} install_s={rec.get('install_s')} "
          f"obsA={rec.get('obs_max_abs', {}).get('A')} err={rec.get('error')}",
          flush=True)

    s = out["phase_S"]
    verdict = {
        "S_ok": bool(s.get("h1_listed") and s.get("h1_workload") == "B=2"
                     and s.get("h1_policy") == "fidelity_hybrid_top4"
                     and s.get("a4_listed")),
        "X_ok": bool(x_ok),
        "E_ok": bool(not rec.get("error") and rec.get("hashes_match_ref")
                     and rec.get("gate_pass") and rec.get("zero_misses")),
    }
    verdict["B2_HYBRID_XPROC_E2E"] = bool(verdict["S_ok"]
                                          and verdict["X_ok"]
                                          and verdict["E_ok"])
    out["verdict"] = verdict
    persist()
    print("VERDICT:", json.dumps(verdict), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())