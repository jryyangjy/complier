"""Task 25l — autotune_pin plan-axis E2E acceptance + strategy-scope smoke.

Task 25k (job 29536) ADOPTED the pinned system via MANUAL wrapper installs.
The PRODUCTION path is different: CompilePlan.autotune_pin -> execute_plan
installs AutotunePin(table, mode="pin") before any region compile
(compiler.py, Task 25c code). This job validates that path end-to-end:

  S  strategy-scope smoke (CPU only):
     - parse_plan(arm="ai-region", raw sets autotune_pin + denoise.mode=
       max-autotune) -> legal plan with the field set;
     - parse_plan(arm="ai-region", raw sets autotune_pin but leaves
       denoise.mode=reduce-overhead) -> ValueError (plan.validate coupling);
     - parse_plan(arm="ai-graph", raw sets autotune_pin) -> ValueError
       (out of scope);
     - pin_table_info() lists results/autotune_pin_denoise_*.json with
       real meta (the context the AI reasons over).
  E  E2E acceptance (GPU): full best-system plan (task25k MA plan dict) +
     autotune_pin=results/autotune_pin_denoise_t25jA4.json through
     execute_plan; require: 6-obs bit hashes == REF_A4_PIN_HASHES (25j/
     25k pin replay), revised gate pass, report["autotune_pin"] present
     with zero misses/freezes/rebmks in final_stats.

Results -> results/task25l_plan_e2e_{tag}.json.
Env: TORCHINDUCTOR_FX_GRAPH_CACHE=0.
"""
from __future__ import annotations

import argparse, copy, gc, itertools, json, os, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

ROOT = Path(__file__).resolve().parents[1]
OBS_NAMES = ("A", "B", "C", "D", "E", "F")
TABLE = "results/autotune_pin_denoise_t25jA4.json"
ENVELOPE_SRC = ROOT / "results" / "task25c_pin_probe_t25c.json"
REF_A4_PIN_HASHES = {"A": "2da344061a2ff1b1", "B": "32bb98352f9dfe4a",
                     "C": "e1df933d3c941244", "D": "ce74fc9813e08b8f",
                     "E": "ed5e8b0b283026a4", "F": "e17efca27f583c1c"}
# task25z17: --table/--ref-hashes parameterize the acceptance run so an
# EXTENDED table (task25z16 B=1 output) can be gate-validated against its
# own FR2/FR3 reference hashes (defaults preserve the original A4 run).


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


def phase_s(table: str) -> dict:
    """CPU-only strategy-scope checks."""
    from ai_compiler.ai_strategy import parse_plan, pin_table_info
    from ai_compiler.plan import CompilePlan
    base = CompilePlan.from_dict(_plan_dict())
    out = {}
    # 1. legal: ai-region sets the table AND switches denoise to MA
    raw = {"autotune_pin": table,
           "denoise": {"mode": "max-autotune"}}
    p = parse_plan(raw, "ai-region", base)
    out["legal_plan_ok"] = (p.autotune_pin == table
                            and p.denoise.mode == "max-autotune"
                            and not p.validate())
    # 2. coupling: table WITHOUT MA mode must be rejected by validate().
    # Baseline here uses reduce-overhead denoise so the AI's table-only
    # override trips the plan.validate() coupling check.
    base_ro = CompilePlan.from_dict({**_plan_dict(),
                                     "denoise": {**_plan_dict()["denoise"],
                                                 "mode": "reduce-overhead"}})
    try:
        parse_plan({"autotune_pin": table}, "ai-region", base_ro)
        out["coupling_rejected"] = False
    except ValueError as e:
        out["coupling_rejected"] = "max-autotune" in str(e) or "mode" in str(e)
    # 3. scope: ai-graph may not touch autotune_pin
    try:
        parse_plan({"autotune_pin": table}, "ai-graph", base)
        out["scope_rejected"] = False
    except ValueError:
        out["scope_rejected"] = True
    # 4. context data: real tables enumerated
    info = pin_table_info()
    out["pin_tables"] = info
    out["table_listed"] = table in info
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="t25l")
    ap.add_argument("--table", default=TABLE)
    ap.add_argument("--ref-hashes", default=json.dumps(REF_A4_PIN_HASHES))
    args = ap.parse_args()
    table = args.table
    ref_hashes = json.loads(args.ref_hashes)

    global torch
    import torch
    assert torch.cuda.is_available(), "GPU node required"
    assert os.environ.get("TORCHINDUCTOR_FX_GRAPH_CACHE") == "0"
    print(f"hostname: {os.uname().nodename}", flush=True)
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)

    from p2_multilevel import load_policy
    from run_smolvla import build_batch
    from ai_compiler.compiler import execute_plan
    from ai_compiler.plan import CompilePlan
    import task25c_pin_probe as t25c
    t25c.torch = torch
    _bit_hash, OBS_SEEDS = t25c._bit_hash, t25c.OBS_SEEDS
    ENVELOPE = (json.loads(ENVELOPE_SRC.read_text())
                ["phases"]["A0_base"]["obs_max_abs"])

    out = {"protocol": {"phase": "task25l_plan_e2e", "table": table,
                        "ref_pin_hashes": ref_hashes,
                        "fx_graph_cache": "0 (forced)"}}
    res_path = ROOT / "results" / f"task25l_plan_e2e_{args.tag}.json"

    def persist():
        res_path.write_text(json.dumps(out, indent=1))

    out["phase_S"] = phase_s(table)
    print("[S]", json.dumps({k: v for k, v in out["phase_S"].items()
                             if k != "pin_tables"}), flush=True)
    persist()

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

    pd = _plan_dict()
    pd["autotune_pin"] = table
    plan = CompilePlan.from_dict(pd)
    assert not plan.validate()

    import torch._functorch.aot_autograd as aot_mod
    orig_counter = aot_mod.AOT_COUNTER
    rec = {}
    t0 = time.perf_counter()
    try:
        aot_mod.AOT_COUNTER = itertools.count(0)
        with torch.inference_mode():
            _s, report, cleanup = execute_plan(
                policy, obs["A"][0], obs["A"][1], plan)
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
            rec["hashes_match_ref"] = bits == ref_hashes
            pin_rep = report.get("autotune_pin")
            rec["report_present"] = bool(pin_rep)
            if pin_rep:
                fs = pin_rep.get("final_stats", {})
                rec["final_stats"] = {k: fs.get(k) for k in
                                      ("lookups", "hits", "misses", "rebmk",
                                       "pw_lookups", "pw_hits", "pw_freeze",
                                       "pw_native", "pad_hits")}
                rec["zero_misses"] = (fs.get("misses", 1) == 0
                                      and fs.get("pw_freeze", 1) == 0
                                      and fs.get("rebmk", 1) == 0
                                      and fs.get("pw_hits") == fs.get("pw_lookups")
                                      and fs.get("hits") == fs.get("lookups"))
            try:
                cleanup()
            finally:
                gc.collect(); torch.cuda.empty_cache()
    except Exception as e:
        import traceback; traceback.print_exc()
        rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
    finally:
        aot_mod.AOT_COUNTER = orig_counter
    out["phase_E"] = rec
    verdict = {
        "phase_S_ok": (out["phase_S"]["legal_plan_ok"]
                       and out["phase_S"]["coupling_rejected"] is True
                       and out["phase_S"]["scope_rejected"] is True
                       and out["phase_S"]["table_listed"]),
        "E2E_ok": bool(not rec.get("error") and rec.get("hashes_match_ref")
                       and rec.get("gate_pass") and rec.get("zero_misses")),
    }
    verdict["PLAN_AXIS_E2E"] = bool(verdict["phase_S_ok"]
                                    and verdict["E2E_ok"])
    out["verdict"] = verdict
    persist()
    print(f"[E] gate={rec.get('gate_pass')} hash_ref={rec.get('hashes_match_ref')} "
          f"zero_misses={rec.get('zero_misses')} install_s={rec.get('install_s')} "
          f"obsA={rec.get('obs_max_abs', {}).get('A')} err={rec.get('error')}",
          flush=True)
    print("VERDICT:", json.dumps(verdict), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())