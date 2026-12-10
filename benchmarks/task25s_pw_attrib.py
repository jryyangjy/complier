"""Task 25s — isolate the pw side of the full-force residual (29557).

29557 (t25r2): even the LAST forcing rung (all 13 GEMM slots forced to
cuBLAS family, pw RE-CAPTURED under that selection) pinned to obsA
0.03606 > 0.03 gate. But 25n's cublas_gemm arm on the 25m iter5 table
(all GEMM forced, pw table = the LATENCY draw, 29 fresh freezes on the
spot) measured 0.026581 — below base. The structural difference
between those two all-cuBLAS measurements is the POINTWISE table:
latency-drawn pw (+ stochastic freezes) vs re-captured pw.

Key facts (offline): the 29557 iter5 table holds 27 pw keys, the rung-
5 derived table 56 — the iter5 keys are a strict SUBSET, i.e. 29
freshly captured pw kernels appear exactly when GEMM families switch
(the 25n side finding, now with the count matching).

Arms (B=2, one pin install each, envelope/gate from 29557's report):
  A0_base_iter5   iter5 as-is — expect ~0.0395 (rung history)
  A1_ff_lpw       ALL slots forced + iter5 LATENCY pw table (misses
                  freeze on the spot — numerics-only arm, 25n
                  replication attempt on THIS draw); run x2 to gauge
                  freeze-stochasticity of the readout
  A2_derived      rung-5 table (forced GEMM + re-captured pw) —
                  expect ~0.0361 (cross-process replication)

Readout:
  A1 ~ 0.027 and A2 ~ 0.036  => the RE-CAPTURED pw kernels carry the
      residual bias (pw-side attribution, next step: which of the 29
      fresh kernels);
  A1 ~ 0.036                  => pw side innocent; the residual is in
      the forced-GEMM candidate sets of THIS draw (vs 25m's iter5).

Results -> results/task25s_pw_attrib_{tag}.json. Env:
TORCHINDUCTOR_FX_GRAPH_CACHE=0.
"""
from __future__ import annotations

import argparse, copy, gc, itertools, json, os, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

ROOT = Path(__file__).resolve().parents[1]
OBS_NAMES = ("A", "B", "C", "D", "E", "F")
BATCH = 2
ART = Path("/cluster/data/users/yjy/FlowSpec/artifacts/task25r")
ITER5 = ART / "table_iter5.json"      # 29557 best draw (latency)
DERIVED = ART / "table_derived.json"  # 29557 rung-5 (full force + recap pw)
ENV_SRC = ROOT / "results" / "task25r_pipeline_t25r2.json"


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


def force_all(table: dict) -> tuple[dict, int]:
    """Penalize triton_* timings in EVERY slot with a non-triton
    fallback (the rung-all transform). Returns (table, n_forced)."""
    t = copy.deepcopy(table)
    n = 0
    for op, ins in t["choices"].items():
        for ck, precs in ins.items():
            for prec, slot in precs.items():
                has_tr = any(k.startswith("triton_") for k in slot)
                has_alt = any(not k.startswith("triton_") for k in slot)
                if has_tr and has_alt:
                    mx = max(slot.values())
                    for k in slot:
                        if k.startswith("triton_"):
                            slot[k] = mx * 10.0 + 1.0
                    n += 1
    return t, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="t25s")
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

    policy = load_policy()
    obs = {}
    for nm in OBS_NAMES:
        g = torch.Generator().manual_seed(t25c.OBS_SEEDS[nm])
        obs[nm] = build_batch(policy, "cuda", g, B=BATCH)
    ref = {}
    with torch.inference_mode():
        for nm in sorted(obs):
            b, n = obs[nm]
            ref[nm] = policy.predict_action_chunk(b, noise=n).cpu().clone()

    envelope = (json.loads(ENV_SRC.read_text())
                ["envelope"]["envelope"])
    plan = CompilePlan.from_dict(_plan_dict())
    assert not plan.validate()

    iter5 = AutotunePin.load(ITER5, strict_meta=False)
    ff, n_ff = force_all(iter5)
    print(f"force_all: {n_ff} slots forced", flush=True)
    derived = AutotunePin.load(DERIVED, strict_meta=False)

    arms = [("A0_base_iter5", iter5),
            ("A1_ff_lpw_r1", ff),
            ("A1_ff_lpw_r2", ff),
            ("A2_derived", derived)]

    out = {"protocol": {"phase": "task25s_pw_attrib", "batch": BATCH,
                        "iter5": str(ITER5), "derived": str(DERIVED),
                        "envelope": envelope, "n_forced": n_ff},
           "arms": []}
    res_path = ROOT / "results" / f"task25s_pw_attrib_{args.tag}.json"

    def persist():
        res_path.write_text(json.dumps(out, indent=1))

    import torch._functorch.aot_autograd as aot_mod
    orig_counter = aot_mod.AOT_COUNTER
    try:
        for label, table in arms:
            aot_mod.AOT_COUNTER = itertools.count(0)
            pin = AutotunePin(table, mode="pin")
            pin.install()
            rec = {"label": label}
            try:
                with torch.inference_mode():
                    _s, _rep, cleanup = execute_plan(
                        policy, obs["A"][0], obs["A"][1], plan)
                    om, finite = {}, True
                    for nm in OBS_NAMES:
                        b, n = obs[nm]
                        o = policy.predict_action_chunk(b, noise=n).cpu()
                        finite = finite and bool(torch.isfinite(o).all())
                        om[nm] = round((o - ref[nm]).abs().max().item(), 6)
                    rec["obs_max_abs"] = om
                    rec["finite"] = finite
                    rec["gate_pass"], rec["gate_reason"] = t25c.gate_check(
                        rec, envelope)
            except Exception as e:
                import traceback; traceback.print_exc()
                rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
            finally:
                try:
                    cleanup()
                finally:
                    pin.uninstall()
                    gc.collect(); torch.cuda.empty_cache()
            ps = pin.stats
            rec["pin_stats"] = {k: ps.get(k) for k in
                                ("pw_lookups", "pw_hits", "pw_freeze",
                                 "hits", "misses", "rebmk")}
            out["arms"].append(rec)
            persist()
            print(f"[{label}] obsA={om.get('A')} "
                  f"pw={ps.get('pw_hits')}/{ps.get('pw_lookups')} "
                  f"freeze={ps.get('pw_freeze')} gemm={ps.get('hits')}/"
                  f"{ps.get('lookups')} err={rec.get('error')}",
                  flush=True)
            torch.cuda.synchronize()
            time.sleep(2)
    finally:
        aot_mod.AOT_COUNTER = orig_counter
    a1 = [a["obs_max_abs"]["A"] for a in out["arms"]
          if a["label"].startswith("A1") and a.get("obs_max_abs")]
    out["verdict"] = {
        "A0_obsA": out["arms"][0].get("obs_max_abs", {}).get("A"),
        "A1_obsA": a1, "A2_obsA": out["arms"][3].get("obs_max_abs",
                                                      {}).get("A"),
        "note": "A1~0.027&A2~0.036 => re-captured pw carries the "
                "residual; A1~0.036 => pw innocent, GEMM candidate "
                "sets of this draw do"}
    persist()
    print("VERDICT:", json.dumps(out["verdict"]), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())