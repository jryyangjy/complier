"""Task 25o — per-slot attribution of the B=2 MA obs-A bias.

25n (job 29540): forcing ALL GEMM slots to the cuBLAS family removes
the bias (obsA 0.0340 -> 0.0266, gate PASS); the triton mm/bmm
templates are the source. The adoption candidate is a HYBRID: keep
fast templates where they are numerically harmless, force cuBLAS on
the slots that bias. This probe ranks the slots:

  For each of the 13 captured GEMM slots (op, cache_key): one B=2 pin
  install with ONLY that slot's triton_* timings penalized (selector
  switches that slot to its fastest cuBLAS-family candidate; slots
  whose latency winner is already cuBLAS-family are no-ops).
  Everything else (other slots, pw table, pad, bmt) identical to the
  25n full arm (obsA reference 0.034009).

Readout: delta_i = obsA_full - obsA_arm_i ranks the per-slot bias
contribution; slots with delta_i >= ~0.005 are the hybrid's forced-
cuBLAS set (candidates), the rest keep their fast templates.

Caveat (25n side finding): switching a slot's family can change the
pointwise fusion kernel set (unseen pw kernels benchmark+freeze on
the spot), so single-install obsA carries benchmark noise ~1e-3; the
ranking is what matters, exact values are provisional.

Results -> results/task25o_perslot_{tag}.json. Env:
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
TABLE_SRC = Path("/cluster/data/users/yjy/FlowSpec/artifacts/task25m/"
                 "table_iter5.json")
ENVELOPE_SRC = ROOT / "results" / "task25m_b2_t25m.json"
REF_FULL_OBSA = 0.034009  # 25n full arm == 25m C5 pin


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


def force_one_slot(table: dict, op: str, cache_key: str) -> tuple[dict, bool]:
    """Penalize triton_* timings in ONE slot. Returns (table, was_noop);
    noop = the slot has no triton candidate or no cuBLAS-family fallback."""
    t = copy.deepcopy(table)
    slot = t["choices"][op][cache_key]["high"]
    has_triton = any(n.startswith("triton_") for n in slot)
    has_alt = any(not n.startswith("triton_") for n in slot)
    if not (has_triton and has_alt):
        return t, True
    mx = max(slot.values())
    for n in slot:
        if n.startswith("triton_"):
            slot[n] = mx * 10.0 + 1.0
    return t, False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="t25o")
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

    base_table = AutotunePin.load(TABLE_SRC, strict_meta=False)
    slots = []
    for op, inputs in base_table["choices"].items():
        for ck in inputs:
            slot = inputs[ck]["high"]
            winner = min(slot, key=slot.get)
            slots.append({"op": op, "cache_key": ck,
                          "latency_winner": winner.split("-")[0],
                          "n_choices": len(slot)})
    print(f"{len(slots)} slots; latency winners: "
          f"{ {s['latency_winner'] for s in slots} }", flush=True)

    out = {"protocol": {"phase": "task25o_perslot", "batch": BATCH,
                        "table": str(TABLE_SRC), "envelope": ENVELOPE,
                        "ref_full_obsA": REF_FULL_OBSA},
           "slots": slots, "arms": []}
    res_path = ROOT / "results" / f"task25o_perslot_{args.tag}.json"

    def persist():
        res_path.write_text(json.dumps(out, indent=1))

    import torch._functorch.aot_autograd as aot_mod
    orig_counter = aot_mod.AOT_COUNTER
    plan = CompilePlan.from_dict(_plan_dict())
    assert not plan.validate()

    def one_arm(label, table):
        aot_mod.AOT_COUNTER = itertools.count(0)
        pin = AutotunePin(table, mode="pin")
        pin.install()
        rec = {"label": label}
        try:
            with torch.inference_mode():
                _s, report, cleanup = execute_plan(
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
                    rec, ENVELOPE)
        except Exception as e:
            import traceback; traceback.print_exc()
            rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
        finally:
            cleanup(); pin.uninstall()
            gc.collect(); torch.cuda.empty_cache()
        rec["pin_stats"] = {k: pin.stats[k] for k in
                            ("pw_lookups", "pw_hits", "pw_freeze",
                             "hits", "misses", "rebmk")}
        torch.cuda.synchronize()
        time.sleep(2)
        return rec

    t_start = time.perf_counter()
    try:
        for i, s in enumerate(slots):
            t, noop = force_one_slot(base_table, s["op"], s["cache_key"])
            label = f"S{i:02d}_{'noop' if noop else 'force'}"
            r = one_arm(label, t)
            r.update({"slot_idx": i, "op": s["op"],
                      "cache_key": s["cache_key"][:80],
                      "latency_winner": s["latency_winner"], "noop": noop,
                      "delta_obsA": (round(REF_FULL_OBSA
                                           - r["obs_max_abs"]["A"], 6)
                                     if r.get("obs_max_abs") else None)})
            out["arms"].append(r)
            persist()
            print(f"[{label}] obsA={r.get('obs_max_abs', {}).get('A')} "
                  f"delta={r.get('delta_obsA')} "
                  f"pw={r['pin_stats']['pw_hits']}/{r['pin_stats']['pw_lookups']} "
                  f"freeze={r['pin_stats']['pw_freeze']} "
                  f"err={r.get('error')}", flush=True)
        ranked = sorted((a for a in out["arms"] if not a.get("error")),
                        key=lambda a: -(a.get("delta_obsA") or -9))
        out["ranking"] = [{"slot_idx": a["slot_idx"], "op": a["op"],
                           "cache_key": a["cache_key"],
                           "delta_obsA": a["delta_obsA"]} for a in ranked]
        out["verdict"] = {
            "top_slots": [(a["slot_idx"], a["delta_obsA"])
                          for a in ranked[:5]],
            "note": "delta >= ~0.005 => forced-cuBLAS candidates for "
                    "the hybrid table"}
        persist()
        print("RANKING:", json.dumps(out["verdict"]), flush=True)
    finally:
        aot_mod.AOT_COUNTER = orig_counter
    out["wall_s"] = round(time.perf_counter() - t_start, 1)
    persist()
    return 0


if __name__ == "__main__":
    sys.exit(main())