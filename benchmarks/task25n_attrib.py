"""Task 25n — B=2 MA-bias attribution: GEMM template family vs the rest.

25m (job 29539): the pin protocol transfers to B=2 (pwfp/gemmfp equal,
zero misses) but the MA winning family carries a SYSTEMATIC obs-A bias
(0.0318-0.0385 vs 0.03 gate, 12/12 installs; base 0.0270). The
autotuner selects by LATENCY; the gate demands numeric fidelity vs
eager. This probe tests whether the bias is the GEMM template family
(triton_mm/triton_bmm vs cuBLAS mm/bmm/addmm):

The pin serves recorded TIMINGS to the selector (argmin wins), and
every captured slot holds ALL candidates' timings — so a fidelity-
aware selection policy is a pure table transform: penalize one
family's timings and the selector switches. Arms (all B=2, MA plan,
B=2 envelope from the committed 25m A0 install, table = C5 the best
25m pin draw):
  full        — recorded timings (expect: reproduce obsA 0.034009);
  cublas_gemm — non-triton_* choices' timings kept, triton_* penalized
                (selector picks fastest cuBLAS-family candidate);
  triton_gemm — inverse (sanity: expect ~full).
pw side + pad + bmt are IDENTICAL across arms — the only variable is
the GEMM choice family.

Readout:
  cublas_gemm obsA ≈ base (0.027)      => triton mm/bmm templates are
      the bias source => fidelity-aware pin (cuBLAS-preferred GEMM +
      pinned pw) is the adoption candidate; measure its perf cost next;
  cublas_gemm obsA ≈ full (~0.034)     => GEMM family innocent; bias
      is on the pointwise side or non-selection => next bisection
      targets the pw reduction accumulation orders.

Results -> results/task25n_attrib_{tag}.json. Env:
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
                 "table_iter5.json")  # best 25m pin draw (obsA 0.034009)
ENVELOPE_SRC = ROOT / "results" / "task25m_b2_t25m.json"
REF_FULL = 0.034009  # 25m C5_pinreplay obsA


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


def force_family(table: dict, keep) -> tuple[dict, int]:
    """Penalize (10x max + 1) every choice failing `keep`, per slot that
    still has a candidate passing `keep`. Returns (table, n_slots_penalized)."""
    t = copy.deepcopy(table)
    n = 0
    for inputs in t["choices"].values():
        for precs in inputs.values():
            for slot in precs.values():
                if any(keep(name) for name in slot):
                    mx = max(slot.values())
                    for name in slot:
                        if not keep(name):
                            slot[name] = mx * 10.0 + 1.0
                    n += 1
    return t, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="t25n")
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
    print("B=2 envelope:", ENVELOPE, flush=True)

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
    arms = {}
    t_cb, n_cb = force_family(base_table, lambda n: not n.startswith("triton_"))
    t_tr, n_tr = force_family(base_table, lambda n: n.startswith("triton_"))
    arms["full"] = (base_table, 0)
    arms["cublas_gemm"] = (t_cb, n_cb)
    arms["triton_gemm"] = (t_tr, n_tr)
    print(f"slots penalized: cublas_gemm={n_cb} triton_gemm={n_tr} "
          f"(total slots={sum(len(v) for v in base_table['choices'].values())})",
          flush=True)

    out = {"protocol": {"phase": "task25n_attrib", "batch": BATCH,
                        "table": str(TABLE_SRC),
                        "envelope": ENVELOPE, "ref_full_obsA": REF_FULL,
                        "arms": {k: v[1] for k, v in arms.items()}},
           "installs": []}
    res_path = ROOT / "results" / f"task25n_attrib_{args.tag}.json"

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
        t0 = time.perf_counter()
        try:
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
        except Exception as e:
            import traceback; traceback.print_exc()
            rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
        finally:
            cleanup(); pin.uninstall()
            gc.collect(); torch.cuda.empty_cache()
        rec["pin_stats"] = dict(pin.stats)
        rec["gemm_fp"] = t25c._fingerprint(pin.effective_winners())
        torch.cuda.synchronize()
        time.sleep(2)
        return rec

    t_start = time.perf_counter()
    try:
        for label, (table, _n) in arms.items():
            r = one_arm(label, table)
            out["installs"].append(r)
            persist()
            print(f"[{label}] obsA={r.get('obs_max_abs', {}).get('A')} "
                  f"gate={r.get('gate_pass')} ({str(r.get('gate_reason'))[:50]}) "
                  f"gemm_fp={r.get('gemm_fp')} "
                  f"pw={r['pin_stats'].get('pw_hits')}/{r['pin_stats'].get('pw_lookups')} "
                  f"gemm={r['pin_stats'].get('hits')}/{r['pin_stats'].get('lookups')} "
                  f"misses={r['pin_stats'].get('misses')} "
                  f"err={r.get('error')}", flush=True)
        recs = {r["label"]: r for r in out["installs"]}
        a_full = recs["full"].get("obs_max_abs", {}).get("A")
        a_cb = recs["cublas_gemm"].get("obs_max_abs", {}).get("A")
        base_a = ENVELOPE["A"]
        verdict = {"obsA_full": a_full, "obsA_cublas_gemm": a_cb,
                   "obsA_base": base_a}
        if a_full is None or a_cb is None:
            verdict["SOURCE"] = "ERROR"
        elif abs(a_full - REF_FULL) > 0.002:
            verdict["SOURCE"] = "FULL_ARM_DRIFT"
        elif a_cb <= base_a + 0.002:
            verdict["SOURCE"] = "TRITON_GEMM_TEMPLATES"
        else:
            verdict["SOURCE"] = "NOT_GEMM_FAMILY"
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