"""Task 25z — silent subset-drift forensics on GEMM selection.

The 25x/25y paradox: S1 (shared cache) runs the golden table with
ZERO misses, ZERO freezes, ZERO rebmk — every GEMM lookup a full-table
hit, every pw config table-served — yet its canary hash (27898158)
differs from the old-era REF (4e39c86c) measured under the same
zero-miss/zero-freeze conditions. With all selection table-served,
what moved?

The silent failure mode in AutotunePin.lookup: a table HIT only
requires every CURRENT choice to exist in the recorded slot
(`timings = {c: slot[c.hash_key()] for c in choices}`). If today's
candidate set is a strict SUBSET of the recorded set (fewer cutlass/
triton-mm templates generated), the lookup still counts as a hit —
but inductor's argmin runs over the SMALLER set and can pick a
different winner than the recorded one. Zero misses, silent drift.
(Superset would instead partial-slot-miss => rebmk > 0; observed
rebmk=0 everywhere, so only the subset direction is possible.)

This probe turns on AutotunePin.forensics (new instrumentation: every
hit compares argmin-over-current-choices vs argmin-over-the-full-
recorded-slot and flags winner_drift) and runs the golden canary in
two cache states:
  SH: shared cache (today's 27898158 state)
  FR: fresh cache + eager preamble (the 29631-P1 / 4e39c86c state)

Readout:
  drift entries in SH  => subset drift CONFIRMED as the era-flip
      mechanism; fix = enforce the recorded winner via the timing
      transform (penalize non-winners) instead of serving raw
      timings, and/or restore candidate-set availability.
  no drift in SH       => GEMM selection is identical to recorded;
      the S1-vs-REF delta lives elsewhere (pw side / non-selection)
      => next probe compares generated code / kernel binaries.

Results -> results/task25z_drift_forensics_{tag}.json. Env:
TORCHINDUCTOR_FX_GRAPH_CACHE=0.
"""
from __future__ import annotations

import argparse, gc, itertools, json, os, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OBS_NAMES = ("A", "B", "C", "D", "E", "F")
BATCH = 2
GOLDEN = ROOT / "results" / "autotune_pin_denoise_t25pB2H1.json"
REF_B2H1 = {"A": "4e39c86cbd815505", "B": "b99dbaed2f303580",
            "C": "9d5fc5c972687cd6", "D": "720c51f953c54514",
            "E": "3a86ed8a95878ed9", "F": "6ca46f4a3a8e0253"}


def _run(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True,
                              timeout=30).stdout.strip()
    except Exception as e:
        return f"ERR {e}"


def _plan_dict():
    return {"graph_passes": ["per_request_licm",
                             "fuse_shared_input_linears"],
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
            "attention_qk_dtype": "bf16",
            "autotune_pin": str(GOLDEN.relative_to(ROOT))}


def child(json_out: Path, role: str):
    assert os.environ.get("TORCHINDUCTOR_FX_GRAPH_CACHE") == "0"
    import torch
    assert torch.cuda.is_available(), "GPU node required"
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    preamble = role == "FR"
    out = {"role": role, "pid": os.getpid(),
           "board": (_run(["nvidia-smi", "-L"]).splitlines() or ["?"])[0],
           "preamble": preamble}
    print(f"[child {role}] {out['board']}", flush=True)

    from p2_multilevel import load_policy
    from run_smolvla import build_batch
    from ai_compiler.compiler import execute_plan
    from ai_compiler.plan import CompilePlan
    import task25c_pin_probe as t25c
    t25c.torch = torch

    policy = load_policy()
    obs = {}
    for nm in OBS_NAMES:
        g = torch.Generator().manual_seed(t25c.OBS_SEEDS[nm])
        obs[nm] = build_batch(policy, "cuda", g, B=BATCH)

    if preamble:
        with torch.inference_mode():
            for nm in sorted(obs):
                b, n = obs[nm]
                policy.predict_action_chunk(b, noise=n).cpu()
        print(f"[child {role}] preamble done", flush=True)

    plan = CompilePlan.from_dict(_plan_dict())
    assert not plan.validate()
    import torch._functorch.aot_autograd as aot_mod
    aot_mod.AOT_COUNTER = itertools.count(0)
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)

    import ai_compiler.autotune_pin as ap
    orig_init = ap.AutotunePin.__init__
    captured = []

    def _patched(self, *a, **k):
        orig_init(self, *a, **k)
        self.forensics = []
        captured.append(self)

    ap.AutotunePin.__init__ = _patched
    rec = {}
    try:
        print(f"[child {role}] canary compile+replay ...", flush=True)
        with torch.inference_mode():
            _s, rep, cleanup = execute_plan(policy, obs["A"][0],
                                            obs["A"][1], plan)
            bits = {}
            for nm in sorted(obs):
                b, n = obs[nm]
                o = policy.predict_action_chunk(b, noise=n).cpu()
                bits[nm] = t25c._bit_hash(o)
            cleanup()
        rec["obs_bit_hashes"] = bits
        rec["canary_match_29542"] = bits == REF_B2H1
        fs = rep.get("autotune_pin", {}).get("final_stats", {})
        rec["pin_stats"] = {k: fs.get(k) for k in
                            ("lookups", "hits", "misses", "pw_lookups",
                             "pw_hits", "pw_freeze", "rebmk",
                             "pw_reuse", "pw_recompile")}
    except Exception as e:
        import traceback; traceback.print_exc()
        rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
    finally:
        ap.AutotunePin.__init__ = orig_init
        gc.collect(); torch.cuda.empty_cache()

    if captured and captured[-1].forensics is not None:
        fx = captured[-1].forensics
        drift = [f for f in fx if f["winner_drift"]]
        subset = [f for f in fx if f["subset"]]
        rec["forensics"] = {
            "n_hits_instrumented": len(fx),
            "n_subset": len(subset),
            "n_winner_drift": len(drift),
            "drift_detail": drift[:60],
            "subset_detail": subset[:20],
        }
        print(f"[child {role}] forensics: hits={len(fx)} "
              f"subset={len(subset)} drift={len(drift)}", flush=True)
    out["canary"] = rec
    json_out.write_text(json.dumps(out, indent=1))
    print(f"[child {role}] done A={(rec.get('obs_bit_hashes') or {}).get('A')}"
          f" err={rec.get('error')}", flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="t25z")
    ap.add_argument("--child", action="store_true")
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--role", default="SH")
    args = ap.parse_args()
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "benchmarks"))
    if args.child:
        return child(Path(args.json_out), args.role)

    import torch  # noqa: F401
    assert torch.cuda.is_available(), "GPU node required"
    assert os.environ.get("TORCHINDUCTOR_FX_GRAPH_CACHE") == "0"
    print(f"[parent] hostname={os.uname().nodename}", flush=True)

    data = Path(os.environ.get(
        "FLOWSPEC_DATA", "/cluster/data/users/yjy/FlowSpec"))
    res_path = ROOT / "results" / f"task25z_drift_forensics_{args.tag}.json"
    out = {"protocol": {"phase": "task25z_drift_forensics",
                        "batch": BATCH, "ref_b2h1": REF_B2H1}}
    res_path.write_text(json.dumps(out, indent=1))

    roles = {}
    root_fr = data / "artifacts" / f"task25z_FR_{int(time.time())}"
    for sub in ("triton", "inductor", "xdg"):
        (root_fr / sub).mkdir(parents=True, exist_ok=True)
    roles = {"SH": None, "FR": root_fr}

    kids = {}
    for role, root in roles.items():
        if root is None:
            cj = data / "artifacts" / f"task25z_SH_{int(time.time())}" / "c.json"
            cj.parent.mkdir(parents=True, exist_ok=True)
        else:
            cj = root / f"child_{role}.json"
        env = os.environ.copy()
        if root is not None:
            env["TRITON_CACHE_DIR"] = str(root / "triton")
            env["TORCHINDUCTOR_CACHE_DIR"] = str(root / "inductor")
            env["XDG_CACHE_HOME"] = str(root / "xdg")
        t0 = time.time()
        rc = subprocess.call([sys.executable, __file__, "--child",
                              "--role", role, "--json-out", str(cj)],
                             env=env)
        dt = time.time() - t0
        rec = {"rc": rc, "seconds": round(dt, 1),
               "cache_root": str(root) if root else "SHARED"}
        if cj.exists():
            rec.update(json.loads(cj.read_text()))
        kids[role] = rec
        out["children"] = kids
        res_path.write_text(json.dumps(out, indent=1))
        print(f"[parent] child {role}: rc={rc} {dt:.0f}s", flush=True)

    sh = (kids["SH"].get("canary") or {}).get("forensics") or {}
    fr = (kids["FR"].get("canary") or {}).get("forensics") or {}
    out["verdict"] = {
        "SH_hits": sh.get("n_hits_instrumented"),
        "SH_subset": sh.get("n_subset"),
        "SH_drift": sh.get("n_winner_drift"),
        "FR_hits": fr.get("n_hits_instrumented"),
        "FR_subset": fr.get("n_subset"),
        "FR_drift": fr.get("n_winner_drift"),
        "SH_hash_A": ((kids["SH"].get("canary") or {})
                      .get("obs_bit_hashes") or {}).get("A"),
        "FR_hash_A": ((kids["FR"].get("canary") or {})
                      .get("obs_bit_hashes") or {}).get("A"),
    }
    v = out["verdict"]
    if (v["SH_drift"] or 0) > 0:
        v["readout"] = (f"SUBSET_DRIFT_CONFIRMED: {v['SH_drift']} GEMM "
                        "slots where argmin-over-today's-candidates != "
                        "recorded winner => era-flip mechanism; fix = "
                        "winner-enforcing timing transform")
    else:
        v["readout"] = ("NO_DRIFT_SH: GEMM selection identical to "
                        "recorded; S1-vs-REF delta lives elsewhere "
                        "(pw side / non-selection) => compare generated "
                        "code / binaries next")
    res_path.write_text(json.dumps(out, indent=1))
    print("VERDICT:", json.dumps(out["verdict"]), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())