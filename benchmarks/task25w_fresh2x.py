"""Task 25w — fresh-cache run-to-run determinism + freeze forensics.

25v (29602) verdict: with a FRESH empty triton/inductor/xdg cache the
golden-table canary produces a THIRD numerics state (A=eec48f00...,
neither 29542 REF 4e39c86c nor shared-cache 27898158) — and with
STRUCTURAL differences: 1165 pw hook lookups (vs 54 warm) and 15 pw
FREEZES (kernels absent from the table => benchmark-decided winners,
the one timing-dependent selection left under pinning).

This job separates the two remaining explanations:
  child A: fresh cache dir #1 (cold compile)      -> hashes_A
  child B: fresh cache dir #2 (cold compile)      -> hashes_B
  child C: REUSES cache dir #1 (now warm)         -> hashes_C

Readout:
  A == B            => fresh-cache compile is deterministic: cache
      STATE decides numerics; the regimes are stable cache-content
      states => next step is cache-entry forensics (diff shared vs
      fresh entries; find which kernel's binary/codegen differs).
  A != B            => run-to-run nondeterminism SURVIVES pinning:
      the 15 pw freezes (or another unpinned decision) sample a
      timing-dependent choice each compile => the "regimes" are
      samples of the selection distribution, and the fix is
      complete pw coverage (capture must see cold-compile-only
      kernels), not cache hygiene.
  C vs A/B          => warm-after-fresh consistency (does a second
      compile against the same cache reproduce the first?).

Each child also dumps the pw-freeze detail (kernel_name + config of
every table-miss pw kernel) captured from the live AutotunePin
object, so the frozen-kernel identity is on record either way.

Results -> results/task25w_fresh2x_{tag}.json. Env:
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
NEWREG_CANARY_A = "27898158acb040d0"   # 25u shared-cache regime
FRESH1_CANARY_A = "eec48f00d0cdf3ab"   # 29602 fresh-cache regime


def child(json_out: Path, role: str):
    assert os.environ.get("TORCHINDUCTOR_FX_GRAPH_CACHE") == "0"
    print(f"[child {role}] pid={os.getpid()} "
          f"TRITON={os.environ.get('TRITON_CACHE_DIR')}", flush=True)

    import torch
    assert torch.cuda.is_available(), "GPU node required"
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)

    out = {"role": role, "pid": os.getpid(),
           "cache_env": {k: os.environ.get(k) for k in
                         ("TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR",
                          "XDG_CACHE_HOME")}}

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

    plan_d = {"graph_passes": ["per_request_licm",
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
    plan = CompilePlan.from_dict(plan_d)
    assert not plan.validate()
    import torch._functorch.aot_autograd as aot_mod
    aot_mod.AOT_COUNTER = itertools.count(0)
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)

    # capture the live AutotunePin instance for freeze forensics
    import ai_compiler.autotune_pin as ap
    orig_init = ap.AutotunePin.__init__
    captured = []

    def _patched(self, *a, **k):
        orig_init(self, *a, **k)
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

    if captured:
        md = [m for m in captured[-1].miss_detail if m.get("kind") == "pw"]
        rec["pw_freeze_detail"] = md
    out["canary"] = rec
    json_out.write_text(json.dumps(out, indent=1))
    print(f"[child {role}] done: A={rec.get('obs_bit_hashes', {}).get('A')} "
          f"stats={rec.get('pin_stats')} err={rec.get('error')}",
          flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="t25w")
    ap.add_argument("--child", action="store_true")
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--role", default="A")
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
    root1 = data / "artifacts" / f"task25w_cache1_{int(time.time())}"
    root2 = data / "artifacts" / f"task25w_cache2_{int(time.time())}"
    for root in (root1, root2):
        for sub in ("triton", "inductor", "xdg"):
            (root / sub).mkdir(parents=True, exist_ok=True)
    print(f"[parent] cache1={root1}\n[parent] cache2={root2}", flush=True)

    res_path = ROOT / "results" / f"task25w_fresh2x_{args.tag}.json"
    out = {"protocol": {"phase": "task25w_fresh2x", "batch": BATCH,
                        "ref_b2h1": REF_B2H1,
                        "newreg_canary_a": NEWREG_CANARY_A,
                        "fresh1_canary_a_29602": FRESH1_CANARY_A},
           "cache_roots": {"A": str(root1), "B": str(root2),
                           "C": str(root1)}}
    res_path.write_text(json.dumps(out, indent=1))

    kids = {}
    for role, cache_root in (("A", root1), ("B", root2), ("C", root1)):
        cj = cache_root / f"child_{role}.json"
        env = os.environ.copy()
        env["TRITON_CACHE_DIR"] = str(cache_root / "triton")
        env["TORCHINDUCTOR_CACHE_DIR"] = str(cache_root / "inductor")
        env["XDG_CACHE_HOME"] = str(cache_root / "xdg")
        t0 = time.time()
        rc = subprocess.call([sys.executable, __file__, "--child",
                              "--role", role, "--json-out", str(cj)],
                             env=env)
        dt = time.time() - t0
        rec = {"rc": rc, "seconds": round(dt, 1)}
        if cj.exists():
            rec.update(json.loads(cj.read_text()))
        kids[role] = rec
        out["children"] = kids
        res_path.write_text(json.dumps(out, indent=1))
        print(f"[parent] child {role}: rc={rc} {dt:.0f}s", flush=True)

    hA = (kids["A"].get("canary") or {}).get("obs_bit_hashes") or {}
    hB = (kids["B"].get("canary") or {}).get("obs_bit_hashes") or {}
    hC = (kids["C"].get("canary") or {}).get("obs_bit_hashes") or {}
    out["verdict"] = {
        "A_eq_B": bool(hA) and hA == hB,
        "A_eq_C": bool(hA) and hA == hC,
        "B_eq_C": bool(hB) and hB == hC,
        "A_eq_29602_fresh": hA.get("A") == FRESH1_CANARY_A,
        "A_eq_29542_ref": bool(hA) and hA == REF_B2H1,
        "A_eq_newreg": hA.get("A") == NEWREG_CANARY_A,
        "pw_freeze_counts": {r: len((kids[r].get("canary") or {})
                                    .get("pw_freeze_detail", []))
                             for r in ("A", "B", "C")},
    }
    v = out["verdict"]
    if v["A_eq_B"]:
        out["verdict"]["readout"] = (
            "FRESH_DETERMINISTIC => cache STATE decides numerics; "
            "regimes are stable cache-content states => cache-entry "
            "forensics next")
    else:
        out["verdict"]["readout"] = (
            "FRESH_NONDETERMINISTIC => run-to-run variance survives "
            "pinning (pw freezes / unpinned decisions) => regimes are "
            "samples; fix = complete pw coverage")
    res_path.write_text(json.dumps(out, indent=1))
    print("VERDICT:", json.dumps(out["verdict"]), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())