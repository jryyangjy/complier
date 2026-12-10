"""Task 25v — FRESH-CACHE canary (shared-cache poisoning hypothesis).

25t/25u elimination chain: the cross-run numerics regime flip is
compute-side (same weights/inputs/params, stable within a job, but
the compiled golden replay no longer reproduces the 29542 REF
hashes); NOT board identity (25u: two different physical GPUs gave
bit-identical results), NOT driver/reboot (580.173.02, ~138d
uptime), NOT lib versions, NOT selection drift (zero misses in both
eras). Leading remaining suspect: the SHARED-DISK triton/inductor
caches (cache/triton 1.5G + cache/inductor 1.5G, written by every
job, with writes inside the 05:21-05:32 flip window) serving
different-or-corrupted compiled kernels than the old era did.

Protocol: parent creates FRESH EMPTY cache dirs under
artifacts/task25v_cache_<ts>/{triton,inductor,xdg} and re-execs
this script as a child with TRITON_CACHE_DIR / TORCHINDUCTOR_CACHE_DIR
/ XDG_CACHE_HOME overridden to them (TORCHINDUCTOR_FX_GRAPH_CACHE=0
already). Child = the 25u measurement verbatim: eager 6-obs hashes +
25p golden-table pin canary vs the committed 29542 REF hashes, with
pin stats (misses must be 0).

Readout (canary A-hash):
  == 4e39c86cbd815505 (29542 REF)   => OLD regime reproduced with a
      cold cache => shared-cache poisoning CONFIRMED => forensics:
      diff old-era vs new-era cache entries to find the offending
      kernel binary;
  == 27898158acb040d0 (25u/29594/95)=> NEW regime reproduced =>
      caches INNOCENT => hunt node state further;
  neither                          => a THIRD regime (fresh cache
      differs from both shared-cache eras) — cache content matters,
      but poisoning is not a simple stale-binary story.

The fresh cache dirs are KEPT (not deleted) for later forensics.
Results -> results/task25v_freshcache_{tag}.json.
Env: TORCHINDUCTOR_FX_GRAPH_CACHE=0.
"""
from __future__ import annotations

import argparse, gc, itertools, json, os, shutil, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OBS_NAMES = ("A", "B", "C", "D", "E", "F")
BATCH = 2
GOLDEN = ROOT / "results" / "autotune_pin_denoise_t25pB2H1.json"
# committed 29542 H1 pin hashes (old regime)
REF_B2H1 = {"A": "4e39c86cbd815505", "B": "b99dbaed2f303580",
            "C": "9d5fc5c972687cd6", "D": "720c51f953c54514",
            "E": "3a86ed8a95878ed9", "F": "6ca46f4a3a8e0253"}
# new-regime canary hash (25u jobs 29594/29595, shared cache)
NEWREG_CANARY_A = "27898158acb040d0"
NEWREG_EAGER_A = "941eda2cf54f1c5c"


def child(json_out: Path):
    """Run in a FRESH-cache environment: eager hashes + golden canary."""
    assert os.environ.get("TORCHINDUCTOR_FX_GRAPH_CACHE") == "0"
    print(f"[child] pid={os.getpid()} hostname={os.uname().nodename}",
          flush=True)
    print(f"[child] TRITON_CACHE_DIR={os.environ.get('TRITON_CACHE_DIR')}",
          flush=True)
    print(f"[child] TORCHINDUCTOR_CACHE_DIR="
          f"{os.environ.get('TORCHINDUCTOR_CACHE_DIR')}", flush=True)

    import torch
    assert torch.cuda.is_available(), "GPU node required"
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)

    out = {"pid": os.getpid(),
           "cache_env": {k: os.environ.get(k) for k in
                         ("TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR",
                          "XDG_CACHE_HOME", "TORCHINDUCTOR_FX_GRAPH_CACHE",
                          "CUDA_VISIBLE_DEVICES")}}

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

    out["eager_hashes"] = {}
    with torch.inference_mode():
        for nm in sorted(obs):
            b, n = obs[nm]
            o = policy.predict_action_chunk(b, noise=n).cpu()
            out["eager_hashes"][nm] = t25c._bit_hash(o)
    json_out.write_text(json.dumps(out, indent=1))
    print(f"[child eager] {json.dumps(out['eager_hashes'])}", flush=True)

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
    rec = {}
    try:
        print("[child] canary: cold MA compile + golden-table replay ...",
              flush=True)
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
        pr = rep.get("autotune_pin", {})
        fs = pr.get("final_stats", {})
        rec["pin_stats"] = {k: fs.get(k) for k in
                            ("lookups", "hits", "misses", "pw_lookups",
                             "pw_hits", "pw_freeze", "rebmk",
                             "pw_reuse", "pw_recompile")}
    except Exception as e:
        import traceback; traceback.print_exc()
        rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
    finally:
        gc.collect(); torch.cuda.empty_cache()
    out["canary"] = rec
    json_out.write_text(json.dumps(out, indent=1))
    print(f"[child canary] match_29542={rec.get('canary_match_29542')} "
          f"stats={rec.get('pin_stats')} err={rec.get('error')}",
          flush=True)
    return 0


def _dir_size(p: Path):
    n = 0
    for f in p.rglob("*"):
        if f.is_file():
            try:
                n += f.stat().st_size
            except OSError:
                pass
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="t25v")
    ap.add_argument("--child", action="store_true")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "benchmarks"))
    if args.child:
        return child(Path(args.json_out))

    import torch  # noqa: F401  (GPU assertion happens in parent too)
    assert torch.cuda.is_available(), "GPU node required"
    assert os.environ.get("TORCHINDUCTOR_FX_GRAPH_CACHE") == "0"
    print(f"[parent] hostname={os.uname().nodename}", flush=True)

    data = Path(os.environ.get(
        "FLOWSPEC_DATA", "/cluster/data/users/yjy/FlowSpec"))
    fresh = data / "artifacts" / f"task25v_cache_{int(time.time())}"
    for sub in ("triton", "inductor", "xdg"):
        (fresh / sub).mkdir(parents=True, exist_ok=True)
    print(f"[parent] fresh cache root: {fresh}", flush=True)

    res_path = ROOT / "results" / f"task25v_freshcache_{args.tag}.json"
    out = {"protocol": {"phase": "task25v_freshcache", "batch": BATCH,
                        "ref_b2h1": REF_B2H1,
                        "newreg_canary_a": NEWREG_CANARY_A},
           "fresh_cache_root": str(fresh),
           "orig_cache_env": {k: os.environ.get(k) for k in
                              ("TRITON_CACHE_DIR",
                               "TORCHINDUCTOR_CACHE_DIR",
                               "XDG_CACHE_HOME")}}
    res_path.write_text(json.dumps(out, indent=1))

    child_json = fresh / "child_result.json"
    env = os.environ.copy()
    env["TRITON_CACHE_DIR"] = str(fresh / "triton")
    env["TORCHINDUCTOR_CACHE_DIR"] = str(fresh / "inductor")
    env["XDG_CACHE_HOME"] = str(fresh / "xdg")
    env["FLOWSPEC_TASK25V_CHILD_JSON"] = str(child_json)
    t0 = time.time()
    rc = subprocess.call(
        [sys.executable, __file__, "--child",
         "--json-out", str(child_json)], env=env)
    dt = time.time() - t0
    print(f"[parent] child rc={rc} in {dt:.1f}s", flush=True)

    if child_json.exists():
        out["child"] = json.loads(child_json.read_text())
    else:
        out["child"] = {"error": f"no child result (rc={rc})"}

    def _cache_stats():
        return {s: {"entries": sum(1 for _ in (fresh / s).rglob("*")
                                   if _.is_file()),
                    "bytes": _dir_size(fresh / s)}
                for s in ("triton", "inductor", "xdg")}

    out["fresh_cache_stats"] = _cache_stats()

    can = out["child"].get("canary", {})
    bits = can.get("obs_bit_hashes") or {}
    verdict = {"child_rc": rc,
               "canary_ok_29542": bool(bits) and bits == REF_B2H1,
               "canary_newregime": bits.get("A") == NEWREG_CANARY_A,
               "zero_misses": bool(can.get("pin_stats", {})
                                   .get("misses") == 0),
               "eager_matches_25u":
                   out["child"].get("eager_hashes", {}).get("A")
                   == NEWREG_EAGER_A}
    if verdict["canary_ok_29542"]:
        verdict["readout"] = "OLD_REGIME_REPRODUCED => shared-cache " \
                             "poisoning CONFIRMED => forensics next"
    elif verdict["canary_newregime"]:
        verdict["readout"] = "NEW_REGIME_REPRODUCED => caches INNOCENT " \
                             "=> hunt node state further"
    else:
        verdict["readout"] = "NEITHER => third regime; cache content " \
                             "matters but not simple stale-binary story"
    out["verdict"] = verdict
    res_path.write_text(json.dumps(out, indent=1))
    print("VERDICT:", json.dumps(verdict), flush=True)
    return 0 if rc == 0 else 1


if __name__ == "__main__":
    sys.exit(main())