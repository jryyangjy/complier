"""Task 25u — physical-GPU / node-state regime probe (run x2 CONCURRENT).

25t (29586): weights (checkpoint files unchanged since Nov 29), inputs,
params, libs and the assigned device are stable WITHIN a job (child1 ==
child2), yet the committed-regime canary FAILS: the 25p golden-table
pin replay no longer reproduces the 29542 REF hashes (all 6 obs).
Same node (gpu5090), same torch/triton, zero-miss table-served
selections in both eras — so the compiled kernels themselves compute
differently now. Remaining suspects:
  (1) physical GPU identity: the node has 8 RTX 5090s and Slurm hands
      each job one (CUDA_VISIBLE_DEVICES is relative "0" inside); a
      job in the old era and a job in the new era may sit on different
      physical boards;
  (2) node-level state change between 05:21 and 05:32 (driver,
      reboot, ECC event).

Protocol: submit TWO instances of this probe CONCURRENTLY (each
requests 1 GPU per the contract). Each records:
  - the PHYSICAL board UUID (nvidia-smi -L, honors cgroup allocation),
  - node uptime + driver version (reboot/driver detection),
  - eager 6-obs bit hashes (FIRST-TIME baseline — future regime
    comparisons have a reference),
  - the canary: 25p golden-table pin replay vs the committed 29542
    REF hashes, now WITH pin stats (misses must be 0 for the
    selection-identity claim to hold).

Readout:
  UUIDs differ + canary results differ  => physical-GPU-identity
      regime (per-board numerics) — pin tables must record the board
      UUID in meta, and cross-board reproducibility must be retracted;
  UUIDs differ + canary results equal   => not the board; node state;
  UUIDs equal (allocator coincidence)   => inconclusive, rerun.

Results -> results/task25u_probe_{tag}.json. Env:
TORCHINDUCTOR_FX_GRAPH_CACHE=0.
"""
from __future__ import annotations

import argparse, gc, itertools, json, os, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OBS_NAMES = ("A", "B", "C", "D", "E", "F")
BATCH = 2
GOLDEN = ROOT / "results" / "autotune_pin_denoise_t25pB2H1.json"
# 29542 H1 pin hashes (results/task25p_hybrid_t25p.json), NOT the
# 25j A4 B=1 hashes
REF_B2H1 = {"A": "4e39c86cbd815505", "B": "b99dbaed2f303580",
            "C": "9d5fc5c972687cd6", "D": "720c51f953c54514",
            "E": "3a86ed8a95878ed9", "F": "6ca46f4a3a8e0253"}


def _run(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True,
                              timeout=30).stdout.strip()
    except Exception as e:
        return f"ERR {e}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="t25u")
    args = ap.parse_args()
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "benchmarks"))

    import torch
    assert torch.cuda.is_available(), "GPU node required"
    assert os.environ.get("TORCHINDUCTOR_FX_GRAPH_CACHE") == "0"
    print(f"hostname: {os.uname().nodename}", flush=True)

    out = {"protocol": {"phase": "task25u_probe", "batch": BATCH,
                        "ref_b2h1": REF_B2H1},
           "node": {"hostname": os.uname().nodename,
                    "uptime": _run(["cat", "/proc/uptime"]),
                    "driver": _run(["cat", "/proc/driver/nvidia/version"]),
                    "nvidia_smi_L": _run(["nvidia-smi", "-L"]),
                    "cuda_visible": os.environ.get("CUDA_VISIBLE_DEVICES",
                                                   "")}}
    res_path = ROOT / "results" / f"task25u_probe_{args.tag}.json"
    res_path.write_text(json.dumps(out, indent=1))

    from p2_multilevel import load_policy
    from run_smolvla import build_batch
    from ai_compiler.autotune_pin import AutotunePin
    from ai_compiler.compiler import execute_plan
    from ai_compiler.plan import CompilePlan
    import task25c_pin_probe as t25c
    t25c.torch = torch
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)

    policy = load_policy()
    obs = {}
    for nm in OBS_NAMES:
        g = torch.Generator().manual_seed(t25c.OBS_SEEDS[nm])
        obs[nm] = build_batch(policy, "cuda", g, B=BATCH)

    # eager baseline (first-time recorded)
    out["eager_hashes"] = {}
    with torch.inference_mode():
        for nm in sorted(obs):
            b, n = obs[nm]
            o = policy.predict_action_chunk(b, noise=n).cpu()
            out["eager_hashes"][nm] = t25c._bit_hash(o)
    res_path.write_text(json.dumps(out, indent=1))
    print("[eager]", json.dumps(out["eager_hashes"]), flush=True)

    # canary: golden-table pin replay
    plan_d = {"graph_passes": ["per_request_licm", "fuse_shared_input_linears"],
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
                             "pw_hits", "pw_freeze", "rebmk")}
    except Exception as e:
        import traceback; traceback.print_exc()
        rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
    finally:
        gc.collect(); torch.cuda.empty_cache()
    out["canary"] = rec
    out["verdict"] = {"canary_ok": bool(rec.get("canary_match_29542")),
                      "zero_misses": bool(
                          rec.get("pin_stats", {}).get("misses") == 0)}
    res_path.write_text(json.dumps(out, indent=1))
    print(f"[canary] match={rec.get('canary_match_29542')} "
          f"stats={rec.get('pin_stats')} err={rec.get('error')}",
          flush=True)
    print("VERDICT:", json.dumps(out["verdict"]), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())