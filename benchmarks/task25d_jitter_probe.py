"""Task 25d — root-cause bisection of execution-level numerics jitter that
survives FULL kernel-selection pinning (Task 25c §10.35 phase C: one selection
fingerprint, rebmk=0 misses=0 across 5 installs, yet 5/5 distinct per-obs
bit hashes; inputs verified deterministic via dedicated Generators; zero
atomic ops in any generated inductor kernel).

Bisection design — every phase installs ONE config N>=2 times and compares
per-obs output bit hashes ACROSS those installs:

  x0  INTRA-install: ONE MA+pin install, 3 predicts per obs inside it.
      Arbitration: intra jitter  => runtime state (allocator / cudagraph
      replay / cuBLAS workspace);  intra stable + cross jitter => the
      compile artifact itself differs between installs.
  xb  BASE control pair (reduce-overhead, no pin) — 25c phase D logged only
      summary fields, so base-vs-base_dup bit identity was never recorded;
      this redoes it in-job. Jitter here => system-wide (eager/cuBLAS), not
      MA-specific.
  x1  MA+pin CONTROL pair (t25c golden table, cudagraph on) — reproduce the
      cross-install jitter inside this process.
  x2  max-autotune-no-cudagraphs + pin pair — isolates cudagraph_trees.
  x3  pin with cuBLAS-FILTERED table pair (non-triton choices stripped from
      every slot whose argmin was non-triton; forces the Triton winner for
      the 50x1440@1440x720 mm slot where cuBLAS won) + p50 tax measurement.
      Isolates cuBLAS/cuBLASLt workspace-dependent algorithm heuristics.
  x4  graph_passes=[] + pin pair (table slots for the fused 1440-wide linear
      will MISS by construction — recorded, not an error) — isolates the
      eager LICM / shared-input-fusion region.

x5 arm = run the SAME phases under CUBLAS_WORKSPACE_CONFIG=:4096:8 in a
separate job; a phase that is BIT-JITTER normally but BIT-STABLE under the
env pins the jitter on cuBLAS workspace heuristics globally.

Per-phase verdict: BIT-STABLE / BIT-JITTER<k-distinct>.
Overall (informational): root-cause attribution following the module rules.
Results -> results/task25d_jitter_probe_{tag}.json (persisted per phase).

Env contract: TORCHINDUCTOR_FX_GRAPH_CACHE must be "0" (sbatch sets it) —
fx-cache hits would mask compile-artifact variance and fake determinism.
"""
from __future__ import annotations

import argparse, copy, gc, json, os, statistics, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

ROOT = Path(__file__).resolve().parents[1]
OBS_NAMES = ("A", "B", "C", "D", "E", "F")


def _plan(max_autotune_plan: dict, *, denoise_mode: str = "max-autotune",
          cudagraph: bool = True, passes=None) -> "CompilePlan":
    from ai_compiler.plan import CompilePlan
    d = copy.deepcopy(max_autotune_plan)
    d["denoise"]["mode"] = denoise_mode
    d["denoise"]["cudagraph"] = cudagraph
    if passes is not None:
        d["graph_passes"] = list(passes)
    p = CompilePlan.from_dict(d)
    problems = p.validate()
    assert not problems, f"plan illegal: {problems}"
    return p


def _base_plan_dict() -> dict:
    """Same plan as task25c (the 25b-accepted best system + MA denoise)."""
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


def filter_cublas_choices(table: dict) -> tuple[dict, list]:
    """Strip non-triton choices from every slot whose argmin is non-triton.

    Returns (filtered_table_copy, affected_slot_descriptions). The table dict
    shape is the PersistentCache slot structure:
      choices[op][inputs_key][precision][choice] = ms
    """
    t = copy.deepcopy(table)
    affected = []
    for op, slots in t.get("choices", {}).items():
        for ik, precs in slots.items():
            for prec, choices in precs.items():
                if not choices:
                    continue
                win = min(choices, key=choices.get)
                if not str(win).startswith("triton"):
                    triton_ch = {c: ms for c, ms in choices.items()
                                 if str(c).startswith("triton")}
                    if triton_ch:
                        precs[prec] = triton_ch
                        affected.append(
                            f"{op} {ik[:60]}... dropped {win[:24]} "
                            f"({choices[win]:.5f}ms)")
    return t, affected


def _bit_stability(recs: list) -> dict:
    """Per-obs distinct-bit-hash analysis across installs (None = absent)."""
    bits = {}
    for nm in OBS_NAMES:
        hs = {(r.get("obs_bit_hashes") or {}).get(nm) for r in recs}
        hs.discard(None)
        if hs:
            bits[nm] = sorted(hs)
    return {"per_obs_distinct": {nm: len(v) for nm, v in bits.items()},
            "per_obs_hashes": bits,
            "stable": bool(bits) and all(len(v) == 1 for v in bits.values())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phases", default="xb,xb2,x0,x1,x2,x3,x4")
    ap.add_argument("--table", default=str(
        ROOT / "results" / "autotune_pin_denoise_t25c.json"))
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--tag", default="t25d")
    args = ap.parse_args()
    phases = [p.strip() for p in args.phases.split(",") if p.strip()]

    global torch
    import torch
    assert torch.cuda.is_available(), "GPU node required"
    fx_cache = os.environ.get("TORCHINDUCTOR_FX_GRAPH_CACHE")
    assert fx_cache == "0", (
        "TORCHINDUCTOR_FX_GRAPH_CACHE must be '0'; got "
        f"{fx_cache!r} — fx-cache hits would mask compile variance")
    print(f"hostname: {os.uname().nodename}", flush=True)
    os.system("nvidia-smi --query-gpu=name,driver_version --format=csv,noheader")
    print("torch", torch.__version__, "cuda ok",
          torch.cuda.get_device_capability(0),
          "CUBLAS_WORKSPACE_CONFIG=",
          os.environ.get("CUBLAS_WORKSPACE_CONFIG"), flush=True)
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)

    from p2_multilevel import load_policy
    from run_smolvla import build_batch
    from ai_compiler.autotune_pin import AutotunePin
    from ai_compiler.compiler import execute_plan
    import task25c_pin_probe as t25c
    # run_install lives in the 25c module and touches its module-global
    # `torch` in cleanup (25c's own main injects it); inject here too.
    t25c.torch = torch
    run_install, _bit_hash, OBS_SEEDS = (t25c.run_install, t25c._bit_hash,
                                         t25c.OBS_SEEDS)

    policy = load_policy()
    obs = {}
    for nm, off in OBS_SEEDS.items():
        g = torch.Generator().manual_seed(off)
        obs[nm] = build_batch(policy, "cuda", g, B=1)
    ref = {}
    with torch.inference_mode():
        for nm in sorted(obs):
            b, n = obs[nm]
            ref[nm] = policy.predict_action_chunk(b, noise=n).cpu().clone()

    base_dict = _base_plan_dict()
    table = AutotunePin.load(args.table)
    out = {"protocol": {
               "phase": "task25d_jitter_bisection",
               "table": args.table, "phases": phases,
               "cublas_workspace_config": os.environ.get(
                   "CUBLAS_WORKSPACE_CONFIG"),
               "fx_graph_cache": "0 (forced)",
               "seeds": dict(OBS_SEEDS)},
           "phases": {}}
    res_path = ROOT / "results" / f"task25d_jitter_probe_{args.tag}.json"

    def persist():
        res_path.write_text(json.dumps(out, indent=1))

    def pair(label, plan, tbl, iters=0):
        recs = []
        for i in (1, 2):
            pin = AutotunePin(tbl, mode="pin") if tbl is not None else None
            r = run_install(policy, obs, ref, plan, pin=pin,
                            iters=iters, warmup=args.warmup,
                            label=f"{label}{i}")
            recs.append({k: r.get(k) for k in
                         ("label", "install_s", "p50A", "obs_max_abs",
                          "obs_bit_hashes", "selection_fp", "pin_stats",
                          "finite", "error")})
            ps = r.get("pin_stats") or {}
            print(f"[{label}{i}] fp={r.get('selection_fp')} "
                  f"hits={ps.get('hits')} rebmk={ps.get('rebmk')} "
                  f"misses={ps.get('misses')} p50A={r.get('p50A')} "
                  f"err={r.get('error')}", flush=True)
        stab = _bit_stability(recs)
        out["phases"][label] = {"installs": recs, **stab}
        persist()
        print(f"[{label}] {'BIT-STABLE' if stab['stable'] else 'BIT-JITTER'} "
              f"distinct/obs={stab['per_obs_distinct']}", flush=True)
        return stab

    t0 = time.perf_counter()

    # ---- x0: intra-install repeat stability ------------------------------
    if "x0" in phases:
        plan = _plan(base_dict)
        pin = AutotunePin(table, mode="pin")
        pin.install()
        try:
            with torch.inference_mode():
                _s, _r, cleanup = execute_plan(
                    policy, obs["A"][0], obs["A"][1], plan)
                try:
                    reps = {}
                    for nm in OBS_NAMES:
                        b, n = obs[nm]
                        hs = []
                        for k in range(3):
                            o = policy.predict_action_chunk(b, noise=n).cpu()
                            hs.append(_bit_hash(o))
                        reps[nm] = hs
                    print("[x0] intra-install repeats:",
                          {nm: len(set(h)) for nm, h in reps.items()},
                          flush=True)
                finally:
                    cleanup(); gc.collect(); torch.cuda.empty_cache()
        finally:
            pin.uninstall()
        stab = {"per_obs_distinct": {nm: len(set(h)) for nm, h in reps.items()},
                "per_obs_hashes": reps,
                "stable": all(len(set(h)) == 1 for h in reps.values())}
        out["phases"]["x0_intra"] = stab
        persist()
        print(f"[x0] {'BIT-STABLE' if stab['stable'] else 'BIT-JITTER'} "
              f"intra-install", flush=True)

    # ---- xb: BASE control pair (25c D logged no bit hashes — redo here) ---
    if "xb" in phases:
        pair("xb_base", _plan(base_dict, denoise_mode="reduce-overhead"),
             None)

    # ---- xb2: BASE pair at B=2 (envelope 25c phase F never had) ------------
    if "xb2" in phases:
        from run_smolvla import build_batch as _bb
        obs2, ref2 = {}, {}
        with torch.inference_mode():
            for nm in ("A", "B", "C"):
                g = torch.Generator().manual_seed(OBS_SEEDS[nm])
                obs2[nm] = _bb(policy, "cuda", g, B=2)
            for nm in sorted(obs2):
                b, n = obs2[nm]
                ref2[nm] = policy.predict_action_chunk(b, noise=n).cpu().clone()
        global_obs_backup = (obs, ref)
        obs, ref = obs2, ref2
        try:
            pair("xb2_base_b2",
                 _plan(base_dict, denoise_mode="reduce-overhead"), None)
        finally:
            obs, ref = global_obs_backup

    # ---- x1: MA+pin control pair ------------------------------------------
    if "x1" in phases:
        pair("x1_ma_pin", _plan(base_dict), table)

    # ---- x2: no-cudagraphs pair -------------------------------------------
    if "x2" in phases:
        pair("x2_no_cg", _plan(base_dict, denoise_mode="max-autotune-no-cudagraphs",
                               cudagraph=False), table)

    # ---- x3: cuBLAS-filtered table pair (+ tax) ----------------------------
    if "x3" in phases:
        ft, affected = filter_cublas_choices(table)
        fpath = ROOT / "results" / f"autotune_pin_denoise_{args.tag}_nocublas.json"
        AutotunePin.save(ft, fpath)
        out["phases"].setdefault("x3_meta", {})["filtered_slots"] = affected
        out["phases"]["x3_meta"]["table_path"] = str(fpath)
        persist()
        print("[x3] filtered slots:", affected, flush=True)
        ftbl = AutotunePin.load(fpath)
        pair("x3_nocublas", _plan(base_dict), ftbl, iters=args.iters)

    # ---- x4: no graph passes pair ------------------------------------------
    if "x4" in phases:
        pair("x4_no_passes", _plan(base_dict, passes=[]), table)

    # ---- summary -----------------------------------------------------------
    summ = {}
    for k, v in out["phases"].items():
        if isinstance(v, dict) and "stable" in v:
            summ[k] = "BIT-STABLE" if v["stable"] else "BIT-JITTER"
    verdict = {"per_phase": summ, "wall_s": round(time.perf_counter() - t0, 1)}
    # attribution rules (informational)
    x0s = summ.get("x0_intra")
    x1j = summ.get("x1_ma_pin") == "BIT-JITTER"
    if summ.get("xb_base") == "BIT-JITTER":
        verdict["attribution"] = ("BASE jitters too — system-wide "
                                  "(eager/cuBLAS), not MA-specific")
    elif x1j and x0s == "BIT-JITTER":
        verdict["attribution"] = "runtime-state (intra-install jitter)"
    elif x1j and summ.get("x2_no_cg") == "BIT-STABLE":
        verdict["attribution"] = "cudagraph_trees interaction"
    elif x1j and summ.get("x3_nocublas") == "BIT-STABLE":
        verdict["attribution"] = "cuBLAS choice in graph (filter fixes)"
    elif x1j:
        verdict["attribution"] = ("cross-install compile-artifact variance; "
                                  "cg/cuBLAS/eager-passes filters did NOT fix")
    else:
        verdict["attribution"] = "no jitter reproduced (x1 stable)"
    out["verdict"] = verdict
    persist()
    print("VERDICT:", json.dumps(verdict), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())