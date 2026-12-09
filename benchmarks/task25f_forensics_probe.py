"""Task 25f — output forensics for the max-autotune cross-install jitter.

State of the bisection after 25c/25d/25e (jobs 29507/29509/29510):
  DEAD: inputs (dedicated Generators), selection drift (pin: one fp,
  rebmk=0 misses=0), atomics in generated code (grep=0), fusion benchmark
  drift (.kernel_perf replay; module sources differ ONLY in the AOT-ID
  comment — a debug counter, no runtime effect), cuBLAS in graph (25e y3
  TRITON-only backends still jitters), cudagraph_trees (25e y2 true
  max-autotune-no-cudagraphs still jitters), eager region (base stable),
  intra-install runtime state (25d x0: 3 repeats bit-identical).
  ALIVE: (a) uninitialized/OOB reads in or around the Triton template
  kernels — pool garbage differs across installs, stable within one;
  (b) per-install Triton cubin specialization differences with different
  math (unlikely but unproven).
  Magnitude constraint: max_abs-vs-ref varies 0.0005-0.003 across
  installs => the cross-install output delta is TF32-noise-scale, NOT
  ULP-scale — some elements genuinely compute differently.

Phases:
  z1  two MA+pin installs; save FULL outputs per obs; forensic diff:
      n_diff_elems, max/mean |delta|, top differing indices, and which
      ref element drives max_abs per install.
  z2  per-step trajectory: spy-wrap model.denoise_step after execute_plan;
      hash + max|delta| per (obs, step) across the two installs => the
      FIRST diverging step localizes the jitter to a denoise step (or
      proves it originates before step 0 / after the last step).
  z3  garbage sensitivity: install -> predict obs-A -> churn the caching
      allocator with known fill patterns -> install -> predict obs-A.
      Informational: if the obs-A hash changes with forced garbage while
      the program is identical, pool-content sensitivity is confirmed.

Results -> results/task25f_forensics_probe_{tag}.json; full tensors and
per-step hashes under $FLOWSPEC_ARTIFACTS/task25f/.
Env contract: TORCHINDUCTOR_FX_GRAPH_CACHE=0 (sbatch).
"""
from __future__ import annotations

import argparse, copy, gc, json, os, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

ROOT = Path(__file__).resolve().parents[1]
OBS_NAMES = ("A", "B", "C", "D", "E", "F")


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phases", default="z1,z2,z3")
    ap.add_argument("--table", default=str(
        ROOT / "results" / "autotune_pin_denoise_t25c.json"))
    ap.add_argument("--tag", default="t25f")
    args = ap.parse_args()
    phases = [p.strip() for p in args.phases.split(",") if p.strip()]

    global torch
    import torch
    assert torch.cuda.is_available(), "GPU node required"
    assert os.environ.get("TORCHINDUCTOR_FX_GRAPH_CACHE") == "0"
    print(f"hostname: {os.uname().nodename}", flush=True)
    os.system("nvidia-smi --query-gpu=name,driver_version --format=csv,noheader")
    print("torch", torch.__version__, flush=True)
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)

    from p2_multilevel import load_policy
    from run_smolvla import build_batch
    from ai_compiler.autotune_pin import AutotunePin
    from ai_compiler.compiler import execute_plan
    from ai_compiler.plan import CompilePlan
    import task25c_pin_probe as t25c
    t25c.torch = torch
    _bit_hash, OBS_SEEDS = t25c._bit_hash, t25c.OBS_SEEDS

    art = Path(os.environ.get(
        "FLOWSPEC_ARTIFACTS", "/cluster/data/users/yjy/FlowSpec/artifacts")
    ) / "task25f" / args.tag
    art.mkdir(parents=True, exist_ok=True)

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

    table = AutotunePin.load(args.table)
    plan = CompilePlan.from_dict(_plan_dict())
    assert not plan.validate()
    out = {"protocol": {"phase": "task25f_forensics", "table": args.table,
                        "phases": phases, "artifacts": str(art)},
           "phases": {}}
    res_path = ROOT / "results" / f"task25f_forensics_probe_{args.tag}.json"

    def persist():
        res_path.write_text(json.dumps(out, indent=1, default=str))

    def install_and_predict(label, *, spy_steps=False, obs_subset=None):
        """One MA+pin install; returns {obs: tensor(cpu)} + step hashes."""
        pin = AutotunePin(table, mode="pin")
        pin.install()
        result, step_hashes = {}, {}
        try:
            with torch.inference_mode():
                _s, report, cleanup = execute_plan(
                    policy, obs["A"][0], obs["A"][1], plan)
                spy = None
                if spy_steps:
                    saved = []
                    orig_step = policy.model.denoise_step

                    def spy(*a, __o=orig_step, **k):
                        o = __o(*a, **k)
                        saved.append(o.detach())
                        return o
                    spy = spy
                    policy.model.denoise_step = spy
                try:
                    for nm in sorted(obs_subset or OBS_NAMES):
                        b, n = obs[nm]
                        o = policy.predict_action_chunk(b, noise=n)
                        result[nm] = o.detach().cpu().clone()
                        if spy_steps:
                            k = len(saved)
                            for i, st in enumerate(saved):
                                step_hashes[f"{nm}#{i}"] = _bit_hash(
                                    st.cpu())
                            saved.clear()
                finally:
                    if spy is not None:
                        policy.model.denoise_step = orig_step
                    cleanup(); gc.collect(); torch.cuda.empty_cache()
        finally:
            pin.uninstall()
        return result, step_hashes, dict(pin.stats)

    def forensics(o1, o2, r):
        d = (o1 - o2).abs()
        flat = d.flatten()
        nz = int((flat > 0).sum().item())
        top = torch.topk(flat, min(5, flat.numel()))
        return {"n_diff_elems": nz, "n_elems": flat.numel(),
                "max_abs_delta": round(d.max().item(), 8),
                "mean_abs_delta": round(d.mean().item(), 10),
                "top_deltas": [[round(v, 8), int(i)]
                               for v, i in zip(top.values.tolist(),
                                               top.indices.tolist())]}

    t0 = time.perf_counter()

    # ---- z1+z2 combined: two installs with full outputs + step spy -------
    if "z1" in phases or "z2" in phases:
        r1, s1, st1 = install_and_predict("i1", spy_steps=("z2" in phases))
        torch.save({nm: t for nm, t in r1.items()}, art / "install1.pt")
        r2, s2, st2 = install_and_predict("i2", spy_steps=("z2" in phases))
        torch.save({nm: t for nm, t in r2.items()}, art / "install2.pt")
        z1 = {}
        for nm in OBS_NAMES:
            f = forensics(r1[nm], r2[nm], ref[nm])
            f["max_abs_vs_ref_i1"] = round(
                (r1[nm] - ref[nm]).abs().max().item(), 6)
            f["max_abs_vs_ref_i2"] = round(
                (r2[nm] - ref[nm]).abs().max().item(), 6)
            z1[nm] = f
            print(f"[z1 {nm}] n_diff={f['n_diff_elems']}/{f['n_elems']} "
                  f"maxΔ={f['max_abs_delta']} meanΔ={f['mean_abs_delta']} "
                  f"vsref {f['max_abs_vs_ref_i1']}/{f['max_abs_vs_ref_i2']}",
                  flush=True)
        out["phases"]["z1_output_forensics"] = {"per_obs": z1,
                                                "pin_stats": [st1, st2]}
        if "z2" in phases:
            common = sorted(set(s1) & set(s2))
            traj = {k: {"equal": s1[k] == s2[k],
                        "h1": s1[k], "h2": s2[k]} for k in common}
            first_diff = next((k for k in
                               [f"A#{i}" for i in range(64)] if k in traj
                               and not traj[k]["equal"]), None)
            out["phases"]["z2_step_trajectory"] = {
                "n_steps_captured_i1": len(s1), "n_steps_captured_i2": len(s2),
                "first_diverging": first_diff,
                "per_step": traj}
            persist()
            print(f"[z2] steps i1={len(s1)} i2={len(s2)} "
                  f"first_diverging={first_diff}", flush=True)
        persist()

    # ---- z3: garbage sensitivity ------------------------------------------
    if "z3" in phases:
        r1, _, _ = install_and_predict("g1", obs_subset=("A",))
        h1 = _bit_hash(r1["A"])
        # churn the caching allocator with known patterns, then free
        pats = []
        for val in (0.0, 1.0, -1.0, 1e-3):
            pats.append(torch.full((64 * 1024 * 1024,), val,
                                   device="cuda", dtype=torch.float32))
        del pats
        gc.collect(); torch.cuda.empty_cache()
        r2, _, _ = install_and_predict("g2", obs_subset=("A",))
        h2 = _bit_hash(r2["A"])
        # churn with a different pattern and run a third time
        pats = [torch.full((64 * 1024 * 1024,), 7.0, device="cuda",
                           dtype=torch.float32) for _ in range(4)]
        del pats
        gc.collect(); torch.cuda.empty_cache()
        r3, _, _ = install_and_predict("g3", obs_subset=("A",))
        h3 = _bit_hash(r3["A"])
        out["phases"]["z3_garbage_sensitivity"] = {
            "hashes": {"g1": h1, "g2_after_churn": h2, "g3_after_churn2": h3},
            "g1_eq_g2": h1 == h2, "g2_eq_g3": h2 == h3}
        persist()
        print(f"[z3] g1={h1} g2={h2} g3={h3} "
              f"(g1==g2: {h1 == h2}, g2==g3: {h2 == h3})", flush=True)

    out["verdict"] = {"wall_s": round(time.perf_counter() - t0, 1)}
    persist()
    print("VERDICT:", json.dumps(out["verdict"]), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())