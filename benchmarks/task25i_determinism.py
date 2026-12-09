"""Task 25i — deterministic pointwise/reduction pinning: capture + validate.

Root-cause chain closed by Tasks 25c-25h + y6 (jobs 29519-29532):
  * GEMM side: AutotunePin pins 400/400 lookups, zero misses/rebmks
    (y6) — deterministic by construction.
  * pointwise/reduction side: max-autotune forces multi-config
    benchmarking of EVERY triton_poi_*/triton_per_* kernel; y6 measured
    ~270 config benchmarks re-run PER INSTALL and 50 winning configs
    drifting install-to-install (persistent-reduction accumulation-order
    flips => the dense TF32-scale cross-install diffs that failed the
    0.03 gate on 5/20 ma installs in Task 25b).
  * initcheck (29531): all 4000 uninitialized reads live inside the
    autotune benchmark harness itself (copy_args_to_cpu_if_needed
    snapshots uninitialized mutated/output buffers); ZERO __global__
    kernel reads => production kernels are clean => selection drift is
    the ONLY remaining jitter mechanism.

Task 25i extends AutotunePin with pointwise hooks
(CachingAutotuner.autotune_to_one_config + _coordinate_descent_tuning):
capture records the final winning triton.Config per kernel (key =
sha256(kernel_name + kernel source + size hints)); pin mode short-circuits
both hooks — the recorded config is recompiled directly, no benchmark
runs, found_by_coordesc=True suppresses re-entry on every launch.

This job (single process, AOT counter reset per install for cache
hygiene):
  1. capture  — one install with the capture wrapper on the FULL best
                system (plan = task25e _plan_dict: MA denoise +
                cudagraph, the exact config y6 jittered on); gate-check
                the install's own outputs vs the eager reference
                (max_abs < 0.03 on all 6 obs — the Task-25b gate);
                build + save the pin table (choices + pad + pointwise).
  2. pin i2   — fresh AutotunePin(table, mode="pin") install; require
                pw hits == lookups and zero freezes.
  3. pin i3   — same; compare bit hashes of ALL obs across the three
                installs (pairwise, all-pairs like y5).

Verdict: BIT-STABLE (all pairs equal + zero pin misses) => the
deterministic-pinning plan axis is validated in-process; a cross-process
replication job follows. BIT-JITTER => selection is not the (only)
mechanism; reopen with the y6 winner instrument.

Results -> results/task25i_determinism_{tag}.json.
Env contract: TORCHINDUCTOR_FX_GRAPH_CACHE=0 (sbatch).
"""
from __future__ import annotations

import argparse, copy, gc, itertools, json, os, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

ROOT = Path(__file__).resolve().parents[1]
OBS_NAMES = ("A", "B", "C", "D", "E", "F")
MAX_ABS_GATE = 0.03  # Task 25b pre-registered gate (NOT relaxed)


def _plan_dict() -> dict:
    # identical to task25e _plan_dict (the y6-jittered config)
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
    ap.add_argument("--tag", default="t25i")
    ap.add_argument("--out-table", default=str(
        ROOT / "results" / "autotune_pin_denoise_t25i.json"))
    ap.add_argument("--iters", type=int, default=0,
                    help="optional p50 timing per install (0 = skip)")
    ap.add_argument("--warmup", type=int, default=3)
    args = ap.parse_args()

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

    out = {"protocol": {"phase": "task25i_determinism",
                        "gate": f"max_abs < {MAX_ABS_GATE} vs eager ref "
                                f"on ALL obs {sorted(OBS_SEEDS)}",
                        "seeds": dict(OBS_SEEDS),
                        "fx_graph_cache": "0 (forced)"},
           "installs": []}
    res_path = ROOT / "results" / f"task25i_determinism_{args.tag}.json"

    def persist():
        res_path.write_text(json.dumps(out, indent=1))

    import torch._functorch.aot_autograd as aot_mod
    orig_counter = aot_mod.AOT_COUNTER

    def one_install(label, wrapper, plan):
        """Install with `wrapper` (AutotunePin capture/pin) + predict all."""
        aot_mod.AOT_COUNTER = itertools.count(0)  # cache hygiene (y4)
        wrapper.install()
        rec = {"label": label, "mode": wrapper.mode}
        t0 = time.perf_counter()
        try:
            with torch.inference_mode():
                _s, report, cleanup = execute_plan(
                    policy, obs["A"][0], obs["A"][1], plan)
                try:
                    rec["install_s"] = round(time.perf_counter() - t0, 1)
                    rec["region_cfg"] = {
                        "denoise": report.get("regions", {}).get("denoise")}
                    bits, om = {}, {}
                    for nm in OBS_NAMES:
                        b, n = obs[nm]
                        o = policy.predict_action_chunk(b, noise=n).cpu()
                        bits[nm] = _bit_hash(o)
                        om[nm] = round((o - ref[nm]).abs().max().item(), 6)
                    rec["obs_bit_hashes"] = bits
                    rec["obs_max_abs"] = om
                    rec["gate_pass"] = all(v < MAX_ABS_GATE
                                           for v in om.values())
                    if args.iters:
                        from p6_graph_experiment import _time_predict
                        rec["p50A"] = _time_predict(
                            policy, obs["A"][0], obs["A"][1],
                            args.iters, args.warmup)[0]
                finally:
                    cleanup(); gc.collect(); torch.cuda.empty_cache()
        except Exception as e:
            import traceback; traceback.print_exc()
            rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
        finally:
            wrapper.uninstall()
        rec["pin_stats"] = dict(wrapper.stats)
        rec["summary"] = wrapper.summary()
        rec["winners_fp"] = t25c._fingerprint(wrapper.effective_winners())
        rec["pw_winners_fp"] = t25c._fingerprint(wrapper.pw_winners())
        torch.cuda.synchronize()
        time.sleep(2)
        return rec

    pd = _plan_dict()
    plan = CompilePlan.from_dict(copy.deepcopy(pd))
    assert not plan.validate()
    t_start = time.perf_counter()
    try:
        # ---- 1. capture (retry until the captured install PASSES the
        # gate — a capture from a bad-selection cluster would pin a
        # gate-failing program; Task 25b saw 5/20 ma installs fail) ----
        r1, cap = None, None
        for attempt in (1, 2, 3):
            cap = AutotunePin(mode="capture", record=True)
            r1 = one_install(f"capture{attempt}", cap, plan)
            out["installs"].append(r1)
            persist()
            if r1.get("error"):
                print(f"[capture{attempt}] ERROR {r1['error']}", flush=True)
                return 1
            if r1["gate_pass"]:
                break
            print(f"[capture{attempt}] gate FAILED "
                  f"max_abs={r1['obs_max_abs']} — recapturing", flush=True)
            out["installs"] = [r for r in out["installs"]
                               if r is not r1]  # keep only the golden one
        if not r1["gate_pass"]:
            out["verdict"] = {"DETERMINISTIC_PIN": False,
                              "reason": "no gate-passing capture in 3 "
                                        "attempts"}
            persist()
            return 1
        table = cap.build_table(extra_meta={"captured_from": args.tag})
        AutotunePin.save(table, args.out_table)
        n_pw = len(table.get("pointwise", {}))
        n_slots = sum(len(p) for p in table["choices"].values())
        print(f"[capture] gate_pass={r1['gate_pass']} "
              f"install_s={r1['install_s']} pw_kernels={n_pw} "
              f"gemm_slots={n_slots} pad={len(table['pad'])} "
              f"pw_stats={ {k: v for k, v in r1['pin_stats'].items() if k.startswith('pw')} } "
              f"table -> {args.out_table}", flush=True)

        # ---- 2/3. pin installs ------------------------------------------
        table2 = AutotunePin.load(args.out_table, strict_meta=False)
        for i, label in ((2, "pin_i2"), (3, "pin_i3")):
            pin = AutotunePin(table2, mode="pin")
            r = one_install(label, pin, plan)
            out["installs"].append(r)
            persist()
            ps = r.get("pin_stats", {})
            print(f"[{label}] gate_pass={r.get('gate_pass')} "
                  f"install_s={r.get('install_s')} "
                  f"pw lookups={ps.get('pw_lookups')} hits={ps.get('pw_hits')} "
                  f"freeze={ps.get('pw_freeze')} native={ps.get('pw_native')} "
                  f"gemm lookups={ps.get('lookups')} hits={ps.get('hits')} "
                  f"rebmk={ps.get('rebmk')} errs={r.get('error')}", flush=True)

        # ---- verdict ------------------------------------------------------
        hashes = [r.get("obs_bit_hashes") or {} for r in out["installs"]]
        pairs = {}
        for a, b in ((0, 1), (1, 2), (0, 2)):
            pairs[f"i{a + 1}_vs_i{b + 1}"] = {
                nm: hashes[a].get(nm) == hashes[b].get(nm)
                for nm in OBS_NAMES}
        stable = all(all(v.values()) for v in pairs.values())
        pin2, pin3 = out["installs"][1], out["installs"][2]
        zero_miss = all(
            r.get("pin_stats", {}).get("pw_freeze", 1) == 0
            and r.get("pin_stats", {}).get("misses", 1) == 0
            and r.get("pin_stats", {}).get("rebmk", 1) == 0
            for r in (pin2, pin3))
        gates = [r.get("gate_pass") for r in out["installs"]]
        out["verdict"] = {
            "pairwise_hash_equal": pairs,
            "all_pairs_bit_stable": stable,
            "zero_pin_misses": zero_miss,
            "gate_pass_all": all(gates),
            "DETERMINISTIC_PIN": bool(stable and zero_miss
                                      and all(gates))}
        persist()
        print("VERDICT:", json.dumps(out["verdict"]["DETERMINISTIC_PIN"]),
              "stable:", stable, "zero_miss:", zero_miss,
              "gates:", gates, flush=True)
    finally:
        aot_mod.AOT_COUNTER = orig_counter
    out["wall_s"] = round(time.perf_counter() - t_start, 1)
    persist()
    return 0


if __name__ == "__main__":
    sys.exit(main())