"""Task 25e — structure-drift vs runtime-state arbitration for the
max-autotune execution jitter that survives full kernel-selection pinning
(Task 25c §10.35: 5/5 distinct bit hashes under one fingerprint; Task 25d
job 29509: x0 intra-install BIT-STABLE, xb/xb2 base BIT-STABLE (B=1/B=2),
x1 MA+pin control BIT-JITTER; x2/x4 in 29509 were INVALID isolations —
the IR-path mode whitelist silently downgraded no-cudagraphs to "default"
(fixed in 25e) and the passes=[] plan fell to the dynamo path which forces
reduce-overhead under cudagraph).

Key inference so far: the BASE system runs cuBLAS on the SAME M=50 shapes
and is bit-stable => plain cuBLAS calls are deterministic here; the jitter
is specific to the max-autotune COMPILED denoise graph.

Phases (each: 2 installs of ONE config; per-obs bit hashes across installs):

  y1  MA+pin control pair + CODE-CACHE SET DIFF. Snapshot = set of all
      relative file paths under TORCHINDUCTOR_CACHE_DIR after each install
      (inductor names kernel modules by CONTENT hash => S2\\S1 = kernel
      sources that exist only after install 2 = direct compile-artifact
      drift evidence; empty => identical kernel sets).
  y2  TRUE no-cudagraphs max-autotune pair (mode=max-autotune-no-cudagraphs,
      denoise.cudagraph=False; IR path keeps the mode after the 25d whitelist
      fix) + set diff. Stable => cudagraph_trees interaction; jitter => the
      MA compilation itself.
  y3  TRITON-only gemm backends pair: runtime patch
      torch._inductor.config.max_autotune_gemm_backends="TRITON" (read at
      lowering time by use_aten_gemm_kernels) => cuBLAS candidates never
      generated; the golden table's timing dicts are supersets => expected
      zero rebmk; winners of the 5 cuBLAS slots switch to best Triton.
      + set diff + p50 (determinism tax).

Every install records the ACTUAL compile region config from the execute_plan
report (lesson of 29509: never trust the plan value, verify what ran).

Verdict per phase: BIT-STABLE / BIT-JITTER + structure_drift (bool, |S2\\S1|).
Results -> results/task25e_structure_probe_{tag}.json (persisted per phase).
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


def _code_cache_snapshot(cache_root: Path) -> set:
    skip_suffixes = (".tmp", ".lock")
    out = set()
    for p in cache_root.rglob("*"):
        if p.is_file() and not p.name.endswith(skip_suffixes):
            out.add(str(p.relative_to(cache_root)))
    return out


def _new_kernel_names(cache_root: Path, rel_paths: set, limit: int = 24) -> list:
    """First meaningful line of newly-appeared files (kernel identity)."""
    names = []
    for rel in sorted(rel_paths)[:limit]:
        p = cache_root / rel
        try:
            with open(p, "r", errors="replace") as f:
                for line in f:
                    ls = line.strip()
                    if ls.startswith("def ") or ls.startswith("@triton") \
                            or ls.startswith("def call"):
                        names.append(f"{rel}: {ls[:90]}")
                        break
        except OSError:
            names.append(f"{rel}: <unreadable>")
    return names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phases", default="y1,y2,y3")
    ap.add_argument("--table", default=str(
        ROOT / "results" / "autotune_pin_denoise_t25c.json"))
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--tag", default="t25e")
    ap.add_argument("--backends", default="TRITON",
                    help="y3: value for max_autotune_gemm_backends "
                         "(TRITON isolates triton GEMM templates; ATEN "
                         "isolates cuBLAS; the pin table's timing dicts "
                         "are supersets of either live candidate set)")
    args = ap.parse_args()
    phases = [p.strip() for p in args.phases.split(",") if p.strip()]

    global torch
    import torch
    assert torch.cuda.is_available(), "GPU node required"
    assert os.environ.get("TORCHINDUCTOR_FX_GRAPH_CACHE") == "0", \
        "TORCHINDUCTOR_FX_GRAPH_CACHE must be '0'"
    print(f"hostname: {os.uname().nodename}", flush=True)
    os.system("nvidia-smi --query-gpu=name,driver_version --format=csv,noheader")
    print("torch", torch.__version__, "cuda ok",
          torch.cuda.get_device_capability(0), flush=True)
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)

    from p2_multilevel import load_policy
    from run_smolvla import build_batch
    from ai_compiler.autotune_pin import AutotunePin
    from ai_compiler.compiler import execute_plan
    from ai_compiler.plan import CompilePlan
    import task25c_pin_probe as t25c
    t25c.torch = torch  # run_install cleanup touches the 25c module global
    _bit_hash, OBS_SEEDS = t25c._bit_hash, t25c.OBS_SEEDS

    cache_root = Path(os.environ.get(
        "TORCHINDUCTOR_CACHE_DIR",
        "/cluster/data/users/yjy/FlowSpec/cache/inductor"))
    print("code cache root:", cache_root, flush=True)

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
    out = {"protocol": {"phase": "task25e_structure_probe",
                        "table": args.table, "phases": phases,
                        "cache_root": str(cache_root),
                        "seeds": dict(OBS_SEEDS)},
           "phases": {}}
    res_path = ROOT / "results" / f"task25e_structure_probe_{args.tag}.json"

    def persist():
        res_path.write_text(json.dumps(out, indent=1))

    def one_install(label, plan, *, pin_on=True, iters=0, pre=None):
        """Install + predict-all-obs; returns record with bits + region cfg."""
        pin = AutotunePin(table, mode="pin") if pin_on else None
        if pin:
            pin.install()
        if pre:
            pre()
        rec = {"label": label}
        t0 = time.perf_counter()
        try:
            with torch.inference_mode():
                _s, report, cleanup = execute_plan(
                    policy, obs["A"][0], obs["A"][1], plan)
                try:
                    rec["install_s"] = round(time.perf_counter() - t0, 1)
                    rec["region_cfg"] = {
                        "denoise": report.get("regions", {}).get("denoise"),
                        "fingerprint": str(report.get("fingerprint")
                                           or report.get("plan_fingerprint")
                                           )[:32]}
                    bits, om = {}, {}
                    for nm in OBS_NAMES:
                        b, n = obs[nm]
                        o = policy.predict_action_chunk(b, noise=n).cpu()
                        bits[nm] = _bit_hash(o)
                        if nm in ref:
                            om[nm] = round((o - ref[nm]).abs().max().item(), 6)
                    rec["obs_bit_hashes"] = bits
                    rec["obs_max_abs"] = om
                    if iters:
                        from p6_graph_experiment import _time_predict
                        rec["p50A"] = _time_predict(
                            policy, obs["A"][0], obs["A"][1],
                            iters, args.warmup)[0]
                finally:
                    cleanup(); gc.collect(); torch.cuda.empty_cache()
        except Exception as e:
            import traceback; traceback.print_exc()
            rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
        finally:
            if pin:
                pin.uninstall()
        if pin:
            rec["pin_stats"] = dict(pin.stats)
            rec["selection_fp"] = t25c._fingerprint(pin.effective_winners())
        torch.cuda.synchronize()
        time.sleep(3)  # let async code-cache writes land before snapshot
        return rec

    def phase(label, plan, *, iters=0, pre=None):
        s1 = _code_cache_snapshot(cache_root)
        r1 = one_install(f"{label}1", plan, iters=iters, pre=pre)
        s2 = _code_cache_snapshot(cache_root)
        r2 = one_install(f"{label}2", plan, iters=iters, pre=pre)
        s3 = _code_cache_snapshot(cache_root)
        new2, new3 = s2 - s1, s3 - s2
        bits = {nm: sorted({r1.get("obs_bit_hashes", {}).get(nm),
                            r2.get("obs_bit_hashes", {}).get(nm)} - {None})
                for nm in OBS_NAMES}
        stable = bool(bits) and all(len(v) == 1 for v in bits.values())
        rec = {"installs": [r1, r2],
               "snapshot_sizes": [len(s1), len(s2), len(s3)],
               "new_files_after_install2": sorted(new2)[:40],
               "new_files_after_install3": sorted(new3)[:40],
               "n_new_after_i2": len(new2), "n_new_after_i3": len(new3),
               "new_kernel_identities": _new_kernel_names(cache_root, new2),
               "per_obs_distinct": {nm: len(v) for nm, v in bits.items()},
               "stable": stable}
        out["phases"][label] = rec
        persist()
        print(f"[{label}] {'BIT-STABLE' if stable else 'BIT-JITTER'} "
              f"new-files i2={len(new2)} i3={len(new3)} "
              f"regions={r1.get('region_cfg', {}).get('denoise')} "
              f"errs={[r.get('error') for r in (r1, r2)]}", flush=True)
        return rec

    t0 = time.perf_counter()
    pd = _plan_dict()

    if "y1" in phases:
        p = CompilePlan.from_dict(copy.deepcopy(pd))
        assert not p.validate()
        phase("y1_ma_pin", p)

    if "y2" in phases:
        d = copy.deepcopy(pd)
        d["denoise"]["mode"] = "max-autotune-no-cudagraphs"
        d["denoise"]["cudagraph"] = False
        p = CompilePlan.from_dict(d)
        assert not p.validate()
        phase("y2_no_cg", p)

    if "y3" in phases:
        import torch._inductor.config as icfg
        old = icfg.max_autotune_gemm_backends
        icfg.max_autotune_gemm_backends = args.backends
        try:
            p = CompilePlan.from_dict(copy.deepcopy(pd))
            assert not p.validate()
            phase(f"y3_{args.backends.lower()}_only", p, iters=args.iters)
        finally:
            icfg.max_autotune_gemm_backends = old

    if "y4" in phases:
        # AOT-counter-reset hypothesis (leading): the generated module
        # header embeds "# AOT ID: [N_graph]" with N = process-global
        # torch._functorch.aot_autograd.AOT_COUNTER (aot_autograd.py
        # next(AOT_COUNTER)); module content-hash => module FILENAME =>
        # AutotuneCache._prepare_key input (.best_config key). A drifting
        # counter therefore invalidates the pointwise/reduction autotune
        # cache EVERY install => fresh benchmarks => timing-noise winner
        # flips => different reduction configs => dense TF32-scale diffs.
        # Evidence: ATEN-only+pin (29520, GEMM selection deterministic by
        # construction) still BIT-JITTER with ~54 new pointwise/
        # persistent_reduction modules per install; 84 fresh .best_config
        # files written in 3h of probe jobs. Reset the counter before each
        # install => identical module content across installs => code-cache
        # hits + .best_config replay => prediction: BIT-STABLE, ~0 new
        # files, install time collapses (no recompiles).
        import itertools
        import torch._functorch.aot_autograd as aot_mod
        orig_counter = aot_mod.AOT_COUNTER

        def _reset():
            aot_mod.AOT_COUNTER = itertools.count(0)

        try:
            p = CompilePlan.from_dict(copy.deepcopy(pd))
            assert not p.validate()
            phase("y4_aot_reset", p, iters=args.iters, pre=_reset)
        finally:
            aot_mod.AOT_COUNTER = orig_counter

    if "y5" in phases:
        # y4 follow-up (discriminator): 3 installs, AOT reset each.
        # y4 showed install2 vs install3 module content IDENTICAL (0 new
        # files) while install1 vs install2 differed in exactly 2 kernels
        # (1 triton template + 1 persistent_reduction) and jitters.
        #   * i2==i3 hashes AND i1!=i2 => residual jitter is SELECTION-
        #     driven (those 2 flips); stabilize the counter fully.
        #   * i2!=i3 with identical content => selection exonerated;
        #     numerics depend on pool contents => uninitialized reads.
        import itertools
        import torch._functorch.aot_autograd as aot_mod
        orig_counter = aot_mod.AOT_COUNTER

        def _reset5():
            aot_mod.AOT_COUNTER = itertools.count(0)

        try:
            p = CompilePlan.from_dict(copy.deepcopy(pd))
            assert not p.validate()
            recs = [one_install(f"y5_{i}", p, pre=_reset5)
                    for i in (1, 2, 3)]
            hashes = [r.get("obs_bit_hashes") or {} for r in recs]
            pairs = {}
            for a, b in ((0, 1), (1, 2), (0, 2)):
                pairs[f"i{a + 1}_vs_i{b + 1}"] = {
                    nm: hashes[a].get(nm) == hashes[b].get(nm)
                    for nm in OBS_NAMES}
            out["phases"]["y5_three_install"] = {
                "installs": recs,
                "pairwise_hash_equal": pairs,
                "i1_eq_i2_all": all(pairs["i1_vs_i2"].values()),
                "i2_eq_i3_all": all(pairs["i2_vs_i3"].values()),
                "i1_eq_i3_all": all(pairs["i1_vs_i3"].values())}
            persist()
            print(f"[y5] i1==i2:{out['phases']['y5_three_install']['i1_eq_i2_all']}"
                  f" i2==i3:{out['phases']['y5_three_install']['i2_eq_i3_all']}"
                  f" i1==i3:{out['phases']['y5_three_install']['i1_eq_i3_all']}"
                  f" errs={[r.get('error') for r in recs]}", flush=True)
        finally:
            aot_mod.AOT_COUNTER = orig_counter

    if "y6" in phases:
        # y5 follow-up — initcheck verdict reframes the jitter. Job 29531
        # (compute-sanitizer 12.9.79, full 506k-line log): ALL 4000 uninit
        # accesses are cudaMemcpy SOURCES inside the autotune BENCHMARK
        # HARNESS itself — coordinate_descent_tuning -> bench ->
        # copy_args_to_cpu_if_needed -> maybe_copy snapshots MUTATED args
        # (uninitialized empty output buffers, e.g. fp32 (16000,) = 50x5x64
        # expert-RoPE half) BEFORE reset_to_zero_args. ZERO __global__
        # kernel reads => production kernels never read garbage => the
        # cross-install jitter cannot be pool-content contamination; it
        # must be autotune SELECTION drift (timing-noise config flips on
        # the pointwise/reduction side that pin does not cover).
        # y6 = y5 (3 installs, AOT reset) + autotune-activity instrument:
        #   * check_autotune_cache: cache state counts (hit/miss)
        #   * CachingAutotuner.bench / benchmark_all_configs: benchmark
        #     call counts, attributed by kernel_name
        #   * _coordinate_descent_tuning: winning config per kernel
        # Verdict: winners IDENTICAL across installs => selection
        # exonerated (deeper execution nondeterminism — would contradict
        # the clean-kernel finding); winners DIFFER => selection noise
        # confirmed => deterministic pinning must extend to pointwise.
        import collections
        import itertools
        import torch._functorch.aot_autograd as aot_mod
        import torch._inductor.runtime.triton_heuristics as th
        orig_counter = aot_mod.AOT_COUNTER
        ACT = {"counters": collections.Counter(), "bench_by_kernel": {},
               "winners": []}

        def _reset6():
            aot_mod.AOT_COUNTER = itertools.count(0)
            ACT["counters"] = collections.Counter()
            ACT["bench_by_kernel"] = {}
            ACT["winners"] = []

        _orig_check = th.check_autotune_cache

        def _check(*a, **k):
            configs, cache, info = _orig_check(*a, **k)
            ACT["counters"]["cache_"
                           + str(info.get("autotune_cache_state"))] += 1
            return configs, cache, info

        _orig_bench = th.CachingAutotuner.bench

        def _bench(self, launcher, *args, **k):
            ACT["counters"]["bench"] += 1
            kn = str(self.inductor_meta.get("kernel_name", "?"))
            ACT["bench_by_kernel"][kn] = \
                ACT["bench_by_kernel"].get(kn, 0) + 1
            return _orig_bench(self, launcher, *args, **k)

        _orig_bac = th.CachingAutotuner.benchmark_all_configs

        def _bac(self, *args, **k):
            ACT["counters"]["greedy_all_configs"] += 1
            return _bac_orig(self, *args, **k)

        _bac_orig = _orig_bac
        _orig_cdt = th.CachingAutotuner._coordinate_descent_tuning

        def _cdt(self, launcher, *args, **k):
            res = _orig_cdt(self, launcher, *args, **k)
            kn = str(self.inductor_meta.get("kernel_name", "?"))
            try:
                cfg = str(sorted(res.config.kwargs.items()))
            except Exception:
                cfg = "<unknown>"
            ACT["winners"].append(f"{kn} {cfg}")
            return res

        th.check_autotune_cache = _check
        th.CachingAutotuner.bench = _bench
        th.CachingAutotuner.benchmark_all_configs = _bac
        th.CachingAutotuner._coordinate_descent_tuning = _cdt
        try:
            p = CompilePlan.from_dict(copy.deepcopy(pd))
            assert not p.validate()
            recs = []
            for i in (1, 2, 3):
                r = one_install(f"y6_{i}", p, pre=_reset6)
                r["autotune_activity"] = {
                    "counters": dict(ACT["counters"]),
                    "bench_by_kernel": ACT["bench_by_kernel"],
                    "n_winners": len(ACT["winners"]),
                    "winners": sorted(ACT["winners"])}
                recs.append(r)
            hashes = [r.get("obs_bit_hashes") or {} for r in recs]
            pairs = {}
            for a, b in ((0, 1), (1, 2), (0, 2)):
                pairs[f"i{a + 1}_vs_i{b + 1}"] = {
                    nm: hashes[a].get(nm) == hashes[b].get(nm)
                    for nm in OBS_NAMES}
            wsets = [set(r["autotune_activity"]["winners"]) for r in recs]
            winners_same = {
                "i1_eq_i2": wsets[0] == wsets[1],
                "i2_eq_i3": wsets[1] == wsets[2],
                "i1_eq_i3": wsets[0] == wsets[2]}
            out["phases"]["y6_instrumented"] = {
                "installs": recs, "pairwise_hash_equal": pairs,
                "winners_identical": winners_same,
                "winners_only_i1": sorted(wsets[0] - wsets[1] - wsets[2]),
                "winners_diff_i1_i2": sorted(wsets[0] ^ wsets[1])[:40]}
            persist()
            print(f"[y6] hashes i1==i2:{all(pairs['i1_vs_i2'].values())} "
                  f"i2==i3:{all(pairs['i2_vs_i3'].values())} "
                  f"i1==i3:{all(pairs['i1_vs_i3'].values())} "
                  f"winners_same:{winners_same} "
                  f"bench_counts:{[r['autotune_activity']['counters'].get('bench', 0) for r in recs]} "
                  f"errs={[r.get('error') for r in recs]}", flush=True)
        finally:
            th.check_autotune_cache = _orig_check
            th.CachingAutotuner.bench = _orig_bench
            th.CachingAutotuner.benchmark_all_configs = _bac_orig
            th.CachingAutotuner._coordinate_descent_tuning = _orig_cdt
            aot_mod.AOT_COUNTER = orig_counter

    summ = {k: ("BIT-STABLE" if v.get("stable") else "BIT-JITTER")
            for k, v in out["phases"].items() if "stable" in v}
    out["verdict"] = {"per_phase": summ,
                      "wall_s": round(time.perf_counter() - t0, 1)}
    persist()
    print("VERDICT:", json.dumps(out["verdict"]), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())