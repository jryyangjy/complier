"""Task 25z45: P-arm divergence probe — WHICH in-process state vector makes
the B=2 hybrid pin arm drift after the base (reduce-overhead) arm?

Background (25z44, job 29924, §10.84): the capstone V arm reproduced the
golden d83f056284da2262, but ALL five paired-round hybrid arms produced
95971002c9207dc0 instead — with every table-served surface identical
(GEMM 13-slot winner multiset equal, 28 shared pw configs equal, fusion
200/200, pad 336/336) and the ONLY structural difference being 12
multiplicity-1 prefill/VLM-side pw kernels that lost their atoc hook
(pw lookups 2443 = 2455 - 12). B=1 (25z28) showed no such divergence.
The .best_config contents written by the V arm match the table configs,
so a plain config-bypass does NOT explain the drift — the mechanism is
open. Candidate vectors:
  (a) prefill cudagraph-tree replay across arms + static_cache prefix
      tensor inconsistency (each arm installs a FRESH StaticCache, but a
      replayed graph writes to the tensors captured in the earlier arm);
  (b) cuBLAS workspace/heuristic state (Task 20: "CUDA graphs freeze the
      cuBLAS kernel choice at capture time"; VLM GEMMs are ATen externs,
      NOT in the 13 table slots — their kernel choice is unhooked);
  (c) residual worker/in-memory autotune state.

Arm sequence (single process, B=2, EXHAUSTIVE, private fresh inductor dir
at startup per the 25z43 fix, atlc default, obs A only, NO timing):
  H1  hybrid#1                       expect d83f056284da2262 (sanity)
  H2  hybrid#2 (fresh pin, no base)  SERVING test: golden = hybrid is
      self-idempotent (multi-request safe); 9597 = self-contamination
  B1  base reduce-overhead           expect f2cf579248e98556 (stable)
  H3  hybrid#3 (after base)          expect 95971002c9207dc0 (repro)
  H4  reset_cudagraph_trees() + hybrid#4   golden => cudagraph-tree vector
  B2  base again
  H5  clear_cublass_cache() + hybrid#5     golden (only discriminative if
      H4=9597) => cuBLAS workspace vector

Pre-registered interpretation (§10.84):
  H1 != d83f                     -> probe env broken, discard run
  H2 = d83f & H3 = 9597          -> base->hybrid contamination confirmed,
                                    hybrid self-idempotent (serving-safe)
  H2 != d83f                     -> hybrid self-contaminates in-process:
                                    multi-request serving drifts (major)
  H4 = d83f                      -> cudagraph trees are the vector
  H4 = 9597 & H5 = d83f          -> cuBLAS workspace is the vector
  H4 = H5 = 9597                 -> residual vector (worker memory state /
                                    pin state) -> escalate to I/O tracing

Every arm records: obsA bit hash + max_abs vs eager ref + gate (reported,
never relaxed), pin_stats summary, pw distinct-key census, .best_config
file count in the private dir, install_s.

Results -> results/task25z45_probe_{tag}.json
Env: TORCHINDUCTOR_FX_GRAPH_CACHE=0; TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_
     SEARCH_SPACE=EXHAUSTIVE; FLOWSPEC_BATCH=2; FLOWSPEC_PIN_CACHE_BASE.
"""
from __future__ import annotations

import argparse, gc, itertools, json, os, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks"))

OBS_NAMES = ("A",)  # probe: obs A only (divergence shows in A)
BATCH = int(os.environ.get("FLOWSPEC_BATCH", "2"))
assert BATCH == 2, "task25z45 probe is B=2-only (the divergence is B=2)"
ENVELOPE_SRC = ROOT / "results" / "task25m_b2_t25m.json"
ENVELOPE_KEY = "envelope"
GOLDEN_A = "d83f056284da2262"
DRIFT_A = "95971002c9207dc0"
TABLE = ROOT / "results" / "autotune_pin_b2_t25z38_exh_h1.json"


def _plan(denoise_mode: str) -> dict:
    # Mirrors task25z28_capstone._plan exactly (table=None: the pin is
    # installed separately per arm, exactly like the capstone one_arm).
    return {
        "graph_passes": ["per_request_licm", "fuse_shared_input_linears"],
        "prefill": {"compile": True, "mode": "reduce-overhead",
                    "scope": "prefill", "vision": "cg_consolidated",
                    "kv_clone": False},
        "denoise": {"compile": True, "mode": denoise_mode,
                    "cudagraph": True, "granularity": 1,
                    "cudagraph_scope": "per-unit"},
        "cache": "static_cache", "kernel_tier": "default",
        "source": "rules", "mark_step_begin": True,
        "fp32_precision": "high",
        "vision_batch_cameras": True,
        "attention_qk_dtype": "bf16",
    }


def _board():
    import subprocess
    try:
        return (subprocess.run(["nvidia-smi", "-L"], capture_output=True,
                               text=True, timeout=10).stdout
                .splitlines() or ["?"])[0]
    except Exception:
        return "?"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="t25z45")
    args = ap.parse_args()

    global torch
    import torch
    assert torch.cuda.is_available(), "GPU node required"
    assert os.environ.get("TORCHINDUCTOR_FX_GRAPH_CACHE") == "0"
    assert os.environ.get(
        "TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_SEARCH_SPACE") == "EXHAUSTIVE", \
        "EXHAUSTIVE search space required (hybrid kept-slot winners)"
    print(f"hostname: {os.uname().nodename} board={_board()}", flush=True)
    print("torch", torch.__version__, flush=True)
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)

    # 25z43 fix: PRIVATE fresh inductor cache dir at process startup
    # (SubprocPool workers inherit the env at first pool creation).
    import tempfile as _tempfile
    _AMBIENT_IND = os.environ.get("TORCHINDUCTOR_CACHE_DIR")
    _ISO_BASE = os.environ.get("FLOWSPEC_PIN_CACHE_BASE")
    _IND_ISO = _tempfile.mkdtemp(prefix="flowspec_pin_ind_", dir=_ISO_BASE)
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = _IND_ISO
    print(f"inductor cache isolated: ambient={_AMBIENT_IND} "
          f"-> private={_IND_ISO}", flush=True)
    import torch._inductor.config as _inductor_config
    print(f"autotune_local_cache={_inductor_config.autotune_local_cache} "
          "(default — 25z43 verdict: never flip)", flush=True)

    from p2_multilevel import load_policy
    from run_smolvla import build_batch
    from ai_compiler.compiler import execute_plan
    from ai_compiler.plan import CompilePlan
    from ai_compiler.autotune_pin import AutotunePin
    import task25c_pin_probe as t25c
    t25c.torch = torch
    _bit_hash, OBS_SEEDS = t25c._bit_hash, t25c.OBS_SEEDS
    ENVELOPE = (json.loads(ENVELOPE_SRC.read_text())
                ["phases"]["A0_base"][ENVELOPE_KEY])

    table = json.loads(TABLE.read_text())
    policy = load_policy()
    g = torch.Generator().manual_seed(OBS_SEEDS["A"])
    obs = {}
    for nm in OBS_NAMES:
        gg = torch.Generator().manual_seed(OBS_SEEDS[nm])
        obs[nm] = build_batch(policy, "cuda", gg, B=BATCH)
    ref = {}
    with torch.inference_mode():
        for nm in sorted(obs):
            b, n = obs[nm]
            ref[nm] = policy.predict_action_chunk(b, noise=n).cpu().clone()

    out = {"protocol": {
        "phase": "task25z45_probe", "batch": BATCH,
        "table": str(TABLE), "golden_A": GOLDEN_A, "drift_A": DRIFT_A,
        "gate": "task25c.gate_check (never-relaxed; probe arms report it)",
        "search_space": "EXHAUSTIVE", "fx_graph_cache": "0",
        "autotune_local_cache": _inductor_config.autotune_local_cache,
        "cache_dirs": {"torchinductor": _IND_ISO,
                       "torchinductor_ambient": _AMBIENT_IND,
                       "triton": os.environ.get("TRITON_CACHE_DIR")},
        "board": _board()},
        "arms": [], "verdict": {}}
    res_path = ROOT / "results" / f"task25z45_probe_{args.tag}.json"

    def persist():
        res_path.write_text(json.dumps(out, indent=1))
    persist()

    import torch._functorch.aot_autograd as aot_mod
    orig_counter = aot_mod.AOT_COUNTER
    plans = {m: CompilePlan.from_dict(_plan(m))
             for m in ("reduce-overhead", "max-autotune")}
    for p in plans.values():
        assert not p.validate()

    def bc_count():
        import glob as _glob
        return len(_glob.glob(f"{_IND_ISO}/*/*.best_config"))

    def run_arm(label, mode, use_pin):
        aot_mod.AOT_COUNTER = itertools.count(0)
        pin = None
        if use_pin:
            pin = AutotunePin(AutotunePin.load(str(TABLE),
                                               strict_meta=False),
                              mode="pin")
            pin.forensics = []
            pin.install()
        rec = {"label": label, "mode": mode, "use_pin": use_pin,
               "bc_before": bc_count()}
        t0 = time.perf_counter()
        cleanup = None
        try:
            with torch.inference_mode():
                _s, _report, cleanup = execute_plan(
                    policy, obs["A"][0], obs["A"][1], plans[mode])
                rec["install_s"] = round(time.perf_counter() - t0, 1)
                b, n = obs["A"]
                o = policy.predict_action_chunk(b, noise=n).cpu()
                bits, om = {}, {}
                bits["A"] = _bit_hash(o)
                om["A"] = round((o - ref["A"]).abs().max().item(), 6)
                rec["obs_bit_hashes"] = bits
                rec["obs_max_abs"] = om
                rec["finite"] = bool(torch.isfinite(o).all())
                rec["gate_pass"], rec["gate_reason"] = t25c.gate_check(
                    {"obs_max_abs": om, "finite": rec["finite"]}, ENVELOPE)
                rec["hash_match_golden"] = bits["A"] == GOLDEN_A
                rec["hash_match_drift"] = bits["A"] == DRIFT_A
        except Exception as e:
            import traceback; traceback.print_exc()
            rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
        finally:
            if cleanup is not None:
                try:
                    cleanup()
                except Exception:
                    pass
            if pin is not None:
                pin.uninstall()
            gc.collect(); torch.cuda.empty_cache()
        if pin is not None:
            ps = dict(pin.stats)
            rec["pin_stats"] = {k: ps.get(k) for k in (
                "misses", "pw_freeze", "rebmk", "fusion_freeze",
                "hits", "lookups", "pw_hits", "pw_lookups",
                "fusion_hits", "fusion_lookups", "pad_hits", "pad_gets")}
            # pw distinct-key census (the 12-missing-kernel signal)
            keys = set()
            for e in (pin.forensics or [])[:5000]:
                if isinstance(e, dict) and "pw" in e:
                    keys.add(e.get("key"))
            rec["pw_distinct_keys"] = len(keys)
        rec["bc_after"] = bc_count()
        out["arms"].append(rec)
        persist()
        print(f"[{label}] hashA={(rec.get('obs_bit_hashes') or {}).get('A')} "
              f"golden={rec.get('hash_match_golden')} "
              f"drift={rec.get('hash_match_drift')} "
              f"obsA={(rec.get('obs_max_abs') or {}).get('A')} "
              f"gate={rec.get('gate_pass')} "
              f"pw_keys={rec.get('pw_distinct_keys')} "
              f"pw={rec.get('pin_stats', {}).get('pw_hits')}/"
              f"{rec.get('pin_stats', {}).get('pw_lookups')} "
              f"gemm={rec.get('pin_stats', {}).get('hits')}/"
              f"{rec.get('pin_stats', {}).get('lookups')} "
              f"bc={rec.get('bc_before')}->{rec.get('bc_after')} "
              f"install_s={rec.get('install_s')} err={rec.get('error')}",
              flush=True)
        torch.cuda.synchronize()
        time.sleep(2)
        return rec

    t_start = time.perf_counter()
    try:
        # Arm sequence (pre-registered, §10.84)
        run_arm("H1_hybrid1", "max-autotune", True)
        run_arm("H2_hybrid2", "max-autotune", True)   # serving test
        run_arm("B1_base", "reduce-overhead", False)
        run_arm("H3_hybrid3", "max-autotune", True)   # expect DRIFT repro
        from torch._inductor.cudagraph_trees import (
            reset_cudagraph_trees, clear_cublass_cache)
        print("=== reset_cudagraph_trees() ===", flush=True)
        reset_cudagraph_trees()
        run_arm("H4_hybrid4_after_tree_reset", "max-autotune", True)
        run_arm("B2_base_again", "reduce-overhead", False)
        print("=== clear_cublass_cache() ===", flush=True)
        clear_cublass_cache()
        run_arm("H5_hybrid5_after_cublas_clear", "max-autotune", True)

        # Verdict per the pre-registered map
        a = {r["label"]: r for r in out["arms"]}
        def h(l):
            return (a.get(l, {}).get("obs_bit_hashes") or {}).get("A")
        h1, h2, b1, h3 = h("H1_hybrid1"), h("H2_hybrid2"), h("B1_base"), h("H3_hybrid3")
        h4, h5 = (h("H4_hybrid4_after_tree_reset"),
                  h("H5_hybrid5_after_cublas_clear"))
        v = {"H1": h1, "H2": h2, "B1": b1, "H3": h3, "H4": h4, "H5": h5}
        if h1 != GOLDEN_A:
            verdict = {"kind": "PROBE_INVALID",
                       "reason": f"H1={h1} != golden {GOLDEN_A} — probe "
                                 "env broken, discard"}
        elif h2 != GOLDEN_A:
            verdict = {"kind": "HYBRID_SELF_CONTAMINATION",
                       "reason": f"H2={h2} != golden with no base arm — "
                                 "hybrid drifts in-process across runs: "
                                 "multi-request serving drifts (major "
                                 "robustness finding)"}
        elif h3 != DRIFT_A:
            verdict = {"kind": "NO_REPRO",
                       "reason": f"H3={h3} != drift {DRIFT_A} — 25z44 "
                                 "anomaly did not reproduce in probe"}
        elif h4 == GOLDEN_A:
            verdict = {"kind": "VECTOR_CUDAGRAPH_TREES",
                       "reason": "reset_cudagraph_trees() restores golden "
                                 "=> prefill cudagraph-tree replay is the "
                                 "contamination vector"}
        elif h5 == GOLDEN_A:
            verdict = {"kind": "VECTOR_CUBLAS_WORKSPACE",
                       "reason": "tree reset insufficient but cuBLAS "
                                 "workspace clear + base rerun restores "
                                 "golden => cuBLAS workspace state is the "
                                 "vector"}
        else:
            verdict = {"kind": "VECTOR_RESIDUAL",
                       "reason": "neither cudagraph trees nor cuBLAS "
                                 "workspace explain the drift — residual "
                                 "vector (worker in-memory state / pin "
                                 "state); escalate to I/O tracing"}
        verdict["hashes"] = v
        out["verdict"] = verdict
        print("VERDICT:", json.dumps(verdict), flush=True)
    finally:
        aot_mod.AOT_COUNTER = orig_counter
    out["wall_s"] = round(time.perf_counter() - t_start, 1)
    persist()
    return 0


if __name__ == "__main__":
    sys.exit(main())