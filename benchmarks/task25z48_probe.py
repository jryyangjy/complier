"""Task 25z48: TIMING-MODE attribution probe — WHY do B=1 capstone arms
flip between a FAST execution mode (~18-19ms, p95 ~= p50 tight) and a
SLOW one (~32-35ms, p95 ~46-47 heavy tail) with IDENTICAL output
bitstreams?

Background (t25z47, job 29967, board cf366ddb, §10.88): the capstone
showed bimodal execution — P1_hybrid 18.08/18.15 vs P2_hybrid
32.26/46.16 on the SAME plan+table; the DECISIVE pair: P1_base and
P4_base share bitstream e7e61706ead5e069 yet ran 32.93 vs 19.17ms
(1.72x). The ~14ms excess is plan-independent (hybrid-base gap ~1.2-1.4ms
preserved in both modes). Ruled out: co-tenants (exclusive node),
thermal/progressive (fast arms at positions 3/9/10, no pattern),
base-first-round, .best_config state (neutralization fired, pin arms
write zero), continuous clock drift (bimodality = discrete state flip).
Control: 25z46 B=2 with the same code was tight on board 806baa89.

Leading mechanism: cudagraph_trees execution-mode flip inside
CUDAGraphTreeManager.run() (torch 2.9.1). The state machine (verified in
source): (1) warmup gate — function_id not in warmed_up_functions (and
not skip_cudagraph_warmup) -> run_eager; (2) child check_invariants —
SUCCESS -> execute_node REPLAY (fast); StaticInputIdxMismatch /
CudagraphManagedIdxMismatch -> unexpected_rerecord; (3) unexpected
rerecord -> num_rerecord += 1, and ONLY above
config.triton.cudagraph_unexpected_rerecord_limit (=128, config.py:1248)
does it log a skip + run eager — BELOW the limit it SILENTLY RE-RECORDS
(a fresh graph capture per call: expensive, no counter, no log). With a
30-iter timing loop the limit is NEVER exceeded, so a per-iter rerecord
churn would be invisible to cudagraph_skips — exactly the kind of state
that could flip between arms.

Per-arm instrumented surfaces (all verified present in this torch):
  - cudagraph_skips counter delta: torch._dynamo.utils.counters
    ["inductor"]["cudagraph_skips"] (cudagraph_utils.py:206)
  - skip reason strings: patch cudagraph_trees.log_cudagraph_skip_and_
    bump_counter (module-level import, cudagraph_trees.py:73) — the
    perf_hint_log warning is silent by default, hence no log evidence
  - check_invariants status census: patch CUDAGraphNode.check_invariants
    (class method, cudagraph_trees.py:1690) -> per-status counts
    (SUCCESS vs *IdxMismatch)
  - run_eager call count: patch CUDAGraphTreeManager.run_eager (class
    method) -> eager-launch mode census
  - num_rerecord delta: get_container(device).tree_manager.num_rerecord
    sum (cudagraph_trees.py:331/1954)
  - nvidia-smi SM/mem clocks + temp + power at arm start/end (physical
    index from CUDA_VISIBLE_DEVICES; pynvml not installed)
  - torch.cuda memory allocated/reserved/max around the timing loop
  - full per-iter timing list (tail shape: p95~46 with p50~32 means the
    slow arms are internally wide, not uniformly slow)

Arm sequence (single process, B=1, EXHAUSTIVE, FX_GRAPH_CACHE=0,
private fresh inductor dir at startup per the 25z43 fix, atlc default,
obs A only tripwire + gate reported never relaxed):
  H1 hybrid(pin)  B1 base  H2 hybrid  B2 base  H3 hybrid  B3 base
Alternating so a state flip has 6 opportunities to show; H arms use the
stamped B=1 H_triton7 table, B arms are reduce-overhead unpinned.

Pre-registered interpretation (§10.88, refined: the OTHER_MODE bucket
is first split by the in-process run_eager census — the "profiler launch
census" fallback is only needed if that is also silent):
  all arms FAST (p50 < 25ms)          -> NO_REPRO (transient/board state)
                                         -> escalate to instrumented full
                                            capstone rerun
  slow arm, skips delta > 0           -> SLOW_CUDAGRAPH_SKIP (reasons in
                                         rec.skip_msgs)
  slow arm, skips == 0, rerecord
    delta >= 25 (~1/iter)             -> SLOW_RERECORD_EVERY_ITER (silent
    churn below the 128 limit)
  slow arm, skips == 0, rerecord ~ 0,
    run_eager >= 25                   -> SLOW_EAGER_LAUNCH (warmup gate
                                         never satisfied / tree never
                                         warmed)
  slow arm, all counters ~0, end SM
    clock < start SM clock * 0.85     -> SLOW_CLOCK_DROP
  otherwise                           -> SLOW_OTHER_MODE (profiler census)
  mixed fast+slow                     -> MODE_FLIP_REPRODUCED (+ per-arm
                                         attribution table); all slow ->
                                         MODE_PERSISTENT_SLOW
Any H arm not matching golden 0bbe4907db1c94c4 flags numerics_anomaly
(probe continues — numerics were FINAL in t25z47; this probe is timing).

Results -> results/task25z48_probe_{tag}.json
Env: TORCHINDUCTOR_FX_GRAPH_CACHE=0; TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_
     SEARCH_SPACE=EXHAUSTIVE; FLOWSPEC_PIN_CACHE_BASE (artifact dir).
"""
from __future__ import annotations

import argparse, gc, itertools, json, os, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks"))

OBS_NAMES = ("A",)  # probe: obs A tripwire only
BATCH = int(os.environ.get("FLOWSPEC_BATCH", "1"))
assert BATCH == 1, "task25z48 probe is B=1-only (the anomaly is B=1)"
ENVELOPE_SRC = ROOT / "results" / "task25c_pin_probe_t25c.json"
ENVELOPE_KEY = "obs_max_abs"
GOLDEN_A = "0bbe4907db1c94c4"
TABLE = ROOT / "results" / "autotune_pin_denoise_t25z26_hybrid.json"
FAST_P50_MS = 25.0          # fast mode ~18-19ms, slow ~32-35ms: 25 splits
SLOW_ITER_FRAC = 25         # per-iter-level signal threshold (of 30 iters)
CLOCK_DROP_FRAC = 0.85      # end_sm < start_sm * 0.85 -> clock drop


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
    try:
        return (subprocess.run(["nvidia-smi", "-L"], capture_output=True,
                               text=True, timeout=10).stdout
                .splitlines() or ["?"])[0]
    except Exception:
        return "?"


def _clocks():
    """nvidia-smi sample for THIS job's physical GPU (CVD index)."""
    idx = (os.environ.get("CUDA_VISIBLE_DEVICES") or "0").split(",")[0].strip()
    try:
        return subprocess.run(
            ["nvidia-smi", f"-i={idx}",
             "--query-gpu=clocks.sm,clocks.mem,temperature.gpu,"
             "power.draw,utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10).stdout.strip() or "?"
    except Exception as e:
        return f"?({type(e).__name__})"


def _sm_clock(sample):
    try:
        return float(str(sample).split(",")[0].strip())
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="t25z48")
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--table", default=str(TABLE))
    args = ap.parse_args()
    table_path = args.table

    global torch
    import torch
    assert torch.cuda.is_available(), "GPU node required"
    print(f"hostname: {os.uname().nodename} board={_board()}", flush=True)
    print("torch", torch.__version__,
          "capability", torch.cuda.get_device_capability(0), flush=True)
    assert os.environ.get("TORCHINDUCTOR_FX_GRAPH_CACHE") == "0"
    assert os.environ.get(
        "TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_SEARCH_SPACE") == "EXHAUSTIVE", \
        "EXHAUSTIVE search space required (hybrid kept-slot winners)"
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)

    # 25z43 fix: PRIVATE fresh inductor cache dir at process startup
    # (SubprocPool workers inherit the env at first pool creation). The
    # unified-entry helper (25z48 §10.88) accepts this harness dir.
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

    # ---- instrumentation (torch 2.9.1 surfaces verified in §10.88) ------
    from torch._dynamo.utils import counters as _dyn_counters
    import torch._inductor.cudagraph_trees as _ct

    def _skips():
        try:
            return int(_dyn_counters["inductor"].get("cudagraph_skips", 0))
        except Exception:
            return -1

    _SKIP_MSGS: list[str] = []
    _orig_skip = _ct.log_cudagraph_skip_and_bump_counter

    def _spy_skip(msg):
        _SKIP_MSGS.append(str(msg)[:300])
        _orig_skip(msg)

    _ct.log_cudagraph_skip_and_bump_counter = _spy_skip

    _INV_CENSUS: dict[str, int] = {}
    _EAGER_CALLS = [0]
    # check_invariants lives on CUDAGraphNode (cudagraph_trees.py:1690,
    # called as child.check_invariants); run_eager on the manager (:2249).
    _orig_check_inv = _ct.CUDAGraphNode.check_invariants
    _orig_run_eager = _ct.CUDAGraphTreeManager.run_eager

    def _spy_check_inv(self, inputs):
        status, reason_fn = _orig_check_inv(self, inputs)
        k = str(status)
        _INV_CENSUS[k] = _INV_CENSUS.get(k, 0) + 1
        return status, reason_fn

    def _spy_run_eager(self, new_inputs, function_id):
        _EAGER_CALLS[0] += 1
        return _orig_run_eager(self, new_inputs, function_id)

    _ct.CUDAGraphNode.check_invariants = _spy_check_inv
    _ct.CUDAGraphTreeManager.run_eager = _spy_run_eager

    def _rerecord_sum():
        try:
            cont = _ct.get_container(torch.cuda.current_device())
            tm = cont.tree_manager  # None until the first cudagraph run
            if tm is None:
                return 0
            return sum(sum(d.values()) for d in tm.num_rerecord.values())
        except Exception:
            return -1

    _CFG_SNAP = {
        "cudagraph_unexpected_rerecord_limit":
            _inductor_config.triton.cudagraph_unexpected_rerecord_limit,
        "cudagraph_or_error": _inductor_config.triton.cudagraph_or_error,
        "skip_cudagraph_warmup": _inductor_config.triton.skip_cudagraph_warmup,
        "force_cudagraphs_warmup": _inductor_config.triton.force_cudagraphs_warmup,
        "autotune_local_cache": _inductor_config.autotune_local_cache,
    }
    print("cudagraph config snapshot:", json.dumps(_CFG_SNAP), flush=True)

    from p2_multilevel import load_policy
    from run_smolvla import build_batch
    from p6_graph_experiment import _time_predict
    from ai_compiler.compiler import execute_plan
    from ai_compiler.plan import CompilePlan
    from ai_compiler.autotune_pin import AutotunePin
    import task25c_pin_probe as t25c
    t25c.torch = torch
    _bit_hash, OBS_SEEDS = t25c._bit_hash, t25c.OBS_SEEDS
    ENVELOPE = (json.loads(ENVELOPE_SRC.read_text())
                ["phases"]["A0_base"][ENVELOPE_KEY])

    policy = load_policy()
    g = torch.Generator().manual_seed(OBS_SEEDS["A"])
    b, n = build_batch(policy, "cuda", g, B=BATCH)
    with torch.inference_mode():
        ref = policy.predict_action_chunk(b, noise=n).cpu().clone()

    out = {"protocol": {
        "phase": "task25z48_probe", "batch": BATCH,
        "table": table_path, "golden_A": GOLDEN_A,
        "fast_p50_ms": FAST_P50_MS,
        "gate": "task25c.gate_check (never-relaxed; probe arms report it)",
        "search_space": "EXHAUSTIVE", "fx_graph_cache": "0",
        "config_snapshot": _CFG_SNAP,
        "cache_dirs": {"torchinductor": _IND_ISO,
                       "torchinductor_ambient": _AMBIENT_IND,
                       "triton": os.environ.get("TRITON_CACHE_DIR")},
        "board": _board()},
        "arms": [], "verdict": {}}
    res_path = ROOT / "results" / f"task25z48_probe_{args.tag}.json"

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

    def classify(rec):
        if rec.get("error"):
            return "ERROR"
        p50 = rec.get("p50A")
        if p50 is None:
            return "ERROR"
        if p50 < FAST_P50_MS:
            return "FAST"
        if (rec.get("skips_delta") or 0) > 0:
            return "SLOW_CUDAGRAPH_SKIP"
        if (rec.get("rerecord_delta") or 0) >= SLOW_ITER_FRAC:
            return "SLOW_RERECORD_EVERY_ITER"
        if (rec.get("eager_calls") or 0) >= SLOW_ITER_FRAC:
            return "SLOW_EAGER_LAUNCH"
        c0, c1 = rec.get("sm_clock_pre"), rec.get("sm_clock_post")
        if c0 and c1 and c1 < c0 * CLOCK_DROP_FRAC:
            return "SLOW_CLOCK_DROP"
        return "SLOW_OTHER_MODE"

    def run_arm(label, mode, use_pin):
        aot_mod.AOT_COUNTER = itertools.count(0)
        _SKIP_MSGS.clear(); _INV_CENSUS.clear(); _EAGER_CALLS[0] = 0
        pin = None
        if use_pin:
            pin = AutotunePin(AutotunePin.load(table_path,
                                               strict_meta=False),
                              mode="pin")
            pin.forensics = []
            pin.install()
        rec = {"label": label, "mode": mode, "use_pin": use_pin,
               "clocks_pre": _clocks(),
               "skips_pre": _skips(), "rerecord_pre": _rerecord_sum(),
               "mem_pre": {"alloc": torch.cuda.memory_allocated(),
                           "reserved": torch.cuda.memory_reserved()},
               "bc_before": bc_count()}
        t0 = time.perf_counter()
        cleanup = None
        try:
            with torch.inference_mode():
                _s, report, cleanup = execute_plan(
                    policy, b, n, plans[mode])
                rec["install_s"] = round(time.perf_counter() - t0, 1)
                rec["private_cache"] = report.get("private_cache")
                p50, ts = _time_predict(policy, b, n,
                                        args.iters, args.warmup)
                rec["p50A"] = p50
                rec["p95A"] = round(sorted(ts)[int(len(ts) * 0.95) - 1], 3)
                rec["ts_sorted"] = ts
                o = policy.predict_action_chunk(b, noise=n).cpu()
                rec["obs_bit_hashes"] = {"A": _bit_hash(o)}
                rec["obs_max_abs"] = {"A": round(
                    (o - ref).abs().max().item(), 6)}
                rec["finite"] = bool(torch.isfinite(o).all())
                rec["gate_pass"], rec["gate_reason"] = t25c.gate_check(
                    {"obs_max_abs": rec["obs_max_abs"],
                     "finite": rec["finite"]}, ENVELOPE)
                rec["hash_match_golden"] = \
                    rec["obs_bit_hashes"]["A"] == GOLDEN_A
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
        rec["clocks_post"] = _clocks()
        rec["skips_post"] = _skips()
        rec["rerecord_post"] = _rerecord_sum()
        rec["mem_post"] = {"alloc": torch.cuda.memory_allocated(),
                           "reserved": torch.cuda.memory_reserved()}
        rec["skips_delta"] = (rec["skips_post"] - rec["skips_pre"]
                              if rec["skips_pre"] >= 0 else None)
        rec["rerecord_delta"] = (rec["rerecord_post"] - rec["rerecord_pre"]
                                 if rec["rerecord_pre"] >= 0 else None)
        rec["eager_calls"] = _EAGER_CALLS[0]
        rec["inv_census"] = dict(_INV_CENSUS)
        rec["skip_msgs"] = _SKIP_MSGS[:20]
        rec["sm_clock_pre"] = _sm_clock(rec["clocks_pre"])
        rec["sm_clock_post"] = _sm_clock(rec["clocks_post"])
        rec["bc_after"] = bc_count()
        if pin is not None:
            ps = dict(pin.stats)
            rec["pin_stats"] = {k: ps.get(k) for k in (
                "misses", "pw_freeze", "rebmk", "fusion_freeze",
                "hits", "lookups", "pw_hits", "pw_lookups",
                "fusion_hits", "fusion_lookups")}
        rec["classification"] = classify(rec)
        out["arms"].append(rec)
        persist()
        print(f"[{label}] p50={rec.get('p50A')} p95={rec.get('p95A')} "
              f"cls={rec['classification']} "
              f"hashA={(rec.get('obs_bit_hashes') or {}).get('A')} "
              f"golden={rec.get('hash_match_golden')} "
              f"gate={rec.get('gate_pass')} "
              f"skips_d={rec.get('skips_delta')} "
              f"rerec_d={rec.get('rerecord_delta')} "
              f"eager={rec.get('eager_calls')} "
              f"inv={rec.get('inv_census')} "
              f"bc={rec.get('bc_before')}->{rec.get('bc_after')} "
              f"clocks={rec.get('clocks_pre')} -> {rec.get('clocks_post')} "
              f"err={rec.get('error')}", flush=True)
        torch.cuda.synchronize()
        time.sleep(2)
        return rec

    t_start = time.perf_counter()
    try:
        # Arm sequence (pre-registered, §10.88)
        run_arm("H1_hybrid", "max-autotune", True)
        run_arm("B1_base", "reduce-overhead", False)
        run_arm("H2_hybrid", "max-autotune", True)
        run_arm("B2_base", "reduce-overhead", False)
        run_arm("H3_hybrid", "max-autotune", True)
        run_arm("B3_base", "reduce-overhead", False)

        # Verdict per the pre-registered map (§10.88, refined)
        arms = [r for r in out["arms"] if not r.get("error")]
        cls = {r["label"]: r.get("classification") for r in out["arms"]}
        n_fast = sum(1 for c in cls.values() if c == "FAST")
        slow = [r for r in arms if str(r.get("classification", ""))
                .startswith("SLOW")]
        numerics_anomaly = any(
            not r.get("hash_match_golden", True)
            for r in arms if r.get("use_pin"))
        if not slow:
            kind = "NO_REPRO"
            reason = ("all arms FAST (p50 < "
                      f"{FAST_P50_MS}ms) — t25z47 bimodality did not "
                      "reproduce in this probe; escalate to instrumented "
                      "full-capstone rerun")
        else:
            kind = ("MODE_FLIP_REPRODUCED" if n_fast
                    else "MODE_PERSISTENT_SLOW")
            causes = {}
            for r in slow:
                causes[r["label"]] = r["classification"]
            reason = (f"{len(slow)}/{len(arms)} arms SLOW: "
                      f"{json.dumps(causes)}; fast arms: "
                      f"{[l for l, c in cls.items() if c == 'FAST']}")
        out["verdict"] = {"kind": kind, "reason": reason,
                          "per_arm_classification": cls,
                          "numerics_anomaly": numerics_anomaly}
        print("VERDICT:", json.dumps(out["verdict"]), flush=True)
    finally:
        aot_mod.AOT_COUNTER = orig_counter
        _ct.log_cudagraph_skip_and_bump_counter = _orig_skip
        _ct.CUDAGraphNode.check_invariants = _orig_check_inv
        _ct.CUDAGraphTreeManager.run_eager = _orig_run_eager
    out["wall_s"] = round(time.perf_counter() - t_start, 1)
    persist()
    return 0


if __name__ == "__main__":
    sys.exit(main())