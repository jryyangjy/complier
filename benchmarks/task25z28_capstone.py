"""Task 25z28 — Stage 2b capstone: robustness + perf for the FINAL
deterministic EXHAUSTIVE-hybrid pin table (25z27 greedy result, or
H_triton7 if no M=50 cuBLAS->triton flip was gate-safe).

25z26/25z27 produced a deterministic, gate-PASSING hybrid table by
per-slot EXHAUSTIVE-vs-DEFAULT selection (build_hybrid forces the
DEFAULT cuBLAS winner to min(others)*0.5 on revert slots; kept slots
serve the att3 EXHAUSTIVE triton winner). But each such table has only
been run ONCE (its FRZ/RP capture). To promote it to a real
deliverable it must be shown:
  (1) DETERMINISTIC — N fresh-process pin replays are bit-identical
      (full 6-obs hash set) with ZERO runtime benchmarks (misses==0,
      pw_freeze==0, rebmk==0, fusion_freeze==0, hits==lookups,
      pw_hits==pw_lookups);
  (2) REPRODUCIBLE ACROSS JOBS — replay[0]'s obs-A hash equals the
      capture job's golden hash (--ref-hash, the 25z26/25z27 RP draw);
  (3) GATE-SAFE — replay[0] passes the never-relaxed task25c gate;
  (4) FAST — paired rotated steady-state latency vs the reduce-overhead
      baseline is a win (median p50A diff <= --win-ms).

This is the task25k V+P capstone pattern, adapted: the table is an
EXHAUSTIVE hybrid, so EVERY pin install runs under
TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_SEARCH_SPACE=EXHAUSTIVE (the kept
slots' triton winners are only generated as runtime candidates under
EXHAUSTIVE; under the default space they would be absent -> pin miss ->
non-deterministic). clean additionally requires fusion_freeze==0 (the
hybrid table freezes epilogue-fusion timings; a fusion re-benchmark at
replay would break determinism).

Phases (fresh process, TORCHINDUCTOR_FX_GRAPH_CACHE=0):
  V  robustness: --replays pin installs of --table. replay[0] is the
     job golden: gate PASS + clean + (if --ref-hash) obsA == ref.
     replay[1..] must be bit-identical to replay[0] (full hash set) +
     gate PASS + clean. V_OK = all of that.
  P  paired perf (rotated rounds): base = best system
     (denoise.mode=reduce-overhead, no wrapper) vs hybrid = MA plan +
     AutotunePin(--table, pin). Per arm: install_s, CUDA-event timing
     (_time_predict iters/warmup -> p50A/p95A), then 6-obs numerics
     (gate + hash check).

Pre-registered verdict:
  ROBUST_ADOPTED   V_OK AND median (hybrid-base) p50A <= win-ms. The
                   table's meta is stamped gate_verified + policy and
                   written back (it becomes a first-class AI-searchable
                   artifact via ai_strategy.pin_table_info).
  ROBUST_PERF_NEG  V_OK but median > win-ms: deterministic + gate-safe
                   but no steady-state win on this board/rounds.
  V_FAIL           a replay is not clean / gate / not bit-identical /
                   obsA != ref: the table is NOT a robust deliverable.

Results -> results/task25z28_capstone_{tag}.json (+ stamped --table).
Env: TORCHINDUCTOR_FX_GRAPH_CACHE=0;
     TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_SEARCH_SPACE=EXHAUSTIVE;
     FLOWSPEC_BATCH (default 1 = recorded behavior; 2 = task25z39 with
     the task25m envelope/key for the B=2 gate).
"""
from __future__ import annotations

import argparse, gc, itertools, json, os, statistics, subprocess, sys, time
from pathlib import Path


def _clocks():
    """nvidia-smi sample for THIS job's physical GPU (CVD index) — the
    slow-mode attribution diagnostic (t25z47/49: bimodal 18-19ms vs
    31-34ms executions with identical bitstreams; clock/power samples
    around the timing loop distinguish clock-state explanations)."""
    idx = (os.environ.get("CUDA_VISIBLE_DEVICES") or "0").split(",")[0].strip()
    try:
        return subprocess.run(
            ["nvidia-smi", f"-i={idx}",
             "--query-gpu=clocks.sm,clocks.mem,temperature.gpu,"
             "power.draw,utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10).stdout.strip() or "?"
    except Exception as e:
        return f"?({type(e).__name__})"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks"))

OBS_NAMES = ("A", "B", "C", "D", "E", "F")
# B-parameterized (mirrors the 25z25/25z26/25z38 pattern): B=1 defaults
# keep the recorded 25z28 behavior; B=2 (task25z39) uses the task25m
# envelope/key for the gate.
BATCH = int(os.environ.get("FLOWSPEC_BATCH", "1"))
assert BATCH in (1, 2), BATCH
if BATCH == 2:
    ENVELOPE_SRC = ROOT / "results" / "task25m_b2_t25m.json"
    ENVELOPE_KEY = "envelope"
else:
    ENVELOPE_SRC = ROOT / "results" / "task25c_pin_probe_t25c.json"
    ENVELOPE_KEY = "obs_max_abs"
PIN_FORMAT = "flowspec-autotune-pin-v1"


def _plan(denoise_mode: str, table: dict | None) -> dict:
    d = {"graph_passes": ["per_request_licm", "fuse_shared_input_linears"],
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
         "attention_qk_dtype": "bf16"}
    if table is not None:
        d["autotune_pin"] = table
    return d


def _clean(ps: dict) -> bool:
    # Task 25z40: strict zero-native requirement. A deterministic pin
    # replay must serve EVERY decision from the table; ANY native fallback
    # (passthrough/pw_native/pad_native/bmt_native/pad_unknown) reads
    # environment state (on-disk caches) and silently breaks cross-job
    # reproducibility — 25z39 showed the old _clean missed these holes.
    # (pw_recompile / pw_cache_bypass are NOT violations: recompile is
    # bit-safe per the B=1 25z28 capstone, and cache_bypass is the
    # expected pin-mode forced-miss counter.)
    return (ps.get("misses", 1) == 0 and ps.get("pw_freeze", 1) == 0
            and ps.get("rebmk", 1) == 0
            and ps.get("hits") == ps.get("lookups")
            and ps.get("pw_hits") == ps.get("pw_lookups")
            and ps.get("fusion_freeze", 1) == 0
            and ps.get("passthrough", 1) == 0
            and ps.get("pw_native", 1) == 0
            and ps.get("pad_native", 1) == 0
            and ps.get("bmt_native", 1) == 0
            and ps.get("pad_unknown", 1) == 0
            and ps.get("fusion_hits") == ps.get("fusion_lookups")
            and ps.get("pad_hits") == ps.get("pad_gets"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True,
                    help="path to the final hybrid pin table JSON")
    ap.add_argument("--ref-hash", default=None,
                    help="golden obs-A bit hash from the capture job "
                         "(25z26/25z27 RP); cross-job reproducibility "
                         "canary. Omit to skip the cross-job check.")
    ap.add_argument("--policy", default="exhaustive_hybrid",
                    help="meta.policy label stamped on ROBUST_ADOPTED")
    ap.add_argument("--workload", default="B=1",
                    help="meta.workload label stamped on ROBUST_ADOPTED "
                         "(the capture batch size; pin_table_info uses it "
                         "so the AI matches a table to the serving batch)")
    ap.add_argument("--tag", default="t25z28")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--replays", type=int, default=3)
    ap.add_argument("--win-ms", type=float, default=-0.3)
    ap.add_argument("--base-table", default=None,
                    help="if set, the P base arm = MA + AutotunePin(this "
                         "table) instead of the reduce-overhead baseline "
                         "(paired A/B of two pin tables, e.g. a reallocated "
                         "table vs H_triton7). Requires the EXHAUSTIVE env "
                         "(already asserted). The stamp records which "
                         "baseline the median diff is against.")
    ap.add_argument("--forensics", action="store_true",
                    help="Task 25z40: enable the AutotunePin forensic sinks "
                         "(GEMM hit served-vs-recorded winner drift + pw "
                         "census) and dump them per arm into the results "
                         "JSON. Diagnoses silent subset-drift / pw "
                         "provenance when a replay is deterministic but "
                         "hash-divergent from its golden.")
    ap.add_argument("--kill-local-cache", choices=("true", "false"),
                    default="false",
                    help="Experimental axis, DEFAULT 'false' after the "
                         "task25z43 verdict: 'true' (the 25z42 fix) forces "
                         "config.autotune_local_cache=False at startup AND "
                         "in every pin install — 25z43 PROVED this flag "
                         "itself BREAKS table reproducibility (atlc=False "
                         "+ private fresh dir still diverged: 113 GEMM "
                         "partial-slot misses, miss_detail forensics — "
                         "atlc=False changes the inductor_meta baked into "
                         "generated template modules -> PyCodeCache key -> "
                         "TritonTemplateCaller.hash_key -> table candidate "
                         "hashes mismatch). 'false' = golden condition: "
                         "atlc default + the private fresh inductor dir "
                         "below (always on), which reproduces golden on "
                         "both workloads (25z43 arms B/D). Keep 'false'.")
    args = ap.parse_args()

    global torch
    import torch
    assert torch.cuda.is_available(), "GPU node required"
    assert os.environ.get("TORCHINDUCTOR_FX_GRAPH_CACHE") == "0"
    assert os.environ.get(
        "TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_SEARCH_SPACE") == "EXHAUSTIVE", \
        "EXHAUSTIVE search space required (hybrid kept-slot winners are " \
        "only candidates under EXHAUSTIVE)"
    print(f"hostname: {os.uname().nodename} board={_board()}", flush=True)
    print("torch", torch.__version__, flush=True)
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)

    # Task 25z43 VERDICT (job 29923, 4-arm factorial): the 25z42
    # autotune_local_cache=False "leak kill" is REVERTED — the flag itself
    # breaks table reproducibility. Evidence: atlc=False + PRIVATE fresh
    # dir still diverged (arm A 4e9ce3d8 / arm C cb7c458d, misses=113,
    # rebmk=13 — identical miss signature to the shared-dir 25z42_a run),
    # while atlc default + private dir reproduced golden on BOTH workloads
    # (arm B d83f056284da2262 / arm D 0bbe4907db1c94c4, misses=0). The new
    # miss_detail forensics show all 113 misses are GEMM partial-slot:
    # atlc=False changes the inductor_meta codegen bakes into generated
    # template modules (codegen/triton.py:3995) -> module source changes ->
    # PyCodeCache key changes -> TritonTemplateCaller.hash_key
    # (select_algorithm.py:2002) changes -> the table's candidate hashes
    # (recorded at atlc=True golden capture) no longer match. The worker
    # .best_config leak (25z41_a=6733, 13 prefill pw kernels) is a SHARED-
    # DIR phenomenon, fixed by the private fresh dir below — no flag needed.
    # --kill-local-cache stays only as a re-validation axis, default false.
    import torch._inductor.config as _inductor_config
    if args.kill_local_cache == "true":
        _inductor_config.autotune_local_cache = False
    print(f"autotune_local_cache={_inductor_config.autotune_local_cache} "
          f"(--kill-local-cache={args.kill_local_cache})", flush=True)

    # Task 25z43: PRIVATE fresh inductor cache dir, set at process startup.
    # Why startup (not AutotunePin.install): AsyncCompile.process_pool() is
    # lru_cache(1) — the SubprocPool workers are spawned ONCE per process
    # and inherit TORCHINDUCTOR_CACHE_DIR at first pool creation; a later
    # per-install redirect would leave the workers on the stale dir.
    # Evidence chain: fresh inductor dir reproduces the golden hash FOUR
    # times at atlc default (25z40 arm1 all-fresh; 25z41 armC fresh-ind +
    # shared-triton; 25z43 armB B=2 d83f; 25z43 armD B=1 0bbe), while every
    # shared-dir run diverged (25z41_a=6733 via the worker .best_config
    # leak; 25z39-era modules show 27pw+8tem -> 26pw+13tem / 27pw+12tem
    # structure drift). This private dir IS the fix (cache-isolation
    # constraint: a pinned run needs a fresh TORCHINDUCTOR_CACHE_DIR). Structure is a function
    # of compile-time autotune winners: tem kernels bake config_args into
    # the module source, TritonTemplateCaller.hash_key = name + template
    # module PyCodeCache key — so warm-era contamination flips template-vs
    # -ATen picks and cascades (candidate-hash partial-slot misses ->
    # rebmk -> flips -> new kernel names -> table keys miss). Triton cubin
    # cache stays shared (25z41 armC proved it benign; keeps compiles fast).
    import tempfile as _tempfile
    _AMBIENT_IND = os.environ.get("TORCHINDUCTOR_CACHE_DIR")
    _ISO_BASE = os.environ.get("FLOWSPEC_PIN_CACHE_BASE")
    _IND_ISO = _tempfile.mkdtemp(prefix="flowspec_pin_ind_", dir=_ISO_BASE)
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = _IND_ISO
    print(f"inductor cache isolated: ambient={_AMBIENT_IND} "
          f"-> private={_IND_ISO}", flush=True)

    from p2_multilevel import load_policy
    from run_smolvla import build_batch
    from p6_graph_experiment import _time_predict
    from ai_compiler.autotune_pin import AutotunePin
    from ai_compiler.compiler import execute_plan
    from ai_compiler.plan import CompilePlan
    import task25c_pin_probe as t25c
    t25c.torch = torch
    _bit_hash, OBS_SEEDS = t25c._bit_hash, t25c.OBS_SEEDS
    ENVELOPE = (json.loads(ENVELOPE_SRC.read_text())
                ["phases"]["A0_base"][ENVELOPE_KEY])

    table_path = Path(args.table)
    assert table_path.exists(), f"table not found: {table_path}"
    table = json.loads(table_path.read_text())
    assert table.get("format") == PIN_FORMAT, "not a pin table"

    policy = load_policy()
    obs = {}
    for nm in OBS_NAMES:
        g = torch.Generator().manual_seed(OBS_SEEDS[nm])
        obs[nm] = build_batch(policy, "cuda", g, B=BATCH)
    ref = {}
    with torch.inference_mode():
        for nm in sorted(obs):
            b, n = obs[nm]
            ref[nm] = policy.predict_action_chunk(b, noise=n).cpu().clone()

    out = {"protocol": {
        "phase": "task25z28_capstone", "table": str(table_path),
        "batch": BATCH, "envelope_src": str(ENVELOPE_SRC),
        "envelope_key": ENVELOPE_KEY,
        "ref_hash_A": args.ref_hash, "policy_label": args.policy,
        "gate": "task25c.gate_check (never-relaxed)",
        "search_space": "EXHAUSTIVE (required for hybrid kept winners)",
        "fx_graph_cache": "0 (forced)",
        # Task 25z42: the worker .best_config kill — recorded so a results
        # JSON is self-describing about which cache surfaces were live.
        "autotune_local_cache": _inductor_config.autotune_local_cache,
        "kill_local_cache_flag": args.kill_local_cache,
        # Task 25z40: record the ACTUAL cache dirs — the 25z39 V_FAIL
        # isolation hinges on shared-warm vs fresh-per-job cache state.
        # Task 25z43: torchinductor is the PRIVATE isolated dir; the
        # ambient value is recorded alongside for the isolation record.
        "cache_dirs": {
            "torchinductor": os.environ.get("TORCHINDUCTOR_CACHE_DIR"),
            "torchinductor_ambient": _AMBIENT_IND,
            "triton": os.environ.get("TRITON_CACHE_DIR"),
            "xdg": os.environ.get("XDG_CACHE_HOME")},
        "forensics": args.forensics,
        "perf_base": str(args.base_table) if args.base_table
                     else "reduce-overhead",
        "win_rule": f"median (hybrid-base) p50A <= {args.win_ms}ms AND "
                    f"V_OK (replays bit-identical + clean + gate"
                    + (" + obsA==ref)" if args.ref_hash else ")")},
        "phase_V": [], "phase_P": [], "verdict": {}}
    res_path = ROOT / "results" / f"task25z28_capstone_{args.tag}.json"

    def persist():
        res_path.write_text(json.dumps(out, indent=1))
    persist()

    # Task 25z48 (§10.88-89): OPTIONAL read-only cudagraph instrumentation,
    # enabled with TASK25Z28_CG_INSTRUMENT=1 (default OFF — arm records and
    # protocol stay byte-for-byte unchanged when off). READ-ONLY: no
    # patches, no behavior change; per timing loop it records the
    # cudagraph_skips counter delta (torch._dynamo.utils.counters,
    # cudagraph_utils.py:206) and the num_rerecord sum delta (silent
    # per-iter re-records below the 128 limit are invisible to the skips
    # counter). Purpose: the t25z47 bimodal timing anomaly attribution —
    # a capstone rerun with this on is the pre-registered NO_REPRO
    # escalation path.
    _CG_INSTRUMENT = os.environ.get("TASK25Z28_CG_INSTRUMENT") == "1"
    if _CG_INSTRUMENT:
        out["protocol"]["cg_instrument"] = True

    def _cg_state():
        if not _CG_INSTRUMENT:
            return None
        st = {}
        try:
            from torch._dynamo.utils import counters as _dyn_counters
            st["skips"] = int(_dyn_counters["inductor"].get(
                "cudagraph_skips", 0))
        except Exception as e:
            st["skips"] = f"err:{type(e).__name__}"
        try:
            import torch._inductor.cudagraph_trees as _ct
            cont = _ct.get_container(torch.cuda.current_device())
            tm = cont.tree_manager
            st["rerecord"] = (sum(sum(d.values())
                                  for d in tm.num_rerecord.values())
                              if tm is not None else 0)
        except Exception as e:
            st["rerecord"] = f"err:{type(e).__name__}"
        return st

    import torch._functorch.aot_autograd as aot_mod
    orig_counter = aot_mod.AOT_COUNTER
    plans = {m: CompilePlan.from_dict(_plan(m, None))
             for m in ("reduce-overhead", "max-autotune")}
    for p in plans.values():
        assert not p.validate()

    def _mk_pin(path):
        pin = AutotunePin(AutotunePin.load(path, strict_meta=False),
                          mode="pin",
                          isolate_local_cache=(
                              args.kill_local_cache == "true"))
        if args.forensics:
            pin.forensics = []
        return pin

    def numerics_check():
        bits, om, finite = {}, {}, True
        for nm in OBS_NAMES:
            b, n = obs[nm]
            o = policy.predict_action_chunk(b, noise=n).cpu()
            bits[nm] = _bit_hash(o)
            finite = finite and bool(torch.isfinite(o).all())
            om[nm] = round((o - ref[nm]).abs().max().item(), 6)
        return bits, om, finite

    def one_arm(label, mode, wrapper):
        aot_mod.AOT_COUNTER = itertools.count(0)
        if wrapper is not None:
            wrapper.install()
        rec = {"label": label, "mode": mode}
        t0 = time.perf_counter()
        cleanup = None
        try:
            with torch.inference_mode():
                _s, _report, cleanup = execute_plan(
                    policy, obs["A"][0], obs["A"][1], plans[mode])
                rec["install_s"] = round(time.perf_counter() - t0, 1)
                # 25z48: read-only CG state around the timing loop
                # (only recorded when instrumenting — off = unchanged output)
                _cg_pre = _cg_state()
                # t25z49 follow-up: clock/power samples around the timing
                # loop (slow-mode attribution; cheap, unconditional)
                _clk_pre = _clocks()
                p50, ts = _time_predict(policy, obs["A"][0], obs["A"][1],
                                        args.iters, args.warmup)
                rec["clocks_pre"], rec["clocks_post"] = _clk_pre, _clocks()
                rec["p50A"] = p50
                rec["p95A"] = round(sorted(ts)[int(len(ts) * 0.95) - 1], 3)
                if _CG_INSTRUMENT:
                    _cg_post = _cg_state()
                    rec["cg_pre"], rec["cg_post"] = _cg_pre, _cg_post
                    if _cg_pre and _cg_post:
                        if isinstance(_cg_pre.get("skips"), int) and \
                                isinstance(_cg_post.get("skips"), int):
                            rec["cg_skips_delta"] = \
                                _cg_post["skips"] - _cg_pre["skips"]
                        if isinstance(_cg_pre.get("rerecord"), int) and \
                                isinstance(_cg_post.get("rerecord"), int):
                            rec["cg_rerecord_delta"] = \
                                _cg_post["rerecord"] - _cg_pre["rerecord"]
                bits, om, finite = numerics_check()
                rec["obs_bit_hashes"] = bits
                rec["obs_max_abs"] = om
                rec["finite"] = finite
                rec["gate_pass"], rec["gate_reason"] = t25c.gate_check(
                    {"obs_max_abs": om, "finite": finite}, ENVELOPE)
                if args.ref_hash:
                    rec["hash_match_ref_A"] = bits.get("A") == args.ref_hash
        except Exception as e:
            import traceback; traceback.print_exc()
            rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
        finally:
            if cleanup is not None:
                try:
                    cleanup()
                except Exception:
                    pass
            if wrapper is not None:
                wrapper.uninstall()
            gc.collect(); torch.cuda.empty_cache()
        if wrapper is not None:
            rec["pin_stats"] = dict(wrapper.stats)
            if wrapper.forensics is not None:
                rec["forensics"] = wrapper.forensics[:5000]
            # Task 25z43: persist GEMM miss detail — the 25z42_a replay had
            # 113 misses (100 benchmark=None partial-slot + 13 rebmk) that
            # were undiagnosable because miss_detail stayed in-process.
            rec["miss_detail"] = wrapper.miss_detail[:500]
        torch.cuda.synchronize()
        time.sleep(2)
        return rec

    t_start = time.perf_counter()
    try:
        # ---- phase V: robustness (N fresh pin replays) -------------------
        v_hashes = []
        for i in range(args.replays):
            pin = _mk_pin(table_path)
            r = one_arm(f"V_pin{i}", "max-autotune", pin)
            out["phase_V"].append(r)
            persist()
            ps = r.get("pin_stats", {})
            bits = r.get("obs_bit_hashes") or {}
            v_hashes.append(bits)
            ok_i = (not r.get("error") and r.get("gate_pass")
                    and _clean(ps) and bool(bits))
            if args.ref_hash and i == 0:
                ok_i = ok_i and r.get("hash_match_ref_A")
            print(f"[V{i}] gate={r.get('gate_pass')} clean={_clean(ps)} "
                  f"obsA={bits.get('A')} obsF={(r.get('obs_max_abs') or {}).get('F')} "
                  f"ref_A_match={r.get('hash_match_ref_A')} "
                  f"misses={ps.get('misses')} pw_freeze={ps.get('pw_freeze')} "
                  f"rebmk={ps.get('rebmk')} fus_freeze={ps.get('fusion_freeze')} "
                  f"pw={ps.get('pw_hits')}/{ps.get('pw_lookups')} "
                  f"gemm={ps.get('hits')}/{ps.get('lookups')} "
                  f"err={r.get('error')}", flush=True)
        v_identical = all(h == v_hashes[0] for h in v_hashes[1:]) and bool(v_hashes[0])
        v_ok = v_identical
        for i, r in enumerate(out["phase_V"]):
            ps = r.get("pin_stats", {})
            if r.get("error") or not r.get("gate_pass") or not _clean(ps):
                v_ok = False
            if i == 0 and args.ref_hash and not r.get("hash_match_ref_A"):
                v_ok = False
        out["phase_V_ok"] = v_ok
        out["phase_V_identical"] = v_identical
        persist()
        print(f"[V] V_OK={v_ok} identical={v_identical}", flush=True)

        # ---- phase P: paired perf, rotated rounds ------------------------
        order0 = ["base", "hybrid"]
        for rnd in range(1, args.rounds + 1):
            order = order0 if rnd % 2 else order0[::-1]
            rrec = {"round": rnd, "order": order, "arms": {}}
            for aname in order:
                if aname == "base":
                    if args.base_table:
                        bpin = _mk_pin(args.base_table)
                        r = one_arm(f"P{rnd}_base", "max-autotune", bpin)
                    else:
                        r = one_arm(f"P{rnd}_base", "reduce-overhead", None)
                else:
                    pin = _mk_pin(table_path)
                    r = one_arm(f"P{rnd}_hybrid", "max-autotune", pin)
                rrec["arms"][aname] = r
                persist()
                print(f"[{r['label']}] p50={r.get('p50A')} "
                      f"p95={r.get('p95A')} install_s={r.get('install_s')} "
                      f"gate={r.get('gate_pass')} "
                      f"obsA={(r.get('obs_max_abs') or {}).get('A')} "
                      f"err={r.get('error')}", flush=True)
            a = rrec["arms"].get("base", {}).get("p50A")
            b = rrec["arms"].get("hybrid", {}).get("p50A")
            rrec["diff_ms"] = round(b - a, 3) if (a and b) else None
            out["phase_P"].append(rrec)
            persist()
            print(f"[P{rnd}] base={a} hybrid={b} diff={rrec['diff_ms']}",
                  flush=True)

        # ---- verdict ------------------------------------------------------
        diffs = [r["diff_ms"] for r in out["phase_P"]
                 if r.get("diff_ms") is not None]
        med = statistics.median(diffs) if diffs else None
        wins = sum(1 for d in diffs if d < 0)
        if not v_ok:
            verdict = {"ok": False, "kind": "V_FAIL",
                       "reason": "robustness failed (not clean / gate / "
                                 "bit-identical / obsA!=ref)"}
        elif med is None:
            verdict = {"ok": False, "kind": "V_FAIL",
                       "reason": "no paired perf rounds completed"}
        elif med <= args.win_ms:
            verdict = {"ok": True, "kind": "ROBUST_ADOPTED",
                       "median_diff_ms": med, "wins": wins,
                       "n_rounds": len(diffs),
                       "reason": "deterministic + gate-safe + perf win"}
        else:
            verdict = {"ok": False, "kind": "ROBUST_PERF_NEG",
                       "median_diff_ms": med, "wins": wins,
                       "n_rounds": len(diffs),
                       "reason": f"deterministic + gate-safe but median "
                                 f"{med}ms > {args.win_ms}ms"}
        out["verdict"] = verdict

        # ---- stamp the table on ROBUST_ADOPTED ----------------------------
        if verdict["kind"] == "ROBUST_ADOPTED":
            meta = table.setdefault("meta", {})
            meta["policy"] = args.policy
            meta["workload"] = args.workload
            # Phase VIII §3 (§10.91): record the plan context this table
            # was validated under (graph structure + region/numerics axes)
            # — table_compatibility() can then check future pairings
            # against the recorded structure instead of warning-only.
            from ai_compiler.autotune_pin import capture_provenance
            meta["capture_provenance"] = capture_provenance(
                plans["max-autotune"])
            # Task 25z46 (§10.86): record the verified cache robustness
            # protocol standing in the table meta — the three components
            # close the three INDEPENDENT contamination mechanisms
            # (25z41/43 shared-dir worker leak; 25z43 atlc-flag toxicity;
            # 25z45/46 unpinned-arm .best_config self-contamination).
            # atlc_default is recorded HONESTLY from the flag: a
            # --kill-local-cache true run flips it and stamps False
            # (protocol incomplete, visible to pin_table_info consumers).
            meta["robustness"] = {
                "protocol": ("private_fresh_dir+atlc_default+"
                             "bc_neutralized"),
                "private_fresh_cache_dir": True,
                "atlc_default": (args.kill_local_cache == "false"),
                "bc_neutralized": True,
                "components": ("25z43 §10.83: private fresh "
                               "TORCHINDUCTOR_CACHE_DIR at process startup "
                               "+ atlc left at default; 25z45/46 §10.85-86: "
                               "AutotunePin.install() deletes all "
                               "*.best_config from the active cache dir "
                               "(pin arms write zero; unpinned-arm writes "
                               "are the contamination)")}
            meta["gate_verified"] = {
                "max_abs_A": (out["phase_V"][0].get("obs_max_abs") or {}).get("A"),
                "obs_max_abs": out["phase_V"][0].get("obs_max_abs"),
                "validated_by": f"task25z28 {args.tag}: {args.replays} "
                                f"fresh-process replays bit-identical + "
                                f"zero benchmarks + gate PASS + median "
                                f"perf {med}ms over {len(diffs)} rounds",
                "n_replays": args.replays,
                "perf_median_diff_ms": med,
                "perf_baseline": (("pin table " + str(args.base_table))
                                  if args.base_table
                                  else "reduce-overhead baseline"),
                "board": _board()}
            table_path.write_text(json.dumps(table, indent=1))
            out["stamped_table"] = str(table_path)
            print(f"[stamp] meta.gate_verified + policy='{args.policy}' + "
                  f"workload='{args.workload}' written to {table_path}",
                  flush=True)

        persist()
        print("VERDICT:", json.dumps(verdict), flush=True)
    finally:
        aot_mod.AOT_COUNTER = orig_counter
    out["wall_s"] = round(time.perf_counter() - t_start, 1)
    persist()
    return 0


def _board():
    import subprocess
    try:
        return (subprocess.run(["nvidia-smi", "-L"], capture_output=True,
                               text=True, timeout=10).stdout
                .splitlines() or ["?"])[0]
    except Exception:
        return "?"


if __name__ == "__main__":
    sys.exit(main())