"""Phase VI Task 25c (§10.35): deterministic autotune pinning probe.

Task 25b (§10.34) verdict was BLOCKED: denoise max-autotune is a real perf
win (median -0.80/-0.88ms, two jobs, mechanism deterministic) but the
kernel SELECTION is stochastic across installs (5/20 ma installs exceeded
the 0.03 gate). User decision: pursue follow-up option 1 — deterministic
pinning — WITHOUT relaxing the gate.

Mechanism (ai_compiler/autotune_pin.py, verified against torch 2.9.1):
  * capture: wrap PersistentCache.lookup (AlgorithmSelectorCache choice
    timings, incl. epilogue-fusion hint slots) + pad_mm should-pad cache
    fns; prescreen forced off; record every decision of one install.
  * pin: same wrap points, table-driven: hit => captured timings served
    without benchmarking => argmin selects the identical kernel by
    construction; miss => fresh benchmark frozen first-query-wins + COUNTED
    (misses > 0 => not deterministic, reported).

Phases (single job; results JSON written after EACH phase):
  A0  base install (reduce-overhead) — context: base all-obs numerics.
  A   characterization: 2 warm + 2 cold + 1 cross-process capture installs
      of the ma system => does the selection (and thus the numerics) drift
      across installs? (selection fingerprint vs output bit-hash)
  B   golden capture: install whose decisions pass the numerics gate with
      the best margin => export pin table (results/autotune_pin_denoise_*)
      up to 3 cold recaptures if none passes.
  C   pin validation: 4 in-process + 1 cross-process PINNED installs:
      bit-identical outputs per obs, identical selection fingerprint,
      zero misses/rebmks/pad-unknowns, all gates pass.
  D   paired perf: base/base_dup/pin/pin_dup rotated rounds + kernel
      census of base vs pin (mechanism: fused-template family present).
  E   aggregation: gate distribution across all pinned installs x obs.
  F   (--no-b2 to skip) B=2 workload: capture + golden + 2 pinned
      installs => bit-identity + gate on a DIFFERENT shape regime.

PRE-REGISTERED DECISION RULE (gate semantics revised once, mid-run, see
§10.35 — the ORIGINAL all-obs<0.03 criterion was INFEASIBLE for every
system including base: 25b data shows obs-B at 0.036-0.050 for ALL arms;
the 0.03 threshold itself was NEVER relaxed):
  gate(rec)  = obs-A max_abs < 0.03 (project convention, absolute)
               AND for every other obs: max_abs < max(0.03,
               base_envelope[obs] + PARITY_MARGIN)  — the pinned system
               may not deviate from eager beyond the ACCEPTED base
               system's own per-obs envelope (+0.005). Stricter than 25b
               (which gated obs-A only), never looser on obs-A.
  base_envelope = the A0 base-system install's per-obs max_abs.
  DETERMINISTIC = C: bit-identical outputs across all pinned installs
      (in-process AND cross-process) for every obs + fingerprint identical
      + stats misses/rebmks/pad_unknown == 0.  (Gate-independent:
      determinism is a property of the selection, not of the numerics.)
  GATED       = every pinned install passes gate().
  FAST        = DETERMINISTIC + paired median (pin - base) <= -0.3ms
      + census mechanism (pin arm: cutlass_tc launches < base arm AND
      triton_tem_fused kernels present).
  OVERALL: DETERMINISTIC+GATED+FAST -> PINNED-ADOPT-CANDIDATE
           DETERMINISTIC+FAST, not GATED -> PINNED-REGRESSED (numerics)
           DETERMINISTIC, not FAST  -> PINNED-SLOW
           else                     -> NOT-DETERMINISTIC (report which)

Env contract: TORCHINDUCTOR_FX_GRAPH_CACHE must be "0" (sbatch sets it) —
fx-graph-cache hits would mask autotune variance and fake determinism.
"""
from __future__ import annotations

import argparse, gc, hashlib, json, os, shutil, statistics, subprocess, sys, time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

ROOT = Path(__file__).resolve().parents[1]
MAX_ABS_GATE = 0.03
# Parity margin vs the base system's own per-obs deviation envelope
# (§10.35 gate revision): pinned systems may not be WORSE than the
# accepted base by more than this on any non-A obs.
PARITY_MARGIN = 0.005
OBS_SEEDS = {"A": 1000, "B": 101, "C": 202, "D": 3000, "E": 3001, "F": 3002}


def gate_check(rec: dict, envelope: dict | None) -> tuple[bool, str]:
    """Revised gate (§10.35): obs-A < 0.03 absolute + per-obs parity with
    the base envelope. Returns (passed, reason)."""
    if rec.get("error"):
        return False, f"error: {rec['error'][:80]}"
    if not rec.get("finite", False):
        return False, "nonfinite"
    om = rec.get("obs_max_abs") or {}
    a = om.get("A")
    if a is None:
        return False, "no obs-A"
    if a >= MAX_ABS_GATE:
        return False, f"obsA={a}>= {MAX_ABS_GATE}"
    if envelope:
        for nm, v in om.items():
            if nm == "A":
                continue
            env = envelope.get(nm)
            if env is None:
                continue
            thr = max(MAX_ABS_GATE, env + PARITY_MARGIN)
            if v >= thr:
                return False, f"obs{nm}={v} >= max(0.03, env {env}+{PARITY_MARGIN})"
    return True, "ok"


def _sha(obj_bytes: bytes) -> str:
    return hashlib.sha256(obj_bytes).hexdigest()[:16]


def _artifacts_root() -> Path:
    return Path(os.environ.get(
        "FLOWSPEC_ARTIFACTS", "/cluster/data/users/yjy/FlowSpec/artifacts"))


def _plan(denoise_mode: str):
    from ai_compiler.plan import CompilePlan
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
    p = CompilePlan.from_dict(d)
    problems = p.validate()
    assert not problems, f"plan illegal: {problems}"
    return p


def _bit_hash(t) -> str:
    return _sha(t.detach().cpu().contiguous().numpy().tobytes())


def _fingerprint(winners: dict) -> str:
    blob = json.dumps(winners, sort_keys=True)
    return _sha(blob.encode())


# ---------------------------------------------------------------- install
def run_install(policy, obs: dict, ref: dict, plan, *,
                pin=None, capture=None, iters: int = 10, warmup: int = 3,
                label: str = "") -> dict:
    """One execute_plan install + numerics + (optional) timing.

    pin:     AutotunePin instance (already mode=pin) or None.
    capture: AutotunePin instance (mode=capture, record=True) or None.
    Returns a record dict; never raises for numerics failures (records them).
    """
    from ai_compiler.compiler import execute_plan
    from p6_graph_experiment import _time_predict
    wrapper = pin or capture
    if wrapper is not None:
        wrapper.install()
    rec = {"label": label}
    t0 = time.perf_counter()
    try:
        with torch.inference_mode():
            _s, report, cleanup = execute_plan(
                policy, obs["A"][0], obs["A"][1], plan)
            try:
                rec["install_s"] = round(time.perf_counter() - t0, 1)
                fp = report.get("fingerprint") or report.get("plan_fingerprint")
                rec["report_fingerprint"] = str(fp)[:32] if fp else None
                obs_max, bits, finite_all = {}, {}, True
                for nm in sorted(obs):
                    b, n = obs[nm]
                    o = policy.predict_action_chunk(b, noise=n).cpu()
                    bits[nm] = _bit_hash(o)
                    finite_all = finite_all and bool(torch.isfinite(o).all())
                    if nm in ref:
                        mad = (o - ref[nm]).abs().max().item()
                        obs_max[nm] = round(mad, 6)
                rec["obs_max_abs"] = obs_max
                rec["obs_bit_hashes"] = bits
                rec["finite"] = finite_all
                rec["gate_all_obs"] = bool(
                    finite_all and all(v < MAX_ABS_GATE
                                       for v in obs_max.values()))
                rec["gate_obsA"] = bool(
                    finite_all and obs_max.get("A", 9) < MAX_ABS_GATE)
                rec["worst_obs_max"] = round(max(obs_max.values()), 6) \
                    if obs_max else None
                if iters:
                    p50, raw = _time_predict(policy, obs["A"][0], obs["A"][1],
                                             iters, warmup)
                    rec["p50A"] = p50
            finally:
                cleanup()
                gc.collect()
                torch.cuda.empty_cache()
    except Exception as e:
        import traceback; traceback.print_exc()
        rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
    finally:
        if wrapper is not None:
            wrapper.uninstall()
    if wrapper is not None:
        rec["pin_summary"] = wrapper.summary()
        rec["pin_stats"] = dict(wrapper.stats)
        rec["selection_fp"] = _fingerprint(wrapper.effective_winners())
        rec["winners"] = wrapper.effective_winners()
    return rec


# ------------------------------------------------------------ native cache
class NativeCacheManager:
    """Move-aside / restore of the persistent inductor timing-cache JSON so
    cold (fresh-autotune) installs can be measured without destroying the
    pre-existing shared cache state."""

    def __init__(self):
        from torch._inductor.codecache import CacheBase
        self.path = Path(CacheBase.get_local_cache_path())
        self.backup_dir = _artifacts_root() / "task25c" / "native_cache"
        self.pristine = None
        self.moved = None

    def snapshot_pristine(self):
        self.backup_dir.mkdir(parents=True, exist_ok=True)
        if self.path.is_file():
            dst = self.backup_dir / "pristine_25b_era.json"
            shutil.copy2(self.path, dst)
            self.pristine = dst

    def move_aside(self):
        if self.path.is_file():
            self.moved = self.backup_dir / "moved_during_probe.json"
            shutil.move(str(self.path), str(self.moved))

    def restore_pristine(self):
        # archive whatever the probe wrote to the native cache (never
        # overwrite earlier archives), then put the pristine state back
        if self.path.is_file():
            self.backup_dir.mkdir(parents=True, exist_ok=True)
            stamp = time.strftime("%H%M%S")
            shutil.move(str(self.path),
                        str(self.backup_dir / f"probe_writes_{stamp}.json"))
        if self.pristine and self.pristine.is_file():
            shutil.copy2(self.pristine, self.path)


# ------------------------------------------------------------------- sub
def run_sub(args) -> int:
    """Cross-process single install (capture or pin); dumps JSON to --sub-out."""
    global torch
    import torch as _t
    torch = _t
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    from p2_multilevel import load_policy
    from run_smolvla import build_batch
    policy = load_policy()
    batch = int(args.sub_batch)
    obs, ref = {}, {}
    with torch.inference_mode():
        for nm, off in OBS_SEEDS.items():
            g = torch.Generator().manual_seed(off)
            obs[nm] = build_batch(policy, "cuda", g, B=batch)
        for nm in sorted(obs):
            b, n = obs[nm]
            ref[nm] = policy.predict_action_chunk(b, noise=n).cpu()
    plan = _plan("max-autotune")
    if args.sub_mode == "pin":
        from ai_compiler.autotune_pin import AutotunePin
        table = AutotunePin.load(args.sub_table)
        wrapper = AutotunePin(table, mode="pin")
        rec = run_install(policy, obs, ref, plan, pin=wrapper,
                          iters=0, label=args.sub_label)
    else:
        from ai_compiler.autotune_pin import AutotunePin
        wrapper = AutotunePin(mode="capture", record=True)
        rec = run_install(policy, obs, ref, plan, capture=wrapper,
                          iters=0, label=args.sub_label)
    Path(args.sub_out).write_text(json.dumps(rec, indent=1))
    print(f"[sub {args.sub_label}] done gate_all={rec.get('gate_all_obs')} "
          f"worst={rec.get('worst_obs_max')}", flush=True)
    return 0


# ----------------------------------------------------------------- parent
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", default="parent", choices=["parent", "sub"])
    ap.add_argument("--sub-mode", default="capture")
    ap.add_argument("--sub-table", default="")
    ap.add_argument("--sub-out", default="")
    ap.add_argument("--sub-label", default="sub")
    ap.add_argument("--sub-batch", type=int, default=1)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--no-b2", action="store_true")
    ap.add_argument("--tag", default="t25c")
    args = ap.parse_args()
    if args.role == "sub":
        return run_sub(args)

    global torch
    import torch
    assert torch.cuda.is_available(), "GPU node required"
    fx_cache = os.environ.get("TORCHINDUCTOR_FX_GRAPH_CACHE")
    assert fx_cache == "0", (
        "TORCHINDUCTOR_FX_GRAPH_CACHE must be '0' for this probe (fx-cache "
        f"hits would mask autotune variance); got {fx_cache!r}")
    print(f"hostname: {os.uname().nodename}", flush=True)
    os.system("nvidia-smi --query-gpu=name,driver_version --format=csv,noheader")
    print("torch", torch.__version__, "cuda ok",
          torch.cuda.get_device_capability(0), flush=True)
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)

    from p2_multilevel import load_policy
    from run_smolvla import build_batch
    from ai_compiler.autotune_pin import AutotunePin

    policy = load_policy()
    batch = args.batch
    obs = {}
    for nm, off in OBS_SEEDS.items():
        g = torch.Generator().manual_seed(off)
        obs[nm] = build_batch(policy, "cuda", g, B=batch)

    out = {"protocol": {
               "phase": "task25c_autotune_pin_probe",
               "gate": f"max_abs < {MAX_ABS_GATE} vs eager ref on ALL obs "
                       f"{sorted(OBS_SEEDS)} (seeds {list(OBS_SEEDS.values())})",
               "decision_rule": "DETERMINISTIC = C bit-identity + fp identical "
                                "+ zero misses; FAST = + paired <= -0.3ms + "
                                "census mechanism; see module docstring",
               "fx_graph_cache": "0 (forced)",
               "rounds": args.rounds, "iters": args.iters,
               "warmup": args.warmup, "batch": batch},
           "eager_ref": {}, "phases": {}}
    res_path = ROOT / "results" / f"task25c_pin_probe_{args.tag}.json"

    def persist():
        res_path.parent.mkdir(parents=True, exist_ok=True)
        res_path.write_text(json.dumps(out, indent=1))

    # eager reference on all obs (kept OUT of the JSON — tensors only;
    # the JSON records bit-hashes for audit)
    ref = {}
    with torch.inference_mode():
        for nm in sorted(obs):
            b, n = obs[nm]
            ref[nm] = policy.predict_action_chunk(b, noise=n).cpu().clone()
    out["eager_ref"] = {"obs": sorted(ref), "seeds": dict(OBS_SEEDS),
                        "bit_hashes": {nm: _bit_hash(v)
                                       for nm, v in sorted(ref.items())}}

    ncm = NativeCacheManager()
    ncm.snapshot_pristine()
    plan_ro = _plan("reduce-overhead")
    plan_ma = _plan("max-autotune")
    pin_path = ROOT / "results" / f"autotune_pin_denoise_{args.tag}.json"

    try:
        # ---- A0: base context install -----------------------------------
        # A0 doubles as the base numerics ENVELOPE for the parity gate:
        # the accepted base system's own per-obs deviation from eager.
        print("[A0] base install (context + parity envelope)", flush=True)
        cap0 = AutotunePin(mode="capture", record=True)
        r = run_install(policy, obs, ref, plan_ro, capture=cap0,
                        iters=args.iters, warmup=args.warmup, label="A0_base")
        out["phases"]["A0_base"] = r
        base_envelope = r.get("obs_max_abs") if not r.get("error") else None
        out["protocol"]["base_envelope"] = base_envelope
        out["protocol"]["parity_margin"] = PARITY_MARGIN
        persist()

        # ---- A: characterization (ma system) -----------------------------
        # (rec, capture-wrapper) pairs: the wrapper objects stay alive so
        # phase B can export the decision table of any install directly.
        print("[A] characterization installs", flush=True)
        a_recs, a_pairs = [], []
        for label in ("A1_ma_warm", "A2_ma_warm"):
            cap = AutotunePin(mode="capture", record=True)
            r = run_install(policy, obs, ref, plan_ma, capture=cap,
                            iters=args.iters, warmup=args.warmup, label=label)
            a_recs.append(r); a_pairs.append((r, cap))
            print(f"[A] {label} gate_all={r.get('gate_all_obs')} "
                  f"worst={r.get('worst_obs_max')} fp={r.get('selection_fp')}",
                  flush=True)
        ncm.move_aside()  # cold regime from here on
        for label in ("A3_ma_cold", "A4_ma_cold"):
            cap = AutotunePin(mode="capture", record=True)
            r = run_install(policy, obs, ref, plan_ma, capture=cap,
                            iters=args.iters, warmup=args.warmup, label=label)
            a_recs.append(r); a_pairs.append((r, cap))
            print(f"[A] {label} gate_all={r.get('gate_all_obs')} "
                  f"worst={r.get('worst_obs_max')} fp={r.get('selection_fp')}",
                  flush=True)
        # cross-process cold install
        sub_out = _artifacts_root() / "task25c" / f"sub_A5_{args.tag}.json"
        sub_out.parent.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, str(Path(__file__).resolve()),
               "--role", "sub", "--sub-mode", "capture",
               "--sub-out", str(sub_out), "--sub-label", "A5_ma_cold_sub",
               "--sub-batch", str(batch)]
        t0 = time.perf_counter()
        cp = subprocess.run(cmd, capture_output=True, text=True)
        print("[A] sub A5 rc=", cp.returncode, cp.stdout[-400:], flush=True)
        if cp.returncode == 0 and sub_out.is_file():
            r5 = json.loads(sub_out.read_text())
            r5["subprocess_s"] = round(time.perf_counter() - t0, 1)
            a_recs.append(r5)
        out["phases"]["A_characterization"] = a_recs
        # drift analysis
        fps = [r.get("selection_fp") for r in a_recs]
        bits = {nm: [r.get("obs_bit_hashes", {}).get(nm) for r in a_recs]
                for nm in OBS_SEEDS}
        out["phases"]["A_drift_analysis"] = {
            "n_installs": len(a_recs),
            "distinct_selection_fingerprints": sorted(set(fps)),
            "distinct_bit_hashes_per_obs": {nm: sorted(set(v))
                                            for nm, v in bits.items()},
            "gate_per_install": [{"label": r.get("label"),
                                  **dict(zip(("passed", "reason"),
                                             gate_check(r, base_envelope)))}
                                 for r in a_recs],
            "worst_per_install": [r.get("worst_obs_max") for r in a_recs],
        }
        persist()

        # ---- B: golden capture -------------------------------------------
        # Golden = an install whose OWN decisions (live capture wrapper)
        # both pass the gate and define the exported table — decisions and
        # gate verdict come from the SAME run (no cross-run mixing).
        print("[B] golden selection", flush=True)

        def _passes(r):
            return gate_check(r, base_envelope)[0]

        golden, golden_cap = None, None
        cands = [(r, c) for r, c in a_pairs if _passes(r)]
        if cands:
            golden, golden_cap = min(
                cands, key=lambda rc: (rc[0].get("worst_obs_max") or 9,
                                       rc[0].get("obs_max_abs", {}).get("A", 9)))
        recap_attempts = []
        attempt_i = 0
        while golden is None and attempt_i < 3:
            cap = AutotunePin(mode="capture", record=True)
            r = run_install(policy, obs, ref, plan_ma, capture=cap,
                            iters=0, label=f"B_recap{attempt_i}")
            recap_attempts.append({"gate_all": r.get("gate_all_obs"),
                                   "gate_obsA": r.get("gate_obsA"),
                                   "worst": r.get("worst_obs_max"),
                                   "fp": r.get("selection_fp")})
            a_recs.append(r)
            if _passes(r):
                golden, golden_cap = r, cap
            attempt_i += 1
            print(f"[B] recap {attempt_i} gate_all={r.get('gate_all_obs')}",
                  flush=True)
        out["phases"]["B_capture"] = {
            "gate": "obsA<0.03 + per-obs parity (see gate_check)",
            "recap_attempts": recap_attempts,
            "golden_label": golden.get("label") if golden else None,
            "golden_worst": golden.get("worst_obs_max") if golden else None,
            "golden_obs_max": golden.get("obs_max_abs") if golden else None,
            "golden_fp": golden.get("selection_fp") if golden else None,
            "all_installs": [{k: r.get(k) for k in
                              ("label", "gate_all_obs", "gate_obsA",
                               "worst_obs_max", "selection_fp",
                               "obs_max_abs")} for r in a_recs],
        }
        if golden is None:
            out["verdict"] = {"overall": "NO-GOLDEN",
                              "note": "no install passed the gate; "
                                      "distribution reported for decision"}
            persist()
            print("VERDICT: NO-GOLDEN", flush=True)
            return 0
        golden_table = golden_cap.build_table(
            extra_meta={"golden_label": golden.get("label"),
                        "golden_fp": golden.get("selection_fp")})
        AutotunePin.save(golden_table, pin_path)
        out["phases"]["B_capture"]["golden_export"] = {
            "table_path": str(pin_path),
            "table_summary": golden_cap.summary(),
        }
        persist()

        # ---- C: pin validation --------------------------------------------
        print("[C] pin validation installs", flush=True)
        ncm.restore_pristine()  # C/D run against the pristine native state
        table = AutotunePin.load(pin_path)
        c_recs = []
        for i in range(4):
            pin = AutotunePin(table, mode="pin")
            r = run_install(policy, obs, ref, plan_ma, pin=pin,
                            iters=args.iters, warmup=args.warmup,
                            label=f"C{i+1}_pin")
            c_recs.append(r)
            print(f"[C] C{i+1} gate_all={r.get('gate_all_obs')} "
                  f"worst={r.get('worst_obs_max')} "
                  f"rebmk={r.get('pin_stats', {}).get('rebmk')} "
                  f"misses={r.get('pin_stats', {}).get('misses')}", flush=True)
        sub_out2 = _artifacts_root() / "task25c" / f"sub_C5_{args.tag}.json"
        cmd2 = [sys.executable, str(Path(__file__).resolve()),
                "--role", "sub", "--sub-mode", "pin",
                "--sub-table", str(pin_path),
                "--sub-out", str(sub_out2), "--sub-label", "C5_pin_sub",
                "--sub-batch", str(batch)]
        cp2 = subprocess.run(cmd2, capture_output=True, text=True)
        print("[C] sub C5 rc=", cp2.returncode, cp2.stdout[-400:], flush=True)
        if cp2.returncode == 0 and sub_out2.is_file():
            c_recs.append(json.loads(sub_out2.read_text()))

        det_checks = {}
        for nm in OBS_SEEDS:
            hashes = {r.get("obs_bit_hashes", {}).get(nm) for r in c_recs}
            det_checks[nm] = {"distinct": len(hashes),
                              "hashes": sorted(x for x in hashes if x)}
        fps_c = {r.get("selection_fp") for r in c_recs}
        stat_viol = []
        for r in c_recs:
            st = r.get("pin_stats", {})
            for k in ("misses", "rebmk", "pad_unknown"):
                if st.get(k, 0):
                    stat_viol.append({"label": r.get("label"), "stat": k,
                                      "value": st.get(k)})
            for k in ("pad_native", "bmt_native", "passthrough"):
                if st.get(k, 0):
                    stat_viol.append({"label": r.get("label"), "stat": k,
                                      "value": st.get(k), "soft": True})
        gate_results = [{"label": r.get("label"),
                         **dict(zip(("passed", "reason"),
                                    gate_check(r, base_envelope)))}
                        for r in c_recs]
        gated = all(g["passed"] for g in gate_results)
        # DETERMINISM is gate-independent (selection property, not numerics)
        deterministic = (all(v["distinct"] == 1 for v in det_checks.values())
                         and len(fps_c) == 1 and not stat_viol)
        out["phases"]["C_pin_validation"] = {
            "installs": [{k: r.get(k) for k in
                          ("label", "install_s", "gate_all_obs", "gate_obsA",
                           "finite", "obs_max_abs", "obs_bit_hashes",
                           "selection_fp", "pin_stats", "pin_summary",
                           "p50A")}
                         for r in c_recs],
            "bit_identity_checks": det_checks,
            "distinct_fingerprints": sorted(fps_c),
            "stat_violations": stat_viol,
            "gate_results": gate_results,
            "gated": gated,
            "deterministic": deterministic,
        }
        out["verdict"] = out.get("verdict", {})
        out["verdict"]["deterministic"] = deterministic
        out["verdict"]["gated"] = gated
        persist()

        # ---- D: paired perf + census ---------------------------------------
        print("[D] paired perf", flush=True)
        from task25b_maxautotune import _kernel_census
        arm_mode = {"base": plan_ro, "base_dup": plan_ro,
                    "pin": plan_ma, "pin_dup": plan_ma}
        names = list(arm_mode)
        d_rounds = []
        for rnd in range(args.rounds):
            order = names[rnd % 4:] + names[:rnd % 4]
            rrec = {"order": order, "arms": {}}
            for aname in order:
                pl = arm_mode[aname]
                if aname.startswith("pin"):
                    pin = AutotunePin(table, mode="pin")
                    r = run_install(policy, obs, ref, pl, pin=pin,
                                    iters=args.iters, warmup=args.warmup,
                                    label=f"D_r{rnd}_{aname}")
                else:
                    r = run_install(policy, obs, ref, pl,
                                    iters=args.iters, warmup=args.warmup,
                                    label=f"D_r{rnd}_{aname}")
                rrec["arms"][aname] = {k: r.get(k) for k in
                                       ("install_s", "p50A", "gate_all_obs",
                                        "worst_obs_max")}
                print(f"[D r{rnd}] {aname:9s} p50A={r.get('p50A')} "
                      f"install_s={r.get('install_s')} "
                      f"gate={r.get('gate_all_obs')}", flush=True)
            d_rounds.append(rrec)

        def _paired(a, b):
            vals = []
            for rrec in d_rounds:
                va = rrec["arms"].get(a, {}).get("p50A")
                vb = rrec["arms"].get(b, {}).get("p50A")
                if va is not None and vb is not None:
                    vals.append(round(va - vb, 3))
            return vals

        paired = _paired("pin", "base")
        noise_b = _paired("base_dup", "base")
        noise_p = _paired("pin_dup", "pin")
        med = statistics.median(paired) if paired else None

        # census: base vs pin (final installs)
        tdir = _artifacts_root() / "task25c" / "traces"
        tdir.mkdir(parents=True, exist_ok=True)
        census = {}
        for aname, pl, use_pin in (("base", plan_ro, False),
                                   ("pin", plan_ma, True)):
            try:
                if use_pin:
                    pin = AutotunePin(table, mode="pin")
                    pin.install()
                try:
                    with torch.inference_mode():
                        from ai_compiler.compiler import execute_plan
                        _s, _r, cleanup = execute_plan(
                            policy, obs["A"][0], obs["A"][1], pl)
                        try:
                            census[aname] = _kernel_census(
                                policy.predict_action_chunk,
                                obs["A"][0], obs["A"][1],
                                tdir / f"{aname}_{args.tag}.json")
                        finally:
                            cleanup(); gc.collect(); torch.cuda.empty_cache()
                finally:
                    if use_pin:
                        pin.uninstall()
            except Exception as e:
                census[aname] = {"error": f"{type(e).__name__}: {e}"}
            print(f"[D census {aname}] {census[aname].get('families')}",
                  flush=True)

        def _fam(c, name):
            return c.get("families", {}).get(name, {})
        mech = bool(
            _fam(census.get("pin", {}), "cutlass_tc").get("launches", 1e9)
            < _fam(census.get("base", {}), "cutlass_tc").get("launches", 0)
            and any("triton_tem_fused" in k["name"]
                    for k in census.get("pin", {}).get("top_kernels", [])))
        fast = bool(med is not None and med <= -0.3 and mech)
        out["phases"]["D_paired_perf"] = {
            "rounds": d_rounds,
            "paired_pin_minus_base": paired,
            "median_pin_minus_base": med,
            "noise_base_dup": noise_b, "noise_pin_dup": noise_p,
            "census": census, "mechanism_visible": mech, "fast": fast,
        }
        out["verdict"]["fast"] = fast
        overall = ("PINNED-ADOPT-CANDIDATE"
                   if deterministic and gated and fast else
                   "PINNED-REGRESSED" if deterministic and fast else
                   "PINNED-SLOW" if deterministic else
                   "NOT-DETERMINISTIC")
        out["verdict"]["overall"] = overall
        persist()

        # ---- F: B=2 workload (optional) ------------------------------------
        if not args.no_b2:
            print("[F] B=2 workload", flush=True)
            out["phases"]["F_b2"] = run_b2(policy, ref, obs, args, table,
                                           AutotunePin, pin_ro=None)
            persist()

        print("VERDICT:", out["verdict"], flush=True)
    finally:
        ncm.restore_pristine()
        persist()
    return 0


def run_b2(policy, ref1, obs1, args, table_b1, AutotunePin, pin_ro=None):
    """B=2 workload: capture golden + 2 pinned installs (bit-identity)."""
    import torch
    from p2_multilevel import load_policy  # noqa: F401
    from run_smolvla import build_batch
    res = {"batch": 2}
    obs2, ref2 = {}, {}
    with torch.inference_mode():
        for nm in ("A", "B", "C"):
            g = torch.Generator().manual_seed(OBS_SEEDS[nm])
            obs2[nm] = build_batch(policy, "cuda", g, B=2)
        for nm in sorted(obs2):
            b, n = obs2[nm]
            ref2[nm] = policy.predict_action_chunk(b, noise=n).cpu().clone()
    plan_ma2 = _plan("max-autotune")
    cap = AutotunePin(mode="capture", record=True)
    r_cap = run_install(policy, obs2, ref2, plan_ma2, capture=cap,
                        iters=0, label="F_b2_capture")
    res["capture"] = {k: r_cap.get(k) for k in
                      ("gate_all_obs", "gate_obsA", "worst_obs_max",
                       "obs_max_abs", "obs_bit_hashes", "selection_fp")}
    if not (r_cap.get("gate_obsA") and r_cap.get("gate_all_obs")):
        res["note"] = ("B=2 capture did not pass the strict gate; pinned "
                       "validation still run for bit-identity only")
    t2 = cap.build_table(extra_meta={"workload": "B=2",
                                     "golden_label": "F_b2_capture"})
    p2 = ROOT / "results" / f"autotune_pin_denoise_{args.tag}_b2.json"
    AutotunePin.save(t2, p2)
    res["table_path"] = str(p2)
    res["table_summary"] = cap.summary()
    table2 = AutotunePin.load(p2)
    pins = []
    for i in range(2):
        pin = AutotunePin(table2, mode="pin")
        r = run_install(policy, obs2, ref2, plan_ma2, pin=pin, iters=0,
                        label=f"F_b2_pin{i+1}")
        pins.append({k: r.get(k) for k in
                     ("gate_all_obs", "worst_obs_max", "obs_max_abs",
                      "obs_bit_hashes", "selection_fp", "pin_stats")})
        print(f"[F] b2 pin{i+1} gate_all={r.get('gate_all_obs')} "
              f"worst={r.get('worst_obs_max')}", flush=True)
    res["pinned_installs"] = pins
    bits_ident = all(
        len({p["obs_bit_hashes"].get(nm) for p in pins} |
            {r_cap["obs_bit_hashes"].get(nm)}) == 1
        for nm in ("A", "B", "C"))
    res["bit_identity_incl_capture"] = bits_ident
    res["fps_distinct"] = len({p["selection_fp"] for p in pins})
    return res


if __name__ == "__main__":
    sys.exit(main())