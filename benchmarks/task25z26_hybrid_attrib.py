"""Task 25z26 — HYBRID per-slot attribution: keep the EXHAUSTIVE M=50 perf
win, revert the slots that break the never-relaxed numerics gate.

25z25 (job 29859) concluded EXHAUSTIVE_VARYING_GATE_FAIL with three
decisive findings:
  1. DETERMINISM SOLVED — every RP arm pinned 400/400 GEMM + 2681/2681 pw
     + 68/68 fusion with 0 miss / 0 rebmk / 0 freeze. The autotune
     selection-variance problem is a solved function of the table.
  2. EXHAUSTIVE PERF REAL — 13/13 GEMM slots flip to a faster template
     (-14%..-35%); 6 of them are cuBLAS mm-cqrj -> triton_mm on the M=50
     denoise residual (the directive's focus).
  3. GATE BINDS ON obsF — 2/3 draws fail obsF (hard 0.03 ceiling, tiny
     headroom); att3 had obsC margin +0.005126 (10x REF_A4) yet failed
     obsF=0.032772. The drift is systematic, not noise, and draw-dependent
     (8/10 slots' EXHAUSTIVE argmin drifts across captures).

This task converts the perf win into a DETERMINISTIC, GATE-PASSING hybrid:
per GEMM slot pick EXHAUSTIVE (att3 winner) or DEFAULT (force the DEF
winner's stored timing to min(others)*0.5 so the pin argmin reverts it).
The 13 DEFAULT winners are all present in the att3 EXHAUSTIVE candidate
sets (verified), so forcing is always constructible. Reverting a slot to
cuBLAS removes its triton epilogue fusion, so the fusion STRUCTURE changes
-> the hybrid table is re-frozen (FRZ_h) then served (RP_h), exactly the
25z20/25z25 capture->freeze->replay pattern, now over a hand-built GEMM
table instead of a fresh EXHAUSTIVE capture.

Phase 1 group hypotheses (localize the drift, 2 configs):
  H_M50     revert the 7 triton->triton slots, KEEP the 6 cuBLAS->triton
            M=50 flips EXHAUSTIVE.  <- the directive's target: can the M=50
            perf win coexist with the gate?
  H_triton7 revert the 6 cuBLAS->triton slots, KEEP the 7 triton->triton
            flips EXHAUSTIVE.  <- if this passes but H_M50 fails, the M=50
            cuBLAS->triton flips are the drift source.

Per config: build hybrid GEMM table (pointwise/fusion cleared) -> FRZ_h
(pin: GEMM served w/ forced winners, pw+fusion frozen live, dump FULL
table) -> RP_h (pin FULL table: deterministic 6-obs -> gate). Clean =
no error AND gate AND misses==0 AND pw_freeze==0 AND rebmk==0 AND
hits==lookups AND pw_hits==pw_lookups AND fusion_freeze==0. Adopt the
first clean gate-PASS (prefers H_M50: runs first, keeps M=50 win).

Verdict:
  HYBRID_M50_PASS      -> H_M50 clean+gate PASS: M=50 perf win is
                          deterministic and gate-safe. Table saved.
  HYBRID_TRITON_PASS   -> H_M50 fail, H_triton7 clean+gate PASS: drift is
                          the cuBLAS->triton flips (perf win breaks gate).
  HYBRID_BOTH_PASS     -> both pass; adopt H_M50 (more perf, M=50 focus).
  HYBRID_BOTH_FAIL     -> neither clean+gate PASS: multi-slot drift;
                          Phase 2 = per-slot greedy / targeted revert.
  HYBRID_INCONCLUSIVE  -> a child errored or the hybrid build/verify failed.

Results -> results/task25z26_hybrid_attrib_{tag}.json
         + results/autotune_pin_denoise_t25z26_hybrid.json (adopted table).
Env: TORCHINDUCTOR_FX_GRAPH_CACHE=0; EXHAUSTIVE search space injected for
     every child (the att3 candidate sets ARE the EXHAUSTIVE space).
"""
from __future__ import annotations

import argparse, gc, itertools, json, os, shutil, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OBS_NAMES = ("A", "B", "C", "D", "E", "F")
# B-parameterized (mirrors task25z25_exhaustive_rebuild.py): B=1 defaults
# keep the recorded 25z26 behavior; B=2 uses the task25m envelope/key and
# the winner-only table_iter5 DEFAULT reference. B=2 REQUIRES --exh-table
# (a t25z36 B=2 EXHAUSTIVE capture); B=2 runs H_triton7 (revert cuBLAS-DEF,
# keep triton template swaps) FIRST — higher predicted gain and the B=1
# precedent that swaps are the gate-safe family.
BATCH = int(os.environ.get("FLOWSPEC_BATCH", "1"))
assert BATCH in (1, 2), BATCH
if BATCH == 2:
    ENVELOPE_SRC = ROOT / "results" / "task25m_b2_t25m.json"
    ENVELOPE_KEY = "envelope"
    EXH3_TABLE = None
    DEF_TABLE = ("/cluster/data/users/yjy/FlowSpec/artifacts/"
                 "task25m/table_iter5.json")
    HYBRID_OUT = "results/autotune_pin_b2_t25z26_hybrid.json"
    REF_A4 = None
else:
    ENVELOPE_SRC = ROOT / "results" / "task25c_pin_probe_t25c.json"
    ENVELOPE_KEY = "obs_max_abs"
    EXH3_TABLE = ("/cluster/data/users/yjy/FlowSpec/artifacts/"
                  "task25z25_t25z25_att3_1796963871/gemm_pw_table.json")
    DEF_TABLE = "results/autotune_pin_denoise_t25z20_fusion.json"
    HYBRID_OUT = "results/autotune_pin_denoise_t25z26_hybrid.json"
    REF_A4 = {"A": "2da344061a2ff1b1", "B": "32bb98352f9dfe4a",
              "C": "e1df933d3c941244", "D": "ce74fc9813e08b8f",
              "E": "ed5e8b0b283026a4", "F": "e17efca27f583c1c"}
PIN_FORMAT = "flowspec-autotune-pin-v1"


def _plan_dict(table):
    d = {"graph_passes": ["per_request_licm", "fuse_shared_input_linears"],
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
    if table is not None:
        d["autotune_pin"] = table
    return d


def _run(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True,
                              timeout=30).stdout.strip()
    except Exception as e:
        return f"ERR {e}"


# ---------------------------------------------------------------- slots
def load_slots(table):
    """{(op, cache_key_str, prec): {cand_hash: timing}}."""
    out = {}
    for op, precs in (table.get("choices") or {}).items():
        for ck, byprec in precs.items():
            for prec, cands in byprec.items():
                out[(op, ck, prec)] = dict(cands)
    return out


def classify(def_table):
    """{(op,ck,prec): (def_winner_hash, is_cublas)} from the DEFAULT table."""
    cls = {}
    for k, cands in load_slots(def_table).items():
        if not cands:
            continue
        win = min(cands.items(), key=lambda kv: kv[1])[0]
        cls[k] = (win, win.startswith("mm-"))
    return cls


def build_hybrid(exh_table, cls, revert_keys):
    """Deep-copy the att3 EXHAUSTIVE table; for each revert slot force the
    DEFAULT winner's stored timing to min(others)*0.5 (strict argmin).
    Clear pointwise + fusion_timings (re-freeze under the hybrid structure).
    Returns (hybrid_table, forced_report)."""
    hybrid = json.loads(json.dumps(exh_table))
    hybrid["pointwise"] = {}
    hybrid["fusion_timings"] = {}
    forced = []
    for k in revert_keys:
        op, ck, prec = k
        def_win = cls[k][0]
        cands = hybrid["choices"].get(op, {}).get(ck, {}).get(prec)
        if cands is None:
            forced.append({"slot": f"{op}|{ck[:50]}|{prec}",
                           "status": "SLOT_MISSING"}); continue
        if def_win not in cands:
            forced.append({"slot": f"{op}|{ck[:50]}|{prec}",
                           "status": "DEF_WIN_ABSENT"}); continue
        others = [t for c, t in cands.items() if c != def_win]
        newt = (min(others) * 0.5) if others else 1e-9
        cands[def_win] = newt
        forced.append({"slot": f"{op}|{ck[:50]}|{prec}",
                       "def_win": def_win, "forced_ms": round(newt, 9),
                       "status": "FORCED"})
    return hybrid, forced


def verify_hybrid(hybrid, cls, revert_keys):
    """Per-slot argmin of the built hybrid must match intent: revert slots
    -> DEFAULT winner; safe slots -> att3 EXHAUSTIVE winner (recomputed)."""
    mism = []
    rev = set(revert_keys)
    for k, cands in load_slots(hybrid).items():
        if not cands:
            continue
        win = min(cands.items(), key=lambda kv: kv[1])[0]
        if k in rev:
            if win != cls[k][0]:
                mism.append({"slot": f"{k[0]}|{k[1][:50]}", "kind": "revert",
                             "got": win[:30], "want": cls[k][0][:30]})
    return mism


# ---------------------------------------------------------------- child
def child(json_out: Path, role: str, table: str):
    """role: FRZ (pin GEMM-only hybrid -> freeze pw+fusion, dump FULL table)
    | RP (pin FULL hybrid -> deterministic 6-obs -> gate). Pin mode only."""
    assert os.environ.get("TORCHINDUCTOR_FX_GRAPH_CACHE") == "0"
    import torch
    from torch._inductor import config as _cfg
    assert torch.cuda.is_available(), "GPU node required"
    out = {"role": role, "pid": os.getpid(),
           "search_space": str(getattr(_cfg, "max_autotune_gemm_search_space",
                                       "?")),
           "search_space_env": os.environ.get(
               "TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_SEARCH_SPACE"),
           "cache_root": os.environ.get("TORCHINDUCTOR_CACHE_DIR", "?"),
           "board": (_run(["nvidia-smi", "-L"]).splitlines() or ["?"])[0]}
    print(f"[child {role}] search_space={out['search_space']} "
          f"{out['board']}", flush=True)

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
    ref = {}
    with torch.inference_mode():
        for nm in sorted(obs):
            b, n = obs[nm]
            ref[nm] = policy.predict_action_chunk(b, noise=n).cpu().clone()
    print(f"[child {role}] preamble done", flush=True)

    plan = CompilePlan.from_dict(_plan_dict(table))
    assert not plan.validate()
    assert plan.autotune_pin == table
    import torch._functorch.aot_autograd as aot_mod
    aot_mod.AOT_COUNTER = itertools.count(0)

    import ai_compiler.autotune_pin as ap
    envelope = (json.loads(ENVELOPE_SRC.read_text())
                ["phases"]["A0_base"][ENVELOPE_KEY])
    rec = {}
    rep = None
    captured = []
    orig_init = ap.AutotunePin.__init__

    def _patched(self, *a, **k):
        orig_init(self, *a, **k)
        self.forensics = []
        captured.append(self)

    ap.AutotunePin.__init__ = _patched
    try:
        with torch.inference_mode():
            _s, rep, cleanup = execute_plan(policy, obs["A"][0],
                                            obs["A"][1], plan)
            bits, om, finite = {}, {}, True
            for nm in sorted(obs):
                b, n = obs[nm]
                o = policy.predict_action_chunk(b, noise=n).cpu()
                bits[nm] = t25c._bit_hash(o)
                finite = finite and bool(torch.isfinite(o).all())
                om[nm] = round((o - ref[nm]).abs().max().item(), 6)
            cleanup()
        rec["obs_bit_hashes"] = bits
        rec["obs_max_abs"] = om
        rec["finite"] = finite
        rec["gate_pass"], rec["gate_reason"] = t25c.gate_check(rec, envelope)
        rec["match_REF_A4"] = (bits == REF_A4) if REF_A4 else None
    except Exception as e:
        import traceback; traceback.print_exc()
        rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
        try:
            cleanup()
        except Exception:
            pass
    finally:
        ap.AutotunePin.__init__ = orig_init
        gc.collect(); torch.cuda.empty_cache()

    if captured:
        p = captured[-1]
        fs = (rep or {}).get("autotune_pin", {}).get("final_stats", {})
        rec["pin_stats"] = {k: fs.get(k) for k in
                            ("lookups", "hits", "misses", "rebmk",
                             "pw_lookups", "pw_hits", "pw_freeze",
                             "pw_reuse", "pw_recompile",
                             "kernel_perf_bypass", "fusion_lookups",
                             "fusion_hits", "fusion_freeze")}
        rec["fusion_timings"] = {
            k: v for k, v in (p.table.get("fusion_timings") or {}).items()}
        rec["n_pw_frozen"] = len(p.table.get("pointwise") or {})
        # Task 25z40: dump the forensic sink (GEMM hit served-vs-recorded
        # winner drift + pw census). The child env always enables it
        # (_patched __init__ sets forensics=[]); 25z38 captured it but
        # never wrote it out, which blocked the 25z39 V_FAIL diagnosis.
        rec["forensics"] = (p.forensics or [])[:5000]
        if role == "FRZ":
            # dump the FULL served table (forced GEMM + frozen pw + fusion)
            full = {"format": PIN_FORMAT, "meta": dict(p.meta),
                    **{k: v for k, v in p.table.items()}}
            (json_out.parent / "full_table.json").write_text(
                json.dumps(full, indent=1))
            rec["full_table_path"] = str(json_out.parent / "full_table.json")
            rec["full_n_pw"] = len(full.get("pointwise") or {})
            rec["full_n_fusion"] = len(full.get("fusion_timings") or {})
    out["canary"] = rec
    json_out.write_text(json.dumps(out, indent=1))
    print(f"[child {role}] A={(rec.get('obs_bit_hashes') or {}).get('A')} "
          f"gate={rec.get('gate_pass')} n_pw={rec.get('n_pw_frozen')} "
          f"full_pw={rec.get('full_n_pw')} full_fus={rec.get('full_n_fusion')} "
          f"err={rec.get('error')}", flush=True)
    return 0


def _spawn(tag, cfg, role, cache_root, table, res_path, out):
    env = os.environ.copy()
    env["TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_SEARCH_SPACE"] = "EXHAUSTIVE"
    env["TRITON_CACHE_DIR"] = str(cache_root / "triton")
    env["TORCHINDUCTOR_CACHE_DIR"] = str(cache_root / "inductor")
    env["XDG_CACHE_HOME"] = str(cache_root / "xdg")
    cj = cache_root / f"child_{cfg}_{role}.json"
    t0 = time.time()
    rc = subprocess.call([sys.executable, __file__, "--child", "--role",
                          role, "--table", table or "",
                          "--json-out", str(cj)], env=env)
    dt = time.time() - t0
    rec = {"rc": rc, "seconds": round(dt, 1), "role": role, "cfg": cfg}
    if cj.exists():
        rec.update(json.loads(cj.read_text()))
    out["arms"].setdefault(cfg, {})[role] = rec
    res_path.write_text(json.dumps(out, indent=1))
    print(f"[parent] {cfg} {role}: rc={rc} {dt:.0f}s", flush=True)
    return rec


def _can(r):
    return (r or {}).get("canary") or {}


def _cfg_dirs(data: Path, tag: str, cfg: str):
    root = data / "artifacts" / f"task25z26_{tag}_{cfg}_{int(time.time())}"
    for sub in ("triton", "inductor", "xdg"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    return root


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="t25z26")
    ap.add_argument("--child", action="store_true")
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--role", default="RP")
    ap.add_argument("--table", default=None)
    ap.add_argument("--exh-table", default=None,
                    help="EXHAUSTIVE capture gemm_pw_table.json "
                         "(required for BATCH=2; defaults to the B=1 "
                         "25z25 att3 capture)")
    args = ap.parse_args()
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "benchmarks"))
    if args.child:
        return child(Path(args.json_out), args.role, args.table or None)

    import torch  # noqa: F401
    assert torch.cuda.is_available(), "GPU node required"
    assert os.environ.get("TORCHINDUCTOR_FX_GRAPH_CACHE") == "0"
    print(f"[parent] hostname={os.uname().nodename} board={_run(['nvidia-smi', '-L'])[:90]}",
          flush=True)

    data = Path(os.environ.get(
        "FLOWSPEC_DATA", "/cluster/data/users/yjy/FlowSpec"))
    exh_src = args.exh_table or EXH3_TABLE
    assert exh_src, "BATCH=2 requires --exh-table (a t25z36 B=2 capture)"
    if BATCH == 2:
        cfg_order = ["H_triton7", "H_M50"]  # revert cuBLAS-DEF first:
        # higher predicted gain (swaps 18.14us vs flips 3.74us, §10.74) and
        # the B=1 precedent that triton->triton swaps are gate-safe.
    else:
        cfg_order = ["H_M50", "H_triton7"]
    res_path = ROOT / "results" / f"task25z26_hybrid_attrib_{args.tag}.json"
    out = {"protocol": {"phase": "task25z26_hybrid_attrib",
                        "batch": BATCH,
                        "envelope_src": str(ENVELOPE_SRC),
                        "envelope_key": ENVELOPE_KEY,
                        "exh_source": exh_src, "def_table": DEF_TABLE,
                        "gate": "never-relaxed (task25c rule)",
                        "configs": cfg_order},
           "arms": {}, "configs": {}}
    res_path.write_text(json.dumps(out, indent=1))

    # ---- build the slot classification + revert sets -------------------
    exh3 = json.loads(Path(exh_src).read_text())
    deft = json.loads((Path(DEF_TABLE) if Path(DEF_TABLE).is_absolute()
                       else ROOT / DEF_TABLE).read_text())
    cls = classify(deft)
    cublas_keys = [k for k, (w, ic) in cls.items() if ic]
    triton_keys = [k for k, (w, ic) in cls.items() if not ic]
    out["protocol"]["n_slots"] = len(cls)
    out["protocol"]["n_cublas_def"] = len(cublas_keys)
    out["protocol"]["n_triton_def"] = len(triton_keys)
    res_path.write_text(json.dumps(out, indent=1))
    print(f"[parent] slots={len(cls)} cuBLAS-DEF={len(cublas_keys)} "
          f"triton-DEF={len(triton_keys)}", flush=True)

    # H_M50 = revert triton-DEF slots (keeps cuBLAS->triton flips);
    # H_triton7 = revert cuBLAS-DEF slots (keeps triton template swaps).
    # Run order per cfg_order (B=1: H_M50 first; B=2: H_triton7 first).
    revert_map = {"H_M50": triton_keys, "H_triton7": cublas_keys}
    configs = [(name, revert_map[name]) for name in cfg_order]
    hybrid_out_path = ROOT / HYBRID_OUT
    adopted = None

    for cfg, revert_keys in configs:
        cache_root = _cfg_dirs(data, args.tag, cfg)
        cinfo = {"revert_n": len(revert_keys),
                 "keep_exhaustive_n": len(cls) - len(revert_keys)}
        out["configs"][cfg] = cinfo

        hybrid, forced = build_hybrid(exh3, cls, revert_keys)
        mism = verify_hybrid(hybrid, cls, revert_keys)
        cinfo["n_forced"] = sum(1 for f in forced if f["status"] == "FORCED")
        cinfo["verify_mismatches"] = mism
        hg_path = cache_root / "hybrid_gemm.json"
        hg_path.write_text(json.dumps(hybrid, indent=1))
        if mism or cinfo["n_forced"] != len(revert_keys):
            cinfo["verdict"] = f"BUILD_FAIL: mismatches={len(mism)} " \
                               f"forced={cinfo['n_forced']}/{len(revert_keys)}"
            out["configs"][cfg]["verdict"] = cinfo["verdict"]
            res_path.write_text(json.dumps(out, indent=1))
            print(f"[parent] {cfg} BUILD FAIL: {cinfo['verdict']}", flush=True)
            out["verdict"] = f"HYBRID_INCONCLUSIVE: {cfg} build failed " \
                             f"({cinfo['verdict']})"
            res_path.write_text(json.dumps(out, indent=1))
            print("VERDICT:", out["verdict"], flush=True)
            return 0

        # ---- FRZ_h: pin hybrid GEMM, freeze pw+fusion, dump full table --
        r_frz = _spawn(args.tag, cfg, "FRZ", cache_root, str(hg_path),
                       res_path, out)
        frz_can = _can(r_frz)
        full_path = cache_root / "full_table.json"
        if frz_can.get("error") or not full_path.exists():
            cinfo["verdict"] = f"INCONCLUSIVE: FRZ error={frz_can.get('error')}"
            out["verdict"] = f"HYBRID_INCONCLUSIVE: {cfg} FRZ failed " \
                             f"({frz_can.get('error')})"
            res_path.write_text(json.dumps(out, indent=1))
            print("VERDICT:", out["verdict"], flush=True)
            return 0
        cinfo["frz"] = {"n_pw_frozen": frz_can.get("full_n_pw"),
                        "n_fusion_frozen": frz_can.get("full_n_fusion"),
                        "pin_stats": frz_can.get("pin_stats")}
        print(f"[parent] {cfg} FRZ: {frz_can.get('full_n_pw')} pw + "
              f"{frz_can.get('full_n_fusion')} fusion frozen", flush=True)

        # ---- RP_h: pin FULL hybrid table -> deterministic -> gate -------
        r_rp = _spawn(args.tag, cfg, "RP", cache_root, str(full_path),
                      res_path, out)
        rp_can = _can(r_rp)
        ps = rp_can.get("pin_stats") or {}
        ffrz = ps.get("fusion_freeze")
        gate = rp_can.get("gate_pass")
        clean = (not rp_can.get("error") and gate
                 and ps.get("misses") == 0 and ps.get("pw_freeze") == 0
                 and ps.get("rebmk") == 0
                 and ps.get("hits") == ps.get("lookups")
                 and ps.get("pw_hits") == ps.get("pw_lookups")
                 and ffrz == 0)
        cinfo["rp"] = {"gate": gate, "gate_reason": rp_can.get("gate_reason"),
                       "obs_max_abs": rp_can.get("obs_max_abs"),
                       "hash_A": (rp_can.get("obs_bit_hashes") or {}).get("A"),
                       "match_REF_A4": rp_can.get("match_REF_A4"),
                       "fusion_freeze": ffrz, "pin_stats": ps,
                       "clean": clean}
        res_path.write_text(json.dumps(out, indent=1))
        om = rp_can.get("obs_max_abs") or {}
        print(f"[parent] {cfg} RP: gate={gate} obsA={om.get('A')} "
              f"obsC={om.get('C')} obsF={om.get('F')} clean={clean} "
              f"reason={rp_can.get('gate_reason')}", flush=True)

        if clean and gate and adopted is None:
            adopted = cfg
            shutil.copyfile(str(full_path), str(hybrid_out_path))
            cinfo["verdict"] = "ADOPTED (clean + gate PASS)"
            print(f"[parent] {cfg} ADOPTED -> {HYBRID_OUT}", flush=True)

    # ---- verdict -------------------------------------------------------
    m50 = out["configs"]["H_M50"].get("rp", {})
    tr7 = out["configs"]["H_triton7"].get("rp", {})
    m50_ok = m50.get("clean") and m50.get("gate")
    tr7_ok = tr7.get("clean") and tr7.get("gate")
    if BATCH == 2:
        nc = out["protocol"]["n_cublas_def"]
        nt = out["protocol"]["n_triton_def"]
        if adopted == "H_triton7":
            out["verdict"] = (
                f"HYBRID_TRITON_PASS_B2: H_triton7 ({nt} triton-DEF slots "
                f"EXHAUSTIVE template swaps kept, {nc} cuBLAS-DEF slots "
                f"reverted) clean + gate PASS at B=2. Template swaps are "
                f"the gate-safe family at B=2; the cuBLAS->triton flips "
                f"are the drift source. Table = {HYBRID_OUT}.")
        elif adopted == "H_M50":
            out["verdict"] = (
                f"HYBRID_M50_PASS_B2: H_triton7 FAIL but H_M50 ({nc} "
                f"cuBLAS-DEF EXHAUSTIVE kept, {nt} triton-DEF reverted) "
                f"clean + gate PASS at B=2: template swaps contribute to "
                f"the drift; the flips are gate-safe. Table = "
                f"{HYBRID_OUT}.")
        elif m50_ok and tr7_ok:
            out["verdict"] = (
                f"HYBRID_BOTH_PASS_B2: both configs clean + gate PASS at "
                f"B=2; adopted {adopted or 'H_triton7'} (first clean).")
        else:
            out["verdict"] = (
                f"HYBRID_BOTH_FAIL_B2: neither config clean+gate PASS at "
                f"B=2 (H_triton7 gate={tr7.get('gate')} "
                f"clean={tr7.get('clean')} obsA={tr7.get('obs_max_abs', {}).get('A')} "
                f"obsB={tr7.get('obs_max_abs', {}).get('B')}; H_M50 "
                f"gate={m50.get('gate')} clean={m50.get('clean')} "
                f"obsA={m50.get('obs_max_abs', {}).get('A')} "
                f"obsB={m50.get('obs_max_abs', {}).get('B')}). Multi-slot "
                f"drift; Phase 2 = per-slot greedy / targeted revert.")
    elif adopted == "H_M50":
        out["verdict"] = (
            f"HYBRID_M50_PASS: H_M50 (6 cuBLAS->triton M=50 flips "
            f"EXHAUSTIVE, 7 triton->triton reverted) is deterministic + "
            f"clean + gate PASS (obsF={m50.get('obs_max_abs', {}).get('F')}, "
            f"obsC={m50.get('obs_max_abs', {}).get('C')}). The M=50 denoise "
            f"GEMM perf win is gate-safe and deterministic. Table = "
            f"{HYBRID_OUT}. Next: robustness + capstone (perf).")
    elif adopted == "H_triton7":
        out["verdict"] = (
            f"HYBRID_TRITON_PASS: H_M50 FAIL (obsF="
            f"{m50.get('obs_max_abs', {}).get('F')}) but H_triton7 "
            f"(7 triton->triton EXHAUSTIVE, 6 cuBLAS->triton reverted) "
            f"clean + gate PASS. The M=50 cuBLAS->triton flips are the "
            f"drift source; the gate-safe EXHAUSTIVE win is the triton->"
            f"triton family. Table = {HYBRID_OUT}.")
    elif m50_ok and tr7_ok:
        out["verdict"] = (
            f"HYBRID_BOTH_PASS: both configs clean + gate PASS; adopted "
            f"H_M50 (M=50 focus). obsF H_M50="
            f"{m50.get('obs_max_abs', {}).get('F')} H_triton7="
            f"{tr7.get('obs_max_abs', {}).get('F')}.")
    else:
        out["verdict"] = (
            f"HYBRID_BOTH_FAIL: neither config clean+gate PASS "
            f"(H_M50 gate={m50.get('gate')} clean={m50.get('clean')} "
            f"obsF={m50.get('obs_max_abs', {}).get('F')}; H_triton7 "
            f"gate={tr7.get('gate')} clean={tr7.get('clean')} "
            f"obsF={tr7.get('obs_max_abs', {}).get('F')}). Multi-slot "
            f"drift; Phase 2 = per-slot greedy / targeted revert. The "
            f"EXHAUSTIVE direction is NOT closed (perf real, determinism "
            f"solved) — attribution narrows the culprit set.")
    res_path.write_text(json.dumps(out, indent=1))
    print("VERDICT:", out["verdict"], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())