"""Task 25z25 — EXHAUSTIVE B=1 rebuild, stage 2a (adoption loop, gate
early-stop).

25z24 FLIPS_FOUND: the EXHAUSTIVE GEMM search space beats DEFAULT on
8/13 M=50 denoise GEMM slots — 5 of them flip the cuBLAS winner
`mm-cqrjyn5jqdhj5` (the 32x32 wmma residual family, 592 launches/predict
per 25z22) to triton_mm at -18% to -30.6% per call; EXHAUSTIVE winners
use BLOCK_M=16/BLOCK_N=16 num_warps=1 fine tiles that fit M=50. Stage 2
turns that screening win into a DETERMINISTIC, gate-passing, perf-winning
system.

Flow (mirror 25z20 fusion-deterministic + 25z24 EXHAUSTIVE env; two
PROVEN code paths, not a new hybrid): per attempt, THREE child roles with
a per-attempt SHARED cache dir (selection is table-driven => cache only
affects compile speed, never the decision):
  CAP_EXH  EXHAUSTIVE capture (AutotunePin mode="capture" record=True,
           manual wrapper around a plan WITHOUT autotune_pin — the 25z24
           pattern). The first predict triggers the LAZY denoise
           max-autotune compile (25z22 lesson). build_table() materializes
           the EXHAUSTIVE GEMM+pw table (choices+pointwise+pad+bmt from
           the recorded lookup/pw/pad/bmt events). Also computes the 6 obs
           as an INFORMATIONAL first screen (the capture draw is native /
           not deterministic — its gate is not predictive, 25j lesson).
  FRZ      EXHAUSTIVE pin (plan autotune_pin = the CAP_EXH GEMM+pw table,
           NO fusion_timings — the 25z20 CAP pattern). GEMM+pw are served;
           the multi-template epilogue-fusion keys MISS and FREEZE
           (first valid live ms per key, setdefault). Dump the frozen
           {source-hash: ms} map + the 6 obs (informational).
  RP       EXHAUSTIVE pin (plan autotune_pin = the FULL table: GEMM+pw +
           the frozen fusion_timings — the 25z20 PIN pattern). EVERYTHING
           is served (zero benchmarks): the 6 obs are a deterministic
           synthetic draw. Gate-check them on their own merits (never
           relaxed) + require fusion_freeze==0 (the replay's fusion key
           set == the FRZ run's, i.e. the structure did NOT extend) +
           zero GEMM/pw misses/freezes/rebmks.

Adopt the first attempt whose RP is gate-PASS + clean. Retry up to
max_attempts (a fresh CAP_EXH is a fresh draw). Early-stop on the first
clean gate-passing table — stage 2b (robustness + capstone) is a separate
job. If every attempt fails the gate, the per-attempt RP bit-hash vectors
are kept so a STABLE-draw failure (EXHAUSTIVE argmin reproducible across
captures => the system deterministically misses the gate) is
distinguishable from a VARYING-draw failure (bad luck => more attempts or
a hybrid table).

Verdict:
  EXHAUSTIVE_GATE_PASS      -> deterministic table saved
                               (results/autotune_pin_denoise_t25z25_exh.json,
                               meta.gate_verified stamped after stage 2b).
  EXHAUSTIVE_STABLE_GATE_FAIL -> every RP draw identical AND gate FAIL:
                               the EXHAUSTIVE-selected system
                               deterministically misses the never-relaxed
                               gate; next = per-slot numerics attribution
                               (hybrid EXHAUSTIVE-on-safe-slots) or close.
  EXHAUSTIVE_VARYING_GATE_FAIL-> RP draws differed but none passed: more
                               attempts / hybrid / close decision.
  EXHAUSTIVE_INCONCLUSIVE   -> a capture/freeze child errored.

Results -> results/task25z25_exhaustive_rebuild_{tag}.json
Env: TORCHINDUCTOR_FX_GRAPH_CACHE=0 (asserted);
     TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_SEARCH_SPACE=EXHAUSTIVE (parent sets
     it for every child before torch import — the 25z24-proven injection).
"""
from __future__ import annotations

import argparse, gc, itertools, json, os, shutil, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OBS_NAMES = ("A", "B", "C", "D", "E", "F")
# B-parameterization (task 25z36, the B=2 pivot): FLOWSPEC_BATCH=2 switches
# obs construction (B), the envelope source/key, and the adopted-table path.
# Default 1 keeps the recorded B=1 behavior bit-identical. B=2 envelope =
# task25m_b2 A0_base.envelope (ceilings: A<0.03, C<0.033893, F<0.037088 —
# F LOOSER and C TIGHTER than B=1); REF_A4 holds B=1 reference hashes and
# is informational only (B=2 skips the comparison — no B=2 ref exists).
BATCH = int(os.environ.get("FLOWSPEC_BATCH", "1"))
assert BATCH in (1, 2), BATCH
if BATCH == 2:
    ENVELOPE_SRC = ROOT / "results" / "task25m_b2_t25m.json"
    ENVELOPE_KEY = "envelope"
    EXH_TABLE = "results/autotune_pin_b2_t25z25_exh.json"
else:
    ENVELOPE_SRC = ROOT / "results" / "task25c_pin_probe_t25c.json"
    ENVELOPE_KEY = "obs_max_abs"
    EXH_TABLE = "results/autotune_pin_denoise_t25z25_exh.json"
REF_A4 = {"A": "2da344061a2ff1b1", "B": "32bb98352f9dfe4a",
          "C": "e1df933d3c941244", "D": "ce74fc9813e08b8f",
          "E": "ed5e8b0b283026a4", "F": "e17efca27f583c1c"}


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


def child(json_out: Path, role: str, mode: str, table: str):
    """mode: "capture" (CAP_EXH, manual wrapper) | "pin" (FRZ/RP, plan axis).
    `table` is the autotune_pin path for pin mode (ignored for capture)."""
    assert os.environ.get("TORCHINDUCTOR_FX_GRAPH_CACHE") == "0"
    import torch
    from torch._inductor import config as _cfg
    assert torch.cuda.is_available(), "GPU node required"
    ss = str(getattr(_cfg, "max_autotune_gemm_search_space", "?"))
    out = {"role": role, "pid": os.getpid(), "mode": mode,
           "search_space": ss,
           "search_space_env": os.environ.get(
               "TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_SEARCH_SPACE"),
           "cache_root": os.environ.get("TORCHINDUCTOR_CACHE_DIR", "?"),
           "board": (_run(["nvidia-smi", "-L"]).splitlines() or ["?"])[0]}
    print(f"[child {role}] mode={mode} search_space={ss} {out['board']}",
          flush=True)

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
    with torch.inference_mode():  # eager preamble: ref + clock warm
        for nm in sorted(obs):
            b, n = obs[nm]
            ref[nm] = policy.predict_action_chunk(b, noise=n).cpu().clone()
    print(f"[child {role}] preamble done", flush=True)

    plan = CompilePlan.from_dict(_plan_dict(table if mode == "pin" else None))
    assert not plan.validate()
    if mode == "capture":
        assert not plan.autotune_pin
    else:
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
    cap_wrapper = None

    def _patched(self, *a, **k):
        orig_init(self, *a, **k)
        self.forensics = []
        captured.append(self)

    if mode == "pin":
        ap.AutotunePin.__init__ = _patched  # capture the plan-axis wrapper

    try:
        with torch.inference_mode():
            if mode == "capture":
                cap_wrapper = ap.AutotunePin(mode="capture", record=True)
                cap_wrapper.install()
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
        rec["match_REF_A4"] = (bits == REF_A4) if BATCH == 1 else None
    except Exception as e:
        import traceback; traceback.print_exc()
        rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
        try:
            cleanup()
        except Exception:
            pass
    finally:
        if mode == "pin":
            ap.AutotunePin.__init__ = orig_init
        gc.collect(); torch.cuda.empty_cache()

    if mode == "capture" and cap_wrapper is not None:
        cap_wrapper.uninstall()
        try:
            rec["table"] = cap_wrapper.build_table(
                extra_meta={"source": f"task25z25 {role} EXHAUSTIVE capture",
                            "workload": f"B={BATCH}"})
            rec["n_gemm_slots"] = sum(
                len(precs) for precs in
                (rec["table"].get("choices") or {}).values())
            rec["n_pw"] = len(rec["table"].get("pointwise") or {})
        except Exception as e:
            rec["table_error"] = repr(e)[:200]
        rec["pin_stats"] = dict(cap_wrapper.stats)
    if mode == "pin" and captured:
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
        rec["fusion_stats_live"] = {
            k: v for k, v in p.stats.items() if k.startswith("fusion")}
    out["canary"] = rec
    json_out.write_text(json.dumps(out, indent=1))
    ft = rec.get("fusion_timings") or {}
    print(f"[child {role}] A={(rec.get('obs_bit_hashes') or {}).get('A')} "
          f"gate={rec.get('gate_pass')} fusion_timings={len(ft)} "
          f"gemm_slots={rec.get('n_gemm_slots')} pw={rec.get('n_pw')} "
          f"fusion_freeze={(rec.get('pin_stats') or {}).get('fusion_freeze')} "
          f"err={rec.get('error')}", flush=True)
    return 0


def _attempt_dirs(data: Path, tag: str, it: int):
    root = data / "artifacts" / f"task25z25_{tag}_att{it}_{int(time.time())}"
    for sub in ("triton", "inductor", "xdg"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    return root


def _spawn(tag, it, role, mode, cache_root, table, res_path, out):
    env = os.environ.copy()
    env["TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_SEARCH_SPACE"] = "EXHAUSTIVE"
    env["TRITON_CACHE_DIR"] = str(cache_root / "triton")
    env["TORCHINDUCTOR_CACHE_DIR"] = str(cache_root / "inductor")
    env["XDG_CACHE_HOME"] = str(cache_root / "xdg")
    cj = cache_root / f"child_{role}.json"
    t0 = time.time()
    rc = subprocess.call([sys.executable, __file__, "--child", "--role",
                          role, "--mode", mode, "--table", table or "",
                          "--json-out", str(cj)], env=env)
    dt = time.time() - t0
    rec = {"rc": rc, "seconds": round(dt, 1), "role": role, "mode": mode}
    if cj.exists():
        rec.update(json.loads(cj.read_text()))
    out["arms"].setdefault(str(it), {})[role] = rec
    res_path.write_text(json.dumps(out, indent=1))
    print(f"[parent] att{it} {role} ({mode}): rc={rc} {dt:.0f}s", flush=True)
    return rec


def _can(r):
    return (r or {}).get("canary") or {}


def _hashes(r):
    return tuple(sorted((_can(r).get("obs_bit_hashes") or {}).items()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="t25z25")
    ap.add_argument("--child", action="store_true")
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--role", default="cap_exh")
    ap.add_argument("--mode", default="capture")
    ap.add_argument("--table", default=None)
    ap.add_argument("--max-attempts", type=int, default=3)
    args = ap.parse_args()
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "benchmarks"))
    if args.child:
        return child(Path(args.json_out), args.role, args.mode,
                     args.table or None)

    import torch  # noqa: F401
    assert torch.cuda.is_available(), "GPU node required"
    assert os.environ.get("TORCHINDUCTOR_FX_GRAPH_CACHE") == "0"
    print(f"[parent] hostname={os.uname().nodename} "
          f"search_space_env={os.environ.get('TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_SEARCH_SPACE')} "
          f"board={_run(['nvidia-smi', '-L'])[:110]}", flush=True)

    data = Path(os.environ.get(
        "FLOWSPEC_DATA", "/cluster/data/users/yjy/FlowSpec"))
    res_path = ROOT / "results" / f"task25z25_exhaustive_rebuild_{args.tag}.json"
    out = {"protocol": {"phase": "task25z25_exhaustive_rebuild",
                        "search_space": "EXHAUSTIVE",
                        "batch": BATCH,
                        "envelope_src": str(ENVELOPE_SRC),
                        "envelope_key": ENVELOPE_KEY,
                        "max_attempts": args.max_attempts,
                        "gate": "never-relaxed (task25c rule)",
                        "refs": ({"REF_A4": REF_A4} if BATCH == 1
                                 else {"note": "B=2: no REF_A4 comparison"})},
           "arms": {}, "attempts": []}
    res_path.write_text(json.dumps(out, indent=1))

    exh_table_path = ROOT / EXH_TABLE
    for it in range(1, args.max_attempts + 1):
        cache_root = _attempt_dirs(data, args.tag, it)
        att = {"iter": it, "cache_root": str(cache_root)}
        out["attempts"].append(att)

        # ---- CAP_EXH: EXHAUSTIVE capture -> GEMM+pw table -------------
        r_cap = _spawn(args.tag, it, "cap_exh", "capture", cache_root,
                       None, res_path, out)
        cap_can = _can(r_cap)
        if cap_can.get("error") or not cap_can.get("table"):
            att["verdict"] = f"INCONCLUSIVE: cap_exh error={cap_can.get('error')} table_error={cap_can.get('table_error')}"
            out["verdict"] = att["verdict"]
            res_path.write_text(json.dumps(out, indent=1))
            print("VERDICT:", att["verdict"], flush=True)
            return 0
        gemm_pw = cap_can["table"]
        gp_path = cache_root / "gemm_pw_table.json"
        gemm_pw_path = str(gp_path)
        # save with a path the child plan-axis can load (strict_meta off)
        gp_path.write_text(json.dumps(gemm_pw, indent=1))
        n_g = sum(len(p) for p in (gemm_pw.get("choices") or {}).values())
        att["cap"] = {"gemm_slots": n_g, "pw": len(gemm_pw.get("pointwise") or {}),
                      "obsA_screen": (cap_can.get("obs_max_abs") or {}).get("A"),
                      "gate_screen": cap_can.get("gate_pass")}
        print(f"[parent] att{it} CAP_EXH: {n_g} GEMM slots + "
              f"{att['cap']['pw']} pw (screen obsA={att['cap']['obsA_screen']} "
              f"gate={att['cap']['gate_screen']})", flush=True)

        # ---- FRZ: EXHAUSTIVE pin (GEMM+pw, no fusion) -> freeze fusion -
        r_frz = _spawn(args.tag, it, "frz", "pin", cache_root, gemm_pw_path,
                       res_path, out)
        frz_can = _can(r_frz)
        frozen = frz_can.get("fusion_timings") or {}
        if frz_can.get("error") or not frozen:
            att["verdict"] = f"INCONCLUSIVE: frz error={frz_can.get('error')} n_frozen={len(frozen)}"
            out["verdict"] = att["verdict"]
            res_path.write_text(json.dumps(out, indent=1))
            print("VERDICT:", att["verdict"], flush=True)
            return 0
        att["frz"] = {"n_frozen_fusion": len(frozen),
                      "fusion_stats": frz_can.get("fusion_stats_live")}
        print(f"[parent] att{it} FRZ: {len(frozen)} fusion keys frozen "
              f"{frz_can.get('fusion_stats_live')}", flush=True)

        # ---- build FULL table = GEMM+pw + frozen fusion_timings --------
        full = json.loads(json.dumps(gemm_pw))  # deep copy
        full["fusion_timings"] = frozen
        full.setdefault("meta", {})["fusion_timings_by"] = \
            f"task25z25 {args.tag} att{it}: {len(frozen)} EXHAUSTIVE fusion " \
            f"timings frozen from FRZ"
        full_p = cache_root / "full_table.json"
        full_p.write_text(json.dumps(full, indent=1))
        full_path = str(full_p)

        # ---- RP: EXHAUSTIVE pin (full table) -> deterministic -> gate --
        r_rp = _spawn(args.tag, it, "rp", "pin", cache_root, full_path,
                      res_path, out)
        rp_can = _can(r_rp)
        ps = rp_can.get("pin_stats") or {}
        ffrz = (rp_can.get("fusion_stats_live") or {}).get("fusion_freeze")
        gate = rp_can.get("gate_pass")
        clean = (not rp_can.get("error") and gate
                 and ps.get("misses") == 0 and ps.get("pw_freeze") == 0
                 and ps.get("rebmk") == 0
                 and ps.get("hits") == ps.get("lookups")
                 and ps.get("pw_hits") == ps.get("pw_lookups")
                 and ffrz == 0)
        att["rp"] = {"gate": gate, "gate_reason": rp_can.get("gate_reason"),
                     "obs_max_abs": rp_can.get("obs_max_abs"),
                     "hash_A": (rp_can.get("obs_bit_hashes") or {}).get("A"),
                     "match_REF_A4": rp_can.get("match_REF_A4"),
                     "fusion_freeze": ffrz, "pin_stats": ps,
                     "clean": clean}
        res_path.write_text(json.dumps(out, indent=1))
        print(f"[parent] att{it} RP: gate={gate} obsA="
              f"{(rp_can.get('obs_max_abs') or {}).get('A')} "
              f"obsC={(rp_can.get('obs_max_abs') or {}).get('C')} "
              f"fusion_freeze={ffrz} clean={clean}", flush=True)

        if clean:
            # ADOPT: save the full table as the deliverable candidate.
            shutil.copyfile(full_path, str(exh_table_path))
            out["verdict"] = (
                f"EXHAUSTIVE_GATE_PASS: att{it} RP is deterministic + clean "
                f"+ gate PASS (obsC={att['rp']['obs_max_abs'].get('C')}, "
                f"obsA={att['rp']['obs_max_abs'].get('A')}, fusion "
                f"{ps.get('fusion_hits')}/{ps.get('fusion_lookups')} 0-freeze, "
                f"GEMM {ps.get('hits')}/{ps.get('lookups')}, pw "
                f"{ps.get('pw_hits')}/{ps.get('pw_lookups')}). Table = "
                f"{EXH_TABLE}. Stage 2b = robustness + capstone.")
            out["adopted_attempt"] = it
            res_path.write_text(json.dumps(out, indent=1))
            print("VERDICT:", out["verdict"], flush=True)
            return 0

    # ---- no attempt passed the gate ------------------------------------
    all_hashes = [(_can(out["arms"][str(a["iter"])]["rp"]).get(
        "obs_bit_hashes") or {}) for a in out["attempts"]]
    distinct = len({json.dumps(h, sort_keys=True) for h in all_hashes})
    obsCs = [(a.get("rp", {}).get("obs_max_abs") or {}).get("C")
             for a in out["attempts"]]
    if distinct == 1:
        out["verdict"] = (
            f"EXHAUSTIVE_STABLE_GATE_FAIL: all {len(out['attempts'])} RP "
            f"draws IDENTICAL (A hash {out['attempts'][0]['rp']['hash_A']}) "
            f"and gate FAIL (obsC={obsCs}). The EXHAUSTIVE-selected system "
            f"is deterministic but misses the never-relaxed gate; next = "
            f"per-slot numerics attribution (hybrid EXHAUSTIVE-on-safe-"
            f"slots) or close the axis WITH DATA.")
    else:
        out["verdict"] = (
            f"EXHAUSTIVE_VARYING_GATE_FAIL: {distinct} distinct RP draws "
            f"across {len(out['attempts'])} attempts, none gate-PASS "
            f"(obsC={obsCs}); more attempts / hybrid / close decision.")
    res_path.write_text(json.dumps(out, indent=1))
    print("VERDICT:", out["verdict"], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())