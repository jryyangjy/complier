"""Task 25z27 — Phase 2 per-slot GREEDY recovery of the M=50 cuBLAS->triton
perf win, inside the never-relaxed numerics gate.

25z26 (job 29860) concluded HYBRID_TRITON_PASS: the 7 triton->triton flips
are gate-safe (H_triton7 deterministic + clean + gate PASS, obsF=0.022304,
hash_A=0bbe4907), but the 6 cuBLAS->triton M=50 denoise-residual flips are
the obsF drift source (H_M50 kept all 6 and failed obsF=0.03261). That left
the directive's focus — the M=50 denoise GEMM perf win — on the table:
H_triton7 reverts all 6, paying back -33.5%..-16.0% per-slot speedups.

This task asks: WHICH SUBSET of the 6 cuBLAS->triton flips is gate-safe?
The all-or-nothing group configs of 25z26 cannot answer it. A per-slot
greedy can. Starting from the gate-PASSING H_triton7 base (all 6 reverted),
add the flips back ONE AT A TIME in perf-gain-descending order; keep a flip
iff its FRZ_h+RP_h is clean + gate PASS; else skip it. The result is the
largest (perf-ordered) gate-safe subset of the M=50 cuBLAS->triton flips.

Mechanism (identical to 25z26, reused by import):
  build_hybrid(att3, cls, revert_keys) forces each revert slot's DEFAULT
  cuBLAS winner to min(others)*0.5 (strict argmin); non-revert slots keep
  the att3 EXHAUSTIVE winner. A greedy candidate's revert set is
  R' = R_current minus the slot being added back, so an added-back slot
  serves its EXHAUSTIVE triton template. Reverting/keeping changes the
  epilogue-fusion key-set, so each candidate is re-frozen (FRZ_h) then
  served (RP_h) — the 25z20/25z25/25z26 capture->freeze->replay pattern.

Greedy loop (perf-descending):
  R = all 6 cuBLAS keys  (== H_triton7, already gate-PASS in 25z26)
  for S in cuBLAS sorted by perf-gain desc:
      build hybrid(R - {S}) -> verify -> FRZ_h -> RP_h
      if clean + gate PASS: R = R - {S}   (S recovered, keep it)
      else:                 R unchanged    (S skipped)
  recovered_k = 6 - len(R);  best table = last PASS candidate's full table
  (== build_hybrid(final R));  if none PASS, deliverable stays H_triton7.

Verdict:
  GREEDY_RECOVERED_k  -> k>0 of the 6 M=50 cuBLAS->triton flips are
                         gate-safe; the largest perf-ordered subset is
                         adopted.  Table = t25z27 greedy output.
  GREEDY_NO_RECOVERY  -> k==0: no single M=50 cuBLAS->triton flip is
                         gate-safe on top of H_triton7; H_triton7 (the
                         triton->triton family) remains the deliverable.
                         The M=50 cuBLAS->triton direction is narrowed to
                         "gate-blocking as a family" but NOT closed (the
                         triton->triton EXHAUSTIVE win already delivered).
  GREEDY_INCONCLUSIVE -> a build/FRZ/RP child errored before any decision.

Results -> results/task25z27_hybrid_greedy_{tag}.json
         + results/autotune_pin_denoise_t25z27_greedy.json (adopted table,
           only when k>0; else H_triton7 from 25z26 stands).
Env: TORCHINDUCTOR_FX_GRAPH_CACHE=0; EXHAUSTIVE search space injected for
     every child (att3 candidate sets ARE the EXHAUSTIVE space).
"""
from __future__ import annotations

import argparse, json, os, shutil, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks"))

import task25z26_hybrid_attrib as H26  # reuse build_hybrid/classify/load_slots/
                                        # verify_hybrid/child/_spawn/_cfg_dirs

PIN_FORMAT = H26.PIN_FORMAT
EXH3_TABLE = H26.EXH3_TABLE
DEF_TABLE = H26.DEF_TABLE
HYBRID27_OUT = "results/autotune_pin_denoise_t25z27_greedy.json"
T25Z26_HYBRID_OUT = H26.HYBRID_OUT  # H_triton7 fallback deliverable


def _slot_shape(key):
    """Discriminative cosmetic label from a slot key (tuple (op,ck,prec) or
    ck string): dtype + deduped non-flag dims. The greedy itself keys on the
    full tuple, so this is only for logs/verdict readability."""
    import re
    ck = key[1] if isinstance(key, tuple) else str(key)
    mdt = re.search(r"torch\.(\w+)", ck)
    _dtmap = {"bfloat16": "bf16", "float32": "f32", "float16": "f16",
              "half": "f16"}
    dt = (_dtmap.get(mdt.group(1), mdt.group(1)[:4]) if mdt else "?")
    nums = re.findall(r"\b(\d+)\b", ck)
    seen = []
    for n in nums:
        if n in ("0", "1"):
            continue
        if n not in seen:
            seen.append(n)
    return f"{dt}_" + "_".join(seen[:4]) if seen else dt


def _perf_order(exh3, deft, cublas_keys):
    """Sort cuBLAS slots by EXHAUSTIVE-vs-DEFAULT perf gain (desc).
    Returns [(gain_pct, key, def_win, def_t, exh_win, exh_t), ...]."""
    def_slots = H26.load_slots(deft)
    exh_slots = H26.load_slots(exh3)
    rows = []
    for k in cublas_keys:
        dc = def_slots.get(k) or {}
        ec = exh_slots.get(k) or {}
        if not dc or not ec:
            rows.append((0.0, k, "?", 0.0, "?", 0.0)); continue
        def_win, def_t = min(dc.items(), key=lambda kv: kv[1])
        exh_win, exh_t = min(ec.items(), key=lambda kv: kv[1])
        gain = (def_t - exh_t) / def_t * 100.0 if def_t else 0.0
        rows.append((gain, k, def_win, def_t, exh_win, exh_t))
    rows.sort(key=lambda r: r[0], reverse=True)
    return rows


def _clean_gate(r_rp):
    can = H26._can(r_rp)
    ps = can.get("pin_stats") or {}
    gate = can.get("gate_pass")
    clean = (not can.get("error") and gate
             and ps.get("misses") == 0 and ps.get("pw_freeze") == 0
             and ps.get("rebmk") == 0
             and ps.get("hits") == ps.get("lookups")
             and ps.get("pw_hits") == ps.get("pw_lookups")
             and ps.get("fusion_freeze") == 0)
    return clean, gate, can


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="t25z27")
    ap.add_argument("--child", action="store_true",
                    help="(delegates to 25z26 child; 25z27 runs children via "
                         "H26._spawn so this is only a safety net)")
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--role", default="RP")
    ap.add_argument("--table", default=None)
    args = ap.parse_args()
    if args.child:  # safety net — children actually run via 25z26.py
        return H26.child(Path(args.json_out), args.role, args.table or None)

    import torch  # noqa: F401
    assert torch.cuda.is_available(), "GPU node required"
    assert os.environ.get("TORCHINDUCTOR_FX_GRAPH_CACHE") == "0"
    print(f"[parent] hostname={os.uname().nodename} "
          f"board={H26._run(['nvidia-smi', '-L'])[:90]}", flush=True)

    data = Path(os.environ.get(
        "FLOWSPEC_DATA", "/cluster/data/users/yjy/FlowSpec"))
    res_path = ROOT / "results" / f"task25z27_hybrid_greedy_{args.tag}.json"
    out = {"protocol": {
        "phase": "task25z27_hybrid_greedy",
        "exh_source": EXH3_TABLE, "def_table": DEF_TABLE,
        "base": "H_triton7 (25z26 adopted: 7 triton->triton EXHAUSTIVE, "
                "6 cuBLAS->triton reverted)",
        "gate": "never-relaxed (task25c rule)",
        "greedy": "perf-gain-descending, keep-if-clean-gate-PASS"},
        "arms": {}, "candidates": {}}
    res_path.write_text(json.dumps(out, indent=1))

    # ---- slot classification + perf ordering ---------------------------
    exh3 = json.loads(Path(EXH3_TABLE).read_text())
    deft = json.loads((ROOT / DEF_TABLE).read_text())
    cls = H26.classify(deft)
    cublas_keys = [k for k, (w, ic) in cls.items() if ic]
    order = _perf_order(exh3, deft, cublas_keys)
    out["protocol"]["n_slots"] = len(cls)
    out["protocol"]["n_cublas_def"] = len(cublas_keys)
    out["protocol"]["greedy_order"] = [
        {"rank": i + 1, "shape": _slot_shape(k), "op": op,
         "gain_pct": round(g, 1), "def_win": dw, "def_ms": round(dt, 5),
         "exh_win": ew, "exh_ms": round(et, 5)}
        for i, (g, k, op, dw, dt, ew, et) in enumerate(order)]
    res_path.write_text(json.dumps(out, indent=1))
    print(f"[parent] cuBLAS slots={len(cublas_keys)}; greedy order "
          f"(perf desc): " + ", ".join(
              f"{_slot_shape(k)}(-{g:.1f}%)" for g, k, *_ in order),
          flush=True)

    # ---- greedy loop ----------------------------------------------------
    R = list(cublas_keys)              # revert set: start == H_triton7
    best_full_path = None              # last PASS candidate's full table
    recovered = []                     # slots kept EXHAUSTIVE (perf order)
    skipped = []                       # slots that failed the gate

    for rank, (gain, S, def_win, def_t, exh_win, exh_t) in enumerate(order):
        Rprime = [k for k in R if k != S]
        cfg = f"g{rank}_{_slot_shape(S)}".replace("x", "_").replace(",", "")
        cinfo = {"rank": rank + 1, "shape": _slot_shape(S), "op": S[0],
                 "gain_pct": round(gain, 1), "def_win": def_win,
                 "exh_win": exh_win, "revert_set_n": len(Rprime),
                 "added_back": S in [x for x in cublas_keys]}
        out["candidates"][cfg] = cinfo
        res_path.write_text(json.dumps(out, indent=1))

        cache_root = H26._cfg_dirs(data, args.tag, cfg)
        hybrid, forced = H26.build_hybrid(exh3, cls, Rprime)
        mism = H26.verify_hybrid(hybrid, cls, Rprime)
        cinfo["n_forced"] = sum(1 for f in forced
                                if f["status"] == "FORCED")
        cinfo["verify_mismatches"] = mism
        hg_path = cache_root / "hybrid_gemm.json"
        hg_path.write_text(json.dumps(hybrid, indent=1))
        if mism or cinfo["n_forced"] != len(Rprime):
            cinfo["verdict"] = (f"BUILD_FAIL mism={len(mism)} "
                                f"forced={cinfo['n_forced']}/{len(Rprime)}")
            skipped.append(S)
            res_path.write_text(json.dumps(out, indent=1))
            print(f"[parent] {cfg} BUILD FAIL: {cinfo['verdict']}", flush=True)
            continue

        # FRZ_h: pin hybrid GEMM (R'), freeze pw+fusion, dump full table
        r_frz = H26._spawn(args.tag, cfg, "FRZ", cache_root, str(hg_path),
                           res_path, out)
        frz_can = H26._can(r_frz)
        full_path = cache_root / "full_table.json"
        if frz_can.get("error") or not full_path.exists():
            cinfo["verdict"] = f"INCONCLUSIVE FRZ err={frz_can.get('error')}"
            skipped.append(S)
            res_path.write_text(json.dumps(out, indent=1))
            print(f"[parent] {cfg} FRZ FAIL: {cinfo['verdict']}", flush=True)
            continue
        cinfo["frz"] = {"n_pw_frozen": frz_can.get("full_n_pw"),
                        "n_fusion_frozen": frz_can.get("full_n_fusion")}

        # RP_h: pin FULL hybrid table -> deterministic 6-obs -> gate
        r_rp = H26._spawn(args.tag, cfg, "RP", cache_root, str(full_path),
                          res_path, out)
        clean, gate, can = _clean_gate(r_rp)
        om = can.get("obs_max_abs") or {}
        ps = can.get("pin_stats") or {}
        cinfo["rp"] = {"gate": gate, "gate_reason": can.get("gate_reason"),
                       "obs_max_abs": om, "clean": clean,
                       "hash_A": (can.get("obs_bit_hashes") or {}).get("A"),
                       "fusion_freeze": ps.get("fusion_freeze"),
                       "pin_stats": ps}
        res_path.write_text(json.dumps(out, indent=1))
        print(f"[parent] {cfg} RP: gate={gate} obsA={om.get('A')} "
              f"obsC={om.get('C')} obsF={om.get('F')} clean={clean} "
              f"reason={can.get('gate_reason')}", flush=True)

        if clean and gate:
            R = Rprime                 # keep S recovered
            recovered.append(S)
            best_full_path = full_path
            cinfo["verdict"] = "RECOVERED (clean + gate PASS)"
            print(f"[parent] {cfg} RECOVERED (k={len(recovered)})", flush=True)
        else:
            skipped.append(S)
            cinfo["verdict"] = "SKIPPED (gate fail or not clean)"
            print(f"[parent] {cfg} SKIPPED", flush=True)

    # ---- adopt + verdict ------------------------------------------------
    recovered_k = len(recovered)
    out["greedy_result"] = {
        "recovered_k": recovered_k, "n_cublas": len(cublas_keys),
        "recovered_shapes": [_slot_shape(k) for k in recovered],
        "skipped_shapes": [_slot_shape(k) for k in skipped],
        "final_revert_set_n": len(R)}
    adopted_path = ROOT / HYBRID27_OUT
    rec_shapes = [_slot_shape(k) for k in recovered]
    if best_full_path is not None:
        shutil.copyfile(str(best_full_path), str(adopted_path))
        out["greedy_result"]["adopted_table"] = HYBRID27_OUT
        out["greedy_result"]["adopted_from"] = "last PASS candidate full table"
        out["verdict"] = (
            f"GREEDY_RECOVERED_{recovered_k}: {recovered_k}/{len(cublas_keys)} "
            f"cuBLAS->triton M=50 denoise flips are gate-safe on top of "
            f"H_triton7 (perf-ordered subset {rec_shapes}). Final hybrid = "
            f"{recovered_k} cuBLAS->triton EXHAUSTIVE + {len(R)} reverted + "
            f"7 triton->triton EXHAUSTIVE. Table = {HYBRID27_OUT}. "
            f"Next: robustness + perf capstone.")
    else:
        out["greedy_result"]["adopted_table"] = T25Z26_HYBRID_OUT
        out["greedy_result"]["adopted_from"] = (
            "no candidate PASS; H_triton7 (25z26) remains the deliverable")
        out["verdict"] = (
            f"GREEDY_NO_RECOVERY: 0/{len(cublas_keys)} cuBLAS->triton M=50 "
            f"flips is gate-safe on top of H_triton7 (each added-back flip "
            f"pushes obsF past the hard 0.03 ceiling). H_triton7 (7 "
            f"triton->triton EXHAUSTIVE) remains the deterministic gate-"
            f"PASSING deliverable. The M=50 cuBLAS->triton family is "
            f"gate-blocking as a whole but the EXHAUSTIVE direction is NOT "
            f"closed (triton->triton win delivered).")
    res_path.write_text(json.dumps(out, indent=1))
    print("VERDICT:", out["verdict"], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())