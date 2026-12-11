"""Task 25z29 — NON-ARGMIN gate-safe triton-template probe on the M=50
cuBLAS->triton residual (25z27 GREEDY_NO_RECOVERY follow-up).

25z27 (§10.61) tested ONLY the EXHAUSTIVE argmin (fastest) triton template
for each of the 6 cuBLAS-reverted M=50 denoise slots: 0/6 passed the
never-relaxed gate. But the margins were RAZOR-THIN and slot-dependent:
  g0 bf16 50x2048x720  obsF 0.033649 (+0.0037 over the 0.03 ceiling)
  g1 f32  50x720       obsF 0.030758 (+0.0008)
  g2 bf16 50x720x960   obsF 0.033929 (+0.0039)
  g3 bf16 50x720x1600  obsF 0.033090 (+0.0031)
  g4 bf16 50x720x4096  obsC 0.035069 (+0.000055 over 0.035014!)
  g5 f32  50x1440x720  obsC 0.038544 (+0.0035)
The gate error is driven by the triton template's TILE SHAPE + accumulation
order (different rounding vs cuBLAS wmma), NOT monotonically by "Triton-ness"
— every EXHAUSTIVE candidate here is tf32/fa=False, so the fast ones differ
only in BLOCK_M/N/K + num_warps/stages. A DIFFERENT (non-argmin) tile can
round closer to cuBLAS than the argmin does. 25z27 never tested one.

This probe asks: does ANY non-argmin EXHAUSTIVE triton template on a
cuBLAS-reverted slot pass the gate (while staying faster than cuBLAS)?

Scope (fit the 2h Slurm window, ~11min per FRZ+RP child pair): the 3 most
promising slots — g4 (thinnest margin, +0.000055), g1 (2nd thinnest,
+0.0008), g0 (largest perf gain, 33.5%) — x 2 tile-diverse non-argmin
candidates each = 6 runs. Candidates are picked OFFLINE from the att3
EXHAUSTIVE table by (a) faster than the cuBLAS DEFAULT winner and (b) tile
-config diversity (dedup on BLOCK_M/N/K/num_warps, excluding the argmin's
config). Order: g4, g1, g0 (likelihood x value).

Mechanism (reuses 25z26 build_hybrid/FRZ/RP + 25z27 child/_spawn):
  For candidate (slot S, triton X): revert set R' = all 6 cuBLAS keys minus
  S (S not reverted); then FORCE slot S's candidate X to min(others)*0.5 so
  S serves X (a specific non-argmin template) instead of the att3 argmin.
  The other 5 cuBLAS slots stay reverted to cuBLAS; the 7 triton->triton
  slots keep their att3 EXHAUSTIVE winners. Reverting/forcing changes the
  epilogue-fusion key-set -> re-freeze (FRZ) then serve (RP), the established
  capture->freeze->replay pattern. EXHAUSTIVE env injected for every child
  (X is an EXHAUSTIVE candidate; under the default space it would be a pin
  miss -> nondeterministic).

Pre-registered verdict:
  RECOVERY_FOUND_k     k>0 of the 6 (slot,candidate) runs is clean + gate
                       PASS -> a non-argmin triton template IS gate-safe on a
                       cuBLAS-reverted M=50 slot; the largest-perf gate-safe
                       recovery is adopted; next = combine + capstone.
  NO_RECOVERY_NONARGMIN k==0: no tile-diverse non-argmin template on the 3
                       most-promising slots passes the gate. Combined with
                       25z27's 0/6 argmin result, the M=50 cuBLAS->triton
                       Inductor-template family is gate-blocking across the
                       tested tile space (argmin + diverse) — ceiling
                       confirmed WITH DATA (direction narrowed, not the
                       triton->triton EXHAUSTIVE win, which stands).
  INCONCLUSIVE         a build/FRZ/RP child errored before a decision.

Results -> results/task25z29_nonargmin_probe_{tag}.json
Env: TORCHINDUCTOR_FX_GRAPH_CACHE=0; EXHAUSTIVE injected per child.
"""
from __future__ import annotations

import argparse, json, os, re, shutil, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks"))

import task25z26_hybrid_attrib as H26  # build_hybrid/classify/load_slots/child/_spawn/_cfg_dirs/_can
import task25z27_hybrid_greedy as H27  # _slot_shape/_perf_order

PIN_FORMAT = H26.PIN_FORMAT
EXH3_TABLE = H26.EXH3_TABLE
DEF_TABLE = H26.DEF_TABLE

# slot priority: (label, cuBLAS-key-index-in-cublas_keys, n_candidates).
# Filled at runtime by matching _slot_shape to the 25z27 g-labels.
PRIORITY_SHAPES = ["bf16_50_720_4096",   # g4: thinnest margin (obsC +0.000055)
                   "f32_50_720",          # g1: 2nd thinnest (obsF +0.0008)
                   "bf16_50_2048_720"]    # g0: largest perf gain (33.5%)
N_PER_SLOT = 2


def _tile_cfg(desc: str):
    """(BLOCK_M,BLOCK_N,BLOCK_K,num_warps) tuple from a description string,
    or None for non-triton (cuBLAS) candidates (their description is empty).
    NOTE: the 'triton_' prefix lives in the candidate HASH, not the desc; the
    desc is a config string ('ACC_TYPE=..., BLOCK_M=16, ...'). Triton-ness is
    decided by the hash prefix in select_diverse, not here."""
    if not desc:
        return None
    bm = re.search(r"BLOCK_M=(\d+)", desc)
    bn = re.search(r"BLOCK_N=(\d+)", desc)
    bk = re.search(r"BLOCK_K=(\d+)", desc)
    nw = re.search(r"num_warps=(\d+)", desc)
    if not (bm and bn and bk and nw):
        return None
    return (int(bm.group(1)), int(bn.group(1)), int(bk.group(1)),
            int(nw.group(1)))


def _slot_desc(exh3, h):
    return (exh3.get("descriptions") or {}).get(h, "")


def select_diverse(exh3, key, cublas_t, argmin_h, n):
    """Pick n tile-diverse triton candidates faster than cuBLAS, excluding
    the argmin's tile config. Returns [(hash, time, tile_cfg, gain_pct)]."""
    op, ck, prec = key
    cands = exh3["choices"].get(op, {}).get(ck, {}).get(prec, {})
    desc = exh3.get("descriptions") or {}
    argmin_cfg = _tile_cfg(desc.get(argmin_h, ""))
    # all triton candidates faster than cuBLAS, sorted by time
    tri = []
    for h, t in cands.items():
        if not h.startswith("triton"):
            continue
        if cublas_t is None or t >= cublas_t:
            continue
        cfg = _tile_cfg(desc.get(h, ""))
        tri.append((h, t, cfg))
    tri.sort(key=lambda r: r[1])
    # greedily pick candidates whose NUMERICAL accumulation differs from the
    # argmin's and from already-picked. GEMM rounding is determined by the
    # tile shape (BLOCK_M/N/K) + split-K (none here); num_warps/num_stages/
    # GROUP_M/EVEN_K affect scheduling + locality, NOT the accumulation order,
    # so dedup on BLOCK_M/N/K only (cfg[:3]) — otherwise two candidates that
    # differ only in num_warps would be numerically identical (wasted probe).
    picked, seen_cfg = [], {argmin_cfg[:3] if argmin_cfg else None}
    for h, t, cfg in tri:
        cfg3 = cfg[:3] if cfg else None
        if cfg3 in seen_cfg:
            continue
        picked.append((h, t, cfg,
                       (cublas_t - t) / cublas_t * 100.0 if cublas_t else 0.0))
        seen_cfg.add(cfg3)
        if len(picked) >= n:
            break
    return picked


def build_hybrid_force(exh_table, cls, revert_keys, force_map):
    """Like H26.build_hybrid (force each revert slot's DEFAULT cuBLAS winner
    to min(others)*0.5) PLUS force_map {slot_key: cand_hash}: force that
    slot's cand_hash to min(others)*0.5 so it serves a SPECIFIC (possibly
    non-argmin) candidate. Returns (hybrid_table, forced_report)."""
    hybrid = json.loads(json.dumps(exh_table))
    hybrid["pointwise"] = {}
    hybrid["fusion_timings"] = {}
    forced = []

    def _force(k, win, tag):
        op, ck, prec = k
        cands = hybrid["choices"].get(op, {}).get(ck, {}).get(prec)
        if cands is None:
            forced.append({"slot": f"{op}|{ck[:40]}", "status": "SLOT_MISSING",
                           "tag": tag}); return
        if win not in cands:
            forced.append({"slot": f"{op}|{ck[:40]}", "status": "WIN_ABSENT",
                           "tag": tag}); return
        others = [t for c, t in cands.items() if c != win]
        newt = (min(others) * 0.5) if others else 1e-9
        cands[win] = newt
        forced.append({"slot": f"{op}|{ck[:40]}", "win": win[:24],
                       "forced_ms": round(newt, 9), "status": "FORCED",
                       "tag": tag})

    for k in revert_keys:
        _force(k, cls[k][0], "revert")
    for k, win in force_map.items():
        _force(k, win, "force")
    return hybrid, forced


def verify_force(hybrid, cls, revert_keys, force_map):
    """Per-slot argmin must match intent: revert slots -> DEFAULT winner;
    force slots -> the forced candidate. Returns mismatch list."""
    mism = []
    rev = set(revert_keys)
    fm = dict(force_map)
    for k, cands in H26.load_slots(hybrid).items():
        if not cands:
            continue
        win = min(cands.items(), key=lambda kv: kv[1])[0]
        if k in fm:
            if win != fm[k]:
                mism.append({"slot": f"{k[0]}|{k[1][:40]}", "kind": "force",
                             "got": win[:24], "want": fm[k][:24]})
        elif k in rev:
            if win != cls[k][0]:
                mism.append({"slot": f"{k[0]}|{k[1][:40]}", "kind": "revert",
                             "got": win[:24], "want": cls[k][0][:24]})
    return mism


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
    ap.add_argument("--tag", default="t25z29")
    ap.add_argument("--child", action="store_true")
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--role", default="RP")
    ap.add_argument("--table", default=None)
    ap.add_argument("--dry-run", action="store_true",
                    help="offline: select candidates + build/verify hybrids, "
                         "no GPU children")
    args = ap.parse_args()
    if args.child:
        # 25z29 children are 25z26 children (FRZ/RP over a built table).
        return H26.child(Path(args.json_out), args.role, args.table or None)

    import torch  # noqa: F401
    if not args.dry_run:
        assert torch.cuda.is_available(), "GPU node required"
    assert os.environ.get("TORCHINDUCTOR_FX_GRAPH_CACHE") == "0"
    if not args.dry_run:
        print(f"[parent] hostname={os.uname().nodename} "
              f"board={H26._run(['nvidia-smi', '-L'])[:90]}", flush=True)

    exh3 = json.loads(Path(EXH3_TABLE).read_text())
    deft = json.loads((ROOT / DEF_TABLE).read_text())
    cls = H26.classify(deft)
    cublas_keys = [k for k, (w, ic) in cls.items() if ic]
    exh3_slots = H26.load_slots(exh3)

    # ---- map priority shapes -> cuBLAS keys + select candidates ---------
    shape_to_key = {}
    for k in cublas_keys:
        shape_to_key[H27._slot_shape(k)] = k
    plan = []  # [(slot_key, shape, cand_hash, cand_t, tile, gain, cublas_t)]
    for shape in PRIORITY_SHAPES:
        key = shape_to_key.get(shape)
        if key is None:
            print(f"[parent] WARN priority shape {shape} not found in "
                  f"cublas_keys; available: "
                  f"{sorted(shape_to_key)}", flush=True)
            continue
        cands = exh3_slots.get(key, {})
        cublas_t = cands.get(cls[key][0])
        argmin_h = min(cands.items(), key=lambda kv: kv[1])[0] if cands else "?"
        picks = select_diverse(exh3, key, cublas_t, argmin_h, N_PER_SLOT)
        for (h, t, cfg, gain) in picks:
            plan.append((key, shape, h, t, cfg, gain, cublas_t))
    print(f"[parent] candidate plan ({len(plan)} runs):", flush=True)
    for (key, shape, h, t, cfg, gain, ct) in plan:
        print(f"   {shape:20} cand={h[:22]} t={t:.5f} cfg={cfg} "
              f"gain_vs_cublas={gain:.1f}% (cuBLAS {ct:.5f})", flush=True)

    out = {"protocol": {
        "phase": "task25z29_nonargmin_probe",
        "exh_source": EXH3_TABLE, "def_table": DEF_TABLE,
        "base": "H_triton7 (6 cuBLAS reverted, 7 triton->triton kept)",
        "hypothesis": "a tile-diverse NON-argmin triton template may round "
                      "closer to cuBLAS than the argmin -> gate-safe where "
                      "25z27's argmin failed",
        "gate": "never-relaxed (task25c rule)",
        "n_per_slot": N_PER_SLOT,
        "priority_shapes": PRIORITY_SHAPES,
        "plan": [{"shape": s, "cand": h, "cand_t": round(t, 5),
                  "tile": list(c) if c else None,
                  "gain_vs_cublas_pct": round(g, 1),
                  "cublas_t": round(ct, 5)} for (_, s, h, t, c, g, ct) in plan]},
        "arms": {}, "candidates": {}}
    res_path = ROOT / "results" / f"task25z29_nonargmin_probe_{args.tag}.json"

    if args.dry_run:
        # offline: build + verify each candidate's hybrid (no GPU)
        ok = True
        for i, (key, shape, h, t, cfg, gain, ct) in enumerate(plan):
            Rprime = [k for k in cublas_keys if k != key]
            hybrid, forced = build_hybrid_force(exh3, cls, Rprime, {key: h})
            mism = verify_force(hybrid, cls, Rprime, {key: h})
            n_forced = sum(1 for f in forced if f["status"] == "FORCED")
            n_expect = len(Rprime) + 1
            status = "OK" if (not mism and n_forced == n_expect) else "FAIL"
            if status == "FAIL":
                ok = False
            print(f"[dry] cand{i} {shape} {h[:20]}: forced={n_forced}/"
                  f"{n_expect} mismatches={len(mism)} -> {status}", flush=True)
            if mism:
                print("     ", json.dumps(mism[:3]), flush=True)
        print(f"[dry] ALL_OK={ok}  (plan={len(plan)} candidates)", flush=True)
        out["dry_run"] = {"all_ok": ok, "n_plan": len(plan)}
        res_path.write_text(json.dumps(out, indent=1))
        return 0 if ok else 1

    data = Path(os.environ.get(
        "FLOWSPEC_DATA", "/cluster/data/users/yjy/FlowSpec"))
    res_path.write_text(json.dumps(out, indent=1))

    # ---- probe loop ------------------------------------------------------
    recovered = []   # (slot_key, shape, cand_hash, gain)
    tested = []
    for i, (key, shape, h, t, cfg, gain, ct) in enumerate(plan):
        cid = f"n{i}_{shape}".replace("x", "_").replace(",", "")
        Rprime = [k for k in cublas_keys if k != key]
        cinfo = {"rank": i + 1, "shape": shape, "op": key[0],
                 "cand": h, "cand_t": round(t, 5), "tile": list(cfg) if cfg else None,
                 "gain_vs_cublas_pct": round(gain, 1), "cublas_t": round(ct, 5),
                 "revert_set_n": len(Rprime)}
        out["candidates"][cid] = cinfo
        res_path.write_text(json.dumps(out, indent=1))

        cache_root = H26._cfg_dirs(data, args.tag, cid)
        hybrid, forced = build_hybrid_force(exh3, cls, Rprime, {key: h})
        mism = verify_force(hybrid, cls, Rprime, {key: h})
        n_forced = sum(1 for f in forced if f["status"] == "FORCED")
        cinfo["n_forced"] = n_forced
        cinfo["verify_mismatches"] = mism
        hg_path = cache_root / "hybrid_gemm.json"
        hg_path.write_text(json.dumps(hybrid, indent=1))
        if mism or n_forced != len(Rprime) + 1:
            cinfo["verdict"] = f"BUILD_FAIL mism={len(mism)} forced={n_forced}"
            tested.append((key, shape, h, False))
            res_path.write_text(json.dumps(out, indent=1))
            print(f"[parent] {cid} BUILD FAIL: {cinfo['verdict']}", flush=True)
            continue

        r_frz = H26._spawn(args.tag, cid, "FRZ", cache_root, str(hg_path),
                           res_path, out)
        frz_can = H26._can(r_frz)
        full_path = cache_root / "full_table.json"
        if frz_can.get("error") or not full_path.exists():
            cinfo["verdict"] = f"INCONCLUSIVE FRZ err={frz_can.get('error')}"
            tested.append((key, shape, h, None))
            res_path.write_text(json.dumps(out, indent=1))
            print(f"[parent] {cid} FRZ FAIL: {cinfo['verdict']}", flush=True)
            continue
        cinfo["frz"] = {"n_pw_frozen": frz_can.get("full_n_pw"),
                        "n_fusion_frozen": frz_can.get("full_n_fusion")}

        r_rp = H26._spawn(args.tag, cid, "RP", cache_root, str(full_path),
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
        print(f"[parent] {cid} RP: gate={gate} obsA={om.get('A')} "
              f"obsC={om.get('C')} obsF={om.get('F')} clean={clean} "
              f"reason={can.get('gate_reason')}", flush=True)
        tested.append((key, shape, h, clean and gate))
        if clean and gate:
            recovered.append((key, shape, h, gain))
            cinfo["verdict"] = "RECOVERED (clean + gate PASS)"
            print(f"[parent] {cid} RECOVERED", flush=True)
        else:
            cinfo["verdict"] = "SKIPPED (gate fail or not clean)"

    # ---- verdict ---------------------------------------------------------
    n_tested = len([t for t in tested if t[3] is not None])
    n_recovered = len(recovered)
    out["probe_result"] = {
        "n_tested": n_tested, "n_recovered": n_recovered,
        "recovered": [{"shape": s, "cand": h, "gain_pct": round(g, 1)}
                      for (_, s, h, g) in recovered]}
    if any(t[3] is None for t in tested):
        out["verdict"] = ("INCONCLUSIVE: a build/FRZ/RP child errored "
                          "before a full decision on every candidate.")
    elif n_recovered > 0:
        rec = ", ".join(f"{s}({h[:18]},+{g:.1f}%)" for (_, s, h, g) in recovered)
        out["verdict"] = (
            f"RECOVERY_FOUND_{n_recovered}: {n_recovered}/{n_tested} "
            f"tile-diverse NON-argmin triton templates on cuBLAS-reverted "
            f"M=50 slots are clean + gate PASS ({rec}). A non-argmin template "
            f"IS gate-safe where 25z27's argmin failed -> the M=50 "
            f"cuBLAS->triton direction is NOT exhausted; next = combine "
            f"recoveries + robustness/perf capstone.")
    else:
        out["verdict"] = (
            f"NO_RECOVERY_NONARGMIN: 0/{n_tested} tile-diverse non-argmin "
            f"triton templates on the 3 most-promising cuBLAS-reverted M=50 "
            f"slots (g4/g1/g0) pass the never-relaxed gate. Combined with "
            f"25z27's 0/6 argmin result, the M=50 cuBLAS->triton Inductor-"
            f"template family is gate-blocking across the tested tile space "
            f"(argmin + diverse) — ceiling confirmed WITH DATA. The "
            f"triton->triton EXHAUSTIVE win (H_triton7) stands; deeper M=50 "
            f"needs reduction-preserving mechanisms (not template swaps).")
    res_path.write_text(json.dumps(out, indent=1))
    print("VERDICT:", out["verdict"], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())