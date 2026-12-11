"""Task 25z31 — cross-slot error-budget REALLOCATION capstone: fund a
gate-blocked M=50 cuBLAS->triton flip by reverting a KEEP slot
EXHAUSTIVE->DEFAULT, then V+P the result against H_triton7.

25z30 (§10.64) maps the per-slot obs error budget on H_triton7: delta_k(obs)
= obs(revert slot k to DEFAULT) - obs(H_triton7). A negative delta on a
flip's binding obs = reverting slot k frees budget there. The gate-blocked
flips need (25z27 measured consumptions):
    g4 gate_up:  delta(C) <= -0.000055   (cheapest; gain ~0.3ms/predict)
    g1:          delta(F) <= -0.000758
    g5/g0/g2:    delta <= -0.0035..-0.0039
This job takes the 25z30 delta map, picks the most promising
(funder, flip) pairs, and for each:
  build combo table = build_hybrid_force(exh3, cls,
      cublas_keys - {flip},            # the OTHER 5 cuBLAS slots stay
                                       # reverted; the flip slot serves its
                                       # att3 EXHAUSTIVE argmin (= the flip)
      {funder: funder DEFAULT winner}) # funder reverted EXHAUSTIVE->DEFAULT
  -> FRZ (re-freeze pw+fusion under the combo structure) -> RP
  (deterministic 6-obs -> never-relaxed gate).
Pairs are screened in the given order (<= --screen, default 3, ~10.5min
each); PASSing pairs are ranked by OFFLINE estimated net gain
    net_est = flip_gain_est - funder_cost_est
             (att3/DEF per-launch margins x estimated launches/predict);
the best PASSing pair goes to the capstone: task25z28_capstone.py as a
subprocess with --table <combo FULL table> --ref-hash <RP golden obsA>
--base-table <stamped H_triton7> (paired A/B of two pin tables isolates
the reallocation's net perf effect) --policy budget_reallocation.

Pre-registered verdict:
  REALLOC_ADOPTED   a combo is deterministic + gate-safe AND the capstone
                    says ROBUST_ADOPTED (median p50A diff vs H_triton7 <=
                    --win-ms). The combo table is stamped (policy=
                    budget_reallocation) and becomes a first-class
                    AI-searchable artifact; next = fold the mechanism into
                    the AI CompilePlan search space (per-slot budget
                    accounting) + multi-flip combinations.
  REALLOC_NO_WIN    a combo is deterministic + gate-safe but the capstone
                    median diff > --win-ms: budget reallocation is possible
                    but not net-positive on this board; H_triton7 stands.
  REALLOC_NO_GATE   no screened combo passes the gate: the delta-map
                    funding prediction did not survive the combo's fusion
                    re-freeze (non-additivity); direction closed with data
                    unless cuBLAS-revert funders (bigger frees) are probed.
  REALLOC_V_FAIL    the capstone's robustness phase failed.
  INCONCLUSIVE      a build/FRZ/RP child or the capstone errored.

Results -> results/task25z31_reallocation_{tag}.json (+ capstone results
           in results/task25z28_capstone_{tag}_cap.json, + the stamped
           combo table under its screening cache dir).
Env: TORCHINDUCTOR_FX_GRAPH_CACHE=0; EXHAUSTIVE set globally here (combo
     kept/flip winners are EXHAUSTIVE candidates) and re-injected per child.
"""
from __future__ import annotations

import argparse, json, os, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks"))

import task25z26_hybrid_attrib as H26
import task25z27_hybrid_greedy as H27
import task25z29_nonargmin_probe as H29
import task25z30_budget_attrib as H30

STAMPED = ROOT / H26.HYBRID_OUT
MAX_SCREEN = 3


def _parse_realloc(spec: str):
    """--realloc accepts a JSON list inline or a path to a JSON file."""
    s = spec.strip()
    if s.startswith("[") or s.startswith("{"):
        pairs = json.loads(s)
    else:
        pairs = json.loads(Path(s).read_text())
    if isinstance(pairs, dict):
        pairs = [pairs]
    out = []
    for p in pairs:
        f = p["funder"]
        out.append((p["flip"], [f] if isinstance(f, str) else list(f)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="t25z31")
    ap.add_argument("--realloc", required=True,
                    help='JSON list of {"flip": <shape>, "funder": '
                         "<shape|[shapes]>} pairs (from the 25z30 delta "
                         "map), inline or file; multi-funder = joint "
                         "budget funding")
    ap.add_argument("--screen", type=int, default=MAX_SCREEN,
                    help="max pairs to screen (FRZ+RP+gate)")
    ap.add_argument("--dry-run", action="store_true",
                    help="offline: build/verify combo tables + estimated "
                         "net gains, no GPU, no capstone")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--replays", type=int, default=3)
    ap.add_argument("--win-ms", type=float, default=-0.05,
                    help="capstone win rule: median (realloc - H_triton7) "
                         "p50A <= this ms")
    args = ap.parse_args()

    pairs = _parse_realloc(args.realloc)
    if not args.dry_run:
        import torch  # noqa: F401
        assert torch.cuda.is_available(), "GPU node required"
    assert os.environ.get("TORCHINDUCTOR_FX_GRAPH_CACHE") == "0"
    # EXHAUSTIVE globally: combo kept/flip winners are EXHAUSTIVE candidates;
    # the capstone subprocess asserts it too.
    os.environ["TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_SEARCH_SPACE"] = "EXHAUSTIVE"

    exh3 = json.loads(Path(H26.EXH3_TABLE).read_text())
    deft = json.loads((ROOT / H26.DEF_TABLE).read_text())
    cls = H26.classify(deft)
    cublas_keys = [k for k, (w, ic) in cls.items() if ic]
    exh_slots = H26.load_slots(exh3)
    def_slots = H26.load_slots(deft)
    shape_to_key = {}
    for k in cls:
        shape_to_key.setdefault(H27._slot_shape(k), k)

    def _t(slots, k):
        return min(slots[k].items(), key=lambda kv: kv[1])

    # ---- resolve pairs + build/verify combo tables -----------------------
    # a pair = (flip_shape, [funder_shape, ...]): the flip slot serves its
    # att3 EXHAUSTIVE argmin (cuBLAS->triton), each funder reverts
    # EXHAUSTIVE->DEFAULT (freeing its obs budget contribution).
    combos = []
    for i, (flip_shape, funder_shapes) in enumerate(pairs):
        fk = shape_to_key.get(flip_shape)
        uks = [shape_to_key.get(u) for u in funder_shapes]
        if fk is None or any(u is None for u in uks):
            print(f"[plan] pair{i} SKIP: unknown shape "
                  f"flip={flip_shape} funders={funder_shapes}", flush=True)
            continue
        if fk not in set(cublas_keys):
            print(f"[plan] pair{i} SKIP: {flip_shape} is not a cuBLAS-revert "
                  f"slot (flip must revert cuBLAS->triton)", flush=True)
            continue
        if any(u in set(cublas_keys) for u in uks):
            print(f"[plan] pair{i} SKIP: a funder is a cuBLAS slot (funders "
                  f"must be KEEP slots reverted EXHAUSTIVE->DEFAULT)",
                  flush=True)
            continue
        cid = f"r{i}_{flip_shape}_x_{'_'.join(funder_shapes)}"
        revert_keys = [k for k in cublas_keys if k != fk]
        force_map = {u: cls[u][0] for u in uks}
        hybrid, forced = H29.build_hybrid_force(exh3, cls, revert_keys,
                                                force_map)
        mism = H29.verify_force(hybrid, cls, revert_keys, force_map)
        # flip slot must serve its att3 EXHAUSTIVE argmin (triton)
        flip_win, flip_t = _t(H26.load_slots(hybrid), fk)
        exh_win, exh_t = _t(exh_slots, fk)
        cublas_t = next((t for c, t in exh_slots[fk].items()
                         if c.startswith("mm-")), None)
        if flip_win != exh_win or not flip_win.startswith("triton"):
            mism.append({"slot": flip_shape, "kind": "flip",
                         "got": flip_win[:24], "want": exh_win[:24]})
        # offline estimated net gain (ranking only; capstone measures truth)
        fl = H30.EST_LAUNCHES.get(flip_shape, H30.EST_LAUNCHES_DEFAULT)
        cost_est = sum((_t(def_slots, u)[1] - _t(exh_slots, u)[1])
                       * H30.EST_LAUNCHES.get(s, H30.EST_LAUNCHES_DEFAULT)
                       for u, s in zip(uks, funder_shapes))
        gain_est = ((cublas_t - exh_t) * fl) if cublas_t else 0.0
        combos.append({"cid": cid, "flip_shape": flip_shape,
                       "funder_shapes": funder_shapes, "flip_key": fk,
                       "funder_keys": uks, "hybrid": hybrid, "mism": mism,
                       "n_forced": sum(1 for f in forced
                                       if f["status"] == "FORCED"),
                       "n_expect": len(revert_keys) + len(uks),
                       "flip_gain_est_ms": round(gain_est, 3),
                       "funder_cost_est_ms": round(cost_est, 3),
                       "net_est_ms": round(gain_est - cost_est, 3),
                       "cublas_t": round(cublas_t, 5) if cublas_t else None,
                       "exh_t": round(exh_t, 5)})
        print(f"[plan] {cid}: forced={combos[-1]['n_forced']}/"
              f"{combos[-1]['n_expect']} mism={len(mism)} "
              f"flip_gain~{gain_est:.3f}ms funder_cost~{cost_est:.3f}ms "
              f"net~{gain_est - cost_est:.3f}ms", flush=True)

    out = {"protocol": {
        "phase": "task25z31_reallocation",
        "base": "H_triton7 (stamped) + 25z30 delta-map funders",
        "mechanism": "cross-slot error-budget reallocation: revert a KEEP "
                     "slot EXHAUSTIVE->DEFAULT to free obs budget, fund a "
                     "gate-blocked M=50 cuBLAS->triton flip; gate untouched",
        "gate": "never-relaxed (task25c rule)",
        "pairs_requested": [{"flip": f, "funder": u} for f, u in pairs],
        "combos": [{k: v for k, v in c.items()
                    if k not in ("hybrid", "flip_key", "funder_keys")}
                   for c in combos]},
        # H26._spawn records child results under out["arms"][cfg][role].
        "arms": {}, "screen": {}, "verdict": {}}
    res_path = ROOT / "results" / f"task25z31_reallocation_{args.tag}.json"

    if args.dry_run:
        ok = bool(combos) and all(
            c["n_forced"] == c["n_expect"] and not c["mism"] for c in combos)
        out["dry_run"] = {"all_ok": ok, "n_combos": len(combos)}
        res_path.write_text(json.dumps(out, indent=1))
        print(f"[dry] ALL_OK={ok} n_combos={len(combos)}", flush=True)
        return 0 if ok else 1

    data = Path(os.environ.get(
        "FLOWSPEC_DATA", "/cluster/data/users/yjy/FlowSpec"))
    res_path.write_text(json.dumps(out, indent=1))
    print(f"[parent] hostname={os.uname().nodename}", flush=True)

    # ---- screen combos (FRZ+RP+gate), in pair order ----------------------
    passed = []
    for c in combos[:args.screen]:
        cid = c["cid"]
        cache_root = H26._cfg_dirs(data, args.tag, cid)
        hg_path = cache_root / "hybrid_gemm.json"
        hg_path.write_text(json.dumps(c["hybrid"], indent=1))
        srec = {"flip": c["flip_shape"], "funder": c["funder_shapes"],
                "net_est_ms": c["net_est_ms"]}
        out["screen"][cid] = srec
        res_path.write_text(json.dumps(out, indent=1))
        if c["mism"] or c["n_forced"] != c["n_expect"]:
            srec["status"] = f"BUILD_FAIL mism={len(c['mism'])}"
            print(f"[parent] {cid} BUILD FAIL", flush=True)
            res_path.write_text(json.dumps(out, indent=1))
            continue
        r_frz = H26._spawn(args.tag, cid, "FRZ", cache_root, str(hg_path),
                           res_path, out)
        full_path = cache_root / "full_table.json"
        frz_can = H26._can(r_frz)
        if frz_can.get("error") or not full_path.exists():
            srec["status"] = f"FRZ_FAIL err={frz_can.get('error')}"
            print(f"[parent] {cid} FRZ FAIL", flush=True)
            res_path.write_text(json.dumps(out, indent=1))
            continue
        r_rp = H26._spawn(args.tag, cid, "RP", cache_root, str(full_path),
                          res_path, out)
        clean, gate, can = H29._clean_gate(r_rp)
        om = can.get("obs_max_abs") or {}
        golden = (can.get("obs_bit_hashes") or {}).get("A")
        srec.update({"status": "PASS" if (clean and gate) else "FAIL",
                     "gate": gate, "clean": clean, "obs_max_abs": om,
                     "gate_reason": can.get("gate_reason"),
                     "golden_hash_A": golden,
                     "full_table": str(full_path)})
        res_path.write_text(json.dumps(out, indent=1))
        print(f"[parent] {cid} RP: gate={gate} clean={clean} "
              f"A={om.get('A')} C={om.get('C')} F={om.get('F')} "
              f"reason={can.get('gate_reason')}", flush=True)
        if clean and gate:
            passed.append({**c, "golden_hash_A": golden,
                           "full_table": str(full_path),
                           "cache_root": str(cache_root)})

    # ---- pick best PASSing combo + capstone -------------------------------
    if not passed:
        out["verdict"] = {
            "kind": "REALLOC_NO_GATE",
            "reason": "no screened combo is clean + gate PASS; the delta-map "
                      "funding prediction did not survive the combo's fusion "
                      "re-freeze (non-additivity), or the screen list had no "
                      "feasible pair"}
        res_path.write_text(json.dumps(out, indent=1))
        print("VERDICT:", json.dumps(out["verdict"]), flush=True)
        return 1

    best = max(passed, key=lambda c: c["net_est_ms"])
    out["capstone_target"] = {"cid": best["cid"],
                              "flip": best["flip_shape"],
                              "funder": best["funder_shapes"],
                              "net_est_ms": best["net_est_ms"],
                              "n_passed": len(passed)}
    res_path.write_text(json.dumps(out, indent=1))
    print(f"[parent] capstone target: {best['cid']} "
          f"(net_est {best['net_est_ms']}ms, {len(passed)} passed)",
          flush=True)

    cap_tag = args.tag + "_cap"
    cmd = [sys.executable, str(ROOT / "benchmarks" / "task25z28_capstone.py"),
           "--table", best["full_table"],
           "--base-table", str(STAMPED),
           "--policy", "budget_reallocation",
           "--workload", "B=1",
           "--rounds", str(args.rounds), "--iters", str(args.iters),
           "--warmup", str(args.warmup), "--replays", str(args.replays),
           "--win-ms", str(args.win_ms),
           "--tag", cap_tag]
    if best["golden_hash_A"]:
        cmd[4:4] = ["--ref-hash", best["golden_hash_A"]]
    print("[parent] capstone:", " ".join(cmd), flush=True)
    cap_res = ROOT / "results" / f"task25z28_capstone_{cap_tag}.json"
    rc = subprocess.call(cmd)
    cap_verdict = {}
    if cap_res.exists():
        cap_verdict = (json.loads(cap_res.read_text()).get("verdict") or {})
    kind = cap_verdict.get("kind", "?")
    if rc != 0 and not cap_verdict:
        out["verdict"] = {"kind": "INCONCLUSIVE",
                          "reason": f"capstone rc={rc}, no verdict file"}
    elif kind == "ROBUST_ADOPTED":
        out["verdict"] = {
            "kind": "REALLOC_ADOPTED",
            "median_diff_vs_H_triton7_ms": cap_verdict.get("median_diff_ms"),
            "wins": cap_verdict.get("wins"), "n_rounds": cap_verdict.get("n_rounds"),
            "combo": best["cid"], "stamped_table": best["full_table"],
            "reason": "cross-slot budget reallocation is deterministic + "
                      "gate-safe + net faster than H_triton7"}
    elif kind == "ROBUST_PERF_NEG":
        out["verdict"] = {
            "kind": "REALLOC_NO_WIN",
            "median_diff_vs_H_triton7_ms": cap_verdict.get("median_diff_ms"),
            "combo": best["cid"],
            "reason": "deterministic + gate-safe but not net faster than "
                      "H_triton7 on this board; H_triton7 stands"}
    else:
        out["verdict"] = {"kind": f"REALLOC_{kind}",
                          "combo": best["cid"],
                          "capstone_verdict": cap_verdict}
    res_path.write_text(json.dumps(out, indent=1))
    print("VERDICT:", json.dumps(out["verdict"]), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())