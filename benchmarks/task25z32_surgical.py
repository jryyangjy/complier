"""Task 25z32 — surgical 2-slot table: PURE-delta attribution of the
a5+g4 reallocation, with no FRZ and therefore no draw variance.

25z31/25z31orphan established (§10.66): the a5(f32_50_32_720 revert)+
g4(gate_up cuBLAS->triton flip) combo produced the first gate-safe
previously-blocked M=50 table (29894 draw: obsA c6868ca4e929bd86, all
6 obs under ceiling), fully deterministic and cross-job reproducible
(29896 V: 3 replays bit-identical + gate + ref-hash), but the capstone
median diff vs H_triton7 was -0.047ms — just short of the pre-registered
-0.05ms adoption rule (4/5 wins, mean -0.059ms). That table differs from
H_triton7 in MORE than the two intended GEMM slots: the FRZ fusion
re-freeze cascade changed 11/39 pointwise entries (and the pw key set)
and 2/3 fusion timings — so its measured net effect mixes the 2-slot
change with the cascade, and the additive estimate (+0.307ms) missed
the measurement (~5x).

This job isolates the pure 2-slot delta: take the stamped H_triton7
FULL table (its 39 pw + 3 fusion freezes stay EXACTLY H_triton7's) and
replace ONLY the g4 and a5 slot candidate dicts with the 29894-draw
orphan's (g4 -> triton_mm-caewczry... argmin, a5 -> the DEFAULT-triton
cbhge3c5... argmin). Slot keys and per-slot candidate sets are verified
identical between the two tables first (offline assert), so the swap is
a pure timing/selection change inside the same candidate universe. No
FRZ -> no benchmark draw -> the table is fixed by construction.

The RP probe (~6min, H26 child) answers two open questions at once:
  (a) does H_triton7's pw/fusion freeze stay fully HIT under the
      2-slot change (clean: misses==0, pw_freeze==0, rebmk==0,
      fusion_freeze==0, hits==lookups, pw_hits==pw_lookups)? If the
      fusion cascade is unavoidable for slot changes, this fails.
  (b) what are the pure 2-slot obs deltas vs the additive prediction
      (25z30 delta(a5 revert) + 25z27 consumption(g4 flip) on H_triton7:
      C 0.031818 pass / D 0.037031 razor / F 0.031876 VIOLATION)?
      If F lands ~0.032 the F-wall is slot-level truth and the orphan's
      good F (0.022-0.023) was cascade-driven.

If the probe is clean AND gate-PASSing, the capstone subprocess runs
the full adoption protocol on this table: V (3 fresh-process replays
bit-identical + gate + ref-hash == probe golden) + P (5 paired rotated
rounds vs stamped H_triton7 via --base-table, win rule median <=
-0.05ms). Expected pure-delta perf if the additive margin translates:
~-(0.328-0.021) = -0.307ms, far above the round noise (stdev 0.056).

Pre-registered verdict:
  SURGICAL_ADOPTED    probe clean+gate AND capstone ROBUST_ADOPTED:
                      the pure 2-slot reallocation is deterministic,
                      gate-safe and net faster than H_triton7; the
                      table is stamped (policy=surgical_reallocation)
                      and becomes a first-class AI-searchable artifact.
  SURGICAL_NO_WIN     probe clean+gate but capstone median > -0.05ms:
                      pure 2-slot delta is not net-positive.
  SURGICAL_GATE_FAIL  probe clean but gate FAIL: the never-relaxed gate
                      rejects the pure 2-slot change (report which obs;
                      an F violation ~0.032 confirms the F-wall is
                      slot-level and the orphan's F rescue was
                      cascade-driven). Direction closes with data
                      unless a different funder/flip pair is probed.
  SURGICAL_NOT_CLEAN  probe pin not clean (misses / fusion re-bench):
                      the fusion cascade breaks the pin for slot
                      changes; FRZ-refrozen FULL tables are the only
                      valid unit.
  SURGICAL_V_FAIL     capstone robustness phase failed.
  INCONCLUSIVE        build/verify error, probe error, or capstone
                      error without a verdict file.

Results -> results/task25z32_surgical_{tag}.json (+ capstone results in
           results/task25z28_capstone_{tag}_cap.json; the surgical table
           itself is results/task25z32_surgical_table_{tag}.json — the
           probe/capstone input, overwritten deterministically on every
           run).
Env: TORCHINDUCTOR_FX_GRAPH_CACHE=0; EXHAUSTIVE set globally (the g4
     triton winner is an EXHAUSTIVE-space candidate; the capstone
     asserts it too).
"""
from __future__ import annotations

import argparse, json, os, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks"))

import task25z26_hybrid_attrib as H26
import task25z27_hybrid_greedy as H27
import task25z30_budget_attrib as H30

H7 = ROOT / H26.HYBRID_OUT  # results/autotune_pin_denoise_t25z26_hybrid.json
ORPHAN = Path("/cluster/data/users/yjy/FlowSpec/artifacts/"
              "task25z26_t25z31_r0_bf16_50_720_4096_x_f32_50_32_720_"
              "1796997651/full_table.json")  # 29894 r0 gate-PASS draw
G4_SHAPE = "bf16_50_720_4096"   # gate_up: cuBLAS -> triton flip
A5_SHAPE = "f32_50_32_720"      # time_mlp in: EXHAUSTIVE -> DEFAULT revert
# additive prediction: H_triton7 obs + delta(a5 revert, 25z30) +
# consumption(g4 flip, 25z27). C/D pass-or-razor, F violates by +0.0019.
PRED = {"A": 0.028293, "B": 0.059985, "C": 0.031818,
        "D": 0.037031, "E": 0.024874, "F": 0.031876}


def build_surgical():
    """H_triton7 base + orphan g4/a5 slot dicts. Returns (table, report).
    Hard-asserts: identical slot-key sets, unique g4/a5 slots, identical
    per-slot candidate sets, pw/fusion byte-identical to H_triton7,
    g4 winner is triton, a5 winner is triton (the DEFAULT winner)."""
    H = json.loads(H7.read_text())
    O = json.loads(ORPHAN.read_text())
    sh, so = H26.load_slots(H), H26.load_slots(O)
    assert set(sh) == set(so), "slot-key sets differ"
    shape = {k: H27._slot_shape(k) for k in sh}
    g4 = [k for k in sh if shape[k] == G4_SHAPE]
    a5 = [k for k in sh if shape[k] == A5_SHAPE]
    assert len(g4) == 1 and len(a5) == 1, (len(g4), len(a5))
    surg = json.loads(json.dumps(H))
    meta = surg.setdefault("meta", {})
    meta.pop("gate_verified", None)  # unverified candidate; capstone re-stamps
    meta["source"] = ("25z32 surgical: H_triton7 base + 29894-draw orphan "
                      "g4/a5 slot candidates; unverified candidate")
    for k in (g4[0], a5[0]):
        op, ck, prec = k
        assert set(surg["choices"][op][ck][prec]) == set(so[k]), \
            f"candidate set mismatch in {shape[k]}"
        surg["choices"][op][ck][prec] = dict(so[k])
    ss = H26.load_slots(surg)
    changed = {k for k in sh if ss[k] != sh[k]}
    assert changed == {g4[0], a5[0]}, f"unexpected changed slots {changed}"
    for k in (g4[0], a5[0]):
        assert ss[k] == so[k]
    assert surg["pointwise"] == H["pointwise"], "pw drifted"
    assert surg["fusion_timings"] == H["fusion_timings"], "fusion drifted"
    wg = min(ss[g4[0]].items(), key=lambda kv: kv[1])[0]
    wa = min(ss[a5[0]].items(), key=lambda kv: kv[1])[0]
    assert wg.startswith("triton") and not wg.startswith("mm-"), wg
    assert wa.startswith("triton") and not wa.startswith("mm-"), wa
    return surg, {"g4_shape": G4_SHAPE, "a5_shape": A5_SHAPE,
                  "g4_winner": wg, "a5_winner": wa,
                  "n_slots": len(ss), "changed_slots": 2}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="t25z32")
    ap.add_argument("--dry-run", action="store_true",
                    help="offline: build/verify the surgical table only")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--replays", type=int, default=3)
    ap.add_argument("--win-ms", type=float, default=-0.05)
    args = ap.parse_args()

    if not args.dry_run:
        import torch  # noqa: F401
        assert torch.cuda.is_available(), "GPU node required"
    assert os.environ.get("TORCHINDUCTOR_FX_GRAPH_CACHE") == "0"
    os.environ["TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_SEARCH_SPACE"] = "EXHAUSTIVE"

    surg, report = build_surgical()
    res_path = ROOT / "results" / f"task25z32_surgical_{args.tag}.json"
    out = {"protocol": {
        "phase": "task25z32_surgical",
        "base": "H_triton7 (stamped FULL table; pw/fusion freezes kept)",
        "slots_replaced": report,
        "orphan": str(ORPHAN),
        "additive_prediction": PRED,
        "hypothesis": "pure 2-slot delta (no FRZ cascade): if H_triton7's "
                      "pw/fusion freeze stays clean under the slot change "
                      "AND the gate passes, the capstone measures the pure "
                      "realloc perf delta (~-0.3ms expected); an F ~0.032 "
                      "confirms the F-wall is slot-level truth",
        "gate": "never-relaxed (task25c rule)",
        "win_rule": f"capstone median (surgical - H_triton7) p50A <= "
                    f"{args.win_ms}ms AND V_OK",
    }, "build": report,
    # H26._spawn records child results under out["arms"][cfg][role].
    "arms": {}, "probe": {}, "verdict": {}}
    # the surgical table is its own first-class artifact file (NOT the
    # results file — the probe/capstone read it back, and result updates
    # must not clobber it)
    surg_path = ROOT / "results" / f"task25z32_surgical_table_{args.tag}.json"
    surg_path.write_text(json.dumps(surg, indent=1))
    print(f"[build] surgical table written: {surg_path} "
          f"g4->{report['g4_winner'][:36]} a5->{report['a5_winner'][:36]}",
          flush=True)

    if args.dry_run:
        out["dry_run"] = {"all_ok": True}
        res_path.write_text(json.dumps(out, indent=1))
        print("[dry] ALL_OK", flush=True)
        return 0

    data = Path(os.environ.get(
        "FLOWSPEC_DATA", "/cluster/data/users/yjy/FlowSpec"))
    res_path.write_text(json.dumps(out, indent=1))
    print(f"[parent] hostname={os.uname().nodename}", flush=True)

    # ---- RP probe (no FRZ: the table is already fully frozen) ----------
    cache_root = H26._cfg_dirs(data, args.tag, "surg")
    r_rp = H26._spawn(args.tag, "surg", "RP", cache_root, str(surg_path),
                      res_path, out)
    pin_ok, can = H30._clean_pin(r_rp)
    gate = bool(can.get("gate_pass"))
    om = can.get("obs_max_abs") or {}
    golden = (can.get("obs_bit_hashes") or {}).get("A")
    ps = can.get("pin_stats") or {}
    out["probe"] = {"clean_pin": pin_ok, "gate": gate, "obs_max_abs": om,
                    "gate_reason": can.get("gate_reason"),
                    "golden_hash_A": golden, "error": can.get("error"),
                    "pin_stats": {k: ps.get(k) for k in
                                  ("misses", "pw_freeze", "rebmk",
                                   "fusion_freeze", "hits", "lookups",
                                   "pw_hits", "pw_lookups")},
                    "pred_vs_meas": {o: {"pred": PRED.get(o),
                                         "meas": om.get(o)}
                                     for o in "ABCDEF"}}
    res_path.write_text(json.dumps(out, indent=1))
    print(f"[parent] surg RP: clean={pin_ok} gate={gate} "
          f"C={om.get('C')} D={om.get('D')} F={om.get('F')} "
          f"reason={can.get('gate_reason')} err={can.get('error')}",
          flush=True)

    if can.get("error") or r_rp.get("rc") != 0:
        out["verdict"] = {"kind": "INCONCLUSIVE",
                          "reason": f"RP probe errored (rc={r_rp.get('rc')}, "
                                    f"err={can.get('error')})"}
    elif not pin_ok:
        out["verdict"] = {
            "kind": "SURGICAL_NOT_CLEAN",
            "reason": "H_triton7's pw/fusion freeze does NOT stay fully "
                      "hit under the 2-slot change (see probe pin_stats): "
                      "the fusion cascade breaks the pin; FRZ-refrozen "
                      "FULL tables are the only valid unit"}
    elif not gate:
        out["verdict"] = {
            "kind": "SURGICAL_GATE_FAIL",
            "gate_reason": can.get("gate_reason"),
            "obs_max_abs": om, "additive_prediction": PRED,
            "reason": "pure 2-slot change rejected by the never-relaxed "
                      "gate; an F violation near 0.0319 confirms the "
                      "F-wall is slot-level truth and the 29894-draw "
                      "orphan's good F was cascade-driven"}
    else:
        # ---- capstone: V (3 replays + ref-hash) + P (5 paired rounds) ---
        cap_tag = args.tag + "_cap"
        cmd = [sys.executable,
               str(ROOT / "benchmarks" / "task25z28_capstone.py"),
               "--table", str(surg_path),
               "--base-table", str(H7),
               "--policy", "surgical_reallocation",
               "--workload", "B=1",
               "--rounds", str(args.rounds), "--iters", str(args.iters),
               "--warmup", str(args.warmup), "--replays", str(args.replays),
               "--win-ms", str(args.win_ms),
               "--tag", cap_tag]
        if golden:
            cmd[4:4] = ["--ref-hash", golden]
        print("[parent] capstone:", " ".join(cmd), flush=True)
        cap_res = ROOT / "results" / f"task25z28_capstone_{cap_tag}.json"
        rc = subprocess.call(cmd)
        cap_verdict = {}
        if cap_res.exists():
            cap_verdict = json.loads(cap_res.read_text()).get("verdict") or {}
        kind = cap_verdict.get("kind", "?")
        if rc != 0 and not cap_verdict:
            out["verdict"] = {"kind": "INCONCLUSIVE",
                              "reason": f"capstone rc={rc}, no verdict file"}
        elif kind == "ROBUST_ADOPTED":
            out["verdict"] = {
                "kind": "SURGICAL_ADOPTED",
                "median_diff_vs_H_triton7_ms": cap_verdict.get("median_diff_ms"),
                "wins": cap_verdict.get("wins"),
                "n_rounds": cap_verdict.get("n_rounds"),
                "stamped_table": str(surg_path),
                "reason": "pure 2-slot reallocation is deterministic + "
                          "gate-safe + net faster than H_triton7"}
        elif kind == "ROBUST_PERF_NEG":
            out["verdict"] = {
                "kind": "SURGICAL_NO_WIN",
                "median_diff_vs_H_triton7_ms": cap_verdict.get("median_diff_ms"),
                "reason": "deterministic + gate-safe but pure 2-slot delta "
                          "not net faster than H_triton7"}
        else:
            out["verdict"] = {"kind": f"SURGICAL_{kind}",
                              "capstone_verdict": cap_verdict}
    res_path.write_text(json.dumps(out, indent=1))
    print("VERDICT:", json.dumps(out["verdict"]), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())