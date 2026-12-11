"""Task 25z38 — EXHAUSTIVE + H1 bias-slot constraint at B=2 (gate attempt).

25z36 (job 29902) verdict EXHAUSTIVE_VARYING_GATE_FAIL: 3/3 B=2 EXHAUSTIVE
draws fail the never-relaxed gate; binding = obsA/obsB (B mean 0.0337 >
ceiling 0.03, 2/3 viol; A mean 0.0312), while C/D/E/F all pass with
headroom. The B=2 DEFAULT family (table_iter5 = 25m C5 capture) ALSO
fails the gate (25m verdict: 'no gate-passing pin replay in 6 attempts').
The only gate-passing B=2 configs are A0_base (envelope source) and the
25p H1_top4 hybrid (-3.75ms, adopted): 25o per-slot attribution found the
obsA bias in 4 triton GEMM slots (S01/S06/S07/S08, delta_obsA >= 0.0015:
f32 mm 720x720, bf16 mm 2048x2048, f32 addmm 720, f32 addmm 32); forcing
cuBLAS there passes the gate.

Hypothesis: the A/B violations of the EXHAUSTIVE draws are driven (at
least largely) by those same 4 bias slots. Constraining them to cuBLAS
(the 25p H1 policy) on top of each EXHAUSTIVE capture — keeping the
EXHAUSTIVE argmin templates in the other 9 slots — should pass the gate
AND keep the template perf win (predicted ~18us GEMM gain from the
9-slot template swaps, §10.74).

Constrained tables are pre-built + verified offline by
scripts/b2_exh_h1_build.py (bias-slot argmin forced to the fastest
cuBLAS candidate via 25p _penalize semantics; non-bias argmins
bit-identical to the source capture). This harness re-verifies, then
runs the 25z26 FRZ->RP flow per variant (pw/fusion cleared for FRZ,
re-frozen live under the constrained GEMM structure):

  variant att1/att2/att3: FRZ (pin constrained GEMM, freeze pw+fusion,
  dump FULL table) -> RP (pin FULL table -> deterministic 6-obs ->
  gate). Adopt the FIRST clean gate-PASS (early-stop). Clean = no error
  AND gate AND misses==0 AND pw_freeze==0 AND rebmk==0 AND
  hits==lookups AND pw_hits==pw_lookups AND fusion_freeze==0.

Verdicts:
  EXH_H1_ADOPTED   -> variant X clean+gate PASS: EXHAUSTIVE templates
                      ARE gate-compatible at B=2 under the H1 bias-slot
                      constraint. Table -> results/
                      autotune_pin_b2_t25z38_exh_h1.json (stamped).
                      Next: robustness + paired capstone vs H1_top4
                      (current B=2 deliverable, -3.75ms).
  EXH_H1_ALL_FAIL  -> all variants fail: the EXH-B2 table family is
                      gate-blocked across 5 unconstrained draws
                      (25z36 x3 + 25z36b x2) + 3 constrained variants;
                      B=2 deliverable remains H1_top4.

Results -> results/task25z38_exh_h1_{tag}.json
Env: FLOWSPEC_BATCH=2, TORCHINDUCTOR_FX_GRAPH_CACHE=0.
"""
from __future__ import annotations

import argparse, copy, json, os, shutil, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
assert os.environ.get("FLOWSPEC_BATCH") == "2", \
    "task25z38 is B=2-only: export FLOWSPEC_BATCH=2 (sbatch case task25z38)"
assert os.environ.get("TORCHINDUCTOR_FX_GRAPH_CACHE") == "0"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks"))
import task25z26_hybrid_attrib as h26  # child + _spawn + _cfg_dirs (B=2)

OBS_NAMES = ("A", "B", "C", "D", "E", "F")
PERSLOT_SRC = ROOT / "results" / "task25o_perslot_t25o.json"
H1_DELTA_MIN = 0.0015
EXH_DIRS = {
    "att1": ("/cluster/data/users/yjy/FlowSpec/artifacts/"
             "task25z25_t25z36_att1_1797018806"),
    "att2": ("/cluster/data/users/yjy/FlowSpec/artifacts/"
             "task25z25_t25z36_att2_1797020115"),
    "att3": ("/cluster/data/users/yjy/FlowSpec/artifacts/"
             "task25z25_t25z36_att3_1797021452"),
    # 25z36b follow-up draws (constrained tables built the same way;
    # use via --variants "36b_att1 36b_att2" if the att1-3 variants fail)
    "36b_att1": ("/cluster/data/users/yjy/FlowSpec/artifacts/"
                 "task25z25_t25z36b_att1_1797022932"),
    "36b_att2": ("/cluster/data/users/yjy/FlowSpec/artifacts/"
                 "task25z25_t25z36b_att2_1797024253"),
}
TABLES_ROOT = Path("/cluster/data/users/yjy/FlowSpec/artifacts/task25z38")
ADOPTED_OUT = "results/autotune_pin_b2_t25z38_exh_h1.json"


def build_h1_slots():
    """The 4 bias slots from the committed 25o ranking (25p matching:
    op + 80-char truncated cache_key prefix, unique match asserted)."""
    ps = json.loads(PERSLOT_SRC.read_text())
    universe = json.loads(Path(h26.DEF_TABLE).read_text())
    all_slots = [(op, ck) for op, ins in universe["choices"].items()
                 for ck in ins]
    h1 = []
    for a in ps["arms"]:
        if (a.get("delta_obsA") or 0) < H1_DELTA_MIN:
            continue
        match = [(op, ck) for op, ck in all_slots
                 if op == a["op"] and ck.startswith(a["cache_key"])]
        assert len(match) == 1, f"slot match ambiguity for {a}"
        h1.append(match[0])
    assert len(h1) == 4, f"expected 4 H1 slots, got {len(h1)}"
    return h1


def verify_constrained(constrained, capture, h1_slots):
    """Bias slots: argmin must be non-triton. Non-bias slots: argmin must
    equal the source capture's (constraint touched nothing else)."""
    problems = []
    h1_set = set(h1_slots)
    for op, cks in constrained["choices"].items():
        for ck, precs in cks.items():
            for prec in precs:
                cw = min(precs[prec].items(), key=lambda kv: kv[1])[0]
                if (op, ck) in h1_set:
                    if cw.startswith("triton_"):
                        problems.append(f"bias slot still triton: {op} {ck[:40]}")
                else:
                    src = capture["choices"].get(op, {}).get(ck, {}).get(prec)
                    if src is None:
                        problems.append(f"slot absent in capture: {op} {ck[:40]}")
                        continue
                    sw = min(src.items(), key=lambda kv: kv[1])[0]
                    if sw != cw:
                        problems.append(f"non-bias argmin changed: {op} {ck[:40]}")
    return problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="t25z38")
    ap.add_argument("--variants", default="att1,att2,att3")
    args = ap.parse_args()

    import torch  # noqa: F401
    assert torch.cuda.is_available(), "GPU node required"
    print(f"[parent] hostname={os.uname().nodename} "
          f"board={h26._run(['nvidia-smi', '-L'])[:90]}", flush=True)

    data = Path(os.environ.get(
        "FLOWSPEC_DATA", "/cluster/data/users/yjy/FlowSpec"))
    # accept comma- OR space-separated (space form survives sbatch
    # --export, which splits values on commas)
    variants = [v.strip() for v in args.variants.replace(",", " ").split()
                if v.strip()]
    for v in variants:
        assert v in EXH_DIRS, f"unknown variant {v}"

    h1_slots = build_h1_slots()
    res_path = ROOT / "results" / f"task25z38_exh_h1_{args.tag}.json"
    out = {"protocol": {
        "phase": "task25z38_exh_h1", "batch": 2,
        "hypothesis": "B=2 EXH A/B violations driven by the 25o bias slots; "
                      "H1 constraint (force cuBLAS on them) restores the gate",
        "h1_slots": [f"{op}|{ck[:80]}" for op, ck in h1_slots],
        "h1_delta_min": H1_DELTA_MIN,
        "exh_sources": {v: EXH_DIRS[v] for v in variants},
        "tables_root": str(TABLES_ROOT),
        "envelope_src": str(h26.ENVELOPE_SRC),
        "envelope_key": h26.ENVELOPE_KEY,
        "gate": "never-relaxed (task25c rule)",
        "variants": variants},
        "arms": {}, "variants": {}}
    res_path.write_text(json.dumps(out, indent=1))
    print(f"[parent] H1 slots: {len(h1_slots)}; variants: {variants}",
          flush=True)

    adopted = None
    for att in variants:
        cfg = f"H1exh_{att}"
        vinfo = {"exh_source": EXH_DIRS[att]}
        out["variants"][att] = vinfo
        constrained_path = TABLES_ROOT / f"exh_h1_{att}.json"
        constrained = json.loads(constrained_path.read_text())
        capture = json.loads(
            (Path(EXH_DIRS[att]) / "gemm_pw_table.json").read_text())
        problems = verify_constrained(constrained, capture, h1_slots)
        vinfo["verify_problems"] = problems
        if problems:
            vinfo["verdict"] = f"BUILD_FAIL: {problems[:3]}"
            res_path.write_text(json.dumps(out, indent=1))
            print(f"[parent] {att} BUILD FAIL: {problems[:3]}", flush=True)
            continue

        # clear pw/fusion for FRZ (constrained GEMM changes the pw kernel
        # set — 25n: 29 unseen pw kernels; FRZ re-freezes live)
        base = copy.deepcopy(constrained)
        base["pointwise"] = {}
        base["fusion_timings"] = {}
        cache_root = h26._cfg_dirs(data, args.tag, cfg)
        base_path = cache_root / "hybrid_gemm.json"
        base_path.write_text(json.dumps(base, indent=1))

        # ---- FRZ: pin constrained GEMM, freeze pw+fusion, dump FULL -----
        r_frz = h26._spawn(args.tag, cfg, "FRZ", cache_root, str(base_path),
                           res_path, out)
        frz_can = h26._can(r_frz)
        full_path = cache_root / "full_table.json"
        if frz_can.get("error") or not full_path.exists():
            vinfo["verdict"] = f"INCONCLUSIVE: FRZ error={frz_can.get('error')}"
            res_path.write_text(json.dumps(out, indent=1))
            print(f"[parent] {att} FRZ failed: {frz_can.get('error')}",
                  flush=True)
            continue
        vinfo["frz"] = {"n_pw_frozen": frz_can.get("full_n_pw"),
                        "n_fusion_frozen": frz_can.get("full_n_fusion")}
        print(f"[parent] {att} FRZ: {frz_can.get('full_n_pw')} pw + "
              f"{frz_can.get('full_n_fusion')} fusion frozen", flush=True)

        # ---- RP: pin FULL table -> deterministic -> gate -----------------
        r_rp = h26._spawn(args.tag, cfg, "RP", cache_root, str(full_path),
                          res_path, out)
        rp_can = h26._can(r_rp)
        ps = rp_can.get("pin_stats") or {}
        ffrz = ps.get("fusion_freeze")
        gate = rp_can.get("gate_pass")
        clean = (not rp_can.get("error") and gate
                 and ps.get("misses") == 0 and ps.get("pw_freeze") == 0
                 and ps.get("rebmk") == 0
                 and ps.get("hits") == ps.get("lookups")
                 and ps.get("pw_hits") == ps.get("pw_lookups")
                 and ffrz == 0)
        vinfo["rp"] = {"gate": gate,
                       "gate_reason": rp_can.get("gate_reason"),
                       "obs_max_abs": rp_can.get("obs_max_abs"),
                       "hash_A": (rp_can.get("obs_bit_hashes") or {}).get("A"),
                       "fusion_freeze": ffrz, "pin_stats": ps,
                       "clean": clean}
        res_path.write_text(json.dumps(out, indent=1))
        om = rp_can.get("obs_max_abs") or {}
        print(f"[parent] {att} RP: gate={gate} obsA={om.get('A')} "
              f"obsB={om.get('B')} clean={clean} "
              f"reason={rp_can.get('gate_reason')}", flush=True)

        if clean and gate and adopted is None:
            adopted = att
            full = json.loads(full_path.read_text())
            meta = dict(full.get("meta") or {})
            meta.update({
                "policy": "exh_h1_constraint",
                "workload": "B=2",
                "gate_verified": True,
                "source_capture": EXH_DIRS[att],
                "h1_slots": [f"{op}|{ck[:80]}" for op, ck in h1_slots],
                "obs_max_abs": om,
                "hash_A": (rp_can.get("obs_bit_hashes") or {}).get("A"),
            })
            full["meta"] = meta
            out_path = ROOT / ADOPTED_OUT
            out_path.write_text(json.dumps(full, indent=1))
            vinfo["verdict"] = "ADOPTED (clean + gate PASS)"
            print(f"[parent] {att} ADOPTED -> {ADOPTED_OUT}", flush=True)
            break  # early-stop

    # ---- verdict ---------------------------------------------------------
    if adopted:
        v = out["variants"][adopted]["rp"]
        out["verdict"] = (
            f"EXH_H1_ADOPTED: variant {adopted} is clean + gate PASS at "
            f"B=2 under the H1 bias-slot constraint (obsA={v['obs_max_abs'].get('A')}, "
            f"obsB={v['obs_max_abs'].get('B')}). EXHAUSTIVE templates are "
            f"gate-compatible at B=2 when the 25o bias slots are forced to "
            f"cuBLAS. Table = {ADOPTED_OUT}. Next: robustness (bit-identical "
            f"replays) + paired capstone vs H1_top4 (current B=2 deliverable, "
            f"-3.75ms).")
    else:
        summ = "; ".join(
            f"{att}: gate={(out['variants'][att].get('rp') or {}).get('gate')} "
            f"obsA={(out['variants'][att].get('rp') or {}).get('obs_max_abs', {}).get('A')} "
            f"obsB={(out['variants'][att].get('rp') or {}).get('obs_max_abs', {}).get('B')}"
            for att in variants)
        out["verdict"] = (
            f"EXH_H1_ALL_FAIL: no variant clean+gate PASS ({summ}). The "
            f"B=2 EXHAUSTIVE table family is gate-blocked across 5 "
            f"unconstrained draws (25z36 x3 + 25z36b x2) and 3 "
            f"H1-constrained variants; the B=2 deliverable remains the "
            f"25p H1_top4 hybrid (-3.75ms, gate PASS). The bias-slot "
            f"constraint does NOT fully restore the gate for EXHAUSTIVE "
            f"template swaps — remaining A/B error comes from non-bias "
            f"slots; open follow-up: per-slot attribution of the EXH "
            f"templates (25o-style at B=2).")
    res_path.write_text(json.dumps(out, indent=1))
    print("VERDICT:", out["verdict"], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())