"""Task 25z30 — B=1 per-slot OBS error-budget attribution on H_triton7
(the B=1 analog of Task 25o's B=2 per-slot force-cuBLAS attribution), and
the feasibility map for CROSS-SLOT ERROR-BUDGET REALLOCATION.

Why this exists (the mechanism no prior task explored):
  The never-relaxed gate is a SHARED error budget across the 13 denoise GEMM
  slots. Measured consumptions (25z27, on top of H_triton7):
    baseline (DEFAULT on 7 KEEP slots):   obsC 0.030014  obsF 0.015674
    H_triton7 (EXHAUSTIVE on 7 KEEP):     obsC 0.034869  obsF 0.022304
      -> the 7 EXHAUSTIVE KEEP tiles consume +0.004855 obsC in total
    g4 cuBLAS->triton flip (gate_up 50x720x4096): obsC +0.000200, over the
      0.035014 ceiling by only +0.000055, perf gain ~17.8% (~0.3ms/predict)
    g1 flip: obsF +0.008454 (over 0.03 by +0.000758); g0/g2/g3: obsF
      +0.0108..+0.0116 (over by +0.0031..+0.0039); g5: obsC +0.003675.
  So the gate-blocked M=50 flips are budget-STARVED, not budget-free: g4
  needs a funder slot whose EXHAUSTIVE tile contributes >= 0.000055 obsC
  error over its DEFAULT tile. Reverting such a slot EXHAUSTIVE->DEFAULT
  frees its contribution; if the freed amount exceeds the flip's consumption
  AND the revert's latency cost < the flip's perf gain, the reallocation is
  NET POSITIVE while the gate is never touched. Offline latency margins
  (att3 vs DEF table, per launch): f32 glue slots ~0.0006-0.0021ms (cheapest
  to revert), attention bmm ~0.0006-0.0016ms, o_proj bf16 ~0.0025ms (most
  expensive). Which slot actually frees how much obsC/obsF is NOT knowable
  offline (fusion re-freeze cascades) — this job measures it.

Design (fits one 2h Slurm window, ~10.5min per FRZ+RP pair, 25z29 rate):
  canary: RP over the stamped H_triton7 FULL table (no rebuild) -> must
    reproduce meta.gate_single_run (obsA hash 0bbe4907db1c94c4, obsC
    0.034869). A hash mismatch = board/numerics-regime shift vs GPU-806baa89
    (25t/25u found per-board regimes) -> the delta map stays valid WITHIN
    this job's board but the 25z27-derived shortfalls may not transfer;
    flagged, not fatal.
  7 attribution arms (one per KEEP slot k): build_hybrid_force(exh3, cls,
    6 cuBLAS keys, force_map={k: DEFAULT winner of k}) -> the arm serves
    DEFAULT-triton on slot k and EXHAUSTIVE on the other 6 KEEP slots
    (single-slot deviation, clean attribution; fusion re-freeze FRZ->RP as
    in 25z27/29). Per arm: obs_max_abs for all 6 obs + pin cleanliness.
  Delta map: delta_k(obs) = obs(arm_k) - obs(canary). A NEGATIVE delta on
  the binding obs = that slot's EXHAUSTIVE tile consumes budget there =
  reverting it frees budget.

Funding demands (shortfall = how much a funder must free, from 25z27):
    g4 (obsC-bound): delta_k(C) <= -0.000055   [safe threshold -0.0002]
    g1 (obsF-bound): delta_k(F) <= -0.000758   [safe -0.0023]
    g5 (obsC-bound): delta_k(C) <= -0.003530   [safe -0.0106]
    g3 (obsF-bound): delta_k(F) <= -0.003090   [safe -0.0093]
    g0 (obsF-bound): delta_k(F) <= -0.003649   [safe -0.0109]
    g2 (obsF-bound): delta_k(F) <= -0.003929   [safe -0.0118]
  (safe = 3x shortfall, absorbs revert+flip non-additivity risk; 25z27
  showed obsF is non-additive across candidates, so strict-threshold
  funders are PROMISING, not proven — 25z31 measures the combination.)

Pre-registered verdict:
  BUDGET_MAP_COMPLETE     canary clean + all 7 arms clean-pin -> delta map
                          published; funders listed per flip target; next =
                          25z31 reallocation capstone (best strict funder +
                          flip, FRZ+RP+gate, then V+P perf if gate passes).
  NO_BUDGET_HEADROOM      canary+arms clean but NO slot meets the STRICT
                          g4 threshold (delta(C) <= -0.000055): DEFAULT
                          reverts cannot fund any M=50 flip on obsC; next =
                          cuBLAS-revert attribution arms (free the FULL slot
                          error, higher latency cost) or pivot.
  INCONCLUSIVE            canary or any arm errored / not clean-pin.

Results -> results/task25z30_budget_attrib_{tag}.json
Env: TORCHINDUCTOR_FX_GRAPH_CACHE=0; EXHAUSTIVE injected per child (25z26
_spawn) — the forced DEFAULT winners are EXHAUSTIVE-space candidates.
"""
from __future__ import annotations

import argparse, json, os, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks"))

import task25z26_hybrid_attrib as H26
import task25z27_hybrid_greedy as H27
import task25z29_nonargmin_probe as H29

STAMPED = ROOT / H26.HYBRID_OUT  # results/autotune_pin_denoise_t25z26_hybrid.json

# 25z27 measured flip consumptions vs H_triton7 (obs, delta, shortfall-over-
# ceiling). g4 is the cheapest target to fund; g0/g2/g3 need large obsF frees.
FLIP_DEMAND = {
    "bf16_50_720_4096":  ("C", 0.000200, 0.000055),  # g4 gate_up
    "f32_50_720":        ("F", 0.008454, 0.000758),  # g1
    "bf16_50_2048_720":  ("F", 0.011345, 0.003649),  # g0 down_proj (biggest gain)
    "bf16_50_720_1600":  ("F", 0.010786, 0.003090),  # g3
    "f32_50_1440_720":   ("C", 0.003675, 0.003530),  # g5 time_mlp
    "bf16_50_720_960":   ("F", 0.011625, 0.003929),  # g2 q_proj
}
SAFE_MULT = 3.0  # conservative threshold = SAFE_MULT x shortfall

# estimated launches/predict per slot shape (10 denoise steps). Counts
# derived from the task25_denoise_census same_shape_groups_post_fuse (16
# expert layers: o_proj/down/gate_up x16/step, q_proj/qkv x8/step — even
# layers fuse qkv, odd keep q/k/v separate; attention bmm x32/step across
# the 4 KEEP bmm slots; f32 time/action glue ~1-4/step). Used ONLY for the
# latency-cost/gain columns of the funding table — the 25z31 capstone
# measures real E2E deltas, so estimates are not load-bearing.
EST_LAUNCHES = {"bf16_50_960_720": 160,    # o_proj (KEEP)
                "bf16_50_2048_720": 160,   # down_proj (g0 flip)
                "bf16_50_720_4096": 160,   # gate_up fused (g4 flip)
                "bf16_50_720_1600": 80,    # qkv fused, even layers (g3)
                "bf16_50_720_960": 80,     # q_proj, odd layers (g2)
                "f32_50_720": 40,          # f32 glue (g1)
                "f32_50_1440_720": 40,     # time_mlp (g5)
                "f32_50_720_32": 40,       # action_out (KEEP)
                "f32_50_32_720": 10}       # time_mlp in (KEEP)
EST_LAUNCHES_DEFAULT = 80  # bmm: 32/step x10 = 320/predict over 4 slots


def _clean_pin(r_rp):
    """Pin-cleanliness independent of the gate: no error, finite, full hits,
    no freeze/rebench. An arm with gate=False but clean-pin is still valid
    for the delta map (its obs are deterministic)."""
    can = H26._can(r_rp)
    ps = can.get("pin_stats") or {}
    ok = (not can.get("error") and can.get("finite")
          and ps.get("misses") == 0 and ps.get("pw_freeze") == 0
          and ps.get("rebmk") == 0
          and ps.get("hits") == ps.get("lookups")
          and ps.get("pw_hits") == ps.get("pw_lookups")
          and ps.get("fusion_freeze") == 0)
    return ok, can


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="t25z30")
    ap.add_argument("--dry-run", action="store_true",
                    help="offline: build/verify the 7 arm tables, no GPU")
    args = ap.parse_args()

    import torch  # noqa: F401
    if not args.dry_run:
        assert torch.cuda.is_available(), "GPU node required"
    assert os.environ.get("TORCHINDUCTOR_FX_GRAPH_CACHE") == "0"

    exh3 = json.loads(Path(H26.EXH3_TABLE).read_text())
    deft = json.loads((ROOT / H26.DEF_TABLE).read_text())
    stamped = json.loads(STAMPED.read_text())
    cls = H26.classify(deft)
    cublas_keys = [k for k, (w, ic) in cls.items() if ic]
    exh_slots = H26.load_slots(exh3)
    def_slots = H26.load_slots(deft)
    stamped_slots = H26.load_slots(stamped)

    # KEEP slots = slots where the stamped H_triton7 serves a triton winner.
    keep_keys = []
    for k in cls:
        hc = stamped_slots.get(k, {})
        if hc and not min(hc.items(), key=lambda kv: kv[1])[0].startswith("mm-"):
            keep_keys.append(k)
    assert len(keep_keys) == 7, f"expected 7 KEEP slots, got {len(keep_keys)}"
    shape_of = {k: H27._slot_shape(k) for k in cls}
    keep_keys.sort(key=lambda k: shape_of[k])  # deterministic order

    exp_meta = (stamped.get("meta") or {}).get("gate_single_run") or {}
    exp_hash = exp_meta.get("hash_A")
    exp_obs = exp_meta.get("obs_max_abs") or {}

    out = {"protocol": {
        "phase": "task25z30_budget_attrib",
        "base": "H_triton7 (stamped FULL table)",
        "exh_source": H26.EXH3_TABLE, "def_table": H26.DEF_TABLE,
        "hypothesis": "the gate is a shared per-slot error budget; reverting "
                      "a KEEP slot EXHAUSTIVE->DEFAULT frees its obsC/obsF "
                      "contribution and can fund a gate-blocked M=50 flip "
                      "net-positive (g4 needs only -0.000055 obsC)",
        "gate": "never-relaxed (task25c rule); arms measured, none adopted "
                "by this job",
        "expected_canary": {"hash_A": exp_hash, "obs_max_abs": exp_obs},
        "flip_demand": {s: {"obs": o, "delta": d, "shortfall": sf,
                            "strict_threshold": -sf,
                            "safe_threshold": round(-sf * SAFE_MULT, 6)}
                        for s, (o, d, sf) in FLIP_DEMAND.items()},
        "keep_slots": [{"shape": shape_of[k],
                        "def_win": cls[k][0],
                        "def_t": round(min(def_slots[k].items(),
                                           key=lambda kv: kv[1])[1], 5),
                        "exh_t": round(min(exh_slots[k].items(),
                                           key=lambda kv: kv[1])[1], 5),
                        "est_launches": EST_LAUNCHES.get(shape_of[k],
                                                         EST_LAUNCHES_DEFAULT),
                        "latency_cost_if_reverted_ms_est": round(
                            (min(def_slots[k].items(), key=lambda kv: kv[1])[1]
                             - min(exh_slots[k].items(), key=lambda kv: kv[1])[1])
                            * EST_LAUNCHES.get(shape_of[k],
                                               EST_LAUNCHES_DEFAULT), 3)}
                       for k in keep_keys]},
        "arms": {}, "delta_map": {}}
    res_path = ROOT / "results" / f"task25z30_budget_attrib_{args.tag}.json"

    # ---- build + verify all 7 arm tables (offline, both modes) ----------
    plans = []
    import re
    for i, k in enumerate(keep_keys):
        shape = shape_of[k]
        cid = f"a{i}_{shape}_" + re.sub(r"[^A-Za-z0-9]", "", k[1])[:8]
        hybrid, forced = H29.build_hybrid_force(exh3, cls, cublas_keys,
                                                {k: cls[k][0]})
        mism = H29.verify_force(hybrid, cls, cublas_keys, {k: cls[k][0]})
        n_forced = sum(1 for f in forced if f["status"] == "FORCED")
        plans.append({"cid": cid, "key": k, "shape": shape,
                      "def_win": cls[k][0], "hybrid": hybrid,
                      "mism": mism, "n_forced": n_forced,
                      "n_expect": len(cublas_keys) + 1})
        print(f"[plan] {cid}: forced={n_forced}/{len(cublas_keys)+1} "
              f"mism={len(mism)} def_win={cls[k][0][:20]}", flush=True)
    if args.dry_run:
        ok = all(p["n_forced"] == p["n_expect"] and not p["mism"]
                 for p in plans)
        out["dry_run"] = {"all_ok": ok, "n_plans": len(plans)}
        res_path.write_text(json.dumps(out, indent=1))
        print(f"[dry] ALL_OK={ok}", flush=True)
        return 0 if ok else 1

    data = Path(os.environ.get(
        "FLOWSPEC_DATA", "/cluster/data/users/yjy/FlowSpec"))
    res_path.write_text(json.dumps(out, indent=1))
    if not args.dry_run:
        print(f"[parent] hostname={os.uname().nodename}", flush=True)

    # ---- canary: RP over the stamped FULL table --------------------------
    croot = H26._cfg_dirs(data, args.tag, "canary")
    r_can = H26._spawn(args.tag, "canary", "RP", croot, str(STAMPED),
                       res_path, out)
    can_ok, can = _clean_pin(r_can)
    can_obs = can.get("obs_max_abs") or {}
    can_hash = (can.get("obs_bit_hashes") or {}).get("A")
    can_match = (can_hash == exp_hash and
                 all(abs(can_obs.get(o, 9) - v) < 1e-6
                     for o, v in exp_obs.items()))
    out["canary"] = {"clean_pin": can_ok, "gate": can.get("gate_pass"),
                     "obs_max_abs": can_obs, "hash_A": can_hash,
                     "matches_stamped": can_match}
    res_path.write_text(json.dumps(out, indent=1))
    print(f"[canary] clean={can_ok} gate={can.get('gate_pass')} "
          f"hashA={can_hash} match_stamped={can_match} "
          f"obsC={can_obs.get('C')}", flush=True)
    if not can_ok:
        out["verdict"] = ("INCONCLUSIVE: canary RP not clean-pin "
                          f"(err={can.get('error')}).")
        res_path.write_text(json.dumps(out, indent=1))
        return 1

    # ---- 7 attribution arms ----------------------------------------------
    all_clean = True
    for p in plans:
        cid, k, shape = p["cid"], p["key"], p["shape"]
        cache_root = H26._cfg_dirs(data, args.tag, cid)
        hg_path = cache_root / "hybrid_gemm.json"
        hg_path.write_text(json.dumps(p["hybrid"], indent=1))
        if p["mism"] or p["n_forced"] != p["n_expect"]:
            out["arms"][cid] = {"verdict": f"BUILD_FAIL mism={len(p['mism'])}"}
            all_clean = False
            res_path.write_text(json.dumps(out, indent=1))
            continue
        r_frz = H26._spawn(args.tag, cid, "FRZ", cache_root, str(hg_path),
                           res_path, out)
        full_path = cache_root / "full_table.json"
        frz_can = H26._can(r_frz)
        if frz_can.get("error") or not full_path.exists():
            out["arms"][cid] = {"verdict": f"FRZ_FAIL err={frz_can.get('error')}"}
            all_clean = False
            res_path.write_text(json.dumps(out, indent=1))
            print(f"[parent] {cid} FRZ FAIL", flush=True)
            continue
        r_rp = H26._spawn(args.tag, cid, "RP", cache_root, str(full_path),
                          res_path, out)
        arm_ok, arm = _clean_pin(r_rp)
        om = arm.get("obs_max_abs") or {}
        out["arms"][cid] = {
            "shape": shape, "def_win": p["def_win"], "clean_pin": arm_ok,
            "gate": arm.get("gate_pass"), "gate_reason": arm.get("gate_reason"),
            "obs_max_abs": om,
            "hash_A": (arm.get("obs_bit_hashes") or {}).get("A"),
            "fusion_freeze": (arm.get("pin_stats") or {}).get("fusion_freeze")}
        res_path.write_text(json.dumps(out, indent=1))
        if not arm_ok:
            all_clean = False
        print(f"[parent] {cid} RP: clean={arm_ok} gate={arm.get('gate_pass')} "
              f"C={om.get('C')} F={om.get('F')} "
              f"err={arm.get('error')}", flush=True)

    # ---- delta map + funding analysis ------------------------------------
    if not all_clean:
        out["verdict"] = ("INCONCLUSIVE: canary clean but >=1 arm failed "
                          "clean-pin (see arms).")
        res_path.write_text(json.dumps(out, indent=1))
        print("VERDICT:", out["verdict"], flush=True)
        return 1

    deltas = {}
    for p in plans:
        cid = p["cid"]
        om = out["arms"][cid]["obs_max_abs"]
        deltas[cid] = {"shape": p["shape"],
                       **{o: round(om.get(o, 0) - can_obs.get(o, 0), 6)
                          for o in "ABCDEF"}}
    out["delta_map"] = {"base": "canary (in-job RP of stamped H_triton7)",
                        "per_slot": deltas}

    funders = {}
    for shape, (obs, delta, sf) in FLIP_DEMAND.items():
        strict, safe = [], []
        for p in plans:
            d = deltas[p["cid"]][obs]
            row = {"cid": p["cid"], "shape": p["shape"],
                   f"delta_{obs}": d,
                   "latency_cost_ms_est": round(
                       (min(def_slots[p["key"]].items(),
                            key=lambda kv: kv[1])[1]
                        - min(exh_slots[p["key"]].items(),
                               key=lambda kv: kv[1])[1])
                       * EST_LAUNCHES.get(p["shape"], EST_LAUNCHES_DEFAULT), 3),
                   "est_launches": EST_LAUNCHES.get(p["shape"],
                                                    EST_LAUNCHES_DEFAULT)}
            if d <= -sf:
                strict.append(row)
            if d <= -sf * SAFE_MULT:
                safe.append(row)
        strict.sort(key=lambda r: r[f"delta_{obs}"])
        safe.sort(key=lambda r: r[f"delta_{obs}"])
        funders[shape] = {"binding_obs": obs, "flip_delta": delta,
                          "shortfall": sf, "strict_funders": strict,
                          "safe_funders": safe}
    out["funding"] = funders

    g4 = funders["bf16_50_720_4096"]
    board_shift = not can_match
    if g4["strict_funders"]:
        v = (f"BUDGET_MAP_COMPLETE: delta map done (canary {'MATCHES' if not board_shift else 'BOARD-SHIFT vs'} "
             f"stamped). {len(g4['strict_funders'])}/7 slots can fund the g4 "
             f"flip at the strict threshold (best: "
             f"{g4['strict_funders'][0]['shape']} delta_C="
             f"{g4['strict_funders'][0]['delta_C']}, est revert cost "
             f"{g4['strict_funders'][0]['latency_cost_ms_est']}ms vs g4 gain "
             f"~0.3ms). Next = 25z31 reallocation capstone: revert best "
             f"strict funder to DEFAULT + force g4 EXHAUSTIVE argmin -> "
             f"FRZ+RP+gate; if PASS, V+P perf. "
             + ("NOTE board shift: shortfalls re-derive on this board."
                if board_shift else ""))
    else:
        v = (f"NO_BUDGET_HEADROOM: delta map done but NO slot meets the "
             f"strict g4 threshold (delta_C <= -0.000055); best delta_C = "
             f"{min(d['C'] for d in deltas.values())}. DEFAULT reverts "
             f"cannot fund M=50 flips on obsC. Next = cuBLAS-revert "
             f"attribution arms (free FULL slot error) or pivot.")
    out["verdict"] = v
    res_path.write_text(json.dumps(out, indent=1))
    print("VERDICT:", v, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())