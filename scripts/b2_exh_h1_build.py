"""Build EXHAUSTIVE+H1-constrained B=2 hybrid tables (offline, no GPU).

Hypothesis (task25z38): the B=2 obsA bias slots are known from the 25o
per-slot attribution (delta_obsA >= 0.0015 -> S01/S06/S07/S08; the 25p
H1 policy forces cuBLAS there and PASSES the gate at -3.75ms). Apply the
same constraint to each t25z36 EXHAUSTIVE capture: penalize all triton_
candidates in the 4 bias slots (25p _penalize semantics: mx*10+1), keep
the EXHAUSTIVE argmin templates everywhere else. If the A/B violations
of the unconstrained EXHAUSTIVE draws are driven by the bias slots, the
constrained table should pass the never-relaxed gate.

For each capture: match 25o slots by (op, 80-char cache_key prefix)
(25o stored truncated keys — same matching as task25p), verify a
non-triton candidate exists, penalize, verify per-slot argmin intent,
write the constrained table to the data disk.
"""
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXH_DIRS = {
    "att1": ("/cluster/data/users/yjy/FlowSpec/artifacts/"
             "task25z25_t25z36_att1_1797018806"),
    "att2": ("/cluster/data/users/yjy/FlowSpec/artifacts/"
             "task25z25_t25z36_att2_1797020115"),
    "att3": ("/cluster/data/users/yjy/FlowSpec/artifacts/"
             "task25z25_t25z36_att3_1797021452"),
}
PERSLOT_SRC = ROOT / "results" / "task25o_perslot_t25o.json"
TABLE_SRC = Path("/cluster/data/users/yjy/FlowSpec/artifacts/task25m/"
                 "table_iter5.json")  # for slot universe (same as 25p)
H1_DELTA_MIN = 0.0015
OUT_ROOT = Path("/cluster/data/users/yjy/FlowSpec/artifacts/task25z38")


def penalize(t, op, ck, pred):
    """25p _penalize semantics: push pred-matching candidates to the back."""
    slot = t["choices"][op][ck]["high"]
    mx = max(slot.values())
    for n in slot:
        if pred(n):
            slot[n] = mx * 10.0 + 1.0


def slot_argmin(t, op, ck):
    return min(t["choices"][op][ck]["high"].items(), key=lambda kv: kv[1])[0]


def main():
    ps = json.loads(PERSLOT_SRC.read_text())
    base_universe = json.loads(TABLE_SRC.read_text())
    all_slots = [(op, ck) for op, ins in base_universe["choices"].items()
                 for ck in ins]

    h1_slots = []
    for a in ps["arms"]:
        if (a.get("delta_obsA") or 0) < H1_DELTA_MIN:
            continue
        match = [(op, ck) for op, ck in all_slots
                 if op == a["op"] and ck.startswith(a["cache_key"])]
        assert len(match) == 1, f"slot match ambiguity for {a}"
        h1_slots.append(match[0])
    assert len(h1_slots) == 4, f"expected 4 H1 slots, got {len(h1_slots)}"
    print(f"H1 bias slots: {len(h1_slots)}")
    for op, ck in h1_slots:
        print(f"  {op} {ck[:80]}")

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    for att, d in EXH_DIRS.items():
        src = json.loads((Path(d) / "gemm_pw_table.json").read_text())
        t = copy.deepcopy(src)
        report = []
        for op, ck in h1_slots:
            slot = t["choices"].get(op, {}).get(ck)
            assert slot is not None, f"slot absent in {att}: {op} {ck[:60]}"
            cands = slot["high"]
            pre = slot_argmin(t, op, ck)
            cublas = {n: v for n, v in cands.items()
                      if not n.startswith("triton_")}
            assert cublas, f"no cuBLAS candidate in {att} {op} {ck[:60]}"
            best_cu = min(cublas.items(), key=lambda kv: kv[1])
            penalize(t, op, ck, lambda n: n.startswith("triton_"))
            post = slot_argmin(t, op, ck)
            assert post == best_cu[0], f"penalize failed {att} {op}"
            report.append({"op": op, "ck": ck[:80],
                           "pre_winner": pre[:40],
                           "pre_is_triton": pre.startswith("triton_"),
                           "forced_cublas": post[:40],
                           "cublas_ms": round(best_cu[1], 6),
                           "n_cublas": len(cublas)})
        # verify non-bias slots untouched
        for op, cks in src["choices"].items():
            for ck, precs in cks.items():
                if any(op == ho and ck == hc for ho, hc in h1_slots):
                    continue
                for prec in precs:
                    w_src = min(precs[prec].items(), key=lambda kv: kv[1])[0]
                    w_new = min(t["choices"][op][ck][prec].items(),
                                key=lambda kv: kv[1])[0]
                    assert w_src == w_new, f"non-bias slot changed: {op}"
        out_path = OUT_ROOT / f"exh_h1_{att}.json"
        out_path.write_text(json.dumps(t, indent=1))
        print(f"\n[{att}] constrained table -> {out_path}")
        for r in report:
            print(f"  {r['op']:>6} pre={r['pre_winner'][:36]:<38} "
                  f"triton={r['pre_is_triton']} -> forced={r['forced_cublas'][:36]} "
                  f"({r['cublas_ms']:.6f}ms, {r['n_cublas']} cublas cands)")
    print("\nALL BUILT + VERIFIED")


if __name__ == "__main__":
    main()