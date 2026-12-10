"""Task 25z5 — shared-vs-fresh cache-layer bisection (residual of 25z3).

25z3 result: fresh + extended table = DETERMINISTIC (FR2==FR3, all 6
obs, A=fce271f5). But SH (shared cache + extended table + bypass)
still produces the old shared-era numerics (27898158) even though:
  - pw side is fully table-served there too (1722/1722, 0 freezes),
  - GEMM side was exonerated (25z2: subset=0, drift=0),
  - offline diff: ALL 150 FR2 triton keydirs exist in the shared cache
    with IDENTICAL SASS (150/150),
  - offline diff: all 269 common inductor files (wrappers, configs)
    are content-identical (only 7 .kernel_perf timing records differ).
So selection is identical and the artifacts the shared cache serves
are identical to what fresh codegen produces — yet the outputs differ.
Structural hint: SH instantiated fewer autotuners (pw_cache_bypass
204 vs 215) but fired MORE pw hooks (1722 vs 1165) than fresh runs.

This probe bisects the two cache layers at RUNTIME (shared cache is
3GB with cross-era accumulation; static diffs can't see entries the
SH run reads that fresh codegen never generates):
  X0 — shared inductor + shared triton        (control, expect 27898158)
  X1 — shared inductor + FRESH  triton        (flip => triton carrier)
  X2 — FRESH  inductor + shared triton        (flip => inductor carrier)
Both-shared flips vs neither flips discriminates single-layer vs
combination carriers.

Readout:
  X1==X0 and X2==FR2 => inductor layer is the carrier
  X2==X0 and X1==FR2 => triton layer is the carrier (contradicts SASS
      identity => would point at cache-key/routing, not binaries)
  X1==X2==X0          => combination carrier (both layers needed)
  X1==X2==FR2         => SH's 27898158 needs BOTH shared layers —
      i.e. the delta is in what the shared cache SERVES COMBINED
      (stale combined-state routing); next step: entry-level provenance
      (which files does the SH run actually read).

Results -> results/task25z5_cache_bisect_{tag}.json. Env:
TORCHINDUCTOR_FX_GRAPH_CACHE=0 (asserted in child).
"""
from __future__ import annotations

import argparse, json, os, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "results" / "task25z3_table_ext.json"
DATA = Path(os.environ.get(
    "FLOWSPEC_DATA", "/cluster/data/users/yjy/FlowSpec"))
SH_IND = str(DATA / "cache" / "inductor")
SH_TRI = str(DATA / "cache" / "triton")
REF_FRESH_A = "fce271f5d03c8931"   # 25z3 FR2/FR3 frozen system
REF_SHARED_A = "27898158acb040d0"  # 25z3 SH / S1 / B4 / 29557-era


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="t25z5")
    args = ap.parse_args()
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "benchmarks"))

    import torch  # noqa: F401
    assert torch.cuda.is_available(), "GPU node required"
    assert os.environ.get("TORCHINDUCTOR_FX_GRAPH_CACHE") == "0"
    print(f"[parent] hostname={os.uname().nodename}", flush=True)

    import task25z3_pw_census as t3  # reuse the child verbatim

    res_path = ROOT / "results" / f"task25z5_cache_bisect_{args.tag}.json"
    out = {"protocol": {"phase": "task25z5_cache_bisect",
                        "table": str(EXT),
                        "ref_fresh_A": REF_FRESH_A,
                        "ref_shared_A": REF_SHARED_A},
           "children": {}}
    res_path.write_text(json.dumps(out, indent=1))

    combos = {
        # role: (inductor_dir or None=shared, triton_dir or None=shared)
        "X0": (SH_IND, SH_TRI),
        "X1": (SH_IND, None),   # shared inductor, fresh triton
        "X2": (None, SH_TRI),   # fresh inductor, shared triton
    }
    for role, (ind, tri) in combos.items():
        root = DATA / "artifacts" / f"task25z5_{role}_{int(time.time())}"
        for sub in ("triton", "inductor", "xdg"):
            (root / sub).mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env["TORCHINDUCTOR_CACHE_DIR"] = ind or str(root / "inductor")
        env["TRITON_CACHE_DIR"] = tri or str(root / "triton")
        env["XDG_CACHE_HOME"] = str(root / "xdg")
        cj = root / f"child_{role}.json"
        t0 = time.time()
        rc = subprocess.call([sys.executable,
                              str(ROOT / "benchmarks" /
                                  "task25z3_pw_census.py"),
                              "--child", "--role", role,
                              "--table", str(EXT),
                              "--json-out", str(cj)], env=env)
        dt = time.time() - t0
        rec = {"rc": rc, "seconds": round(dt, 1),
               "inductor": "SHARED" if ind else "fresh",
               "triton": "SHARED" if tri else "fresh"}
        if cj.exists():
            rec.update(json.loads(cj.read_text()))
        out["children"][role] = rec
        res_path.write_text(json.dumps(out, indent=1))
        can = rec.get("canary") or {}
        print(f"[parent] child {role}: rc={rc} {dt:.0f}s "
              f"A={(can.get('obs_bit_hashes') or {}).get('A')}",
              flush=True)

    def ha(role):
        can = (out["children"].get(role) or {}).get("canary") or {}
        return (can.get("obs_bit_hashes") or {}).get("A")

    v = {"hash_X0_shared_shared": ha("X0"),
         "hash_X1_sharedInd_freshTri": ha("X1"),
         "hash_X2_freshInd_sharedTri": ha("X2"),
         "ref_fresh_A": REF_FRESH_A, "ref_shared_A": REF_SHARED_A}
    x0, x1, x2 = v["hash_X0_shared_shared"], \
        v["hash_X1_sharedInd_freshTri"], v["hash_X2_freshInd_sharedTri"]
    if x1 == REF_SHARED_A and x2 == REF_FRESH_A:
        v["readout"] = ("INDUCTOR_CARRIER: shared inductor cache flips "
                        "the numerics; fresh triton alone suffices to "
                        "restore the deterministic regime => the delta "
                        "lives in what the shared inductor cache serves "
                        "(stale combined-state routing); fix = inductor "
                        "cache hygiene (per-experiment dirs or key "
                        "audit), triton side is clean")
    elif x2 == REF_SHARED_A and x1 == REF_FRESH_A:
        v["readout"] = ("TRITON_CARRIER: shared triton cache flips the "
                        "numerics despite 150/150 SASS identity — "
                        "points at cache-key/routing differences, not "
                        "binaries")
    elif x0 == x1 == x2 == REF_SHARED_A:
        v["readout"] = ("COMBINATION_CARRIER: both shared layers "
                        "together produce 27898158; neither fresh "
                        "layer alone restores the deterministic "
                        "regime — the delta is in shared-cache "
                        "COMBINED state; next: entry-level provenance")
    elif x0 == x1 == x2 == REF_FRESH_A:
        v["readout"] = ("X0 CONTROL FLIPPED: shared+shared now gives "
                        "the fresh hash — 27898158 was not intrinsic "
                        "to the shared cache; the era flip is live "
                        "(shared cache contents changed since 25z3) — "
                        "re-audit shared cache provenance")
    else:
        v["readout"] = f"MIXED/UNEXPECTED: X0={x0} X1={x1} X2={x2}"
    out["verdict"] = v
    res_path.write_text(json.dumps(out, indent=1))
    print("VERDICT:", json.dumps(v, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())