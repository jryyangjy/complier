"""Task 25z9 — validate the .kernel_perf carrier fix (library 25z8).

25z8 audit: an X1-replica run (shared inductor + fresh triton + pin)
reads 215 DISTINCT .kernel_perf files from the shared dir (plus the
content-addressed 2-char .py entries, benign). .kernel_perf is the
FUSION-benchmark timing cache: ComboKernel's can_fuse compares
ms2-clone < ms1, both sides benchmark-driven via
benchmark_codegened_module/benchmark_combo_kernel, which load stale
timings from <module>.kernel_perf. NOT gated by
TORCHINDUCTOR_FX_GRAPH_CACHE, NOT covered by the
check_autotune_cache bypass => stale-vs-fresh asymmetric comparison
flips fusion structure (pw 1722 vs 1165 lookups) => reduction order
=> the regime flip (27898158 shared-era vs fce271f5 fresh).

Library fix (autotune_pin.py, this commit): pin/capture mode bypasses
.kernel_perf reads (os.path.exists extension-scoped) and skips
.kernel_perf writes (triton codegen write_atomic) => every fusion
benchmark is fresh; pinned runs never mutate the on-disk cache.
Mock-tested (read/write/uninstall) on the login node.

Arms (each = fresh process + fresh triton + EXT/pass table + pin):
  K0 — shared inductor + EXT table: with the fix the shared dir can
       no longer feed stale fusion timings => EXPECT fce271f5 (the
       fresh regime). Carrier PROOF + fix validation in one run.
  K1 — fresh inductor + EXT table: regression arm => EXPECT fce271f5
       (the fix must not change fresh-cache behavior; FR2/FR3/V1/V2
       baseline).
  K2 — shared inductor + PASS table (task25z6_table_pass.json):
       deploy-robustness proof => EXPECT e9a20612 (the 25z7-validated
       gate-passing system, cache-dir-independent) AND gate pass
       (maxA < 0.03) reproduced.
Verdicts:
  K0==K1==fce271f5 => CARRIER_PROVEN + fix works (shared dir now
      behaves like fresh).
  K2==e9a20612 + gate pass => the deterministic gate-passing system
      is deployable on ANY cache dir state (shared included).
  K0==27898158 => fix insufficient (a second .kernel_perf path or
      another carrier exists) — audit again with write-side traced.
Results -> results/task25z9_kperf_fix_{tag}.json. Env:
TORCHINDUCTOR_FX_GRAPH_CACHE=0.
"""
from __future__ import annotations

import argparse, json, os, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "results" / "task25z3_table_ext.json"
PASS = ROOT / "results" / "task25z6_table_pass.json"
DATA = Path(os.environ.get(
    "FLOWSPEC_DATA", "/cluster/data/users/yjy/FlowSpec"))
SH_IND = str(DATA / "cache" / "inductor")
REF_FRESH_A = "fce271f5d03c8931"   # fresh-regime / EXT table
REF_PASS_A = "e9a206123d692ab8"    # pass table (25z6 D1 / 25z7 V1V2)
REF_SHARED_A = "27898158acb040d0"  # shared-era (pre-fix carrier)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="t25z9")
    args = ap.parse_args()
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "benchmarks"))

    import torch  # noqa: F401
    assert torch.cuda.is_available(), "GPU node required"
    assert os.environ.get("TORCHINDUCTOR_FX_GRAPH_CACHE") == "0"
    print(f"[parent] hostname={os.uname().nodename}", flush=True)

    res_path = ROOT / "results" / f"task25z9_kperf_fix_{args.tag}.json"
    out = {"protocol": {"phase": "task25z9_kperf_fix",
                        "fix": "kernel_perf read/write bypass (pin/capture)",
                        "ref_fresh_A": REF_FRESH_A,
                        "ref_pass_A": REF_PASS_A,
                        "ref_shared_A": REF_SHARED_A},
           "children": {}}
    res_path.write_text(json.dumps(out, indent=1))

    arms = {
        "K0": {"script": "task25z3_pw_census.py", "table": str(EXT),
               "ind": SH_IND, "desc": "shared ind + EXT (fix on)"},
        "K1": {"script": "task25z3_pw_census.py", "table": str(EXT),
               "ind": None, "desc": "fresh ind + EXT (regression)"},
        "K2": {"script": "task25z7_validate_pass.py", "table": str(PASS),
               "ind": SH_IND, "desc": "shared ind + PASS table"},
    }
    for role, spec in arms.items():
        root = DATA / "artifacts" / f"task25z9_{role}_{int(time.time())}"
        for sub in ("triton", "inductor", "xdg"):
            (root / sub).mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env["TORCHINDUCTOR_CACHE_DIR"] = spec["ind"] or str(root / "inductor")
        env["TRITON_CACHE_DIR"] = str(root / "triton")
        env["XDG_CACHE_HOME"] = str(root / "xdg")
        cj = root / f"child_{role}.json"
        t0 = time.time()
        rc = subprocess.call([sys.executable,
                              str(ROOT / "benchmarks" / spec["script"]),
                              "--child", "--role", role,
                              "--table", spec["table"],
                              "--json-out", str(cj)], env=env)
        dt = time.time() - t0
        rec = {"rc": rc, "seconds": round(dt, 1), "desc": spec["desc"]}
        if cj.exists():
            rec.update(json.loads(cj.read_text()))
        out["children"][role] = rec
        res_path.write_text(json.dumps(out, indent=1))
        can = rec.get("canary") or {}
        print(f"[parent] {role}: rc={rc} {dt:.0f}s "
              f"A={(can.get('obs_bit_hashes') or {}).get('A')} "
              f"maxA={(can.get('max_abs') or {}).get('A')} "
              f"kpbypass={(can.get('pin_stats') or {}).get('kernel_perf_bypass')}",
              flush=True)

    def ha(role):
        can = (out["children"].get(role) or {}).get("canary") or {}
        return (can.get("obs_bit_hashes") or {}).get("A")

    def ma(role, nm="A"):
        can = (out["children"].get(role) or {}).get("canary") or {}
        return (can.get("max_abs") or {}).get(nm)

    k0, k1, k2 = ha("K0"), ha("K1"), ha("K2")
    v = {"hash_K0_sharedFixed": k0, "hash_K1_fresh": k1,
         "hash_K2_sharedPass": k2,
         "maxA_K2": ma("K2"),
         "ref_fresh": REF_FRESH_A, "ref_pass": REF_PASS_A}
    carrier_proven = (k0 == REF_FRESH_A and k1 == REF_FRESH_A)
    deploy_robust = (k2 == REF_PASS_A and (ma("K2") or 1) < 0.03)
    if k0 == REF_SHARED_A:
        v["readout"] = ("FIX_INSUFFICIENT: K0 still 27898158 — the "
                        ".kernel_perf bypass did not neutralize the "
                        "carrier; re-audit (another read path or a "
                        "second carrier in the shared dir)")
    elif carrier_proven and deploy_robust:
        v["readout"] = ("CARRIER_PROVEN + FIX_VALIDATED + "
                        "DEPLOY_ROBUST: K0 (shared+fix)==K1 (fresh)=="
                        "fce271f5 => .kernel_perf WAS the carrier and "
                        "pin mode is now cache-dir-independent; K2 "
                        "(shared+pass table)==e9a20612 with gate "
                        "reproduced => the deterministic gate-passing "
                        "system deploys on ANY cache dir state")
    elif carrier_proven:
        v["readout"] = ("CARRIER_PROVEN + FIX_VALIDATED but K2 "
                        f"unexpected (K2={k2} maxA={ma('K2')}) — "
                        "inspect the pass-table arm")
    else:
        v["readout"] = (f"PARTIAL: K0={k0} K1={k1} K2={k2} — "
                        "inspect children records")
    out["verdict"] = v
    res_path.write_text(json.dumps(out, indent=1))
    print("VERDICT:", json.dumps(v, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())