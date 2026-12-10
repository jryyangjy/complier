"""Task 25z10 — decisive carrier subset bisection (.kernel_perf vs .py).

25z9 K0: shared dir + pin + .kernel_perf bypass STILL = 27898158
(bypass fired 200x) => .kernel_perf is NOT the (sole) carrier. The
25z8 audit shows the ONLY in-process reads from the shared dir are
.kernel_perf (200 events / 44 files) and 2-char .py (66 events). But
a content-address check on the shared .py files found 3/20 whose
basename != code_hash(content) — the .py naming is NOT a pure
function of current content (non-empty `extra`, or a non-PyCodeCache
writer), weakening the "content-addressed => benign" assumption.

Arms (each = fresh process + fresh triton + EXT table + pin/fix):
  KA — TORCHINDUCTOR_CACHE_DIR = subset dir holding ONLY the shared
       dir's *.kernel_perf files (2-char structure preserved). No
       stale .py. .kernel_perf reads bypassed by the fix anyway.
       Expect fce271f5 (nothing load-bearing present).
  KB — subset dir holding ONLY the shared dir's *.py files (3121).
       If KB = 27898158 => the stale .py wrappers ARE the carrier
       (loaded instead of regenerated; content differs from current
       codegen despite the name) — dig into WHICH files and why.
       If KB = fce271f5 => .py innocent too; the carrier is a read
       path the Python audit hook misses (C-level I/O) => re-audit
       with broader event coverage.
Subset dirs prebuilt: artifacts/task25z10_KA (5.8M), _KB (155M).
Results -> results/task25z10_subset_bisect_{tag}.json. Env:
TORCHINDUCTOR_FX_GRAPH_CACHE=0.
"""
from __future__ import annotations

import argparse, json, os, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "results" / "task25z3_table_ext.json"
DATA = Path(os.environ.get(
    "FLOWSPEC_DATA", "/cluster/data/users/yjy/FlowSpec"))
KA = str(DATA / "artifacts" / "task25z10_KA")
KB = str(DATA / "artifacts" / "task25z10_KB")
REF_FRESH_A = "fce271f5d03c8931"
REF_SHARED_A = "27898158acb040d0"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="t25z10")
    ap.add_argument("--child", action="store_true")
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--role", default="KA")
    args = ap.parse_args()
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "benchmarks"))
    if args.child:
        # delegate to the 25z3 child (canary hash + census)
        return subprocess.call([sys.executable,
                                str(ROOT / "benchmarks" /
                                    "task25z3_pw_census.py"),
                                "--child", "--role", args.role,
                                "--table", str(EXT),
                                "--json-out", str(args.json_out)])

    import torch  # noqa: F401
    assert torch.cuda.is_available(), "GPU node required"
    assert os.environ.get("TORCHINDUCTOR_FX_GRAPH_CACHE") == "0"
    print(f"[parent] hostname={os.uname().nodename}", flush=True)

    res_path = ROOT / "results" / f"task25z10_subset_bisect_{args.tag}.json"
    out = {"protocol": {"phase": "task25z10_subset_bisect",
                        "KA": KA, "KB": KB,
                        "ref_fresh_A": REF_FRESH_A,
                        "ref_shared_A": REF_SHARED_A},
           "children": {}}
    res_path.write_text(json.dumps(out, indent=1))

    for role, ind in (("KA", KA), ("KB", KB)):
        root = DATA / "artifacts" / f"task25z10_run{role}_{int(time.time())}"
        for sub in ("triton", "xdg"):
            (root / sub).mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env["TORCHINDUCTOR_CACHE_DIR"] = ind
        env["TRITON_CACHE_DIR"] = str(root / "triton")
        env["XDG_CACHE_HOME"] = str(root / "xdg")
        cj = root / f"child_{role}.json"
        t0 = time.time()
        rc = subprocess.call([sys.executable, __file__, "--child",
                              "--role", role, "--json-out", str(cj)],
                             env=env)
        dt = time.time() - t0
        rec = {"rc": rc, "seconds": round(dt, 1), "ind": ind}
        if cj.exists():
            rec.update(json.loads(cj.read_text()))
        out["children"][role] = rec
        res_path.write_text(json.dumps(out, indent=1))
        can = rec.get("canary") or {}
        print(f"[parent] {role}: rc={rc} {dt:.0f}s "
              f"A={(can.get('obs_bit_hashes') or {}).get('A')}", flush=True)

    def ha(role):
        can = (out["children"].get(role) or {}).get("canary") or {}
        return (can.get("obs_bit_hashes") or {}).get("A")

    ka, kb = ha("KA"), ha("KB")
    v = {"hash_KA_kernelperfOnly": ka, "hash_KB_pyOnly": kb,
         "ref_fresh": REF_FRESH_A, "ref_shared": REF_SHARED_A}
    if kb == REF_SHARED_A:
        v["readout"] = ("PY_CARRIER: KB (stale .py wrappers only) = "
                        "27898158 => the shared dir's generated .py "
                        "modules ARE loaded instead of regenerated and "
                        "carry the old numerics; .py naming is NOT a "
                        "pure content hash (3/20 basename mismatch) — "
                        "next: identify which .py files differ and "
                        "whether pin mode must bypass PyCodeCache disk "
                        "load")
    elif ka == REF_SHARED_A:
        v["readout"] = ("KERNELPERF_CARRIER_DESPITE_BYPASS: KA = "
                        "27898158 => .kernel_perf files alone flip it "
                        "(the bypass did not cover the deciding path)")
    elif ka == REF_FRESH_A and kb == REF_FRESH_A:
        v["readout"] = ("NEITHER_SUBSET_CARRIES: KA==KB==fce271f5 => "
                        "the carrier is neither .kernel_perf nor .py "
                        "alone; it is a read path the Python audit "
                        "hook misses (C-level I/O) or requires the "
                        "full dir state => re-audit with broader "
                        "coverage / strace")
    else:
        v["readout"] = f"UNEXPECTED: KA={ka} KB={kb}"
    out["verdict"] = v
    res_path.write_text(json.dumps(out, indent=1))
    print("VERDICT:", json.dumps(v, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())