"""Task 25z5b — decisive test: the AOT autograd cache is the carrier.

25z5 bisection: X1 (shared inductor + fresh triton) = 27898158 (the
shared-era numerics), X2 (fresh inductor + shared triton) = fce271f5
(the deterministic regime) => the shared INDUCTOR cache dir is the
carrier, triton side clean (150/150 SASS identical).

Static forensics pinpointed the suspect: the shared inductor cache has
  aotautograd/  (225 entries, oldest Dec 8, 26 written Dec 9, ZERO
                 written today)
  fxgraph/      (112 entries — inert: TORCHINDUCTOR_FX_GRAPH_CACHE=0,
                 fresh runs never create the dir)
which a FRESH inductor cache does NOT have. aotautograd/ is the
torch._functorch AOT autograd cache (AOTAutogradCacheEntry pickles
with compiled_fw), gated by torch._functorch.config.enable_autograd_cache
— env knob TORCHINDUCTOR_AUTOGRAD_CACHE, DEFAULT TRUE, and NEVER SET
in scripts/env.sh. TORCHINDUCTOR_FX_GRAPH_CACHE=0 does NOT gate it.

Hypothesis: today's shared-cache runs HIT stale AOT entries (zero
writes today = hits, not misses); the loaded AOT graph differs
structurally from a fresh trace (node order / AOT IDs — the known
AOT-ID hygiene defect) => different codegen cache keys / graph
structure => different numerics, while every selection stays
table-served (1722/1722 pw hits, 400/400 GEMM hits, 0 drift).

Children:
  A0 — X1 replica: shared inductor + fresh triton (control, expect
       27898158)
  A1 — A0 + TORCHINDUCTOR_AUTOGRAD_CACHE=0 (AOT cache disabled)
Verdict:
  A1 == fce271f5 => AOT autograd cache CONFIRMED as the carrier;
      fix = export TORCHINDUCTOR_AUTOGRAD_CACHE=0 in env.sh (or per-
      experiment cache dirs); the pin system was never broken — the
      deploy path was loading stale-era compiled graphs.
  A1 == 27898158 => carrier is elsewhere in the inductor dir (next:
      entry-level read tracing of the 2-char code-cache dirs).

Results -> results/task25z5b_autograd_cache_{tag}.json.
Env: TORCHINDUCTOR_FX_GRAPH_CACHE=0 (asserted in child).
"""
from __future__ import annotations

import argparse, json, os, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "results" / "task25z3_table_ext.json"
DATA = Path(os.environ.get(
    "FLOWSPEC_DATA", "/cluster/data/users/yjy/FlowSpec"))
SH_IND = str(DATA / "cache" / "inductor")
REF_FRESH_A = "fce271f5d03c8931"
REF_SHARED_A = "27898158acb040d0"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="t25z5b")
    args = ap.parse_args()
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "benchmarks"))

    import torch  # noqa: F401
    assert torch.cuda.is_available(), "GPU node required"
    assert os.environ.get("TORCHINDUCTOR_FX_GRAPH_CACHE") == "0"
    print(f"[parent] hostname={os.uname().nodename}", flush=True)

    res_path = ROOT / "results" / f"task25z5b_autograd_cache_{args.tag}.json"
    out = {"protocol": {"phase": "task25z5b_autograd_cache",
                        "table": str(EXT),
                        "ref_fresh_A": REF_FRESH_A,
                        "ref_shared_A": REF_SHARED_A},
           "children": {}}
    res_path.write_text(json.dumps(out, indent=1))

    combos = {
        "A0": {"desc": "X1 replica: shared inductor + fresh triton",
               "extra_env": {}},
        "A1": {"desc": "A0 + TORCHINDUCTOR_AUTOGRAD_CACHE=0",
               "extra_env": {"TORCHINDUCTOR_AUTOGRAD_CACHE": "0"}},
    }
    for role, spec in combos.items():
        root = DATA / "artifacts" / f"task25z5b_{role}_{int(time.time())}"
        for sub in ("triton", "inductor", "xdg"):
            (root / sub).mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env["TORCHINDUCTOR_CACHE_DIR"] = SH_IND
        env["TRITON_CACHE_DIR"] = str(root / "triton")
        env["XDG_CACHE_HOME"] = str(root / "xdg")
        env.update(spec["extra_env"])
        cj = root / f"child_{role}.json"
        t0 = time.time()
        rc = subprocess.call([sys.executable,
                              str(ROOT / "benchmarks" /
                                  "task25z3_pw_census.py"),
                              "--child", "--role", role,
                              "--table", str(EXT),
                              "--json-out", str(cj)], env=env)
        dt = time.time() - t0
        rec = {"rc": rc, "seconds": round(dt, 1), "desc": spec["desc"],
               "extra_env": spec["extra_env"]}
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

    a0, a1 = ha("A0"), ha("A1")
    v = {"hash_A0_sharedInd_freshTri": a0,
         "hash_A1_no_autograd_cache": a1,
         "ref_fresh_A": REF_FRESH_A, "ref_shared_A": REF_SHARED_A}
    if a1 == REF_FRESH_A:
        v["readout"] = ("AOT_AUTOGRAD_CACHE_CONFIRMED_CARRIER: disabling "
                        "the AOT autograd cache on the shared inductor "
                        "dir restores the deterministic regime "
                        "(fce271f5). Fix: TORCHINDUCTOR_AUTOGRAD_CACHE=0 "
                        "in env.sh / per-experiment cache dirs. The pin "
                        "system was never broken — shared-cache deploys "
                        "were loading stale-era compiled graphs.")
    elif a1 == REF_SHARED_A and a0 == REF_SHARED_A:
        v["readout"] = ("AOT_CACHE_NOT_THE_CARRIER: A1 still 27898158 — "
                        "the delta lives in another part of the shared "
                        "inductor dir; next: entry-level read tracing "
                        "of the 2-char code-cache dirs")
    else:
        v["readout"] = f"UNEXPECTED: A0={a0} A1={a1}"
    out["verdict"] = v
    res_path.write_text(json.dumps(out, indent=1))
    print("VERDICT:", json.dumps(v, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())