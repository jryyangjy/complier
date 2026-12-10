"""Task 25z11 — family-spectrum bisection completion (.best_config +
aotautograd), the two file families 25z10 left untested.

25z10 verdict NEITHER_SUBSET_CARRIES: KA (.kernel_perf) and KB (.py)
both = fce271f5 (fresh regime). A file-family census of the shared
inductor dir then showed it also holds:
  * 857 *.best_config   (<cache>/<2char>/<sha>.best_config)
  * 225 aotautograd/    (<cache>/aotautograd/<key>/<key>, extensionless)
  * 118 fxgraph/        (gated by TORCHINDUCTOR_FX_GRAPH_CACHE=0; 25z8
                         audit saw no fxgraph reads => excluded)
  *   1 cache/ fingerprint file (device+triton version; benign)
Neither 25z10 subset contained .best_config or aotautograd.

Bypass-coverage analysis: check_autotune_cache_pin (pw_cache_bypass)
nominally neutralizes .best_config; the os.path.exists bypass
neutralizes .kernel_perf. NEITHER bypass covers the aotautograd/
extensionless family, which is also NOT gated by
TORCHINDUCTOR_FX_GRAPH_CACHE (that flag only gates fxgraph). aotautograd
is therefore the strongest untested carrier candidate.

Arms (each = fresh process + fresh triton + EXT table + pin/bypass,
TORCHINDUCTOR_CACHE_DIR = the subset dir only):
  KC — ONLY the shared dir's *.best_config (857, 2-char structure).
       If KC = 27898158 => .best_config IS the carrier and the
       check_autotune_cache bypass has an uncovered read path (a
       captured reference or a C-level load). If fce271f5 => .best_config
       is neutralized (bypass works) or innocent.
  KD — ONLY the shared dir's aotautograd/ subtree (225, nested).
       If KD = 27898158 => the aotautograd cache IS the carrier (the
       25z8 audit missed it => C-level I/O); clean fix = disable
       aotautograd cache reads in pin mode. If fce271f5 => innocent.
Reference hashes: REF_FRESH_A=fce271f5d03c8931, REF_SHARED_A=27898158.
Subset dirs prebuilt: artifacts/task25z11_KC (5.6M), _KD (225M).
Results -> results/task25z11_family_bisect_{tag}.json. Env:
TORCHINDUCTOR_FX_GRAPH_CACHE=0.
"""
from __future__ import annotations

import argparse, json, os, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "results" / "task25z3_table_ext.json"
DATA = Path(os.environ.get(
    "FLOWSPEC_DATA", "/cluster/data/users/yjy/FlowSpec"))
KC = str(DATA / "artifacts" / "task25z11_KC")
KD = str(DATA / "artifacts" / "task25z11_KD")
REF_FRESH_A = "fce271f5d03c8931"
REF_SHARED_A = "27898158acb040d0"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="t25z11")
    ap.add_argument("--child", action="store_true")
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--role", default="KC")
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

    res_path = ROOT / "results" / f"task25z11_family_bisect_{args.tag}.json"
    out = {"protocol": {"phase": "task25z11_family_bisect",
                        "KC": KC, "KD": KD,
                        "ref_fresh_A": REF_FRESH_A,
                        "ref_shared_A": REF_SHARED_A},
           "children": {}}
    res_path.write_text(json.dumps(out, indent=1))

    for role, ind in (("KC", KC), ("KD", KD)):
        root = DATA / "artifacts" / f"task25z11_run{role}_{int(time.time())}"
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

    kc, kd = ha("KC"), ha("KD")
    v = {"hash_KC_bestConfigOnly": kc, "hash_KD_aotautogradOnly": kd,
         "ref_fresh": REF_FRESH_A, "ref_shared": REF_SHARED_A}
    if kd == REF_SHARED_A:
        v["readout"] = ("AOTAUTOGRAD_CARRIER: KD (aotautograd/ subtree "
                        "only) = 27898158 => the aotautograd cache IS the "
                        "carrier; the 25z8 Python audit missed it (C-level "
                        "I/O) and neither existing bypass covers it; clean "
                        "fix = disable aotautograd cache reads/writes in "
                        "pin mode (then shared dirs become deploy-safe)")
    elif kc == REF_SHARED_A:
        v["readout"] = ("BESTCONFIG_CARRIER: KC (*.best_config only) = "
                        "27898158 => .best_config IS the carrier and the "
                        "check_autotune_cache bypass has an uncovered read "
                        "path (captured reference or C-level load); next: "
                        "locate the bypass gap")
    elif kc == REF_FRESH_A and kd == REF_FRESH_A:
        v["readout"] = ("NEITHER_FAMILY_CARRIES: KC==KD==fce271f5 => with "
                        ".py/.kernel_perf/.best_config/aotautograd each "
                        "tested in isolation and ALL fresh, the carrier is "
                        "neither a single named family; it is emergent "
                        "full-dir state or a C-level I/O path the subset "
                        "test cannot isolate => CLOSE carrier hunt with the "
                        "deploy constraint (per-run fresh "
                        "TORCHINDUCTOR_CACHE_DIR, already the deploy path) "
                        "and pivot to the M=50 GEMM mainline")
    else:
        v["readout"] = f"UNEXPECTED: KC={kc} KD={kd}"
    out["verdict"] = v
    res_path.write_text(json.dumps(out, indent=1))
    print("VERDICT:", json.dumps(v, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())