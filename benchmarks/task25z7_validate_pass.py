"""Task 25z7 — validate the gate-passing frozen system (25z6 D1 draw).

25z6 verdict: FIRST draw D1 passes the never-relaxed gate —
maxA=0.021984 < 0.03 (previous frozen system: 0.030842, bad-cluster
band). All six obs pass parity. The passing draw's 15 freeze slots
are frozen into results/task25z6_table_pass.json (golden 55 -> 70 pw
entries). D1 ran with the GOLDEN table, so its 15 slots were
benchmarked in-memory (first-query-wins); loading the pass table
makes them table-served — numerics must be bit-identical IF the pin
replay path is truly deterministic.

Validation (two INDEPENDENT fresh runs, separate processes + separate
cache dirs, each: fresh + preamble + pass table + pin):
  V1, V2 must satisfy ALL of:
  1. DETERMINISM: V1 hashes == V2 hashes (all 6 obs bit-identical)
  2. REPRODUCTION: hashes == D1's recorded hashes (the pass draw is
     reproducible from the table, i.e. the in-memory freeze replay
     == table replay)
  3. GATE: both runs' max_abs pass the gate (A < 0.03 absolute,
     others < max(0.03, base_env_25z4[obs]+0.005))
  4. ZERO_FREEZE: pw_freeze == 0 in both runs (table fully covers;
     no timing-sampled draws remain in the system)
Verdicts:
  PASS_DETERMINISTIC => deterministic + gate-passing system; unblocks
      pin_pipeline B=2 validation and CompilePlan search-space folding.
  hashes differ but gate passes => replay nondeterminism persists
      (pin replay path itself has a timing/structure leak).
  gate fails on replay => D1's in-memory draw != table replay
      (freeze-slot merge changed something beyond the configs).

Results -> results/task25z7_validate_{tag}.json. Env:
TORCHINDUCTOR_FX_GRAPH_CACHE=0.
"""
from __future__ import annotations

import argparse, gc, itertools, json, os, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OBS_NAMES = ("A", "B", "C", "D", "E", "F")
BATCH = 2
PASS_TABLE = ROOT / "results" / "task25z6_table_pass.json"
GATE_A = 0.03
BASE_ENV_25Z4 = {"A": 0.030301, "B": 0.033575, "C": 0.019395,
                 "D": 0.020428, "E": 0.025386, "F": 0.025074}
# D1 recorded hashes (task25z6_draw_search_t25z6.json, child D1)
D1_HASHES = {"A": "e9a206123d692ab8", "B": "e28cec90477893da",
             "C": "546206510aabfd7e", "D": "b6a6be2a270726b2",
             "E": "4dda0d07dfaf3a2a", "F": "c016b2d6567fc724"}


def _run(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True,
                              timeout=30).stdout.strip()
    except Exception as e:
        return f"ERR {e}"


def _plan_dict(table_path: Path):
    return {"graph_passes": ["per_request_licm",
                             "fuse_shared_input_linears"],
            "prefill": {"compile": True, "mode": "reduce-overhead",
                        "scope": "prefill", "vision": "cg_consolidated",
                        "kv_clone": False},
            "denoise": {"compile": True, "mode": "max-autotune",
                        "cudagraph": True, "granularity": 1,
                        "cudagraph_scope": "per-unit"},
            "cache": "static_cache", "kernel_tier": "default",
            "source": "rules", "mark_step_begin": True,
            "fp32_precision": "high",
            "vision_batch_cameras": True,
            "attention_qk_dtype": "bf16",
            "autotune_pin": str(Path(table_path).resolve().relative_to(ROOT))}


def child(json_out: Path, role: str, table: Path):
    assert os.environ.get("TORCHINDUCTOR_FX_GRAPH_CACHE") == "0"
    import torch
    assert torch.cuda.is_available(), "GPU node required"
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    out = {"role": role, "pid": os.getpid(),
           "board": (_run(["nvidia-smi", "-L"]).splitlines() or ["?"])[0]}
    print(f"[child {role}] {out['board']}", flush=True)

    from p2_multilevel import load_policy
    from run_smolvla import build_batch
    from ai_compiler.compiler import execute_plan
    from ai_compiler.plan import CompilePlan
    import task25c_pin_probe as t25c
    t25c.torch = torch

    policy = load_policy()
    obs = {}
    for nm in OBS_NAMES:
        g = torch.Generator().manual_seed(t25c.OBS_SEEDS[nm])
        obs[nm] = build_batch(policy, "cuda", g, B=BATCH)

    eager_ref = {}
    with torch.inference_mode():
        for nm in sorted(obs):
            b, n = obs[nm]
            eager_ref[nm] = policy.predict_action_chunk(
                b, noise=n).cpu().clone()
    print(f"[child {role}] preamble+eager-ref done", flush=True)

    plan = CompilePlan.from_dict(_plan_dict(table))
    assert not plan.validate()
    import torch._functorch.aot_autograd as aot_mod
    aot_mod.AOT_COUNTER = itertools.count(0)
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)

    import ai_compiler.autotune_pin as ap
    orig_init = ap.AutotunePin.__init__
    captured = []

    def _patched(self, *a, **k):
        orig_init(self, *a, **k)
        self.forensics = []
        captured.append(self)

    ap.AutotunePin.__init__ = _patched
    rec = {}
    try:
        with torch.inference_mode():
            _s, rep, cleanup = execute_plan(policy, obs["A"][0],
                                            obs["A"][1], plan)
            bits, ma = {}, {}
            for nm in sorted(obs):
                b, n = obs[nm]
                o = policy.predict_action_chunk(b, noise=n).cpu()
                bits[nm] = t25c._bit_hash(o)
                ma[nm] = round(float((o - eager_ref[nm]).abs().max()), 6)
            cleanup()
        rec["obs_bit_hashes"] = bits
        rec["max_abs"] = ma
        fs = rep.get("autotune_pin", {}).get("final_stats", {})
        rec["pin_stats"] = {k: fs.get(k) for k in
                            ("lookups", "hits", "pw_lookups", "pw_hits",
                             "pw_freeze", "pw_reuse", "pw_recompile",
                             "pw_cache_bypass", "kernel_perf_bypass")}
    except Exception as e:
        import traceback; traceback.print_exc()
        rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
    finally:
        ap.AutotunePin.__init__ = orig_init
        if captured and captured[-1].forensics is not None:
            fz = {}
            for f in captured[-1].forensics:
                if f.get("pw") == "freeze":
                    fz.setdefault(f["key"], f)
            rec["freeze_slots"] = {k: {"kernel_name": v["kn"],
                                       "config": v["cfg"]}
                                   for k, v in fz.items()}
        gc.collect(); torch.cuda.empty_cache()
    out["canary"] = rec
    json_out.write_text(json.dumps(out, indent=1))
    print(f"[child {role}] done A={(rec.get('obs_bit_hashes') or {}).get('A')}"
          f" maxA={rec.get('max_abs', {}).get('A')}"
          f" err={rec.get('error')}", flush=True)
    return 0


def _gate(ma: dict) -> dict:
    per = {}
    ok = True
    for nm in OBS_NAMES:
        lim = GATE_A if nm == "A" else \
            max(GATE_A, BASE_ENV_25Z4[nm] + 0.005)
        p = bool(ma[nm] < lim)
        per[nm] = {"err": ma[nm], "limit": round(lim, 6), "pass": p}
        ok = ok and p
    return {"pass": bool(ok), "per_obs": per}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="t25z7")
    ap.add_argument("--child", action="store_true")
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--role", default="V1")
    ap.add_argument("--table", default=str(PASS_TABLE))
    args = ap.parse_args()
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "benchmarks"))
    if args.child:
        return child(Path(args.json_out), args.role, Path(args.table))

    import torch  # noqa: F401
    assert torch.cuda.is_available(), "GPU node required"
    assert os.environ.get("TORCHINDUCTOR_FX_GRAPH_CACHE") == "0"
    print(f"[parent] hostname={os.uname().nodename}", flush=True)

    data = Path(os.environ.get(
        "FLOWSPEC_DATA", "/cluster/data/users/yjy/FlowSpec"))
    res_path = ROOT / "results" / f"task25z7_validate_{args.tag}.json"
    out = {"protocol": {"phase": "task25z7_validate", "batch": BATCH,
                        "table": str(PASS_TABLE),
                        "d1_hashes": D1_HASHES,
                        "base_env_25z4": BASE_ENV_25Z4},
           "children": {}}
    res_path.write_text(json.dumps(out, indent=1))

    table = Path(args.table)
    for role in ("V1", "V2"):
        root = data / "artifacts" / f"task25z7_{role}_{int(time.time())}"
        for sub in ("triton", "inductor", "xdg"):
            (root / sub).mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env["TRITON_CACHE_DIR"] = str(root / "triton")
        env["TORCHINDUCTOR_CACHE_DIR"] = str(root / "inductor")
        env["XDG_CACHE_HOME"] = str(root / "xdg")
        cj = root / f"child_{role}.json"
        t0 = time.time()
        rc = subprocess.call([sys.executable, __file__, "--child",
                              "--role", role, "--table", str(table),
                              "--json-out", str(cj)], env=env)
        dt = time.time() - t0
        rec = {"rc": rc, "seconds": round(dt, 1), "cache_root": str(root)}
        if cj.exists():
            rec.update(json.loads(cj.read_text()))
        out["children"][role] = rec
        can = rec.get("canary") or {}
        ma = can.get("max_abs") or {}
        g = _gate(ma) if ma and not can.get("error") else None
        rec["gate"] = g
        res_path.write_text(json.dumps(out, indent=1))
        print(f"[parent] {role}: rc={rc} {dt:.0f}s "
              f"A={(can.get('obs_bit_hashes') or {}).get('A')} "
              f"maxA={ma.get('A')} pass={(g or {}).get('pass')} "
              f"freeze={len(can.get('freeze_slots') or {})}", flush=True)

    v1 = (out["children"].get("V1") or {}).get("canary") or {}
    v2 = (out["children"].get("V2") or {}).get("canary") or {}
    h1, h2 = v1.get("obs_bit_hashes") or {}, v2.get("obs_bit_hashes") or {}
    g1 = out["children"].get("V1", {}).get("gate") or {}
    g2 = out["children"].get("V2", {}).get("gate") or {}
    f1 = len(v1.get("freeze_slots") or {})
    f2 = len(v2.get("freeze_slots") or {})
    det = bool(h1) and h1 == h2
    repro = bool(h1) and h1 == D1_HASHES
    gate_ok = bool(g1.get("pass")) and bool(g2.get("pass"))
    zero_fr = (f1 == 0 and f2 == 0)
    v = {"determinism_V1_eq_V2": det,
         "reproduction_eq_D1": repro,
         "gate_pass_V1": bool(g1.get("pass")),
         "gate_pass_V2": bool(g2.get("pass")),
         "zero_freeze": zero_fr,
         "hashes_V1": h1, "hashes_V2": h2,
         "max_abs_V1": v1.get("max_abs"), "max_abs_V2": v2.get("max_abs"),
         "n_freeze": {"V1": f1, "V2": f2}}
    rc1 = (out["children"].get("V1") or {}).get("rc")
    rc2 = (out["children"].get("V2") or {}).get("rc")
    if rc1 != 0 or rc2 != 0 or not h1 or not h2:
        v["readout"] = (f"HARNESS_ERROR: child rc V1={rc1} V2={rc2} — "
                        "see per-child records; verdict fields below are "
                        "meaningless until children run")
    elif det and repro and gate_ok and zero_fr:
        v["readout"] = ("PASS_DETERMINISTIC: two independent fresh runs "
                        "bit-identical (== D1 pass draw) AND gate-passing "
                        "(A<0.03) with zero freeze draws — the system is "
                        "fully frozen and gate-valid; unblocks pin_pipeline "
                        "B=2 validation + CompilePlan folding")
    elif det and gate_ok and not repro:
        v["readout"] = ("DETERMINISTIC_BUT_NOT_D1: V1==V2 (replay "
                        "deterministic) but hashes != D1 — the table "
                        "replay differs from D1's in-memory draw "
                        "(freeze-merge altered something beyond configs)")
    elif det and not gate_ok:
        v["readout"] = ("DETERMINISTIC_GATE_FAIL: replay is deterministic "
                        "but fails the gate — D1's passing draw does not "
                        "transfer through the table")
    elif not det:
        v["readout"] = ("REPLAY_NONDETERMINISTIC: V1 != V2 — the pin "
                        "replay path itself leaks (timing/structure), "
                        "even with a fully-covering table")
    else:
        v["readout"] = "UNEXPECTED combination — inspect per-child records"
    out["verdict"] = v
    res_path.write_text(json.dumps(out, indent=1))
    print("VERDICT:", json.dumps(v, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())