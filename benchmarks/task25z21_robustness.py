"""Task 25z21 — ROBUSTNESS grid for the fusion-timing-pin deliverable.

25z20 established the deliverable: ext + 4 frozen fusion timings ->
PIN1==PIN2==CAP==REF_A4 bit-identical, gate PASS (obsC=0.034502),
ZERO benchmarks in the PIN arms (fusion 76/76 table-served, 0 freezes,
kernel_perf_bypass=0, pw 0 freezes, GEMM 400/400) -> the entire
selection is now f(table). BUT all three 25z20 arms were ONE job, ONE
board (GPU-40c915e4), fresh caches, reseed=0 only.

This task stress-tests the claim "structure = f(table), not f(context)":

  Child grid (4 arms, fusion table, gate-checked):
    R0F  reseed=0 fresh    (25z20-PIN1 replication on THIS job's board)
    R1F  reseed=1 fresh    (reseed-independence: zero benchmarks -> no
                            RNG consumption path in selection)
    R0S  reseed=0 SHARED   (cache-independence)
    R1S  reseed=1 SHARED   (both at once)
  Production arm:
    P    task25l_plan_e2e.py --table <fusion> (25l protocol: phase_S
         first, NO reseed, shared cache, no forensics patch — the exact
         CompilePlan.autotune_pin production path).

Per-arm robustness criteria:
  rc==0, no error, full 6-obs bit match vs REF_A4, gate PASS,
  fusion_freeze==0 (no 5th key c6rnyfxf-style miss), pw_freeze==0,
  GEMM misses==0, live fusion table still exactly 4 keys.

Verdict:
  ROBUST_DELIVERABLE  iff all 4 children robust AND production
                      PLAN_AXIS_E2E ok (phase_S_ok + E2E_ok).
  Any child freezing a NEW fusion key or drifting -> NOT_ROBUST with
  the offending key/ms reported (live fusion_timings are dumped) ->
  next step = extend the table with that key and re-verify.

Results -> results/task25z21_robustness_{tag}.json
        + results/task25l_plan_e2e_{tag}p.json (production arm).
Env: TORCHINDUCTOR_FX_GRAPH_CACHE=0.
"""
from __future__ import annotations

import argparse, gc, itertools, json, os, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OBS_NAMES = ("A", "B", "C", "D", "E", "F")
FUSION_TABLE = "results/autotune_pin_denoise_t25z20_fusion.json"
ENVELOPE_SRC = ROOT / "results" / "task25c_pin_probe_t25c.json"
REF_A4 = {"A": "2da344061a2ff1b1", "B": "32bb98352f9dfe4a",
          "C": "e1df933d3c941244", "D": "ce74fc9813e08b8f",
          "E": "ed5e8b0b283026a4", "F": "e17efca27f583c1c"}
FR23 = {"A": "02ca280b52f1242f", "B": "3fc442d3d6bdd5f9",
        "C": "6a6f23c3c0226537", "D": "06277d00decbe8d6",
        "E": "fbcfca52e88ad306", "F": "f15b7ff66635b333"}
D89 = {"A": "89f96c08f05d7536", "B": "5557a64d82565c99",
       "C": "ffde967da56f6da8", "D": "d832a5aba049ebcc",
       "E": "c8709b6246dfb846", "F": "917d7c99c9bde3f8"}
# (role, reseed, cache): fresh per-child dirs for F arms, SHARED for S.
ARMS = [("R0F", 0, "fresh"), ("R1F", 1, "fresh"),
        ("R0S", 0, "shared"), ("R1S", 1, "shared")]
N_FUSION_KEYS = 4  # the 25z20 deliverable table's fusion_timings size


def _plan_dict(table: str) -> dict:
    return {"graph_passes": ["per_request_licm", "fuse_shared_input_linears"],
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
            "autotune_pin": table}


def _run(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True,
                              timeout=30).stdout.strip()
    except Exception as e:
        return f"ERR {e}"


def child(json_out: Path, role: str, reseed: int, table: str):
    assert os.environ.get("TORCHINDUCTOR_FX_GRAPH_CACHE") == "0"
    import torch
    assert torch.cuda.is_available(), "GPU node required"
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    out = {"role": role, "pid": os.getpid(), "reseed": reseed,
           "table": table, "cache_root": os.environ.get(
               "TORCHINDUCTOR_CACHE_DIR", "SHARED"),
           "board": (_run(["nvidia-smi", "-L"]).splitlines() or ["?"])[0]}
    print(f"[child {role}] reseed={reseed} {out['board']}", flush=True)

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
        obs[nm] = build_batch(policy, "cuda", g, B=1)
    ref = {}
    with torch.inference_mode():  # eager preamble: ref + clock warm (REF)
        for nm in sorted(obs):
            b, n = obs[nm]
            ref[nm] = policy.predict_action_chunk(b, noise=n).cpu().clone()
    print(f"[child {role}] preamble done", flush=True)

    if reseed:
        torch.manual_seed(0); torch.cuda.manual_seed_all(0)

    plan = CompilePlan.from_dict(_plan_dict(table))
    assert not plan.validate()
    import torch._functorch.aot_autograd as aot_mod
    aot_mod.AOT_COUNTER = itertools.count(0)

    import ai_compiler.autotune_pin as ap
    orig_init = ap.AutotunePin.__init__
    captured = []

    def _patched(self, *a, **k):
        orig_init(self, *a, **k)
        self.forensics = []
        captured.append(self)

    ap.AutotunePin.__init__ = _patched
    rec = {}
    envelope = (json.loads(ENVELOPE_SRC.read_text())
                ["phases"]["A0_base"]["obs_max_abs"])
    try:
        with torch.inference_mode():
            _s, rep, cleanup = execute_plan(policy, obs["A"][0],
                                            obs["A"][1], plan)
            bits, om, finite = {}, {}, True
            for nm in sorted(obs):
                b, n = obs[nm]
                o = policy.predict_action_chunk(b, noise=n).cpu()
                bits[nm] = t25c._bit_hash(o)
                finite = finite and bool(torch.isfinite(o).all())
                om[nm] = round((o - ref[nm]).abs().max().item(), 6)
            cleanup()
        rec["obs_bit_hashes"] = bits
        rec["obs_max_abs"] = om
        rec["finite"] = finite
        rec["gate_pass"], rec["gate_reason"] = t25c.gate_check(rec, envelope)
        rec["match"] = {name: bits == refs
                        for name, refs in (("REF_A4", REF_A4),
                                           ("FR23", FR23), ("D89", D89))}
        fs = rep.get("autotune_pin", {}).get("final_stats", {})
        rec["pin_stats"] = {k: fs.get(k) for k in
                            ("lookups", "hits", "misses", "pw_lookups",
                             "pw_hits", "pw_freeze", "pw_reuse",
                             "pw_recompile", "kernel_perf_bypass",
                             "fusion_lookups", "fusion_hits",
                             "fusion_freeze")}
    except Exception as e:
        import traceback; traceback.print_exc()
        rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
        try:
            cleanup()
        except Exception:
            pass
    finally:
        ap.AutotunePin.__init__ = orig_init
        gc.collect(); torch.cuda.empty_cache()

    if captured:
        p = captured[-1]
        # live fusion table (served keys + any newly frozen ones) — the
        # 5th-key detector: len>4 or fusion_freeze>0 => table incomplete.
        rec["fusion_timings"] = {
            k: v for k, v in (p.table.get("fusion_timings") or {}).items()}
        rec["fusion_stats_live"] = {
            k: v for k, v in p.stats.items() if k.startswith("fusion")}
        if p.forensics is not None:
            pw = [f for f in p.forensics if "pw" in f]
            ht = {}
            for f in pw:
                if f["pw"] == "hit":
                    ht.setdefault(f["key"], f)
            rec["census"] = {
                "n_pw_freeze": sum(1 for f in pw if f["pw"] == "freeze"),
                "pw_hit_distinct_n": len(ht)}
    out["canary"] = rec
    json_out.write_text(json.dumps(out, indent=1))
    ft = rec.get("fusion_timings") or {}
    print(f"[child {role}] A={(rec.get('obs_bit_hashes') or {}).get('A')} "
          f"gate={rec.get('gate_pass')} fusion_keys={len(ft)} "
          f"fusion_stats={rec.get('fusion_stats_live')} "
          f"err={rec.get('error')}", flush=True)
    return 0


def _fresh_dirs(data: Path, tag: str, role: str):
    root = data / "artifacts" / f"task25z21_{tag}_{role}_{int(time.time())}"
    for sub in ("triton", "inductor", "xdg"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    return root


def _spawn(tag, role, reseed, cache_mode, res_path, out):
    env = os.environ.copy()
    cache_root = None
    if cache_mode == "fresh":
        cache_root = _fresh_dirs(Path(os.environ.get(
            "FLOWSPEC_DATA", "/cluster/data/users/yjy/FlowSpec")),
            tag, role)
        env["TRITON_CACHE_DIR"] = str(cache_root / "triton")
        env["TORCHINDUCTOR_CACHE_DIR"] = str(cache_root / "inductor")
        env["XDG_CACHE_HOME"] = str(cache_root / "xdg")
    cj = (cache_root / f"child_{role}.json") if cache_root is not None \
        else Path("/tmp") / f"task25z21_{role}_{int(time.time())}.json"
    t0 = time.time()
    rc = subprocess.call([sys.executable, __file__, "--child",
                          "--role", role, "--reseed", str(reseed),
                          "--table", FUSION_TABLE, "--json-out", str(cj)],
                         env=env)
    dt = time.time() - t0
    rec = {"rc": rc, "seconds": round(dt, 1), "role": role,
           "cache": cache_mode}
    if cj.exists():
        rec.update(json.loads(cj.read_text()))
    out["arms"][role] = rec
    res_path.write_text(json.dumps(out, indent=1))
    print(f"[parent] arm {role}: rc={rc} {dt:.0f}s", flush=True)
    return rec


def _draw(bits):
    ha = (bits or {}).get("A")
    for name, refs in (("REF_A4", REF_A4), ("FR23", FR23), ("D89", D89)):
        if ha == refs["A"]:
            return name
    return f"UNKNOWN({str(ha)[:8]})"


def _arm_ok(r):
    can = r.get("canary") or {}
    fs = can.get("fusion_stats_live") or {}
    ps = can.get("pin_stats") or {}
    return (r.get("rc") == 0 and not can.get("error")
            and can.get("finite") is True
            and (can.get("match") or {}).get("REF_A4") is True
            and can.get("gate_pass") is True
            and fs.get("fusion_freeze") == 0
            and len(can.get("fusion_timings") or {}) == N_FUSION_KEYS
            and ps.get("pw_freeze") == 0
            and ps.get("misses") == 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="t25z21")
    ap.add_argument("--child", action="store_true")
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--role", default="R0F")
    ap.add_argument("--reseed", type=int, default=0)
    ap.add_argument("--table", default=FUSION_TABLE)
    ap.add_argument("--skip-production", action="store_true")
    args = ap.parse_args()
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "benchmarks"))
    if args.child:
        return child(Path(args.json_out), args.role, args.reseed,
                     args.table)

    import torch  # noqa: F401
    assert torch.cuda.is_available(), "GPU node required"
    assert os.environ.get("TORCHINDUCTOR_FX_GRAPH_CACHE") == "0"
    print(f"[parent] hostname={os.uname().nodename} "
          f"board={_run(['nvidia-smi', '-L'])[:120]}", flush=True)

    data = Path(os.environ.get(
        "FLOWSPEC_DATA", "/cluster/data/users/yjy/FlowSpec"))
    res_path = ROOT / "results" / f"task25z21_robustness_{args.tag}.json"
    out = {"protocol": {"phase": "task25z21_robustness",
                        "table": FUSION_TABLE,
                        "arms": [a[0] for a in ARMS],
                        "n_fusion_keys_expected": N_FUSION_KEYS,
                        "refs": {"REF_A4": REF_A4, "FR23": FR23,
                                 "D89": D89}},
           "arms": {}}
    res_path.write_text(json.dumps(out, indent=1))

    # ---- child grid ----------------------------------------------------
    for role, reseed, cache_mode in ARMS:
        _spawn(args.tag, role, reseed, cache_mode, res_path, out)

    v = out["verdict"] = {"arms": {}, "boards": {}, "production": None}
    for role, _rs, _cm in ARMS:
        r = out["arms"][role]
        can = r.get("canary") or {}
        v["arms"][role] = {
            "ok": _arm_ok(r), "draw": _draw(can.get("obs_bit_hashes")),
            "gate": can.get("gate_pass"),
            "obsC": (can.get("obs_max_abs") or {}).get("C"),
            "reseed": r.get("reseed"), "cache": r.get("cache"),
            "board": can.get("board"), "seconds": r.get("seconds"),
            "fusion_stats": can.get("fusion_stats_live"),
            "pin_stats": can.get("pin_stats"),
            "fusion_keys": sorted((can.get("fusion_timings") or {}).keys()),
            "error": can.get("error")}
        v["boards"][role] = can.get("board")
    v["child_grid_robust"] = all(v["arms"][a[0]]["ok"] for a in ARMS)
    v["n_boards"] = len({v["boards"][a[0]] for a in ARMS})

    # ---- production arm: task25l_plan_e2e.py (25l protocol) ------------
    prod_tag = args.tag + "p"
    prod_path = ROOT / "results" / f"task25l_plan_e2e_{prod_tag}.json"
    if not args.skip_production:
        print(f"[parent] production arm: task25l --tag {prod_tag} "
              f"--table {FUSION_TABLE}", flush=True)
        rc = subprocess.call([
            sys.executable,
            str(ROOT / "benchmarks" / "task25l_plan_e2e.py"),
            "--tag", prod_tag, "--table", FUSION_TABLE])
        v["production"] = {"rc": rc, "results_file": str(prod_path.name)}
        if prod_path.exists():
            prod = json.loads(prod_path.read_text())
            pv = prod.get("verdict") or {}
            pe = prod.get("phase_E") or {}
            v["production"].update({
                "phase_S_ok": pv.get("phase_S_ok"),
                "E2E_ok": pv.get("E2E_ok"),
                "PLAN_AXIS_E2E": pv.get("PLAN_AXIS_E2E"),
                "hashes_match_ref": pe.get("hashes_match_ref"),
                "gate_pass": pe.get("gate_pass"),
                "zero_misses": pe.get("zero_misses"),
                "obsC": (pe.get("obs_max_abs") or {}).get("C"),
                "error": pe.get("error")})
    res_path.write_text(json.dumps(out, indent=1))

    prod_ok = bool((v["production"] or {}).get("PLAN_AXIS_E2E"))
    if v["child_grid_robust"] and prod_ok:
        v["verdict"] = ("ROBUST_DELIVERABLE: fusion-pinned system "
                        "reproduces REF_A4 + gate PASS + 0 freezes across "
                        "reseed x cache x this job's board AND via the "
                        "production CompilePlan path. Fusion table = "
                        f"{FUSION_TABLE} is deployment-ready.")
    elif v["child_grid_robust"]:
        bad = [a[0] for a in ARMS if not v["arms"][a[0]]["ok"]]
        v["verdict"] = (f"GRID_ROBUST_PRODUCTION_FAIL: child grid ok but "
                        f"production arm not (failed children: {bad}) — "
                        f"inspect results/{prod_path.name}")
    elif prod_ok:
        bad = [a[0] for a in ARMS if not v["arms"][a[0]]["ok"]]
        v["verdict"] = (f"PRODUCTION_ROBUST_GRID_FAIL: production ok but "
                        f"children failed {bad} — inspect fusion_stats/"
                        f"fusion_keys (new-key miss?)")
    else:
        bad = [a[0] for a in ARMS if not v["arms"][a[0]]["ok"]]
        v["verdict"] = (f"NOT_ROBUST: failed arms {bad} (+production fail)"
                        f" — inspect fusion_keys vs the {N_FUSION_KEYS}-key "
                        f"table; a new key => extend table + re-verify.")
    res_path.write_text(json.dumps(out, indent=1))
    print("VERDICT:", json.dumps(v, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())