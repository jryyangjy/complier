"""Task 25z3 — pw FREEZE census + extended-table determinism validation.

Root cause (established 25z2 + offline forensics): the canary regime
flips are carried by the pointwise/reduction FREEZE kernels — pw kernels
NOT covered by the golden pin table. On a fresh cache their winner is
timing-sampled by greedy/coordesc and persisted to .best_config; the
offline diff of task25x_P1 vs task25w_cache1 shows identical candidate
sets (keydir multisets equal, SASS 150/150 identical) but DIFFERENT
benchmarked winners (e.g. XBLOCK 512/warps8 vs 1024/warps4; XBLOCK 1 vs
2) — reduction order changes => FP rounding changes => different canary
hash from the SAME protocol (F1=eec48f00, F2/F3=656f1c9a, P1=4e39c86c).
The shared-cache state (27898158) is the frozen .best_config draw served
at codegen time — check_autotune_cache short-circuits the candidate list
to [best] BEFORE the pin hooks fire, so the pin table never sees those
kernels (0 freezes observed, yet different numerics).

Two library fixes land with this probe (autotune_pin.py):
  1. check_autotune_cache bypass in pin/capture mode — the on-disk
     autotune cache can no longer short-circuit/override the table;
  2. pw census instrumentation (pin.forensics): every hit/freeze records
     kernel_name + config + name_in_table (was this kernel ABSENT from
     the table, or merely key-mismatched?).

Children (sequential; parent builds the extended table after FR):
  FR  — fresh cache + eager preamble + golden table: freeze census
  FR2 — fresh cache + preamble + EXTENDED table (golden + FR freezes):
        expect zero freezes => fully table-served
  FR3 — second fresh cache + preamble + SAME extended table:
        FR3 == FR2  <=>  deterministic pinning achieved
  SH  — shared cache + preamble + EXTENDED table + bypass:
        quantifies what the bypass changes vs the 27898158 era

Readout:
  FR2/FR3 freezes == 0 and hash(FR3) == hash(FR2)
      => pw side fully table-served; regime pinned; next step = gate
         validation of the frozen-draw system (B2-style protocol).
  FR2 still freezes with name_in_table non-empty
      => pw keys are state-dependent (path-in-fn.src); fix = key
         normalization + table re-record.
  FR2 freezes with name_in_table empty and key differs from FR
      => freeze keys not stable across fresh dirs; census shows it.

Results -> results/{results_prefix}_{tag}.json + extended table
(results/table_ext). Env: TORCHINDUCTOR_FX_GRAPH_CACHE=0.

WORKLOAD REPLAY (task25z16): the protocol is workload-parameterized
(--batch/--golden/--ext-out/--ref-hash/--results-prefix; defaults
preserve the original B=2 run). B=1 replay: the 25l re-verification
(job 29772, tag t25l3) FAILED on current code — the post-25l library
fixes (check_autotune_cache bypass 57d3fbc + .kernel_perf bypass
1fd9463) force fresh fusion benchmarks in pin mode, and the A4 golden
table (26 pw slots) no longer covers the pw side: pw_lookups 51->4624,
pw_freeze=2 => runtime-frozen pw winners => numeric drift => obsC
gate FAIL + hashes != A4 refs. Same disease the 25z3 protocol cured
for B=2: the golden table predates the freeze census. B=1 remedy =
identical protocol: FR freeze census (fresh cache + A4 golden) ->
extended table (A4 + FR freezes) -> FR2/FR3 two independent fresh runs
(bit-identity <=> deterministic pinning) -> SH shared-cache comparison.
"""
from __future__ import annotations

import argparse, gc, itertools, json, os, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OBS_NAMES = ("A", "B", "C", "D", "E", "F")
BATCH = 2
GOLDEN = ROOT / "results" / "autotune_pin_denoise_t25pB2H1.json"
EXT = ROOT / "results" / "task25z3_table_ext.json"
REF_B2H1 = {"A": "4e39c86cbd815505", "B": "b99dbaed2f303580",
            "C": "9d5fc5c972687cd6", "D": "720c51f953c54514",
            "E": "3a86ed8a95878ed9", "F": "6ca46f4a3a8e0253"}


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


def child(json_out: Path, role: str, table_path: str, batch: int,
          ref_hashes: dict):
    assert os.environ.get("TORCHINDUCTOR_FX_GRAPH_CACHE") == "0"
    import torch
    assert torch.cuda.is_available(), "GPU node required"
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    out = {"role": role, "pid": os.getpid(), "table": table_path,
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
        obs[nm] = build_batch(policy, "cuda", g, B=batch)

    with torch.inference_mode():  # eager preamble: warm clocks (REF protocol)
        for nm in sorted(obs):
            b, n = obs[nm]
            policy.predict_action_chunk(b, noise=n).cpu()
    print(f"[child {role}] preamble done", flush=True)

    plan = CompilePlan.from_dict(_plan_dict(Path(table_path)))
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
        print(f"[child {role}] canary compile+replay ...", flush=True)
        with torch.inference_mode():
            _s, rep, cleanup = execute_plan(policy, obs["A"][0],
                                            obs["A"][1], plan)
            bits = {}
            for nm in sorted(obs):
                b, n = obs[nm]
                o = policy.predict_action_chunk(b, noise=n).cpu()
                bits[nm] = t25c._bit_hash(o)
            cleanup()
        rec["obs_bit_hashes"] = bits
        rec["canary_match_ref"] = bits == ref_hashes if ref_hashes else None
        fs = rep.get("autotune_pin", {}).get("final_stats", {})
        rec["pin_stats"] = {k: fs.get(k) for k in
                            ("lookups", "hits", "misses", "pw_lookups",
                             "pw_hits", "pw_freeze", "rebmk",
                             "pw_reuse", "pw_recompile",
                             "pw_cache_bypass", "kernel_perf_bypass")}
    except Exception as e:
        import traceback; traceback.print_exc()
        rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
    finally:
        ap.AutotunePin.__init__ = orig_init
        gc.collect(); torch.cuda.empty_cache()

    if captured and captured[-1].forensics is not None:
        fx = captured[-1].forensics
        gemm = [f for f in fx if "op" in f and "pw" not in f]
        pw = [f for f in fx if "pw" in f]
        errs = [f for f in fx if "error" in f]
        drift = [f for f in gemm if f.get("winner_drift")]
        freezes = [f for f in pw if f["pw"] == "freeze"]
        hits = [f for f in pw if f["pw"] == "hit"]
        # dedup frozen/hit configs per (key) for compact reporting
        fz = {}
        for f in freezes:
            fz.setdefault(f["key"], f)
        ht = {}
        for f in hits:
            ht.setdefault(f["key"], f)
        rec["census"] = {
            "n_gemm_hits": len(gemm), "n_gemm_drift": len(drift),
            "gemm_drift_detail": drift[:20],
            "n_pw_hit_lookups": len(hits),
            "n_pw_freeze_lookups": len(freezes),
            "pw_freeze_distinct": list(fz.values())[:60],
            "pw_hit_distinct_n": len(ht),
            "pw_hit_cfg_sample": [v["cfg"] for v in list(ht.values())[:5]],
            "n_probe_errors": len(errs),
            "probe_errors": errs[:10],
        }
        print(f"[child {role}] census: gemm_drift={len(drift)} "
              f"pw_hits={len(hits)} pw_freeze={len(freezes)}", flush=True)
    out["canary"] = rec
    json_out.write_text(json.dumps(out, indent=1))
    print(f"[child {role}] done A={(rec.get('obs_bit_hashes') or {}).get('A')}"
          f" err={rec.get('error')}", flush=True)
    return 0


def _fresh_dirs(data: Path, tag: str):
    root = data / "artifacts" / f"task25z3_{tag}_{int(time.time())}"
    for sub in ("triton", "inductor", "xdg"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    return root


def _spawn(tag, role, root, table_path, res_path, out, batch, ref_hashes):
    env = os.environ.copy()
    if root is not None:
        env["TRITON_CACHE_DIR"] = str(root / "triton")
        env["TORCHINDUCTOR_CACHE_DIR"] = str(root / "inductor")
        env["XDG_CACHE_HOME"] = str(root / "xdg")
        cj = root / f"child_{role}.json"
    else:
        cj = (Path("/tmp") / f"task25z3_{role}_{int(time.time())}.json")
    t0 = time.time()
    rc = subprocess.call([sys.executable, __file__, "--child",
                          "--role", role, "--table", str(table_path),
                          "--json-out", str(cj),
                          "--batch", str(batch),
                          "--ref-hash", json.dumps(ref_hashes or {})],
                         env=env)
    dt = time.time() - t0
    rec = {"rc": rc, "seconds": round(dt, 1),
           "cache_root": str(root) if root else "SHARED"}
    if cj.exists():
        rec.update(json.loads(cj.read_text()))
    out["children"][role] = rec
    res_path.write_text(json.dumps(out, indent=1))
    print(f"[parent] child {role}: rc={rc} {dt:.0f}s", flush=True)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="t25z3")
    ap.add_argument("--child", action="store_true")
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--role", default="FR")
    ap.add_argument("--table", default=str(GOLDEN))
    # workload-replay parameters (task25z16); defaults = original B=2 run
    ap.add_argument("--batch", type=int, default=BATCH)
    ap.add_argument("--golden", default=str(GOLDEN))
    ap.add_argument("--ext-out", default=str(EXT))
    ap.add_argument("--ref-hash", default=json.dumps(REF_B2H1))
    ap.add_argument("--results-prefix", default="task25z3_pw_census")
    args = ap.parse_args()
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "benchmarks"))
    if args.child:
        return child(Path(args.json_out), args.role, args.table,
                     args.batch, json.loads(args.ref_hash))

    import torch  # noqa: F401
    assert torch.cuda.is_available(), "GPU node required"
    assert os.environ.get("TORCHINDUCTOR_FX_GRAPH_CACHE") == "0"
    print(f"[parent] hostname={os.uname().nodename}", flush=True)

    golden_path = Path(args.golden)
    ext_path = Path(args.ext_out)
    ref_hashes = json.loads(args.ref_hash)
    data = Path(os.environ.get(
        "FLOWSPEC_DATA", "/cluster/data/users/yjy/FlowSpec"))
    res_path = (ROOT / "results"
                / f"{args.results_prefix}_{args.tag}.json")
    out = {"protocol": {"phase": "task25z3_pw_census",
                        "batch": args.batch,
                        "golden": str(golden_path), "ref": ref_hashes,
                        "ext_out": str(ext_path),
                        "results_prefix": args.results_prefix},
           "children": {}}
    res_path.write_text(json.dumps(out, indent=1))

    # ---- 1) FR: golden table, freeze census -----------------------------
    fr = _fresh_dirs(data, "FR")
    r_fr = _spawn(args.tag, "FR", fr, golden_path, res_path, out,
                  args.batch, ref_hashes)
    fz = ((r_fr.get("canary") or {}).get("census") or {}) \
        .get("pw_freeze_distinct") or []
    print(f"[parent] FR freezes: {len(fz)}", flush=True)

    # ---- 2) build extended table: golden + FR freeze slots --------------
    golden = json.loads(golden_path.read_text())
    ext = json.loads(json.dumps(golden))  # deep copy
    added = {}
    for f in fz:
        added[f["key"]] = {"kernel_name": f["kn"], "config": f["cfg"]}
    ext["pointwise"].update(added)
    ext.setdefault("meta", {})["extended_by"] = \
        f"task25z3 {args.tag}: +{len(added)} freeze slots from FR census"
    ext_path.write_text(json.dumps(ext, indent=1))
    print(f"[parent] extended table: {len(ext['pointwise'])} pw entries "
          f"(+{len(added)})", flush=True)

    # ---- 3) FR2 / FR3: extended table, determinism check ----------------
    fr2 = _fresh_dirs(data, "FR2")
    r_fr2 = _spawn(args.tag, "FR2", fr2, ext_path, res_path, out,
                   args.batch, ref_hashes)
    fr3 = _fresh_dirs(data, "FR3")
    r_fr3 = _spawn(args.tag, "FR3", fr3, ext_path, res_path, out,
                   args.batch, ref_hashes)

    # ---- 4) SH: shared cache + extended table + bypass ------------------
    r_sh = _spawn(args.tag, "SH", None, ext_path, res_path, out,
                  args.batch, ref_hashes)

    def h(r):
        return ((r.get("canary") or {}).get("obs_bit_hashes") or {}).get("A")

    def nfrz(r):
        return ((r.get("canary") or {}).get("census") or {}) \
            .get("n_pw_freeze_lookups")

    out["verdict"] = {
        "hash_FR": h(r_fr), "hash_FR2": h(r_fr2),
        "hash_FR3": h(r_fr3), "hash_SH": h(r_sh),
        "freezes_FR": nfrz(r_fr), "freezes_FR2": nfrz(r_fr2),
        "freezes_FR3": nfrz(r_fr3), "freezes_SH": nfrz(r_sh),
        "ext_table": str(ext_path), "n_ext_added": len(added),
        "fr_freeze_kernels": sorted({f["kn"][:70] for f in fz}),
        "fr_freeze_name_in_table": [f.get("name_in_table") for f in fz][:20],
    }
    v = out["verdict"]
    if v["freezes_FR2"] == 0 and v["freezes_FR3"] == 0 \
            and v["hash_FR2"] == v["hash_FR3"] and v["hash_FR2"]:
        v["readout"] = (f"PINNED_DETERMINISTIC: extended table fully "
                        f"table-serves pw side (0 freezes), two independent "
                        f"fresh runs bit-identical (A={v['hash_FR2'][:16]});"
                        f" freeze of one controlled draw changes numerics "
                        f"vs FR draw {str(v['hash_FR'])[:16]} => gate "
                        f"validation of the frozen system is next")
    elif v["hash_FR2"] == v["hash_FR3"]:
        v["readout"] = (f"STABLE_BUT_INCOMPLETE: FR2==FR3 but freezes "
                        f"remain (FR2={v['freezes_FR2']}, "
                        f"FR3={v['freezes_FR3']}) — residual freeze set "
                        f"differs from FR's; check name_in_table / key "
                        f"stability")
    else:
        v["readout"] = (f"NOT_DETERMINISTIC: hash(FR2)={v['hash_FR2']} != "
                        f"hash(FR3)={v['hash_FR3']} — inspect freeze "
                        f"configs + probe errors before concluding")
    res_path.write_text(json.dumps(out, indent=1))
    print("VERDICT:", json.dumps(out["verdict"], indent=1), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())