"""Task 25z20 — FUSION-TIMING PIN: make the fusion STRUCTURE deterministic.

25z19 located the residual nondeterminism at the call level: the
multi-template epilogue-fusion benchmark (TritonScheduling.
benchmark_codegened_module, 71-78 calls/run on just 5 distinct kernel
sources — the M=50 denoise GEMM epilogue fusions) is driven by LIVE GPU
timings. The 25z8 .kernel_perf bypass forces a fresh benchmark of the
same kernel source every compile; the ms drifts run-to-run (identical
source key measured 0.0016-0.0027 ms across children, one 0.0 failure;
per-key spread up to 2x within a run). The near-tie fuse-iff-
ms_fused<ms_unfused decisions flip -> the fusion STRUCTURE (which epilogue
ops fuse into the GEMM templates, hence the pw key-set) flips -> bit-level
canary drift. The bcm CALL COUNT tracked the draw (78<->REF_A4,
72<->D89, 71<->FR23) — a structural fingerprint. No per-kernel pin table
can catch this: the table pins winners per kernel, NOT the fusion
key-set itself.

Fix (autotune_pin.py, this task): pin the benchmark TIMING per
generated-kernel source-content hash (the .kernel_perf cache key,
cache-root-stable). Hit -> serve the recorded ms, skip the benchmark (the
decision input becomes a deterministic function of the table, exactly like
a warm .kernel_perf cache hit). Miss -> fresh benchmark frozen into the
in-memory table. benchmark_fused_nodes funnels through
benchmark_codegened_module, so one hook covers both sides.

Experiment (reseed=0 throughout — the 25z19 protocol that reproducibly
drew the gate-passing REF_A4 within its job):
  CAP   ext table (empty fusion_timings) -> fusion keys FREEZE (recorded
        in-memory). Dump the frozen {source-hash: ms} map + the draw +
        gate. (The hook is transparent on misses: CAP == a plain
        ext-table run, so D_cap is whatever this protocol draws.)
  PIN1  ext + CAP's frozen fusion_timings -> fusion SERVED (0 freezes
        expected). Draw + gate + fusion stats.
  PIN2  same fusion table, SECOND fresh cache -> determinism check.

Verdict:
  fusion_pin_deterministic = (D_pin1 == D_pin2) and PIN1/PIN2 fusion_freeze==0
  deliverable = fusion table iff deterministic AND gate(PIN1)
  (D_cap vs D_pin1 reported: per-key freeze serves one ms per key vs CAP's
   noisy varying ms, so the served draw may differ from CAP's — it is a
   deterministic synthetic draw, gate-checked on its own merits. If it
   fails, the 5-key timing space is the draw-search dimension next.)

Results -> results/task25z20_fusion_pin_{tag}.json
        + results/autotune_pin_denoise_t25z20_fusion.json (the table).
Env: TORCHINDUCTOR_FX_GRAPH_CACHE=0.
"""
from __future__ import annotations

import argparse, gc, itertools, json, os, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OBS_NAMES = ("A", "B", "C", "D", "E", "F")
EXT_TABLE = "results/autotune_pin_denoise_t25z16_ext.json"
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
        fs = (rep.get("autotune_pin", {}).get("final_stats", {})
              if rec else {})
        rec["pin_stats"] = {k: fs.get(k) for k in
                            ("lookups", "hits", "misses", "pw_lookups",
                             "pw_hits", "pw_freeze", "pw_reuse",
                             "pw_recompile", "kernel_perf_bypass",
                             "fusion_lookups", "fusion_hits",
                             "fusion_freeze")}
        # the frozen/served fusion-timing table (the deliverable artifact)
        rec["fusion_timings"] = {
            k: v for k, v in (p.table.get("fusion_timings") or {}).items()}
        rec["fusion_stats_live"] = {
            k: v for k, v in p.stats.items() if k.startswith("fusion")}
        # pw census (structure fingerprint)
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
          f"gate={rec.get('gate_pass')} fusion_timings={len(ft)} "
          f"fusion_stats={rec.get('fusion_stats_live')} "
          f"err={rec.get('error')}", flush=True)
    return 0


def _fresh_dirs(data: Path, tag: str, role: str):
    root = data / "artifacts" / f"task25z20_{tag}_{role}_{int(time.time())}"
    for sub in ("triton", "inductor", "xdg"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    return root


def _spawn(tag, role, reseed, cache_root, table, res_path, out):
    env = os.environ.copy()
    if cache_root is not None:
        env["TRITON_CACHE_DIR"] = str(cache_root / "triton")
        env["TORCHINDUCTOR_CACHE_DIR"] = str(cache_root / "inductor")
        env["XDG_CACHE_HOME"] = str(cache_root / "xdg")
    cj = (cache_root / f"child_{role}.json") if cache_root is not None \
        else Path("/tmp") / f"task25z20_{role}_{int(time.time())}.json"
    t0 = time.time()
    rc = subprocess.call([sys.executable, __file__, "--child",
                          "--role", role, "--reseed", str(reseed),
                          "--table", table, "--json-out", str(cj)], env=env)
    dt = time.time() - t0
    rec = {"rc": rc, "seconds": round(dt, 1), "role": role}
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="t25z20")
    ap.add_argument("--child", action="store_true")
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--role", default="CAP")
    ap.add_argument("--reseed", type=int, default=0)
    ap.add_argument("--table", default=EXT_TABLE)
    args = ap.parse_args()
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "benchmarks"))
    if args.child:
        return child(Path(args.json_out), args.role, args.reseed,
                     args.table)

    import torch  # noqa: F401
    assert torch.cuda.is_available(), "GPU node required"
    assert os.environ.get("TORCHINDUCTOR_FX_GRAPH_CACHE") == "0"
    print(f"[parent] hostname={os.uname().nodename}", flush=True)

    data = Path(os.environ.get(
        "FLOWSPEC_DATA", "/cluster/data/users/yjy/FlowSpec"))
    res_path = ROOT / "results" / f"task25z20_fusion_pin_{args.tag}.json"
    fusion_table_path = ROOT / FUSION_TABLE
    out = {"protocol": {"phase": "task25z20_fusion_pin",
                        "ext_table": EXT_TABLE,
                        "fusion_table": FUSION_TABLE,
                        "refs": {"REF_A4": REF_A4, "FR23": FR23,
                                 "D89": D89}},
           "arms": {}}
    res_path.write_text(json.dumps(out, indent=1))

    # ---- 1) CAP: freeze fusion timings (ext table, empty fusion section)
    cap_root = _fresh_dirs(data, args.tag, "CAP")
    r_cap = _spawn(args.tag, "CAP", 0, cap_root, EXT_TABLE, res_path, out)
    cap_can = r_cap.get("canary") or {}
    frozen = cap_can.get("fusion_timings") or {}
    d_cap = _draw(cap_can.get("obs_bit_hashes"))
    print(f"[parent] CAP draw={d_cap} frozen_fusion_keys={len(frozen)} "
          f"fusion_stats={cap_can.get('fusion_stats_live')}", flush=True)

    # ---- 2) build the fusion table = ext + CAP's frozen fusion_timings --
    ext = json.loads((ROOT / EXT_TABLE).read_text())
    fus = json.loads(json.dumps(ext))  # deep copy
    fus["fusion_timings"] = frozen
    fus.setdefault("meta", {})["fusion_timings_by"] = \
        f"task25z20 {args.tag}: {len(frozen)} fusion-benchmark timings " \
        f"frozen from CAP (draw={d_cap})"
    fusion_table_path.write_text(json.dumps(fus, indent=1))
    print(f"[parent] fusion table written: {len(fus.get('pointwise', {}))} "
          f"pw + {len(fus.get('fusion_timings', {}))} fusion -> "
          f"{FUSION_TABLE}", flush=True)

    # ---- 3) PIN1 / PIN2: serve the frozen fusion timings ---------------
    pin1_root = _fresh_dirs(data, args.tag, "PIN1")
    r_pin1 = _spawn(args.tag, "PIN1", 0, pin1_root, FUSION_TABLE,
                    res_path, out)
    pin2_root = _fresh_dirs(data, args.tag, "PIN2")
    r_pin2 = _spawn(args.tag, "PIN2", 0, pin2_root, FUSION_TABLE,
                    res_path, out)

    def can(r):
        return r.get("canary") or {}

    def hA(r):
        return (can(r).get("obs_bit_hashes") or {}).get("A")

    def gp(r):
        return can(r).get("gate_pass")

    def obsC(r):
        return (can(r).get("obs_max_abs") or {}).get("C")

    def ffrz(r):
        return (can(r).get("fusion_stats_live") or {}).get("fusion_freeze")

    d_pin1 = _draw(can(r_pin1).get("obs_bit_hashes"))
    d_pin2 = _draw(can(r_pin2).get("obs_bit_hashes"))
    v = out["verdict"] = {
        "draw_CAP": d_cap, "draw_PIN1": d_pin1, "draw_PIN2": d_pin2,
        "gate_CAP": gp(r_cap), "gate_PIN1": gp(r_pin1),
        "gate_PIN2": gp(r_pin2),
        "obsC": {"CAP": obsC(r_cap), "PIN1": obsC(r_pin1),
                 "PIN2": obsC(r_pin2)},
        "fusion_freeze": {"CAP": ffrz(r_cap), "PIN1": ffrz(r_pin1),
                          "PIN2": ffrz(r_pin2)},
        "fusion_stats": {"PIN1": can(r_pin1).get("fusion_stats_live"),
                         "PIN2": can(r_pin2).get("fusion_stats_live")},
        "n_frozen_fusion_keys": len(frozen),
    }
    v["fusion_pin_deterministic"] = bool(
        d_pin1 == d_pin2 and d_pin1 is not None
        and not d_pin1.startswith("UNKNOWN")
        and ffrz(r_pin1) == 0 and ffrz(r_pin2) == 0)
    v["CAP_vs_PIN1_same_draw"] = (d_cap == d_pin1)
    if v["fusion_pin_deterministic"] and gp(r_pin1):
        v["verdict"] = (f"FUSION_PIN_DELIVERABLE: deterministic "
                        f"(PIN1==PIN2={d_pin1}, 0 freezes) AND gate PASS "
                        f"(obsC={obsC(r_pin1)}). Fusion table = "
                        f"{FUSION_TABLE}.")
    elif v["fusion_pin_deterministic"]:
        v["verdict"] = (f"FUSION_PIN_DETERMINISTIC_BUT_GATE_FAIL: "
                        f"PIN1==PIN2={d_pin1} (0 freezes) but "
                        f"obsC={obsC(r_pin1)} >= threshold. The 5-key "
                        f"fusion-timing space is the draw-search dimension "
                        f"next (flip near-tie timings -> new deterministic "
                        f"draws).")
    else:
        v["verdict"] = (f"NOT_DETERMINISTIC: PIN1={d_pin1} PIN2={d_pin2} "
                        f"(freezes PIN1={ffrz(r_pin1)} PIN2={ffrz(r_pin2)})"
                        f" — fusion pin did not fully fix the structure; "
                        f"inspect fusion_stats + pw census.")
    res_path.write_text(json.dumps(out, indent=1))
    print("VERDICT:", json.dumps(v, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())