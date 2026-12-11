"""Task 25z23 — fusion-STRUCTURE space search over the pinned fusion
timings (M=50 denoise GEMM epilogue-fusion structural optimization).

Premise (25z20/25z21): the 4 frozen fusion timings fully determine the
REF_A4 fusion structure — the served ms drives every fuse-vs-unfuse
decision ("fuse iff ms_fused < ms_unfused"; the unfused side is the
table-served template timing from the GEMM choices). Perturbing the
SERVED ms of key k by a factor f flips every decision involving key k
consistently (same key, same served value at all ~19 call sites) ->
an alternative fusion structure -> an alternative deterministic draw.
The fusion-timing table is therefore an EXPLORABLE structural search
space — the operator-fusion axis of the M=50 denoise GEMM optimization.

Variants (stage 1 = gate-checked single-key perturbations):
  BASE      no perturbation (control: expect REF_A4 + gate PASS)
  k{i}_lo   key i served ms x 0.001   (force-fuse)
  k{i}_hi   key i served ms x 1000    (force-reject)
  i in 0..3, keys ordered by frozen ms:
    k0 c2af3bfh 0.001792 / k1 cvzygb22 0.004032 /
    k2 ccap2m4e 0.009792 / k3 ct4pnm6p 0.018080
  => 9 children, reseed=0, fresh cache each, sequential in one job.

Per-variant record: 6-obs bit hashes + draw id, gate_check, obs_max_abs,
PER-OBS MARGIN (threshold - obs, thresholds = max(0.03, A0_base+0.005);
REF_A4 margin = 0.000512 @ obsC), fusion stats (freeze>0 or live keys
>4 => the alternative structure EXTENDS the table — record the new
keys+ms for a stage-2 CAP under that structure), pw census distinct,
GEMM misses/pw_freeze (table coverage of the alternative structure).

Verdict:
  variant_map: {variant: {draw, gate, margin, freezes, new_keys, ...}}
  A variant is a BETTER DELIVERABLE candidate iff gate PASS AND full
  table coverage (fusion_freeze==0, pw_freeze==0, GEMM misses==0,
  live keys==4) AND margin > REF_A4's 0.000512. Ties/better candidates
  go to stage 2 (census + latency, gpu_ms comparison) — stage 2 is a
  separate follow-up, not this harness. If no candidate beats REF_A4,
  REF_A4 remains the deliverable and the map documents the structure
  space (which fusions are load-bearing).

Results -> results/task25z23_fusion_space_{tag}.json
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
FACTORS = {"lo": 0.001, "hi": 1000.0}
REF_MARGIN = 0.000512  # 25z20/25z21: obsC 0.035014-0.034502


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
           "table": table,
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
    with torch.inference_mode():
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
                             "pw_hits", "pw_freeze", "kernel_perf_bypass",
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
    root = data / "artifacts" / f"task25z23_{tag}_{role}_{int(time.time())}"
    for sub in ("triton", "inductor", "xdg"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    return root


def _draw(bits):
    ha = (bits or {}).get("A")
    for name, refs in (("REF_A4", REF_A4), ("FR23", FR23), ("D89", D89)):
        if ha == refs["A"]:
            return name
    return f"UNKNOWN({str(ha)[:8]})"


def _margins(obs_max_abs, envelope):
    """Per-obs gate margin = threshold - obs (gate passes iff all > 0).
    Thresholds: obsA absolute 0.03; others max(0.03, envelope+0.005)."""
    if not obs_max_abs:
        return {}, None
    per = {}
    for nm, v in obs_max_abs.items():
        if nm == "A":
            thr = 0.03
        else:
            thr = max(0.03, envelope.get(nm, 0.0) + 0.005)
        per[nm] = round(thr - v, 6)
    return per, round(min(per.values()), 6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="t25z23")
    ap.add_argument("--child", action="store_true")
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--role", default="BASE")
    ap.add_argument("--reseed", type=int, default=0)
    ap.add_argument("--table", default=FUSION_TABLE)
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
    envelope = (json.loads(ENVELOPE_SRC.read_text())
                ["phases"]["A0_base"]["obs_max_abs"])
    base_table = json.loads((ROOT / FUSION_TABLE).read_text())
    keys_sorted = sorted(base_table["fusion_timings"].items(),
                         key=lambda kv: kv[1]["ms"])
    key_names = [k for k, _ in keys_sorted]
    print(f"[parent] keys by ms: {[(k[:8], round(v['ms'], 6)) for k, v in keys_sorted]}",
          flush=True)

    # variant list: BASE + per-key lo/hi
    variants = [("BASE", None, None)]
    for i in range(4):
        for lohi, f in FACTORS.items():
            variants.append((f"k{i}_{lohi}", key_names[i], f))

    res_path = ROOT / "results" / f"task25z23_fusion_space_{args.tag}.json"
    out = {"protocol": {"phase": "task25z23_fusion_space",
                        "base_table": FUSION_TABLE,
                        "keys_by_ms": [{"key": k, "ms": v["ms"]}
                                       for k, v in keys_sorted],
                        "variants": [v[0] for v in variants],
                        "factors": FACTORS, "ref_margin": REF_MARGIN},
           "arms": {}}
    res_path.write_text(json.dumps(out, indent=1))

    vdir = data / "artifacts" / f"task25z23_{args.tag}_variants"
    vdir.mkdir(parents=True, exist_ok=True)

    for vid, key, factor in variants:
        # build the variant table
        if key is None:
            tpath = ROOT / FUSION_TABLE
            spec = None
        else:
            vt = json.loads(json.dumps(base_table))
            old_ms = vt["fusion_timings"][key]["ms"]
            new_ms = old_ms * factor
            vt["fusion_timings"][key] = {"ms": new_ms,
                                         "src": f"t25z23 {vid} (x{factor})"}
            tpath = vdir / f"{vid}.json"
            tpath.write_text(json.dumps(vt, indent=1))
            spec = {"key": key, "factor": factor, "old_ms": old_ms,
                    "new_ms": new_ms}
        root = _fresh_dirs(data, args.tag, vid)
        env = os.environ.copy()
        env["TRITON_CACHE_DIR"] = str(root / "triton")
        env["TORCHINDUCTOR_CACHE_DIR"] = str(root / "inductor")
        env["XDG_CACHE_HOME"] = str(root / "xdg")
        cj = root / f"child_{vid}.json"
        t0 = time.time()
        rc = subprocess.call([sys.executable, __file__, "--child",
                              "--role", vid, "--reseed", "0",
                              "--table", str(tpath), "--json-out", str(cj)],
                             env=env)
        dt = time.time() - t0
        rec = {"rc": rc, "seconds": round(dt, 1), "variant": vid,
               "perturbation": spec}
        if cj.exists():
            rec.update(json.loads(cj.read_text()))
        out["arms"][vid] = rec
        res_path.write_text(json.dumps(out, indent=1))
        print(f"[parent] variant {vid}: rc={rc} {dt:.0f}s", flush=True)

    # ---- variant map + verdict ------------------------------------------
    v = out["verdict"] = {"variants": {}, "board": None}
    v["board"] = (_run(["nvidia-smi", "-L"]).splitlines() or ["?"])[0]
    for vid, _k, _f in variants:
        r = out["arms"].get(vid, {})
        can = r.get("canary") or {}
        fs = can.get("fusion_stats_live") or {}
        ps = can.get("pin_stats") or {}
        om = can.get("obs_max_abs") or {}
        per_margin, min_margin = _margins(om, envelope)
        live_keys = can.get("fusion_timings") or {}
        new_keys = {k: vv for k, vv in live_keys.items()
                    if k not in base_table["fusion_timings"]}
        full_coverage = (fs.get("fusion_freeze") == 0
                         and ps.get("pw_freeze") == 0
                         and ps.get("misses") == 0
                         and len(live_keys) == 4 and not new_keys)
        v["variants"][vid] = {
            "draw": _draw(can.get("obs_bit_hashes")),
            "gate": can.get("gate_pass"), "gate_reason": can.get("gate_reason"),
            "obs_max_abs": om, "per_obs_margin": per_margin,
            "min_margin": min_margin,
            "fusion_freeze": fs.get("fusion_freeze"),
            "fusion_lookups": fs.get("fusion_lookups"),
            "fusion_hits": fs.get("fusion_hits"),
            "live_fusion_keys": len(live_keys),
            "new_fusion_keys": {k: vv.get("ms") for k, vv in new_keys.items()},
            "pw_hit_distinct_n": (can.get("census") or {}).get(
                "pw_hit_distinct_n"),
            "pw_freeze": ps.get("pw_freeze"), "gemm_misses": ps.get("misses"),
            "full_table_coverage": full_coverage,
            "error": can.get("error"), "seconds": r.get("seconds")}
    ref = v["variants"].get("BASE", {})
    candidates = []
    for vid, info in v["variants"].items():
        if vid == "BASE":
            continue
        if (info["gate"] and info["full_table_coverage"]
                and (info["min_margin"] or -1) > REF_MARGIN):
            candidates.append((vid, info["min_margin"], info["draw"]))
    v["candidates_better_than_REF_A4"] = [
        {"variant": c[0], "min_margin": c[1], "draw": c[2]}
        for c in sorted(candidates, key=lambda c: -c[1])]
    if candidates:
        v["verdict"] = (f"SPACE_SEARCH_CANDIDATES: {len(candidates)} "
                        f"variant(s) gate PASS with full table coverage and "
                        f"margin > REF_A4 ({REF_MARGIN}): "
                        f"{v['candidates_better_than_REF_A4']} — stage 2 "
                        f"(census+latency) decides adoption; REF_A4 stays "
                        f"deliverable until then.")
    else:
        v["verdict"] = (f"REF_A4_STANDS: no variant beats margin "
                        f"{REF_MARGIN} with full coverage (map documents "
                        f"the structure space; new-key variants list "
                        f"stage-2 CAP extensions).")
    res_path.write_text(json.dumps(out, indent=1))
    print("VERDICT:", json.dumps(
        {k: v[k] for k in ("candidates_better_than_REF_A4", "verdict")},
        indent=1), flush=True)
    for vid, info in v["variants"].items():
        print(f"  {vid:8s} draw={info['draw']:10s} gate={info['gate']} "
              f"margin={info['min_margin']} cov={info['full_table_coverage']} "
              f"newkeys={list(info['new_fusion_keys'])[:2]}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())