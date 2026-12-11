"""Task 25z24 — EXHAUSTIVE GEMM search-space probe (M=50 denoise residual).

25z22 v2 capstone per-kernel analysis located the residual: the pin arm
still runs the 32x32 wmma cuBLASLt family — 592 launches/predict,
5.18ms/predict GPU time (544 @ ~6us + a 48/predict @ ~39.4us variant).
Node-level map from the pin table: 6 of 7 `mm` slots (M=50; N,K in
{720x720, 1440x1440, 2048x2048, 960x960}) were WON by cuBLAS
(`mm-cqrjyn5jqdhj5` / `mm-...` candidates) under torch's DEFAULT GEMM
search space; all addmm/bmm slots went to Triton templates.

Lever: torch._inductor.config.max_autotune_gemm_search_space =
"EXHAUSTIVE" (TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_SEARCH_SPACE=1; wider
triton template config set + splitK cap lifted, torch 2.9
template_heuristics/triton.py + utils.py). Hypothesis: EXHAUSTIVE finds
Triton templates that beat the cuBLAS winners on some residual mm
slots — flipping them would cut the residual further.

Probe (ONE job, TWO capture children, fresh caches, in-process capture
wrappers — 25c run_install pattern):
  cap_def  DEFAULT search space (control: draw-noise floor vs the
           frozen table + baseline candidate-set sizes)
  cap_exh  EXHAUSTIVE search space (signal: winner flips + ms deltas
           vs cap_def)
Each child: best-system plan MINUS autotune_pin (native selection),
AutotunePin(mode="capture", record=True) installed around
execute_plan; the first predict triggers the LAZY denoise max-autotune
compile (25z22 lesson); events dumped = per-slot {op, cache_key,
precision, timings{hash:ms}} + winners + pw/fusion counts.

Parent comparison (slots matched by op+cache_key+precision):
  noise floor : frozen table vs cap_def  (winner drift, ms spread)
  space size  : n candidates per slot (default vs exhaustive)
  signal      : cap_def vs cap_exh per slot — argmin ms delta;
                FLIP iff exhaustive argmin beats the default winner by
                >10% (noise-robust margin; 5-10% = MARGINAL)
Verdict:
  FLIPS_FOUND        -> stage 2 = full EXHAUSTIVE rebuild (capture ->
                        fusion freeze -> gate -> robustness -> capstone)
  MARGINAL_ONLY      -> report; rebuild decision optional
  NO_FLIPS           -> cuBLAS winners hold at M=50 under the wider
                        space; close the axis WITH DATA
  INCONCLUSIVE       -> capture error (e.g. EXHAUSTIVE dtype_size
                        assertion crash — itself a finding)

Results -> results/task25z24_exhaustive_probe_{tag}.json
Env: TORCHINDUCTOR_FX_GRAPH_CACHE=0.
"""
from __future__ import annotations

import argparse, gc, itertools, json, os, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FUSION_TABLE = "results/autotune_pin_denoise_t25z20_fusion.json"
FLIP_THRESHOLD = 0.10   # >10% faster = FLIP (noise-robust)
MARGINAL_THRESHOLD = 0.05


def _plan_dict() -> dict:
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
            "attention_qk_dtype": "bf16"}  # NO autotune_pin: native capture


def _run(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True,
                              timeout=30).stdout.strip()
    except Exception as e:
        return f"ERR {e}"


def child(json_out: Path, role: str, mode: str):
    assert os.environ.get("TORCHINDUCTOR_FX_GRAPH_CACHE") == "0"
    import torch
    from torch._inductor import config as _cfg
    assert torch.cuda.is_available(), "GPU node required"
    ss = str(getattr(_cfg, "max_autotune_gemm_search_space", "?"))
    out = {"role": role, "pid": os.getpid(), "search_space": ss,
           "search_space_env": os.environ.get(
               "TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_SEARCH_SPACE"),
           "cache_root": os.environ.get("TORCHINDUCTOR_CACHE_DIR", "?"),
           "board": (_run(["nvidia-smi", "-L"]).splitlines() or ["?"])[0]}
    print(f"[child {role}] search_space={ss} {out['board']}", flush=True)

    from p2_multilevel import load_policy
    from run_smolvla import build_batch
    from ai_compiler.compiler import execute_plan
    from ai_compiler.plan import CompilePlan
    import ai_compiler.autotune_pin as ap

    policy = load_policy()
    g = torch.Generator().manual_seed(1000)
    b, n = build_batch(policy, "cuda", g, B=1)
    with torch.inference_mode():
        ref = policy.predict_action_chunk(b, noise=n).cpu().clone()
    print(f"[child {role}] preamble done", flush=True)

    plan = CompilePlan.from_dict(_plan_dict())
    assert not plan.validate()
    assert not plan.autotune_pin
    import torch._functorch.aot_autograd as aot_mod
    aot_mod.AOT_COUNTER = itertools.count(0)

    cap = ap.AutotunePin(mode="capture", record=True)
    cap.install()
    rec = {"capture_stats": None}
    t0 = time.perf_counter()
    try:
        with torch.inference_mode():
            _s, rep, cleanup = execute_plan(policy, b, n, plan)
            # LAZY denoise compile fires on the FIRST predict (25z22)
            o = policy.predict_action_chunk(b, noise=n).cpu()
            rec["obsA_max_abs"] = round((o - ref).abs().max().item(), 6)
            rec["finite"] = bool(torch.isfinite(o).all())
            rec["install_plus_first_predict_s"] = round(
                time.perf_counter() - t0, 1)
            cleanup()
    except Exception as e:
        import traceback; traceback.print_exc()
        rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
        try:
            cleanup()
        except Exception:
            pass
    finally:
        gc.collect(); torch.cuda.empty_cache()
        cap.uninstall()

    # capture dump: per-slot timings + winners + pw/fusion counts
    slots = {}
    for ev in cap.events:
        if ev.get("kind") != "lookup":
            continue
        slots.setdefault(ev["op"], {}).setdefault(
            ev["cache_key"], {})[ev["precision"]] = {
                "timings": dict(ev["timings"]),
                "descriptions": {k: str(v)[:120]
                                 for k, v in (ev.get("descriptions") or {}).items()}}
    rec["capture_slots"] = slots
    try:
        rec["winners"] = cap.effective_winners()
    except Exception as e:
        rec["winners_error"] = repr(e)[:200]
    rec["capture_stats"] = dict(cap.stats)
    rec["n_events"] = len(cap.events)
    rec["n_fusion_events"] = sum(1 for e in cap.events
                                 if e.get("kind") == "fusion")
    try:
        pw = cap.pw_winners()
        rec["n_pw_winners"] = len(pw)
    except Exception:
        rec["n_pw_winners"] = None
    out["canary"] = rec
    json_out.write_text(json.dumps(out, indent=1))
    n_slots = sum(len(v) for v in slots.values())
    print(f"[child {role}] slots={n_slots} events={rec['n_events']} "
          f"fusion_ev={rec['n_fusion_events']} obsA={rec.get('obsA_max_abs')} "
          f"err={rec.get('error')}", flush=True)
    return 0


def _fresh_dirs(data: Path, tag: str, role: str):
    root = data / "artifacts" / f"task25z24_{tag}_{role}_{int(time.time())}"
    for sub in ("triton", "inductor", "xdg"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    return root


def _spawn(tag, role, mode, data, res_path, out):
    env = os.environ.copy()
    root = _fresh_dirs(data, tag, role)
    env["TRITON_CACHE_DIR"] = str(root / "triton")
    env["TORCHINDUCTOR_CACHE_DIR"] = str(root / "inductor")
    env["XDG_CACHE_HOME"] = str(root / "xdg")
    if mode == "exhaustive":
        env["TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_SEARCH_SPACE"] = "EXHAUSTIVE"
    cj = root / f"child_{role}.json"
    t0 = time.time()
    rc = subprocess.call([sys.executable, __file__, "--child", "--role",
                          role, "--mode", mode, "--json-out", str(cj)],
                         env=env)
    dt = time.time() - t0
    rec = {"rc": rc, "seconds": round(dt, 1), "mode": mode}
    if cj.exists():
        rec.update(json.loads(cj.read_text()))
    out["arms"][role] = rec
    res_path.write_text(json.dumps(out, indent=1))
    print(f"[parent] capture {role} ({mode}): rc={rc} {dt:.0f}s",
          flush=True)
    return rec


def _slot_winners(table_choices):
    """{(op, cache_key, prec): {winner_hash, ms, n}} from a table's
    choices section."""
    out = {}
    for op, slots in table_choices.items():
        for ck, precs in slots.items():
            for prec, winners in precs.items():
                best = min(winners, key=winners.get)
                out[(op, ck, prec)] = {"winner": best, "ms": winners[best],
                                       "n": len(winners)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="t25z24")
    ap.add_argument("--child", action="store_true")
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--role", default="cap_def")
    ap.add_argument("--mode", default="default")
    args = ap.parse_args()
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "benchmarks"))
    if args.child:
        return child(Path(args.json_out), args.role, args.mode)

    import torch  # noqa: F401
    assert torch.cuda.is_available(), "GPU node required"
    assert os.environ.get("TORCHINDUCTOR_FX_GRAPH_CACHE") == "0"
    print(f"[parent] hostname={os.uname().nodename} "
          f"board={_run(['nvidia-smi', '-L'])[:120]}", flush=True)

    data = Path(os.environ.get(
        "FLOWSPEC_DATA", "/cluster/data/users/yjy/FlowSpec"))
    res_path = ROOT / "results" / f"task25z24_exhaustive_probe_{args.tag}.json"
    out = {"protocol": {"phase": "task25z24_exhaustive_probe",
                        "reference_table": FUSION_TABLE,
                        "flip_threshold": FLIP_THRESHOLD,
                        "marginal_threshold": MARGINAL_THRESHOLD},
           "arms": {}}
    res_path.write_text(json.dumps(out, indent=1))

    r_def = _spawn(args.tag, "cap_def", "default", data, res_path, out)
    r_exh = _spawn(args.tag, "cap_exh", "exhaustive", data, res_path, out)

    # ---- comparison ------------------------------------------------------
    v = out["verdict"] = {"per_slot": {}, "error": None}

    def cap_winners(cap_slots):
        """{(op,ck,prec): {winner, ms, n}} from capture slot dump."""
        out = {}
        for op, cks in cap_slots.items():
            for ck, precs in cks.items():
                for prec, ev in precs.items():
                    tim = ev["timings"]
                    if not tim:
                        continue
                    best = min(tim, key=tim.get)
                    out[(op, ck, prec)] = {"winner": best, "ms": tim[best],
                                           "n": len(tim)}
        return out

    try:
        frozen = json.loads((ROOT / FUSION_TABLE).read_text())
        cd = cap_winners((r_def.get("canary") or {}).get("capture_slots", {}))
        ce = cap_winners((r_exh.get("canary") or {}).get("capture_slots", {}))
        fz = _slot_winners(frozen["choices"])
        flips, marginals, keeps, new_slots = [], [], [], []
        for key, ce_w in sorted(ce.items()):
            fz_w = fz.get(key)
            cd_w = cd.get(key)
            row = {"exh_winner": ce_w["winner"][:20], "exh_ms": ce_w["ms"],
                   "exh_n": ce_w["n"],
                   "def_ms": cd_w["ms"] if cd_w else None,
                   "def_n": cd_w["n"] if cd_w else None,
                   "frozen_winner": fz_w["winner"][:20] if fz_w else None,
                   "frozen_ms": fz_w["ms"] if fz_w else None}
            base_ms = cd_w["ms"] if cd_w else (fz_w["ms"] if fz_w else None)
            if base_ms:
                delta = (ce_w["ms"] - base_ms) / abs(base_ms)
                row["delta_vs_base"] = round(delta, 4)
                if delta < -FLIP_THRESHOLD:
                    row["class"] = "FLIP"
                    flips.append(key)
                elif delta < -MARGINAL_THRESHOLD:
                    row["class"] = "MARGINAL"
                    marginals.append(key)
                else:
                    row["class"] = "KEEP"
                    keeps.append(key)
            else:
                row["class"] = "NEW"
                new_slots.append(key)
            # full cache_key (NOT truncated): [:60] collided slots whose
            # shape reprs share a prefix (25z24 job 29820 hid 3/13 slots).
            v["per_slot"][f"{key[0]}|{key[1]}|{key[2]}"] = row
        v["flips"] = len(flips)
        v["marginals"] = len(marginals)
        v["keeps"] = len(keeps)
        v["new_slots"] = len(new_slots)
        v["noise_floor"] = {
            "frozen_vs_def_winner_same": sum(
                1 for k in cd if k in fz and cd[k]["winner"] == fz[k]["winner"]),
            "frozen_slots": sum(1 for k in cd if k in fz),
            "def_slots": len(cd)}
    except Exception as e:
        import traceback; traceback.print_exc()
        v["error"] = f"compare: {type(e).__name__}: {str(e)[:200]}"

    err_def = (r_def.get("canary") or {}).get("error")
    err_exh = (r_exh.get("canary") or {}).get("error")
    if err_def or err_exh:
        v["verdict"] = (f"INCONCLUSIVE: capture errors def={err_def} "
                        f"exh={err_exh}")
    elif v["flips"] > 0:
        v["verdict"] = (f"FLIPS_FOUND: {v['flips']} slot(s) where EXHAUSTIVE "
                        f"argmin beats the base winner by >{FLIP_THRESHOLD:.0%} "
                        f"(+{v['marginals']} marginal) — stage 2 = full "
                        f"EXHAUSTIVE rebuild (capture -> fusion freeze -> "
                        f"gate -> robustness -> capstone).")
    elif v["marginals"] > 0:
        v["verdict"] = (f"MARGINAL_ONLY: {v['marginals']} slot(s) improve "
                        f"{MARGINAL_THRESHOLD:.0%}-{FLIP_THRESHOLD:.0%} — "
                        f"weak evidence; rebuild optional.")
    else:
        v["verdict"] = (f"NO_FLIPS: no slot improves by >{MARGINAL_THRESHOLD:.0%} "
                        f"under EXHAUSTIVE ({v['keeps']} keeps, "
                        f"{v['new_slots']} new) — cuBLAS mm winners hold at "
                        f"M=50; axis closed WITH DATA.")
    res_path.write_text(json.dumps(out, indent=1))
    print("VERDICT:", json.dumps(
        {k: v[k] for k in ("flips", "marginals", "keeps", "new_slots",
                           "noise_floor", "verdict") if k in v},
        indent=1), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())