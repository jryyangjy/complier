"""Task 25r — pin_pipeline end-to-end validation at B=2.

The 25m->25p chain proved the fidelity-aware hybrid at B=2 by hand
(four probe scripts). ai_compiler/pin_pipeline.py now encodes that
chain as ONE deterministic offline procedure. This job runs it
UNATTENDED at B=2 — starting from nothing but the serving context and
the base plan — and requires the pipeline's OWN acceptance:

  1. envelope: base install derives the B=2 parity envelope;
  2. capture loop: outcome B expected (25m: latency winners carry a
     systematic obs-A bias, 0/6 clean) — the last captured table
     becomes the attribution base;
  3. attribution: full arm + per-slot arms -> delta ranking;
  4. hybrid transform (delta >= 0.0015) -> pw re-capture ->
  5. validate: pin replay gate-clean + 2 bit-identical replays;
  6. perf: 3 rotated paired rounds vs base.

Pre-registered verdict:
  PIPELINE_VALIDATED = PIPELINE_OK (validation) AND perf median
  (hybrid - base) <= -2.0ms (25p hand chain measured -3.752; -2.0
  leaves headroom for capture-draw variation since the pipeline's
  adopted capture may differ from 25m's iter5).
Informational (NOT required): overlap of the pipeline's forced-slot
set with 25p's committed H1 set {S01,S06,S07,S08} — deltas carry
pw-freeze noise ~1e-3 and the capture draw may differ.

Results -> results/task25r_pipeline_{tag}.json. Env:
TORCHINDUCTOR_FX_GRAPH_CACHE=0.
"""
from __future__ import annotations

import argparse, json, os, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

ROOT = Path(__file__).resolve().parents[1]
OBS_NAMES = ("A", "B", "C", "D", "E", "F")
BATCH = 2
PERF_WIN_MS = -2.0  # pre-registered (see docstring)


def _plan_dict(denoise_mode="max-autotune") -> dict:
    return {"graph_passes": ["per_request_licm", "fuse_shared_input_linears"],
            "prefill": {"compile": True, "mode": "reduce-overhead",
                        "scope": "prefill", "vision": "cg_consolidated",
                        "kv_clone": False},
            "denoise": {"compile": True, "mode": denoise_mode,
                        "cudagraph": True, "granularity": 1,
                        "cudagraph_scope": "per-unit"},
            "cache": "static_cache", "kernel_tier": "default",
            "source": "rules", "mark_step_begin": True,
            "fp32_precision": "high",
            "vision_batch_cameras": True,
            "attention_qk_dtype": "bf16"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="t25r")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=5)
    args = ap.parse_args()

    global torch
    import torch
    assert torch.cuda.is_available(), "GPU node required"
    assert os.environ.get("TORCHINDUCTOR_FX_GRAPH_CACHE") == "0"
    print(f"hostname: {os.uname().nodename}", flush=True)
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)

    from p2_multilevel import load_policy
    from run_smolvla import build_batch
    from p6_graph_experiment import _time_predict
    from ai_compiler.autotune_pin import AutotunePin
    from ai_compiler.plan import CompilePlan
    from ai_compiler.pin_pipeline import PinPipeline
    import task25c_pin_probe as t25c
    t25c.torch = torch

    policy = load_policy()
    obs = {}
    for nm in OBS_NAMES:
        g = torch.Generator().manual_seed(t25c.OBS_SEEDS[nm])
        obs[nm] = build_batch(policy, "cuda", g, B=BATCH)
    ref = {}
    with torch.inference_mode():
        for nm in sorted(obs):
            b, n = obs[nm]
            ref[nm] = policy.predict_action_chunk(b, noise=n).cpu().clone()

    plans = {m: CompilePlan.from_dict(_plan_dict(m))
             for m in ("reduce-overhead", "max-autotune")}
    for p in plans.values():
        assert not p.validate()

    def fingerprint(wrapper):
        return {"pwfp": t25c._fingerprint(wrapper.pw_winners()),
                "gemm_fp": t25c._fingerprint(wrapper.effective_winners())}

    def time_fn(policy_, b, n):
        p50, ts = _time_predict(policy_, b, n, args.iters, args.warmup)
        s = sorted(ts)
        return {"p50A": p50,
                "p95A": round(s[int(len(s) * 0.95) - 1], 3)}

    workdir = Path(os.environ.get(
        "FLOWSPEC_ARTIFACTS",
        "/cluster/data/users/yjy/FlowSpec/artifacts")) / "task25r"
    pipe = PinPipeline(policy, obs, ref, plans["reduce-overhead"],
                       plans["max-autotune"], gate_check=t25c.gate_check,
                       bit_hash=t25c._bit_hash, workdir=workdir,
                       fingerprint=fingerprint)
    res_path = ROOT / "results" / f"task25r_pipeline_{args.tag}.json"

    def persist(report):
        res_path.write_text(json.dumps(report, indent=1))

    pipe.report_hook = persist  # incremental persistence (long run)

    t_start = time.perf_counter()
    try:
        report = pipe.run(batch=BATCH, paired_rounds=args.rounds,
                          time_fn=time_fn)
    except Exception as e:
        import traceback; traceback.print_exc()
        report = pipe.report
        report["error"] = f"{type(e).__name__}: {str(e)[:300]}"
    report["wall_s_total"] = round(time.perf_counter() - t_start, 1)
    persist(report)

    v = report.get("verdict", {})
    perf = report.get("perf", {})
    med = perf.get("median_diff_ms")
    validated = bool(v.get("PIPELINE_OK") and med is not None
                     and med <= PERF_WIN_MS)
    report["verdict"]["PIPELINE_VALIDATED"] = validated
    report["verdict"]["perf_threshold_ms"] = PERF_WIN_MS
    persist(report)
    print(f"[perf] median={med} wins={perf.get('wins')}/{args.rounds}")
    print("VERDICT:", json.dumps(report["verdict"]), flush=True)
    return 0 if validated else 1


if __name__ == "__main__":
    sys.exit(main())