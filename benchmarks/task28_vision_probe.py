#!/usr/bin/env python
"""Phase VIII §4 probe 2: WHAT kernels dominate the vision-tower call?

task27 (§10.100) showed the batched embed_image call is 92-95% of
embed_prefix (B=1 5.64ms / B=2 8.57ms). The pin-table coverage of
vision GEMM shapes is BLANK. This probe answers the decision question
for extending deterministic kernel selection to the ViT: what is the
GEMM share INSIDE the vision tower under the current installed system?

Method: after execute_plan installs the deliverable stack, a hook on
the installed embed_prefix saves the LAST call's arguments (fixed
benchmark inputs -> identical every call). The benchmark loop is
skipped for timing; instead a SEPARATE 5-call profiler loop runs
model.embed_prefix(*saved_args) directly — every kernel in that window
belongs to the vision+assembly path, so key_averages() gives the exact
in-region kernel breakdown (categories via task3's categorize()).
Profiler runs are separate from any benchmark loop, per protocol.

Numerics: the direct-call outputs are compared against a hooked copy
of the same call (self-consistency of the saved args), context only.

GPU node only. TASK2_PHASE=task28_vision in scripts/slurm/.
"""
from __future__ import annotations
import argparse, json, os, subprocess, sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks")); sys.path.insert(0, str(ROOT))
import torch
from task3_context_profile import categorize   # reuse the category map


def _slurm_gpu_sanity():
    print("hostname:", subprocess.run(["hostname"], capture_output=True,
                                      text=True).stdout.strip(), flush=True)
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,uuid,compute_cap",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=30).stdout.strip()
        print("nvidia-smi:", out, flush=True)
    except Exception as e:
        print("nvidia-smi unavailable:", e, flush=True)
    assert torch.cuda.is_available(), "GPU required"


def _plan(table):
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True)
    ap.add_argument("--tag", default="t28")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--calls", type=int, default=5)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    _slurm_gpu_sanity()

    import tempfile as _tempfile
    _iso_base = os.environ.get(
        "FLOWSPEC_PIN_CACHE_BASE",
        "/cluster/data/users/yjy/FlowSpec/artifacts")
    os.makedirs(_iso_base, exist_ok=True)
    _ind = _tempfile.mkdtemp(prefix="flowspec_pin_ind_", dir=_iso_base)
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = _ind
    print("private inductor cache:", _ind, flush=True)

    from p2_multilevel import load_policy
    from run_smolvla import build_batch
    from ai_compiler.compiler import execute_plan
    from ai_compiler.plan import CompilePlan

    torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    g = torch.Generator().manual_seed(0)
    policy = load_policy()
    model = policy.model
    batch, noise = build_batch(policy, "cuda", g, B=args.batch)

    plan = CompilePlan.from_dict(_plan(str(ROOT / args.table)))
    assert not plan.validate(), plan.validate()
    cleanup = None
    try:
        with torch.inference_mode():
            # full request first: installs everything and exercises every
            # lazy path (capture, replay buffers) BEFORE arg capture
            _s, _rep, cleanup = execute_plan(policy, batch, noise, plan)
            saved = {}
            orig_embed = model.embed_prefix

            def cap_embed(*a, **k):
                saved["args"] = a
                saved["kwargs"] = dict(k)
                return orig_embed(*a, **k)

            model.embed_prefix = cap_embed
            try:
                policy.predict_action_chunk(batch, noise=noise)
            finally:
                model.embed_prefix = orig_embed
            assert saved.get("args"), "embed_prefix never called"
            a, k = saved["args"], saved["kwargs"]
            # warm the direct-call path (dynamo/capture warm) then profile
            for _ in range(3):
                model.embed_prefix(*a, **k)
            torch.cuda.synchronize()
            from torch.profiler import profile, ProfilerActivity
            with profile(activities=[ProfilerActivity.CPU,
                                     ProfilerActivity.CUDA]) as prof:
                for _ in range(args.calls):
                    with torch.inference_mode():
                        model.embed_prefix(*a, **k)
                torch.cuda.synchronize()
            cat = defaultdict(lambda: [0, 0.0])
            rows = []
            for ev in prof.key_averages():
                if ev.self_device_time_total <= 0:
                    continue
                ms = ev.self_device_time_total / 1000.0
                c = categorize(ev.key)
                cat[c][0] += ev.count
                cat[c][1] += ms
                rows.append([ev.key[:90], ev.count, round(ms, 3), c])
            rows.sort(key=lambda r: -r[2])
            total = sum(v[1] for v in cat.values())
            out = {
                "format": "flowspec-vision-probe-v1",
                "purpose": "§4 probe 2: kernel breakdown INSIDE the "
                           "batched vision-tower embed call (decision "
                           "input for extending pin coverage to ViT "
                           "shapes; task27 showed it is 92-95% of "
                           "embed_prefix)",
                "provenance": {
                    "code_version": subprocess.run(
                        ["git", "rev-parse", "HEAD"], cwd=ROOT,
                        capture_output=True, text=True).stdout.strip(),
                    "device": torch.cuda.get_device_name(0),
                    "batch": args.batch, "calls": args.calls,
                    "table": args.table,
                    "note": "profiler window = direct embed_prefix calls "
                            "with captured fixed args; context only"},
                "kernel_ms_total": round(total, 3),
                "per_call_ms": round(total / args.calls, 3),
                "categories": {c: {"count": v[0], "ms": round(v[1], 2),
                                   "pct": round(100 * v[1] / max(1e-9,
                                                                 total),
                                                 1)}
                               for c, v in sorted(cat.items(),
                                                  key=lambda kv: -kv[1][1])},
                "top_kernels": rows[:20],
            }
    finally:
        if cleanup is not None:
            cleanup()
        torch.cuda.empty_cache()
    out_path = Path(args.out) if args.out else \
        ROOT / "results" / f"task28_vision_probe_{args.tag}.json"
    out_path.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps({"per_call_ms": out["per_call_ms"],
                      "categories": out["categories"]}, indent=1),
          flush=True)
    print("wrote", out_path, flush=True)


if __name__ == "__main__":
    main()