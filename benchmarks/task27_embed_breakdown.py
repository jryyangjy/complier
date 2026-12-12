#!/usr/bin/env python
"""Phase VIII §4 cross-layer probe: WHERE does embed_prefix time go?

Motivation (t3c_r2/t3c_b2 profiling): embed_prefix is the largest single
region (B=1 6.47ms / B=2 9.22ms) and is nearly identical between the
pinned deliverable and the reduce-overhead baseline — untouched by the
current mechanism stack. Region-MERGING for this region is already
CLOSED (§10.19 Task 12: whole-embed CG net +0.5ms, +1.57ms GPU
inductor penalty; whole-prefill compile +5.7ms). The open question this
probe answers with REAL attribution: within the CURRENT system (vision
batching 3xM256->1xM768 + cg_consolidated captured ViT body), how is
the 6.47ms split across:

  (a) vision tower     — the ONE batched we.embed_image(stacked) call
                         (compiled + cudagraph-captured region)
  (b) language/state   — vlm_with_expert.embed_language_tokens lookups
                         (image start/end tokens + lang tokens) and
                         model.state_proj
  (c) eager assembly   — residual = whole embed_prefix minus (a)+(b);
                         normalization scalars, cat, mask building,
                         Python glue (the §10.19 "intrinsic fine-grained
                         structure" cost)

Method: CUDA-event pass-through wrappers installed AFTER execute_plan
(on the INSTALLED callables, same surface as task3_context_profile).
The vision_batch wrapper resolves ``we.embed_image`` at call time and
rebinds it to the slice iterator INSIDE the original body, so wrapping
we.embed_image catches exactly the batched tower call and NOT the
per-camera slice pops. Whole-(embed) minus parts = assembly residual
(reported as such, never attributed to a kernel).

Numerics: max_abs vs eager per obs seed A only — context sanity, NOT
an adoption claim. GPU node only. Submit via scripts/slurm/
task2_kernel.sbatch TASK2_PHASE=task27_embed.
"""
from __future__ import annotations
import argparse, json, os, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks")); sys.path.insert(0, str(ROOT))
import torch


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
    print("torch", torch.__version__, "capability",
          torch.cuda.get_device_capability(0), flush=True)


def _plan(table: str | None) -> dict:
    # mirrors task3_context_profile._plan / the verified B=1 system
    d = {"graph_passes": ["per_request_licm", "fuse_shared_input_linears"],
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
         "attention_qk_dtype": "bf16"}
    if table is not None:
        d["autotune_pin"] = table
    return d


class _Region:
    def __init__(self):
        self.buckets: dict[str, list] = {}

    def wrap(self, key, fn):
        reg = self.buckets

        def wrapper(*a, **k):
            s, e = torch.cuda.Event(True), torch.cuda.Event(True)
            s.record()
            r = fn(*a, **k)
            e.record()
            reg.setdefault(key, []).append((s, e))
            return r
        return wrapper

    def clear(self):
        for v in self.buckets.values():
            v.clear()          # IN-PLACE (closure captures this dict)

    def avg(self, key):
        ps = self.buckets.get(key) or []
        if not ps:
            return None, 0
        return round(sum(s.elapsed_time(e) for s, e in ps) / len(ps), 3), \
            len(ps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default=str(
        ROOT / "results" / "autotune_pin_denoise_t25z33_realloc.json"))
    ap.add_argument("--tag", default="t27")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    _slurm_gpu_sanity()

    # private fresh inductor cache at STARTUP (robustness protocol)
    import tempfile as _tempfile
    _iso_base = os.environ.get(
        "FLOWSPEC_PIN_CACHE_BASE",
        "/cluster/data/users/yjy/FlowSpec/artifacts")
    os.makedirs(_iso_base, exist_ok=True)
    _ind = _tempfile.mkdtemp(prefix="flowspec_pin_ind_", dir=_iso_base)
    _amb = os.environ.get("TORCHINDUCTOR_CACHE_DIR")
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = _ind
    print(f"inductor cache isolated: ambient={_amb} -> private={_ind}",
          flush=True)

    table_path = Path(args.table)
    pin_for_plan = str(table_path) if table_path.exists() else None
    if pin_for_plan is None:
        print(f"WARNING: table {table_path} not found", flush=True)

    from p2_multilevel import load_policy
    from run_smolvla import build_batch
    from ai_compiler.compiler import execute_plan
    from ai_compiler.plan import CompilePlan

    torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    g = torch.Generator().manual_seed(0)
    policy = load_policy()
    model = policy.model
    batch, noise = build_batch(policy, "cuda", g, B=args.batch)
    with torch.inference_mode():
        ref = policy.predict_action_chunk(batch, noise=noise).cpu().clone()

    plan = CompilePlan.from_dict(_plan(pin_for_plan))
    assert not plan.validate(), plan.validate()
    torch.cuda.empty_cache()
    cleanup = None
    try:
        with torch.inference_mode():
            _s, _rep, cleanup = execute_plan(policy, batch, noise, plan)
            # ---- wrap INSTALLED callables (post-execute_plan) ----
            reg = _Region()
            saved = {}
            saved["embed_prefix"] = model.embed_prefix
            model.embed_prefix = reg.wrap("embed_whole",
                                          saved["embed_prefix"])
            ve = model.vlm_with_expert
            saved["embed_image"] = ve.embed_image
            ve.embed_image = reg.wrap("vision_tower", saved["embed_image"])
            saved["embed_lang"] = ve.embed_language_tokens
            ve.embed_language_tokens = reg.wrap(
                "lang_embed", saved["embed_lang"])
            # state_proj is a real child nn.Module — nn.Module.__setattr__
            # rejects function assignment (jobs 30706/30707 crash); time it
            # with forward hooks instead of an attribute rebind.
            _st_starts = []

            def _st_pre(mod, inp):
                ev = torch.cuda.Event(True); ev.record(); _st_starts.append(ev)

            def _st_post(mod, inp, out):
                ev = torch.cuda.Event(True); ev.record()
                if _st_starts:
                    reg.buckets.setdefault("state_proj", []).append(
                        (_st_starts.pop(), ev))

            _h_pre = model.state_proj.register_forward_pre_hook(_st_pre)
            _h_post = model.state_proj.register_forward_hook(_st_post)
            try:
                for _ in range(args.warmup):
                    policy.predict_action_chunk(batch, noise=noise)
                torch.cuda.synchronize()
                reg.clear()
                ts = []
                for _ in range(args.iters):
                    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
                    s.record()
                    policy.predict_action_chunk(batch, noise=noise)
                    e.record()
                    torch.cuda.synchronize()
                    ts.append(s.elapsed_time(e))
            finally:
                model.embed_prefix = saved["embed_prefix"]
                ve.embed_image = saved["embed_image"]
                ve.embed_language_tokens = saved["embed_lang"]
                _h_pre.remove(); _h_post.remove()
            xs = sorted(ts)
            e2e = {"p50_ms": round(xs[len(xs) // 2], 3),
                   "p95_ms": round(xs[int(0.95 * len(xs)) - 1], 3)}
            whole, n_whole = reg.avg("embed_whole")
            vis, n_vis = reg.avg("vision_tower")
            lang, n_lang = reg.avg("lang_embed")
            st, n_st = reg.avg("state_proj")
            resid = (round(whole - (vis or 0.0) - (lang or 0.0) - (st or 0.0),
                           3)
                     if whole is not None else None)
            out = {
                "format": "flowspec-embed-breakdown-v1",
                "purpose": "§4 probe: split embed_prefix (largest region, "
                           "region-merge CLOSED per §10.19) into vision "
                           "tower / lang+state embeds / eager-assembly "
                           "residual under the CURRENT installed system",
                "provenance": {
                    "code_version": subprocess.run(
                        ["git", "rev-parse", "HEAD"], cwd=ROOT,
                        capture_output=True, text=True).stdout.strip(),
                    "device": torch.cuda.get_device_name(0),
                    "batch": args.batch, "iters": args.iters,
                    "warmup": args.warmup,
                    "table": str(table_path) if pin_for_plan else None,
                    "cache_dir_private": _ind,
                    "note": "residual = whole minus parts (assembly cost, "
                            "not a kernel); numerics are context sanity"},
                "e2e": e2e,
                "embed_prefix_ms": {
                    "whole": whole, "count": n_whole,
                    "vision_tower_batched": vis, "count_vision": n_vis,
                    "lang_embed_lookups": lang, "count_lang": n_lang,
                    "state_proj": st, "count_state": n_st,
                    "assembly_residual": resid},
                "pin_report": {k: v for k, v in
                               (_rep.get("autotune_pin") or {}).items()
                               if k in ("path", "final_stats")},
            }
            with torch.inference_mode():
                o = policy.predict_action_chunk(batch, noise=noise).cpu()
            out["numerics"] = {
                "finite": bool(torch.isfinite(o).all()),
                "max_abs_vs_eager": round(
                    (o - ref).abs().max().item(), 6)}
    finally:
        if cleanup is not None:
            cleanup()
        torch.cuda.empty_cache()
    out_path = Path(args.out) if args.out else \
        ROOT / "results" / f"task27_embed_breakdown_{args.tag}.json"
    out_path.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps(out["embed_prefix_ms"], indent=1), flush=True)
    print("wrote", out_path, flush=True)


if __name__ == "__main__":
    main()