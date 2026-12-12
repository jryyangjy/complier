#!/usr/bin/env python
"""Phase VIII §3 (§10.93): GPU-side gather_context — REAL Graph/Region/
Kernel profiling of the CURRENT best system, persisted as a structured
AI-context artifact.

Arms (default):
  pinned_best  : the B=1 best plan (rules mechanisms + max-autotune +
                 gate-verified pin table) — the deliverable system.
  baseline_ro  : the reduce-overhead baseline (same plan, no pin,
                 mode=reduce-overhead) — the comparison the mechanisms
                 registry's deltas were measured against.

Per arm this collects (all REAL, measured on this node):
  (A) Region wall-times: CUDA-event attribution on the INSTALLED
      (post-execute_plan) model callables — embed_prefix / prefill vlmf /
      denoise_step. A region whose installed callable bypasses the model
      attribute is reported null + a note (never fabricated).
  (B) Kernel layer: torch.profiler over a SEPARATE 3-iteration loop
      (profiler runs are deliberately separated from the benchmark loop,
      per the measurement protocol): kernel categories (gemm/attention/
      norm-math/copy-cast/cudagraph_replay/triton_fused/other), top
      kernels by self-CUDA time, cudagraph replay count/time, total
      launch counts.
  (C) E2E p50/p95 (benchmark loop) + peak memory + numerics vs eager
      (max_abs per obs seed A only — sanity for context, NOT an adoption
      claim).

Output: results/task3_context_profile_<tag>.json with full provenance
(code version, board UUID, table hash + meta, plan dicts). The artifact
is consumed offline by ai_strategy.profile_context_info() ->
build_context['profile'] — the AI reasons over REAL profiling of the
system it is optimizing, not stale P1-era numbers.

GPU node only. Submit via scripts/slurm/task2_kernel.sbatch with
TASK2_PHASE pointing at this script, or run manually under srun.
"""
from __future__ import annotations
import argparse, hashlib, json, os, subprocess, sys, time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks")); sys.path.insert(0, str(ROOT))
import torch

PIN_FORMAT = "flowspec-autotune-pin-v1"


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


def _plan(denoise_mode: str, table: str | None) -> dict:
    # mirrors benchmarks/task25z28_capstone.py::_plan (the verified B=1
    # system); kept local so this script stays standalone.
    d = {"graph_passes": ["per_request_licm", "fuse_shared_input_linears"],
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
    if table is not None:
        d["autotune_pin"] = table
    return d


def categorize(name):
    n = name.lower()
    if any(t in n for t in ("mm", "gemm", "bmm", "wmma", "cutlass",
                            "magma", "cublas")):
        return "gemm"
    if any(t in n for t in ("flash", "sdpa", "attn", "attention")):
        return "attention"
    if any(t in n for t in ("rsqrt", "pow", "norm", "sum", "mean",
                            "reciprocal", "div_", "silu", "sigmoid")):
        return "norm/math"
    if any(t in n for t in ("copy", "cast", "to_copy", "index", "fill",
                            "cat", "clone", "memcpy", "gather",
                            "scatter")):
        return "copy/cast/alloc"
    if any(t in n for t in ("graph", "cudagraph", "graphlaunch")):
        return "cudagraph_replay"
    if "triton" in n:
        return "triton_fused"
    return "other"


def _region_wrap(model, reg):
    """Timing pass-through wrappers on the INSTALLED callables (the same
    attribute-hook surface the compiler itself installs on). Returns the
    restore callable. Semantics-preserving: wraps, records CUDA events,
    delegates."""
    saved = {}

    def _mk(key, pass_through_prefill_split=False):
        def wrap(fn):
            def wrapper(*a, **k):
                is_pre = pass_through_prefill_split and \
                    k.get("past_key_values") is None
                bucket = key if not (pass_through_prefill_split and is_pre) \
                    else "prefill"
                s, e = torch.cuda.Event(True), torch.cuda.Event(True)
                s.record()
                r = fn(*a, **k)
                e.record()
                reg[bucket].append((s, e))
                return r
            return wrapper
        return wrap

    for attr, key, split in (
            ("embed_prefix", "embed", False),
            ("vlm_with_expert_forward", "vlmf_other", True)):
        if attr == "vlm_with_expert_forward":
            ve = model.vlm_with_expert
            saved[attr] = ve.forward
            ve.forward = _mk(key, pass_through_prefill_split=True)(
                ve.forward)
            # prefill bucket: the split wrapper routes past_key_values=None
            # calls into "prefill"; but the compiler's installed prefill
            # callable may consume past_key_values POSITIONALLY. Also
            # count args[?]-based detection is too fragile — prefill is
            # identified by the FIRST vlmf call per request (reg "prefill"
            # stays 0 unless the kwarg form is used; the note records that).
        else:
            saved[attr] = getattr(model, attr)
            setattr(model, attr, _mk(key)(saved[attr]))
    # denoise_step
    saved["denoise_step"] = model.denoise_step
    model.denoise_step = _mk("denoise")(saved["denoise_step"])

    def restore():
        ve = model.vlm_with_expert
        ve.forward = saved["vlm_with_expert_forward"]
        for attr in ("embed_prefix", "denoise_step"):
            setattr(model, attr, saved[attr])
    return restore


def _avg_ms(pairs):
    return round(sum(s.elapsed_time(e) for s, e in pairs) / max(1, len(pairs)), 3)


def profile_arm(policy, model, batch, noise, label, plan_dict,
                pin_path, iters, warmup, ref=None):
    from ai_compiler.compiler import execute_plan
    from ai_compiler.plan import CompilePlan
    rec = {"label": label, "plan": plan_dict}
    if pin_path:
        from ai_compiler.autotune_pin import AutotunePin
        wrapper = AutotunePin(AutotunePin.load(pin_path, strict_meta=False),
                              mode="pin")
        wrapper.install()
    else:
        wrapper = None
    plan = CompilePlan.from_dict(plan_dict)
    assert not plan.validate(), plan.validate()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    cleanup = None
    try:
        with torch.inference_mode():
            _s, _report, cleanup = execute_plan(
                policy, batch, noise, plan)
            # ---- (A)+(C): region attribution + E2E (benchmark loop) ----
            reg = {"embed": [], "vlmf_other": [], "denoise": [],
                   "prefill": []}
            restore = _region_wrap(model, reg)
            try:
                for _ in range(warmup):
                    policy.predict_action_chunk(batch, noise=noise)
                torch.cuda.synchronize()
                # IN-PLACE clear: the wrappers close over THIS dict object;
                # rebinding `reg` would silently orphan them (t3c first run
                # recorded all-zero counts because of exactly that).
                for _v in reg.values():
                    _v.clear()
                ts = []
                for _ in range(iters):
                    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
                    s.record()
                    policy.predict_action_chunk(batch, noise=noise)
                    e.record()
                    torch.cuda.synchronize()
                    ts.append(s.elapsed_time(e))
            finally:
                restore()
            xs = sorted(ts)
            rec["e2e"] = {"p50_ms": round(xs[len(xs) // 2], 3),
                          "p95_ms": round(xs[int(0.95 * len(xs)) - 1], 3),
                          "min_ms": round(xs[0], 3)}
            rec["region_ms"] = {
                "embed_prefix": _avg_ms(reg["embed"]) if reg["embed"] else None,
                "prefill_vlmf": _avg_ms(reg["prefill"]) if reg["prefill"] else None,
                "vlmf_other": _avg_ms(reg["vlmf_other"]) if reg["vlmf_other"] else None,
                "denoise_step": _avg_ms(reg["denoise"]) if reg["denoise"] else None,
                "counts": {k: len(v) for k, v in reg.items()},
                "note": "CUDA-event attribution on the installed callables; "
                        "null = the installed callable bypasses the model "
                        "attribute (not fabricated)"}
            # ---- (B): profiler loop (SEPARATE from the benchmark loop) ----
            from torch.profiler import profile, ProfilerActivity
            with profile(activities=[ProfilerActivity.CPU,
                                     ProfilerActivity.CUDA]) as prof:
                for _ in range(3):
                    with torch.inference_mode():
                        policy.predict_action_chunk(batch, noise=noise)
                torch.cuda.synchronize()
            cat = defaultdict(lambda: [0, 0.0, 0.0])
            cpu_self = cuda_self = 0.0
            graph_n = graph_t = 0.0
            top = []
            for ev in prof.key_averages():
                if ev.self_cpu_time_total > 0:
                    cpu_self += ev.self_cpu_time_total / 1000.0
                if ev.self_device_time_total > 0:
                    cuda_self += ev.self_device_time_total / 1000.0
                    c = categorize(ev.key)
                    cat[c][0] += ev.count
                    cat[c][1] += ev.self_device_time_total / 1000.0
                    cat[c][2] += ev.self_cpu_time_total / 1000.0
                    if c == "cudagraph_replay":
                        graph_n += ev.count
                        graph_t += ev.self_device_time_total / 1000.0
                    top.append([ev.key[:80], ev.count,
                                round(ev.self_device_time_total / 1000.0, 2), c])
            top.sort(key=lambda x: -x[2])
            rec["profiler"] = {
                "cpu_self_ms": round(cpu_self, 1),
                "cuda_self_ms": round(cuda_self, 1),
                "launch_bound_ratio": round(cuda_self / max(1e-6, cpu_self), 3),
                "graph_replays": graph_n,
                "graph_replay_ms": round(graph_t, 2),
                "categories_ms": {c: {"count": v[0], "cuda_ms": round(v[1], 1),
                                      "cpu_ms": round(v[2], 1)}
                                  for c, v in sorted(cat.items(),
                                                     key=lambda kv: -kv[1][1])},
                "top_kernels": top[:15]}
            if wrapper is not None:
                rec["pin_stats"] = dict(wrapper.stats)
            # ---- numerics sanity vs eager ref (context only) ----
            if ref is not None:
                with torch.inference_mode():
                    o = policy.predict_action_chunk(batch, noise=noise).cpu()
                rec["numerics"] = {
                    "finite": bool(torch.isfinite(o).all()),
                    "max_abs_vs_eager": round(
                        (o - ref).abs().max().item(), 6)}
    finally:
        if cleanup is not None:
            cleanup()
        torch.cuda.empty_cache()
    rec["peak_mem_mb"] = round(torch.cuda.max_memory_allocated() / 1e6, 1)
    print(f"[{label}] p50={rec['e2e']['p50_ms']}ms regions={rec['region_ms']['counts']} "
          f"peak={rec['peak_mem_mb']}MB", flush=True)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default=str(
        ROOT / "results" / "autotune_pin_denoise_t25z33_realloc.json"))
    ap.add_argument("--tag", default="t3c")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    _slurm_gpu_sanity()

    # private fresh inductor cache at STARTUP (the robustness protocol's
    # first precondition; workers inherit the env at pool creation)
    import tempfile as _tempfile
    _iso_base = os.environ.get("FLOWSPEC_PIN_CACHE_BASE",
                               "/cluster/data/users/yjy/FlowSpec/artifacts")
    os.makedirs(_iso_base, exist_ok=True)
    _ind = _tempfile.mkdtemp(prefix="flowspec_pin_ind_", dir=_iso_base)
    _amb = os.environ.get("TORCHINDUCTOR_CACHE_DIR")
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = _ind
    print(f"inductor cache isolated: ambient={_amb} -> private={_ind}",
          flush=True)

    table_path = Path(args.table)
    table_meta, table_sha = {}, None
    pin_for_plan = None
    if table_path.exists():
        raw = table_path.read_bytes()
        table_sha = hashlib.sha256(raw).hexdigest()
        table_meta = json.loads(raw).get("meta", {})
        pin_for_plan = str(table_path)          # repo-relative
    else:
        print(f"WARNING: table {table_path} not found — pinned arm will fail",
              flush=True)

    from p2_multilevel import load_policy
    from run_smolvla import build_batch
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    g = torch.Generator().manual_seed(0)
    policy = load_policy()
    batch, noise = build_batch(policy, "cuda", g, B=args.batch)
    with torch.inference_mode():
        ref = policy.predict_action_chunk(batch, noise=noise).cpu().clone()

    plan_pin = _plan("max-autotune", pin_for_plan)
    plan_base = _plan("reduce-overhead", None)
    arms = {}
    arms["pinned_best"] = profile_arm(
        policy, policy.model, batch, noise, "pinned_best",
        plan_pin, pin_for_plan, args.iters, args.warmup, ref=ref)
    arms["baseline_ro"] = profile_arm(
        policy, policy.model, batch, noise, "baseline_ro",
        plan_base, None, args.iters, args.warmup, ref=ref)

    code_ver = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                              capture_output=True, text=True).stdout.strip()
    try:
        import triton
        triton_ver = triton.__version__
    except Exception:
        triton_ver = None
    out = {
        "format": "flowspec-context-profile-v1",
        "purpose": "Phase VIII §3 AI-context gather: real Graph/Region/"
                   "Kernel profiling of the current best system",
        "provenance": {
            "code_version": code_ver, "torch": torch.__version__,
            "triton": triton_ver,
            "device": torch.cuda.get_device_name(0),
            "capability": list(torch.cuda.get_device_capability(0)),
            "table": str(table_path), "table_sha256": table_sha,
            "table_meta": table_meta,
            "cache_dir_private": _ind, "cache_dir_ambient": _amb,
            "batch": args.batch, "iters": args.iters, "warmup": args.warmup,
            "note": "profiler loops are separate from the benchmark loops; "
                    "numerics fields are context sanity, not adoption claims"},
        "arms": arms,
    }
    out_path = Path(args.out) if args.out else \
        ROOT / "results" / f"task3_context_profile_{args.tag}.json"
    out_path.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print("wrote", out_path, flush=True)


if __name__ == "__main__":
    main()