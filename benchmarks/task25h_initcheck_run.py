"""Task 25h — minimal single-predict runner for compute-sanitizer initcheck.

Context (25c-25f): the max-autotune denoise system is garbage-sensitive
(25f z3: forced allocator churn changes output bits; intra-install repeats
bit-stable) with DENSE TF32-scale output deltas starting at denoise step 0
(z1/z2). Static hypotheses are all dead (selection pinned, code identical
modulo AOT-ID comments, no atomics, no cuBLAS/cudagraph/eager dependence).
Remaining: some kernel reads memory it never wrote (stale pool data or
never-initialized allocation).

This script runs ONE predict under the widest instrumentable configuration:
  * denoise: max-autotune-no-cudagraphs + pin table (kernels launch
    individually — CUDA graphs defeat sanitizer instrumentation),
  * prefill: cudagraph=False (same reason),
  * optionally PYTORCH_NO_CUDA_MEMORY_CACHING=1 (set by the sbatch wrapper):
    every allocation is a fresh cudaMalloc so initcheck's allocation-state
    tracking sees never-written memory (the caching allocator would mark
    recycled blocks "initialized" and hide stale-data reads).

Run twice by the sbatch wrapper: plain (baseline hash) and under
`compute-sanitizer --tool initcheck` (report -> kernel names + addresses).
"""
from __future__ import annotations

import argparse, gc, json, os, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default=str(
        ROOT / "results" / "autotune_pin_denoise_t25c.json"))
    ap.add_argument("--tag", default="t25h")
    args = ap.parse_args()

    global torch
    import torch
    assert torch.cuda.is_available()
    assert os.environ.get("TORCHINDUCTOR_FX_GRAPH_CACHE") == "0"
    print(f"hostname: {os.uname().nodename}", flush=True)
    print("torch", torch.__version__,
          "NO_CUDA_MEMORY_CACHING=",
          os.environ.get("PYTORCH_NO_CUDA_MEMORY_CACHING"), flush=True)
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)

    # Graph capture defeats sanitizer instrumentation and crashes under
    # PYTORCH_NO_CUDA_MEMORY_CACHING=1 (job 29522: cudagraph_trees pool
    # check; job 29523: vision cg_consolidated hardcodes torch.compile
    # mode="reduce-overhead" ignoring prefill.cudagraph=False — non-tree
    # cudagraphify_impl then fails "operation not permitted when stream
    # is capturing"). w0 proved prefill/vision outputs bit-identical
    # across installs, so vision="off" (eager) loses no detection power.
    # Trees guard kept as belt-and-braces for any remaining dynamo path.
    import torch._inductor.config as icfg
    icfg.triton.cudagraph_trees = False
    print("triton.cudagraph_trees =", icfg.triton.cudagraph_trees, flush=True)

    # FLOWSPEC_COPY_SPY=1: log every Python-level Tensor.copy_ (ptr/shape/
    # dtype/contiguity) so initcheck's flagged cudaMemcpy SOURCE addresses
    # can be matched back to the exact tensor offline (job 29528: 4000
    # uninit-source errors in exactly 2 buffer groups, stacks all
    # Python-level copy_ under dynamo eval frames — no .py names).
    if os.environ.get("FLOWSPEC_COPY_SPY") == "1":
        _orig_tc = torch.Tensor.copy_
        spy_log = []
        _caller_budget = {}  # shape-sig -> remaining traceback captures

        def _spy_copy(self, src, non_blocking=False):
            try:
                shape = (list(src.shape) if torch.is_tensor(src)
                         else str(src))
                sig = tuple(shape) if isinstance(shape, list) else shape
                entry = {
                    "dst": self.data_ptr(),
                    "dst_shape": list(self.shape),
                    "src": src.data_ptr() if torch.is_tensor(src) else None,
                    "shape": shape,
                    "dtype": str(src.dtype) if torch.is_tensor(src) else None,
                    "contig": (bool(src.is_contiguous())
                               if torch.is_tensor(src) else None)}
                if _caller_budget.get(sig, 3) > 0:
                    _caller_budget[sig] = _caller_budget.get(sig, 3) - 1
                    import traceback as _tb
                    # [:-1] drops ONLY the spy frame itself — [:-2] ate the
                    # real direct caller of copy_ (job 29530 bug: showed the
                    # grandparent velocity:341 instead of the copier).
                    frames = []
                    for fr in _tb.extract_stack()[:-1]:
                        fn = fr.filename
                        if fn:
                            frames.append(f"{fn.split('/')[-1]}:{fr.lineno}")
                        if len(frames) >= 12:
                            break
                    entry["caller"] = list(reversed(frames))
                spy_log.append(entry)
            except Exception:
                pass
            return _orig_tc(self, src, non_blocking)

        torch.Tensor.copy_ = _spy_copy

        def _dump_spy():
            art0 = Path(os.environ.get(
                "FLOWSPEC_ARTIFACTS",
                "/cluster/data/users/yjy/FlowSpec/artifacts")) / "task25h"
            art0.mkdir(parents=True, exist_ok=True)
            (art0 / f"copyspy_{args.tag}.jsonl").write_text(
                "\n".join(json.dumps(r) for r in spy_log))
            print(f"[copyspy] {len(spy_log)} copy_ calls logged", flush=True)

        import atexit
        atexit.register(_dump_spy)

    from p2_multilevel import load_policy
    from run_smolvla import build_batch
    from ai_compiler.autotune_pin import AutotunePin
    from ai_compiler.compiler import execute_plan
    from ai_compiler.plan import CompilePlan
    import task25c_pin_probe as t25c
    t25c.torch = torch

    policy = load_policy()
    obs = {}
    for nm in ("A", "B"):
        gg = torch.Generator().manual_seed(t25c.OBS_SEEDS[nm])
        obs[nm] = build_batch(policy, "cuda", gg, B=1)

    # prefill compile=False (eager): job 29525 crashed in cudagraphify_impl
    # inside a PREFILL graph module (bf16 1x241x960 persistent_reduction —
    # prefix length 241): the prefill region compiles through dynamo
    # mode="reduce-overhead" whose cudagraph wrap ignores prefill.cudagraph
    # =False, and graph capture is illegal under
    # PYTORCH_NO_CUDA_MEMORY_CACHING=1 + the sanitizer. w0 proved prefill
    # outputs bit-identical across installs => eager prefill loses nothing.
    d = {"graph_passes": ["per_request_licm", "fuse_shared_input_linears"],
         "prefill": {"compile": False, "mode": "reduce-overhead",
                     "scope": "prefill", "vision": "off",
                     "kv_clone": False, "cudagraph": False},
         "denoise": {"compile": True, "mode": "max-autotune-no-cudagraphs",
                     "cudagraph": False, "granularity": 1,
                     "cudagraph_scope": "per-unit"},
         "cache": "static_cache", "kernel_tier": "default",
         "source": "rules", "mark_step_begin": True,
         "fp32_precision": "high",
         "vision_batch_cameras": True,
         "attention_qk_dtype": "bf16"}
    plan = CompilePlan.from_dict(d)
    problems = plan.validate()
    print("plan validate:", problems, flush=True)

    table = AutotunePin.load(args.table)
    pin = AutotunePin(table, mode="pin")
    pin.install()
    t0 = time.perf_counter()
    try:
        with torch.inference_mode():
            _s, report, cleanup = execute_plan(
                policy, obs["A"][0], obs["A"][1], plan)
            try:
                out = {}
                for nm in sorted(obs):
                    b, n = obs[nm]
                    o = policy.predict_action_chunk(b, noise=n)
                    out[nm] = t25c._bit_hash(o.cpu())
                print(f"[{args.tag}] predict done "
                      f"{time.perf_counter() - t0:.1f}s hashes={out}",
                      flush=True)
            finally:
                cleanup(); gc.collect(); torch.cuda.empty_cache()
    finally:
        pin.uninstall()
    res = {"tag": args.tag, "hashes": out,
           "no_cuda_memory_caching": os.environ.get(
               "PYTORCH_NO_CUDA_MEMORY_CACHING"),
           "pin_stats": dict(pin.stats)}
    art = Path(os.environ.get(
        "FLOWSPEC_ARTIFACTS", "/cluster/data/users/yjy/FlowSpec/artifacts")
    ) / "task25h"
    art.mkdir(parents=True, exist_ok=True)
    (art / f"run_{args.tag}.json").write_text(json.dumps(res, indent=1))
    print("DONE", args.tag, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())