#!/usr/bin/env python
"""FlowSpec Phase VI Task 2: executable per-op kernel_schedule acceptance experiment.

Two phases (GPU node, flowspec env):

  --phase context : collect the REAL one-shot AI context for the ai-kernel arm and
                    render the exact prompt (ai_strategy.build_context/render_prompt):
                    hardware attrs, region times, historical perf (Task 1.5 results),
                    P1.3 measured kernel verdicts, and a REAL FX op-histogram captured
                    from the denoise step. Writes results/task2_context.json and
                    $FLOWSPEC_ARTIFACTS/task2/prompt_ai_kernel.txt. Then SMOKE-tests
                    the Task 2 executor on GPU: execute_plan with triton_vision +
                    empty schedule must patch the P1.3 winners (selective rule), the
                    patched Triton kernels must actually launch (profiled kernel-name
                    check), and TTIR/PTX evidence must be dumped; also records the
                    REAL runtime M (row counts) hitting each patched shape.

  --phase accept  : the measurement protocol (frozen before measuring). Arms share
                    ONE region spec (the Task 1.5 compiled_unopt config: prefill
                    scope=prefill compiled + denoise reduce-overhead per-unit CG) and
                    differ ONLY in the kernel lever:
                      eager              official path (numerics reference)
                      kernel_default     stock cuBLAS/addmm (kernel_tier=default)
                      kernel_legacy      triton_vision + EMPTY schedule (P1.3 winners,
                                         selective rule == Phase V behavior)
                      + every plan fragment in --plans-dir parsed through the ai-kernel
                        scope mask (file stem -> arm; "_provenance" files are metadata)
                    Per arm: >= --seeds observations; per seed interleaved A,B,A',C
                    (stale gate + numerics vs eager AND vs kernel_default); CUDA-event
                    latency (warmup+iters, p50/p95 per observation); one profiled
                    predict (kernel launches, GEMM-like count, TRITON gemm_kn/gemm_nk
                    launch count + GPU time — proof the patched kernels ran); and for
                    kernel arms, evidence verification (non-empty ttir/ttgir/ptx per
                    patched shape + schedule.json tile == applied tile).
Output: results/task2_kernel_accept_<tag>.json
"""
from __future__ import annotations
import argparse, gc, json, os, re, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import torch
from p2_multilevel import load_policy
from run_smolvla import build_batch
from p6_graph_experiment import _time_predict, _profile_predict, GEMM_RE
from ai_compiler.plan import CompilePlan
from ai_compiler.compiler import execute_plan
from ai_compiler import ai_strategy

ROOT = Path(__file__).resolve().parents[1]
MAX_ABS_GATE = 0.03          # same public correctness gate as P2/Task 1.5
STALE_GATE = 1e-4
TRITON_RE = re.compile(r"gemm_kn|gemm_nk", re.I)   # the two Task-2 Triton kernels


def _artifacts_root():
    return Path(os.environ.get(
        "FLOWSPEC_ARTIFACTS", "/cluster/data/users/yjy/FlowSpec/artifacts"))


def _region_base():
    """The Task 1.5 compiled_unopt region spec — identical across all accept arms so
    ONLY the kernel lever varies (preheader/denoise/CG held constant)."""
    return {"graph_passes": [],
            "prefill": {"compile": True, "mode": "default", "scope": "default"},
            "denoise": {"compile": True, "mode": "reduce-overhead", "cudagraph": True,
                        "granularity": 1, "cudagraph_scope": "per-unit"},
            "cache": "static_cache", "kernel_tier": "default", "source": "rules"}


def _plan(kernel_tier="default", kernel_schedule=None):
    d = _region_base()
    d["kernel_tier"] = kernel_tier
    if kernel_schedule is not None:
        d["kernel_schedule"] = kernel_schedule
    return CompilePlan.from_dict(d)


def _triton_kernel_stats(trace_path):
    """(count, gpu_ms) of gemm_kn/gemm_nk launches in a chrome trace."""
    tr = json.loads(Path(trace_path).read_text())
    events = tr.get("traceEvents", tr) if isinstance(tr, dict) else tr
    ks = [e for e in events if e.get("cat") == "kernel"
          and TRITON_RE.search(e.get("name", ""))]
    return len(ks), round(sum(e.get("dur", 0) for e in ks) / 1000.0, 4)


def _verify_evidence(report, tag):
    """Every patched Linear must have non-empty ttir/ttgir/ptx evidence whose
    schedule.json tile equals the tile actually applied."""
    ksa = report.get("kernel_schedule_applied") or {}
    root = _artifacts_root() / "task2_kernels"
    out = {"evidence_root": str(root), "shapes": []}
    for rec in ksa.get("patched", []):
        name = rec.get("shape_name") or "unknown"
        d = root / name
        files = {}
        for ext in ("ttir", "ttgir", "ptx"):
            p = d / f"kernel.{ext}"
            files[ext] = p.stat().st_size if p.exists() else 0
        sched = None
        sp = d / "schedule.json"
        if sp.exists():
            sched = json.loads(sp.read_text())
        tile_match = None
        if sched and rec.get("tile"):
            sc = sched.get("config", {})
            tile_match = ([sc.get("block_M"), sc.get("block_N"), sc.get("block_K"),
                           sc.get("num_warps"), sc.get("num_stages")] == rec["tile"])
        out["shapes"].append({"shape_name": name, "tile_applied": rec.get("tile"),
                              "source": rec.get("source"),
                              "bytes": files, "tile_match": tile_match})
    out["all_ok"] = all(s["bytes"].get("ttir", 0) > 0 and s["bytes"].get("ptx", 0) > 0
                        and s["tile_match"] for s in out["shapes"]) if out["shapes"] else False
    out["skipped"] = ksa.get("skipped", [])
    return out


# ------------------------------------------------------------------ context phase
def do_context(args):
    assert torch.cuda.is_available(), "GPU node required"
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    policy = load_policy()
    g = torch.Generator().manual_seed(0)
    batch, noise = build_batch(policy, "cuda", g, B=1)
    out = {"protocol": {"phase": "context", "workload": "B=1 steps=10"}}

    # ---- real hardware attrs ---------------------------------------------------
    p = torch.cuda.get_device_properties(0)
    out["hardware"] = {"gpu": torch.cuda.get_device_name(0),
                       "sm": getattr(p, "multi_processor_count", None),
                       "mem_gb": round(p.total_memory / 1e9, 1),
                       "capability": list(torch.cuda.get_device_capability(0)),
                       "dtype": "bfloat16"}

    # ---- REAL FX op-histogram of the denoise step (capture, no passes) ---------
    from ai_compiler.compiler import _capture_ir
    from ai_compiler.passes.static_cache import install_static_cache
    _s, uninstall = install_static_cache(policy.config.num_vlm_layers)
    try:
        with torch.inference_mode():
            gm, pk_by, pv_by = _capture_ir(policy, batch, noise)
        from collections import Counter
        cnt = Counter(str(n.target).rsplit(".", 1)[-1]
                      for n in gm.graph.nodes if n.op == "call_function")
        out["ir"] = {"nodes": len(list(gm.graph.nodes)),
                     "top_ops": cnt.most_common(12), "dtype": "bfloat16"}
        del gm
    finally:
        uninstall()
        torch.cuda.empty_cache()

    # ---- region times: REAL measured values (P1 profile, carried in P2 calib) --
    cal = json.loads((ROOT / "results" / "p2_calibration.json").read_text())
    region = dict(cal.get("region_times_ms", {}))
    region["note"] = "P1 profile_best.json (B=1, 10 steps), carried in p2_calibration"
    # ---- historical perf: REAL Task 1.5 reduce-overhead acceptance ------------
    t15 = json.loads((ROOT / "results" /
                      "p6_graph_experiment_t1acc_ro.json").read_text())
    hist = {name: {"p50_ms": a.get("p50_ms"),
                   "profile": a.get("profile")}
            for name, a in t15.get("arms", {}).items()}

    # ---- shapes: REAL runtime input shapes hitting the hot vision Linears ------
    # (recorded by the smoke run below, then injected into the context)
    shapes = {k: list(v.shape) for k, v in batch.items()
              if isinstance(v, torch.Tensor)}

    ctx = ai_strategy.build_context(out["ir"], shapes, region, out["hardware"], hist)
    baseline = CompilePlan()
    prompt = ai_strategy.render_prompt(ctx, "ai-kernel", baseline)
    out["context"] = ctx
    aroot = _artifacts_root() / "task2"
    aroot.mkdir(parents=True, exist_ok=True)
    (aroot / "prompt_ai_kernel.txt").write_text(prompt)

    # ---- SMOKE: the Task 2 executor on GPU ------------------------------------
    smoke = {"patches": None, "evidence": None, "triton_kernels": None,
             "runtime_m": None, "error": None}
    try:
        import torch.nn as nn
        from torch.profiler import profile, ProfilerActivity
        from ai_compiler.kernel_patch import (load_winning_configs, VISION_SHAPES_NK,
                                              apply_kernel_schedule)
        winners = load_winning_configs()
        # ONE install serves both the recorder predict and the profiled predict
        # (apply_kernel_schedule takes policy.model — the VLAFlowMatching that owns
        # vlm_with_expert; same object execute_plan passes)
        model = policy.model
        rep1 = {}
        n_patched, restore = apply_kernel_schedule(
            model, CompilePlan().kernel_schedule, rep1, winners=winners,
            evidence=True)
        # record the REAL M (rows) hitting each patched shape during one predict
        seen_m = {}
        try:
            for name, mod in policy.model.vlm_with_expert.named_modules():
                if (isinstance(mod, nn.Linear)
                        and (mod.out_features, mod.in_features) in VISION_SHAPES_NK
                        and getattr(mod.forward, "__name__", "") == "fwd"):
                    _orig = mod.forward
                    def _rec(x, _o=_orig, _k=(mod.out_features, mod.in_features)):
                        seen_m[_k] = int(x.reshape(-1, x.shape[-1]).shape[0])
                        return _o(x)
                    mod.forward = _rec
            with torch.inference_mode():
                policy.predict_action_chunk(batch, noise=noise)
            # profiled check while the patch is STILL active: the patched Triton
            # kernels must really launch
            trace = aroot / "smoke_trace.json"
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                with torch.inference_mode():
                    policy.predict_action_chunk(batch, noise=noise)
                torch.cuda.synchronize()
            prof.export_chrome_trace(str(trace))
        finally:
            restore()
        smoke["patches"] = n_patched
        smoke["runtime_m"] = {f"{n}x{k}": v for (n, k), v in seen_m.items()}
        cnt, ms = _triton_kernel_stats(trace)
        smoke["triton_kernels"] = {"launches": cnt, "gpu_ms": ms}
        smoke["evidence"] = _verify_evidence(rep1, "smoke")
        smoke["ok"] = (n_patched == 24 and cnt > 0 and smoke["evidence"]["all_ok"])
    except Exception as e:
        import traceback; traceback.print_exc()
        smoke["error"] = f"{type(e).__name__}: {str(e)[:300]}"
        smoke["ok"] = False
    out["smoke"] = smoke

    op = ROOT / "results" / "task2_context.json"
    op.write_text(json.dumps(out, indent=2))
    print("wrote", op)
    print("smoke:", json.dumps({k: smoke[k] for k in
                                ("patches", "runtime_m", "triton_kernels", "ok",
                                 "error") if k in smoke}))
    print("prompt ->", aroot / "prompt_ai_kernel.txt")


# ------------------------------------------------------------------ accept phase
def do_accept(args):
    assert torch.cuda.is_available(), "GPU node required"
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    policy = load_policy()

    obs = {}
    for s in range(args.seeds):
        for name, off in (("A", 0), ("B", 101), ("C", 202)):
            g = torch.Generator().manual_seed(1000 * s + off)
            obs[(s, name)] = build_batch(policy, "cuda", g, B=1)

    # ---- arms: eager + fixed kernel levers + plan fragments (ai-kernel mask) ---
    arms = [("eager", None),
            ("kernel_default", _plan("default")),
            ("kernel_legacy", _plan("triton_vision"))]
    plans_dir = Path(args.plans_dir)
    if plans_dir.exists():
        for f in sorted(plans_dir.glob("*.json")):
            if f.name.startswith("_"):
                continue                      # provenance/metadata file
            raw = json.loads(f.read_text())
            frag = {k: v for k, v in raw.items() if k != "_provenance"}
            base = _plan()
            arm_plan = ai_strategy.parse_plan(frag, "ai-kernel", base)
            arms.append((f.stem, arm_plan))
            print(f"arm {f.stem}: {json.dumps(arm_plan.kernel_schedule.to_dict())}",
                  flush=True)

    out = {"protocol": {"phase": "accept", "seeds": args.seeds, "iters": args.iters,
                        "warmup": args.warmup, "tag": args.tag,
                        "region": "prefill-scope-prefill(default) + denoise RO per-unit",
                        "sequence": "A,B,A',C per seed",
                        "max_abs_gate": MAX_ABS_GATE, "stale_gate": STALE_GATE,
                        "triton_kernel_regex": TRITON_RE.pattern},
           "arms": {}, "fingerprints": {}}

    t0 = time.perf_counter()
    ref = {}
    try:
        with torch.inference_mode():
            for (s, name), (b, n) in obs.items():
                ref[(s, name)] = policy.predict_action_chunk(b, noise=n).cpu()
        p50, _ = _time_predict(policy, obs[(0, "A")][0], obs[(0, "A")][1],
                               args.iters, args.warmup)
        out["arms"]["eager"] = {"p50_ms": p50,
                                "install_s": round(time.perf_counter() - t0, 2)}
        print(f"[eager] p50={p50}ms", flush=True)
    except Exception as e:
        out["arms"]["eager"] = {"error": f"{type(e).__name__}: {e}"}
        print("[eager] ERROR", e, flush=True)

    trace_dir = _artifacts_root() / "prof" / "task2"
    trace_dir.mkdir(parents=True, exist_ok=True)
    has_eager = "eager" in out["arms"] and "error" not in out["arms"]["eager"]
    baseline_out = {}    # kernel_default outputs for cross-arm numerics

    for arm_name, plan in arms:
        if plan is None:
            continue
        rec = {"fingerprint": plan.execution_fingerprint()}
        out["fingerprints"][arm_name] = rec["fingerprint"]
        t0 = time.perf_counter()
        try:
            _s, report, cleanup = execute_plan(policy, obs[(0, "A")][0],
                                               obs[(0, "A")][1], plan)
            rec["install_s"] = round(time.perf_counter() - t0, 2)
            rec["kernel_report"] = report.get("kernel_tier")
            if "kernel_schedule_applied" in report:
                rec["kernel_schedule_applied"] = report["kernel_schedule_applied"]
            with torch.inference_mode():
                per_seed = []
                worst_ref = worst_stale = worst_base = 0.0
                for s in range(args.seeds):
                    seq_out = {}
                    for rq in ("A", "B", "A2", "C"):
                        key = (s, "A" if rq.startswith("A") else rq)
                        b, n = obs[key]
                        seq_out[rq] = policy.predict_action_chunk(b, noise=n).cpu()
                    stale = round((seq_out["A"].float() - seq_out["A2"].float())
                                  .abs().max().item(), 6)
                    worst_stale = max(worst_stale, stale)
                    r_a = round((seq_out["A"].float() - ref[(s, "A")].float())
                                .abs().max().item(), 6) if has_eager else None
                    r_b = round((seq_out["B"].float() - ref[(s, "B")].float())
                                .abs().max().item(), 6) if has_eager else None
                    r_c = round((seq_out["C"].float() - ref[(s, "C")].float())
                                .abs().max().item(), 6) if has_eager else None
                    if has_eager:
                        worst_ref = max(worst_ref, r_a, r_b or 0, r_c or 0)
                    r_base = None
                    if arm_name == "kernel_default":
                        for rq in ("A", "B", "C"):
                            baseline_out[(s, rq)] = seq_out[rq]
                    elif baseline_out:
                        r_base = round((seq_out["A"].float()
                                        - baseline_out[(s, "A")].float())
                                       .abs().max().item(), 6)
                        worst_base = max(worst_base, r_base)
                    per_seed.append({"seed": s, "stale_max_abs": stale,
                                     "vs_eager_A": r_a, "vs_eager_B": r_b,
                                     "vs_eager_C": r_c, "vs_kernel_default_A": r_base})
                rec["correctness"] = {
                    "worst_stale_max_abs": worst_stale,
                    "worst_vs_eager_max_abs": worst_ref if has_eager else None,
                    "worst_vs_kernel_default_max_abs":
                        (worst_base if arm_name != "kernel_default" else None),
                    "stale_ok": worst_stale <= STALE_GATE,
                    "numerics_ok": (worst_ref <= MAX_ABS_GATE) if has_eager else None,
                    "per_seed": per_seed}
                lat = {}
                for name in ("A", "B", "C"):
                    b, n = obs[(0, name)]
                    p50, raw = _time_predict(policy, b, n, args.iters, args.warmup)
                    lat[name] = {"p50_ms": p50, "raw_ms": raw}
                rec["latency"] = lat
                try:
                    tp = trace_dir / f"{arm_name}_{args.tag}.json"
                    rec["profile"] = _profile_predict(
                        policy, obs[(0, "A")][0], obs[(0, "A")][1], tp)
                    tc, tms = _triton_kernel_stats(tp)
                    rec["profile"]["triton_gemm_launches"] = tc
                    rec["profile"]["triton_gemm_gpu_ms"] = tms
                except Exception as e:
                    rec["profile"] = {"error": f"{type(e).__name__}: {e}"}
                if plan.kernel_tier == "triton_vision":
                    try:
                        rec["evidence"] = _verify_evidence(report, args.tag)
                    except Exception as e:
                        rec["evidence"] = {"error": f"{type(e).__name__}: {e}"}
            cleanup()
            gc.collect(); torch.cuda.empty_cache()
            print(f"[{arm_name}] stale={rec['correctness']['worst_stale_max_abs']} "
                  f"vs_eager={rec['correctness']['worst_vs_eager_max_abs']} "
                  f"vs_default={rec['correctness']['worst_vs_kernel_default_max_abs']} "
                  f"p50A={lat['A']['p50_ms']} "
                  f"triton_gemms={rec['profile'].get('triton_gemm_launches')}",
                  flush=True)
        except Exception as e:
            import traceback; traceback.print_exc()
            rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
            print(f"[{arm_name}] ERROR {rec['error']}", flush=True)
        out["arms"][arm_name] = rec

    op = ROOT / "results" / f"task2_kernel_accept_{args.tag}.json"
    op.parent.mkdir(parents=True, exist_ok=True)
    op.write_text(json.dumps(out, indent=2))
    print("wrote", op)


# ------------------------------------------------------------------ diag phase
def _counter_delta(a, b):
    keys = set(a) | set(b)
    d = {k: b.get(k, 0) - a.get(k, 0) for k in keys}
    return {k: v for k, v in sorted(d.items()) if v != 0}


def _interesting(counters):
    return {k: v for k, v in counters.items()
            if any(t in k for t in ("break", "frame", "graph", "compile", "guard"))}


def do_diag(args):
    """Mechanism diagnosis of the Task 2 accept finding (triton arms 4.4-6.8ms
    slower than stock under compiled prefill, identical GPU work, bit-identical
    outputs):

      Q1: dynamo counters under the ai_kernel arm with COMPILED prefill — if the
          regression is graph breaks around the opaque Triton calls, the break
          counter must be large and grow per call at steady state.
      Q2: the same A/B with EAGER prefill (no dynamo interference), 2 rounds in
          REVERSED arm order (drift control): does the kernel lever win when it
          does not fight the compiler?
    """
    assert torch.cuda.is_available(), "GPU node required"
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    policy = load_policy()
    obs = {}
    for s in range(args.seeds):
        for name, off in (("A", 0), ("B", 101), ("C", 202)):
            g = torch.Generator().manual_seed(1000 * s + off)
            obs[(s, name)] = build_batch(policy, "cuda", g, B=1)

    out = {"protocol": {"phase": "diag", "seeds": args.seeds, "iters": args.iters,
                        "warmup": args.warmup, "tag": args.tag}}
    from p6_graph_experiment import _dynamo_counters

    raw = json.loads((ROOT / "configs" / "task2_plans" / "ai_kernel.json").read_text())
    frag = {k: v for k, v in raw.items() if k != "_provenance"}
    ai_plan = ai_strategy.parse_plan(frag, "ai-kernel",
                                     CompilePlan.from_dict(_region_base()))

    # ---- Q1: dynamo counters, compiled prefill + ai_kernel --------------------
    q1 = {"error": None}
    try:
        _s, report, cleanup = execute_plan(policy, obs[(0, "A")][0],
                                           obs[(0, "A")][1], ai_plan)
        try:
            with torch.inference_mode():
                c0 = _dynamo_counters()
                policy.predict_action_chunk(obs[(0, "A")][0],
                                            noise=obs[(0, "A")][1])   # compiles
                torch.cuda.synchronize()
                c1 = _dynamo_counters()
                for _ in range(5):
                    policy.predict_action_chunk(obs[(0, "A")][0],
                                                noise=obs[(0, "A")][1])
                torch.cuda.synchronize()
                c2 = _dynamo_counters()
            first = _counter_delta(c0, c1)
            steady = _counter_delta(c1, c2)
            q1["first_predict_counters"] = _interesting(first)
            q1["steady_5_predicts_counters"] = _interesting(steady)
            q1["steady_per_call"] = {k: round(v / 5.0, 2)
                                     for k, v in _interesting(steady).items()}
        finally:
            cleanup()
            gc.collect(); torch.cuda.empty_cache()
    except Exception as e:
        import traceback; traceback.print_exc()
        q1["error"] = f"{type(e).__name__}: {str(e)[:300]}"
    out["q1_dynamo_compiled_prefill"] = q1
    print("[q1]", json.dumps(q1.get("steady_per_call") or q1.get("error")), flush=True)

    # ---- Q2: eager-prefill A/B, 2 rounds reversed ------------------------------
    import copy as _copy
    dflt = CompilePlan.from_dict(_region_base())
    ai_eager = _copy.deepcopy(ai_plan)
    ai_eager.prefill.scope = "eager"
    ai_eager.prefill.compile = False
    arms = [("default_eagerprefill", dflt), ("ai_eagerprefill", ai_eager)]
    q2 = {"rounds": [], "error": None}
    try:
        for rnd, order in enumerate([arms, list(reversed(arms))]):
            rrec = {"order": [n for n, _ in order], "arms": {}, "outputs": {}}
            for aname, aplan in order:
                t0 = time.perf_counter()
                _s, report, cleanup = execute_plan(policy, obs[(0, "A")][0],
                                                   obs[(0, "A")][1], aplan)
                rec = {"install_s": round(time.perf_counter() - t0, 2),
                       "kernel_report": report.get("kernel_tier")}
                with torch.inference_mode():
                    worst_stale = 0.0
                    per_seed = []
                    for s in range(args.seeds):
                        seq = {}
                        for rq in ("A", "B", "A2", "C"):
                            key = (s, "A" if rq.startswith("A") else rq)
                            b, n = obs[key]
                            seq[rq] = policy.predict_action_chunk(b, noise=n).cpu()
                            if rq in ("A", "A2"):
                                rrec["outputs"][(aname, s)] = seq[rq]
                        stale = round((seq["A"].float() - seq["A2"].float())
                                      .abs().max().item(), 6)
                        worst_stale = max(worst_stale, stale)
                        per_seed.append({"seed": s, "stale_max_abs": stale})
                    lat = {}
                    for name in ("A", "B", "C"):
                        b, n = obs[(0, name)]
                        p50, raw_ms = _time_predict(policy, b, n, args.iters,
                                                    args.warmup)
                        lat[name] = {"p50_ms": p50, "raw_ms": raw_ms}
                rec["worst_stale_max_abs"] = worst_stale
                rec["per_seed"] = per_seed
                rec["latency"] = lat
                cleanup()
                gc.collect(); torch.cuda.empty_cache()
                rrec["arms"][aname] = rec
                print(f"[q2 r{rnd}] {aname}: p50A={lat['A']['p50_ms']} "
                      f"stale={worst_stale}", flush=True)
            # cross-arm bit-identity within this round
            diffs = {}
            for s in range(args.seeds):
                o1 = rrec["outputs"].get((arms[0][0], s))
                o2 = rrec["outputs"].get((arms[1][0], s))
                if o1 is not None and o2 is not None:
                    diffs[f"seed{s}"] = round((o1.float() - o2.float())
                                              .abs().max().item(), 6)
            rrec["cross_arm_max_abs"] = diffs
            rrec["worst_cross_arm_max_abs"] = max(diffs.values()) if diffs else None
            rrec.pop("outputs")
            q2["rounds"].append(rrec)
    except Exception as e:
        import traceback; traceback.print_exc()
        q2["error"] = f"{type(e).__name__}: {str(e)[:300]}"
    out["q2_eager_prefill_ab"] = q2

    op = ROOT / "results" / f"task2_kernel_diag_{args.tag}.json"
    op.write_text(json.dumps(out, indent=2))
    print("wrote", op)


def do_micro(args):
    """Resolve the t2acc-vs-diag contradiction with direct measurement:
      Q3a: on REAL captured vision-tower activations, is gemm_kn (ai_kernel cfg)
           bit-identical to F.linear/addmm, or reassociation-level different?
      Q3b: during one eager predict with the patch installed, does each patched
           Linear take the Triton path or the F.linear fallback? (path counter)
      Q3c: isolated Triton launch overhead — 200 back-to-back gemm_kn launches at
           the mlp_up winner config: wall-clock per launch (CPU dispatch cost) vs
           CUDA-event GPU time. If ~140us/launch, 72 launches explain the +10ms.
    """
    assert torch.cuda.is_available(), "GPU node required"
    import torch.nn as nn
    import torch.nn.functional as F
    import triton
    from ai_compiler.kernel_patch import (VISION_SHAPES_NK, load_winning_configs,
                                          apply_kernel_schedule, resolve_kernel_config,
                                          _NK_TO_SHAPE)
    from ai_compiler.triton_kernels import gemm_kn
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    policy = load_policy()
    g = torch.Generator().manual_seed(0)
    batch, noise = build_batch(policy, "cuda", g, B=1)
    model = policy.model
    out = {"protocol": {"phase": "micro"}}

    # ---- capture REAL activations hitting the hot Linears (one eager predict) --
    # keyed by MODULE (12 vision layers share shapes but have distinct weights)
    cap = {}
    hooks = []
    for name, mod in model.vlm_with_expert.named_modules():
        if (isinstance(mod, nn.Linear)
                and (mod.out_features, mod.in_features) in VISION_SHAPES_NK):
            def hk(m, inp, _n=name, _m=mod):
                cap.setdefault(_n, (inp[0].detach().clone(), _m))
            hooks.append(mod.register_forward_pre_hook(hk))
    with torch.inference_mode():
        policy.predict_action_chunk(batch, noise=noise)
    for h in hooks:
        h.remove()
    out["captured_shapes"] = {n: list(x.shape) for n, (x, _) in cap.items()}

    # ---- Q3a: bit-identity on real activations (ai_kernel schedule) -----------
    raw = json.loads((ROOT / "configs" / "task2_plans" / "ai_kernel.json").read_text())
    sched = ai_strategy.parse_plan(
        {k: v for k, v in raw.items() if k != "_provenance"}, "ai-kernel",
        CompilePlan()).kernel_schedule
    winners = load_winning_configs()
    q3a = []
    for mod_name, (x, mod) in sorted(cap.items()):
        N, K = mod.out_features, mod.in_features
        entry = {"module": mod_name, "shape": f"{N}x{K}", "x_shape": list(x.shape),
                 "x_dtype": str(x.dtype), "x_contig": bool(x.is_contiguous())}
        cfg, source, skip = resolve_kernel_config(sched, winners, N, K)
        if cfg is None:
            entry["decision"] = f"skip: {skip} (source={source})"
            q3a.append(entry); continue
        with torch.inference_mode():
            y_ref = F.linear(x, mod.weight, mod.bias)
            Wt = mod.weight.detach().t().contiguous()
            x2 = x.reshape(-1, K)
            M = x2.shape[0]
            out_t = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
            grid = (triton.cdiv(M, cfg["block_M"]), triton.cdiv(N, cfg["block_N"]))
            gemm_kn[grid](x2, Wt, out_t, mod.bias.detach() if mod.bias is not None else x2,
                          M, N, K, x2.stride(0), x2.stride(1),
                          Wt.stride(0), Wt.stride(1), out_t.stride(0), out_t.stride(1),
                          HAS_BIAS=mod.bias is not None,
                          BLOCK_M=cfg["block_M"], BLOCK_N=cfg["block_N"],
                          BLOCK_K=cfg["block_K"],
                          num_warps=cfg["num_warps"], num_stages=cfg["num_stages"])
            y_tri = out_t.reshape(*x.shape[:-1], N)
            bit_id = bool((y_ref == y_tri).all())
            entry.update({"cfg": [cfg["block_M"], cfg["block_N"], cfg["block_K"],
                                  cfg["num_warps"], cfg["num_stages"]],
                          "bit_identical": bit_id,
                          "max_abs_diff": round((y_ref.float() - y_tri.float())
                                                .abs().max().item(), 6)})
        q3a.append(entry)
    out["q3a_bit_identity_real_activations"] = q3a
    print("[q3a]", json.dumps(q3a[:4]), flush=True)

    # ---- Q3b: triton-vs-fallback path counter during one eager predict --------
    rep = {}
    n_patched, restore = apply_kernel_schedule(
        model, sched, rep, winners=winners, evidence=False)
    counts = {"triton": 0, "fallback": 0}
    saved = []
    try:
        for name, mod in model.vlm_with_expert.named_modules():
            if isinstance(mod, nn.Linear) and getattr(mod.forward, "__name__", "") == "fwd":
                inner = mod.forward
                def mk(_inner):
                    def f(x, *a, **kw):
                        # mirror the patched guard exactly (Wt is always contiguous
                        # bf16 by construction), so the counter attributes the path
                        # the real closure will take
                        counts["triton" if (x.dtype is torch.bfloat16
                                            and x.is_contiguous())
                               else "fallback"] += 1
                        return _inner(x, *a, **kw)
                    return f
                saved.append((mod, mod.forward))
                mod.forward = mk(inner)
        with torch.inference_mode():
            policy.predict_action_chunk(batch, noise=noise)
    finally:
        for mod, orig in saved:
            mod.forward = orig
        restore()
    out["q3b_path_counts"] = {"patched": n_patched, **counts}
    print("[q3b]", json.dumps(out["q3b_path_counts"]), flush=True)

    # ---- Q3c: isolated Triton launch overhead (mlp_up winner cfg, M=1024) -----
    N, K, M = 3072, 768, 1024
    bm, bn, bk, nw, ns = winners[(N, K)]["config"]
    A = torch.zeros(M, K, dtype=torch.bfloat16, device="cuda")
    Wt = torch.zeros(K, N, dtype=torch.bfloat16, device="cuda")
    C = torch.empty(M, N, dtype=torch.bfloat16, device="cuda")
    bias = torch.zeros(N, dtype=torch.bfloat16, device="cuda")
    grid = (triton.cdiv(M, bm), triton.cdiv(N, bn))
    def launch():
        gemm_kn[grid](A, Wt, C, bias, M, N, K, A.stride(0), A.stride(1),
                      Wt.stride(0), Wt.stride(1), C.stride(0), C.stride(1),
                      HAS_BIAS=True, BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk,
                      num_warps=nw, num_stages=ns)
    with torch.inference_mode():
        for _ in range(10):
            launch()                      # JIT + warm
        torch.cuda.synchronize()
        iters = 200
        t0 = time.perf_counter()
        for _ in range(iters):
            launch()
        torch.cuda.synchronize()
        wall = (time.perf_counter() - t0) / iters * 1000.0
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record()
        for _ in range(iters):
            launch()
        e.record()
        torch.cuda.synchronize()
        gpu = s.elapsed_time(e) / iters
    out["q3c_launch_overhead"] = {
        "cfg": [bm, bn, bk, nw, ns], "M": M, "iters": iters,
        "wall_ms_per_launch": round(wall, 4), "gpu_ms_per_launch": round(gpu, 4),
        "projected_72_launch_wall_ms": round(wall * 72, 3)}
    print("[q3c]", json.dumps(out["q3c_launch_overhead"]), flush=True)

    op = ROOT / "results" / f"task2_kernel_micro_{args.tag}.json"
    op.write_text(json.dumps(out, indent=2))
    print("wrote", op)


def do_paired(args):
    """Paired interleaved re-test of the t2acc regression claim (triton arms
    +4.4-6.8ms slower than stock under the shared compiled region).

    t2acc ran arms SEQUENTIALLY in one job; legacy and ai_kernel are behaviorally
    IDENTICAL (same 24 patches, same configs, attn_proj stock in both) yet differed
    by 2.4ms — so the within-job noise floor is ~2-3ms and the sequential-arm
    regression needs a paired design. Here: R rounds, arm order ROTATED per round,
    per round per arm 4 seeds x A,B,A',C numerics + latency. The legacy-vs-ai
    within-round spread calibrates the noise; default-vs-triton paired diffs are
    reported per round and as a median across rounds."""
    assert torch.cuda.is_available(), "GPU node required"
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    policy = load_policy()
    seeds, rounds = args.seeds, args.rounds
    obs = {}
    for s in range(seeds):
        for name, off in (("A", 0), ("B", 101), ("C", 202)):
            g = torch.Generator().manual_seed(1000 * s + off)
            obs[(s, name)] = build_batch(policy, "cuda", g, B=1)

    ai_raw = json.loads((ROOT / "configs" / "task2_plans" / "ai_kernel.json").read_text())
    ai_plan = ai_strategy.parse_plan(
        {k: v for k, v in ai_raw.items() if k != "_provenance"}, "ai-kernel",
        CompilePlan.from_dict(_region_base()))
    arm_defs = [("kernel_default", _plan("default")),
                ("kernel_legacy", _plan("triton_vision")),
                ("ai_kernel", ai_plan)]
    names = [n for n, _ in arm_defs]
    plan_of = dict(arm_defs)

    out = {"protocol": {"phase": "paired", "seeds": seeds, "rounds": rounds,
                        "iters": args.iters, "warmup": args.warmup,
                        "design": "arm order rotated per round; legacy==ai behaviorally "
                                  "(noise calibration pair)",
                        "region": "prefill-scope-prefill(default) + denoise RO per-unit"},
           "rounds": [], "analysis": {}}

    for rnd in range(rounds):
        order = names[rnd % 3:] + names[:rnd % 3]     # rotate
        rrec = {"order": order, "arms": {}}
        for aname in order:
            plan = plan_of[aname]
            t0 = time.perf_counter()
            _s, report, cleanup = execute_plan(policy, obs[(0, "A")][0],
                                               obs[(0, "A")][1], plan)
            rec = {"install_s": round(time.perf_counter() - t0, 2),
                   "regions": report.get("regions", {}),
                   "kernel_report": report.get("kernel_tier"),
                   "fingerprint": plan.execution_fingerprint()}
            try:
                with torch.inference_mode():
                    worst_stale = 0.0
                    for s in range(seeds):
                        seq = {}
                        for rq in ("A", "B", "A2", "C"):
                            key = (s, "A" if rq.startswith("A") else rq)
                            b, n = obs[key]
                            seq[rq] = policy.predict_action_chunk(b, noise=n)
                        worst_stale = max(worst_stale, round(
                            (seq["A"].float() - seq["A2"].float()).abs().max().item(), 6))
                    rec["worst_stale_max_abs"] = worst_stale
                    lat = {}
                    for oname in ("A", "B", "C"):
                        b, n = obs[(0, oname)]
                        p50, raw = _time_predict(policy, b, n, args.iters, args.warmup)
                        lat[oname] = {"p50_ms": p50, "raw_ms": raw}
                    rec["latency"] = lat
            except Exception as e:
                rec["error"] = f"{type(e).__name__}: {str(e)[:200]}"
            cleanup()
            gc.collect(); torch.cuda.empty_cache()
            rrec["arms"][aname] = rec
            print(f"[paired r{rnd}] {aname:16s} p50A="
                  f"{rec['latency']['A']['p50_ms'] if 'latency' in rec else 'ERR'} "
                  f"stale={rec.get('worst_stale_max_abs')}", flush=True)
        out["rounds"].append(rrec)

    # ---- analysis: per-round paired diffs vs kernel_default + noise calibration
    ana = {"paired_diff_vs_default_ms": {}, "noise_calibration_legacy_vs_ai_ms": []}
    for ri, rrec in enumerate(out["rounds"]):
        rrec["round_index"] = ri
        base = rrec["arms"].get("kernel_default", {}).get("latency", {}).get("A", {}).get("p50_ms")
        for aname in ("kernel_legacy", "ai_kernel"):
            v = rrec["arms"].get(aname, {}).get("latency", {}).get("A", {}).get("p50_ms")
            if base is not None and v is not None:
                ana["paired_diff_vs_default_ms"].setdefault(aname, []).append(round(v - base, 3))
        lv = rrec["arms"].get("kernel_legacy", {}).get("latency", {}).get("A", {}).get("p50_ms")
        av = rrec["arms"].get("ai_kernel", {}).get("latency", {}).get("A", {}).get("p50_ms")
        if lv is not None and av is not None:
            ana["noise_calibration_legacy_vs_ai_ms"].append(round(av - lv, 3))
    import statistics as _st
    ana["summary"] = {
        k: {"values": v, "median": round(_st.median(v), 3)}
        for k, v in ana["paired_diff_vs_default_ms"].items()}
    ana["noise_summary"] = {
        "values": ana["noise_calibration_legacy_vs_ai_ms"],
        "median_abs": round(_st.median([abs(x) for x in
                                        ana["noise_calibration_legacy_vs_ai_ms"]]), 3)
        if ana["noise_calibration_legacy_vs_ai_ms"] else None}
    out["analysis"] = ana

    op = ROOT / "results" / f"task2_kernel_paired_{args.tag}.json"
    op.write_text(json.dumps(out, indent=2))
    print("wrote", op)
    print("analysis:", json.dumps(ana["summary"]), json.dumps(ana["noise_summary"]))


def do_task3(args):
    """Phase VI Task 3: full-loop CUDA-graph capture of the denoise region.

    Tests the mandated direction (fix the 'GPU work down, wall-clock up' overhead
    via region partitioning + full denoise-loop CUDA Graph capture) under the
    Task 1.5 paired protocol. Arms (paired rounds, rotated order; kernel_tier
    held at default everywhere so ONLY the region lever varies):
      perunit_unopt    Task 1.5 compiled_unopt reference (denoise RO per-unit)
      fullloop_unopt   denoise cudagraph_scope=full-loop (chunk_euler G=num_steps)
      licm_perunit     per_request_licm(hoist) + per-unit (t1acc licm_full arm)
      licm_fullloop    per_request_licm + full-loop — the preheader/explicit-input
                       design under whole-loop capture (recompile risk: the LICM
                       request-state identity check + eager pre_gm calls are traced)
    Per arm-round: 8 seeds x A,B,A',C — stale + vs eager + DYNAMO COMPILE-COUNTER
    deltas for requests 2-4 (same-graph reuse; a per-request recompile would show
    here and would NOT show in same-request latency timing). report["regions"]
    recorded per arm so the ACTUAL installed scope is auditable (Q2 lesson)."""
    assert torch.cuda.is_available(), "GPU node required"
    from p6_graph_experiment import _dynamo_counters
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    policy = load_policy()
    seeds, rounds = args.seeds, args.rounds
    obs = {}
    for s in range(seeds):
        for name, off in (("A", 0), ("B", 101), ("C", 202)):
            g = torch.Generator().manual_seed(1000 * s + off)
            obs[(s, name)] = build_batch(policy, "cuda", g, B=1)

    def _t3_plan(cg_scope, licm=False):
        d = _region_base()
        d["denoise"]["cudagraph_scope"] = cg_scope
        if licm:
            d["graph_passes"] = ["per_request_licm"]
            d["licm"] = {"hoist_chains": True}
        return CompilePlan.from_dict(d)

    arm_defs = [("perunit_unopt", _t3_plan("per-unit")),
                ("fullloop_unopt", _t3_plan("full-loop")),
                ("licm_perunit", _t3_plan("per-unit", licm=True)),
                ("licm_fullloop", _t3_plan("full-loop", licm=True))]
    names = [n for n, _ in arm_defs]
    plan_of = dict(arm_defs)
    out = {"protocol": {"phase": "task3", "seeds": seeds, "rounds": rounds,
                        "iters": args.iters, "warmup": args.warmup,
                        "design": "paired rounds, rotated arm order; kernel_tier=default "
                                  "everywhere; compile-counter deltas for requests 2-4",
                        "region_base": _region_base()},
           "eager_ref": {}, "rounds": [], "analysis": {}}

    # ---- eager numerics reference (no transforms; one p50 for context) ---------
    ref = {}
    try:
        with torch.inference_mode():
            for (s, name), (b, n) in obs.items():
                ref[(s, name)] = policy.predict_action_chunk(b, noise=n).cpu()
            p50, _ = _time_predict(policy, obs[(0, "A")][0], obs[(0, "A")][1],
                                   args.iters, args.warmup)
        out["eager_ref"] = {"p50_ms": p50, "ok": True}
        print(f"[eager] p50={p50}ms", flush=True)
    except Exception as e:
        out["eager_ref"] = {"error": f"{type(e).__name__}: {e}"}
        ref = {}
        print("[eager] ERROR", e, flush=True)

    for rnd in range(rounds):
        order = names[rnd % len(names):] + names[:rnd % len(names)]
        rrec = {"order": order, "arms": {}}
        for aname in order:
            plan = plan_of[aname]
            t0 = time.perf_counter()
            _s, report, cleanup = execute_plan(policy, obs[(0, "A")][0],
                                               obs[(0, "A")][1], plan)
            rec = {"install_s": round(time.perf_counter() - t0, 2),
                   "fingerprint": plan.execution_fingerprint(),
                   "regions_installed": report.get("regions", {}),
                   "passes": report.get("passes", [])}
            try:
                with torch.inference_mode():
                    worst_stale = worst_ref = 0.0
                    worst_recompile = 0
                    per_seed = []
                    for s in range(seeds):
                        seq = {}
                        c_a = None
                        for rq in ("A", "B", "A2", "C"):
                            key = (s, "A" if rq.startswith("A") else rq)
                            b, n = obs[key]
                            seq[rq] = policy.predict_action_chunk(b, noise=n).cpu()
                            if rq == "A":
                                # counter baseline AFTER request A: the reuse probe
                                # must only see requests 2-4 (request 1 legitimately
                                # compiles; counting it made every arm look non-reused)
                                c_a = _dynamo_counters()
                        c1 = _dynamo_counters()
                        stale = round((seq["A"].float() - seq["A2"].float())
                                      .abs().max().item(), 6)
                        r_a = round((seq["A"].float() - ref[(s, "A")].float())
                                    .abs().max().item(), 6) if ref else None
                        # requests 2-4 compile deltas (same-graph reuse probe)
                        later = sum(
                            v for k, v in _counter_delta(c_a, c1).items()
                            if k in ("frames.ok", "frames.total",
                                     "stats.unique_graphs", "aot_autograd.ok"))
                        worst_stale = max(worst_stale, stale)
                        if r_a is not None:
                            worst_ref = max(worst_ref, r_a)
                        worst_recompile = max(worst_recompile, later)
                        per_seed.append({"seed": s, "stale_max_abs": stale,
                                         "vs_eager_A": r_a,
                                         "req2_4_compile_delta": later})
                    lat = {}
                    for oname in ("A", "B", "C"):
                        b, n = obs[(0, oname)]
                        p50, raw = _time_predict(policy, b, n, args.iters,
                                                 args.warmup)
                        lat[oname] = {"p50_ms": p50, "raw_ms": raw}
                rec.update({"worst_stale_max_abs": worst_stale,
                            "worst_vs_eager_max_abs": worst_ref if ref else None,
                            "max_req2_4_compile_delta": worst_recompile,
                            "same_graph_reuse_ok": worst_recompile == 0,
                            "per_seed": per_seed, "latency": lat})
            except Exception as e:
                import traceback; traceback.print_exc()
                rec["error"] = f"{type(e).__name__}: {str(e)[:200]}"
            cleanup()
            gc.collect(); torch.cuda.empty_cache()
            rrec["arms"][aname] = rec
            print(f"[task3 r{rnd}] {aname:16s} p50A="
                  f"{rec['latency']['A']['p50_ms'] if 'latency' in rec else 'ERR'} "
                  f"stale={rec.get('worst_stale_max_abs')} "
                  f"reuse_ok={rec.get('same_graph_reuse_ok')}", flush=True)
        out["rounds"].append(rrec)

    # ---- analysis: paired diffs vs perunit_unopt + reuse/stale summary ---------
    ana = {"paired_diff_vs_perunit_ms": {}, "arms_summary": {}}
    for aname in names:
        vals = []
        for rrec in out["rounds"]:
            base = rrec["arms"].get("perunit_unopt", {}).get("latency", {}).get("A", {}).get("p50_ms")
            v = rrec["arms"].get(aname, {}).get("latency", {}).get("A", {}).get("p50_ms")
            if base is not None and v is not None:
                vals.append(round(v - base, 3))
        if aname != "perunit_unopt":
            ana["paired_diff_vs_perunit_ms"][aname] = vals
        summ = {"p50A_per_round": [], "stale": None, "vs_eager": None,
                "reuse_ok": None}
        for rrec in out["rounds"]:
            a = rrec["arms"].get(aname, {})
            lat = a.get("latency", {}).get("A", {}).get("p50_ms")
            if lat is not None:
                summ["p50A_per_round"].append(lat)
            summ["stale"] = a.get("worst_stale_max_abs")
            summ["vs_eager"] = a.get("worst_vs_eager_max_abs")
            summ["reuse_ok"] = a.get("same_graph_reuse_ok")
        ana["arms_summary"][aname] = summ
    import statistics as _st
    ana["medians"] = {k: round(_st.median(v), 3)
                      for k, v in ana["paired_diff_vs_perunit_ms"].items() if v}
    ana["error_arms"] = {aname: [r["arms"].get(aname, {}).get("error")
                                 for r in out["rounds"]
                                 if r["arms"].get(aname, {}).get("error")]
                         for aname in names}
    ana["error_arms"] = {k: v for k, v in ana["error_arms"].items() if v}
    out["analysis"] = ana

    op = ROOT / "results" / f"task3_fullloop_{args.tag}.json"
    op.write_text(json.dumps(out, indent=2))
    print("wrote", op)
    print("analysis:", json.dumps({"medians": ana["medians"],
                                   "diffs": ana["paired_diff_vs_perunit_ms"]}))


def do_prefillcg(args):
    """Phase VI Task 4: CUDA-graph the PREFILL region.

    Task 2 pinned the kernel lever's +2.0-2.5ms regression to in-context CPU
    dispatch of the 72 Triton launches (not GPU work, not graph breaks). If the
    prefill region itself is captured (torch.compile mode=reduce-overhead ->
    cudagraph_trees), those launches replay from a graph and the AI kernel
    plan's measured GPU savings (~0.3ms) could turn net-positive.
    Arms (paired rounds, rotated order; denoise per-unit CG + static_cache held
    constant everywhere; ONLY prefill mode / kernel lever vary):
      base_default   prefill mode=default    + kernel_default  (Task 2/3 ref)
      base_cg        prefill reduce-overhead + kernel_default
      base_cg_dup    IDENTICAL plan to base_cg (noise-calibration pair)
      ai_default     prefill mode=default    + AI kernel plan  (reproduces Task 2)
      ai_cg          prefill reduce-overhead + AI kernel plan  (decisive arm)
    Per arm-round: 8 seeds x A,B,A',C stale/vs-eager + post-A compile-counter
    deltas for requests 2-4 (prefill graph reuse across requests) + regions
    audit (Q2 lesson)."""
    assert torch.cuda.is_available(), "GPU node required"
    from p6_graph_experiment import _dynamo_counters
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    policy = load_policy()
    seeds, rounds = args.seeds, args.rounds
    obs = {}
    for s in range(seeds):
        for name, off in (("A", 0), ("B", 101), ("C", 202)):
            g = torch.Generator().manual_seed(1000 * s + off)
            obs[(s, name)] = build_batch(policy, "cuda", g, B=1)

    def _base(prefill_mode):
        d = _region_base()
        d["prefill"]["mode"] = prefill_mode
        return CompilePlan.from_dict(d)

    ai_raw = json.loads((ROOT / "configs" / "task2_plans" / "ai_kernel.json").read_text())
    frag = {k: v for k, v in ai_raw.items() if k != "_provenance"}
    arm_defs = [("base_default", _plan("default")),
                ("base_cg", _base("reduce-overhead")),
                ("base_cg_dup", _base("reduce-overhead")),
                ("ai_default", ai_strategy.parse_plan(
                    frag, "ai-kernel", _base("default"))),
                ("ai_cg", ai_strategy.parse_plan(
                    frag, "ai-kernel", _base("reduce-overhead")))]
    names = [n for n, _ in arm_defs]
    plan_of = dict(arm_defs)
    out = {"protocol": {"phase": "prefillcg", "seeds": seeds, "rounds": rounds,
                        "iters": args.iters, "warmup": args.warmup,
                        "design": "paired rounds, rotated arm order; base_cg_dup is "
                                  "a behaviorally-identical noise pair; denoise "
                                  "per-unit CG + static_cache constant everywhere; "
                                  "compile-counter deltas for requests 2-4",
                        "region_base": _region_base()},
           "eager_ref": {}, "rounds": [], "analysis": {}}

    ref = {}
    try:
        with torch.inference_mode():
            for (s, name), (b, n) in obs.items():
                ref[(s, name)] = policy.predict_action_chunk(b, noise=n).cpu()
            p50, _ = _time_predict(policy, obs[(0, "A")][0], obs[(0, "A")][1],
                                   args.iters, args.warmup)
        out["eager_ref"] = {"p50_ms": p50, "ok": True}
        print(f"[eager] p50={p50}ms", flush=True)
    except Exception as e:
        out["eager_ref"] = {"error": f"{type(e).__name__}: {e}"}
        ref = {}
        print("[eager] ERROR", e, flush=True)

    for rnd in range(rounds):
        order = names[rnd % len(names):] + names[:rnd % len(names)]
        rrec = {"order": order, "arms": {}}
        for aname in order:
            plan = plan_of[aname]
            t0 = time.perf_counter()
            _s, report, cleanup = execute_plan(policy, obs[(0, "A")][0],
                                               obs[(0, "A")][1], plan)
            rec = {"install_s": round(time.perf_counter() - t0, 2),
                   "fingerprint": plan.execution_fingerprint(),
                   "regions_installed": report.get("regions", {}),
                   "passes": report.get("passes", [])}
            try:
                with torch.inference_mode():
                    worst_stale = worst_ref = 0.0
                    worst_recompile = 0
                    per_seed = []
                    for s in range(seeds):
                        seq = {}
                        c_a = None
                        for rq in ("A", "B", "A2", "C"):
                            key = (s, "A" if rq.startswith("A") else rq)
                            b, n = obs[key]
                            seq[rq] = policy.predict_action_chunk(b, noise=n).cpu()
                            if rq == "A":
                                # counter baseline AFTER request A: the reuse
                                # probe must only see requests 2-4 (request 1
                                # legitimately compiles)
                                c_a = _dynamo_counters()
                        c1 = _dynamo_counters()
                        stale = round((seq["A"].float() - seq["A2"].float())
                                      .abs().max().item(), 6)
                        r_a = round((seq["A"].float() - ref[(s, "A")].float())
                                    .abs().max().item(), 6) if ref else None
                        later = sum(
                            v for k, v in _counter_delta(c_a, c1).items()
                            if k in ("frames.ok", "frames.total",
                                     "stats.unique_graphs", "aot_autograd.ok"))
                        worst_stale = max(worst_stale, stale)
                        if r_a is not None:
                            worst_ref = max(worst_ref, r_a)
                        worst_recompile = max(worst_recompile, later)
                        per_seed.append({"seed": s, "stale_max_abs": stale,
                                         "vs_eager_A": r_a,
                                         "req2_4_compile_delta": later})
                    lat = {}
                    for oname in ("A", "B", "C"):
                        b, n = obs[(0, oname)]
                        p50, raw = _time_predict(policy, b, n, args.iters,
                                                 args.warmup)
                        lat[oname] = {"p50_ms": p50, "raw_ms": raw}
                rec.update({"worst_stale_max_abs": worst_stale,
                            "worst_vs_eager_max_abs": worst_ref if ref else None,
                            "max_req2_4_compile_delta": worst_recompile,
                            "same_graph_reuse_ok": worst_recompile == 0,
                            "per_seed": per_seed, "latency": lat})
            except Exception as e:
                import traceback; traceback.print_exc()
                rec["error"] = f"{type(e).__name__}: {str(e)[:200]}"
            cleanup()
            gc.collect(); torch.cuda.empty_cache()
            rrec["arms"][aname] = rec
            print(f"[t4 r{rnd}] {aname:14s} p50A="
                  f"{rec['latency']['A']['p50_ms'] if 'latency' in rec else 'ERR'} "
                  f"stale={rec.get('worst_stale_max_abs')} "
                  f"reuse_ok={rec.get('same_graph_reuse_ok')}", flush=True)
        out["rounds"].append(rrec)

    # ---- analysis: paired diffs vs base_default + noise pair -------------------
    REF = "base_default"
    ana = {"paired_diff_vs_base_default_ms": {}, "arms_summary": {}}
    for aname in names:
        vals = []
        for rrec in out["rounds"]:
            base = rrec["arms"].get(REF, {}).get("latency", {}).get("A", {}).get("p50_ms")
            v = rrec["arms"].get(aname, {}).get("latency", {}).get("A", {}).get("p50_ms")
            if base is not None and v is not None:
                vals.append(round(v - base, 3))
        if aname != REF:
            ana["paired_diff_vs_base_default_ms"][aname] = vals
        summ = {"p50A_per_round": [], "stale": None, "vs_eager": None,
                "reuse_ok": None, "install_s_per_round": []}
        for rrec in out["rounds"]:
            a = rrec["arms"].get(aname, {})
            lat = a.get("latency", {}).get("A", {}).get("p50_ms")
            if lat is not None:
                summ["p50A_per_round"].append(lat)
            summ["stale"] = a.get("worst_stale_max_abs")
            summ["vs_eager"] = a.get("worst_vs_eager_max_abs")
            summ["reuse_ok"] = a.get("same_graph_reuse_ok")
            if a.get("install_s") is not None:
                summ["install_s_per_round"].append(a["install_s"])
        ana["arms_summary"][aname] = summ
    import statistics as _st
    ana["medians"] = {k: round(_st.median(v), 3)
                      for k, v in ana["paired_diff_vs_base_default_ms"].items() if v}
    noise = ana["paired_diff_vs_base_default_ms"].get("base_cg_dup", [])
    ana["noise_calibration"] = {"values": noise,
                                "median_ms": round(_st.median(noise), 3)
                                if noise else None}
    ana["error_arms"] = {aname: [r["arms"].get(aname, {}).get("error")
                                 for r in out["rounds"]
                                 if r["arms"].get(aname, {}).get("error")]
                         for aname in names}
    ana["error_arms"] = {k: v for k, v in ana["error_arms"].items() if v}
    out["analysis"] = ana

    op = ROOT / "results" / f"task4_prefillcg_{args.tag}.json"
    op.write_text(json.dumps(out, indent=2))
    print("wrote", op)
    print("analysis:", json.dumps({"medians": ana["medians"],
                                   "noise": ana["noise_calibration"]}))


def do_fullscope(args):
    """Phase VI Task 5: capture the VISION TOWER (embed_prefix) in a CUDA graph.

    Task 4b finding: the kernel lever stayed +2.33ms under prefill CG because the
    patched vision Linears run inside embed_prefix (via vlm_with_expert.embed_image,
    modeling_smolvla.py:632), which scope="prefill" does NOT compile — so the Triton
    launches stay eager and their CPU dispatch survives. scope="full" compiles BOTH
    embed_prefix and vlm_with_expert.forward (reduce-overhead), which should capture
    the Triton launches into a graph and eliminate that dispatch — the decisive test
    of whether the AI kernel lever can turn net-positive once fully captured.
    Arms (paired rounds, rotated; denoise per-unit CG + static_cache constant):
      pref_base   scope=prefill + reduce-overhead + cuBLAS  (Task 4b best ref ~28.0ms)
      full_base   scope=full     + reduce-overhead + cuBLAS
      full_ai     scope=full     + reduce-overhead + AI Triton kernel (decisive)
      full_dup    IDENTICAL plan to full_base (noise-calibration pair)
    Key post-hoc comparison: full_ai - full_base = kernel-lever cost when BOTH are
    captured (vs Task 2/4's ~+2.3ms when the Triton launches were eager).
    Risk probe: scope=full also makes embed_prefix's output (prefix_embs) a CG output
    consumed by the vlm-forward CG region — may trip the same cudagraph_trees
    cross-region check the KV cache did; per-arm error capture will show it."""
    assert torch.cuda.is_available(), "GPU node required"
    from p6_graph_experiment import _dynamo_counters
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    policy = load_policy()
    seeds, rounds = args.seeds, args.rounds
    obs = {}
    for s in range(seeds):
        for name, off in (("A", 0), ("B", 101), ("C", 202)):
            g = torch.Generator().manual_seed(1000 * s + off)
            obs[(s, name)] = build_batch(policy, "cuda", g, B=1)

    def _bs(scope, mode="reduce-overhead"):
        d = _region_base()
        d["prefill"]["scope"] = scope
        d["prefill"]["mode"] = mode
        return CompilePlan.from_dict(d)

    ai_raw = json.loads((ROOT / "configs" / "task2_plans" / "ai_kernel.json").read_text())
    frag = {k: v for k, v in ai_raw.items() if k != "_provenance"}
    arm_defs = [("pref_base", _bs("prefill")),
                ("full_base", _bs("full")),
                ("full_ai", ai_strategy.parse_plan(frag, "ai-kernel", _bs("full"))),
                ("full_dup", _bs("full"))]
    names = [n for n, _ in arm_defs]
    plan_of = dict(arm_defs)
    out = {"protocol": {"phase": "task5_fullscope", "seeds": seeds, "rounds": rounds,
                        "iters": args.iters, "warmup": args.warmup,
                        "design": "paired rounds, rotated arm order; full_dup is a "
                                  "behaviorally-identical noise pair; denoise per-unit "
                                  "CG + static_cache constant; scope=full compiles "
                                  "embed_prefix + vlm forward (reduce-overhead)",
                        "region_base": _region_base()},
           "eager_ref": {}, "rounds": [], "analysis": {}}

    ref = {}
    try:
        with torch.inference_mode():
            for (s, name), (b, n) in obs.items():
                ref[(s, name)] = policy.predict_action_chunk(b, noise=n).cpu()
            p50, _ = _time_predict(policy, obs[(0, "A")][0], obs[(0, "A")][1],
                                   args.iters, args.warmup)
        out["eager_ref"] = {"p50_ms": p50, "ok": True}
        print(f"[eager] p50={p50}ms", flush=True)
    except Exception as e:
        out["eager_ref"] = {"error": f"{type(e).__name__}: {e}"}
        ref = {}
        print("[eager] ERROR", e, flush=True)

    for rnd in range(rounds):
        order = names[rnd % len(names):] + names[:rnd % len(names)]
        rrec = {"order": order, "arms": {}}
        for aname in order:
            plan = plan_of[aname]
            t0 = time.perf_counter()
            _s, report, cleanup = execute_plan(policy, obs[(0, "A")][0],
                                               obs[(0, "A")][1], plan)
            rec = {"install_s": round(time.perf_counter() - t0, 2),
                   "fingerprint": plan.execution_fingerprint(),
                   "regions_installed": report.get("regions", {}),
                   "passes": report.get("passes", [])}
            try:
                with torch.inference_mode():
                    worst_stale = worst_ref = 0.0
                    worst_recompile = 0
                    per_seed = []
                    for s in range(seeds):
                        seq = {}
                        c_a = None
                        for rq in ("A", "B", "A2", "C"):
                            key = (s, "A" if rq.startswith("A") else rq)
                            b, n = obs[key]
                            seq[rq] = policy.predict_action_chunk(b, noise=n).cpu()
                            if rq == "A":
                                c_a = _dynamo_counters()
                        c1 = _dynamo_counters()
                        stale = round((seq["A"].float() - seq["A2"].float())
                                      .abs().max().item(), 6)
                        r_a = round((seq["A"].float() - ref[(s, "A")].float())
                                    .abs().max().item(), 6) if ref else None
                        later = sum(
                            v for k, v in _counter_delta(c_a, c1).items()
                            if k in ("frames.ok", "frames.total",
                                     "stats.unique_graphs", "aot_autograd.ok"))
                        worst_stale = max(worst_stale, stale)
                        if r_a is not None:
                            worst_ref = max(worst_ref, r_a)
                        worst_recompile = max(worst_recompile, later)
                        per_seed.append({"seed": s, "stale_max_abs": stale,
                                         "vs_eager_A": r_a,
                                         "req2_4_compile_delta": later})
                    lat = {}
                    for oname in ("A", "B", "C"):
                        b, n = obs[(0, oname)]
                        p50, raw = _time_predict(policy, b, n, args.iters,
                                                 args.warmup)
                        lat[oname] = {"p50_ms": p50, "raw_ms": raw}
                rec.update({"worst_stale_max_abs": worst_stale,
                            "worst_vs_eager_max_abs": worst_ref if ref else None,
                            "max_req2_4_compile_delta": worst_recompile,
                            "same_graph_reuse_ok": worst_recompile == 0,
                            "per_seed": per_seed, "latency": lat})
            except Exception as e:
                import traceback; traceback.print_exc()
                rec["error"] = f"{type(e).__name__}: {str(e)[:200]}"
            cleanup()
            gc.collect(); torch.cuda.empty_cache()
            rrec["arms"][aname] = rec
            print(f"[t5 r{rnd}] {aname:10s} p50A="
                  f"{rec['latency']['A']['p50_ms'] if 'latency' in rec else 'ERR'} "
                  f"stale={rec.get('worst_stale_max_abs')} "
                  f"reuse_ok={rec.get('same_graph_reuse_ok')}", flush=True)
        out["rounds"].append(rrec)

    # ---- analysis: paired diffs vs pref_base + noise pair ----------------------
    REF = "pref_base"
    ana = {"paired_diff_vs_pref_base_ms": {}, "arms_summary": {}}
    for aname in names:
        vals = []
        for rrec in out["rounds"]:
            base = rrec["arms"].get(REF, {}).get("latency", {}).get("A", {}).get("p50_ms")
            v = rrec["arms"].get(aname, {}).get("latency", {}).get("A", {}).get("p50_ms")
            if base is not None and v is not None:
                vals.append(round(v - base, 3))
        if aname != REF:
            ana["paired_diff_vs_pref_base_ms"][aname] = vals
        summ = {"p50A_per_round": [], "stale": None, "vs_eager": None,
                "reuse_ok": None, "install_s_per_round": []}
        for rrec in out["rounds"]:
            a = rrec["arms"].get(aname, {})
            lat = a.get("latency", {}).get("A", {}).get("p50_ms")
            if lat is not None:
                summ["p50A_per_round"].append(lat)
            summ["stale"] = a.get("worst_stale_max_abs")
            summ["vs_eager"] = a.get("worst_vs_eager_max_abs")
            summ["reuse_ok"] = a.get("same_graph_reuse_ok")
            if a.get("install_s") is not None:
                summ["install_s_per_round"].append(a["install_s"])
        ana["arms_summary"][aname] = summ
    import statistics as _st
    ana["medians"] = {k: round(_st.median(v), 3)
                      for k, v in ana["paired_diff_vs_pref_base_ms"].items() if v}
    # decisive post-hoc: kernel-lever cost when BOTH arms are full-CG
    kl = []
    for rrec in out["rounds"]:
        fb = rrec["arms"].get("full_base", {}).get("latency", {}).get("A", {}).get("p50_ms")
        fa = rrec["arms"].get("full_ai", {}).get("latency", {}).get("A", {}).get("p50_ms")
        if fb is not None and fa is not None:
            kl.append(round(fa - fb, 3))
    ana["kernel_lever_under_full_cg_ms"] = {
        "values": kl, "median_ms": round(_st.median(kl), 3) if kl else None}
    noise = ana["paired_diff_vs_pref_base_ms"].get("full_dup", [])
    ana["noise_calibration"] = {"values": noise,
                                "median_ms": round(_st.median(noise), 3)
                                if noise else None}
    ana["error_arms"] = {aname: [r["arms"].get(aname, {}).get("error")
                                 for r in out["rounds"]
                                 if r["arms"].get(aname, {}).get("error")]
                         for aname in names}
    ana["error_arms"] = {k: v for k, v in ana["error_arms"].items() if v}
    out["analysis"] = ana

    op = ROOT / "results" / f"task5_fullscope_{args.tag}.json"
    op.write_text(json.dumps(out, indent=2))
    print("wrote", op)
    print("analysis:", json.dumps({"medians": ana["medians"],
                                   "kernel_lever_under_full_cg": ana["kernel_lever_under_full_cg_ms"],
                                   "noise": ana["noise_calibration"]}))


def _index_put_pass_demo(policy, out):
    """Phase VI Task 6 step 0: prove the functionalize_index_put graph pass on the
    REAL vision-embedding module. Export SmolVLMVisionEmbeddings (the module that
    contains the un-capturable aten.index_put_ position-id assignment), dump
    before/after IR, apply the pass, and verify the transformed graph is
    numerically identical to eager on the real input shape (1,3,512,512)."""
    import torch.export as _te
    from ai_compiler.passes import get_pass
    ve = policy.model.vlm_with_expert
    emb = ve.get_vlm_model().vision_model.embeddings
    B, C, H, W = 1, 3, 512, 512
    g = torch.Generator(device="cuda").manual_seed(7)
    pix = torch.randn(B, C, H, W, generator=g, device="cuda", dtype=torch.bfloat16)
    mask = torch.ones(B, H // 16, W // 16, dtype=torch.bool, device="cuda")
    rec = {"module": type(emb).__name__}
    try:
        with torch.inference_mode():
            ref = emb(pixel_values=pix, patch_attention_mask=mask)
        ep = _te.export(emb, (pix, mask), strict=False)
        gm = ep.module()
        before = gm.code
        n_ip = sum(1 for n in gm.graph.nodes if "index_put_" in str(n.target))
        rec["index_put_nodes_before"] = n_ip
        p = get_pass("functionalize_index_put", {})
        legal, reason = p.is_legal(gm, {})
        rec["legal"] = legal
        rec["legality_reason"] = reason
        if not legal:
            rec["error"] = "pass rejected; IR not rewritten"
            out["index_put_pass"] = rec
            return
        gm2, rep = p.apply(gm, {})
        after = gm2.code
        rec["pass_report"] = rep.to_dict()
        with torch.inference_mode():
            got = gm2(pix, mask)
        rec["max_abs_vs_eager"] = round((got.float() - ref.float()).abs().max().item(), 8)
        rec["bit_identical"] = bool(torch.equal(got, ref))
        n_ip2 = sum(1 for n in gm2.graph.nodes if "index_put_" in str(n.target))
        rec["index_put_nodes_after"] = n_ip2
        adir = _artifacts_root() / "task6"
        adir.mkdir(parents=True, exist_ok=True)
        (adir / "index_put_before.py").write_text(before)
        (adir / "index_put_after.py").write_text(after)
        (adir / "index_put_pass_report.json").write_text(json.dumps(rec, indent=2))
        rec["ir_dir"] = str(adir)
    except Exception as e:
        import traceback; traceback.print_exc()
        rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
    out["index_put_pass"] = rec


def _cg_evidence(policy, b, n, trace_path):
    """Profile ONE steady-state predict; count CUDA-graph launch events, kernel
    launches, and Triton GEMM launches (capture/replay + kernel-lever evidence)."""
    from torch.profiler import profile, ProfilerActivity
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        policy.predict_action_chunk(b, noise=n)
        torch.cuda.synchronize()
    prof.export_chrome_trace(str(trace_path))
    tr = json.loads(Path(trace_path).read_text())
    events = tr.get("traceEvents", tr) if isinstance(tr, dict) else tr
    gl = [e for e in events if "graphlaunch" in str(e.get("name", "")).lower()]
    kernels = [e for e in events if e.get("cat") == "kernel"]
    tritons = [e for e in kernels if TRITON_RE.search(e.get("name", ""))]
    return {"cuda_graph_launch_events": len(gl),
            "kernel_launches": len(kernels),
            "triton_gemm_launches": len(tritons),
            "triton_gemm_gpu_ms": round(sum(e.get("dur", 0) for e in tritons) / 1000.0, 4),
            "kernel_gpu_time_ms": round(sum(e.get("dur", 0) for e in kernels) / 1000.0, 3)}


def do_task6pass(args):
    """Phase VI Task 6 step-0 ONLY: prove the (fixed) functionalize_index_put graph
    pass on the REAL vision-embedding module with the REAL checkpoint weights in
    bf16 on GPU. Job 29199's step-0 hit the graph-ordering bug (where.self arg
    order + end-append); this re-runs the demo in isolation for a clean record."""
    assert torch.cuda.is_available(), "GPU node required"
    policy = load_policy()
    out = {"index_put_pass": {}}
    _index_put_pass_demo(policy, out)
    rec = out["index_put_pass"]
    op = ROOT / "results" / f"task6_index_put_{args.tag}.json"
    op.write_text(json.dumps({"index_put_pass": rec}, indent=2))
    print("[t6pass]", json.dumps({k: rec.get(k) for k in
          ("module", "legal", "legality_reason", "index_put_nodes_before",
           "index_put_nodes_after", "max_abs_vs_eager", "bit_identical",
           "ir_dir", "error")}, indent=1))
    print("wrote", op)


def do_vision(args):
    """Phase VI Task 6: FINE-GRAINED vision-tower region partitioning.

    Task 5 (§10.12) blocked the WHOLE-embed_prefix capture on the vision tower's
    aten.index_put_ (position-id preprocessing). But the ViT BODY — SmolVLMEncoder
    layers + post_layernorm + SmolVLMConnector — is pure tensor math. This phase
    compiles exactly that body (plan.prefill.vision axis, mode DECOUPLED from the
    VLM-prefill mode) on top of the Task 4b best config, and tests whether the
    Triton kernel lever turns net-positive once its launches are captured.
    Arms (paired rounds, rotated; denoise per-unit CG + static_cache constant):
      base        scope=prefill CG + clone + cuBLAS          (Task 4b best ~28.0ms)
      vis_ind     base + vision body Inductor (mode=default, no CG)
      vis_cg      base + vision body Inductor + CUDA graph (mode=reduce-overhead)
      vis_cg_ai   vis_cg + AI Triton KernelSchedule (decisive: Triton inside CG)
      vis_cg_dup  IDENTICAL plan to vis_cg (noise-calibration pair)
    Step 0 additionally proves the functionalize_index_put graph pass on the real
    embeddings module (before/after IR + numeric identity), per Task-6 spec item 4.
    Per-arm CG evidence: profiler trace of one steady-state predict (cudaGraphLaunch
    events, kernel launches, Triton GEMM launches + GPU time)."""
    assert torch.cuda.is_available(), "GPU node required"
    from p6_graph_experiment import _dynamo_counters
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    policy = load_policy()
    seeds, rounds = args.seeds, args.rounds
    obs = {}
    for s in range(seeds):
        for name, off in (("A", 0), ("B", 101), ("C", 202)):
            g = torch.Generator().manual_seed(1000 * s + off)
            obs[(s, name)] = build_batch(policy, "cuda", g, B=1)

    def _bs_vision(vision="off"):
        d = _region_base()
        d["prefill"]["scope"] = "prefill"
        d["prefill"]["mode"] = "reduce-overhead"
        d["prefill"]["vision"] = vision
        return CompilePlan.from_dict(d)

    ai_raw = json.loads((ROOT / "configs" / "task2_plans" / "ai_kernel.json").read_text())
    frag = {k: v for k, v in ai_raw.items() if k != "_provenance"}
    # Probe job 29198: BOTH cg repairs work (V1 boundary-clone 24.88ms, V2
    # consolidated 24.75ms vs base 30.20ms); the AI Triton arm rides the
    # consolidated variant (fewer regions = cleaner capture), vis_cgc_dup is the
    # noise pair.
    arm_defs = [("base", _bs_vision()),
                ("vis_ind", _bs_vision("inductor")),
                ("vis_cg", _bs_vision("cg")),
                ("vis_cgc", _bs_vision("cg_consolidated")),
                ("vis_cgc_ai", ai_strategy.parse_plan(
                    frag, "ai-kernel", _bs_vision("cg_consolidated"))),
                ("vis_cgc_dup", _bs_vision("cg_consolidated"))]
    names = [n for n, _ in arm_defs]
    plan_of = dict(arm_defs)
    out = {"protocol": {"phase": "task6_vision", "seeds": seeds, "rounds": rounds,
                        "iters": args.iters, "warmup": args.warmup,
                        "design": "paired rounds, rotated arm order; vis_cgc_dup is "
                                  "a behaviorally-identical noise pair; denoise "
                                  "per-unit CG + static_cache + prefill "
                                  "scope=prefill CG + clone constant; vision axis "
                                  "compiles the ViT BODY (encoder+post_layernorm+"
                                  "connector) only — embeddings/index_put_ stay "
                                  "eager; vis_cg = 3 regions + boundary clones, "
                                  "vis_cgc = fused single region",
                        "region_base": _region_base()},
           "index_put_pass": {}, "eager_ref": {}, "rounds": [], "analysis": {}}

    # step 0: the functionalize_index_put pass demo (IR + numerics)
    _index_put_pass_demo(policy, out)
    print("[t6 pass] index_put pass:",
          json.dumps({k: out["index_put_pass"].get(k)
                      for k in ("legal", "index_put_nodes_before",
                                "index_put_nodes_after", "bit_identical",
                                "max_abs_vs_eager", "error")}), flush=True)

    ref = {}
    try:
        with torch.inference_mode():
            for (s, name), (b, n) in obs.items():
                ref[(s, name)] = policy.predict_action_chunk(b, noise=n).cpu()
            p50, _ = _time_predict(policy, obs[(0, "A")][0], obs[(0, "A")][1],
                                   args.iters, args.warmup)
        out["eager_ref"] = {"p50_ms": p50, "ok": True}
        print(f"[eager] p50={p50}ms", flush=True)
    except Exception as e:
        out["eager_ref"] = {"error": f"{type(e).__name__}: {e}"}
        ref = {}
        print("[eager] ERROR", e, flush=True)

    tdir = _artifacts_root() / "task6" / "traces" / args.tag
    tdir.mkdir(parents=True, exist_ok=True)
    for rnd in range(rounds):
        order = names[rnd % len(names):] + names[:rnd % len(names)]
        rrec = {"order": order, "arms": {}}
        for aname in order:
            plan = plan_of[aname]
            t0 = time.perf_counter()
            _s, report, cleanup = execute_plan(policy, obs[(0, "A")][0],
                                               obs[(0, "A")][1], plan)
            _bo = report.get("boundary_ownership")
            _bov = report.get("boundary_ownership_vision")
            rec = {"install_s": round(time.perf_counter() - t0, 2),
                   "fingerprint": plan.execution_fingerprint(),
                   "regions_installed": report.get("regions", {}),
                   "passes": report.get("passes", []),
                   "boundary_ownership": {
                       "kv": _bo.to_dict() if hasattr(_bo, "to_dict") else _bo,
                       "vision": _bov.to_dict() if hasattr(_bov, "to_dict")
                       else _bov}}
            try:
                with torch.inference_mode():
                    worst_stale = worst_ref = 0.0
                    worst_recompile = 0
                    per_seed = []
                    for s in range(seeds):
                        seq = {}
                        c_a = None
                        for rq in ("A", "B", "A2", "C"):
                            key = (s, "A" if rq.startswith("A") else rq)
                            b, n = obs[key]
                            seq[rq] = policy.predict_action_chunk(b, noise=n).cpu()
                            if rq == "A":
                                c_a = _dynamo_counters()
                        c1 = _dynamo_counters()
                        stale = round((seq["A"].float() - seq["A2"].float())
                                      .abs().max().item(), 6)
                        r_a = round((seq["A"].float() - ref[(s, "A")].float())
                                    .abs().max().item(), 6) if ref else None
                        later = sum(
                            v for k, v in _counter_delta(c_a, c1).items()
                            if k in ("frames.ok", "frames.total",
                                     "stats.unique_graphs", "aot_autograd.ok"))
                        worst_stale = max(worst_stale, stale)
                        if r_a is not None:
                            worst_ref = max(worst_ref, r_a)
                        worst_recompile = max(worst_recompile, later)
                        per_seed.append({"seed": s, "stale_max_abs": stale,
                                         "vs_eager_A": r_a,
                                         "req2_4_compile_delta": later})
                    lat = {}
                    for oname in ("A", "B", "C"):
                        b, n = obs[(0, oname)]
                        p50, raw = _time_predict(policy, b, n, args.iters,
                                                 args.warmup)
                        lat[oname] = {"p50_ms": p50, "raw_ms": raw}
                    # steady-state CG/kernel evidence: profile one predict
                    rec["cg_evidence"] = _cg_evidence(
                        policy, obs[(0, "A")][0], obs[(0, "A")][1],
                        tdir / f"r{rnd}_{aname}.json")
                rec.update({"worst_stale_max_abs": worst_stale,
                            "worst_vs_eager_max_abs": worst_ref if ref else None,
                            "max_req2_4_compile_delta": worst_recompile,
                            "same_graph_reuse_ok": worst_recompile == 0,
                            "per_seed": per_seed, "latency": lat})
            except Exception as e:
                import traceback; traceback.print_exc()
                rec["error"] = f"{type(e).__name__}: {str(e)[:200]}"
            cleanup()
            gc.collect(); torch.cuda.empty_cache()
            rrec["arms"][aname] = rec
            ce = rec.get("cg_evidence", {})
            print(f"[t6 r{rnd}] {aname:10s} p50A="
                  f"{rec['latency']['A']['p50_ms'] if 'latency' in rec else 'ERR'} "
                  f"stale={rec.get('worst_stale_max_abs')} "
                  f"reuse_ok={rec.get('same_graph_reuse_ok')} "
                  f"glaunch={ce.get('cuda_graph_launch_events')} "
                  f"tritons={ce.get('triton_gemm_launches')}", flush=True)
        out["rounds"].append(rrec)

    # ---- analysis: paired diffs vs base + noise pair + decisive comparisons ----
    REF = "base"
    ana = {"paired_diff_vs_base_ms": {}, "arms_summary": {}}
    for aname in names:
        vals = []
        for rrec in out["rounds"]:
            base = rrec["arms"].get(REF, {}).get("latency", {}).get("A", {}).get("p50_ms")
            v = rrec["arms"].get(aname, {}).get("latency", {}).get("A", {}).get("p50_ms")
            if base is not None and v is not None:
                vals.append(round(v - base, 3))
        if aname != REF:
            ana["paired_diff_vs_base_ms"][aname] = vals
        summ = {"p50A_per_round": [], "stale": None, "vs_eager": None,
                "reuse_ok": None, "install_s_per_round": [], "cg_evidence_last": None,
                "boundary_ownership": None}
        for rrec in out["rounds"]:
            a = rrec["arms"].get(aname, {})
            lat = a.get("latency", {}).get("A", {}).get("p50_ms")
            if lat is not None:
                summ["p50A_per_round"].append(lat)
            summ["stale"] = a.get("worst_stale_max_abs")
            summ["vs_eager"] = a.get("worst_vs_eager_max_abs")
            summ["reuse_ok"] = a.get("same_graph_reuse_ok")
            if a.get("install_s") is not None:
                summ["install_s_per_round"].append(a["install_s"])
            if a.get("cg_evidence"):
                summ["cg_evidence_last"] = a["cg_evidence"]
            if a.get("boundary_ownership"):
                summ["boundary_ownership"] = a["boundary_ownership"]
        ana["arms_summary"][aname] = summ
    import statistics as _st
    ana["medians"] = {k: round(_st.median(v), 3)
                      for k, v in ana["paired_diff_vs_base_ms"].items() if v}
    # decisive: kernel-lever cost when the Triton launches ARE captured
    # (vis_cgc_ai - vis_cgc; the consolidated variant carries the AI arm)
    kl = []
    for rrec in out["rounds"]:
        vc = rrec["arms"].get("vis_cgc", {}).get("latency", {}).get("A", {}).get("p50_ms")
        va = rrec["arms"].get("vis_cgc_ai", {}).get("latency", {}).get("A", {}).get("p50_ms")
        if vc is not None and va is not None:
            kl.append(round(va - vc, 3))
    ana["kernel_lever_under_vision_cg_ms"] = {
        "values": kl, "median_ms": round(_st.median(kl), 3) if kl else None}
    noise = ana["paired_diff_vs_base_ms"].get("vis_cgc_dup", [])
    ana["noise_calibration"] = {"values": noise,
                                "median_ms": round(_st.median(noise), 3)
                                if noise else None}
    ana["error_arms"] = {aname: [r["arms"].get(aname, {}).get("error")
                                 for r in out["rounds"]
                                 if r["arms"].get(aname, {}).get("error")]
                         for aname in names}
    ana["error_arms"] = {k: v for k, v in ana["error_arms"].items() if v}
    out["analysis"] = ana

    op = ROOT / "results" / f"task6_vision_{args.tag}.json"
    op.write_text(json.dumps(out, indent=2))
    print("wrote", op)
    print("analysis:", json.dumps({"medians": ana["medians"],
                                   "kernel_lever_under_vision_cg": ana["kernel_lever_under_vision_cg_ms"],
                                   "noise": ana["noise_calibration"]}))


def do_licm_combo(args):
    """Phase VI Task 7: re-validate per-request LICM on the Task 4b best baseline
    (prefill CG + clone), combined with the Task 6 best vision-region strategy.

    Task 3 (§10.9) measured LICM x per-unit at -0.680ms paired median on the OLD
    baseline (no prefill CG). The baseline has since changed (prefill CG + KV clone,
    -1.438ms) and Task 6 adds the vision-region axis; this phase re-measures the
    combination on the CURRENT best config.
    Arms (paired rounds, rotated; TASK7_VISION env selects the Task 6 winner):
      base       Task 4b best (prefill scope=prefill CG + clone + cuBLAS)
      base_dup   IDENTICAL plan to base (reproducibility / noise pair)
      licm       base + per_request_licm
      vis        base + vision=<TASK7_VISION>        (omitted if off)
      licm_vis   base + licm + vision=<TASK7_VISION> (omitted if off)
    Also records per-arm boundary ownership (Task 7 abstraction: cross-region
    tensors, copy bytes, lifecycle) and microbenchmarks the KV-clone D2D overhead.
    Decisive quantities: licm-base (LICM on the new baseline), vis-base,
    licm_vis-vis, licm_vis-base; base_dup-base is the reproducibility floor."""
    import os
    from ai_compiler.plan import VISION_MODES
    best_vis = os.environ.get("TASK7_VISION", "off")
    assert best_vis in VISION_MODES, best_vis
    assert torch.cuda.is_available(), "GPU node required"
    from p6_graph_experiment import _dynamo_counters
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    policy = load_policy()
    seeds, rounds = args.seeds, args.rounds
    obs = {}
    for s in range(seeds):
        for name, off in (("A", 0), ("B", 101), ("C", 202)):
            g = torch.Generator().manual_seed(1000 * s + off)
            obs[(s, name)] = build_batch(policy, "cuda", g, B=1)

    def _bsb(vision="off", passes=()):
        d = _region_base()
        d["prefill"]["scope"] = "prefill"
        d["prefill"]["mode"] = "reduce-overhead"
        d["prefill"]["vision"] = vision
        d["graph_passes"] = list(passes)
        return CompilePlan.from_dict(d)

    arm_defs = [("base", _bsb()), ("base_dup", _bsb()),
                ("licm", _bsb(passes=["per_request_licm"]))]
    if best_vis != "off":
        arm_defs += [("vis", _bsb(best_vis)),
                     ("licm_vis", _bsb(best_vis, passes=["per_request_licm"]))]
    names = [n for n, _ in arm_defs]
    plan_of = dict(arm_defs)
    out = {"protocol": {"phase": "task7_licm_combo", "seeds": seeds, "rounds": rounds,
                        "iters": args.iters, "warmup": args.warmup,
                        "best_vision": best_vis,
                        "design": "paired rounds, rotated arm order; base_dup is a "
                                  "behaviorally-identical reproducibility pair; "
                                  "denoise per-unit CG + static_cache + prefill "
                                  "scope=prefill CG + clone constant",
                        "region_base": _region_base()},
           "eager_ref": {}, "rounds": [], "analysis": {}}

    ref = {}
    try:
        with torch.inference_mode():
            for (s, name), (b, n) in obs.items():
                ref[(s, name)] = policy.predict_action_chunk(b, noise=n).cpu()
            p50, _ = _time_predict(policy, obs[(0, "A")][0], obs[(0, "A")][1],
                                   args.iters, args.warmup)
        out["eager_ref"] = {"p50_ms": p50, "ok": True}
        print(f"[eager] p50={p50}ms", flush=True)
    except Exception as e:
        out["eager_ref"] = {"error": f"{type(e).__name__}: {e}"}
        ref = {}
        print("[eager] ERROR", e, flush=True)

    for rnd in range(rounds):
        order = names[rnd % len(names):] + names[:rnd % len(names)]
        rrec = {"order": order, "arms": {}}
        for aname in order:
            plan = plan_of[aname]
            t0 = time.perf_counter()
            _s, report, cleanup = execute_plan(policy, obs[(0, "A")][0],
                                               obs[(0, "A")][1], plan)
            bo = report.get("boundary_ownership")
            bov = report.get("boundary_ownership_vision")
            # Task 7 recording fix: the ownership registries are LIVE objects the router
            # updates per request; snapshot them AFTER the measurement predicts below
            # (an earlier snapshot taken here captured only install-time clones — 0 for
            # non-LICM arms — which also starved the clone-overhead microbench).
            rec = {"install_s": round(time.perf_counter() - t0, 2),
                   "fingerprint": plan.execution_fingerprint(),
                   "regions_installed": report.get("regions", {}),
                   "passes": report.get("passes", []),
                   "boundary_ownership": None}
            try:
                with torch.inference_mode():
                    worst_stale = worst_ref = 0.0
                    worst_recompile = 0
                    per_seed = []
                    for s in range(seeds):
                        seq = {}
                        c_a = None
                        for rq in ("A", "B", "A2", "C"):
                            key = (s, "A" if rq.startswith("A") else rq)
                            b, n = obs[key]
                            seq[rq] = policy.predict_action_chunk(b, noise=n).cpu()
                            if rq == "A":
                                c_a = _dynamo_counters()
                        c1 = _dynamo_counters()
                        stale = round((seq["A"].float() - seq["A2"].float())
                                      .abs().max().item(), 6)
                        r_a = round((seq["A"].float() - ref[(s, "A")].float())
                                    .abs().max().item(), 6) if ref else None
                        later = sum(
                            v for k, v in _counter_delta(c_a, c1).items()
                            if k in ("frames.ok", "frames.total",
                                     "stats.unique_graphs", "aot_autograd.ok"))
                        worst_stale = max(worst_stale, stale)
                        if r_a is not None:
                            worst_ref = max(worst_ref, r_a)
                        worst_recompile = max(worst_recompile, later)
                        per_seed.append({"seed": s, "stale_max_abs": stale,
                                         "vs_eager_A": r_a,
                                         "req2_4_compile_delta": later})
                    lat = {}
                    for oname in ("A", "B", "C"):
                        b, n = obs[(0, oname)]
                        p50, raw = _time_predict(policy, b, n, args.iters,
                                                 args.warmup)
                        lat[oname] = {"p50_ms": p50, "raw_ms": raw}
                rec.update({"worst_stale_max_abs": worst_stale,
                            "worst_vs_eager_max_abs": worst_ref if ref else None,
                            "max_req2_4_compile_delta": worst_recompile,
                            "same_graph_reuse_ok": worst_recompile == 0,
                            "per_seed": per_seed, "latency": lat})
            except Exception as e:
                import traceback; traceback.print_exc()
                rec["error"] = f"{type(e).__name__}: {str(e)[:200]}"
            # snapshot boundary ownership AFTER the measurement predicts so the router's
            # per-request KV clones (and any vision boundary clones) are recorded.
            rec["boundary_ownership"] = {
                "kv": bo.to_dict() if hasattr(bo, "to_dict") else bo,
                "vision": bov.to_dict() if hasattr(bov, "to_dict") else bov}
            cleanup()
            gc.collect(); torch.cuda.empty_cache()
            rrec["arms"][aname] = rec
            print(f"[t7 r{rnd}] {aname:10s} p50A="
                  f"{rec['latency']['A']['p50_ms'] if 'latency' in rec else 'ERR'} "
                  f"stale={rec.get('worst_stale_max_abs')} "
                  f"reuse_ok={rec.get('same_graph_reuse_ok')}", flush=True)
        out["rounds"].append(rrec)

    # ---- analysis ----
    REF = "base"
    ana = {"paired_diff_vs_base_ms": {}, "arms_summary": {}}
    for aname in names:
        vals = []
        for rrec in out["rounds"]:
            base = rrec["arms"].get(REF, {}).get("latency", {}).get("A", {}).get("p50_ms")
            v = rrec["arms"].get(aname, {}).get("latency", {}).get("A", {}).get("p50_ms")
            if base is not None and v is not None:
                vals.append(round(v - base, 3))
        if aname != REF:
            ana["paired_diff_vs_base_ms"][aname] = vals
        summ = {"p50A_per_round": [], "stale": None, "vs_eager": None,
                "reuse_ok": None, "install_s_per_round": [],
                "boundary_ownership": None}
        for rrec in out["rounds"]:
            a = rrec["arms"].get(aname, {})
            lat = a.get("latency", {}).get("A", {}).get("p50_ms")
            if lat is not None:
                summ["p50A_per_round"].append(lat)
            summ["stale"] = a.get("worst_stale_max_abs")
            summ["vs_eager"] = a.get("worst_vs_eager_max_abs")
            summ["reuse_ok"] = a.get("same_graph_reuse_ok")
            if a.get("install_s") is not None:
                summ["install_s_per_round"].append(a["install_s"])
            if a.get("boundary_ownership"):
                summ["boundary_ownership"] = a["boundary_ownership"]
        ana["arms_summary"][aname] = summ
    import statistics as _st
    ana["medians"] = {k: round(_st.median(v), 3)
                      for k, v in ana["paired_diff_vs_base_ms"].items() if v}
    # combination deltas when the vision arm exists
    if "vis" in names:
        combo = []
        for rrec in out["rounds"]:
            v = rrec["arms"].get("vis", {}).get("latency", {}).get("A", {}).get("p50_ms")
            lv = rrec["arms"].get("licm_vis", {}).get("latency", {}).get("A", {}).get("p50_ms")
            if v is not None and lv is not None:
                combo.append(round(lv - v, 3))
        ana["licm_vis_minus_vis_ms"] = {
            "values": combo, "median_ms": round(_st.median(combo), 3) if combo else None}
    ana["error_arms"] = {aname: [r["arms"].get(aname, {}).get("error")
                                 for r in out["rounds"]
                                 if r["arms"].get(aname, {}).get("error")]
                         for aname in names}
    ana["error_arms"] = {k: v for k, v in ana["error_arms"].items() if v}
    out["analysis"] = ana

    # ---- KV-clone D2D overhead microbench (Task 7: boundary policy cost) ----
    try:
        bo = ana["arms_summary"]["base"].get("boundary_ownership") or {}
        ents = [e for e in (bo.get("kv") or {}).get("entries", [])
                if e.get("bytes_per_request")]
        if ents:
            e0 = ents[0]
            # shape_dtype is either "(a, b):dtype" (<=2 tensors) or
            # "N tensors, first (a, b):dtype" — search for the shape anywhere.
            m = re.search(r"\(([\d,\s]+)\):\s*([A-Za-z0-9_]+)",
                          e0.get("shape_dtype", ""))
            if m:
                shape = tuple(int(x) for x in m.group(1).split(","))
                dtype = getattr(torch, m.group(2).strip(), torch.bfloat16)
                head = e0["shape_dtype"].split()[0]
                n_ten = int(head) if head.isdigit() else 32
                ts = [torch.empty(shape, dtype=dtype, device="cuda")
                      for _ in range(n_ten)]
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                REPS = 100
                for _ in range(REPS):
                    cl = [t.clone() for t in ts]
                torch.cuda.synchronize()
                per_req_ms = (time.perf_counter() - t0) / REPS * 1000.0
                out["clone_overhead_microbench"] = {
                    "n_tensors": n_ten, "shape": list(shape), "dtype": str(dtype),
                    "bytes_per_request": e0["bytes_per_request"],
                    "clone_ms_per_request": round(per_req_ms, 4),
                    "note": "32 eager D2D clones of the prefill KV boundary tensors"}
                for t in cl:
                    del t
                del ts
                gc.collect(); torch.cuda.empty_cache()
                print("[t7 clone-microbench]", json.dumps(out["clone_overhead_microbench"]))
    except Exception as e:
        out["clone_overhead_microbench"] = {"error": f"{type(e).__name__}: {e}"}

    op = ROOT / "results" / f"task7_licmcombo_{args.tag}.json"
    op.write_text(json.dumps(out, indent=2))
    print("wrote", op)
    print("analysis:", json.dumps({"medians": ana["medians"],
                                   "licm_vis_minus_vis": ana.get("licm_vis_minus_vis_ms"),
                                   "clone": out.get("clone_overhead_microbench")}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True,
                    choices=["context", "accept", "diag", "micro", "paired",
                             "task3", "task4", "task5", "task6", "task6pass",
                             "task7"])
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--iters", type=int, default=15)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--plans-dir", default=str(ROOT / "configs" / "task2_plans"))
    args = ap.parse_args()
    if args.tag is None:
        args.tag = args.phase
    {"context": do_context, "accept": do_accept, "diag": do_diag,
     "micro": do_micro, "paired": do_paired, "task3": do_task3,
     "task4": do_prefillcg, "task5": do_fullscope,
     "task6": do_vision, "task6pass": do_task6pass,
     "task7": do_licm_combo}[args.phase](args)


if __name__ == "__main__":
    main()