"""Phase VI Task 6 probe (GPU, single job): diagnostics before the full paired run.

A. Export the REAL SmolVLMVisionEmbeddings module, dump its FX IR, and diagnose
   every aten.index_put_ node (args, index dtype, users, producer chain). The
   functionalize_index_put pass rejected the smoke graph conservatively; we need
   the exact node shape to fix the pass.

B. The smoke (t6smoke) showed THREE separate compiled vision regions (encoder /
   post_layernorm / connector, each reduce-overhead) trip cudagraph_trees'
   cross-region "output overwritten by a subsequent run" check (Task 4 family).
   Two repair variants, both FlowSpec-side attribute rebinding (no model-code
   edits, restorable), installed on top of the Task 4b best config:

   V1 boundary-clone: keep the three compiled submodules, but wrap each forward
      so its CUDA-graph static-buffer outputs are cloned EAGERLY (outside
      capture) before downstream regions consume them — the exact Task 4b
      mechanism, applied to the vision-body boundaries.

   V2 consolidated single region: rebind vt.forward to a FlowSpec wrapper
      (embeddings eager -> mask -> ONE compiled body module fusing
      encoder->post_layernorm->connector) and rebind root.connector to identity
      (the real connector lives inside the compiled body; embed_image's
      connector call becomes pass-through -> numerically identical). The whole
      body is then a single CG region; remaining boundaries are
      embeddings(eager)->body and body->eager assembly.

   Each variant: 3 requests vs eager reference (numerics), dynamo counters
   (reuse), profiler trace (cudaGraphLaunch count — base config shows 11 per
   predict; V1 expected 14, V2 expected 12 if capture really engages), and a
   rough _time_predict. If BOTH variants fail, the fine-grained vision CG
   direction is closed with a recorded reason (per Task-6 spec).
"""
from __future__ import annotations
import gc, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import torch
from p2_multilevel import load_policy
from run_smolvla import build_batch
from p6_graph_experiment import _dynamo_counters, _counter_delta, _time_predict
from ai_compiler.plan import CompilePlan
from ai_compiler.compiler import execute_plan
from ai_compiler.passes import get_pass

ROOT = Path(__file__).resolve().parents[1]


def _artifacts_root():
    import os
    return Path(os.environ.get(
        "FLOWSPEC_ARTIFACTS", "/cluster/data/users/yjy/FlowSpec/artifacts"))


def _best_plan():
    return CompilePlan.from_dict({
        "graph_passes": [],
        "prefill": {"compile": True, "mode": "reduce-overhead", "scope": "prefill",
                    "vision": "off"},
        "denoise": {"compile": True, "mode": "reduce-overhead", "cudagraph": True,
                    "granularity": 1, "cudagraph_scope": "per-unit"},
        "cache": "static_cache", "kernel_tier": "default", "source": "rules"})


def probe_a(policy, out):
    """Export embeddings, dump IR, diagnose index_put_ nodes."""
    import torch.export as _te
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
        adir = _artifacts_root() / "task6"
        adir.mkdir(parents=True, exist_ok=True)
        (adir / "embeddings_export_before.py").write_text(gm.code)
        rec["ir_file"] = str(adir / "embeddings_export_before.py")
        nodes = []
        for n in gm.graph.nodes:
            mv = getattr(n, "meta", {}).get("val")
            nodes.append({"name": n.name, "op": n.op, "target": str(n.target),
                          "args": [str(a)[:100] for a in n.args],
                          "kwargs": {k: str(v)[:60] for k, v in (n.kwargs or {}).items()},
                          "meta_dtype": str(getattr(mv, "dtype", None)),
                          "meta_shape": str(getattr(mv, "shape", None)),
                          "users": [u.name for u in n.users]})
        (adir / "embeddings_nodes.json").write_text(json.dumps(nodes, indent=1))
        rec["n_nodes"] = len(nodes)
        diag = []
        for n in gm.graph.nodes:
            if "index_put_" not in str(n.target):
                continue
            d = {"node": n.name, "target": str(n.target), "n_args": len(n.args),
                 "kwargs": {k: str(v)[:60] for k, v in (n.kwargs or {}).items()}}
            if len(n.args) >= 1 and hasattr(n.args[0], "name"):
                lhs = n.args[0]
                d["lhs"] = {"name": lhs.name, "target": str(lhs.target),
                            "n_users": len(list(lhs.users)),
                            "users": [(u.name, str(u.target)[:70]) for u in lhs.users]}
            if len(n.args) >= 2:
                idx = n.args[1]
                if isinstance(idx, (list, tuple)) and idx and hasattr(idx[0], "name"):
                    m = idx[0]
                    mv = getattr(m, "meta", {}).get("val")
                    d["indices"] = {"name": m.name,
                                    "dtype": str(getattr(mv, "dtype", None)),
                                    "producer": str(m.target)[:90],
                                    "n_users": len(list(m.users))}
                else:
                    d["indices_raw"] = str(idx)[:120]
            if len(n.args) >= 3 and hasattr(n.args[2], "name"):
                v = n.args[2]
                d["values"] = {"name": v.name, "target": str(v.target)[:90],
                               "args": [str(a)[:70] for a in v.args],
                               "kwargs": {k: str(x)[:50]
                                          for k, x in (v.kwargs or {}).items()}}
            if len(n.args) >= 4:
                d["accumulate"] = str(n.args[3])
            diag.append(d)
        rec["index_put_diagnosis"] = diag
        p = get_pass("functionalize_index_put", {})
        legal, reason = p.is_legal(gm, {})
        rec["pass_legal"] = legal
        rec["pass_reason"] = reason
    except Exception as e:
        import traceback; traceback.print_exc()
        rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
    out["probe_a_embeddings"] = rec
    print("[probe_a] index_put diagnosis:",
          json.dumps(rec.get("index_put_diagnosis", rec.get("error")), indent=1)[:2500],
          flush=True)


def _cg_evidence(policy, b, n, trace_path):
    from torch.profiler import profile, ProfilerActivity
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        policy.predict_action_chunk(b, noise=n)
        torch.cuda.synchronize()
    prof.export_chrome_trace(str(trace_path))
    tr = json.loads(Path(trace_path).read_text())
    events = tr.get("traceEvents", tr) if isinstance(tr, dict) else tr
    gl = [e for e in events if "graphlaunch" in str(e.get("name", "")).lower()]
    kernels = [e for e in events if e.get("cat") == "kernel"]
    return {"cuda_graph_launch_events": len(gl),
            "kernel_launches": len(kernels),
            "kernel_gpu_time_ms": round(sum(e.get("dur", 0) for e in kernels) / 1000.0, 3)}


def _run_variant(policy, obs, ref, name, variant_fn, out, tdir):
    """Install best config, apply variant_fn(model) for the extra rebinds, run
    3 requests vs eager, counters, CG evidence, rough timing; manual cleanup."""
    rec = {"variant": name}
    ve = policy.model.vlm_with_expert
    root = ve.get_vlm_model()
    vt = root.vision_model
    undo = []
    extra_cleanup = None
    try:
        _s, report, cleanup = execute_plan(policy, obs["A"][0], obs["A"][1],
                                           _best_plan())
        extra_cleanup = variant_fn(policy, vt, root, undo)
        with torch.inference_mode():
            worst = 0.0
            c0 = _dynamo_counters()
            for rq in ("A", "B", "C", "A2"):
                key = (rq if rq != "A2" else "A")
                b, n = obs[key]
                got = policy.predict_action_chunk(b, noise=n).cpu()
                if rq == "A2":
                    rec["stale_max_abs"] = round(
                        (got.float() - policy.predict_action_chunk(
                            obs["A"][0], noise=obs["A"][1]).cpu().float())
                        .abs().max().item(), 6)
                worst = max(worst, round((got.float() - ref[key].float())
                                         .abs().max().item(), 6))
            c1 = _dynamo_counters()
            rec["req2_4_compile_delta"] = sum(
                v for k, v in _counter_delta(c0, c1).items()
                if k in ("frames.ok", "frames.total", "stats.unique_graphs",
                         "aot_autograd.ok"))
            rec["worst_vs_eager"] = worst
            p50, _ = _time_predict(policy, obs["A"][0], obs["A"][1], 10, 2)
            rec["rough_p50_ms"] = p50
            rec["cg_evidence"] = _cg_evidence(policy, obs["A"][0], obs["A"][1],
                                              tdir / f"{name}.json")
        rec["ok"] = True
    except Exception as e:
        import traceback; traceback.print_exc()
        rec["ok"] = False
        rec["error"] = f"{type(e).__name__}: {str(e)[:250]}"
    finally:
        for fn in undo:
            try:
                fn()
            except Exception:
                pass
        try:
            cleanup()
        except Exception:
            pass
        if extra_cleanup is not None:
            try:
                extra_cleanup()
            except Exception:
                pass
        gc.collect(); torch.cuda.empty_cache()
    out["probe_b_variants"][name] = rec
    print(f"[probe_b {name}] ok={rec.get('ok')} p50={rec.get('rough_p50_ms')} "
          f"glaunch={rec.get('cg_evidence', {}).get('cuda_graph_launch_events')} "
          f"err={str(rec.get('error'))[:150]}", flush=True)


def variant_v1_boundary_clone(policy, vt, root, undo):
    """Three compiled submodules + eager clone of their CG outputs (Task 4b
    mechanism at the vision-body boundaries)."""
    def wrap_cloned(mod):
        orig_fwd = mod.forward
        # compile the ORIGINAL bound forward, not the module: torch.compile(mod)
        # would wrap mod.__call__, which resolves the REPLACED mod.forward ->
        # fwd -> cfn -> ... infinite recursion (smoke probe job 29197 V1).
        cfn = torch.compile(orig_fwd, mode="reduce-overhead")
        def fwd(*a, **k):
            out = cfn(*a, **k)
            # clone the CG static-buffer outputs EAGERLY (outside capture) so
            # downstream compiled regions receive ordinary tensors (Task 4b fix)
            if hasattr(out, "last_hidden_state") and torch.is_tensor(out.last_hidden_state):
                out.last_hidden_state = out.last_hidden_state.clone()
            elif torch.is_tensor(out):
                out = out.clone()
            return out
        undo.append(lambda: setattr(mod, "forward", orig_fwd))
        mod.forward = fwd
    wrap_cloned(vt.encoder)
    wrap_cloned(vt.post_layernorm)
    wrap_cloned(root.connector)
    return None


class _Body(torch.nn.Module):
    """encoder -> post_layernorm -> connector fused into ONE compiled region."""
    def __init__(self, encoder, post_ln, connector):
        super().__init__()
        self.encoder = encoder
        self.post_ln = post_ln
        self.connector = connector

    def forward(self, hidden_states, attention_mask):
        out = self.encoder(inputs_embeds=hidden_states, attention_mask=attention_mask)
        x = self.post_ln(out.last_hidden_state)
        return self.connector(x)


def variant_v2_consolidated(policy, vt, root, undo):
    """One compiled body region: rebind vt.forward (embeddings eager -> mask ->
    compiled body) + identity connector (real connector inside the body)."""
    from transformers.models.smolvlm.modeling_smolvlm import (
        create_bidirectional_mask, BaseModelOutputWithPooling)
    body = torch.compile(_Body(vt.encoder, vt.post_layernorm, root.connector),
                         mode="reduce-overhead")
    orig_fwd = vt.forward
    orig_conn = root.connector

    def vt_forward(pixel_values, patch_attention_mask=None, **kw):
        # EXACT original ordering (probe job 29197 V2 bug: the None-mask creation
        # must happen BEFORE embeddings, which indexes patch_attention_mask):
        B = pixel_values.size(0)
        ps = vt.patch_size
        if patch_attention_mask is None:
            patch_attention_mask = torch.ones(
                (B, pixel_values.size(2) // ps, pixel_values.size(3) // ps),
                dtype=torch.bool, device=pixel_values.device)
        emb = vt.embeddings(pixel_values=pixel_values,
                            patch_attention_mask=patch_attention_mask)
        am = patch_attention_mask.view(B, -1)
        am = create_bidirectional_mask(config=vt.config, inputs_embeds=emb,
                                       attention_mask=am)
        out = body(emb, am)
        return BaseModelOutputWithPooling(last_hidden_state=out)

    class _Identity(torch.nn.Module):
        def forward(self, x):
            return x

    undo.append(lambda: setattr(vt, "forward", orig_fwd))
    undo.append(lambda: setattr(root, "connector", orig_conn))
    vt.forward = vt_forward
    root.connector = _Identity()
    return None


def main():
    out = {"probe_b_variants": {}}
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    policy = load_policy()
    obs = {}
    for name, off in (("A", 0), ("B", 101), ("C", 202)):
        g = torch.Generator().manual_seed(1000 * off)
        obs[name] = build_batch(policy, "cuda", g, B=1)
    with torch.inference_mode():
        ref = {k: policy.predict_action_chunk(v[0], noise=v[1]).cpu()
               for k, v in obs.items()}
        p50, _ = _time_predict(policy, obs["A"][0], obs["A"][1], 10, 2)
    out["eager_rough_p50_ms"] = p50
    print(f"[eager] rough p50={p50}ms", flush=True)

    probe_a(policy, out)

    tdir = _artifacts_root() / "task6" / "probe_traces"
    tdir.mkdir(parents=True, exist_ok=True)
    _run_variant(policy, obs, ref, "V1_boundary_clone", variant_v1_boundary_clone,
                 out, tdir)
    _run_variant(policy, obs, ref, "V2_consolidated", variant_v2_consolidated,
                 out, tdir)

    op = ROOT / "results" / "task6_probe.json"
    op.write_text(json.dumps(out, indent=2))
    print("wrote", op)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "cg_evidence"}
                      for k, v in out["probe_b_variants"].items()}, indent=1))


if __name__ == "__main__":
    main()