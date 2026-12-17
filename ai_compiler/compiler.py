"""FlowSpec Phase III sec 4/5: the DETERMINISTIC compiler.

Takes a validated CompilePlan (the one-shot plan the AI or rules emitted) and builds the
specialized execution path, recording legality vs measured benefit per pass. No agentic
loop — this executes the plan exactly.

Two denoise strategies, selected by the plan:
  * graph_passes == []  -> DYNAMO path: compile model.denoise_step directly (the proven
                           ~30ms config; prefill compiled separately).
  * graph_passes != []  -> IR path: export the denoise step on the REAL FX graph, apply
                           the registered passes in order (each legality-checked), then
                           compile the transformed graph.

The prefill region (vlm_with_expert.forward over the 241-token prefix) is compiled
independently per plan.prefill. In the IR path the prefix is baked into the exported
graph (correct for a fixed benchmark input; see PlanReport.stale_cache_caveat).

GPU-only.
"""
from __future__ import annotations
import time
import torch
from .plan import CompilePlan, RegionSpec, VISION_MODES

# Task 25z48 (§10.88): process-level owner of the private inductor cache
# dir established by _ensure_private_inductor_cache (None = not yet).
_PRIVATE_INDIR_OWNER = None


def _ensure_private_inductor_cache(plan, report):
    """Task 25z48 (§10.88): unified-entry private inductor cache management.

    RobustSpec.private_fresh_cache_dir used to be a DECLARATION only — the
    capstone/probe harnesses established the fresh private
    TORCHINDUCTOR_CACHE_DIR at process startup. This makes the unified
    compile entry ENFORCE it for pinned plans:

      * first pinned execute_plan in a process establishes a private fresh
        dir (mkdtemp, prefix flowspec_pin_ind_) BEFORE any compile worker
        exists — AsyncCompile.process_pool is lru_cache(1): workers
        inherit the env at first pool creation and a later env change
        cannot reach them (25z43 verdict, §10.83). If workers already
        exist (pool misses > 0) the isolation promise is already broken
        -> RuntimeError (fail loudly, never silently serve a table from a
        dirty/shared dir).
      * a harness-established dir (basename prefix flowspec_pin_ind_, the
        startup protocol of capstone/probe) is ACCEPTED as the process's
        private dir (idempotent; provenance recorded).
      * subsequent pinned calls in the process REUSE the same dir — the
        validated capstone protocol is ONE private dir per pinned process
        + .best_config neutralization at each pin install (25z45/46).
      * NON-pinned plans are untouched: baselines keep their measured
        ambient-cache behavior (paired-baseline cache reuse is part of
        their measurement).

    The dir is process-permanent (NOT rolled back with cleanup — later
    arms of the same process must share it). Returns a report dict (or
    None for non-pinned plans) for the caller to record."""
    global _PRIVATE_INDIR_OWNER
    if not plan.autotune_pin:
        return None
    import os as _cenv
    import tempfile as _ctempfile
    _cur = _cenv.environ.get("TORCHINDUCTOR_CACHE_DIR")
    if _PRIVATE_INDIR_OWNER is not None:
        return {"private_dir": _PRIVATE_INDIR_OWNER,
                "established_by": "execute_plan (this process, earlier call)"}
    if _cur and _cenv.path.basename(_cur).startswith("flowspec_pin_ind_"):
        _PRIVATE_INDIR_OWNER = _cur
        return {"private_dir": _cur,
                "established_by": "harness at process startup "
                                  "(private-dir convention accepted)"}
    from torch._inductor.async_compile import AsyncCompile
    _misses = AsyncCompile.process_pool.cache_info().misses
    if _misses > 0:
        raise RuntimeError(
            "a pinned execute_plan requires the private fresh "
            "TORCHINDUCTOR_CACHE_DIR to be established BEFORE the first "
            "compile worker is created: AsyncCompile.process_pool has "
            f"already been invoked {_misses}x and its workers inherited "
            f"the current env (TORCHINDUCTOR_CACHE_DIR={_cur!r}). A later "
            "env change cannot reach existing workers (25z43, §10.83). "
            "Set TORCHINDUCTOR_CACHE_DIR to a fresh private dir at process "
            "startup (capstone/probe protocol), or call execute_plan "
            "before any compilation in this process.")
    _base = _cenv.environ.get("FLOWSPEC_PIN_CACHE_BASE")
    _new = _ctempfile.mkdtemp(prefix="flowspec_pin_ind_", dir=_base)
    _cenv.environ["TORCHINDUCTOR_CACHE_DIR"] = _new
    _PRIVATE_INDIR_OWNER = _new
    print(f"[FlowSpec] pinned plan: inductor cache isolated at entry: "
          f"ambient={_cur} -> private={_new}", flush=True)
    return {"ambient": _cur, "private_dir": _new,
            "established_by": "execute_plan entry (first pinned call, no "
                              "compile worker existed)"}

# Single source of truth for "which vision modes install a region" — hardcoded
# tuples here silently SKIPPED the Task-19 export modes once already (probe
# t19probe: vision_compiled=null, no error). Derive from plan.VISION_MODES.
_VISION_INSTALLABLE = VISION_MODES - {"off"}


class _VisionBody(torch.nn.Module):
    """Phase VI Task 6 (vision="cg_consolidated"): encoder -> post_layernorm ->
    connector fused into ONE compiled/CUDA-graph region. Holds references to the
    REAL submodules; no model code, weights or semantics modified."""
    def __init__(self, encoder, post_ln, connector):
        super().__init__()
        self.encoder = encoder
        self.post_ln = post_ln
        self.connector = connector

    def forward(self, hidden_states, attention_mask):
        out = self.encoder(inputs_embeds=hidden_states, attention_mask=attention_mask)
        x = self.post_ln(out.last_hidden_state)
        return self.connector(x)


def _install_vision_scope(model, vision, report, saved_attrs,
                          batch=None, noise=None, policy=None):
    """Phase VI Task 6: fine-grained vision-tower region partitioning.

    Task 5 (§10.12) showed the WHOLE embed_prefix cannot be CUDA-graph captured:
    SmolVLMVisionEmbeddings.forward (transformers smolvlm modeling) computes
    NaViT-style position ids with an in-place masked assignment
    `position_ids[mask] = pos_ids[mask]` -> aten.index_put_, which is not
    stream-capturable (cudaErrorStreamCaptureInvalidated). But that op is pure
    PREPROCESSING: the ViT body itself — SmolVLMEncoder (LN + attention + MLP
    layers), post_layernorm and the SmolVLMConnector — is pure tensor math.
    Embeddings stays eager in ALL modes, so index_put_ and the mask/position
    preprocessing never enter a compiled/captured region.

    Modes (mode DECOUPLED from the VLM-prefill mode):
      inductor — compile the body submodules with mode "default" (Inductor
                 fusion, no CUDA graph). Probe smoke t6smoke: -3.6ms vs best.
      cg       — body submodules with mode "reduce-overhead" PLUS Task-4b-style
                 boundary ownership: three separately captured regions chained by
                 tensor outputs trip cudagraph_trees' cross-region "output
                 overwritten by a subsequent run" check (smoke t6smoke hard-fail,
                 Task 4 family); each boundary output is therefore cloned EAGERLY
                 (outside capture) before the next region consumes it (probe V1,
                 job 29198: repaired, ~24.9ms). Boundaries registered in the
                 ownership registry (ai_compiler.ownership).
      cg_consolidated — fuse encoder -> post_layernorm -> connector into ONE
                 compiled region (_VisionBody wrapper; vision_model.forward
                 rebound to call embeddings eagerly then the fused body; the
                 connector call site in embed_image becomes an identity because
                 the real connector runs inside the fused region). One CG region
                 -> no cross-region chain at all (probe V2, job 29198: ~24.8ms).

    No model code, weights, dtype, resolution or mask semantics are modified;
    only instance attributes are re-bound (restored via saved_attrs on rollback)."""
    ve = model.vlm_with_expert
    root = ve.get_vlm_model()                 # SmolVLMModel: .vision_model, .connector
    vt = getattr(root, "vision_model", None)  # SmolVLMVisionTransformer
    conn = getattr(root, "connector", None)
    encoder = getattr(vt, "encoder", None) if vt is not None else None
    post_ln = getattr(vt, "post_layernorm", None) if vt is not None else None
    if vt is None or conn is None or encoder is None or post_ln is None:
        report["regions"]["prefill"]["vision_error"] = (
            "vision modules not found (expected vlm.model.vision_model."
            "{encoder,post_layernorm} + connector)")
        return

    if vision == "inductor":
        targets = [(vt, "encoder", encoder), (vt, "post_layernorm", post_ln),
                   (root, "connector", conn)]
        for parent, attr, orig in targets:
            saved_attrs.append((parent, attr, orig))
            setattr(parent, attr, torch.compile(orig, mode="default"))
        report["regions"]["prefill"]["vision_compiled"] = {
            "mode": "default", "layout": "three_modules",
            "modules": [f"{type(o).__name__}.{a}" for _, a, o in targets]}
        return

    if vision == "cg":
        # Probe V1: three compiled regions + Task-4b boundary clones. Compile the
        # ORIGINAL bound forward (not the module: torch.compile(mod) would wrap
        # __call__, which resolves the REPLACED forward -> infinite recursion,
        # probe job 29197).
        from .ownership import OwnershipRegistry
        reg = OwnershipRegistry()
        why = ("cross-region CUDA-graph output chain: three separately captured "
               "regions chained by tensor outputs trip cudagraph_trees' 'output "
               "overwritten by a subsequent run' check (smoke t6smoke); clone "
               "each boundary output eagerly outside capture (Task 4b fix)")
        b1 = reg.register(tensor="encoder_output.last_hidden_state",
                          producer="vision_encoder_cudagraph",
                          consumer="vision_post_ln_region",
                          policy="clone_outside_capture", why=why)
        b2 = reg.register(tensor="post_layernorm_output",
                          producer="vision_post_ln_cudagraph",
                          consumer="vision_connector_region",
                          policy="clone_outside_capture", why=why)
        b3 = reg.register(tensor="connector_output",
                          producer="vision_connector_cudagraph",
                          consumer="eager_embed_prefix_assembly",
                          policy="clone_outside_capture", why=why)

        def wrap_cloned(mod, entry):
            orig_fwd = mod.forward
            cfn = torch.compile(orig_fwd, mode="reduce-overhead")

            def fwd(*a, **k):
                out = cfn(*a, **k)
                cloned = []
                if (hasattr(out, "last_hidden_state")
                        and torch.is_tensor(out.last_hidden_state)):
                    out.last_hidden_state = out.last_hidden_state.clone()
                    cloned.append(out.last_hidden_state)
                elif torch.is_tensor(out):
                    out = out.clone()
                    cloned.append(out)
                if cloned:
                    reg.record_clone(entry, cloned)
                return out
            saved_attrs.append((mod, "forward", orig_fwd))
            mod.forward = fwd
        wrap_cloned(encoder, b1)
        wrap_cloned(post_ln, b2)
        wrap_cloned(conn, b3)
        report["regions"]["prefill"]["vision_compiled"] = {
            "mode": "reduce-overhead", "layout": "three_regions_boundary_clone",
            "modules": ["encoder", "post_layernorm", "connector"]}
        report["boundary_ownership_vision"] = reg
        return

    if vision in ("cg_consolidated", "cg_consolidated_ma"):
        # Probe V2: one fused region. vt.forward is rebound (instance attribute,
        # same mechanism as the layerwise scope / prefill router) to replicate the
        # ORIGINAL transformers ordering exactly — the None-mask creation must
        # happen BEFORE embeddings (embeddings indexes patch_attention_mask;
        # probe job 29197 V2 bug).
        # Phase VIII §4 (task29): "cg_consolidated_ma" = same region, but the
        # lazy inductor compile runs with max_autotune=True (the config patch
        # is active on EVERY call so compile-time and cache-hit paths are
        # consistent; EXHAUSTIVE search space comes from the env). Selection
        # becomes timing-dependent — adoption requires the pin protocol.
        _vision_ma = (vision == "cg_consolidated_ma")
        try:
            from transformers.models.smolvlm.modeling_smolvlm import (
                create_bidirectional_mask, BaseModelOutputWithPooling)
        except Exception as e:
            report["regions"]["prefill"]["vision_error"] = (
                f"transformers smolvlm internals unavailable: {e}")
            return
        body = torch.compile(_VisionBody(encoder, post_ln, conn),
                             mode="reduce-overhead")
        orig_vt_forward = vt.forward
        orig_conn = root.connector

        def vt_forward(pixel_values, patch_attention_mask=None, **kw):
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
            if _vision_ma:
                import torch._inductor.config as _icfg
                with _icfg.patch(max_autotune=True):
                    out = body(emb, am)
            else:
                out = body(emb, am)
            return BaseModelOutputWithPooling(last_hidden_state=out)

        class _Identity(torch.nn.Module):
            def forward(self, x):
                return x

        saved_attrs.append((vt, "forward", orig_vt_forward))
        saved_attrs.append((root, "connector", orig_conn))
        vt.forward = vt_forward
        root.connector = _Identity()
        from .ownership import OwnershipRegistry
        reg = OwnershipRegistry()
        reg.register(tensor="vision_body_output",
                     producer="vision_body_fused_cudagraph",
                     consumer="eager_embed_prefix_assembly",
                     policy="none",
                     why="single fused region: no cross-region CG output chain; "
                         "output consumed by eager assembly only")
        report["regions"]["prefill"]["vision_compiled"] = {
            "mode": "reduce-overhead" + ("+max_autotune" if _vision_ma else ""),
            "layout": "fused_single_region",
            "modules": ["encoder+post_layernorm+connector (fused _VisionBody)"]}
        report["boundary_ownership_vision"] = reg
        return

    if vision in ("cg_consolidated_export", "cg_consolidated_export_fuse"):
        # Phase VI Task 19: SAME region granularity as cg_consolidated
        # (encoder+post_layernorm+connector; embeddings stay eager), but reached
        # via torch.export -> (optional FX pass) -> torch.compile(gm). Dynamo
        # compiles the module directly and offers no pass hook; the export route
        # lets fuse_shared_input_linears merge each ViT layer's q/k/v
        # projections (one shared input node per layer -> 27 fusable triples;
        # SmolVLMVisionAttention forward: q/k/v_proj(hidden_states)).
        #
        # Workload specialization (same convention as cg_consolidated_full):
        # traced for the benchmark's fixed input (all-ones mask; with an all-ones
        # mask create_bidirectional_mask folds to None — verified in Task 10 —
        # so the region bakes attention_mask=None); an explicit non-None
        # patch_attention_mask at runtime routes to the eager original.
        if batch is None or noise is None or policy is None:
            report["regions"]["prefill"]["vision_error"] = (
                f"{vision} needs (policy, batch, noise) to capture the vision-"
                "tower input tensors for export")
            return
        try:
            from transformers.models.smolvlm.modeling_smolvlm import (
                BaseModelOutputWithPooling)
        except Exception as e:
            report["regions"]["prefill"]["vision_error"] = (
                f"transformers smolvlm internals unavailable: {e}")
            return
        orig_vt_forward = vt.forward

        # (a) capture the REAL pixel_values (one eager run; same hook pattern as
        #     cg_consolidated_full — the plan is still eager at this point).
        cap = {}

        def _vt_hook(*a, **k):
            if "ctx" not in cap:
                cap["ctx"] = (a, k)
            return orig_vt_forward(*a, **k)

        vt.forward = _vt_hook
        try:
            with torch.inference_mode():
                policy.predict_action_chunk(batch, noise=noise)
        finally:
            vt.forward = orig_vt_forward
        a_args, a_kw = cap.get("ctx", ((), {}))
        pix = a_kw.get("pixel_values")
        if pix is None and a_args:
            pix = a_args[0]
        if pix is None:
            report["regions"]["prefill"]["vision_error"] = (
                "vision-tower pixel_values not captured during the eager run")
            return
        pix = pix.detach().clone()
        ps = vt.patch_size
        mask_in = torch.ones(
            (pix.size(0), pix.size(2) // ps, pix.size(3) // ps),
            dtype=torch.bool, device=pix.device)

        # (b) embeddings eagerly (index_put_ blocker stays OUT of the region),
        #     then export the body with the mask baked to None.
        with torch.inference_mode():
            emb = vt.embeddings(pixel_values=pix, patch_attention_mask=mask_in)

        class _VisionBodyExport(torch.nn.Module):
            """encoder+post_layernorm+connector, mask=None baked (all-ones
            workload); holds references to the REAL submodules."""

            def __init__(self, encoder_mod, post_ln_mod, conn_mod):
                super().__init__()
                self.encoder = encoder_mod
                self.post_ln = post_ln_mod
                self.connector = conn_mod

            def forward(self, hidden_states):
                out = self.encoder(inputs_embeds=hidden_states,
                                   attention_mask=None)
                x = self.post_ln(out.last_hidden_state)
                return self.connector(x)

        import torch.export as _te
        region = _VisionBodyExport(encoder, post_ln, conn)
        ep = _te.export(region, (emb.clone(),), strict=False)
        gm = ep.module()
        nb = len(list(gm.graph.nodes))

        # (c) optional FX pass (the point of the export route).
        pass_info = None
        if vision == "cg_consolidated_export_fuse":
            from .passes import get_pass
            p = get_pass("fuse_shared_input_linears", {})
            legal, reason = p.is_legal(gm, {})
            if not legal:
                report["regions"]["prefill"]["vision_error"] = (
                    f"fuse_shared_input_linears rejected the vision-body graph: "
                    f"{reason}")
                return
            gm, pref = p.apply(gm, {})
            pass_info = pref.to_dict()

        # (d) compile + capture as ONE region (same as cg_consolidated).
        compiled = torch.compile(gm, mode="reduce-overhead")
        orig_conn = root.connector

        def vt_forward_export(pixel_values, patch_attention_mask=None, **kw):
            if patch_attention_mask is not None:
                out = orig_vt_forward(pixel_values,
                                      patch_attention_mask=patch_attention_mask,
                                      **kw)
                return BaseModelOutputWithPooling(
                    last_hidden_state=orig_conn(out.last_hidden_state))
            B = pixel_values.size(0)
            ps_ = vt.patch_size
            pam = torch.ones(
                (B, pixel_values.size(2) // ps_, pixel_values.size(3) // ps_),
                dtype=torch.bool, device=pixel_values.device)
            e = vt.embeddings(pixel_values=pixel_values, patch_attention_mask=pam)
            out = compiled(e)
            return BaseModelOutputWithPooling(last_hidden_state=out)

        class _Identity(torch.nn.Module):
            def forward(self, x):
                return x

        saved_attrs.append((vt, "forward", orig_vt_forward))
        saved_attrs.append((root, "connector", orig_conn))
        vt.forward = vt_forward_export
        root.connector = _Identity()
        from .ownership import OwnershipRegistry
        reg = OwnershipRegistry()
        reg.register(tensor="vision_body_output",
                     producer="vision_body_export_fused_cudagraph",
                     consumer="eager_embed_prefix_assembly",
                     policy="none",
                     why="single fused region: no cross-region CG output chain; "
                         "output consumed by eager assembly only")
        report["regions"]["prefill"]["vision_compiled"] = {
            "mode": "reduce-overhead", "layout": "export_single_region",
            "route": "torch.export -> compile(gm)",
            "fuse_pass": pass_info,
            "graph_nodes": nb,
            "modules": ["encoder+post_layernorm+connector (exported)"]}
        report["boundary_ownership_vision"] = reg
        return

    if vision == "cg_consolidated_full":
        # Phase VI Task 10: retry of the WHOLE vision-region capture — Task 5's
        # blocked direction (§10.12: scope=full 15/15 cudaErrorStreamCapture-
        # Invalidated at aten.index_put_), now unblocked by the Task-6
        # functionalize_index_put pass built explicitly as this direction's
        # "capability reserve". The ENTIRE vision-tower forward (embeddings
        # incl. the NaViT position-id index_put_ scatter + mask creation +
        # encoder + post_layernorm + connector) is exported to ONE FX graph,
        # the pass rewrites index_put_ -> where, and the transformed graph is
        # compiled + CUDA-graph captured as a SINGLE region — the same
        # export -> pass -> torch.compile(gm) mechanism the denoise LICM path
        # uses (proven with reduce-overhead CG).
        #
        # Workload specialization (same class as the denoise IR export's baked
        # prefix): the graph is traced for the benchmark's fixed input
        # (B=1, 512x512; embed_image always calls with patch_attention_mask=
        # None -> all-ones). For an all-ones mask create_bidirectional_mask
        # folds to None (bidirectional skip, verified); an explicit non-None
        # mask at runtime routes to the eager original forward — no silent
        # wrongness.
        try:
            from transformers.models.smolvlm.modeling_smolvlm import (
                create_bidirectional_mask, BaseModelOutputWithPooling)
        except Exception as e:
            report["regions"]["prefill"]["vision_error"] = (
                f"transformers smolvlm internals unavailable: {e}")
            return
        if batch is None or noise is None or policy is None:
            report["regions"]["prefill"]["vision_error"] = (
                "cg_consolidated_full needs (policy, batch, noise) to capture "
                "the vision-tower input tensors for export")
            return
        orig_vt_forward = vt.forward

        # (a) capture the REAL pixel_values the vision tower receives (one
        #     eager run; the whole plan is still eager at this point — the
        #     prefill router / denoise CG are installed AFTER the vision axis).
        cap = {}

        def _vt_hook(*a, **k):
            if "ctx" not in cap:
                cap["ctx"] = (a, k)
            return orig_vt_forward(*a, **k)

        vt.forward = _vt_hook
        try:
            # policy (SmolVLAPolicy) owns predict_action_chunk; policy.model
            # (VLAFlowMatching) does not. Same capture pattern as _capture_ir.
            with torch.inference_mode():
                policy.predict_action_chunk(batch, noise=noise)
        finally:
            vt.forward = orig_vt_forward
        a_args, a_kw = cap.get("ctx", ((), {}))
        pix = a_kw.get("pixel_values")
        if pix is None and a_args:
            pix = a_args[0]
        if pix is None:
            report["regions"]["prefill"]["vision_error"] = (
                "vision-tower pixel_values not captured during the eager run")
            return
        pix = pix.detach().clone()
        ps = vt.patch_size
        mask_in = torch.ones(
            (pix.size(0), pix.size(2) // ps, pix.size(3) // ps),
            dtype=torch.bool, device=pix.device)

        # (b) export the FULL tower forward as one FX graph
        class _VisionFullRegion(torch.nn.Module):
            """embeddings + mask + encoder + post_layernorm + connector fused
            into ONE export/compile/capture region. Holds references to the
            REAL submodules; no model code, weights or semantics modified."""

            def __init__(self, vt_mod, conn_mod):
                super().__init__()
                self.embeddings = vt_mod.embeddings
                self.encoder = vt_mod.encoder
                self.post_layernorm = vt_mod.post_layernorm
                self.connector = conn_mod
                self.config = vt_mod.config

            def forward(self, pixel_values, patch_attention_mask):
                emb = self.embeddings(pixel_values=pixel_values,
                                      patch_attention_mask=patch_attention_mask)
                am = patch_attention_mask.view(emb.size(0), -1)
                am = create_bidirectional_mask(config=self.config,
                                               inputs_embeds=emb,
                                               attention_mask=am)
                out = self.encoder(inputs_embeds=emb, attention_mask=am)
                x = self.post_layernorm(out.last_hidden_state)
                return self.connector(x)

        import torch.export as _te
        region = _VisionFullRegion(vt, conn)
        ep = _te.export(region, (pix.clone(), mask_in.clone()), strict=False)
        gm = ep.module()
        nb = len(list(gm.graph.nodes))
        n_ip = sum(1 for n in gm.graph.nodes if "index_put_" in str(n.target))
        # the pass mutates the graph IN PLACE (gm_cap is gm), so snapshot the
        # pre-pass code BEFORE apply — otherwise the "before" artifact is the
        # post-pass graph (observed in the Task 10 job 29312 artifacts).
        before_code = gm.code

        # (c) functionalize the index_put_ capture blocker (Task 6 pass).
        #     Fail fast on rejection: without the rewrite the region stays
        #     un-capturable and this mode would be silently the Task-5 failure.
        from .passes import get_pass
        p = get_pass("functionalize_index_put", {})
        legal, reason = p.is_legal(gm, {})
        if not legal:
            raise RuntimeError(
                "functionalize_index_put rejected the full vision-tower graph; "
                "whole-region capture would stay blocked (Task 5 failure "
                f"mode): {reason}")
        gm_cap, pass_rep = p.apply(gm, {})

        # (d) persist before/after IR + meta (evidence chain, Task 6 culture)
        try:
            import os, json as _json
            from pathlib import Path as _P
            outdir = _P(os.environ.get(
                "FLOWSPEC_ARTIFACTS",
                "/cluster/data/users/yjy/FlowSpec/artifacts")) / "task10"
            outdir.mkdir(parents=True, exist_ok=True)
            (outdir / "vision_full_before.py").write_text(before_code)
            (outdir / "vision_full_after.py").write_text(gm_cap.code)
            (outdir / "vision_full_meta.json").write_text(_json.dumps({
                "graph_nodes": nb,
                "index_put_before": n_ip,
                "index_put_after": sum(1 for n in gm_cap.graph.nodes
                                       if "index_put_" in str(n.target)),
                "pass_report": pass_rep.to_dict(),
                "pixel_values_shape": list(pix.shape),
                "mask_shape": list(mask_in.shape),
            }, indent=2))
            report["fx_ir_dir"] = str(outdir)
        except OSError:
            pass

        # (e) compile + capture the transformed graph as ONE region
        compiled = torch.compile(gm_cap, mode="reduce-overhead")

        # (f) rebind vt.forward + identity connector (the real connector runs
        #     inside the region), exactly like cg_consolidated.
        orig_conn = root.connector

        def vt_forward_full(pixel_values, patch_attention_mask=None, **kw):
            if patch_attention_mask is not None:
                # explicit mask: the graph is traced for the all-ones (None ->
                # mask) workload; route to the eager original WITH the real
                # connector (root.connector is _Identity in this install).
                out = orig_vt_forward(pixel_values,
                                      patch_attention_mask=patch_attention_mask,
                                      **kw)
                return BaseModelOutputWithPooling(
                    last_hidden_state=orig_conn(out.last_hidden_state))
            B = pixel_values.size(0)
            ps_ = vt.patch_size
            patch_attention_mask = torch.ones(
                (B, pixel_values.size(2) // ps_, pixel_values.size(3) // ps_),
                dtype=torch.bool, device=pixel_values.device)
            out = compiled(pixel_values, patch_attention_mask)
            return BaseModelOutputWithPooling(last_hidden_state=out)

        class _Identity(torch.nn.Module):
            def forward(self, x):
                return x

        saved_attrs.append((vt, "forward", orig_vt_forward))
        saved_attrs.append((root, "connector", orig_conn))
        vt.forward = vt_forward_full
        root.connector = _Identity()

        from .ownership import OwnershipRegistry
        reg = OwnershipRegistry()
        reg.register(tensor="vision_full_region_output",
                     producer="vision_full_fused_cudagraph",
                     consumer="eager_embed_prefix_assembly",
                     policy="none",
                     why="single fused region (embeddings+mask+body+connector): "
                         "no cross-region CG output chain; output consumed by "
                         "eager assembly only (same rationale as "
                         "cg_consolidated)")
        report["regions"]["prefill"]["vision_compiled"] = {
            "mode": "reduce-overhead", "layout": "fused_full_region",
            "modules": ["embeddings+mask+encoder+post_layernorm+connector "
                        "(exported _VisionFullRegion)"],
            "export": {"graph_nodes": nb, "index_put_before": n_ip,
                       "index_put_after": 0},
            "index_put_pass": pass_rep.to_dict()}
        report["boundary_ownership_vision"] = reg
        report["vision_full_caveat"] = (
            "graph traced for the fixed benchmark input (B=1, 512x512, "
            "all-ones mask; create_bidirectional_mask folds to None); explicit "
            "non-None patch_attention_mask routes to the eager original")
        return

    report["regions"]["prefill"]["vision_error"] = f"unknown vision mode {vision!r}"


def _install_prefill_scope(model, spec, report, saved_layers=None, saved_attrs=None,
                           batch=None, noise=None, policy=None):
    """Prefill scope: eager / embed / prefill / full / layerwise / selective.

    prefill signal: the VLM forward is called with past_key_values=None (prefill)
    vs a cache (suffix); suffix stays eager, prefill is compiled per scope.
    saved_layers: optional list receiving (layer, original_forward) pairs for the
    layerwise scope so execute_plan's rollback can restore them.
    saved_attrs: optional list receiving (parent, attr, original_module) pairs for
    the Task-6 vision axis so execute_plan's rollback can restore them.
    batch/noise/policy: the benchmark inputs and owning policy; required by the
    Task-10 vision mode cg_consolidated_full, which captures the vision-tower
    input tensors via one eager policy.predict_action_chunk run for FX export
    (same pattern as _capture_ir)."""
    mode = spec.mode
    scope = spec.scope
    if scope == "default":
        scope = "prefill"
    report["regions"]["prefill"] = {"compile": spec.compile, "scope": scope, "mode": mode}
    # Task 6 vision axis is ORTHOGONAL to scope: it may run even when the prefill
    # scope itself is eager (vision-only experiment), or combined with the
    # scope=prefill CG config (the Task 6 arms). Install before the scope gate.
    vision = getattr(spec, "vision", "off")
    if vision in _VISION_INSTALLABLE:
        if saved_attrs is not None:
            _install_vision_scope(model, vision, report, saved_attrs,
                                  batch=batch, noise=noise, policy=policy)
        else:
            report["regions"]["prefill"]["vision_error"] = "saved_attrs not provided"
    if not spec.compile or scope == "eager" or mode == "eager":
        return
    if scope == "layerwise":
        layers = None
        ve = model.vlm_with_expert
        for path in (("vlm", "model", "layers"), ("vlm", "layers"), ("lm_expert", "layers")):
            obj = ve
            for a in path:
                obj = getattr(obj, a, None)
                if obj is None:
                    break
            if obj is not None:
                layers = list(obj)
                break
        if not layers:
            report["regions"]["prefill"]["layerwise_error"] = "no VLM layer list found"
            return
        for L in layers:
            if saved_layers is not None:
                saved_layers.append((L, L.forward))
            L.forward = torch.compile(L.forward, mode=mode)
        report["regions"]["prefill"]["layerwise"] = len(layers)
        return
    if scope == "embed_export":
        # Phase VI Task 12 Arm B: capture the WHOLE embed_prefix (vision tower
        # + language/state embeddings, incl. the index_put_ NaViT scatter) via
        # the PROVEN export path: export -> functionalize_index_put ->
        # torch.compile(gm, "reduce-overhead") as ONE captured region. Task 10
        # showed this path has no index_put_ capture blocker (Task 5's
        # dynamo scope=full failure was path-specific).
        # Boundary ownership (jobs 29330/29331 evidence): the 3-tuple outputs
        # are CG static buffers whose consumers outlive the graph's current
        # generation — embs feeds the vlmf CG region (inputs_embeds), pad_masks
        # feeds the denoise CG region's explicit LICM input plus eager reads,
        # att_masks feeds eager make_att_2d_masks. cudagraph_trees sets a
        # storage-access error on every still-referenced output when a new
        # generation starts ("accessing tensor output of CUDAGraphs that has
        # been overwritten by a subsequent run" — the Task 4 failure family).
        # FIX: clone the ENTIRE output tuple eagerly OUTSIDE the capture — the
        # Task-4b mechanism that fixed the KV boundary (~31KB vs KV 4.71MB).
        # The KV boundary below keeps its Task-4b clone (vlmf stays CG-captured).
        if batch is None or noise is None or policy is None:
            report["regions"]["prefill"]["embed_export_error"] = (
                "embed_export needs (policy, batch, noise) to capture the "
                "embed_prefix call arguments for export")
            return
        orig_embed_local = model.embed_prefix
        cap = {}

        def _ep_hook(*a, **k):
            if "ctx" not in cap:
                cap["ctx"] = (a, k)
            return orig_embed_local(*a, **k)

        model.embed_prefix = _ep_hook
        try:
            # one eager run captures the real call args; the whole plan is
            # still eager at this point (prefill router / denoise CG install
            # AFTER this branch), same pattern as the Task-10 vision capture.
            with torch.inference_mode():
                policy.predict_action_chunk(batch, noise=noise)
        finally:
            model.embed_prefix = orig_embed_local
        if "ctx" not in cap:
            report["regions"]["prefill"]["embed_export_error"] = (
                "embed_prefix call not captured during the eager run")
            return
        a_args, a_kw = cap["ctx"]

        def _clone_tree(x):
            if torch.is_tensor(x):
                return x.detach().clone()
            if isinstance(x, (list, tuple)):
                return type(x)(_clone_tree(i) for i in x)
            return x

        # call site: embed_prefix(images, img_masks, lang_tokens, lang_masks,
        #                         state=state)  -> 5 graph inputs
        ex_args = list(a_args)
        if "state" in a_kw:
            ex_args.append(a_kw["state"])
        elif len(ex_args) < 5:
            report["regions"]["prefill"]["embed_export_error"] = (
                f"unexpected embed_prefix call signature: args={len(a_args)} "
                f"kw={sorted(a_kw)}")
            return
        ex_args = _clone_tree(tuple(ex_args))

        class _EmbedPrefixRegion(torch.nn.Module):
            """whole embed_prefix fused into ONE export/compile/capture region;
            holds a reference to the real model, no model code/weights/semantics
            modified."""
            def __init__(self, m):
                super().__init__()
                self._m = m

            def forward(self, images, img_masks, lang_tokens, lang_masks, state):
                return self._m.embed_prefix(images, img_masks, lang_tokens,
                                            lang_masks, state=state)

        region = _EmbedPrefixRegion(model)
        ep = torch.export.export(region, ex_args, strict=False)
        gm = ep.module()
        nb = len(list(gm.graph.nodes))
        n_ip = sum(1 for n in gm.graph.nodes if "index_put_" in str(n.target))
        before_code = gm.code  # the pass mutates in place; snapshot pre-pass code

        # fail fast on rejection: without the rewrite the region stays
        # un-capturable (Task 5 failure mode would return silently).
        from .passes import get_pass
        p = get_pass("functionalize_index_put", {})
        legal, reason = p.is_legal(gm, {})
        if not legal:
            raise RuntimeError(
                "functionalize_index_put rejected the embed_prefix graph; "
                f"capture would stay blocked: {reason}")
        gm_cap, pass_rep = p.apply(gm, {})

        # IR evidence (Task 6 culture)
        try:
            import os, json as _json
            from pathlib import Path as _P
            outdir = _P(os.environ.get(
                "FLOWSPEC_ARTIFACTS",
                "/cluster/data/users/yjy/FlowSpec/artifacts")) / "task12"
            outdir.mkdir(parents=True, exist_ok=True)
            (outdir / "embed_prefix_before.py").write_text(before_code)
            (outdir / "embed_prefix_after.py").write_text(gm_cap.code)
            (outdir / "embed_prefix_meta.json").write_text(_json.dumps({
                "graph_nodes": nb,
                "index_put_before": n_ip,
                "index_put_after": sum(1 for n in gm_cap.graph.nodes
                                       if "index_put_" in str(n.target)),
                "pass_report": pass_rep.to_dict(),
            }, indent=2))
            report["fx_ir_dir_task12"] = str(outdir)
        except OSError:
            pass

        compiled = torch.compile(gm_cap, mode="reduce-overhead")

        def embed_export(images, img_masks, lang_tokens, lang_masks,
                         state=None, **kw):
            embs, pad_masks, att_masks = compiled(
                images, img_masks, lang_tokens, lang_masks, state)
            # Clone the ENTIRE output tuple outside the capture (Task 4b
            # mechanism). Every element is touched AFTER the graph's next
            # generation begins: embs feeds the vlmf CG region (inputs_embeds),
            # pad_masks feeds the denoise CG region's explicit LICM input AND
            # eager reads (cumsum / denoise_step), att_masks feeds eager
            # make_att_2d_masks. cudagraph_trees sets a storage-access error on
            # every still-referenced output when a new generation starts —
            # job 29330 (no clone: vlmf-input failure) and job 29331 (embs-only
            # clone: still failed on the eager pad_masks read in denoise_step)
            # pin the mechanism. With all three cloned, user code never touches
            # a static buffer; the clones cost ~31KB D2D per request.
            return embs.clone(), pad_masks.clone(), att_masks.clone()

        model.embed_prefix = embed_export

        from .ownership import OwnershipRegistry
        reg = OwnershipRegistry()
        reg.register(
            tensor="embed_prefix_region_output (prefix_embs/pad_masks/att_masks)",
            producer="embed_prefix_fused_cudagraph",
            consumer="vlmf CG (inputs_embeds) + denoise CG explicit LICM input "
                     "(pad_masks) + eager assembly (make_att_2d_masks/cumsum)",
            policy="clone_outside_capture",
            why="CG static-buffer outputs touched after the next generation "
                "begins trip cudagraph_trees' storage-access error ('overwritten "
                "by a subsequent run'): job 29330 (no clone) and 29331 (embs-only "
                "clone, failed on the eager pad_masks read). Clone = Task 4b "
                "mechanism applied to the whole 3-tuple; ~31KB D2D per request.")
        report["boundary_ownership_embed"] = reg
        report["regions"]["prefill"]["embed_export_compiled"] = {
            "mode": "reduce-overhead", "layout": "fused_embed_region",
            "modules": ["embed_prefix (vision tower + lang/state embeddings, "
                        "exported _EmbedPrefixRegion)"],
            "export": {"graph_nodes": nb, "index_put_before": n_ip},
            "index_put_pass": pass_rep.to_dict()}
        report["embed_export_caveat"] = (
            "graph traced for the fixed benchmark input (B=1, 512x512, single "
            "image per request); different image counts/shapes fall outside the "
            "traced pytree structure (workload specialization, Task 10 class)")
    if scope in ("embed", "full"):
        model.embed_prefix = torch.compile(model.embed_prefix, mode=mode)
        report["regions"]["prefill"]["embed_compiled"] = True
    if scope in ("prefill", "full", "selective", "embed_export"):
        vlmf = model.vlm_with_expert.forward
        cfn = torch.compile(vlmf, mode=mode)
        # Phase VI Task 4b: when the prefill region is CUDA-graph captured
        # (reduce-overhead/max-autotune), the KV cache it returns becomes
        # cudagraph static buffers; consuming them as inputs by the denoise CG
        # region trips cudagraph_trees' "output overwritten by a subsequent
        # run" safety check (measured 15/15 hard-fail, Task 4 / §10.10). Clone
        # the cache tensors HERE — eagerly, outside the captured region — so the
        # denoise region receives ordinary tensors. Numerically identical (same
        # K/V values); costs one D2D copy of the prefix K/V per request.
        # Phase VI Task 7: the clone is now an EXPLICIT boundary-ownership entry
        # (ai_compiler.ownership) instead of an implicit mode gate. Behavior is
        # unchanged from Task 4b; the registry additionally records the boundary
        # tensors, per-request D2D copy bytes and shape/dtype lifecycle evidence.
        # Phase VI Task 13: plan.prefill.kv_clone can disable the clone (the
        # Task-4 configuration) as an experiment axis for
        # cudagraph_mark_step_begin; default True keeps the proven behavior.
        clone_kv = (mode in ("reduce-overhead", "max-autotune")
                    and getattr(spec, "kv_clone", True))
        ownership = None
        if clone_kv:
            from .ownership import OwnershipRegistry
            ownership = OwnershipRegistry()
            ownership.register(
                tensor="StaticCache.layers[]._prefix_k/_prefix_v (prefill KV)",
                producer="prefill_region_cudagraph",
                consumer="denoise_region_cudagraph",
                policy="clone_outside_capture",
                why="prefill CG output KV becomes a cudagraph static buffer; "
                    "consuming it in the denoise CG region trips cudagraph_trees' "
                    "'output overwritten by a subsequent run' check (Task 4, 15/15)")
            report["boundary_ownership"] = ownership

        def router(*a, **k):
            prefill = k.get("past_key_values") is None
            out = (cfn if prefill else vlmf)(*a, **k)
            if prefill and clone_kv and isinstance(out, tuple) and len(out) > 1:
                cache = out[1]
                if cache is not None and hasattr(cache, "layers"):
                    cloned = []
                    for lay in cache.layers:
                        pk = getattr(lay, "_prefix_k", None)
                        if pk is not None:
                            lay._prefix_k = pk.clone()
                            lay._prefix_v = lay._prefix_v.clone()
                            cloned.append(lay._prefix_k)
                            cloned.append(lay._prefix_v)
                    if ownership is not None and cloned:
                        ownership.record_clone(ownership.entries[0], cloned)
            return out

        model.vlm_with_expert.forward = router
        report["regions"]["prefill"]["prefill_compiled"] = True
        report["regions"]["prefill"]["clone_kv"] = clone_kv


import re as _re
_GEMM_PAT = _re.compile(r"linear|addmm|^mm$|^bmm$|matmul", _re.I)


def _gemm_node_count(gm):
    """FX-level count of GEMM-like call_function nodes (static, pre-launch).

    Match the OP NAME segment, not the overload: "torch.ops.aten.mm.default"
    -> "mm" (rsplit(".",1)[-1] would yield "default" and match nothing —
    Task 18c found this counter silently reporting 0)."""
    def _opname(target):
        parts = str(target).split(".")
        return parts[-2] if len(parts) >= 2 else str(target)
    return sum(1 for n in gm.graph.nodes
               if n.op == "call_function" and _GEMM_PAT.search(_opname(n.target)))


def _fx_linear_inventory(gm):
    """Return weight/input shapes for exported linear nodes to audit VLA lowering."""
    rows = []
    for n in gm.graph.nodes:
        if n.op != "call_function" or "linear" not in str(n.target).lower():
            continue
        weight_shape = None
        if len(n.args) > 1 and getattr(n.args[1], "op", None) == "get_attr":
            try:
                obj = gm
                for part in str(n.args[1].target).split("."):
                    obj = getattr(obj, part)
                weight_shape = list(obj.shape) if hasattr(obj, "shape") else None
            except Exception:
                pass
        input_shape = None
        if n.args:
            meta = getattr(n.args[0], "meta", {})
            val = meta.get("val")
            if val is None:
                val = meta.get("example_value")
            if val is not None and hasattr(val, "shape"):
                input_shape = list(val.shape)
            else:
                tm = meta.get("tensor_meta")
                if tm is not None and hasattr(tm, "shape"):
                    input_shape = list(tm.shape)
        rows.append({"node": n.name, "target": str(n.target),
                     "weight_shape": weight_shape, "input_shape": input_shape})
    return rows


def _compile_safe_export_module(exported_program):
    """Unlift an exported graph without Python hooks that Dynamo cannot trace.

    ExportedProgram.module() installs stateful input-guard pre/post hooks. The
    compiled VLA region already has static tensor signatures and Dynamo guards,
    so these wrapper hooks are redundant and prevent fullgraph solver capture.
    """
    try:
        gm = exported_program.module(check_guards=False)
    except TypeError:
        gm = exported_program.module()
    for name in (
        "_forward_pre_hooks",
        "_forward_hooks",
        "_forward_pre_hooks_with_kwargs",
        "_forward_hooks_with_kwargs",
        "_forward_hooks_always_called",
    ):
        hooks = getattr(gm, name, None)
        if hooks is not None:
            hooks.clear()
    return gm


def _capture_ir(policy, batch, noise, explicit_pfm=False, capture_out=None):
    """Export one denoise step on the real FX graph; return (gm, prefix_k, prefix_v).

    explicit_pfm=True (Phase VI Task 1.3): prefix_pad_masks is ALSO exported as an
    explicit graph input instead of a closure constant, so the graph carries no
    per-request data except the prefix K/V constants (which the per_request_licm pass
    promotes to inputs as well).

    capture_out (optional dict, Task 25): when given, receives the REAL captured
    tensors {"pfm", "pkv", "x_t", "ts"} so callers can shape-propagate the
    post-pass graph without re-running the hook capture."""
    # NOTE: the Static Cache is assumed already installed by execute_plan (step 1),
    # so the denoise step has no in-place mutation and is exportable here.
    model = policy.model
    cap = {}
    orig = model.denoise_step
    # denoise_step is invoked with keyword args by euler_integrate's velocity lambda,
    # so the hook must accept the same parameter names.
    def hook(prefix_pad_masks, past_key_values, x_t, timestep):
        if "ctx" not in cap:
            cap["ctx"] = (prefix_pad_masks, past_key_values, x_t, timestep)
        return orig(prefix_pad_masks, past_key_values, x_t, timestep)
    model.denoise_step = hook
    try:
        with torch.inference_mode():
            policy.predict_action_chunk(batch, noise=noise)
    finally:
        model.denoise_step = orig
    pfm, pkv, x_t, ts = cap["ctx"]
    if capture_out is not None:
        capture_out.update({"pfm": pfm, "pkv": pkv, "x_t": x_t, "ts": ts})
        # The VLA cross-step cache is attached to this request's DynamicCache
        # by the prefix-forward wrapper. The FX pass promotes these tensors to
        # explicit inputs alongside raw prefix K/V; no observation is frozen.
        capture_out["expert_cross_kv_by_layer"] = dict(
            getattr(pkv, "_flowspec_expert_cross_kv", {}) or {})

    if explicit_pfm:
        class _Step(torch.nn.Module):
            def __init__(self):
                super().__init__(); self._m = model; self._c = pkv
            def forward(self, xt, t, prefix_pad_masks):
                return self._m.denoise_step(prefix_pad_masks, self._c, xt, t)
        step = _Step()
        ep = torch.export.export(step, (x_t.clone(), ts.clone(), pfm.clone()),
                                 strict=False)
    else:
        class _Step(torch.nn.Module):
            def __init__(self):
                super().__init__(); self._m = model; self._p = pfm; self._c = pkv
            def forward(self, xt, t):
                return self._m.denoise_step(self._p, self._c, xt, t)
        step = _Step()
        ep = torch.export.export(step, (x_t.clone(), ts.clone()), strict=False)
    gm = _compile_safe_export_module(ep)
    pk_by, pv_by = {}, {}
    for li, layer in enumerate(pkv.layers):
        if getattr(layer, "_prefix_k", None) is not None:
            pk_by[li] = layer._prefix_k
            pv_by[li] = layer._prefix_v
    return gm, pk_by, pv_by


def execute_plan(policy, batch, noise, plan: CompilePlan, device="cuda", *, grouped_preheader="off", extend_licm_transport=False, fuse_prefix_bridge=False, prune_prefix_abi=False, hoist_request_condition=False, grouped_attention="off"):
    """Execute a CompilePlan. Returns (run_fn, PlanReport-as-dict, cleanup_fn).

    Phase VI Task 0.4: every install step is registered for rollback; if any install
    step raises, everything installed so far is restored before re-raising, and
    cleanup() restores the full set (including layerwise-compiled layer forwards,
    which the pre-Phase-VI cleanup silently leaked)."""
    from .passes import get_pass
    from .passes.base import TransformReport
    model = policy.model
    architecture = getattr(plan, "architecture", {})
    if architecture:
        problems = plan.validate()
        if problems:
            raise ValueError("illegal architecture plan: " + "; ".join(problems))
        noncomposable_architecture = set(architecture) - {"action_attention_fp32", "action_qkv_fp32", "action_qkv_fp32_accum",
                   "action_qkv_fp32_layers", "executed_horizon", "executed_horizon_steps",
                   "executed_horizon_preserve_qkv_shape"}
        if (fuse_prefix_bridge or prune_prefix_abi or hoist_request_condition
                or extend_licm_transport or grouped_attention != "off"
                or (grouped_preheader != "off" and noncomposable_architecture)):
            raise ValueError("architecture plan cannot mix with incompatible experimental keyword overrides")
        grouped_preheader = architecture.get("grouped_preheader", grouped_preheader)
    torch._dynamo.reset()

    report = {"source": plan.source, "passes": [], "vla_passes": [],
              "regions": {}, "stale_cache_caveat": False}

    # Task 25z48 (§10.88): enforce the private inductor cache protocol at
    # the unified entry — pinned plans get the fresh private dir established
    # here (before any compile worker exists); non-pinned plans untouched.
    _priv = _ensure_private_inductor_cache(plan, report)
    if _priv is not None:
        report["private_cache"] = _priv

    # originals captured BEFORE any install so rollback always has a target
    orig_denoise = model.denoise_step
    orig_vlmf = model.vlm_with_expert.forward
    orig_embed = model.embed_prefix
    orig_embed_suffix = model.embed_suffix
    orig_pac = policy.predict_action_chunk   # Task 15: msB wrapper target
    orig_tf32 = torch.backends.cuda.matmul.allow_tf32   # Task 20: fp32 axis
    # Task 24: attention QK^T dtype axis target (bound method, pre-swap)
    orig_attention_iface = model.vlm_with_expert.get_attention_interface
    uninstall_cache = None
    uninstall_chunk = None
    restore_kernel = None
    uninstall_pin = None
    _pin_report = None
    _saved_layers = []
    _saved_attrs = []
    _architecture_cleanups = []

    def _rollback():
        for undo in reversed(_architecture_cleanups):
            undo()
        _architecture_cleanups.clear()
        torch._dynamo.reset()
        model.denoise_step = orig_denoise
        model.vlm_with_expert.forward = orig_vlmf
        model.embed_prefix = orig_embed
        model.embed_suffix = orig_embed_suffix
        policy.predict_action_chunk = orig_pac
        torch.backends.cuda.matmul.allow_tf32 = orig_tf32
        model.vlm_with_expert.get_attention_interface = orig_attention_iface
        for L, f in _saved_layers:
            L.forward = f
        for parent, attr, orig in _saved_attrs:
            setattr(parent, attr, orig)
        if restore_kernel is not None:
            restore_kernel()
        if uninstall_chunk is not None:
            uninstall_chunk()
        if uninstall_cache is not None:
            uninstall_cache()
        if uninstall_pin is not None:
            # Task 25c: report["autotune_pin"]["final_stats"] holds a LIVE
            # reference to the wrapper's stats dict (mutated in place), so
            # it reflects the final state after rollback. misses/rebmks > 0
            # => the run was NOT fully deterministic — audit trail.
            uninstall_pin()

    def _apply_kernel_tier():
        """Kernel tier: swap the hot vision-tower Linears to the P1.3-tuned Triton
        GEMM ("triton_vision"); "default" keeps the stock cuBLAS/addmm path.
        Degrades to default (recorded in the report) when the P1.3 results are
        absent. Phase VI Task 2: the executor consumes plan.kernel_schedule
        (per-op backend/tiles/warps/stages/layout/fusion); an empty schedule falls
        back to the P1.3 winners under the legacy selective rule."""
        nonlocal restore_kernel
        if plan.kernel_tier == "triton_vision":
            from .kernel_patch import load_winning_configs, apply_kernel_schedule
            winners = load_winning_configs()
            n_patched, restore_kernel = apply_kernel_schedule(
                model, plan.kernel_schedule, report, winners=winners)
            report["kernel_tier"] = {"tier": "triton_vision", "mode": "schedule",
                                     "patched": n_patched, "winners": len(winners)}
        elif plan.kernel_tier in ("triton_vla", "triton_vla_vision"):
            # Vision modules are compiled with torch.compile, so their tuned
            # Triton linears are installed before prefill capture. Action
            # expert linears are deferred until after torch.export + FX fusion.
            from .vla_kernel_patch import patch_vla_vision_linears
            n_vision, restore_kernel = patch_vla_vision_linears(
                model, batch_size=int(noise.shape[0]), report=report)
            report["kernel_tier"] = {"tier": plan.kernel_tier,
                                     "patched": n_vision,
                                     "vision_patched": n_vision,
                                     "action_fx_patched": 0,
                                     "deferred_action_to_fx": plan.kernel_tier == "triton_vla"}
        elif plan.kernel_tier == "triton_vla_action":
            # Action linears are rewritten on the exported FX graph only.
            report["kernel_tier"] = {"tier": "triton_vla_action",
                                     "patched": 0, "vision_patched": 0,
                                     "action_fx_patched": 0,
                                     "deferred_action_to_fx": True}
        else:
            report["kernel_tier"] = {"tier": plan.kernel_tier, "patched": 0}

    try:
        # 1) cache functionalization
        if plan.cache.functionalize == "static_cache":
            from .passes.static_cache import install_static_cache
            _s, uninstall_cache = install_static_cache(policy.config.num_vlm_layers)
            report["cache"] = "static_cache"
        else:
            report["cache"] = plan.cache.functionalize

        # Phase VI Task 20 (§10.28): fp32-matmul precision BEFORE any region
        # compile/capture — the CUDA graph freezes the cuBLAS kernel choice
        # (TF32 tensor-core vs IEEE sgemm) at capture time, and the flag is
        # process-global, so it must be set here and restored by _rollback.
        # "high" = allow TF32 (measured −0.35ms paired @ B=1, numerics
        # convention change); "highest" = IEEE fp32 (historical default).
        torch.backends.cuda.matmul.allow_tf32 = (plan.fp32_precision == "high")
        report["fp32_precision"] = {"requested": plan.fp32_precision,
                                    "allow_tf32": bool(
                                        torch.backends.cuda.matmul.allow_tf32),
                                    "previous": bool(orig_tf32)}

        # Phase VI Task 25c (§10.35): deterministic autotune pinning.
        # Installed BEFORE any region compile: the wrapper serves captured
        # autotune decisions (AlgorithmSelectorCache choice timings + pad_mm
        # should-pad) without benchmarking, so max-autotune selects the
        # SAME kernels as the capture run — deterministically (Task 25b's
        # BLOCKED cause was selection stochasticity, not the win). Table
        # meta (torch/GPU/fp32 precision) is validated at load; a mismatch
        # raises rather than silently running unpinned.
        if plan.autotune_pin:
            from .autotune_pin import AutotunePin
            # Task 25z46 (§10.86): enforce the verified cache robustness
            # contract at the executor. (1) The plan itself must carry
            # the full protocol (validate() enforces at parse time; this
            # catches callers that skip it). (2) atlc MUST be at its
            # default — 25z43 factorial (§10.83) proved the flag is
            # toxic to table replay (inductor_meta changes -> candidate
            # hash mismatch -> GEMM partial-slot misses); fail loudly
            # instead of serving a non-reproducible table. (3) Record
            # the contamination-relevant state (cache dir, .best_config
            # neutralization count from install) in the report for
            # forensics on every pinned run.
            if not plan.robust.complete:
                raise RuntimeError(
                    f"autotune_pin={plan.autotune_pin!r} requires the full "
                    "verified robustness protocol (RobustSpec: "
                    "private_fresh_cache_dir + atlc_default + "
                    "bc_neutralized; §10.83-86)")
            from torch._inductor import config as _ind_cfg
            if not _ind_cfg.autotune_local_cache:
                raise RuntimeError(
                    "autotune_pin requires autotune_local_cache=True "
                    "(25z43 verdict §10.83: the flag is toxic to table "
                    "replay — inductor_meta changes -> TritonTemplateCaller."
                    "hash_key mismatch -> GEMM partial-slot misses). The "
                    "supported contamination defenses are the private "
                    "fresh TORCHINDUCTOR_CACHE_DIR (process startup) + "
                    "the .best_config neutralization inside "
                    "AutotunePin.install().")
            import os as _os_env
            _table = AutotunePin.load(plan.autotune_pin)
            _pin = AutotunePin(_table, mode="pin")
            _pin.install()
            uninstall_pin = _pin.uninstall
            _pin_report = {"path": plan.autotune_pin,
                           "meta": _table.get("meta", {}),
                           "robustness": {
                               "protocol_complete": bool(plan.robust.complete),
                               "atlc_default": bool(
                                   _ind_cfg.autotune_local_cache),
                               "cache_dir": _os_env.environ.get(
                                   "TORCHINDUCTOR_CACHE_DIR"),
                               "cache_dir_env_set": bool(
                                   _os_env.environ.get(
                                       "TORCHINDUCTOR_CACHE_DIR")),
                               "bc_neutralized": int(
                                   getattr(_pin, "bc_neutralized", 0))},
                           **_pin.summary(),
                           "final_stats": _pin.stats}
            report["autotune_pin"] = _pin_report

        # Phase VI Task 24 (§10.32): attention QK^T dtype axis. Installed
        # BEFORE the prefill-scope compile and the denoise IR capture — both
        # trace through get_attention_interface (text AND expert attention),
        # and the CUDA graph freezes the kernel choice at capture time.
        # Rollback: _rollback restores the original bound method (captured
        # pre-install). "fp32" (default) installs nothing, recorded.
        from .attention import install_attention_qk_dtype
        install_attention_qk_dtype(model, report,
                                   dtype=plan.attention_qk_dtype)
        if grouped_attention != "off":
            assert plan.attention_qk_dtype == "fp32"
            from .grouped_attention import install_grouped_attention
            report["grouped_attention"] = install_grouped_attention(model, grouped_attention)

        qkv_layers = architecture.get("action_qkv_fp32_layers")
        if architecture.get("action_qkv_fp32", False):
            from .executed_horizon import install_fp32_action_qkv
            undo = install_fp32_action_qkv(model, layer_indices=qkv_layers)
            _architecture_cleanups.append(undo)
            selected_count = (
                len(model.vlm_with_expert.lm_expert.layers)
                if qkv_layers is None else len(qkv_layers)
            )
            report["action_qkv_fp32"] = {
                "enabled": True, "output_dtype": "float32",
                "layers": list(range(len(model.vlm_with_expert.lm_expert.layers)))
                    if qkv_layers is None else list(qkv_layers),
                "modules": 3 * selected_count,
            }
        elif architecture.get("action_qkv_fp32_accum", False):
            from .executed_horizon import install_fp32_action_qkv_accum
            undo = install_fp32_action_qkv_accum(model, layer_indices=qkv_layers)
            _architecture_cleanups.append(undo)
            selected_count = (
                len(model.vlm_with_expert.lm_expert.layers)
                if qkv_layers is None else len(qkv_layers)
            )
            report["action_qkv_fp32_accum"] = {
                "enabled": True, "accumulation_dtype": "float32",
                "output_dtype": "native_bf16",
                "layers": list(range(len(model.vlm_with_expert.lm_expert.layers)))
                    if qkv_layers is None else list(qkv_layers),
                "modules": 3 * selected_count,
            }

        # Precision-stable action attention is a plan-level choice shared by
        # the full-chunk baseline and causal-prefix specialization. It upcasts
        # V only for short action-query attention; multimodal prefix prefill
        # remains on its original path.
        if architecture.get("action_attention_fp32", False):
            from .executed_horizon import install_fp32_attention
            action_query_limit = int(model.config.chunk_size)
            undo = install_fp32_attention(model)
            _architecture_cleanups.append(undo)
            report["action_attention_fp32"] = {
                "enabled": True,
                "action_query_limit": action_query_limit,
            }

        # VLA action-consumer slicing must be installed BEFORE denoise FX
        # capture / torch.compile so the compiler sees the executed horizon H,
        # not the training chunk C. The pass restores C on rollback.
        if architecture.get("executed_horizon","off") == "causal_truncate":
            from .executed_horizon import install_executed_horizon
            compute_horizon = architecture.get("executed_horizon_steps")
            report["executed_horizon"], undo = install_executed_horizon(
                policy, model, horizon=compute_horizon,
                preserve_qkv_shape=bool(
                    architecture.get("executed_horizon_preserve_qkv_shape", False)),
                preserve_attention_shape=bool(
                    architecture.get("executed_horizon_preserve_attention_shape", False)),
            )
            _architecture_cleanups.append(undo)

        # VLA semantic rewrites must be installed BEFORE FX export / Dynamo capture.
        for vla_opt in plan.vla_optimizations:
            if vla_opt == "action_time_partial_eval":
                from .vla_passes import install_action_time_partial_eval
                install_action_time_partial_eval(model, report)
                _saved_attrs.append((model, "embed_suffix", orig_embed_suffix))
            elif vla_opt == "action_time_fused_triton":
                # Defer this rewrite until after torch.export. The FX pass replaces
                # cat -> action_time_mlp_in -> SiLU with an opaque custom Triton op.
                pass
            elif vla_opt == "action_projection_collapse":
                from .vla_passes import install_action_projection_collapse
                install_action_projection_collapse(model, report)
                _saved_attrs.append((model, "embed_suffix", orig_embed_suffix))
            elif vla_opt == "action_projection_collapse_fused_triton":
                from .vla_passes import install_action_projection_collapse_fused_triton
                install_action_projection_collapse_fused_triton(
                    model, report, batch_size=int(noise.shape[0]))
                _saved_attrs.append((model, "embed_suffix", orig_embed_suffix))
            elif vla_opt == "action_head_euler_fusion":
                from .vla_action_euler import install_action_head_euler_fusion
                undo = install_action_head_euler_fusion(model, report)
                _architecture_cleanups.append(undo)
            elif vla_opt == "cross_step_expert_kv_cache":
                # Install after _install_prefill_scope below. That lets the
                # prefill compiler keep compiling the original VLM forward;
                # the wrapper then computes expert K/V from the returned,
                # ownership-safe prefix cache outside the captured prefill graph.
                pass
            else:
                raise RuntimeError(f"unimplemented VLA optimization: {vla_opt}")

        # Phase VI Task 6 ordering: when the vision-tower BODY is compiled
        # (plan.prefill.vision in {inductor, cg}), the kernel tier must be applied
        # BEFORE the region compile so patched Linears are baked into the compiled
        # /captured graph from the start. Patching a child module's forward AFTER
        # torch.compile would invalidate dynamo guards and force recompile /
        # re-capture churn. Without the vision axis the historical order is kept.
        _vision_active = getattr(plan.prefill, "vision", "off") in _VISION_INSTALLABLE
        if plan.kernel_tier in ("triton_vla", "triton_vla_vision") and not _vision_active:
            raise RuntimeError("VLA vision GEMM tier requires an installable compiled vision region")
        if _vision_active:
            _apply_kernel_tier()

        # 2) prefill region (scope: eager/embed/prefill/full/layerwise/selective)
        _install_prefill_scope(model, plan.prefill, report, _saved_layers,
                               _saved_attrs, batch=batch, noise=noise,
                               policy=policy)

        # Install cross-step VLA expert-K/V reuse AFTER prefill compilation:
        # precompute from the returned per-request prefix cache outside the
        # compiled/captured VLM prefill graph, then reuse inside each denoise step.
        if "cross_step_expert_kv_cache" in plan.vla_optimizations:
            from .vla_context_cache import install_cross_step_expert_kv_cache
            undo = install_cross_step_expert_kv_cache(
                model, report, solver_steps=int(policy.config.num_steps))
            _architecture_cleanups.append(undo)

        # 2a) Phase VI Task 22: cross-camera vision batching (plan axis).
        # Installed AFTER the prefill scope so it wraps whatever embed_prefix
        # the scope install left in place; skipped (with a report reason) for
        # scopes that compile/replace embed_prefix themselves. The existing
        # _rollback restores model.embed_prefix (captured pre-install).
        if plan.vision_batch_cameras:
            from .vision_batch import install_vision_batching
            install_vision_batching(model, report,
                                    prefill_scope=plan.prefill.scope)

        # 2b) kernel tier (skipped when already applied above for the vision axis)
        if not _vision_active:
            _apply_kernel_tier()

        # 3) denoise region: (a) optional IR graph passes, then (b) CUDA-graph scope
        den = plan.denoise
        ctx = {"model": model}
        used_ir = False
        if plan.kernel_tier in ("triton_vla", "triton_vla_action") and not plan.graph_passes:
            raise RuntimeError("VLA action GEMM tier requires an exported denoise FX graph")
        if plan.graph_passes:
            licm_plan = "per_request_licm" in plan.graph_passes
            capture_noise = noise
            if (architecture.get("executed_horizon","off") == "causal_truncate"
                    and torch.is_tensor(noise)):
                capture_noise = noise[:, :int(model.config.chunk_size), :]
            capture_details = {}
            gm, pk_by, pv_by = _capture_ir(
                policy, batch, capture_noise, explicit_pfm=licm_plan,
                capture_out=capture_details)
            ctx["prefix_k_by_layer"] = pk_by
            ctx["prefix_v_by_layer"] = pv_by
            ctx["expert_cross_kv_by_layer"] = capture_details.get(
                "expert_cross_kv_by_layer", {})
            ctx["licm_hoist_chains"] = plan.licm.hoist_chains if licm_plan else True
            ctx["licm_extend_transport"] = bool(extend_licm_transport)
            ctx["licm_prune_prefix_abi"] = bool(prune_prefix_abi)
            assert not prune_prefix_abi or fuse_prefix_bridge
            ir_before_code = gm.code if licm_plan else None
            nb = len(list(gm.graph.nodes))
            report["fx_nodes_before"] = nb
            report["fx_gemm_nodes_before"] = _gemm_node_count(gm)
            for pname in plan.graph_passes:
                p = get_pass(pname, ctx)
                legal, reason = p.is_legal(gm, ctx)
                if legal:
                    gm, rep = p.apply(gm, ctx)
                    rep.legality_reason = reason
                    report["passes"].append(rep.to_dict())
                else:
                    rep = TransformReport(name=pname, legal=False, legality_reason=reason,
                                          benefit_class=p.benefit_class)
                    report["passes"].append(rep.to_dict())
            condition_preheader = None
            if hoist_request_condition:
                assert "licm" in ctx
                from .request_condition import lower_request_condition
                condition_preheader, report["request_condition"] = lower_request_condition(gm)
                if condition_preheader is not None:
                    condition_preheader = torch.compile(condition_preheader, mode="default")
            report["fx_nodes_after"] = len(list(gm.graph.nodes))
            report["fx_gemm_nodes_after"] = _gemm_node_count(gm)
            if "action_time_fused_triton" in plan.vla_optimizations:
                from .vla_kernel_patch import apply_action_time_fused_fx
                apply_action_time_fused_fx(
                    gm, report, batch_size=int(noise.shape[0]))
            if plan.kernel_tier in ("triton_vla", "triton_vla_action"):
                report["fx_linear_inventory"] = _fx_linear_inventory(gm)
                from .vla_kernel_patch import apply_vla_gemm_fx
                n_vla = apply_vla_gemm_fx(
                    gm, batch_size=int(noise.shape[0]),
                    chunk_size=int(policy.config.chunk_size), report=report)
                report["kernel_tier"]["action_fx_patched"] = n_vla
                report["kernel_tier"]["patched"] += n_vla
                report["kernel_tier"]["winners"] = len(
                    report.get("vla_fx_gemm", {}).get("winners", {}))
            if "licm" in ctx:
                # ---- Phase VI Task 1.3: per-request LICM execution ----------------
                # The compiled loop graph takes explicit per-request inputs; hoisted
                # projections run ONCE per new observation request (new
                # past_key_values object => new request) in the eager preheader.
                licm = ctx["licm"]
                # Task 25d: the whitelist MUST cover every autotuning mode the
                # plan accepts — "max-autotune-no-cudagraphs" silently
                # downgrading to "default" here (job 29509 x2: zero autotune
                # lookups despite the plan asking for max-autotune) is a
                # validate()-accepted value changing execution semantics.
                ir_mode = den.mode if den.mode in ("default", "reduce-overhead",
                                                   "max-autotune",
                                                   "max-autotune-no-cudagraphs") \
                    else "default"
                chunked_solver = den.cudagraph_scope in (
                    "grouped", "full-loop", "full-chunk")
                cgm = (
                    gm if chunked_solver or not den.compile
                    else torch.compile(gm, mode=ir_mode)
                )
                state = {"pkv": None, "prefix_vals": (), "hoist_vals": (), "condition_vals": ()}
                grouped_fn = None
                if grouped_preheader != "off":
                    from .batched_preheader import build_grouped_preheader
                    assert grouped_preheader in ("eager", "compiled")
                    sample_prefixes = [(pk_by if tag == "k" else pv_by)[li]
                                       for li, tag in licm["hoist_order"]]
                    grouped_gm, grouped_stats = build_grouped_preheader(licm, sample_prefixes)
                    grouped_fn = (torch.compile(grouped_gm, mode="default")
                                  if grouped_preheader == "compiled" else grouped_gm)
                    report["grouped_preheader"] = dict(grouped_stats, mode=grouped_preheader)


                if fuse_prefix_bridge:
                    # One capture of VLM producer + grouped cross-expert
                    # projection. Use the eager FX bridge inside manual graph
                    # capture, not a nested torch.compile CUDA graph.
                    assert grouped_preheader != "off"
                    assert plan.cache.functionalize=="static_cache"
                    assert not plan.prefill.compile or plan.prefill.scope=="eager"
                    from .exact_prefix_graph import install_fused_prefix_bridge
                    stats, _ = install_fused_prefix_bridge(model, licm, grouped_gm,
                        live_prefix_keys=licm["prefix_order"] if prune_prefix_abi else None)
                    report["fused_prefix_bridge"] = stats

                def _live_prefix(past_key_values, licm=licm):
                    vals = []
                    expert_cache = getattr(
                        past_key_values, "_flowspec_expert_cross_kv", {}) or {}
                    for li, tag in licm["prefix_order"]:
                        if tag == "k":
                            vals.append(past_key_values.layers[li].keys)
                        elif tag == "v":
                            vals.append(past_key_values.layers[li].values)
                        elif tag == "expert_k":
                            vals.append(expert_cache[li][0])
                        elif tag == "expert_v":
                            vals.append(expert_cache[li][1])
                        else:
                            raise RuntimeError(f"unknown request-prefix input tag: {tag}")
                    return tuple(vals)

                def prepare_solver_context(prefix_pad_masks, past_key_values):
                    if state["pkv"] is not past_key_values:
                        # Per-request preheader: this runs before the compiled
                        # Euler graph and refreshes tensors for every observation.
                        prefix_live = _live_prefix(past_key_values)
                        sources = tuple(
                            past_key_values.layers[key[0]].keys if key[1] == "k"
                            else past_key_values.layers[key[0]].values
                            for key in licm["hoist_order"])
                        prepared = getattr(
                            past_key_values, "_flowspec_projected_prefix", None)
                        hoist_live = (
                            prepared if prepared is not None
                            else tuple(grouped_fn(*sources)) if grouped_fn is not None
                            else tuple(
                                licm["pre_gms"][key](x)
                                for key, x in zip(licm["hoist_order"], sources)
                            )
                        )
                        state["pkv"] = past_key_values
                        state["prefix_vals"] = prefix_live
                        state["hoist_vals"] = hoist_live
                        state["condition_vals"] = (
                            tuple(condition_preheader(prefix_pad_masks))
                            if condition_preheader is not None else ()
                        )
                    return (
                        prefix_pad_masks,
                        *state["prefix_vals"],
                        *state["hoist_vals"],
                        *state["condition_vals"],
                    )

                def compiled_solver_step(x_t, timestep, *context):
                    return cgm(x_t, timestep, *context)

                def licm_denoise_step(prefix_pad_masks, past_key_values, x_t, timestep):
                    context = prepare_solver_context(prefix_pad_masks, past_key_values)
                    return compiled_solver_step(x_t, timestep, *context)

                # chunk_euler extracts these two hooks from SmolVLA's denoise_fn
                # closure. It executes the request preheader eagerly, then passes
                # all request-dependent tensors as explicit graph inputs. This
                # avoids capturing stale K/V or tracing Python identity checks
                # inside the 10-step fullgraph.
                licm_denoise_step._flowspec_prepare_solver_context = prepare_solver_context
                licm_denoise_step._flowspec_compiled_solver_step = compiled_solver_step
                model.denoise_step = licm_denoise_step
                used_ir = True
                report["ir_graph"] = True
                report["per_request_licm"] = True
                report["licm"] = {
                    "hoist_chains": bool(plan.licm.hoist_chains),
                    "hoisted": [f"{li}_{tag}" for li, tag in licm["hoist_order"]],
                    "prefix_inputs": [f"{li}_{tag}" for li, tag in licm["prefix_order"]],
                    "pruned_prefix_inputs": [f"{li}_{tag}" for li, tag in licm.get("pruned_prefix_order", [])],
                    "relocated_metadata_checks": licm.get("relocated_metadata_checks", 0),
                    "compile_mode": ir_mode,
                    "rejected_seeds": licm.get("rejected_seeds", []),
                }
                # stale_cache_caveat stays False: the graph is request-correct by
                # construction (all per-request data are explicit inputs).
                # Persist before/after FX IR + deps + moved ops + legality report.
                try:
                    import os, json as _json
                    from pathlib import Path as _P
                    arm = "hoist" if plan.licm.hoist_chains else "promote_only"
                    outdir = _P(os.environ.get(
                        "FLOWSPEC_ARTIFACTS",
                        "/cluster/data/users/yjy/FlowSpec/artifacts")) / "fx_ir" / "task1"
                    outdir.mkdir(parents=True, exist_ok=True)
                    (outdir / "denoise_step_before.py").write_text(ir_before_code or "")
                    (outdir / f"denoise_step_after_{arm}.py").write_text(gm.code)
                    (outdir / f"licm_meta_{arm}.json").write_text(_json.dumps({
                        "hoist_chains": bool(plan.licm.hoist_chains),
                        "hoist_order": [list(map(str, k)) for k in licm["hoist_order"]],
                        "prefix_order": [list(map(str, k)) for k in licm["prefix_order"]],
                        "chains": licm.get("chains", {}),
                        "rejected_seeds": licm.get("rejected_seeds", []),
                        "legality": [p for p in report["passes"]],
                        "loop_vars": licm.get("loop_vars", []),
                    }, indent=2))
                    report["fx_ir_dir"] = str(outdir)
                except OSError:
                    pass
            elif licm_plan:
                # FAIL FAST: the export used the explicit-pfm (3-input) signature;
                # silently falling back to the 2-arg lambda would crash at the
                # first call with an opaque tree-spec error instead of reporting
                # WHY the pass was rejected.
                rejected = [p for p in report["passes"] if not p["legal"]]
                detail = "; ".join(f"{p['name']}: {p['legality_reason']}"
                                   for p in rejected) or "no legality reason recorded"
                raise RuntimeError(
                    "per_request_licm was rejected; refusing to run the 3-input "
                    f"export through the 2-arg fallback: {detail}")
            else:
                chunked_solver = den.cudagraph_scope in (
                    "grouped", "full-loop", "full-chunk")
                cgm = (
                    gm if chunked_solver or not den.compile
                    else torch.compile(gm, mode="default")
                )
                model.denoise_step = (lambda prefix_pad_masks, past_key_values,
                                      x_t, timestep: cgm(x_t, timestep))
                used_ir = True
                report["ir_graph"] = True
                report["stale_cache_caveat"] = True

        # (b) CUDA-graph capture scope: a separate axis from the compile region
        if den.cudagraph_scope in ("grouped", "full-loop", "full-chunk"):
            mode = den.mode if den.mode in ("reduce-overhead", "max-autotune") else "reduce-overhead"
            G = den.granularity if den.cudagraph_scope == "grouped" else int(policy.config.num_steps)
            from .chunk_euler import install_chunk_euler
            uninstall_chunk = install_chunk_euler(mode, G)
            report["regions"]["denoise"] = {"strategy": "chunk-euler", "mode": mode,
                                            "cudagraph_scope": den.cudagraph_scope,
                                            "granularity": G, "ir": used_ir}
        elif den.compile and den.cudagraph_scope == "per-unit" and not used_ir:
            mode = "reduce-overhead" if den.cudagraph else den.mode
            model.denoise_step = (torch.compile(orig_denoise, mode=mode)
                                  if mode != "eager" else orig_denoise)
            report["regions"]["denoise"] = {"strategy": "dynamo", "mode": mode,
                                            "cudagraph_scope": "per-unit",
                                            "granularity": den.granularity}
        else:
            report["regions"]["denoise"] = {"strategy": "ir" if used_ir else "none",
                                            "cudagraph_scope": den.cudagraph_scope, "ir": used_ir}

        if "action_head_euler_fusion" in plan.vla_optimizations:
            report["action_head_euler_fusion"]["capture_scope"] = den.cudagraph_scope
            report["action_head_euler_fusion"]["custom_op_captured"] = (
                den.cudagraph_scope in ("grouped", "full-loop", "full-chunk")
            )

        if architecture.get("prefix_graph"):
            from .exact_prefix_graph import install_exact_prefix
            report["exact_prefix_graph"], undo = install_exact_prefix(model, "vlm")
            _architecture_cleanups.append(undo)
        if architecture.get("camera_body"):
            from .vision_static import install_static_camera_graph
            report["camera_graph"], undo = install_static_camera_graph(model, "body")
            _architecture_cleanups.append(undo)
        finite_step_mode = architecture.get("finite_step_action", "off")
        if finite_step_mode != "off":
            from .finite_step_action import capture_solver_steps, install_finite_step_action
            captured_steps = capture_solver_steps(policy, model, batch, noise)
            report["finite_step_action"], undo = install_finite_step_action(
                model, captured_steps, mode=finite_step_mode
            )
            _architecture_cleanups.append(undo)
        if architecture.get("exact_action"):
            from .exact_prefix_graph import install_exact_action_graph
            report["exact_action_graph"], undo = install_exact_action_graph(model)
            _architecture_cleanups.append(undo)
        region = architecture.get("request_region","off")
        if region != "off":
            from .request_action_region import install_request_action_region
            report["request_action_region"], undo = install_request_action_region(
                model, hoist=region=="exact_layout", consumer_layout=region=="exact_layout")
            _architecture_cleanups.append(undo)
        if architecture:
            report["architecture"] = dict(architecture)
        # 4) Phase VI Task 15 (plan-expressible Task 13 lever): explicit step
        # boundaries for cudagraph_trees — mark_step_begin() around EVERY
        # predict_action_chunk call (the API call itself is inside the measured
        # region, exactly as the Task-13 harness measured it). Installed last so
        # it wraps whatever region installs produced; _rollback restores it.
        if plan.mark_step_begin:
            def _msb_predict(*a, __o=orig_pac, **k):
                torch.compiler.cudagraph_mark_step_begin()
                return __o(*a, **k)
            policy.predict_action_chunk = _msb_predict
            report["mark_step_begin"] = True
        else:
            report["mark_step_begin"] = False
    except Exception:
        try:
            _rollback()
        except Exception:
            pass                      # rollback must not mask the original error
        raise

    def run_fn():
        with torch.no_grad():
            return policy.predict_action_chunk(batch, noise=noise)

    return run_fn, report, _rollback


__all__ = ["execute_plan"]
