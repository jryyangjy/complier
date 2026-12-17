"""FlowSpec Phase III sec 4/5: CompilePlan — the one-shot plan the AI (or rules)
emit; the deterministic compiler (ai_compiler.compiler) then executes it.

Design contract (AGENTS.md): the AI produces this JSON *once*, offline, from the real
FX IR + shapes + data-deps + hardware + historical perf + the legal pass set. No agentic
loop. A deterministic compiler executes the plan and verifies correctness + perf.

CompilePlan = region partitioning (prefill / denoise, incl. granularity + CUDA-graph
scope)  +  graph passes (ordered)  +  cache functionalization  +  kernel schedule.

Stdlib-only so it runs on the login node and in unit tests without GPU/torch.
"""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Any
from .strategy import (KernelSchedule, DEFAULT_DENOISE_STEPS,
                       validate_kernel_schedule)

# Phase VI Task 12: "embed_export" — the WHOLE embed_prefix (vision tower +
# language/state embeddings) exported to ONE FX graph, functionalize_index_put
# applied, compiled + CUDA-graph captured via the proven export->compile path
# (Task 10 showed that path has no index_put_ capture blocker; Task 5's
# dynamo scope=full failure was path-specific). Boundary ownership (jobs
# 29330/29331 evidence): the 3-tuple outputs are CG static buffers consumed
# across generations (embs -> vlmf CG inputs_embeds; pad_masks -> denoise CG
# explicit LICM input + eager reads; att_masks -> eager assembly) — trees sets
# a storage-access error on still-referenced outputs when a new generation
# starts, so the ENTIRE tuple is cloned eagerly OUTSIDE the capture (Task 4b
# mechanism, ~31KB). The vlmf KV boundary keeps the Task-4b clone and the
# prefill router CG stays active.
PREFILL_SCOPES = {"default", "eager", "embed", "prefill", "full", "layerwise",
                  "selective", "embed_export"}
DENOISE_CG_SCOPES = {"per-unit", "grouped", "full-loop", "full-chunk"}
# Phase VI Task 6: fine-grained vision-tower region axis, ORTHOGONAL to prefill.scope.
# The whole-embed_prefix capture (scope=full) is blocked by the vision tower's
# aten.index_put_ (not stream-capturable, Task 5 / §10.12), but the ViT BODY (encoder
# layers + post_layernorm + connector) is pure tensor math. "inductor"/"cg" compile
# exactly those submodules — embeddings (position-id computation with index_put_)
# stays eager — with a mode DECOUPLED from the VLM-prefill mode:
#   inductor         = torch.compile mode "default"        (fusion, no CUDA graph)
#   cg               = "reduce-overhead" + Task-4b-style boundary clones between
#                      the three captured regions (probe V1)
#   cg_consolidated  = encoder+post_layernorm+connector fused into ONE captured
#                      region (probe V2) — no cross-region chain at all
# Phase VI Task 10: retry of the whole-region capture (Task 5's blocked direction)
#   cg_consolidated_full = the ENTIRE vision-tower forward (embeddings incl. the
#                      index_put_ position-id scatter + mask + encoder +
#                      post_layernorm + connector) exported to one FX graph,
#                      functionalize_index_put applied (Task 6 pass), compiled +
#                      captured as a SINGLE region. Workload-specialized like the
#                      denoise IR export: traced for the fixed benchmark input;
#                      an explicit non-None patch_attention_mask routes eager.
# Phase VI Task 19: the Task-6 region (encoder+post_ln+connector, embeddings eager)
#   reached via the EXPORT route instead of dynamo, so FX graph passes can run on
#   it (dynamo compiles the module directly — no pass hook):
#   cg_consolidated_export      = export the body -> compile(gm, reduce-overhead)
#   cg_consolidated_export_fuse = ... -> fuse_shared_input_linears applied first
#                      (each ViT layer's q/k/v projections share one input node;
#                      27 fusable triples). Same workload specialization as
#                      cg_consolidated_full (all-ones mask baked; explicit mask
#                      routes eager).
#   cg_consolidated_ma          = Phase VIII §4 (task29): SAME fused region
#                      as cg_consolidated, but the inductor compile runs with
#                      max_autotune=True (EXHAUSTIVE space via env) — the
#                      vision GEMMs currently use heuristic picks because
#                      reduce-overhead leaves max_autotune OFF (task28: the
#                      vision path is GEMM-dominated; pin tables cover only
#                      denoise M=50/100 shapes). Selection becomes
#                      timing-dependent -> any adoption needs the pin/
#                      determinism protocol like denoise.
VISION_MODES = {"off", "inductor", "cg", "cg_consolidated",
                "cg_consolidated_full", "cg_consolidated_ma",
                "cg_consolidated_export", "cg_consolidated_export_fuse"}
COMPILE_MODES = {"eager", "default", "reduce-overhead",
                 "max-autotune", "max-autotune-no-cudagraphs"}
CACHE_FUNC = {"none", "static_cache", "fixed_buffer"}
# Phase VIII §2 (§10.89): "ai-runtime" added — the Runtime layer (mark step
# begin / KV-boundary clone) got its own AI arm alongside Graph/Region/Kernel
# (the §5 11-method comparison needs AI-Runtime as a distinct decision space).
PLAN_SOURCES = {"rules", "ai-graph", "ai-region", "ai-kernel", "ai-runtime",
                "ai-full", "ai-vla", "agentic-vla", "autotune"}
VLA_OPTIMIZATIONS = {"action_time_partial_eval", "action_time_fused_triton",
                     "action_projection_collapse",
                     "action_projection_collapse_fused_triton",
                     "cross_step_expert_kv_cache",
                     "action_head_euler_fusion"}
# Phase V kernel tier: which low-level GEMM implementation the hot vision-tower
# Linears use (measured verdicts in results/p1_triton_gemm.json; executor:
# ai_compiler/kernel_patch.py). "default" = stock cuBLAS/addmm path.
KERNEL_TIERS = {"default", "triton_vision", "triton_vla", "triton_vla_action", "triton_vla_vision"}
# Phase VI Task 20 (§10.28): fp32-matmul precision axis. "high" allows TF32
# tensor cores for fp32 GEMMs (torch.backends.cuda.matmul.allow_tf32=True —
# the exact lever the Task-20 probe toggled): the eager-attention fp32 QK^T
# stragglers (§10.27) partly convert, −0.35ms paired @ B=1. NUMERICS
# CONVENTION CHANGE (10-bit mantissa), NOT bit-identical. "highest" = IEEE
# fp32 (the historical default and the eager-reference convention).
FP32_PRECISIONS = {"highest", "high"}
# Phase VI Task 24 (§10.32): attention QK^T dtype axis. The shared eager
# attention chain upcasts Q/K to fp32 ONLY for QK^T (Task-23 census: 160 of
# 176 fp32 sgemm launches = expert attention inside the denoise graph,
# ~1.02ms @ B=1); "bf16" runs QK^T on bf16 tensorop inputs (fp32
# accumulate, fp32 mask/softmax) — chain structure preserved, no fmha
# overhead (the Task-21 differential). Job 29415: kernel GPU −0.75ms,
# sgemm 176→0, launches identical, wall median −0.54ms 5/5. NUMERICS
# CONVENTION CHANGE (bf16 input rounding), NOT bit-identical. "fp32" =
# model default (historical behavior).
ATTENTION_QK_DTYPES = {"fp32", "bf16"}


@dataclass
class RegionSpec:
    """How one compilation region (prefill or the denoise loop) is compiled."""
    compile: bool = True
    mode: str = "default"            # torch.compile mode for this region
    cudagraph: bool = False          # capture this region in a CUDA graph (needs RO/MT)
    granularity: int = 1             # denoise only: denoise steps per compiled region
    scope: str = "default"           # prefill only: which sub-parts to compile (PREFILL_SCOPES)
    cudagraph_scope: str = "per-unit"  # denoise only: CUDA-graph capture scope (DENOISE_CG_SCOPES), a separate axis from granularity
    vision: str = "off"              # prefill only: vision-tower body axis (VISION_MODES), orthogonal to scope
    # Phase VI Task 13: prefill only — Task-4b KV boundary clone. True keeps
    # the proven clone_outside_capture policy (prefill CG output KV cloned
    # eagerly before the denoise CG region consumes it). False expresses the
    # Task-4 configuration (no clone) — an experiment axis for whether
    # torch.compiler.cudagraph_mark_step_begin() per request unlocks dropping
    # the 4.71MB/request clone without tripping cudagraph_trees.
    kv_clone: bool = True
    def to_dict(self): return asdict(self)
    @classmethod
    def from_dict(cls, d):
        d = d or {}
        return cls(compile=bool(d.get("compile", True)),
                   mode=str(d.get("mode", "default")),
                   cudagraph=bool(d.get("cudagraph", False)),
                   granularity=int(d.get("granularity", 1)),
                   scope=str(d.get("scope", "default")),
                   cudagraph_scope=str(d.get("cudagraph_scope", "per-unit")),
                   vision=str(d.get("vision", "off")),
                   kv_clone=bool(d.get("kv_clone", True)))


@dataclass
class CacheSpec:
    functionalize: str = "static_cache"   # none | static_cache | fixed_buffer




def _kernel_from_dict(d):
    """Accept a nested {"kernel_schedule": {...}} or flat kernel_* keys."""
    ks = d.get("kernel_schedule")
    if isinstance(ks, dict):
        return KernelSchedule.from_dict(ks)
    flat = ("block_M", "block_N", "block_K", "threads", "num_stages",
            "layout", "fusion", "backend", "ops")
    if any(d.get(k) is not None for k in flat):
        return KernelSchedule.from_dict(d)
    return KernelSchedule()


@dataclass
class LicmSpec:
    """Phase VI Task 1.5: knobs of the per_request_licm pass (execution-affecting).

    hoist_chains=False keeps the request-correct explicit-input promotion but leaves
    the projection chains inside the loop body — the controlled 'hoist off' arm that
    isolates the LICM effect from the input-promotion effect under the SAME backend
    and CUDA-graph scope."""
    hoist_chains: bool = True

    def to_dict(self):
        return {"hoist_chains": bool(self.hoist_chains)}

    @classmethod
    def from_dict(cls, d):
        d = d or {}
        return cls(hoist_chains=bool(d.get("hoist_chains", True)))


# Phase VII Task 25z46 (§10.83-86): the VERIFIED cache robustness protocol —
# the three preconditions for deterministic pin-table serving, each
# discovered as an INDEPENDENT contamination mechanism across the
# 25z41-25z46 arc:
#   private_fresh_cache_dir — 25z41_a/25z43 (§10.82-83): a shared
#     TORCHINDUCTOR_CACHE_DIR feeds stale worker-side .best_config
#     entries (13 prefill pw kernels silently leak, d83f->6733). The
#     fix is a fresh private dir per pinned process, set at process
#     startup (SubprocPool workers inherit the env at first pool
#     creation; later in-process changes do not reach them). Task
#     25z48 (§10.88): the unified compile entry (execute_plan) now
#     ENFORCES this for pinned plans — the fresh private dir is
#     established at entry, before any compile worker exists
#     (AsyncCompile.process_pool cache introspection); a harness-
#     established dir (flowspec_pin_ind_ convention) is accepted.
#     The flag records the contract; the entry makes it real.
#   atlc_default — 25z43 factorial (§10.83): the
#     autotune_local_cache=False "leak kill" flag is ITSELF toxic — it
#     changes the inductor_meta codegen bakes into generated template
#     modules -> PyCodeCache key -> TritonTemplateCaller.hash_key ->
#     the table's candidate hashes mismatch (113 GEMM partial-slot
#     misses even with a private fresh dir). Never flip it.
#   bc_neutralized — 25z45/46 probe (§10.85-86): an UNPINNED arm in
#     the same process (a paired-benchmark baseline) writes ITS OWN
#     autotune decisions as .best_config files; the next pinned arm's
#     compile workers read them at pw-module decoration ->
#     single-launcher CachingAutotuner -> the parent atoc hook never
#     fires for kernels whose modules are identical across plans ->
#     9597-class drift (gate correctly FAILed). AutotunePin.install()
#     (pin/capture) deletes all *.best_config from the active cache
#     dir before any codegen; pinned arms empirically write zero.
# NOT free performance axes: validate() REQUIRES the full protocol for
# any plan carrying an autotune_pin table; the executor (execute_plan)
# enforces the in-process halves at install time and records the state
# in its report.
@dataclass
class RobustSpec:
    private_fresh_cache_dir: bool = True
    atlc_default: bool = True
    bc_neutralized: bool = True

    def to_dict(self): return asdict(self)

    @classmethod
    def from_dict(cls, d):
        d = d or {}
        return cls(
            private_fresh_cache_dir=bool(d.get("private_fresh_cache_dir", True)),
            atlc_default=bool(d.get("atlc_default", True)),
            bc_neutralized=bool(d.get("bc_neutralized", True)))

    @property
    def complete(self) -> bool:
        return (self.private_fresh_cache_dir and self.atlc_default
                and self.bc_neutralized)


@dataclass
class CompilePlan:
    graph_passes: list = field(default_factory=list)
    prefill: RegionSpec = field(default_factory=RegionSpec)
    denoise: RegionSpec = field(default_factory=lambda: RegionSpec(
        compile=True, mode="reduce-overhead", cudagraph=True, granularity=1))
    cache: CacheSpec = field(default_factory=CacheSpec)
    kernel_schedule: KernelSchedule = field(default_factory=KernelSchedule)
    kernel_tier: str = "default"   # KERNEL_TIERS; executor: ai_compiler.kernel_patch
    licm: LicmSpec = field(default_factory=LicmSpec)
    # Phase VI Task 15: torch.compiler.cudagraph_mark_step_begin() around every
    # predict_action_chunk call (installed by execute_plan, rolled back with it).
    # Task 13 (§10.20): makes cudagraph_trees generation bookkeeping explicit —
    # −0.7ms E2E on its own AND unlocks prefill.kv_clone=False (Task-4 config);
    # the trees live-output failure family requires explicit step boundaries
    # when the KV clone is dropped (validate() enforces the dependency).
    mark_step_begin: bool = False
    # Phase VI Task 20: fp32-matmul precision (FP32_PRECISIONS). Installed by
    # execute_plan (allow_tf32 before ANY region compile/capture — the CUDA
    # graph freezes the kernel choice), rolled back with it.
    fp32_precision: str = "highest"
    # Phase VI Task 22: cross-camera vision batching — the per-camera
    # embed_image calls become ONE vision-region call (Task-22a microbench:
    # 3xM256 -> 1xM768 cuts the vision-MLP GEMM pair 35%; M=256 is wave-
    # quantized at ~96 blocks/170 SMs). Installed by execute_plan (rebinds
    # model.embed_prefix), rolled back with it. Changes execution structure
    # AND numerics (batched GEMM tiling — not bit-identical). Default False.
    vision_batch_cameras: bool = False
    # Phase VI Task 24: attention QK^T dtype (ATTENTION_QK_DTYPES). "bf16"
    # installs the eager-chain-preserving bf16-QK^T swap (ai_compiler.
    # attention) BEFORE the prefill compile and the denoise IR capture —
    # the CUDA graph freezes the kernel choice at capture time. Changes
    # kernels AND numerics (bf16 input rounding — not bit-identical).
    # Default "fp32" = model default, backward compatible.
    attention_qk_dtype: str = "fp32"
    # Phase VI Task 25c (§10.35): deterministic autotune pinning. Path to a
    # flowspec-autotune-pin-v1 table (ai_compiler/autotune_pin.py) captured
    # on THIS stack (torch/GPU/fp32-precision validated at load). Installed
    # by execute_plan BEFORE any region compile: every inductor autotune
    # decision (AlgorithmSelectorCache choice timings incl. epilogue-fusion
    # hint slots, pad_mm should-pad decisions) is served from the table
    # without benchmarking => the max-autotune kernel selection becomes
    # deterministic (Task 25b: same win, stochastic selection was the
    # BLOCKED cause). Since Task 25z20 (§10.53-54) a table MAY ALSO carry a
    # `fusion_timings` section: benchmark timings keyed by generated-kernel
    # source-content hash (TritonScheduling.benchmark_codegened_module —
    # the epilogue-fusion decision input), pinning the fusion STRUCTURE
    # itself, the last source of selection stochasticity (25z19: near-tie
    # fuse-iff-ms decisions flip with GPU timing drift -> structure flips
    # -> bit drift; no per-kernel table can catch that). With a
    # gate-verified fusion table (meta.gate_verified) the entire denoise
    # selection is a deterministic f(table) with ZERO benchmarks: 25z20/25z21
    # deliver the REF_A4 draw bit-identically across reseed x cache x job x
    # production path, gate PASS (obsC=0.034502 < 0.035014). Deliverable
    # table: results/autotune_pin_denoise_t25z20_fusion.json. Changes
    # kernels AND numerics vs unpinned max-autotune (freezes one draw of
    # the distribution). Default "" = native behavior.
    autotune_pin: str = ""
    # Phase VII Task 25z46 (§10.86): the verified cache robustness
    # protocol (RobustSpec above) — inert without autotune_pin; REQUIRED
    # by validate() when a pin table is carried. Defaults to the full
    # protocol so every emitted plan carries the contract.
    robust: RobustSpec = field(default_factory=RobustSpec)
    source: str = "rules"
    architecture: dict = field(default_factory=dict)
    # VLA semantic rewrites, distinct from generic FX graph passes.
    vla_optimizations: list = field(default_factory=list)

    @classmethod
    def from_dict(cls, d, source=None):
        d = d or {}
        return cls(
            graph_passes=list(d.get("graph_passes", [])),
            prefill=RegionSpec.from_dict(d.get("prefill")),
            denoise=RegionSpec.from_dict(d.get("denoise")),
            cache=CacheSpec(functionalize=str(d.get("cache", "static_cache")
                                              if isinstance(d.get("cache", "static_cache"), str)
                                              else (d.get("cache") or {}).get("functionalize", "static_cache"))),
            kernel_schedule=_kernel_from_dict(d),
            kernel_tier=str(d.get("kernel_tier", "default")),
            licm=LicmSpec.from_dict(d.get("licm")),
            mark_step_begin=bool(d.get("mark_step_begin", False)),
            fp32_precision=str(d.get("fp32_precision", "highest")),
            vision_batch_cameras=bool(d.get("vision_batch_cameras", False)),
            attention_qk_dtype=str(d.get("attention_qk_dtype", "fp32")),
            autotune_pin=str(d.get("autotune_pin", "")),
            robust=RobustSpec.from_dict(d.get("robust")),
            source=str(source or d.get("source", "rules")),
            architecture=dict(d.get("architecture") or {}),
            vla_optimizations=list(d.get("vla_optimizations", [])),
        )

    def to_dict(self):
        return {"graph_passes": list(self.graph_passes),
                "prefill": self.prefill.to_dict(), "denoise": self.denoise.to_dict(),
                "cache": self.cache.functionalize, "source": self.source,
                "kernel_tier": self.kernel_tier, "licm": self.licm.to_dict(),
                "mark_step_begin": self.mark_step_begin,
                "fp32_precision": self.fp32_precision,
                "vision_batch_cameras": self.vision_batch_cameras,
                "attention_qk_dtype": self.attention_qk_dtype,
                # autotune_pin freezes the max-autotune kernel selection —
                # a different executed program (fixed kernel draw) than
                # unpinned max-autotune; distinct fingerprint required.
                "autotune_pin": self.autotune_pin,
                "robust": self.robust.to_dict(),
                "kernel_schedule": self.kernel_schedule.to_dict(),
                **({"architecture": dict(self.architecture)} if self.architecture else {}),
                "vla_optimizations": list(self.vla_optimizations)}

    def execution_dict(self):
        """Execution-affecting parameters only — metadata like `source` excluded
        (Phase VI Task 0.1: two plans that execute the same program must share
        one measurement)."""
        return {"graph_passes": list(self.graph_passes),
                "prefill": self.prefill.to_dict(),
                "denoise": self.denoise.to_dict(),
                "cache": self.cache.functionalize,
                "kernel_tier": self.kernel_tier,
                "licm": self.licm.to_dict(),
                # mark_step_begin changes the execution (per-call trees step
                # boundary), so it MUST participate in the fingerprint.
                "mark_step_begin": self.mark_step_begin,
                # fp32_precision changes captured kernels (TF32 vs IEEE sgemm)
                # AND the numerics — distinct executions, distinct fingerprints.
                "fp32_precision": self.fp32_precision,
                # vision_batch_cameras restructures execution (3 vision calls
                # -> 1 batched call) AND the numerics (batched GEMM tiling is
                # not bit-identical) — distinct execution, distinct fingerprint.
                "vision_batch_cameras": self.vision_batch_cameras,
                # attention_qk_dtype changes captured kernels (fp32 sgemm vs
                # bf16 tensorop QK^T) AND the numerics (bf16 input rounding)
                # — distinct executions, distinct fingerprints.
                "attention_qk_dtype": self.attention_qk_dtype,
                # autotune_pin freezes one captured draw of the max-autotune
                # kernel selection (Task 25c) — a different executed program
                # than unpinned max-autotune; distinct fingerprint required.
                "autotune_pin": self.autotune_pin,
                # robust (Task 25z46) is deliberately NOT part of the
                # execution fingerprint: with a pin it is validate()-forced
                # to the full protocol (no execution variance can exist
                # between valid pinned plans), and without a pin it is
                # inert — two plans differing only in `robust` run the same
                # program and must share one measurement.
                # kernel_schedule is execution-relevant: the Task-2 executor
                # (kernel_patch.apply_kernel_schedule) consumes it, so two plans with
                # different schedules run different kernels and MUST get distinct
                # fingerprints — never merge them into one measurement.
                "kernel_schedule": self.kernel_schedule.to_dict(),
                "architecture": dict(self.architecture),
                "vla_optimizations": list(self.vla_optimizations)}

    def execution_fingerprint(self):
        """Canonical 16-hex fingerprint of the execution-relevant parameters."""
        import hashlib, json
        blob = json.dumps(self.execution_dict(), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode()).hexdigest()[:16]

    def validate(self, hardware=None) -> list:
        """Return a list of problems (empty == legal). Stdlib-only."""
        problems = []
        try:
            from .passes import REGISTERED_PASS_NAMES
        except Exception:
            REGISTERED_PASS_NAMES = None
        if REGISTERED_PASS_NAMES is not None:
            unknown = [p for p in self.graph_passes if p not in REGISTERED_PASS_NAMES]
            if unknown:
                problems.append(f"unregistered graph_passes: {unknown}")
        unknown_vla = [p for p in self.vla_optimizations if p not in VLA_OPTIMIZATIONS]
        if unknown_vla:
            problems.append(f"unregistered vla_optimizations: {unknown_vla}")
        if self.source not in PLAN_SOURCES:
            problems.append(f"unknown source: {self.source}")
        if self.kernel_tier not in KERNEL_TIERS:
            problems.append(f"kernel_tier={self.kernel_tier!r} not in {sorted(KERNEL_TIERS)}")
        if self.fp32_precision not in FP32_PRECISIONS:
            problems.append(f"fp32_precision={self.fp32_precision!r} not in {sorted(FP32_PRECISIONS)}")
        if self.attention_qk_dtype not in ATTENTION_QK_DTYPES:
            problems.append(f"attention_qk_dtype={self.attention_qk_dtype!r} not in {sorted(ATTENTION_QK_DTYPES)}")
        # Task 25c: a pin table only takes effect where inductor autotunes
        # choices — i.e. the max-autotune compile modes. Silently no-op'ing
        # on other modes would mislabel the execution; reject instead.
        if self.autotune_pin and self.denoise.mode not in (
                "max-autotune", "max-autotune-no-cudagraphs"):
            problems.append(
                f"autotune_pin={self.autotune_pin!r} requires denoise.mode in "
                "(max-autotune, max-autotune-no-cudagraphs) (got "
                f"{self.denoise.mode!r}); pinning is a no-op elsewhere")
        # Task 25z46 (§10.86): a pinned plan REQUIRES the full verified
        # cache robustness protocol — the three preconditions are not
        # optional performance axes; serving a table with any gap
        # re-opens a proven contamination mechanism (25z41 shared-dir
        # worker leak / 25z43 atlc-flag toxicity / 25z45 unpinned-arm
        # .best_config self-contamination).
        if self.autotune_pin and not self.robust.complete:
            rb = self.robust
            missing = [n for n, v in (
                ("private_fresh_cache_dir", rb.private_fresh_cache_dir),
                ("atlc_default", rb.atlc_default),
                ("bc_neutralized", rb.bc_neutralized)) if not v]
            problems.append(
                f"autotune_pin={self.autotune_pin!r} requires the full "
                f"verified robustness protocol; missing: {missing} "
                "(RobustSpec; see §10.83-86)")
        for rname in ("prefill", "denoise"):
            r = getattr(self, rname)
            if r.mode not in COMPILE_MODES:
                problems.append(f"{rname}.mode={r.mode} not in {sorted(COMPILE_MODES)}")
            if r.cudagraph and r.mode not in ("reduce-overhead", "max-autotune"):
                problems.append(
                    f"{rname}.cudagraph=True requires mode reduce-overhead/max-autotune "
                    f"(got {r.mode}); the compiler will force reduce-overhead")
        if self.prefill.compile and self.prefill.scope not in PREFILL_SCOPES:
            problems.append(f"prefill.scope={self.prefill.scope!r} not in {sorted(PREFILL_SCOPES)}")
        # Phase VI Task 13/15: dropping the KV clone is only safe WITH explicit
        # step boundaries — measured: Task 4 (no clone, no msB) 15/15 hard
        # cudagraph_trees failures; Task 13 (§10.20) the same config works with
        # mark_step_begin per predict and wins another −0.34~−0.42ms. Encode the
        # dependency so the search space filters the infeasible corner.
        _prefill_cg = (self.prefill.compile
                       and self.prefill.mode in ("reduce-overhead", "max-autotune"))
        if self.prefill.kv_clone is False and _prefill_cg and not self.mark_step_begin:
            problems.append(
                "prefill.kv_clone=False requires mark_step_begin=True when the "
                "prefill region uses reduce-overhead/max-autotune (cudagraph_trees "
                "live-output failure family without explicit step boundaries; "
                "Task 4 vs Task 13)")
        if self.prefill.vision not in VISION_MODES:
            problems.append(f"prefill.vision={self.prefill.vision!r} not in {sorted(VISION_MODES)}")
        if self.denoise.vision not in VISION_MODES:
            problems.append(f"denoise.vision={self.denoise.vision!r} not in {sorted(VISION_MODES)}")
        if self.denoise.cudagraph_scope not in DENOISE_CG_SCOPES:
            problems.append(f"denoise.cudagraph_scope={self.denoise.cudagraph_scope!r} not in {sorted(DENOISE_CG_SCOPES)}")
        if self.denoise.cudagraph_scope in ("grouped", "full-loop", "full-chunk") and self.denoise.mode not in ("reduce-overhead", "max-autotune"):
            problems.append("denoise.cudagraph_scope in {grouped,full-loop,full-chunk} requires reduce-overhead/max-autotune")
        if not 1 <= self.denoise.granularity <= DEFAULT_DENOISE_STEPS:
            problems.append(f"denoise.granularity {self.denoise.granularity} outside "
                            f"[1, {DEFAULT_DENOISE_STEPS}]")
        if self.cache.functionalize not in CACHE_FUNC:
            problems.append(f"cache.functionalize={self.cache.functionalize} not in "
                            f"{sorted(CACHE_FUNC)}")
        # reuse kernel-schedule checks from strategy.validate
        ks = self.kernel_schedule
        for name in ("block_M", "block_N", "block_K"):
            v = getattr(ks, name)
            if v < 8 or v > 256 or (v & (v - 1)) != 0:
                problems.append(f"kernel_schedule.{name}={v} must be power-of-two in [8,256]")
        if ks.threads < 32 or ks.threads > 1024 or (ks.threads & (ks.threads - 1)) != 0:
            problems.append(f"kernel_schedule.threads={ks.threads} must be power-of-two in [32,1024]")
        if not 1 <= ks.num_stages <= 8:
            problems.append(f"kernel_schedule.num_stages={ks.num_stages} must be in [1,8]")
        a = self.architecture
        if a:
            allowed={"prefix_graph","camera_body","grouped_preheader","exact_action","request_region","finite_step_action","executed_horizon", "executed_horizon_steps","executed_horizon_preserve_qkv_shape","executed_horizon_preserve_attention_shape",
                       "action_attention_fp32","action_qkv_fp32",
                       "action_qkv_fp32_accum","action_qkv_fp32_layers"}
            if set(a)-allowed:
                problems.append(f"unknown architecture keys: {sorted(set(a)-allowed)}")
            for k in ("prefix_graph","camera_body","exact_action","action_attention_fp32",
                      "action_qkv_fp32","action_qkv_fp32_accum",
                      "executed_horizon_preserve_qkv_shape",
                      "executed_horizon_preserve_attention_shape"):
                if k in a and type(a[k]) is not bool:
                    problems.append(f"architecture.{k} must be bool")
            if a.get("action_attention_fp32") and self.attention_qk_dtype != "fp32":
                problems.append("action_attention_fp32 requires FP32 QK attention")
            if (a.get("action_qkv_fp32") or a.get("action_qkv_fp32_accum")) and self.attention_qk_dtype != "fp32":
                problems.append("action QKV FP32 accumulation requires FP32 QK attention")
            if a.get("action_qkv_fp32") and a.get("action_qkv_fp32_accum"):
                problems.append("action_qkv_fp32 and action_qkv_fp32_accum are mutually exclusive")
            if "action_qkv_fp32_layers" in a:
                layers = a["action_qkv_fp32_layers"]
                if (not (a.get("action_qkv_fp32") or a.get("action_qkv_fp32_accum")) or not isinstance(layers, list)
                        or not layers or any(type(i) is not int or i < 0 or i > 255 for i in layers)
                        or len(set(layers)) != len(layers)):
                    problems.append("architecture.action_qkv_fp32_layers must be a non-empty unique integer list in [0,255] and requires an action QKV FP32 mode")
            if a.get("grouped_preheader","off") not in ("off","eager","compiled"):
                problems.append("invalid architecture.grouped_preheader")
            # Prefix/camera/request-region rewrites replace the VLM prefix
            # producer and therefore require an eager, unpinned static cache.
            # Executed-horizon slicing touches only the causal action suffix;
            # it is independent of the vision/prefix execution path and must
            # remain composable with the strongest compiled VLM baseline.
            if (a.get("prefix_graph") or a.get("camera_body") or a.get("exact_action")
                    or a.get("request_region","off")!="off"
                    or a.get("finite_step_action","off")!="off") and (
                    self.prefill.compile or self.prefill.vision!="off"
                    or self.vision_batch_cameras or self.autotune_pin
                    or self.cache.functionalize!="static_cache"):
                problems.append("prefix/camera/request graph rewrites require eager unpinned static-cache prefill and no vision batching")
            if a.get("grouped_preheader","off")!="off" and ("per_request_licm" not in self.graph_passes or not self.licm.hoist_chains):
                problems.append("grouped_preheader requires hoisting LICM")
            if a.get("exact_action") and (self.graph_passes or self.denoise.compile or self.denoise.cudagraph or self.denoise.cudagraph_scope!="per-unit" or self.attention_qk_dtype!="fp32"):
                problems.append("exact_action requires uncompiled original action arithmetic and per-unit scope")
            finite_step_action=a.get("finite_step_action","off")
            if finite_step_action not in ("off","affine","time_branch"):
                problems.append("invalid architecture.finite_step_action")
            if finite_step_action in ("affine","time_branch"):
                if (self.graph_passes or self.denoise.compile or self.denoise.cudagraph
                        or self.denoise.cudagraph_scope!="per-unit"
                        or self.attention_qk_dtype!="fp32"):
                    problems.append("finite_step_action requires original uncompiled action expert, FP32 attention, and per-unit scope")
                if (a.get("exact_action")
                        or a.get("request_region","off") not in ("off","exact_layout")
                        or a.get("grouped_preheader","off")!="off"):
                    problems.append("finite_step_action permits only the exact_layout request region; it is exclusive with exact_action, compiled request_region, and grouped_preheader")
            executed_horizon=a.get("executed_horizon","off")
            if executed_horizon not in ("off","causal_truncate"):
                problems.append("invalid architecture.executed_horizon")
            if "executed_horizon_steps" in a:
                compute_horizon = a["executed_horizon_steps"]
                if type(compute_horizon) is not int or not 1 <= compute_horizon <= 256:
                    problems.append("architecture.executed_horizon_steps must be an integer in [1,256]")
                if executed_horizon != "causal_truncate":
                    problems.append("executed_horizon_steps requires executed_horizon=causal_truncate")
            if a.get("executed_horizon_preserve_qkv_shape") and executed_horizon != "causal_truncate":
                problems.append("executed_horizon_preserve_qkv_shape requires executed_horizon=causal_truncate")
            if a.get("executed_horizon_preserve_attention_shape") and executed_horizon != "causal_truncate":
                problems.append("executed_horizon_preserve_attention_shape requires executed_horizon=causal_truncate")
            if (a.get("executed_horizon_preserve_attention_shape")
                    and not a.get("executed_horizon_preserve_qkv_shape")):
                problems.append("executed_horizon_preserve_attention_shape requires executed_horizon_preserve_qkv_shape")
            if executed_horizon=="causal_truncate":
                aeef_composition = "action_head_euler_fusion" in self.vla_optimizations
                allowed_horizon_scopes = ("per-unit", "full-loop") if aeef_composition else ("per-unit",)
                if (self.denoise.cudagraph_scope not in allowed_horizon_scopes
                        or self.attention_qk_dtype!="fp32"):
                    problems.append(
                        "executed_horizon requires per-unit denoise scope, or full-loop "
                        "when composed with action_head_euler_fusion, and FP32 attention")
                if (a.get("exact_action") or a.get("request_region","off") not in ("off","exact_layout")
                        or a.get("grouped_preheader","off")!="off"
                        or a.get("finite_step_action","off")!="off"):
                    problems.append("executed_horizon permits request_region=off/exact_layout and is exclusive with exact_action, compiled request_region, grouped_preheader, and finite_step_action")
            region=a.get("request_region","off")
            if region not in ("off","compiled","exact_layout"):
                problems.append("invalid architecture.request_region")
            if region!="off":
                if a.get("exact_action") or self.denoise.cudagraph or self.denoise.cudagraph_scope!="per-unit" or self.attention_qk_dtype!="fp32":
                    problems.append("request region requires exclusive whole-loop capture with FP32 attention")
                if region=="compiled" and (not self.denoise.compile or self.denoise.mode!="default" or "per_request_licm" not in self.graph_passes or not self.licm.hoist_chains):
                    problems.append("compiled request region requires default no-graph step IR and hoisting LICM")
                if region=="exact_layout" and (self.denoise.compile or self.graph_passes):
                    problems.append("exact layout requires original uncompiled expert")
        unknown_vla = [name for name in self.vla_optimizations
                       if name not in VLA_OPTIMIZATIONS]
        if unknown_vla:
            problems.append(f"unknown vla_optimizations: {unknown_vla}")
        if "action_head_euler_fusion" in self.vla_optimizations:
            if (not self.denoise.compile
                    or self.denoise.cudagraph_scope not in (
                        "per-unit", "grouped", "full-loop", "full-chunk")):
                problems.append(
                    "action_head_euler_fusion requires a compiled per-unit or chunk-Euler denoise region")
            horizon_composition = a.get("executed_horizon", "off") == "causal_truncate"
            if ((horizon_composition and self.denoise.cudagraph_scope != "full-loop")
                    or a.get("request_region", "off") != "off"
                    or a.get("finite_step_action", "off") != "off"
                    or a.get("exact_action")
                    or a.get("grouped_preheader", "off") != "off"):
                problems.append(
                    "action_head_euler_fusion composes with causal action-horizon only "
                    "inside a full-loop denoise graph; it is exclusive with request-region, "
                    "finite-step, exact-action, and grouped-preheader rewrites")
        problems.extend(validate_kernel_schedule(ks))
        return problems
