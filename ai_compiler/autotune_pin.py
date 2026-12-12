"""Phase VI Task 25c (§10.35): deterministic autotune selection pinning.

Task 25b (§10.34) established that denoise max-autotune is a REAL perf win
(paired median -0.80/-0.88ms, two jobs) with a deterministic mechanism
(the M=50 wmma cuBLASLt family replaced by Triton templates, ~2x/launch),
but the selection is STOCHASTIC across installs: inductor benchmarks
candidates per unique GEMM shape and timing noise flips winners; 5/20 ma
installs exceeded the 0.03 numerics gate. Adopting max-autotune as-is =
adopting a numerics DISTRIBUTION, not a program.

This module implements deterministic per-op template selection:

  capture mode — wrap the decision points and RECORD every autotune-derived
                 decision made during one install (choice timings, pad-mm
                 should-pad decisions) into a table;
  pin mode     — reinstall the same decision points as table-driven
                 overrides: a table hit returns the captured timings /
                 decisions WITHOUT benchmarking (the argmin over identical
                 timings selects the identical kernel by construction);
                 a miss benchmarks once, freezes the result
                 (first-query-wins) and is COUNTED — a pinned run with
                 misses/rebmks > 0 is not deterministic and the harness
                 must report it.

Decision points covered (verified against torch 2.9.1+cu128 source):
  * ``torch._inductor.codecache.PersistentCache.lookup`` — the timing cache
    behind ``AlgorithmSelectorCache`` (the only PersistentCache subclass):
    max-autotune GEMM/conv choice selection, including the
    ``benchmark_epilogue_fusion`` ``hint_override`` slots (cache_key gets a
    ``_<hint>`` suffix) and the prescreen lookup slots.
  * ``torch._inductor.fx_passes.pad_mm`` ``get/set_cached_should_pad`` and
    ``get/set_cached_base_mm_benchmark_time`` — the pad-mm post-grad pass
    (padding changes GEMM shapes => kernels => numerics; decisions are
    cached in the SAME on-disk LocalCache JSON as scalars under long keys).
  * ``AlgorithmSelectorCache.prescreen_choices`` is forced to ``[]`` in both
    modes: prescreening (CUTLASS runtime-param candidates only) can prune a
    DIFFERENT candidate subset on replay than at capture, breaking table
    completeness; with it off the main benchmark always sees the FULL
    candidate set and the captured slot is complete for replay.
  * POINTWISE/REDUCTION (Task 25i; added after the y6/initcheck verdict):
    ``CachingAutotuner.autotune_to_one_config`` (greedy multi-config
    benchmark) and ``CachingAutotuner._coordinate_descent_tuning``
    (coordinate-descent refinement) — the two benchmark entry points of
    the pointwise/reduction autotuner that max-autotune forces for EVERY
    triton_poi_*/triton_per_* kernel. Job 29532 (y6): ~270 config
    benchmarks re-run per install, 50 winning configs drift install-to-
    install (persistent-reduction accumulation-order flips => the dense
    TF32-scale cross-install diffs), while the GEMM side pins 400/400.
    A pin hit short-circuits BOTH hooks: the recorded triton.Config is
    recompiled directly (``_precompile_config``) and NO benchmark runs, so
    selection is table-driven exactly like the GEMM slots. Kernel identity
    = sha256(kernel_name + Triton kernel source + size hints)[:16] — all
    three are content/shape-derived and stable across installs once the
    AOT-ID counter drift is neutralized (and the source hash makes the
    key injective even without it). A miss freezes the first benchmarked
    winner (first-query-wins) and is COUNTED, mirroring the GEMM semantics.

Untouched by design: codegen, Triton compilation, CUDA-graph capture, the
model itself. Pinning changes WHICH kernel is selected, not how it runs.
Residual risk (measured by the Task-25c probe, not assumed away): a PINNED
kernel can still be run-to-run non-deterministic (e.g. split-K with
atomic-add reduction); the probe's bit-identity check across installs is
the arbiter.

Table format (``flowspec-autotune-pin-v1``)::

    {"format": ..., "meta": {torch, triton, gpu, fp32_precision, ...},
     "choices": {op: {cache_key: {precision: {choice_hash: ms}}}},
     "descriptions": {choice_hash: str},
     "pad": {pad_mm_key: bool}, "base_mm_time": {pad_mm_key: float},
     "pointwise": {kernel_key: {"kernel_name": str,
                                "config": {kwargs, num_warps, num_stages,
                                           num_ctas, maxnreg}}}}

``meta`` is validated on load (torch version, GPU name, fp32 matmul
precision must match) — a pin table is only meaningful for the exact
software/hardware/precision configuration it was captured on.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

PIN_FORMAT = "flowspec-autotune-pin-v1"


def _pw_key(autotuner) -> str:
    """Stable pointwise-kernel identity: kernel_name + Triton kernel source
    + size hints (all content/shape-derived; the source hash keeps the key
    injective across graph modules that share a kernel_name suffix)."""
    import hashlib
    kn = str(autotuner.inductor_meta.get("kernel_name", "?"))
    try:
        src = str(autotuner.fn.src)
    except Exception:
        src = "<nosrc>"
    hints = str(autotuner.size_hints)
    return hashlib.sha256(f"{kn}\x00{src}\x00{hints}".encode()) \
                       .hexdigest()[:16]


def _pw_cfg_ser(cfg) -> dict:
    """Serialize a triton.Config to JSON-safe fields (triton 3.5.1)."""
    assert getattr(cfg, "pre_hook", None) is None, "pre_hook not serializable"
    assert getattr(cfg, "ir_override", None) is None, \
        "ir_override not serializable"
    return {"kwargs": dict(cfg.kwargs), "num_warps": cfg.num_warps,
            "num_stages": cfg.num_stages,
            "num_ctas": getattr(cfg, "num_ctas", 1),
            "maxnreg": getattr(cfg, "maxnreg", None)}


def _pw_cfg_deser(d: dict):
    import triton
    return triton.Config(kwargs=dict(d["kwargs"]), num_warps=d["num_warps"],
                         num_stages=d["num_stages"],
                         num_ctas=d.get("num_ctas", 1),
                         maxnreg=d.get("maxnreg"))


def _pw_pick_launcher(autotuner, cfg):
    """Reuse an already-precompiled launcher matching a pinned config.

    Vanilla CachingAutotuner.run() precompiles EVERY candidate config
    (in a compile worker) before entering autotune_to_one_config /
    coordinate_descent_tuning, so a pinned greedy winner is already
    compiled by the time the hook runs. Recompile-in-process instead
    hits a triton cold-cache bug (job 29598: with an empty triton file
    cache, _precompile_config's in-process triton.compile dies in
    get_jit_fn_file_line — 'NoneType' has no '__code__' — while the
    worker's compile of the SAME config had succeeded moments before).
    Launcher reuse also makes pinning strictly more faithful: the
    launched binary is byte-identical to what precompile produced.
    Returns None when the pinned config is not among the precompiled
    candidates (possible for coordesc-tweaked winners)."""
    def _match(l):
        c = l.config
        return (c.num_warps == cfg.num_warps
                and c.num_stages == cfg.num_stages
                and dict(c.kwargs) == dict(cfg.kwargs))
    for l in autotuner.launchers:
        if _match(l):
            return l
    return None


def _ensure_kernel_fn(autotuner):
    """Restore the raw JIT fn before any in-process _precompile_config.

    After the compile worker finishes, the parent's CachingAutotuner.fn
    (a JITFunction) has its raw .fn DROPPED by prepare_for_pickle();
    vanilla coordinate_descent_tuning restores it via _reload_kernel()
    before compiling tweaked configs in-process. Without this, a cold
    triton cache sends triton.compile into get_jit_fn_file_line and
    dies on base_fn.fn=None ('NoneType' has no '__code__'; jobs
    29598/29601). Warm caches mask it (file-cache hit skips make_ir)."""
    fn = getattr(autotuner, "fn", None)
    if fn is not None and getattr(fn, "fn", None) is None:
        rk = getattr(autotuner, "_reload_kernel", None)
        assert callable(rk), ("autotuner.fn dropped in parent and no "
                              "_reload_kernel — cannot recompile a pinned "
                              "config in-process")
        autotuner.fn = rk().fn


def _stack_meta() -> dict:
    """Environment fingerprint embedded in every table (and checked on load)."""
    import torch
    meta = {
        "torch": torch.__version__,
        "gpu": None,
        "fp32_precision": torch.get_float32_matmul_precision(),
        "captured_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    try:
        import triton
        meta["triton"] = triton.__version__
    except Exception:
        meta["triton"] = None
    try:
        if torch.cuda.is_available():
            meta["gpu"] = torch.cuda.get_device_name(0)
    except Exception:
        pass
    return meta


class AutotunePin:
    """Capture or replay inductor autotune decisions (see module docstring).

    mode="capture": decisions are recorded (``self.events``); lookups that
      the table cannot answer delegate to the ORIGINAL implementation
      (native cache semantics preserved). Used to produce a table from one
      real install.
    mode="pin": table hits are served without benchmarking; misses fall
      back to a fresh benchmark whose result is frozen into the in-memory
      table (first-query-wins) and counted in ``stats``.
    """

    def __init__(self, table: dict | None = None, mode: str = "pin",
                 record: bool = False, isolate_local_cache: bool = False):
        assert mode in ("capture", "pin")
        self.mode = mode
        self.record = record  # capture mode: append full decision records
        # Task 25z43 VERDICT (job 29923): the 25z42 autotune_local_cache=
        # False leak kill is REVERTED — default False means install() no
        # longer flips the flag. The 4-arm factorial proved the flag itself
        # breaks table reproducibility: atlc=False + private fresh dir
        # still diverged (113 GEMM partial-slot misses — atlc=False changes
        # the inductor_meta baked into template modules -> PyCodeCache key
        # -> TritonTemplateCaller.hash_key -> table candidate hashes
        # mismatch), while atlc default + private dir reproduced golden on
        # both workloads with misses=0. The worker .best_config leak
        # (25z41_a=6733) is a shared-dir phenomenon — the fix is a fresh
        # private TORCHINDUCTOR_CACHE_DIR per pinned process (see
        # benchmarks/task25z28_capstone.py startup), NOT this flag.
        # isolate_local_cache=True remains as a re-validation axis only.
        self.isolate_local_cache = isolate_local_cache
        t = table or {}
        self.table = {
            "choices": t.get("choices", {}),
            "descriptions": t.get("descriptions", {}),
            "pad": t.get("pad", {}),
            "base_mm_time": t.get("base_mm_time", {}),
            "pointwise": t.get("pointwise", {}),
            # Task 25z20: fusion-benchmark TIMINGS keyed by generated-kernel
            # source-content hash (the .kernel_perf cache key). Pins the
            # multi-template epilogue-fusion STRUCTURE (see install()).
            "fusion_timings": t.get("fusion_timings", {}),
        }
        self.meta = t.get("meta", {})
        self.stats = {"lookups": 0, "hits": 0, "misses": 0, "rebmk": 0,
                      "passthrough": 0,
                      "pad_gets": 0, "pad_hits": 0, "pad_native": 0,
                      "pad_sets": 0, "pad_unknown": 0,
                      "bmt_gets": 0, "bmt_hits": 0, "bmt_native": 0,
                      "bmt_sets": 0,
                      "pw_lookups": 0, "pw_hits": 0, "pw_freeze": 0,
                      "pw_native": 0, "pw_reuse": 0, "pw_recompile": 0,
                      "pw_cache_bypass": 0, "kernel_perf_bypass": 0,
                      "fusion_lookups": 0, "fusion_hits": 0,
                      "fusion_freeze": 0}
        self.miss_detail: list[dict] = []
        self.events: list[dict] = []
        # Optional forensic sink (Task 25z): when not None, every table
        # HIT appends a served-vs-recorded winner comparison — detects
        # the SILENT subset-drift failure mode (today's candidate set
        # is a subset of the recorded slot: the lookup still counts as
        # a hit, but argmin over the smaller set can pick a different
        # winner than the recorded one).
        self.forensics: list[dict] | None = None
        self._patches: list[tuple] = []
        self._installed = False
        self._capture_meta: dict | None = None

    # ------------------------------------------------------------------ API
    def install(self):
        if self._installed:
            raise RuntimeError("AutotunePin already installed")
        if self.mode == "capture":
            # Snapshot the stack fingerprint WHILE plan axes are in effect:
            # build_table runs AFTER cleanup/_rollback, which restores
            # process globals — recording them there stamps the table with
            # post-rollback state (task25l/29537: fp32_precision reverted
            # to 'highest' although the capture ran with allow_tf32=True
            # from the fp32_precision plan axis).
            self._capture_meta = _stack_meta()
        import torch  # noqa: F401  (lazy: module imports on login node)
        from torch._inductor import codecache, select_algorithm as _sa
        from torch._inductor.fx_passes import pad_mm as _padmm

        pin = self
        orig_lookup = codecache.PersistentCache.lookup

        def lookup(self_, choices, op, inputs, benchmark, hint_override=None):
            precision = torch.get_float32_matmul_precision()
            cache_key = (f"{inputs}_{hint_override}"
                         if hint_override is not None else inputs)
            slot = pin.table["choices"].get(op, {}).get(cache_key, {}) \
                                                    .get(precision)
            pin.stats["lookups"] += 1
            if slot is not None:
                try:
                    timings = {c: slot[c.hash_key()] for c in choices}
                except KeyError:
                    timings = None
                if timings is not None:
                    pin.stats["hits"] += 1
                    if pin.forensics is not None:
                        try:
                            cur_keys = {c.hash_key() for c in choices}
                            # NOTE: timings is keyed by the choice
                            # OBJECTS ({c: slot[c.hash_key()]}), not by
                            # hash strings — index with c, not c.hash_key()
                            served = min(choices, key=lambda c: timings[c])
                            full = min(slot, key=lambda k: slot[k])
                            pin.forensics.append({
                                "op": op, "key": cache_key[:120],
                                "n_cur": len(choices),
                                "n_slot": len(slot),
                                "subset": len(choices) < len(slot),
                                "served_winner": served.hash_key(),
                                "recorded_winner": full,
                                "winner_drift": full not in cur_keys,
                            })
                        except Exception as _e:
                            # never silent: a broken probe must show up
                            # in the dump, not vanish (25z v1 lesson)
                            pin.forensics.append(
                                {"error": repr(_e)[:200]})
                    if pin.record:
                        pin._record(op, cache_key, precision, choices,
                                    timings, src="table")
                    return timings
                # partial slot: treat as unknown, replace wholesale on
                # rebenchmark so stale+fresh timings never mix in one slot
                pin.stats["misses"] += 1
                pin.miss_detail.append(
                    {"op": op, "cache_key": cache_key[:160],
                     "kind": "partial-slot"})
            if benchmark is None:
                return {}
            pinned_op = op in pin.table["choices"]
            if pin.mode == "pin" and (slot is not None or pinned_op):
                res = benchmark(choices)
                assert all(c in res for c in choices), \
                    "benchmark returned incomplete timings"
                new_slot = {}
                for c, t in res.items():
                    new_slot[c.hash_key()] = t
                    pin.table["descriptions"].setdefault(
                        c.hash_key(), getattr(c, "description", ""))
                pin.table["choices"].setdefault(op, {})[cache_key] = \
                    {precision: new_slot}
                pin.stats["rebmk"] += 1
                if pin.record:
                    pin._record(op, cache_key, precision, choices, res,
                                src="rebmk")
                return res
            # capture mode (or op absent from a pin table): native semantics
            res = orig_lookup(self_, choices, op, inputs, benchmark,
                              hint_override)
            pin.stats["passthrough"] += 1
            if pin.record and res:
                pin._record(op, cache_key, precision, choices, res,
                            src="native")
            return res

        # prescreening OFF in both modes (see module docstring): the main
        # benchmark must see the full candidate set so captured slots are
        # complete for replay.
        # Capture the RAW class descriptor: torch defines prescreen_choices
        # as @staticmethod, and class attribute access unwraps staticmethod
        # to a plain function. Restoring that plain function would make the
        # next `self.prescreen_choices(...)` call BOUND (self passed as the
        # first arg -> "takes 4 positional arguments but 5 were given",
        # task26 job 30435/30436 forensics). Same trap on nested installs
        # (harness + executor): the inner uninstall restored the outer
        # wrapper's unwrapped function. Capture + restore staticmethod-ness.
        _ps_desc = _sa.AlgorithmSelectorCache.__dict__.get("prescreen_choices")
        _orig_prescreen_static = isinstance(_ps_desc, staticmethod)
        orig_prescreen = (_ps_desc.__func__ if _orig_prescreen_static
                          else _ps_desc)
        orig_set_pad = _padmm.set_cached_should_pad
        orig_get_pad = _padmm.get_cached_should_pad
        orig_set_bmt = _padmm.set_cached_base_mm_benchmark_time
        orig_get_bmt = _padmm.get_cached_base_mm_benchmark_time

        def prescreen(choices, name, inputs_key, prescreen_cache):
            return []

        def get_should_pad(key):
            pin.stats["pad_gets"] += 1
            if key in pin.table["pad"]:
                pin.stats["pad_hits"] += 1
                if pin.record:
                    pin.events.append({"kind": "pad", "key": key,
                                       "value": pin.table["pad"][key],
                                       "src": "table"})
                return pin.table["pad"][key]
            v = orig_get_pad(key)
            if pin.record:
                pin.events.append({"kind": "pad", "key": key, "value": v,
                                   "src": "native"})
            if v is not None and pin.mode == "pin":
                pin.stats["pad_native"] += 1
            return v

        def set_should_pad(key, value):
            pin.stats["pad_sets"] += 1
            if pin.record:
                pin.events.append({"kind": "pad", "key": key,
                                   "value": value, "src": "fresh"})
            if pin.mode == "pin" and key not in pin.table["pad"]:
                pin.stats["pad_unknown"] += 1
                pin.miss_detail.append({"kind": "pad", "key": key[:160]})
            orig_set_pad(key, value)

        def get_bmt(key):
            pin.stats["bmt_gets"] += 1
            if key in pin.table["base_mm_time"]:
                pin.stats["bmt_hits"] += 1
                if pin.record:
                    pin.events.append({"kind": "bmt", "key": key,
                                       "value": pin.table["base_mm_time"][key],
                                       "src": "table"})
                return pin.table["base_mm_time"][key]
            v = orig_get_bmt(key)
            if pin.record:
                pin.events.append({"kind": "bmt", "key": key, "value": v,
                                   "src": "native"})
            if v is not None and pin.mode == "pin":
                pin.stats["bmt_native"] += 1
            return v

        def set_bmt(key, value):
            pin.stats["bmt_sets"] += 1
            if pin.record:
                pin.events.append({"kind": "bmt", "key": key,
                                   "value": value, "src": "fresh"})
            if pin.mode == "pin" and key not in pin.table["base_mm_time"]:
                pin.stats["pad_unknown"] += 1
                pin.miss_detail.append({"kind": "bmt", "key": key[:160]})
            orig_set_bmt(key, value)

        # ---- pointwise/reduction autotuner hooks (Task 25i) ----------------
        import torch._inductor.runtime.triton_heuristics as _th
        orig_atoc = _th.CachingAutotuner.autotune_to_one_config
        orig_cdt = _th.CachingAutotuner._coordinate_descent_tuning

        def _pw_census(kind, self_, cfg, via, extra=None):
            """Task 25z3: pw-side census sink (active when the probe set
            pin.forensics = []). Records WHICH kernel got WHICH config —
            the freeze winners are the bit-level carriers of the canary
            drift (XBLOCK/num_warps change reduction order => FP bits)."""
            if pin.forensics is None:
                return
            try:
                e = {"pw": kind, "key": _pw_key(self_),
                     "kn": str(self_.inductor_meta.get("kernel_name", "?")),
                     "via": via, "cfg": _pw_cfg_ser(cfg)}
                if extra:
                    e.update(extra)
                pin.forensics.append(e)
            except Exception as _e:
                # never silent (25z v1 lesson): a broken probe must show
                pin.forensics.append({"error": repr(_e)[:200]})

        def _pw_after(self_, res_cfg, src):
            key = _pw_key(self_)
            kn = str(self_.inductor_meta.get("kernel_name", "?"))
            if pin.record or pin.mode == "capture":
                pin.events.append(
                    {"kind": "pw", "key": key, "kernel_name": kn,
                     "config": _pw_cfg_ser(res_cfg), "src": src})
            elif pin.mode == "pin":
                # census BEFORE the table mutation: name_in_table must
                # answer "was this kernel absent, or just key-mismatched?"
                nit = sorted(k for k, v in pin.table["pointwise"].items()
                             if v.get("kernel_name") == kn)
                _pw_census("freeze", self_, res_cfg, src,
                           {"name_in_table": nit})
                pin.table["pointwise"].setdefault(
                    key, {"kernel_name": kn, "config": _pw_cfg_ser(res_cfg)})
                pin.stats["pw_freeze"] += 1
                pin.miss_detail.append(
                    {"kind": "pw", "key": key, "kernel_name": kn[:80]})

        def autotune_to_one_config(self_, *args, **kwargs):
            pin.stats["pw_lookups"] += 1
            slot = pin.table["pointwise"].get(_pw_key(self_))
            if slot is not None and pin.mode == "pin":
                pin.stats["pw_hits"] += 1
                cfg = _pw_cfg_deser(slot["config"])
                # run() skips coordinate_descent_tuning once the current
                # launcher's config carries this flag — without it EVERY
                # launch would re-enter the (pinned) coordesc hook.
                cfg.found_by_coordesc = True
                l = _pw_pick_launcher(self_, cfg)
                if l is not None:
                    pin.stats["pw_reuse"] += 1
                    self_.launchers = [l]
                    _pw_census("hit", self_, cfg, "atoc", {"serve": "reuse"})
                    return
                pin.stats["pw_recompile"] += 1
                _ensure_kernel_fn(self_)
                self_.launchers = [
                    self_._precompile_config(cfg).make_launcher()]
                _pw_census("hit", self_, cfg, "atoc",
                           {"serve": "recompile"})
                return
            res = orig_atoc(self_, *args, **kwargs)
            if self_.launchers:
                if pin.mode == "pin":
                    pin.stats["pw_native"] += 1
                _pw_after(self_, self_.launchers[0].config, "greedy")
            return res

        def _coordinate_descent_tuning(self_, launcher, *args, **kwargs):
            pin.stats["pw_lookups"] += 1
            slot = pin.table["pointwise"].get(_pw_key(self_))
            if slot is not None and pin.mode == "pin":
                pin.stats["pw_hits"] += 1
                cfg = _pw_cfg_deser(slot["config"])
                cfg.found_by_coordesc = True  # see autotune_to_one_config
                l = _pw_pick_launcher(self_, cfg)
                if l is not None:
                    pin.stats["pw_reuse"] += 1
                    _pw_census("hit", self_, cfg, "cdt", {"serve": "reuse"})
                    return l
                pin.stats["pw_recompile"] += 1
                _ensure_kernel_fn(self_)
                res = self_._precompile_config(cfg).make_launcher()
                _pw_census("hit", self_, cfg, "cdt", {"serve": "recompile"})
                return res
            res = orig_cdt(self_, launcher, *args, **kwargs)
            cfg = getattr(res, "config", None)
            if cfg is not None:
                if pin.mode == "pin":
                    pin.stats["pw_native"] += 1
                _pw_after(self_, cfg, "coordesc")
            return res

        # ---- .best_config bypass (Task 25z3 root cause) --------------------
        # The on-disk autotune cache is read at CODEGEN time
        # (cached_autotune -> check_autotune_cache): a hit shrinks the
        # candidate list to [best] BEFORE any hook fires. Consequences
        # observed in the field: (1) pin mode — a frozen best_config
        # winner silently overrides the pin table (the shared-cache era
        # flip: 27898158 vs 4e39c86c at identical table state);
        # (2) capture mode — short-circuited kernels never reach the
        # hooks, so they never enter the table (the 15-freeze coverage
        # gap). Force a miss so every pw kernel flows through the
        # AutotunePin hooks; pin mode also drops the save side so the
        # on-disk cache is never mutated by a pinned run.
        orig_check_atc = _th.check_autotune_cache

        def check_autotune_cache_pin(configs, filename, inductor_meta):
            if pin.mode in ("pin", "capture"):
                pin.stats["pw_cache_bypass"] += 1
                return configs, None, {"autotune_cache_state": "pin-bypass",
                                       "num_configs": len(configs)}
            return orig_check_atc(configs, filename, inductor_meta)

        codecache.PersistentCache.lookup = lookup
        _sa.AlgorithmSelectorCache.prescreen_choices = staticmethod(prescreen)
        _padmm.get_cached_should_pad = get_should_pad
        _padmm.set_cached_should_pad = set_should_pad
        _padmm.get_cached_base_mm_benchmark_time = get_bmt
        _padmm.set_cached_base_mm_benchmark_time = set_bmt
        _th.CachingAutotuner.autotune_to_one_config = autotune_to_one_config
        _th.CachingAutotuner._coordinate_descent_tuning = \
            _coordinate_descent_tuning
        _th.check_autotune_cache = check_autotune_cache_pin

        # ---- worker-process .best_config kill (Task 25z41/42 root cause) --
        # The triton compile worker (SubprocPool = subprocess.Popen, a FRESH
        # interpreter — parent monkeypatches do NOT propagate into it) runs
        # the @pointwise decorator ITSELF: cached_autotune ->
        # check_autotune_cache -> AutotuneCache.read_best reads
        # <inductor_dir>/<shard>/*.best_config (torch 2.9 autotune_local_cache,
        # DEFAULT ON). Under a shared TORCHINDUCTOR_CACHE_DIR the worker
        # shrinks the candidate list to a stale [best_config] and pickles a
        # single-launcher CachingAutotuner back to the parent: parent run()
        # sees launchers==1 -> atoc NEVER fires (25z41 arm A forensics:
        # 0 atoc events vs golden's 39), and entries with
        # found_by_coordesc=true even skip the cdt hook -> 13 prefill pw
        # kernels launched with stale configs (d83f -> 6733 divergence).
        # The parent-side check_autotune_cache bypass above CANNOT reach the
        # worker (this also explains the 25z3 "15-freeze coverage gap" and
        # the 25z11 KC .best_config-carrier finding). The flag travels via
        # CODEGEN: config.autotune_local_cache=False is baked into
        # inductor_meta of every generated kernel (codegen/triton.py
        # inductor_meta_common), and the worker honors it
        # (AutotuneCache._setup_local_cache checks inductor_meta) -> no
        # .best_config reads OR writes in any worker, full candidate lists
        # restored, the atoc path re-armed. There is NO env-var mapping for
        # this flag (tested: TORCHINDUCTOR_AUTOTUNE_LOCAL_CACHE=0 is inert),
        # so the in-process set is the only channel. Must happen at install
        # time = before any codegen; restore on uninstall.
        # Task 25z43 VERDICT (job 29923): this flip is OFF by default
        # (isolate_local_cache=False). The factorial proved the flag itself
        # is toxic to table replay: atlc=False changes the inductor_meta
        # codegen bakes into generated template modules -> PyCodeCache key
        # -> TritonTemplateCaller.hash_key -> the table's candidate hashes
        # mismatch (113 GEMM partial-slot misses even with a private fresh
        # cache dir), while atlc default + private fresh dir reproduces
        # golden on both workloads with misses=0. The leak above is a
        # SHARED-DIR phenomenon: the fix is a fresh private
        # TORCHINDUCTOR_CACHE_DIR per pinned process (capstone startup),
        # never this flag.
        from torch._inductor import config as _inductor_config
        orig_atlc = _inductor_config.autotune_local_cache
        if pin.mode in ("pin", "capture") and pin.isolate_local_cache:
            _inductor_config.autotune_local_cache = False

        # ---- .best_config neutralization (Task 25z45 probe, job 29925) ----
        # The probe closed the 25z44 P-arm drift mechanism (d83f -> 9597):
        # an UNPINNED arm in the same process (the capstone's
        # reduce-overhead baseline) writes ITS OWN autotune decisions to
        # <inductor_dir>/*/*.best_config (27 files, bc=0->27); the next
        # pinned arm's recompile has its compile workers read those
        # entries at pw-module decoration -> single-launcher
        # CachingAutotuner -> the parent atoc hook NEVER fires for the 12
        # prefill/VLM kernels whose generated modules are IDENTICAL across
        # the two plans (denoise modules differ per mode, so they are
        # unaffected) -> those kernels run the baseline's configs instead
        # of the table's -> drift. NOT cudagraph trees (H4 still 9597
        # after reset_cudagraph_trees) and NOT cuBLAS workspace (H5 still
        # 9597 after clear_cublass_cache); H2 (=golden with no prior base
        # arm) proved pinned runs are self-idempotent. For a PINNED run
        # every .best_config entry in the active cache dir can only HARM:
        # the table is the serving surface, pinned arms empirically WRITE
        # ZERO entries (H1/H2 bc=0->0), and the worker-side read is the
        # one hole parent monkeypatches cannot reach (above). So pin/
        # capture install deletes them from the ACTIVE inductor cache dir
        # before any codegen. With the 25z43 private-fresh-dir protocol
        # this is a no-op in production; it also closes the 25z41_a-class
        # shared-dir worker leak at the root if a pinned run ever sees a
        # dirty dir (belt-and-suspenders, not a replacement for the
        # private dir — other shared surfaces, e.g. PersistentCache JSON,
        # are not covered by this deletion).
        if pin.mode in ("pin", "capture"):
            import glob as _glob
            import os as _os
            try:
                from torch._inductor.runtime.cache_dir_utils import (
                    cache_dir as _torch_cache_dir)
                _bc_root = _torch_cache_dir()
            except Exception:
                _bc_root = _os.environ.get("TORCHINDUCTOR_CACHE_DIR")
            self.bc_neutralized = 0
            if _bc_root and _os.path.isdir(_bc_root):
                for _bcf in _glob.glob(
                        _os.path.join(_bc_root, "**", "*.best_config"),
                        recursive=True):
                    try:
                        _os.remove(_bcf)
                        self.bc_neutralized += 1
                    except OSError:
                        pass
            if self.bc_neutralized:
                print(f"[autotune_pin] neutralized "
                      f"{self.bc_neutralized} .best_config file(s) in "
                      f"{_bc_root} (25z45: unpinned-arm writes bypass the "
                      f"table via worker decoration-time reads)",
                      flush=True)

        # 25z8: the .kernel_perf FUSION-benchmark timing cache. The
        # ComboKernel fusion decision (scheduler can_fuse: fuse iff
        # ms2-clone < ms1) is benchmark-driven, and
        # benchmark_codegened_module / benchmark_combo_kernel load
        # cached timings from <module>.kernel_perf next to the
        # generated code. That cache is NOT gated by
        # TORCHINDUCTOR_FX_GRAPH_CACHE and NOT covered by the
        # check_autotune_cache bypass — a shared cache dir feeds
        # stale timings against freshly measured counterparts =>
        # fusion-structure flips => reduction-order changes => the
        # regime flip (25z8 audit: 215 .kernel_perf files read in one
        # run; shared-era 27898158 vs fresh fce271f5). In pin/capture
        # mode force FRESH fusion benchmarks both sides of every
        # comparison: read side via os.path.exists (the closures
        # resolve it at call time), write side by skipping
        # .kernel_perf writes (a pinned run never mutates the
        # on-disk cache). Extension-scoped, restored on uninstall.
        import os.path as _osp
        orig_exists = _osp.exists
        _KP_SUFFIX = ".kernel_perf"

        def _exists_pin(path):
            try:
                if isinstance(path, str) and path.endswith(_KP_SUFFIX):
                    pin.stats["kernel_perf_bypass"] += 1
                    return False
            except Exception:
                pass
            return orig_exists(path)

        from torch._inductor.codegen import triton as _triton_codegen
        orig_write_atomic = _triton_codegen.write_atomic

        def _write_atomic_pin(path, data, *a, **k):
            if isinstance(path, str) and path.endswith(_KP_SUFFIX):
                return  # pinned runs never mutate the on-disk cache
            return orig_write_atomic(path, data, *a, **k)

        _osp.exists = _exists_pin
        _triton_codegen.write_atomic = _write_atomic_pin

        # ---- fusion-benchmark TIMING pin (Task 25z20) -------------------
        # The multi-template epilogue-fusion decision (scheduler
        # speedup_by_fusion -> TritonScheduling.benchmark_codegened_module;
        # active even with benchmark_fusion=False for is_multi_template
        # nodes — 25z19 forensics: 71-78 bcm calls/run on just 5 distinct
        # kernel sources) is driven by LIVE GPU timings: the 25z8
        # .kernel_perf bypass forces a FRESH benchmark of the same kernel
        # source every compile, and the ms drifts run-to-run (identical
        # source key measured 0.0016-0.0027 ms across children, one 0.0
        # failure; per-key spread up to 2x within a run). The near-tie
        # fuse-iff-ms_fused<ms_unfused decisions therefore flip -> the
        # fusion STRUCTURE (which epilogue ops fuse into the M=50 denoise
        # GEMM templates) flips -> bit-level canary drift that no
        # per-kernel pin table can catch (the table pins winners per
        # kernel, NOT the fusion key-set itself).
        # Fix: pin the benchmark TIMING per generated-kernel source-content
        # hash — the same key the .kernel_perf cache uses (PyCodeCache
        # names the module <content-hash>.py, cache-root-stable). Hit ->
        # serve the recorded ms and skip the benchmark entirely (the
        # decision input becomes a deterministic function of the table,
        # exactly like a warm .kernel_perf cache hit). Miss -> fresh
        # benchmark frozen into the in-memory table (first-query-wins,
        # same semantics as the pw freeze). benchmark_fused_nodes funnels
        # through benchmark_codegened_module, so this single hook covers
        # both the fused and the unfused side of every comparison.
        _TritonScheduling = _triton_codegen.TritonScheduling
        orig_bcm = _TritonScheduling.benchmark_codegened_module

        def _fusion_key(mod):
            try:
                mf = str(getattr(mod, "__file__", "") or "")
                base = mf.rsplit("/", 1)[-1]
                return base[:-3] if base.endswith(".py") else (base or None)
            except Exception:
                return None

        def benchmark_codegened_module_pin(self_, mod, *args, **kwargs):
            key = _fusion_key(mod)
            if key is None or pin.mode not in ("pin", "capture"):
                return orig_bcm(self_, mod, *args, **kwargs)
            pin.stats["fusion_lookups"] += 1
            slot = pin.table["fusion_timings"].get(key)
            if (slot is not None and slot.get("ms") is not None
                    and pin.mode == "pin"):
                pin.stats["fusion_hits"] += 1
                # cache-hit semantics: return (ms, module file) with NO
                # benchmark and NO compile side effect (matches the
                # original load_cache-hit return path).
                return (float(slot["ms"]),
                        getattr(mod, "__file__", None))
            res = orig_bcm(self_, mod, *args, **kwargs)
            try:
                ms = float(res[0] if isinstance(res, tuple) else res)
            except Exception:
                ms = None
            if pin.mode == "capture":
                pin.events.append({"kind": "fusion", "key": key, "ms": ms})
            elif slot is None and ms is not None and ms > 0:
                # freeze: first VALID benchmarked timing wins (in-memory
                # only); a failed (ms<=0) benchmark is not pinned so the
                # key re-benchmarks and may capture a valid value later.
                pin.table["fusion_timings"].setdefault(
                    key, {"ms": ms, "src": "fresh-freeze"})
                pin.stats["fusion_freeze"] += 1
            return res

        _TritonScheduling.benchmark_codegened_module = \
            benchmark_codegened_module_pin
        self._patches = [
            (codecache.PersistentCache, "lookup", orig_lookup),
            (_sa.AlgorithmSelectorCache, "prescreen_choices", orig_prescreen,
             _orig_prescreen_static),
            (_padmm, "get_cached_should_pad", orig_get_pad),
            (_padmm, "set_cached_should_pad", orig_set_pad),
            (_padmm, "get_cached_base_mm_benchmark_time", orig_get_bmt),
            (_padmm, "set_cached_base_mm_benchmark_time", orig_set_bmt),
            (_th.CachingAutotuner, "autotune_to_one_config", orig_atoc),
            (_th.CachingAutotuner, "_coordinate_descent_tuning", orig_cdt),
            (_th, "check_autotune_cache", orig_check_atc),
            (_inductor_config, "autotune_local_cache", orig_atlc),
            (_osp, "exists", orig_exists),
            (_triton_codegen, "write_atomic", orig_write_atomic),
            (_TritonScheduling, "benchmark_codegened_module", orig_bcm),
        ]
        self._installed = True
        return self

    def uninstall(self):
        for entry in self._patches:
            obj, attr, orig = entry[:3]
            is_static = entry[3] if len(entry) > 3 else False
            setattr(obj, attr,
                    staticmethod(orig) if is_static else orig)
        self._patches = []
        self._installed = False

    def __enter__(self):
        return self.install()

    def __exit__(self, *exc):
        self.uninstall()

    # -------------------------------------------------------------- helpers
    def _record(self, op, cache_key, precision, choices, timings, src):
        if self.mode == "capture":
            # Snapshot at DECISION time, not install time: the manual
            # wrapper capture flow (25m-25p) installs the wrapper BEFORE
            # execute_plan applies the fp32_precision axis, so the
            # install-time snapshot predates it (29542 stamped 'highest'
            # although every recorded decision ran under allow_tf32=True).
            # The install-time snapshot remains the fallback for a capture
            # run with zero recorded lookups.
            self._capture_meta = _stack_meta()
        slot = {}
        descs = {}
        for c, t in timings.items():
            h = c.hash_key()
            slot[h] = t
            descs[h] = getattr(c, "description", "")
        self.events.append({"kind": "lookup", "op": op,
                            "cache_key": cache_key, "precision": precision,
                            "timings": slot, "descriptions": descs,
                            "src": src})

    @staticmethod
    def _winners_from(choices: dict, descriptions: dict, top: int = 0) -> dict:
        """{op|cache_key8: winner} — selection fingerprint input."""
        out = {}
        for op, inputs in sorted(choices.items()):
            for ck, precs in sorted(inputs.items()):
                for prec, slot in sorted(precs.items()):
                    if not slot:
                        continue
                    h = min(slot, key=slot.get)
                    desc = descriptions.get(h, h)
                    out[f"{op}|{lib_stub(ck) & 0xffffffff:x}"] = \
                        f"{h[:16]}::{desc[:80]}::{slot[h]:.4f}"
        items = sorted(out.items())
        return dict(items[:top]) if top else dict(items)

    def winners(self, top: int = 0) -> dict:
        return self._winners_from(self.table["choices"],
                                  self.table["descriptions"], top)

    def effective_winners(self, top: int = 0) -> dict:
        """Winners of the EFFECTIVE table (capture mode: events merged in)."""
        t = self.build_table()
        return self._winners_from(t["choices"], t["descriptions"], top)

    def pw_winners(self, table: dict | None = None) -> dict:
        """{kernel_key8: "kernel_name::config-sig"} — selection fingerprint
        input for the pointwise/reduction side (empty table => {})."""
        t = (table or self.build_table()).get("pointwise", {})
        out = {}
        for key, entry in sorted(t.items()):
            cfg = entry["config"]
            sig = (f"kw={sorted(cfg['kwargs'].items())}"
                   f",w={cfg['num_warps']},s={cfg['num_stages']}")
            out[key] = f"{entry.get('kernel_name', '?')[:64]}::{sig}"
        return out

    # ----------------------------------------------------------- table I/O
    def build_table(self, extra_meta: dict | None = None) -> dict:
        """Materialize the decision table from recorded events (capture) or
        from the live table (pin mode after rebmks). Last-write-wins per
        (op, cache_key, precision) slot; pad/bmt keys merge dicts."""
        # Seed from the LIVE table (pin mode: loaded slots must survive —
        # job 29534 bug: unseeded choices made effective_winners() return
        # {} for pin installs, corrupting the selection fingerprint);
        # recorded events then overwrite (last-write-wins) per slot.
        choices: dict = {op: {ck: {p: dict(slot) for p, slot in precs.items()}
                              for ck, precs in inputs.items()}
                         for op, inputs in self.table["choices"].items()}
        descriptions: dict = dict(self.table["descriptions"])
        pad: dict = dict(self.table["pad"])
        bmt: dict = dict(self.table["base_mm_time"])
        pointwise: dict = dict(self.table["pointwise"])
        for ev in self.events:
            if ev["kind"] == "lookup":
                slot = choices.setdefault(ev["op"], {}) \
                              .setdefault(ev["cache_key"], {})
                slot[ev["precision"]] = dict(ev["timings"])
                descriptions.update(ev["descriptions"])
            elif ev["kind"] == "pad":
                if ev["value"] is not None:
                    pad[ev["key"]] = ev["value"]
            elif ev["kind"] == "bmt":
                if ev["value"] is not None:
                    bmt[ev["key"]] = ev["value"]
            elif ev["kind"] == "pw":
                pointwise[ev["key"]] = {
                    "kernel_name": ev["kernel_name"],
                    "config": ev["config"]}
        # Meta precedence: live stack < capture-time snapshot (capture
        # mode; the truth about when the decisions were made) < loaded
        # table meta (pin-mode rebuilds) < extra_meta.
        meta = dict(_stack_meta())
        if getattr(self, "_capture_meta", None):
            meta.update(self._capture_meta)
        else:
            meta.update(self.meta or {})
        if extra_meta:
            meta.update(extra_meta)
        return {"format": PIN_FORMAT, "meta": meta,
                "choices": choices, "descriptions": descriptions,
                "pad": pad, "base_mm_time": bmt,
                "pointwise": pointwise}

    @staticmethod
    def save(table: dict, path: str | Path):
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(table, indent=1))
        return p

    @staticmethod
    def load(path: str | Path, strict_meta: bool = True) -> dict:
        table = json.loads(Path(path).read_text())
        assert table.get("format") == PIN_FORMAT, \
            f"bad pin format: {table.get('format')}"
        if strict_meta:
            cur = _stack_meta()
            for k in ("torch", "gpu", "fp32_precision"):
                if cur.get(k) != table.get("meta", {}).get(k):
                    raise RuntimeError(
                        f"pin table meta mismatch on {k}: table="
                        f"{table['meta'].get(k)!r} current={cur.get(k)!r} — "
                        f"a pin table is only valid for its capture stack")
        return table

    def summary(self) -> dict:
        n_choices = sum(len(precs) for inputs in self.table["choices"].values()
                        for precs in inputs.values())
        n_slots = sum(len(inputs) for inputs in self.table["choices"].values())
        return {"stats": dict(self.stats),
                "misses_recorded": len(self.miss_detail),
                "table_ops": len(self.table["choices"]),
                "table_slots": n_slots,
                "table_choice_entries": n_choices,
                "table_pad": len(self.table["pad"]),
                "table_bmt": len(self.table["base_mm_time"]),
                "table_pointwise": len(self.table["pointwise"]),
                "table_fusion_timings": len(
                    self.table.get("fusion_timings", {}))}


def lib_stub(s: str) -> int:
    import hashlib
    return int(hashlib.sha256(s.encode()).hexdigest()[:8], 16)


# ---- Phase VIII §3 (§10.91): capture provenance + candidate legality -----
# A pin table's slots are keyed by GENERATED KERNEL SHAPES, which are a
# function of the graph structure (graph_passes restructure the denoise IR:
# fuse_shared_input_linears merges q/k/v projections into different GEMM
# shapes; per_request_licm re-hoists the loop body), the region axes, and
# the numerics axes (fp32_precision changes the fp32 GEMM candidate space;
# attention_qk_dtype changes the QK^T kernels). Pairing a table with a
# DIFFERENT plan is only valid when the structure match is verified — the
# spec's rule: verify table applicability for structure/kernel-selection-
# changing combos; regenerate via the deterministic PinPipeline when
# needed; NEVER edit local winners or assume additive gains.
def capture_provenance(plan) -> dict:
    """Record the plan context a pin table was captured under (stamp into
    meta.capture_provenance). Pure over CompilePlan — no torch needed."""
    return {
        "graph_passes": sorted(plan.graph_passes),
        "prefill": {"compile": plan.prefill.compile,
                    "mode": plan.prefill.mode,
                    "scope": plan.prefill.scope,
                    "vision": plan.prefill.vision,
                    "kv_clone": plan.prefill.kv_clone},
        "denoise": {"compile": plan.denoise.compile,
                    "mode": plan.denoise.mode,
                    "cudagraph": plan.denoise.cudagraph,
                    "granularity": plan.denoise.granularity,
                    "cudagraph_scope": plan.denoise.cudagraph_scope},
        "fp32_precision": plan.fp32_precision,
        "attention_qk_dtype": plan.attention_qk_dtype,
        "mark_step_begin": plan.mark_step_begin,
        "vision_batch_cameras": plan.vision_batch_cameras,
        "kernel_tier": plan.kernel_tier,
    }


def table_compatibility(meta: dict, plan, batch: int | None = None
                        ) -> tuple[list, list]:
    """(problems, warnings) for pairing a table's meta with a plan.

    problems: MUST NOT run (stack / numerics / workload / structure
    mismatch — the table's recorded decisions do not describe this
    execution). warnings: applicability UNVERIFIED (historical tables
    predate capture_provenance recording — they may still be valid, but
    a structure-changing plan needs a regenerated table, never an
    assumed-additive pairing).

    The strict stack checks mirror AutotunePin.load(strict_meta=True)
    (torch/gpu/fp32_precision) but add the axes load() cannot see
    (workload batch, graph/region provenance) and run WITHOUT raising so
    callers (parse_plan pre-check, AI context) can report all gaps at
    once. batch=None skips the workload check (the caller may not know
    the serving batch at decision time)."""
    problems: list = []
    warnings: list = []
    if not meta:
        return ["table has no meta"], warnings
    try:
        import torch
        cur_torch = torch.__version__
        if meta.get("torch") and meta["torch"] != cur_torch:
            problems.append(
                f"torch mismatch: table captured under {meta['torch']!r}, "
                f"current {cur_torch!r}")
        if meta.get("gpu") and torch.cuda.is_available():
            cur_gpu = torch.cuda.get_device_name(0)
            if meta["gpu"] != cur_gpu:
                problems.append(
                    f"gpu mismatch: table captured on {meta['gpu']!r}, "
                    f"current {cur_gpu!r}")
    except ImportError:
        pass
    if (meta.get("fp32_precision")
            and plan.fp32_precision != meta["fp32_precision"]):
        problems.append(
            f"fp32_precision mismatch: table captured under "
            f"{meta['fp32_precision']!r}, plan is {plan.fp32_precision!r} "
            "(TF32 vs IEEE changes the fp32 GEMM candidate space AND "
            "timings — replay across precisions is invalid)")
    if batch is not None and meta.get("workload"):
        want = f"B={batch}"
        if meta["workload"] != want:
            problems.append(
                f"workload mismatch: table captured at "
                f"{meta['workload']!r}, target {want!r} (fresh GEMM "
                "shapes at another batch re-benchmark => nondeterministic)")
    prov = meta.get("capture_provenance")
    if prov is None:
        warnings.append(
            "table records no capture_provenance — graph/region "
            "applicability UNVERIFIED (predates §10.91 provenance "
            "recording); structure-changing plans need a regenerated "
            "table via the deterministic PinPipeline, never an "
            "assumed-additive pairing")
    else:
        gp_t = sorted(prov.get("graph_passes", []))
        gp_p = sorted(plan.graph_passes)
        if gp_t != gp_p:
            problems.append(
                f"graph_passes mismatch: table captured under {gp_t}, "
                f"plan has {gp_p} (structure change => slot keys may not "
                "apply)")
        dn_t = prov.get("denoise", {})
        for f in ("mode", "granularity", "cudagraph_scope"):
            if f in dn_t and dn_t[f] != getattr(plan.denoise, f):
                problems.append(
                    f"denoise.{f} mismatch: table captured "
                    f"{dn_t[f]!r}, plan {getattr(plan.denoise, f)!r}")
        if (prov.get("fp32_precision")
                and prov["fp32_precision"] != plan.fp32_precision):
            problems.append(
                f"provenance fp32_precision mismatch: captured "
                f"{prov['fp32_precision']!r}, plan {plan.fp32_precision!r}")
    return problems, warnings