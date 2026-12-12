"""pin_pipeline.py — deterministic autotune-table DERIVATION pipeline.

The task25m-25p probe chain (base envelope -> iterative capture
adoption -> per-slot bias attribution -> fidelity-aware hybrid
transform -> pw re-capture -> pin validation) was executed by four
hand-written benchmark scripts at B=2. This module turns it into ONE
reusable offline procedure, per the project contract: the AI proposes
a strategy (here: "derive a pinned table for workload W"), the
deterministic compiler executes it — no search loops, no model
changes, every decision either measured or a pure table transform.

Chain (each step's numerics recorded, nothing fabricated):
  1. envelope    base-system install (caller's base plan) -> per-obs
                 parity envelope (revised gate semantics, never
                 relaxed);
  2. capture     <= max_attempts {native MA capture -> table -> pin
                 replay}, each pin replay gate-checked (25j protocol:
                 the capture gate is not predictive). OUTCOME A (B=1
                 behavior): the first CLEAN pin replay (gate + zero
                 misses/freezes/rebmks) is adopted as the
                 latency_winners table and the chain ends at 6.
                 OUTCOME B (B=2 behavior — the latency winners carry
                 a systematic numerics bias, 25m: 0/6 clean): no
                 table is adopted; the LOWEST-obsA clean-replay draw
                 becomes the attribution base (29550: the last draw
                 was the worst of six — selection by measured obsA is
                 deterministic and avoids inflating every delta) and
                 the chain continues;
  3. attribute   full-table pin arm (obsA reference) + one single-slot
                 force-cuBLAS arm per GEMM slot -> per-slot bias delta
                 ranking (25n/25o);
  4. hybrid      forcing LADDER over the attribution ranking: rung 0 =
                 force cuBLAS on slots with delta >= delta_min (the
                 25p one-shot), later rungs add the next-ranked slot,
                 the last rung forces ALL forceable slots (25n's
                 full-cuBLAS fallback). Each rung is a pure timing
                 transform (the pin serves recorded timings to the
                 selector, so a fidelity-aware selection IS a table
                 transform) followed by re-capture + one gate-checking
                 pin replay; first clean rung wins (29550 lesson: the
                 one-shot only suffices at modest base bias);
  5. recapture   capture with the transformed table as base (GEMM
                 served by hybrid timings, pointwise recorded under
                 the hybrid fusion set — 25n side finding: family
                 switches change the pw kernel set);
  6. validate    pin replay of the derived table: gate + zero
                 misses/freezes/rebmks + 2 replays bit-identical;
  7. (optional)  paired rotated perf vs base via the caller's time_fn
                 (measured INSIDE the compiled install, before
                 cleanup — the benchmark harness pattern).

Usage: construct PinPipeline with the serving context and injected
gate/bit-hash/time callables, then run(). All GPU work happens inside
install(); the module never assumes a particular benchmark harness.
"""
from __future__ import annotations

import copy, gc, itertools, json, time
from pathlib import Path

DEFAULT_DELTA_MIN = 0.0015  # 25o cutoff: next-ranked slot was <= 0.000055
TRITON_PREFIX = "triton_"


def _penalize_family(slot: dict, pred) -> None:
    """Push every candidate matching pred() out of the selector's argmin."""
    mx = max(slot.values())
    for n in slot:
        if pred(n):
            slot[n] = mx * 10.0 + 1.0


class PinPipeline:
    def __init__(self, policy, obs, ref, plan_base, plan_ma, gate_check,
                 bit_hash, workdir: str | Path, log=print,
                 sleep_s: float = 2.0, max_attempts: int = 6,
                 delta_min: float = DEFAULT_DELTA_MIN, fingerprint=None):
        """policy/obs/ref: serving context (obs[nm] = (batch, noise) on
        cuda; ref[nm] = eager reference action chunk). plan_base/plan_ma:
        CompilePlan for the base (reduce-overhead) and MA systems.
        gate_check(rec, envelope) -> (bool, reason); bit_hash(tensor) ->
        str (MUST be the harness's hash — REF comparisons depend on it).
        fingerprint(wrapper) -> dict for the capture-vs-pin decision
        check (optional)."""
        import torch._functorch.aot_autograd as aot_mod
        self._aot = aot_mod
        self.policy = policy
        self.obs = obs
        self.ref = ref
        self.plans = {"base": plan_base, "ma": plan_ma}
        # Phase VIII §3 (§10.91): stamp the capture context into every
        # table this pipeline builds — the MA plan IS the capture context
        # (capture_loop installs under plans["ma"]). Tables without
        # provenance cannot be structure-applicability-checked (historical
        # tables warn-only in table_compatibility).
        from .autotune_pin import capture_provenance
        self.provenance = capture_provenance(plan_ma)
        self.gate_check = gate_check
        self.bit_hash = bit_hash
        self.workdir = Path(workdir)
        self.workdir.mkdir(parents=True, exist_ok=True)
        # flush: sbatch logs are block-buffered without a TTY and the
        # capture/attribution loop prints must stream for live polling
        self.log = (lambda *a, **k: log(*a, flush=True)) if log else log
        self.sleep_s = sleep_s
        self.max_attempts = max_attempts
        self.delta_min = delta_min
        self.fingerprint = fingerprint
        self.envelope = None
        self.n_installs = 0
        self._derived = None
        # optional callable(report) fired after each expensive step so
        # long runs can persist incrementally (sbatch jobs die too)
        self.report_hook = None
        self.report: dict = {"protocol": {"module": "pin_pipeline",
                                          "delta_min": delta_min,
                                          "max_attempts": max_attempts}}

    def _fire_hook(self):
        if self.report_hook is not None:
            try:
                self.report_hook(self.report)
            except Exception:
                pass

    # ------------------------------------------------------------- install
    def install(self, label: str, mode: str, wrapper=None,
                measure=None) -> dict:
        """One execute_plan install. `measure(policy, b, n, iters,
        warmup) -> dict` runs INSIDE the inference block right after
        execute_plan (before cleanup) — the only valid timing point."""
        self._aot.AOT_COUNTER = itertools.count(0)
        self.n_installs += 1
        if wrapper is not None:
            wrapper.install()
        rec = {"label": label, "mode": mode}
        cleanup = None
        try:
            import torch
            from ai_compiler.compiler import execute_plan
            with torch.inference_mode():
                _s, _report, cleanup = execute_plan(
                    self.policy, self.obs["A"][0], self.obs["A"][1],
                    self.plans[mode])
                bits, om, finite = {}, {}, True
                for nm in sorted(self.obs):
                    b, n = self.obs[nm]
                    o = self.policy.predict_action_chunk(b, noise=n).cpu()
                    bits[nm] = self.bit_hash(o)
                    finite = finite and bool(torch.isfinite(o).all())
                    om[nm] = round((o - self.ref[nm]).abs().max().item(), 6)
                rec["obs_bit_hashes"] = bits
                rec["obs_max_abs"] = om
                rec["finite"] = finite
                rec["gate_pass"], rec["gate_reason"] = self.gate_check(
                    rec, self.envelope)
                if measure is not None:
                    rec.update(measure(self.policy, self.obs["A"][0],
                                       self.obs["A"][1]))
        except Exception as e:
            import traceback; traceback.print_exc()
            rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
        finally:
            if cleanup is not None:
                try:
                    cleanup()
                except Exception:
                    pass
            if wrapper is not None:
                wrapper.uninstall()
            gc.collect()
            import torch
            torch.cuda.empty_cache()
        if wrapper is not None:
            rec["pin_stats"] = dict(wrapper.stats)
            if self.fingerprint is not None:
                fp = self.fingerprint(wrapper)
                if fp:
                    rec.update(fp)
        import torch
        torch.cuda.synchronize()
        time.sleep(self.sleep_s)
        return rec

    def _clean(self, rec: dict) -> bool:
        ps = rec.get("pin_stats", {})
        return (not rec.get("error") and rec.get("gate_pass")
                and ps.get("misses", 1) == 0
                and ps.get("pw_freeze", 1) == 0
                and ps.get("rebmk", 1) == 0
                and ps.get("hits") == ps.get("lookups")
                and ps.get("pw_hits") == ps.get("pw_lookups"))

    # ----------------------------------------------------------- chain steps
    def derive_envelope(self) -> dict:
        r = self.install("envelope_base", "base")
        if r.get("error"):
            raise RuntimeError(f"base install failed: {r['error']}")
        self.envelope = r.get("obs_max_abs")
        self.report["envelope"] = {"install": r, "envelope": self.envelope}
        return r

    def capture_loop(self) -> tuple[dict | None, tuple | None, list]:
        """25m C-loop. Returns (latency_table_or_None, (table, path)_or_
        None for the attribution base, attempts). Outcome A: the first
        clean pin replay is adopted (latency_table set). Outcome B: no
        adoption — the last captured table is the attribution base."""
        from ai_compiler.autotune_pin import AutotunePin
        attempts = []
        base = None
        for it in range(1, self.max_attempts + 1):
            cap = AutotunePin(mode="capture", record=True)
            rc = self.install(f"capture{it}", "ma", cap)
            att = {"iter": it, "capture": rc}
            attempts.append(att)
            if rc.get("error"):
                break
            table = cap.build_table(
                extra_meta={"pipeline_iter": it,
                            "capture_provenance": self.provenance})
            path = self.workdir / f"table_iter{it}.json"
            AutotunePin.save(table, path)
            att["table"] = str(path)
            pin = AutotunePin(AutotunePin.load(path, strict_meta=False),
                              mode="pin")
            rp = self.install(f"capture{it}_pinreplay", "ma", pin)
            att["pin"] = rp
            self.log(f"[capture{it}] pin gate={rp.get('gate_pass')} "
                     f"obsA={(rp.get('obs_max_abs') or {}).get('A')} "
                     f"clean={self._clean(rp)}")
            base = (table, path)
            if self._clean(rp):
                self.report["capture_attempts"] = attempts
                self.report["outcome"] = "A_latency_adopted"
                return table, base, attempts
        self.report["capture_attempts"] = attempts
        if base is None:
            raise RuntimeError(f"all {self.max_attempts} captures errored")
        # Attribution base = the LOWEST-obsA clean-replay draw, not the
        # last one (29550: iter6 happened to be the worst draw at 0.0443
        # vs iter4's 0.0342 — a bad base inflates every delta and the
        # hybrid transform cannot recover in one step). Selection by the
        # measured pin-replay obsA is a deterministic data-driven rule.
        from ai_compiler.autotune_pin import AutotunePin
        cands = [(a["pin"]["obs_max_abs"]["A"], a["table"])
                 for a in attempts
                 if a.get("table") and not a.get("pin", {}).get("error")]
        obsA, best_path = min(cands, key=lambda x: x[0])
        base = (AutotunePin.load(best_path, strict_meta=False),
                Path(best_path))
        self.report["outcome"] = "B_bias_attributed"
        self.report["base_selection"] = {"path": best_path,
                                         "pin_obsA": obsA,
                                         "rule": "lowest pin-replay obsA"}
        return None, base, attempts

    def attribute(self, table: dict) -> dict:
        """25n/25o: full arm + per-single-slot force-cuBLAS arms ->
        ranking of per-slot obs-A bias deltas."""
        from ai_compiler.autotune_pin import AutotunePin
        # choices[op][cache_key] maps precision -> {candidate: timing};
        # the pipeline's plan axis is fp32_precision="high" (force_slot
        # likewise keys "high", as in the 25n-25p chain).
        slots = []
        for op, ins in table["choices"].items():
            for ck, precs in ins.items():
                s = precs.get("high") or next(iter(precs.values()))
                slots.append({"op": op, "cache_key": ck,
                              "latency_winner":
                                  min(s, key=s.get).split("-")[0],
                              "n_choices": len(s)})
        full = self.install("attrib_full", "ma",
                            AutotunePin(table, mode="pin"))
        if full.get("error"):
            raise RuntimeError(f"full attribution arm failed: {full['error']}")
        ref_obsA = full["obs_max_abs"]["A"]
        arms = [{"label": "full", "obs_max_abs": full["obs_max_abs"],
                 "obs_bit_hashes": full.get("obs_bit_hashes"),
                 "delta_obsA": 0.0, "noop": False}]
        for i, s in enumerate(slots):
            t, noop = self.force_slot(table, s["op"], s["cache_key"])
            r = self.install(f"attrib_S{i:02d}", "ma",
                             AutotunePin(t, mode="pin"))
            arms.append({"label": f"S{i:02d}", "op": s["op"],
                         "cache_key": s["cache_key"],
                         "latency_winner": s["latency_winner"],
                         "noop": noop,
                         "obs_max_abs": r.get("obs_max_abs"),
                         "delta_obsA": (round(
                             ref_obsA - r["obs_max_abs"]["A"], 6)
                             if r.get("obs_max_abs") else None),
                         "pin_stats": r.get("pin_stats")})
            self.log(f"[attrib S{i:02d}] noop={noop} "
                     f"delta={arms[-1]['delta_obsA']}")
            self._fire_hook()
        ranked = sorted((a for a in arms if a["label"] != "full"
                         and not a.get("noop")
                         and a.get("delta_obsA") is not None),
                        key=lambda a: -a["delta_obsA"])
        self.report["attrib"] = {"ref_obsA": ref_obsA, "full": full,
                                 "slots": slots, "arms": arms,
                                 "ranking": ranked}
        return self.report["attrib"]

    @staticmethod
    def force_slot(table: dict, op: str, cache_key: str,
                   family_pred=lambda n: n.startswith(TRITON_PREFIX)
                   ) -> tuple[dict, bool]:
        """Penalize the triton family in ONE slot. Returns
        (table, noop); noop = slot has no triton candidate or no
        non-triton fallback (forcing would change nothing)."""
        t = copy.deepcopy(table)
        slot = t["choices"][op][cache_key]["high"]
        has_triton = any(family_pred(n) for n in slot)
        has_alt = any(not family_pred(n) for n in slot)
        if not (has_triton and has_alt):
            return t, True
        _penalize_family(slot, family_pred)
        return t, False

    def derive_hybrid(self, table: dict, attrib: dict) -> tuple[dict, list]:
        """Pure transform (25p): force cuBLAS on slots with
        delta >= delta_min. Returns (hybrid_table, forced_cache_keys)."""
        slots = [a for a in attrib["ranking"]
                 if a["delta_obsA"] >= self.delta_min]
        return self.apply_forcing(table, slots), [a["cache_key"]
                                                  for a in slots]

    def apply_forcing(self, table: dict, ranked_slots: list) -> dict:
        """Force cuBLAS on an explicit (already ranked) slot list."""
        t = copy.deepcopy(table)
        for a in ranked_slots:
            t, noop = self.force_slot(t, a["op"], a["cache_key"])
            assert not noop, f"forcing slot unexpectedly noop: {a}"
        return t

    def forcing_ladder(self, attrib: dict) -> list[list]:
        """Cumulative forcing rungs from the single attribution:
        rung 0 = slots with delta >= delta_min (the 25p one-shot);
        later rungs add the next-ranked slot; the LAST rung forces ALL
        forceable slots (25n's full-cuBLAS fallback, gate-passing at
        modest bias). 29550 lesson: one-shot forcing is only enough
        when the base draw's bias is modest — the ladder escalates
        instead of failing the whole direction."""
        forceable = [a for a in attrib["ranking"] if not a.get("noop")]
        first = 1
        for i, a in enumerate(forceable):
            if a["delta_obsA"] >= self.delta_min:
                first = i + 1
            else:
                break
        ks = list(range(max(first, 1), len(forceable) + 1))
        if len(ks) > 8:  # keep the cost bounded, always end with all
            ks = sorted(set(ks[:3] + [ks[len(ks) // 2],
                                      ks[max(3, len(ks) - 2)], ks[-1]]))
        return [forceable[:k] for k in ks]

    def recapture(self, table: dict, extra_meta: dict) -> dict:
        """25p step 5: capture with the transformed table as base —
        GEMM served by hybrid timings, pw recorded under the hybrid
        fusion set. Returns the derived table dict (also saved)."""
        from ai_compiler.autotune_pin import AutotunePin
        cap = AutotunePin(table, mode="capture", record=True)
        rc = self.install("recapture", "ma", cap)
        if rc.get("error"):
            raise RuntimeError(f"recapture failed: {rc['error']}")
        derived = cap.build_table(
            extra_meta={**(extra_meta or {}),
                        "capture_provenance": self.provenance})
        path = self.workdir / "table_derived.json"
        AutotunePin.save(derived, path)
        self.report["recapture"] = {"install": rc, "table": str(path)}
        return derived

    def validate(self, table: dict) -> bool:
        """25p D-step: pin replay must pass the gate clean; 2 more
        replays must be bit-identical to the first."""
        from ai_compiler.autotune_pin import AutotunePin
        v0 = self.install("validate_pin0", "ma",
                          AutotunePin(table, mode="pin"))
        clean0 = self._clean(v0)
        reps = []
        for i in (1, 2):
            r = self.install(f"validate_pin{i}", "ma",
                             AutotunePin(table, mode="pin"))
            heq = (r.get("obs_bit_hashes") == v0.get("obs_bit_hashes"))
            reps.append({"label": r["label"], "gate": r.get("gate_pass"),
                         "hash_eq": heq, "clean": self._clean(r),
                         "error": r.get("error")})
        ok = bool(clean0 and all(r["gate"] and r["hash_eq"] and r["clean"]
                                 and not r["error"] for r in reps))
        self.report["validate"] = {"pin0": v0, "reps": reps, "ok": ok}
        return ok

    def confirm_determinism(self, table: dict, ref_rec: dict) -> bool:
        """2 more pin replays must be bit-identical to an already
        gate-clean replay (the ladder's rung pin doubles as pin0)."""
        from ai_compiler.autotune_pin import AutotunePin
        reps = []
        for i in (1, 2):
            r = self.install(f"confirm_pin{i}", "ma",
                             AutotunePin(table, mode="pin"))
            reps.append({"label": r["label"], "gate": r.get("gate_pass"),
                         "hash_eq": (r.get("obs_bit_hashes")
                                     == ref_rec.get("obs_bit_hashes")),
                         "clean": self._clean(r), "error": r.get("error")})
        ok = bool(all(r["gate"] and r["hash_eq"] and r["clean"]
                      and not r["error"] for r in reps))
        self.report["confirm"] = {"reps": reps, "ok": ok}
        return ok

    def paired_perf(self, time_fn, rounds: int = 2) -> dict:
        """Optional cost/benefit step: rotated paired p50 vs base.
        time_fn(policy, b, n, iters, warmup) -> dict merged into the
        arm record (runs inside the compiled install)."""
        from ai_compiler.autotune_pin import AutotunePin
        rows = []
        for rnd in range(1, rounds + 1):
            order = ["base", "hybrid"] if rnd % 2 else ["hybrid", "base"]
            rrec = {"round": rnd, "order": order, "arms": {}}
            for aname in order:
                if aname == "base":
                    r = self.install(f"perf{rnd}_base", "base",
                                     measure=time_fn)
                else:
                    pin = AutotunePin(self._derived, mode="pin")
                    r = self.install(f"perf{rnd}_hybrid", "ma", pin,
                                     measure=time_fn)
                rrec["arms"][aname] = r
            a = rrec["arms"]["base"].get("p50A")
            b = rrec["arms"]["hybrid"].get("p50A")
            rrec["diff_ms"] = round(b - a, 3) if (a and b) else None
            rows.append(rrec)
            self.log(f"[perf{rnd}] base={a} hybrid={b} "
                     f"diff={rrec['diff_ms']}")
        import statistics
        diffs = [r["diff_ms"] for r in rows if r.get("diff_ms") is not None]
        out = {"rounds": rows,
               "median_diff_ms": statistics.median(diffs) if diffs else None,
               "wins": sum(1 for d in diffs if d < 0)}
        self.report["perf"] = out
        return out

    # ------------------------------------------------------------------ run
    def run(self, batch: int, paired_rounds: int = 0, time_fn=None) -> dict:
        """Full chain -> report dict. Raises on any step failure; the
        caller persists self.report. paired_rounds > 0 adds the perf
        step (requires time_fn)."""
        self.report["protocol"]["batch"] = batch
        t0 = time.perf_counter()
        self.derive_envelope()
        lat, base, _attempts = self.capture_loop()
        if lat is not None:
            # Outcome A: the latency winners are already gate-clean.
            self._derived = lat
            forced = []
            ok = self.validate(lat)
        else:
            # Outcome B: bias attribution -> forcing LADDER. Each rung:
            # transform (cumulative slot prefix) -> pw re-capture ->
            # one gate-checking pin replay. First clean rung is adopted
            # and confirmed bit-identical; the ladder always ends with
            # all-forceable-slots (25n full-cuBLAS fallback), so a bad
            # base draw degrades toward the known-good extreme instead
            # of failing the direction (29550 lesson).
            from ai_compiler.autotune_pin import AutotunePin
            attrib = self.attribute(base[0])
            ladder = self.forcing_ladder(attrib)
            if not ladder:
                raise RuntimeError(
                    "outcome B but no forceable slots — bias source "
                    "not in the GEMM families the ladder can switch")
            rungs, adopted_pin, cand = [], None, None
            for ri, slots in enumerate(ladder):
                forced = [a["cache_key"] for a in slots]
                hybrid = self.apply_forcing(base[0], slots)
                cand = self.recapture(
                    hybrid, extra_meta={
                        "workload": f"B={batch}",
                        "policy": "fidelity_hybrid", "rung": ri,
                        "pipeline_forced_slots": len(forced)})
                cap_obsA = ((self.report["recapture"]["install"]
                             .get("obs_max_abs") or {}).get("A"))
                rpin = self.install(f"rung{ri}_pin", "ma",
                                    AutotunePin(cand, mode="pin"))
                rungs.append({
                    "rung": ri, "n_forced": len(forced),
                    "forced_slots": forced, "recapture_obsA": cap_obsA,
                    "pin_gate": rpin.get("gate_pass"),
                    "pin_obsA": (rpin.get("obs_max_abs") or {}).get("A"),
                    "pin_obs_max_abs": rpin.get("obs_max_abs"),
                    "clean": self._clean(rpin), "error": rpin.get("error")})
                self.log(f"[rung{ri}] n_forced={len(forced)} "
                         f"pin gate={rpin.get('gate_pass')} obsA="
                         f"{rungs[-1]['pin_obsA']}")
                self._fire_hook()
                if self._clean(rpin):
                    adopted_pin = rpin
                    self._derived = cand
                    break
            self.report["rungs"] = rungs
            adopted = adopted_pin is not None
            self.report["hybrid"] = {
                "n_rungs": len(rungs),
                "adopted_rung": rungs[-1]["rung"] if adopted else None,
                "forced_slots": rungs[-1]["forced_slots"] if adopted
                else []}
            forced = self.report["hybrid"]["forced_slots"]
            ok = bool(adopted
                      and self.confirm_determinism(cand, adopted_pin))
        if paired_rounds > 0 and ok:
            assert time_fn is not None, "time_fn required for perf"
            self.paired_perf(time_fn, rounds=paired_rounds)
        elif paired_rounds > 0:
            self.report["perf"] = {"skipped": "no gate-passing rung "
                                              "(29557: even full-force "
                                              "landed 0.036 > 0.03 on a "
                                              "bad draw set)"}
        self.report["verdict"] = {
            "PIPELINE_OK": bool(ok),
            "outcome": self.report.get("outcome"),
            "n_forced_slots": len(forced), "forced_slots": forced,
            "n_installs": self.n_installs}
        self.report["wall_s"] = round(time.perf_counter() - t0, 1)
        return self.report