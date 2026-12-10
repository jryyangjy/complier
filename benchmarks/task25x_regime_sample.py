"""Task 25x — regime sampling + fresh-regime BASE envelope (unblock check).

25w (29611): A==B==C bit-identical (656f1c9a) across two fresh cache
dirs and one warm reuse — fresh-cache compile is deterministic WITHIN
a job. But 29602 (34 min earlier, same code, fresh cache, identical
stats shape 1165/1150/15) gave eec48f00 — a FOURTH state. Known
protocol delta: the 25v child ran 6 eager predicts before the canary;
the 25w child did not. Freeze forensics (25w-A): 15 pw freezes = 12
real kernels (incl. REDUCTION kernels triton_red_/triton_per_ layer-
norm/addmm families — reduction configs change reduction order =>
bit-level output differences) + 3 Placeholder.DESCRIPTIVE_NAME.

Hypothesis H1: fresh-cache benchmark sampling is RARELY nondeterminstic
(a config flip in one of the 15 frozen kernels, occasionally); 29602
was such a flip. H2: the eager preamble systematically shifts the
benchmark environment (allocator/workspace state) => 25v-style runs
land in a different stable state.

This job:
  F1,F2,F3 : fresh cache dirs, 25w protocol (no eager preamble),
             full freeze-config dump + board UUID each;
  P1       : fresh cache dir, 25v protocol (eager preamble BEFORE
             canary) — direct H2 test;
  S1       : SHARED cache (job env verbatim) — does 27898158 still
             reproduce on today's shared-cache state?
  BASE     : fresh cache dir, BASE B=2 install (NO pin) — the
             per-obs max_abs vs eager envelope, i.e. the number that
             decides whether the fresh regime can pass the 0.03 gate
             and unblock pin_pipeline B=2 validation.

Readout:
  F1==F2==F3 && P1 != F*  => H2 (eager preamble shifts state);
  F1!=F2 or F-spread      => H1 (sampling flips);
  S1 == 27898158          => shared-cache state still stable today;
  BASE gate               => fresh-regime base envelope vs 0.03.

Results -> results/task25x_regime_sample_{tag}.json. Env:
TORCHINDUCTOR_FX_GRAPH_CACHE=0.
"""
from __future__ import annotations

import argparse, gc, itertools, json, os, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OBS_NAMES = ("A", "B", "C", "D", "E", "F")
BATCH = 2
GOLDEN = ROOT / "results" / "autotune_pin_denoise_t25pB2H1.json"
REF_B2H1 = {"A": "4e39c86cbd815505", "B": "b99dbaed2f303580",
            "C": "9d5fc5c972687cd6", "D": "720c51f953c54514",
            "E": "3a86ed8a95878ed9", "F": "6ca46f4a3a8e0253"}
KNOWN = {"29542_ref": REF_B2H1["A"], "shared_29594": "27898158acb040d0",
         "fresh_29602": "eec48f00d0cdf3ab", "fresh_29611": "656f1c9a5cea61f2"}


def _board():
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True,
                             text=True, timeout=30).stdout.strip()
        return out.splitlines()[0] if out else "?"
    except Exception as e:
        return f"ERR {e}"


def _plan_dict(pin_path=None):
    d = {"graph_passes": ["per_request_licm",
                          "fuse_shared_input_linears"],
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
    if pin_path:
        d["autotune_pin"] = pin_path
    return d


def child(json_out: Path, role: str, eager_preamble: bool,
          use_pin: bool, shared_cache: bool):
    assert os.environ.get("TORCHINDUCTOR_FX_GRAPH_CACHE") == "0"
    import torch
    assert torch.cuda.is_available(), "GPU node required"
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    print(f"[child {role}] board: {_board()}", flush=True)

    out = {"role": role, "pid": os.getpid(), "board": _board(),
           "eager_preamble": eager_preamble, "use_pin": use_pin,
           "shared_cache": shared_cache,
           "cache_env": {k: os.environ.get(k) for k in
                         ("TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR")}}

    from p2_multilevel import load_policy
    from run_smolvla import build_batch
    from ai_compiler.compiler import execute_plan
    from ai_compiler.plan import CompilePlan
    import task25c_pin_probe as t25c
    t25c.torch = torch

    policy = load_policy()
    obs = {}
    for nm in OBS_NAMES:
        g = torch.Generator().manual_seed(t25c.OBS_SEEDS[nm])
        obs[nm] = build_batch(policy, "cuda", g, B=BATCH)

    eager_ref = None
    if eager_preamble or not use_pin:
        # eager MUST be captured BEFORE execute_plan installs the
        # compiled path (afterwards predict_action_chunk runs compiled)
        eager_ref = {}
        out["eager_hashes"] = {}
        with torch.inference_mode():
            for nm in sorted(obs):
                b, n = obs[nm]
                o = policy.predict_action_chunk(b, noise=n).cpu()
                out["eager_hashes"][nm] = t25c._bit_hash(o)
                if not use_pin:
                    eager_ref[nm] = o
        print(f"[child {role}] eager preamble done", flush=True)

    pin_path = str(GOLDEN.relative_to(ROOT)) if use_pin else None
    plan = CompilePlan.from_dict(_plan_dict(pin_path))
    assert not plan.validate()
    import torch._functorch.aot_autograd as aot_mod
    aot_mod.AOT_COUNTER = itertools.count(0)
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)

    import ai_compiler.autotune_pin as ap
    orig_init = ap.AutotunePin.__init__
    captured = []

    def _patched(self, *a, **k):
        orig_init(self, *a, **k)
        captured.append(self)

    if use_pin:
        ap.AutotunePin.__init__ = _patched
    rec = {}
    try:
        print(f"[child {role}] compile+replay ...", flush=True)
        with torch.inference_mode():
            _s, rep, cleanup = execute_plan(policy, obs["A"][0],
                                            obs["A"][1], plan)
            if use_pin:
                bits = {}
                for nm in sorted(obs):
                    b, n = obs[nm]
                    o = policy.predict_action_chunk(b, noise=n).cpu()
                    bits[nm] = t25c._bit_hash(o)
                rec["obs_bit_hashes"] = bits
                rec["canary_match_29542"] = bits == REF_B2H1
            else:
                # BASE role: per-obs max_abs vs the pre-install eager
                # reference (envelope derivation)
                ma = {}
                for nm in sorted(obs):
                    b, n = obs[nm]
                    o = policy.predict_action_chunk(b, noise=n).cpu()
                    ma[nm] = float((o - eager_ref[nm]).abs().max())
                rec["base_max_abs"] = {k: round(v, 6)
                                       for k, v in ma.items()}
                rec["gate_obsA_pass"] = bool(ma["A"] < 0.03)
            fs = rep.get("autotune_pin", {}).get("final_stats", {})
            if fs:
                rec["pin_stats"] = {k: fs.get(k) for k in
                                    ("lookups", "hits", "misses",
                                     "pw_lookups", "pw_hits", "pw_freeze",
                                     "rebmk", "pw_reuse", "pw_recompile")}
            cleanup()
    except Exception as e:
        import traceback; traceback.print_exc()
        rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
    finally:
        if use_pin:
            ap.AutotunePin.__init__ = orig_init
        if use_pin and captured:
            rec["pw_freeze_detail"] = [
                m for m in captured[-1].miss_detail if m.get("kind") == "pw"]
        gc.collect(); torch.cuda.empty_cache()
    out["canary"] = rec
    json_out.write_text(json.dumps(out, indent=1))
    print(f"[child {role}] done: A="
          f"{(rec.get('obs_bit_hashes') or {}).get('A')} "
          f"base={rec.get('base_max_abs')} err={rec.get('error')}",
          flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="t25x")
    ap.add_argument("--child", action="store_true")
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--role", default="F1")
    args = ap.parse_args()
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "benchmarks"))
    if args.child:
        role = args.role
        return child(Path(args.json_out), role,
                     eager_preamble=(role == "P1"),
                     use_pin=(role != "BASE"),
                     shared_cache=(role == "S1"))

    import torch  # noqa: F401
    assert torch.cuda.is_available(), "GPU node required"
    assert os.environ.get("TORCHINDUCTOR_FX_GRAPH_CACHE") == "0"
    print(f"[parent] hostname={os.uname().nodename}", flush=True)

    data = Path(os.environ.get(
        "FLOWSPEC_DATA", "/cluster/data/users/yjy/FlowSpec"))
    res_path = ROOT / "results" / f"task25x_regime_sample_{args.tag}.json"
    out = {"protocol": {"phase": "task25x_regime_sample", "batch": BATCH,
                        "known_states": KNOWN}}
    res_path.write_text(json.dumps(out, indent=1))

    roles = {}
    for i, r in enumerate(("F1", "F2", "F3", "P1", "BASE")):
        root = data / "artifacts" / f"task25x_{r}_{int(time.time())}"
        for sub in ("triton", "inductor", "xdg"):
            (root / sub).mkdir(parents=True, exist_ok=True)
        roles[r] = root
    roles["S1"] = None  # shared cache = job env verbatim

    kids = {}
    for role, root in roles.items():
        cj = (root / f"child_{role}.json") if root else \
            data / "artifacts" / f"task25x_S1_{int(time.time())}" / "c.json"
        if root is None:
            cj.parent.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        if root is not None:
            env["TRITON_CACHE_DIR"] = str(root / "triton")
            env["TORCHINDUCTOR_CACHE_DIR"] = str(root / "inductor")
            env["XDG_CACHE_HOME"] = str(root / "xdg")
        t0 = time.time()
        rc = subprocess.call([sys.executable, __file__, "--child",
                              "--role", role, "--json-out", str(cj)],
                             env=env)
        dt = time.time() - t0
        rec = {"rc": rc, "seconds": round(dt, 1),
               "cache_root": str(root) if root else "SHARED"}
        if cj.exists():
            rec.update(json.loads(cj.read_text()))
        kids[role] = rec
        out["children"] = kids
        out["cache_roots"] = {r: (str(v) if v else "SHARED")
                              for r, v in roles.items()}
        res_path.write_text(json.dumps(out, indent=1))
        print(f"[parent] child {role}: rc={rc} {dt:.0f}s", flush=True)

    h = {r: (kids[r].get("canary") or {}).get("obs_bit_hashes", {}).get("A")
         for r in ("F1", "F2", "F3", "P1", "S1")}
    fresh_states = {h[r] for r in ("F1", "F2", "F3") if h[r]}
    base = (kids["BASE"].get("canary") or {})
    out["verdict"] = {
        "fresh_A_hashes": h,
        "fresh_stable": len(fresh_states) == 1 and bool(fresh_states),
        "eager_preamble_effect": bool(h["P1"]) and h["P1"] not in fresh_states,
        "shared_matches_29594": h["S1"] == KNOWN["shared_29594"],
        "fresh_matches_29611": bool(fresh_states) == {KNOWN["fresh_29611"]},
        "base_gate_obsA": base.get("gate_obsA_pass"),
        "base_max_abs": base.get("base_max_abs"),
    }
    res_path.write_text(json.dumps(out, indent=1))
    print("VERDICT:", json.dumps(out["verdict"]), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())