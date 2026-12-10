"""Task 25y — compile-protocol validation: eager preamble reproduces the
OLD golden regime; base envelope under the protocol.

25x (29631) BREAKTHROUGH: P1 (fresh cache + EAGER PREAMBLE before
compile) reproduced the 29542 REF canary EXACTLY (4e39c86cbd815505) —
the old regime is reproducible TODAY. Full state map:
  fresh + preamble  -> 4e39c86c  (OLD regime!)
  fresh, no preamble-> 656f1c9a (F2/F3) / eec48f00 (F1, = 29602)
  shared, either    -> 27898158 (today's shared-cache decisions)
Model: max-autotune benchmark decisions for UNPINNED kernels (the 15
pw freezes; MA base benchmarks) depend on GPU clock/warm state at
benchmark time; decisions are cached (inductor cache) and served on
later runs. Eager preamble => boosted clocks => warm-state decisions
== old-era decisions (old-era jobs all ran eager refs before compile).
The flip window repopulated the shared cache with cold-state
decisions; fresh+preamble re-decides warm and lands on the old values.

This job validates the protocol before rebuilding anything:
  P2, P3: fresh dir, pinned canary, WITH preamble (x2 — is
          4e39c86c reproducible, not a lucky draw?)
  B2:     fresh dir, 25r-exact plan_base (denoise=reduce-overhead,
          NO pin), WITH preamble -> base envelope vs eager (the gate
          number under the protocol; old era measured 0.027004)
  B3:     fresh dir, plan_base, NO preamble -> cold-clock envelope
          (quantifies the clock effect on the BASE side)
  B4:     SHARED cache, plan_base, WITH preamble -> envelope on
          today's shared-cache decisions (what current deploys hit)
Clock sampling (nvidia-smi clocks.sm/pstate) at child start / after
preamble / after compile in every child; board UUID recorded.

Readout:
  P2==P3==REF => protocol reproduces the golden regime deterministically
  B2 <= 0.03  => gate passes under protocol => pin_pipeline B=2
                 validation unblockable (recapture/rebuild path)
  B3 vs B2    => clock sensitivity of the base envelope
  B4          => shared-cache state's gate standing

Results -> results/task25y_protocol_{tag}.json. Env:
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
OLDBASE_A = 0.027004   # 25m/29550-era base envelope obs-A
NEWBASE_A = 0.035972   # 29557-era base envelope obs-A


def _run(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True,
                              timeout=30).stdout.strip()
    except Exception as e:
        return f"ERR {e}"


def _clocks():
    return _run(["nvidia-smi", "--query-gpu=clocks.sm,pstate,memory.used",
                 "--format=csv,noheader"])


def _board():
    out = _run(["nvidia-smi", "-L"])
    return out.splitlines()[0] if out else "?"


def _plan_dict(denoise_mode):
    return {"graph_passes": ["per_request_licm",
                             "fuse_shared_input_linears"],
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


def child(json_out: Path, role: str):
    assert os.environ.get("TORCHINDUCTOR_FX_GRAPH_CACHE") == "0"
    import torch
    assert torch.cuda.is_available(), "GPU node required"
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    use_pin = role in ("P2", "P3")
    preamble = role in ("P2", "P3", "B2", "B4")
    shared = role == "B4"
    denoise_mode = "max-autotune" if use_pin else "reduce-overhead"

    out = {"role": role, "pid": os.getpid(), "board": _board(),
           "preamble": preamble, "shared_cache": shared,
           "denoise_mode": denoise_mode,
           "clocks_start": _clocks()}
    print(f"[child {role}] board={out['board']} clocks={out['clocks_start']}",
          flush=True)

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
    if preamble:
        eager_ref = {}
        with torch.inference_mode():
            for nm in sorted(obs):
                b, n = obs[nm]
                eager_ref[nm] = policy.predict_action_chunk(
                    b, noise=n).cpu().clone()
        out["clocks_after_preamble"] = _clocks()
        print(f"[child {role}] preamble done clocks={out['clocks_after_preamble']}",
              flush=True)

    pd = _plan_dict(denoise_mode)
    if use_pin:
        pd["autotune_pin"] = str(GOLDEN.relative_to(ROOT))
    plan = CompilePlan.from_dict(pd)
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
        print(f"[child {role}] compile ({denoise_mode}) ...", flush=True)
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
                fs = rep.get("autotune_pin", {}).get("final_stats", {})
                rec["pin_stats"] = {k: fs.get(k) for k in
                                    ("lookups", "hits", "misses",
                                     "pw_lookups", "pw_hits", "pw_freeze",
                                     "rebmk", "pw_reuse", "pw_recompile")}
            else:
                ma = {}
                for nm in sorted(obs):
                    b, n = obs[nm]
                    o = policy.predict_action_chunk(b, noise=n).cpu()
                    ma[nm] = round(float((o - eager_ref[nm]).abs().max()), 6)
                rec["base_max_abs"] = ma
                rec["gate_obsA_pass"] = bool(ma["A"] < 0.03)
            cleanup()
        out["clocks_after_compile"] = _clocks()
    except Exception as e:
        import traceback; traceback.print_exc()
        rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
    finally:
        if use_pin:
            ap.AutotunePin.__init__ = orig_init
            if captured:
                rec["pw_freeze_detail"] = [
                    m for m in captured[-1].miss_detail
                    if m.get("kind") == "pw"]
        gc.collect(); torch.cuda.empty_cache()
    out["canary"] = rec
    json_out.write_text(json.dumps(out, indent=1))
    print(f"[child {role}] done A={(rec.get('obs_bit_hashes') or {}).get('A')}"
          f" base={rec.get('base_max_abs')} err={rec.get('error')}",
          flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="t25y")
    ap.add_argument("--child", action="store_true")
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--role", default="P2")
    args = ap.parse_args()
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "benchmarks"))
    if args.child:
        return child(Path(args.json_out), args.role)

    import torch  # noqa: F401
    assert torch.cuda.is_available(), "GPU node required"
    assert os.environ.get("TORCHINDUCTOR_FX_GRAPH_CACHE") == "0"
    print(f"[parent] hostname={os.uname().nodename}", flush=True)

    data = Path(os.environ.get(
        "FLOWSPEC_DATA", "/cluster/data/users/yjy/FlowSpec"))
    res_path = ROOT / "results" / f"task25y_protocol_{args.tag}.json"
    out = {"protocol": {"phase": "task25y_protocol", "batch": BATCH,
                        "ref_b2h1": REF_B2H1, "oldbase_a": OLDBASE_A,
                        "newbase_a": NEWBASE_A}}
    res_path.write_text(json.dumps(out, indent=1))

    roles = {}
    for r in ("P2", "P3", "B2", "B3"):
        root = data / "artifacts" / f"task25y_{r}_{int(time.time())}"
        for sub in ("triton", "inductor", "xdg"):
            (root / sub).mkdir(parents=True, exist_ok=True)
        roles[r] = root
    roles["B4"] = None

    kids = {}
    for role, root in roles.items():
        if root is None:
            cj = data / "artifacts" / f"task25y_B4_{int(time.time())}" / "c.json"
            cj.parent.mkdir(parents=True, exist_ok=True)
        else:
            cj = root / f"child_{role}.json"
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

    hP2 = (kids["P2"].get("canary") or {}).get("obs_bit_hashes")
    hP3 = (kids["P3"].get("canary") or {}).get("obs_bit_hashes")
    b2 = (kids["B2"].get("canary") or {}).get("base_max_abs") or {}
    b3 = (kids["B3"].get("canary") or {}).get("base_max_abs") or {}
    b4 = (kids["B4"].get("canary") or {}).get("base_max_abs") or {}
    out["verdict"] = {
        "P2_eq_P3": bool(hP2) and hP2 == hP3,
        "P_eq_REF": bool(hP2) and hP2 == REF_B2H1,
        "P_hashes": {"P2": (hP2 or {}).get("A"), "P3": (hP3 or {}).get("A")},
        "B2_envelope": b2, "B2_gate": (kids["B2"].get("canary") or {}).get("gate_obsA_pass"),
        "B3_envelope": b3,
        "B4_envelope": b4,
        "B4_gate": (kids["B4"].get("canary") or {}).get("gate_obsA_pass"),
    }
    v = out["verdict"]
    if v["P_eq_REF"]:
        v["readout"] = ("PROTOCOL_VALIDATED: fresh+preamble reproduces the "
                        "29542 golden regime => rebuild caches under this "
                        "protocol / use per-exp caches; gate standing = "
                        f"B2 obsA={b2.get('A')} vs 0.03")
    else:
        v["readout"] = "PROTOCOL_NOT_REPRODUCIBLE — investigate P spread"
    res_path.write_text(json.dumps(out, indent=1))
    print("VERDICT:", json.dumps(out["verdict"]), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())