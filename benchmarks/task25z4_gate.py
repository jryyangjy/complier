"""Task 25z4 — gate validation of the PINNED deterministic system.

25z3 establishes WHICH table state is deterministic (extended table
=> pw side fully table-served, two fresh runs bit-identical). This job
answers the acceptance question for that frozen system: does it PASS
the numerics gate (NEVER relaxed)?

Gate protocol (identical to 25r/25y, per the standing rule):
  - obs-A: max_abs(compiled, eager) < 0.03 ABSOLUTE
  - other obs: max_abs < max(0.03, base_envelope[obs] + 0.005)
  - base_envelope from the 25r-exact plan_base (denoise=
    reduce-overhead, NO pin) under the same protocol (fresh + eager
    preamble), eager ref computed BEFORE execute_plan installs the
    compiled path (25y-B3 lesson: a no-preamble base has no eager
    ref — "cold envelope" is conceptually impossible).

Children:
  BASE — fresh + preamble + plan_base (no pin) => base envelope
  PIN  — fresh + preamble + MA denoise + pin table (--table, default
         results/task25z3_table_ext.json) => canary hashes + per-obs
         max_abs vs the SAME eager ref

Readout:
  PIN hashes == 25z3 FR2/FR3 hashes  => gate protocol reproduces the
      deterministic regime (cross-job determinism)
  gate_obsA_pass AND per-obs parity  => the pinned system is
      ACCEPTABLE; pin_pipeline B=2 validation unblocked
  gate fail                           => the frozen draw itself is
      outside the envelope; report magnitudes (do NOT relax the gate —
      next lever: which freeze kernel's config carries the error, via
      the 25z3 census configs)

Results -> results/task25z4_gate_{tag}.json. Env:
TORCHINDUCTOR_FX_GRAPH_CACHE=0.
"""
from __future__ import annotations

import argparse, gc, itertools, json, os, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OBS_NAMES = ("A", "B", "C", "D", "E", "F")
BATCH = 2
GATE_A = 0.03
GATE_SLACK = 0.005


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


def _plan_dict(denoise_mode, table_path: str | None):
    pd = {"graph_passes": ["per_request_licm",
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
    if table_path:
        pd["autotune_pin"] = table_path
    return pd


def child(json_out: Path, role: str, table_path: str | None):
    assert os.environ.get("TORCHINDUCTOR_FX_GRAPH_CACHE") == "0"
    import torch
    assert torch.cuda.is_available(), "GPU node required"
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    use_pin = role == "PIN"
    denoise_mode = "max-autotune" if use_pin else "reduce-overhead"

    out = {"role": role, "pid": os.getpid(), "board": _board(),
           "preamble": True, "denoise_mode": denoise_mode,
           "table": table_path, "clocks_start": _clocks()}
    print(f"[child {role}] board={out['board']}", flush=True)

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

    # eager preamble: warms clocks AND computes the eager ref BEFORE any
    # compiled path is installed (25y-B3 lesson)
    eager_ref = {}
    with torch.inference_mode():
        for nm in sorted(obs):
            b, n = obs[nm]
            eager_ref[nm] = policy.predict_action_chunk(
                b, noise=n).cpu().clone()
    out["clocks_after_preamble"] = _clocks()
    print(f"[child {role}] preamble done", flush=True)

    tp = None
    if use_pin:
        tp = table_path
        assert tp and Path(tp).exists(), f"pin table missing: {tp}"
    plan = CompilePlan.from_dict(_plan_dict(denoise_mode, tp))
    assert not plan.validate()
    import torch._functorch.aot_autograd as aot_mod
    aot_mod.AOT_COUNTER = itertools.count(0)
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)

    import ai_compiler.autotune_pin as ap
    orig_init = ap.AutotunePin.__init__
    captured = []

    def _patched(self, *a, **k):
        orig_init(self, *a, **k)
        self.forensics = []
        captured.append(self)

    if use_pin:
        ap.AutotunePin.__init__ = _patched
    rec = {}
    try:
        print(f"[child {role}] compile ({denoise_mode}) ...", flush=True)
        with torch.inference_mode():
            _s, rep, cleanup = execute_plan(policy, obs["A"][0],
                                            obs["A"][1], plan)
            ma, bits = {}, {}
            for nm in sorted(obs):
                b, n = obs[nm]
                o = policy.predict_action_chunk(b, noise=n).cpu()
                bits[nm] = t25c._bit_hash(o)
                ma[nm] = round(float((o - eager_ref[nm]).abs().max()), 6)
            rec["obs_bit_hashes"] = bits
            rec["max_abs"] = ma
            rec["gate_obsA_pass"] = bool(ma["A"] < GATE_A)
            cleanup()
        out["clocks_after_compile"] = _clocks()
        if use_pin:
            fs = rep.get("autotune_pin", {}).get("final_stats", {})
            rec["pin_stats"] = {k: fs.get(k) for k in
                                ("lookups", "hits", "misses", "pw_lookups",
                                 "pw_hits", "pw_freeze", "rebmk",
                                 "pw_reuse", "pw_recompile",
                                 "pw_cache_bypass")}
    except Exception as e:
        import traceback; traceback.print_exc()
        rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
    finally:
        if use_pin:
            ap.AutotunePin.__init__ = orig_init
            if captured and captured[-1].forensics is not None:
                fx = captured[-1].forensics
                pw_f = [f for f in fx if f.get("pw") == "freeze"]
                rec["pw_freeze_distinct"] = {f["key"]: f
                                             for f in pw_f}
        gc.collect(); torch.cuda.empty_cache()
    out["canary"] = rec
    json_out.write_text(json.dumps(out, indent=1))
    print(f"[child {role}] done A={(rec.get('obs_bit_hashes') or {}).get('A')}"
          f" maxA={rec.get('max_abs', {}).get('A')}"
          f" err={rec.get('error')}", flush=True)
    return 0


def _spawn(role, root, table_path, res_path, out):
    env = os.environ.copy()
    if root is not None:
        env["TRITON_CACHE_DIR"] = str(root / "triton")
        env["TORCHINDUCTOR_CACHE_DIR"] = str(root / "inductor")
        env["XDG_CACHE_HOME"] = str(root / "xdg")
        cj = root / f"child_{role}.json"
    else:
        cj = Path("/tmp") / f"task25z4_{role}_{int(time.time())}.json"
    t0 = time.time()
    rc = subprocess.call([sys.executable, __file__, "--child",
                          "--role", role,
                          "--table", table_path or "",
                          "--json-out", str(cj)], env=env)
    dt = time.time() - t0
    rec = {"rc": rc, "seconds": round(dt, 1),
           "cache_root": str(root) if root else "SHARED"}
    if cj.exists():
        rec.update(json.loads(cj.read_text()))
    out["children"][role] = rec
    res_path.write_text(json.dumps(out, indent=1))
    print(f"[parent] child {role}: rc={rc} {dt:.0f}s", flush=True)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="t25z4")
    ap.add_argument("--child", action="store_true")
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--role", default="BASE")
    ap.add_argument("--table", default="")
    args = ap.parse_args()
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "benchmarks"))
    if args.child:
        return child(Path(args.json_out), args.role, args.table or None)

    import torch  # noqa: F401
    assert torch.cuda.is_available(), "GPU node required"
    assert os.environ.get("TORCHINDUCTOR_FX_GRAPH_CACHE") == "0"
    print(f"[parent] hostname={os.uname().nodename}", flush=True)

    data = Path(os.environ.get(
        "FLOWSPEC_DATA", "/cluster/data/users/yjy/FlowSpec"))
    table = args.table or str(ROOT / "results" /
                              "task25z3_table_ext.json")
    res_path = ROOT / "results" / f"task25z4_gate_{args.tag}.json"
    out = {"protocol": {"phase": "task25z4_gate", "batch": BATCH,
                        "table": table, "gate_a": GATE_A,
                        "gate_slack": GATE_SLACK},
           "children": {}}
    res_path.write_text(json.dumps(out, indent=1))

    base_root = data / "artifacts" / f"task25z4_BASE_{int(time.time())}"
    pin_root = data / "artifacts" / f"task25z4_PIN_{int(time.time())}"
    for r in (base_root, pin_root):
        for sub in ("triton", "inductor", "xdg"):
            (r / sub).mkdir(parents=True, exist_ok=True)

    r_base = _spawn("BASE", base_root, None, res_path, out)
    r_pin = _spawn("PIN", pin_root, table, res_path, out)

    be = (r_base.get("canary") or {}).get("max_abs") or {}
    pe = (r_pin.get("canary") or {}).get("max_abs") or {}
    parity = {}
    gate_ok = True
    for nm in OBS_NAMES:
        if nm not in be or nm not in pe:
            parity[nm] = None
            gate_ok = False
            continue
        lim = max(GATE_A, be[nm] + GATE_SLACK)
        ok = pe[nm] < lim if nm != "A" else pe[nm] < GATE_A
        parity[nm] = {"err": pe[nm], "limit": round(lim, 6),
                      "base_env": be[nm], "pass": bool(ok)}
        gate_ok = gate_ok and ok
    out["verdict"] = {
        "base_envelope": be, "pin_max_abs": pe,
        "pin_hashes": (r_pin.get("canary") or {}).get("obs_bit_hashes"),
        "pin_freeze_n": len((r_pin.get("canary") or {})
                            .get("pw_freeze_distinct") or {}),
        "pin_stats": (r_pin.get("canary") or {}).get("pin_stats"),
        "parity": parity, "gate_pass": bool(gate_ok),
    }
    v = out["verdict"]
    if r_pin.get("rc") != 0 or (r_pin.get("canary") or {}).get("error"):
        v["readout"] = "PIN child failed — see error"
    elif gate_ok:
        v["readout"] = (f"GATE_PASS: pinned deterministic system "
                        f"(table={Path(table).name}) passes obs-A "
                        f"{pe.get('A')} < 0.03 and per-obs parity; "
                        f"freezes={v['pin_freeze_n']}; pin_pipeline "
                        f"B=2 validation unblocked")
    else:
        bad = {k: x for k, x in parity.items() if x and not x["pass"]}
        v["readout"] = (f"GATE_FAIL: {bad} — frozen draw outside "
                        f"envelope; do NOT relax the gate; identify the "
                        f"carry kernel via freeze configs + per-kernel "
                        f"ablation")
    res_path.write_text(json.dumps(out, indent=1))
    print("VERDICT:", json.dumps(out["verdict"], indent=1), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())