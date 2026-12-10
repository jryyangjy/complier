"""Task 25z18 — protocol x cache grid on the B=1 extended table: what
flips the draw, and which draw passes the gate?

25z16b/25z17 left four hash draws on the table (all zero-miss, table-served
GEMM 400/400 drift=0):

  draw        protocol            cache   table    gate
  REF_A4      child-proc (reseed) shared  ext      PASS (t25l2: obsC 0.034502)
    2da34406
  02ca280b    child-proc (reseed) fresh   ext      UNVALIDATED (FR2==FR3)
  89f96c08    25l-proc (no reseed) fresh  ext      FAIL (obsC 0.039026, 29778)
              == shared           ext      (89f96c08 again, 29779 => cache-
              independent under the 25l protocol)
  908a3830    25l-proc            shared  golden   FAIL (obsC 0.036456, t25l3,
              (2 freezes)

Protocol deltas between child-proc and 25l-proc runs: (a) child RE-SEEDS
torch.manual_seed(0)+cuda.manual_seed_all(0) after the eager preamble and
immediately before execute_plan; (b) child patches AutotunePin.__init__ for
forensics (recording-only — verified against the hook source); (c) 25l runs
phase_S first (CPU-only, pre-model). Inductor's benchmark path shows no
direct RNG use (grep), so the reseed effect (if any) is via some other
compile-time consumer — the grid settles it empirically.

Census facts (25z16b): the pw KEY-SET (fusion structure) varies per run
(FR 28 distinct keys / FR2-FR3 38 / SH 28; lookups 4065-4946); reduction-
order kernel configs are the bit-level carriers (25z8/57d3fbc). The
extended table (A4 26 + FR 13 freezes = 39 pw slots) covers BOTH observed
structures with 0 freezes.

Grid (each arm = fresh subprocess, gate-checked, forensics captured):
  A2  reseed=0 shared ext  -> control: expect 89f96c08 (25z17 replication)
  B   reseed=1 shared ext  -> expect REF_A4 if reseed is the flip factor
  C   reseed=1 fresh  ext  -> expect 02ca280b; GATE FIRST VALIDATION
                              (candidate deliverable: self-contained regime)

Verdict:
  reseed_is_flip = A2==89f96c08 and B==REF_A4 and C==02ca280b
  deliverable    = C if C.gate_pass else (B if B.gate_pass else NONE)
                    (B carries the shared-cache deployment caveat)
  neither passes => draw search over table variants (B=2 25z6 pattern)
                    under the reseed convention.

Results -> results/task25z18_protocol_grid_{tag}.json.
Env: TORCHINDUCTOR_FX_GRAPH_CACHE=0.
"""
from __future__ import annotations

import argparse, gc, itertools, json, os, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OBS_NAMES = ("A", "B", "C", "D", "E", "F")
EXT_TABLE = "results/autotune_pin_denoise_t25z16_ext.json"
ENVELOPE_SRC = ROOT / "results" / "task25c_pin_probe_t25c.json"
REF_A4 = {"A": "2da344061a2ff1b1", "B": "32bb98352f9dfe4a",
          "C": "e1df933d3c941244", "D": "ce74fc9813e08b8f",
          "E": "ed5e8b0b283026a4", "F": "e17efca27f583c1c"}
FR23 = {"A": "02ca280b52f1242f", "B": "3fc442d3d6bdd5f9",
        "C": "6a6f23c3c0226537", "D": "06277d00decbe8d6",
        "E": "fbcfca52e88ad306", "F": "f15b7ff66635b333"}
D89 = {"A": "89f96c08f05d7536", "B": "5557a64d82565c99",
       "C": "ffde967da56f6da8", "D": "d832a5aba049ebcc",
       "E": "c8709b6246dfb846", "F": "917d7c99c9bde3f8"}


def _plan_dict(table: str) -> dict:
    return {"graph_passes": ["per_request_licm", "fuse_shared_input_linears"],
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
            "attention_qk_dtype": "bf16",
            "autotune_pin": table}


def _run(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True,
                              timeout=30).stdout.strip()
    except Exception as e:
        return f"ERR {e}"


def child(json_out: Path, role: str, reseed: int, table: str):
    assert os.environ.get("TORCHINDUCTOR_FX_GRAPH_CACHE") == "0"
    import torch
    assert torch.cuda.is_available(), "GPU node required"
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    out = {"role": role, "pid": os.getpid(), "reseed": reseed,
           "table": table, "cache_root": os.environ.get(
               "TORCHINDUCTOR_CACHE_DIR", "SHARED"),
           "board": (_run(["nvidia-smi", "-L"]).splitlines() or ["?"])[0]}
    print(f"[child {role}] reseed={reseed} {out['board']}", flush=True)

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
        obs[nm] = build_batch(policy, "cuda", g, B=1)
    ref = {}
    with torch.inference_mode():  # eager preamble: ref + clock warm (REF)
        for nm in sorted(obs):
            b, n = obs[nm]
            ref[nm] = policy.predict_action_chunk(b, noise=n).cpu().clone()
    print(f"[child {role}] preamble done", flush=True)

    if reseed:
        # the protocol flip candidate: canonical RNG state before compile
        torch.manual_seed(0); torch.cuda.manual_seed_all(0)

    plan = CompilePlan.from_dict(_plan_dict(table))
    assert not plan.validate()
    import torch._functorch.aot_autograd as aot_mod
    aot_mod.AOT_COUNTER = itertools.count(0)

    import ai_compiler.autotune_pin as ap
    orig_init = ap.AutotunePin.__init__
    captured = []

    def _patched(self, *a, **k):
        orig_init(self, *a, **k)
        self.forensics = []
        captured.append(self)

    ap.AutotunePin.__init__ = _patched
    rec = {}
    envelope = (json.loads(ENVELOPE_SRC.read_text())
                ["phases"]["A0_base"]["obs_max_abs"])
    try:
        with torch.inference_mode():
            _s, rep, cleanup = execute_plan(policy, obs["A"][0],
                                            obs["A"][1], plan)
            bits, om, finite = {}, {}, True
            for nm in sorted(obs):
                b, n = obs[nm]
                o = policy.predict_action_chunk(b, noise=n).cpu()
                bits[nm] = t25c._bit_hash(o)
                finite = finite and bool(torch.isfinite(o).all())
                om[nm] = round((o - ref[nm]).abs().max().item(), 6)
            cleanup()
        rec["obs_bit_hashes"] = bits
        rec["obs_max_abs"] = om
        rec["finite"] = finite
        # gate_check reads rec.error / rec.finite / rec.obs_max_abs
        rec["gate_pass"], rec["gate_reason"] = t25c.gate_check(rec, envelope)
        fs = rep.get("autotune_pin", {}).get("final_stats", {})
        rec["pin_stats"] = {k: fs.get(k) for k in
                            ("lookups", "hits", "misses", "pw_lookups",
                             "pw_hits", "pw_freeze", "rebmk",
                             "pw_reuse", "pw_recompile")}
        # draw identification
        rec["match"] = {name: bits == refs
                        for name, refs in (("REF_A4", REF_A4),
                                           ("FR23", FR23), ("D89", D89))}
    except Exception as e:
        import traceback; traceback.print_exc()
        rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
        try:
            cleanup()
        except Exception:
            pass
    finally:
        ap.AutotunePin.__init__ = orig_init
        gc.collect(); torch.cuda.empty_cache()

    if captured and captured[-1].forensics is not None:
        fx = captured[-1].forensics
        pw = [f for f in fx if "pw" in f]
        fz = {}
        for f in pw:
            if f["pw"] == "freeze":
                fz.setdefault(f["key"], f)
        ht = {}
        for f in pw:
            if f["pw"] == "hit":
                ht.setdefault(f["key"], f)
        rec["census"] = {
            "n_pw_freeze_lookups": sum(1 for f in pw if f["pw"] == "freeze"),
            "pw_freeze_distinct_n": len(fz),
            "pw_hit_distinct_n": len(ht),
            "n_probe_errors": sum(1 for f in fx if "error" in f)}
    out["canary"] = rec
    json_out.write_text(json.dumps(out, indent=1))
    print(f"[child {role}] A={(rec.get('obs_bit_hashes') or {}).get('A')} "
          f"gate={rec.get('gate_pass')} match={rec.get('match')} "
          f"err={rec.get('error')}", flush=True)
    return 0


def _spawn(tag, role, reseed, cache_root, table, res_path, out):
    env = os.environ.copy()
    if cache_root is not None:
        env["TRITON_CACHE_DIR"] = str(cache_root / "triton")
        env["TORCHINDUCTOR_CACHE_DIR"] = str(cache_root / "inductor")
        env["XDG_CACHE_HOME"] = str(cache_root / "xdg")
    cj = (cache_root / f"child_{role}.json") if cache_root is not None \
        else Path("/tmp") / f"task25z18_{role}_{int(time.time())}.json"
    t0 = time.time()
    rc = subprocess.call([sys.executable, __file__, "--child",
                          "--role", role, "--reseed", str(reseed),
                          "--table", table, "--json-out", str(cj)], env=env)
    dt = time.time() - t0
    rec = {"rc": rc, "seconds": round(dt, 1),
           "cache": str(cache_root) if cache_root else "SHARED"}
    if cj.exists():
        rec.update(json.loads(cj.read_text()))
    out["arms"][role] = rec
    res_path.write_text(json.dumps(out, indent=1))
    print(f"[parent] arm {role}: rc={rc} {dt:.0f}s", flush=True)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="t25z18")
    ap.add_argument("--child", action="store_true")
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--role", default="A2")
    ap.add_argument("--reseed", type=int, default=0)
    ap.add_argument("--table", default=EXT_TABLE)
    args = ap.parse_args()
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "benchmarks"))
    if args.child:
        return child(Path(args.json_out), args.role, args.reseed,
                     args.table)

    import torch  # noqa: F401
    assert torch.cuda.is_available(), "GPU node required"
    assert os.environ.get("TORCHINDUCTOR_FX_GRAPH_CACHE") == "0"
    print(f"[parent] hostname={os.uname().nodename}", flush=True)

    data = Path(os.environ.get(
        "FLOWSPEC_DATA", "/cluster/data/users/yjy/FlowSpec"))
    res_path = ROOT / "results" / f"task25z18_protocol_grid_{args.tag}.json"
    out = {"protocol": {"phase": "task25z18_protocol_grid",
                        "table": EXT_TABLE, "refs": {
                            "REF_A4": REF_A4, "FR23": FR23, "D89": D89}},
           "arms": {}}
    res_path.write_text(json.dumps(out, indent=1))

    # A2: control (25l protocol, shared cache) — expect 89f96c08
    r_a2 = _spawn(args.tag, "A2", 0, None, EXT_TABLE, res_path, out)
    # B: reseed + shared — expect REF_A4 if reseed is the flip factor
    r_b = _spawn(args.tag, "B", 1, None, EXT_TABLE, res_path, out)
    # C: reseed + fresh — expect 02ca280b; gate first validation
    c_root = data / "artifacts" / f"task25z18_{args.tag}_C_{int(time.time())}"
    for sub in ("triton", "inductor", "xdg"):
        (c_root / sub).mkdir(parents=True, exist_ok=True)
    r_c = _spawn(args.tag, "C", 1, c_root, EXT_TABLE, res_path, out)

    def h(r):
        return ((r.get("canary") or {}).get("obs_bit_hashes") or {}).get("A")

    def gp(r):
        return (r.get("canary") or {}).get("gate_pass")

    v = out["verdict"] = {
        "hash_A2": h(r_a2), "hash_B": h(r_b), "hash_C": h(r_c),
        "gate_A2": gp(r_a2), "gate_B": gp(r_b), "gate_C": gp(r_c),
        "A2_is_D89": h(r_a2) == D89["A"],
        "B_is_REF_A4": h(r_b) == REF_A4["A"],
        "C_is_FR23": h(r_c) == FR23["A"],
    }
    v["reseed_is_flip_factor"] = bool(v["A2_is_D89"] and v["B_is_REF_A4"]
                                      and v["C_is_FR23"])
    if gp(r_c):
        v["deliverable"] = "C (reseed + fresh cache + extended table; " \
                           "self-contained)"
    elif gp(r_b):
        v["deliverable"] = "B (reseed + shared cache + extended table; " \
                           "shared-cache caveat)"
    else:
        v["deliverable"] = "NONE — draw search over table variants next"
    res_path.write_text(json.dumps(out, indent=1))
    print("VERDICT:", json.dumps(v, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())