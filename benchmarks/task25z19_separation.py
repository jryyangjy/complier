"""Task 25z19 — separate the two confounded flip factors: reseed vs job
position (GPU warm-up), + fusion-benchmark forensics.

25z18 left the flip factor ambiguous. Current-code draws and their
contexts:

  child (job pos)        reseed  cache   table   draw
  FR   (25z16b pos1)     1       fresh   golden  89f96c08
  FR2  (25z16b pos2)     1       fresh   ext     02ca280b
  FR3  (25z16b pos3)     1       fresh   ext     02ca280b
  SH   (25z16b pos4)     1       SHARED  ext     REF_A4 2da34406  <-- gate PASS
  A2   (25z18 pos1)      0       shared  ext     89f96c08
  B    (25z18 pos2)      1       shared  ext     02ca280b
  C    (25z18 pos3)      1       fresh   ext     02ca280b
  29778/29779 (25z17, single-run jobs)  0  fresh/shared  ext  89f96c08

reseed and job POSITION are perfectly confounded in every observation
(every pos>=2 run reseeded; every no-reseed run was pos1 or a single-run
job). Two hypotheses:
  H_pos    : the draw tracks GPU warm-up (pos1 -> 89f96c08, pos>=2 ->
             02ca280b); reseed is irrelevant. Mechanism: the 25z8 .kernel_perf
             bypass forces FRESH fusion benchmarks every compile; their
             timings are GPU-clock/thermal sensitive -> near-tie fusion
             decisions flip -> structure flips -> bits flip.
  H_reseed : the draw tracks the reseed flag (r0 -> 89f96c08, r1 ->
             02ca280b); position is irrelevant.

Design: ONE job, FOUR sequential children, each its OWN fresh cache dir
(cache held constant -> removed as a variable), reseed pattern
[r0, r1, r0, r1] across positions 1..4. The pattern crosses reseed with
position so the two hypotheses give different verdicts:
  H_pos    -> pos1=89f96c08, pos2=02ca280b, pos3=02ca280b, pos4=02ca280b
              (or another hot draw); the r0/r1 flag does NOT matter.
  H_reseed -> pos1(r0)=89f96c08, pos3(r0)=89f96c08,
              pos2(r1)=02ca280b, pos4(r1)=02ca280b.
  interaction / neither -> inspect the raw pattern.

Fusion forensics (observational, defensive): wrap TritonScheduling
.benchmark_codegened_module / .benchmark_fused_nodes / .benchmark_combo_kernel
to record every fusion-benchmark call (source-hash key from mod.__file__,
node names, returned ms) + a one-shot config snapshot (benchmark_fusion,
combo_kernels, max_autotune). The parent diffs the call sets across
children: if pos1 and pos2 benchmark DIFFERENT kernel sets or get
DIFFERENT ms, the fusion structure is benchmark/thermal-driven (H_pos
mechanism confirmed at the call level) and the fix is a fusion-timing pin
(.kernel_perf values keyed by source hash -> table-served).

Each child also: gate_check (full rec), obs bit hashes, pin_stats, pw
census — same as 25z18.

Results -> results/task25z19_separation_{tag}.json.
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
RESEED_PATTERN = (0, 1, 0, 1)  # positions 1..4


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


# ------------------------------------------------------- fusion forensics
def _install_fusion_forensics():
    """Observational wrappers around the fusion-benchmark functions.
    Records every call's key inputs + returned timing so the parent can
    diff fusion decisions across positions. NEVER alters behavior: the
    original is always called; any wrapper error is swallowed into the
    log. Returns (log_list, patches) — caller restores patches."""
    log: list = []
    patches: list = []
    try:
        from torch._inductor.codegen import triton as _tc
        TS = _tc.TritonScheduling

        def _modkey(mod):
            # source-hash key: basename of the generated module file
            # (PyCodeCache names it <content-hash>.py), stable across
            # cache roots. Fall back to the last 2 path components.
            try:
                mf = str(getattr(mod, "__file__", "?"))
                base = mf.rsplit("/", 1)[-1]
                return base[:-3] if base.endswith(".py") else base
            except Exception:
                return "<modkeyerr>"

        def _nn(x):
            try:
                if x is None:
                    return None
                if isinstance(x, (list, tuple)):
                    return sorted(str(v) for v in x)
                return [str(x)]
            except Exception:
                return "<nnerr>"

        # benchmark_codegened_module(self, mod, n_spills_threshold=8,
        #                           node_names=None) -> (ms, file)
        o_bcm = TS.benchmark_codegened_module

        def bcm(self, mod, *a, **k):
            res = o_bcm(self, mod, *a, **k)
            try:
                ms = res[0] if isinstance(res, tuple) else res
                log.append({"fn": "bcm", "key": _modkey(mod),
                            "nodes": _nn(k.get("node_names")),
                            "ms": round(float(ms), 6)})
            except Exception as e:
                log.append({"fn": "bcm", "err": repr(e)[:80]})
            return res

        TS.benchmark_codegened_module = bcm
        patches.append((TS, "benchmark_codegened_module", o_bcm))

        # benchmark_fused_nodes(self, nodes, n_spills_threshold=8)
        o_bfn = TS.benchmark_fused_nodes

        def bfn(self, nodes, *a, **k):
            res = o_bfn(self, nodes, *a, **k)
            try:
                ms = res[0] if isinstance(res, tuple) else res
                log.append({"fn": "bfn", "nodes": _nn(nodes),
                            "ms": round(float(ms), 6)})
            except Exception as e:
                log.append({"fn": "bfn", "err": repr(e)[:80]})
            return res

        TS.benchmark_fused_nodes = bfn
        patches.append((TS, "benchmark_fused_nodes", o_bfn))

        # benchmark_combo_kernel(self, node_list) -> (ms, ms_clone, ...)
        o_bck = TS.benchmark_combo_kernel

        def bck(self, node_list, *a, **k):
            res = o_bck(self, node_list, *a, **k)
            try:
                log.append({"fn": "bck", "nodes": _nn(node_list),
                            "ret": [round(float(x), 6) for x in res
                                    if isinstance(x, (int, float))]})
            except Exception as e:
                log.append({"fn": "bck", "err": repr(e)[:80]})
            return res

        TS.benchmark_combo_kernel = bck
        patches.append((TS, "benchmark_combo_kernel", o_bck))

        # one-shot config snapshot
        from torch._inductor import config as _cfg
        log.append({"fn": "config",
                    "benchmark_fusion": bool(getattr(_cfg, "benchmark_fusion", None)),
                    "combo_kernels": bool(getattr(_cfg, "combo_kernels", None)),
                    "max_autotune": bool(getattr(_cfg, "max_autotune", None)),
                    "combo_kernels_autotune": getattr(
                        _cfg, "combo_kernels_autotune", None)})
    except Exception as e:
        log.append({"install_error": repr(e)[:200]})
    return log, patches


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
    fx_log, fx_patches = [], []
    try:
        fx_log, fx_patches = _install_fusion_forensics()
    except Exception as e:  # never let forensics kill the run
        print(f"[child {role}] forensics install failed: {e}", flush=True)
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
        rec["gate_pass"], rec["gate_reason"] = t25c.gate_check(rec, envelope)
        fs = rep.get("autotune_pin", {}).get("final_stats", {})
        rec["pin_stats"] = {k: fs.get(k) for k in
                            ("lookups", "hits", "misses", "pw_lookups",
                             "pw_hits", "pw_freeze", "rebmk",
                             "pw_reuse", "pw_recompile",
                             "kernel_perf_bypass")}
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
        for obj, attr, orig in fx_patches:
            try:
                setattr(obj, attr, orig)
            except Exception:
                pass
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
    out["fusion_bench_log"] = fx_log
    out["canary"] = rec
    json_out.write_text(json.dumps(out, indent=1))
    n_fb = len([x for x in fx_log if x.get("fn") in ("bcm", "bfn", "bck")])
    print(f"[child {role}] A={(rec.get('obs_bit_hashes') or {}).get('A')} "
          f"gate={rec.get('gate_pass')} match={rec.get('match')} "
          f"fusion_bench_calls={n_fb} err={rec.get('error')}", flush=True)
    return 0


def _fresh_dirs(data: Path, tag: str, role: str):
    root = data / "artifacts" / f"task25z19_{tag}_{role}_{int(time.time())}"
    for sub in ("triton", "inductor", "xdg"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    return root


def _spawn(tag, role, reseed, cache_root, table, res_path, out):
    env = os.environ.copy()
    if cache_root is not None:
        env["TRITON_CACHE_DIR"] = str(cache_root / "triton")
        env["TORCHINDUCTOR_CACHE_DIR"] = str(cache_root / "inductor")
        env["XDG_CACHE_HOME"] = str(cache_root / "xdg")
    cj = (cache_root / f"child_{role}.json") if cache_root is not None \
        else Path("/tmp") / f"task25z19_{role}_{int(time.time())}.json"
    t0 = time.time()
    rc = subprocess.call([sys.executable, __file__, "--child",
                          "--role", role, "--reseed", str(reseed),
                          "--table", table, "--json-out", str(cj)], env=env)
    dt = time.time() - t0
    rec = {"rc": rc, "seconds": round(dt, 1), "position": role}
    if cj.exists():
        rec.update(json.loads(cj.read_text()))
    out["arms"][role] = rec
    res_path.write_text(json.dumps(out, indent=1))
    print(f"[parent] arm {role}: rc={rc} {dt:.0f}s", flush=True)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="t25z19")
    ap.add_argument("--child", action="store_true")
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--role", default="pos1")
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
    res_path = ROOT / "results" / f"task25z19_separation_{args.tag}.json"
    out = {"protocol": {"phase": "task25z19_separation",
                        "table": EXT_TABLE,
                        "reseed_pattern": list(RESEED_PATTERN),
                        "refs": {"REF_A4": REF_A4, "FR23": FR23,
                                 "D89": D89}},
           "arms": {}}
    res_path.write_text(json.dumps(out, indent=1))

    arms = {}
    for i, rs in enumerate(RESEED_PATTERN, start=1):
        role = f"pos{i}"
        root = _fresh_dirs(data, args.tag, role)  # fresh per child
        arms[role] = _spawn(args.tag, role, rs, root, EXT_TABLE,
                            res_path, out)

    def h(r):
        return ((r.get("canary") or {}).get("obs_bit_hashes") or {}).get("A")

    def gp(r):
        return (r.get("canary") or {}).get("gate_pass")

    def draw(r):
        ha = h(r)
        for name, refs in (("REF_A4", REF_A4), ("FR23", FR23), ("D89", D89)):
            if ha == refs["A"]:
                return name
        return f"UNKNOWN({str(ha)[:8]})"

    v = out["verdict"] = {
        "pattern": [draw(arms[f"pos{i}"]) for i in (1, 2, 3, 4)],
        "reseed": [RESEED_PATTERN[i - 1] for i in (1, 2, 3, 4)],
        "hashA": [h(arms[f"pos{i}"]) for i in (1, 2, 3, 4)],
        "gate": [gp(arms[f"pos{i}"]) for i in (1, 2, 3, 4)],
        "obsC": [((arms[f"pos{i}"].get("canary") or {})
                  .get("obs_max_abs") or {}).get("C") for i in (1, 2, 3, 4)],
    }
    # separation logic — robust to a pos4 gradient (e.g. REF_A4 if the
    # hottest run flips again). Primary discriminator: pos2(r1) vs pos3(r0)
    # share the warm band but differ in reseed; pos1(r0) vs pos3(r0) share
    # reseed but differ in position band (cold vs warm).
    p = v["pattern"]
    d1, d2, d3, d4 = p
    v["pos2_vs_pos3_same"] = (d2 == d3)   # diff reseed, same warm band
    v["pos1_vs_pos3_same"] = (d1 == d3)   # same reseed, cold vs warm
    v["r0_pair_same"] = (d1 == d3)
    v["r1_pair_same"] = (d2 == d4)
    if v["r0_pair_same"] and v["r1_pair_same"] and d1 != d2:
        v["H_reseed"] = True
        v["H_pos"] = False
        v["verdict"] = ("H_reseed: draw = f(reseed flag) (r0 children match, "
                        "r1 children match, r0!=r1); position irrelevant. "
                        "Reseed regime reproducible -> search the table "
                        "within it.")
    elif v["pos2_vs_pos3_same"] and not v["pos1_vs_pos3_same"]:
        v["H_reseed"] = False
        v["H_pos"] = True
        v["verdict"] = ("H_pos: draw = f(position) (pos2/pos3 match across "
                        "reseed; pos1 cold differs from warm); reseed "
                        "irrelevant. Fusion-benchmark forensics should show "
                        "position-dependent calls/ms -> fix = fusion-timing "
                        "pin (.kernel_perf values keyed by source hash).")
    else:
        v["H_reseed"] = False
        v["H_pos"] = False
        v["verdict"] = (f"INCONCLUSIVE/interaction: pattern={p} "
                        f"(pos2vs3={d2 == d3}, pos1vs3={d1 == d3}, "
                        f"r1pair={d2 == d4}) — inspect forensics diff")
    res_path.write_text(json.dumps(out, indent=1))
    print("VERDICT:", json.dumps(v, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())