"""Task 25z8 — EMPIRICAL carrier identification: audit every file read
from the shared inductor cache dir during an X1-replica run.

25z5: shared inductor dir is the carrier (X1 shared-ind+fresh-tri =
27898158, X2 fresh-ind+shared-tri = fce271f5). 25z5b: the AOT
autograd cache is NOT it (disable changes nothing). Static forensics
keep eliminating suspects: FX_GRAPH_CACHE=0 gates the FxGraphCache
read path (compile_fx.py use_cache=False), coordesc caches in-memory,
select_algorithm caches in-memory, the one kernel examined offline has
IDENTICAL normalized ttgir AND identical SASS (the 38 keydir
mismatches are debug-path artifacts for that kernel). Yet the shared
run structurally differs (pw_lookups 1722 vs 1165, recompile 22 vs
42, bypass 204 vs 215) — the compiled structure itself changes.

Code archaeology is exhausted; MEASURE instead. Python audit hooks
(sys.addaudithook) capture every open()/os.open() in-process. The
child installs a hook filtering paths under the shared inductor dir,
runs the X1 replica (shared ind + fresh triton + EXT table + pin
canary), then dumps:
  - every DISTINCT file OPENED FOR READ under the shared dir (+count)
  - every distinct write path family (for completeness)
  - pin stats (must reproduce 27898158 — X1 config validity)

Readouts:
  reads found (e.g. .best_config / aotautograd / 2-char code entries)
      => carrier identified; the bypass/gating has a hole there.
  ZERO reads under the shared dir => the carrier is NOT file reads;
      mechanism is elsewhere (next: compare in-process codegen events,
      e.g. TORCHINDUCTOR_VERBOSE / compile-event counts X1 vs FR2).

One child run (~90s + audit overhead). Env:
TORCHINDUCTOR_FX_GRAPH_CACHE=0.
"""
from __future__ import annotations

import argparse, gc, itertools, json, os, sys, time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OBS_NAMES = ("A", "B", "C", "D", "E", "F")
BATCH = 2
EXT = ROOT / "results" / "task25z3_table_ext.json"
REF_SHARED_A = "27898158acb040d0"

# --- audit hook (installed FIRST, before any FlowSpec import) ---------
SH_DIR = os.environ.get("AUDIT_DIR", "")
AUDIT_EVENTS: list = []


def _audit_hook(event, args):
    if not SH_DIR:
        return
    if event == "open":
        try:
            p = args[0]
            p = p.decode() if isinstance(p, bytes) else p
        except Exception:
            return
        if isinstance(p, str) and p.startswith(SH_DIR):
            mode = str(args[1]) if len(args) > 1 and args[1] else "r"
            AUDIT_EVENTS.append(("open", p, mode))
    elif event == "os.open":
        try:
            p = args[0]
            p = p.decode() if isinstance(p, bytes) else p
        except Exception:
            return
        if isinstance(p, str) and p.startswith(SH_DIR):
            flags = args[1] if len(args) > 1 else 0
            # O_RDONLY=0: flags&3 == 0 means read-only
            mode = "r" if (flags & 3) == 0 else "w"
            AUDIT_EVENTS.append(("os.open", p, mode))


sys.addaudithook(_audit_hook)


def _plan_dict(table_path: Path):
    return {"graph_passes": ["per_request_licm",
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
            "attention_qk_dtype": "bf16",
            "autotune_pin": str(Path(table_path).resolve().relative_to(ROOT))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json-out", required=True)
    args = ap.parse_args()
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "benchmarks"))

    import torch
    assert torch.cuda.is_available(), "GPU node required"
    assert os.environ.get("TORCHINDUCTOR_FX_GRAPH_CACHE") == "0"
    assert SH_DIR, "AUDIT_DIR must point at the shared inductor dir"
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    print(f"[audit-child] hostname={os.uname().nodename} "
          f"audit_dir={SH_DIR}", flush=True)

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
    eager_ref = {}
    with torch.inference_mode():
        for nm in sorted(obs):
            b, n = obs[nm]
            eager_ref[nm] = policy.predict_action_chunk(
                b, noise=n).cpu().clone()
    print("[audit-child] preamble done", flush=True)

    plan = CompilePlan.from_dict(_plan_dict(EXT))
    assert not plan.validate()
    import torch._functorch.aot_autograd as aot_mod
    aot_mod.AOT_COUNTER = itertools.count(0)
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)

    rec = {}
    try:
        with torch.inference_mode():
            _s, rep, cleanup = execute_plan(policy, obs["A"][0],
                                            obs["A"][1], plan)
            bits, ma = {}, {}
            for nm in sorted(obs):
                b, n = obs[nm]
                o = policy.predict_action_chunk(b, noise=n).cpu()
                bits[nm] = t25c._bit_hash(o)
                ma[nm] = round(float((o - eager_ref[nm]).abs().max()), 6)
            cleanup()
        rec["obs_bit_hashes"] = bits
        rec["max_abs"] = ma
        fs = rep.get("autotune_pin", {}).get("final_stats", {})
        rec["pin_stats"] = {k: fs.get(k) for k in
                            ("lookups", "hits", "pw_lookups", "pw_hits",
                             "pw_freeze", "pw_reuse", "pw_recompile",
                             "pw_cache_bypass")}
    except Exception as e:
        import traceback; traceback.print_exc()
        rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
    gc.collect(); torch.cuda.empty_cache()

    # --- classify audit events -------------------------------------
    reads, writes = [], []
    for ev, p, mode in AUDIT_EVENTS:
        if mode.startswith("r"):
            reads.append(p)
        else:
            writes.append(p)
    # os.open carries no mode string; re-classify by known write suffixes
    rd_files = Counter(reads)
    wr_files = Counter(writes)
    def fam(p):
        rel = p[len(SH_DIR):].lstrip("/")
        parts = rel.split("/")
        if len(parts) >= 2 and len(parts[0]) == 2:
            return parts[0] + "/"  # 2-char code-cache dir
        return parts[0] if parts else "?"
    read_fams = Counter(fam(p) for p in rd_files.elements())
    write_fams = Counter(fam(p) for p in wr_files.elements())
    audit = {
        "n_events": len(AUDIT_EVENTS),
        "n_distinct_reads": len(rd_files),
        "top_reads": [{"path": p, "n": n}
                      for p, n in rd_files.most_common(40)],
        "read_families": dict(read_fams),
        "write_families": dict(write_fams),
        "n_distinct_writes": len(wr_files),
    }
    out = {"canary": rec, "audit": audit,
           "verdict": {"reproduces_shared": bits.get("A") == REF_SHARED_A
                       if bits else None}}
    Path(args.json_out).write_text(json.dumps(out, indent=1))
    print(f"[audit-child] A={bits.get('A') if bits else None} "
          f"shared={out['verdict']['reproduces_shared']} "
          f"reads={audit['n_distinct_reads']} fams={dict(read_fams)}",
          flush=True)
    print("AUDIT_READS_TOP:", json.dumps(audit["top_reads"][:15], indent=1),
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())