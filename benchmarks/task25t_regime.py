"""Task 25t — cross-run numerics REGIME probe (why did base drift?).

Discovery chain: 25m/29550/29548 base B=2 numerics are bit-identical
across runs (envelope A=0.027004 ..., golden REF hashes reproduce).
29557/29579 form a SECOND stable regime (base envelope A=0.035972,
B=0.044868 — base itself above the 0.03 obs-A gate cap; every pinned
arm elevated too; 25n's 0.0266 all-forced readout does not replicate).
The flip happened between 05:21 and 05:32 (29550 -> 29557), a window
with no code change to any model/compile path.

This probe isolates WHERE the two regimes can differ, in ONE job:
  child x2  two fresh subprocesses, each: sha256 of the checkpoint
            files + HF-cached VLM files, param checksums after
            load_policy, build_batch input hashes, EAGER output bit
            hashes (6 obs), device uuid/name/driver, lib versions,
            allow_tf32/precision. Parent compares child1 vs child2.
  canary    pin-replay the committed B=2 golden table
            (results/autotune_pin_denoise_t25pB2H1.json) and compare
            the 6 obs bit hashes against the committed 29542 REF
            hashes — a cross-regime canary: PASS means the current
            process reproduces the accepted regime's golden numerics;
            FAIL means even eager/compiled outputs have drifted from
            the committed golden values.

Readout:
  child1 != child2            => intra-node instability (bad)
  child1 == child2, canary OK => no drift; 29557 anomaly unexplained
  child1 == child2, canary FAIL + params equal => COMPUTE-side drift
      (kernel/library state, e.g. cache or driver-level)
  child1 == child2, canary FAIL + params differ => WEIGHTS-side drift
      (checkpoint/HF cache changed on disk)

Results -> results/task25t_regime_{tag}.json. Env:
TORCHINDUCTOR_FX_GRAPH_CACHE=0.
"""
from __future__ import annotations

import argparse, gc, hashlib, itertools, json, os, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OBS_NAMES = ("A", "B", "C", "D", "E", "F")
BATCH = 2
GOLDEN = ROOT / "results" / "autotune_pin_denoise_t25pB2H1.json"
# committed 29542 H1 pin hashes (results/task25p_hybrid_t25p.json)
REF_B2H1 = {"A": "4e39c86cbd815505", "B": "b99dbaed2f303580",
            "C": "9d5fc5c972687cd6", "D": "720c51f953c54514",
            "E": "3a86ed8a95878ed9", "F": "6ca46f4a3a8e0253"}
CKPT_DIR = Path(os.environ.get(
    "FLOWSPEC_CHECKPOINTS",
    "/cluster/data/users/yjy/FlowSpec/checkpoints")) / "smolvla_base"
HF_CACHE = Path(os.environ.get("HF_HOME",
                               str(Path.home() / ".cache" / "huggingface")))


def _sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def _file_hashes(root: Path, limit: int = 40) -> dict:
    out = {}
    if not root.exists():
        return {"missing": str(root)}
    files = sorted(f for f in root.rglob("*") if f.is_file())
    for f in files[:limit]:
        try:
            out[str(f.relative_to(root))] = _sha_file(f)
        except OSError:
            out[str(f.relative_to(root))] = "ERR"
    out["__n_files__"] = len(files)
    return out


def child():
    """Fresh process: fingerprint everything that can move numerics."""
    import torch
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    info = {"pid": os.getpid(),
            "env": {"torch": torch.__version__,
                    "triton": __import__("triton").__version__,
                    "allow_tf32": bool(
                        torch.backends.cuda.matmul.allow_tf32),
                    "precision": torch.get_float32_matmul_precision(),
                    "cudnn_version": torch.backends.cudnn.version()},
            "device": {}}
    try:
        import subprocess as sp
        info["device"]["nvidia_smi_L"] = sp.run(
            ["nvidia-smi", "-L"], capture_output=True,
            text=True).stdout.strip().splitlines()
        info["device"]["uuid"] = str(torch.cuda.get_device_properties(0))
        info["device"]["cuda_visible"] = os.environ.get(
            "CUDA_VISIBLE_DEVICES", "")
    except Exception as e:
        info["device"]["error"] = str(e)[:200]

    from p2_multilevel import load_policy
    from run_smolvla import build_batch
    import task25c_pin_probe as t25c
    t25c.torch = torch

    info["ckpt_files"] = _file_hashes(CKPT_DIR)
    info["hf_vlm_files"] = _file_hashes(
        HF_CACHE / "hub" / "models--HuggingFaceTB--SmolVLM2-500M-Video-Instruct")
    policy = load_policy()

    # param checksum: order-stable digest over the full state dict
    h = hashlib.sha256()
    n_params = 0
    for name, t in sorted(policy.state_dict().items()):
        h.update(name.encode())
        h.update(t.detach().cpu().contiguous().view(
            torch.uint8).numpy().tobytes())
        n_params += t.numel()
    info["param_checksum"] = h.hexdigest()[:16]
    info["n_params"] = n_params

    obs = {}
    for nm in OBS_NAMES:
        g = torch.Generator().manual_seed(t25c.OBS_SEEDS[nm])
        obs[nm] = build_batch(policy, "cuda", g, B=BATCH)
    ih = hashlib.sha256()
    for nm in sorted(obs):
        b, n = obs[nm]
        for t in (list(b.values()) if isinstance(b, dict) else [b]) + [n]:
            ih.update(t.detach().cpu().contiguous().view(
                torch.uint8).numpy().tobytes())
    info["input_checksum"] = ih.hexdigest()[:16]

    info["eager_hashes"] = {}
    with torch.inference_mode():
        for nm in sorted(obs):
            b, n = obs[nm]
            o = policy.predict_action_chunk(b, noise=n).cpu()
            info["eager_hashes"][nm] = t25c._bit_hash(o)
    print("CHILD_JSON:" + json.dumps(info), flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="t25t")
    ap.add_argument("--child", action="store_true")
    args = ap.parse_args()
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "benchmarks"))
    if args.child:
        return child()

    import torch
    assert torch.cuda.is_available(), "GPU node required"
    assert os.environ.get("TORCHINDUCTOR_FX_GRAPH_CACHE") == "0"
    print(f"hostname: {os.uname().nodename}", flush=True)

    out = {"protocol": {"phase": "task25t_regime", "batch": BATCH,
                        "ref_b2h1": REF_B2H1}}
    res_path = ROOT / "results" / f"task25t_regime_{args.tag}.json"

    def persist():
        res_path.write_text(json.dumps(out, indent=1))

    # ---- two fresh child processes -------------------------------------
    kids = []
    for i in (1, 2):
        p = subprocess.run([sys.executable, __file__, "--child"],
                           capture_output=True, text=True)
        line = [l for l in p.stdout.splitlines()
                if l.startswith("CHILD_JSON:")]
        rec = {"i": i, "rc": p.returncode}
        if line:
            rec["info"] = json.loads(line[0][len("CHILD_JSON:"):])
        else:
            rec["stderr_tail"] = p.stderr[-2000:]
        kids.append(rec)
        out["children"] = kids
        persist()
        print(f"[child{i}] rc={p.returncode}", flush=True)

    c1 = (kids[0].get("info") or {})
    c2 = (kids[1].get("info") or {})
    cmp = {}
    for k in ("param_checksum", "input_checksum", "eager_hashes",
              "ckpt_files", "env", "device"):
        cmp[k] = c1.get(k) == c2.get(k)
    out["child_compare"] = cmp
    out["child_compare"]["ALL"] = all(cmp.values())
    persist()
    print("[child_compare]", json.dumps(cmp), flush=True)

    # ---- cross-regime canary: golden-table pin replay -------------------
    from ai_compiler.autotune_pin import AutotunePin
    from ai_compiler.compiler import execute_plan
    from ai_compiler.plan import CompilePlan
    from p2_multilevel import load_policy
    from run_smolvla import build_batch
    import task25c_pin_probe as t25c
    t25c.torch = torch

    policy = load_policy()
    obs = {}
    for nm in OBS_NAMES:
        g = torch.Generator().manual_seed(t25c.OBS_SEEDS[nm])
        obs[nm] = build_batch(policy, "cuda", g, B=BATCH)
    plan_d = {"graph_passes": ["per_request_licm", "fuse_shared_input_linears"],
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
              "autotune_pin": str(GOLDEN.relative_to(ROOT))}
    plan = CompilePlan.from_dict(plan_d)
    assert not plan.validate()

    import torch._functorch.aot_autograd as aot_mod
    aot_mod.AOT_COUNTER = itertools.count(0)
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    rec = {}
    try:
        with torch.inference_mode():
            _s, _rep, cleanup = execute_plan(policy, obs["A"][0],
                                             obs["A"][1], plan)
            bits = {}
            for nm in sorted(obs):
                b, n = obs[nm]
                o = policy.predict_action_chunk(b, noise=n).cpu()
                bits[nm] = t25c._bit_hash(o)
            cleanup()
        rec["obs_bit_hashes"] = bits
        rec["canary_match_29542"] = bits == REF_B2H1
        rec["per_obs"] = {nm: (bits.get(nm), REF_B2H1[nm],
                               bits.get(nm) == REF_B2H1[nm])
                          for nm in OBS_NAMES}
    except Exception as e:
        import traceback; traceback.print_exc()
        rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
    finally:
        gc.collect(); torch.cuda.empty_cache()
    out["canary"] = rec
    out["verdict"] = {
        "children_stable": bool(out["child_compare"]["ALL"]),
        "canary_ok": bool(rec.get("canary_match_29542")),
    }
    persist()
    print(f"[canary] match_29542={rec.get('canary_match_29542')} "
          f"err={rec.get('error')}", flush=True)
    print("VERDICT:", json.dumps(out["verdict"]), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())