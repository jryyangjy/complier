#!/usr/bin/env python3
"""Offline compiler profiling on real LIBERO observations.

Run in separate Slurm GPU processes, using calibration tensors captured by
libero_rollout.py. No simulator GT, synthetic RGB, new training, or old pin
table. Candidate results are evidence for a later one-shot AI CompilePlan.
"""
import argparse
import copy
import json
import os
import statistics
import time
from pathlib import Path

import torch
from ai_compiler.compiler import execute_plan
from ai_compiler.plan import CompilePlan
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

def make_plan(name, root, explicit):
    if explicit:
        d = json.loads(Path(explicit).read_text())
        if d.get("autotune_pin"):
            raise ValueError("Only newly validated manipulation pin tables may be used; this harness is unpinned")
        p = CompilePlan.from_dict(d)
    else:
        d = json.loads((root / "configs/final_plans/B1.json").read_text())
        d.pop("autotune_pin", None)
        d.pop("robust", None)
        d["source"] = "rules"
        d["fp32_precision"] = "highest"
        d["attention_qk_dtype"] = "fp32"
        d["prefill"]["mode"] = "reduce-overhead"
        d["prefill"]["vision"] = "cg_consolidated"
        d["denoise"]["mode"] = "reduce-overhead"
        if name == "graph":
            d["prefill"].update(compile=False, vision="off", scope="eager")
            d["vision_batch_cameras"] = False
        elif name == "max_autotune":
            d["prefill"].update(mode="max-autotune", vision="cg_consolidated_ma")
            d["denoise"]["mode"] = "max-autotune"
        elif name != "specialized":
            raise ValueError(name)
        p = CompilePlan.from_dict(d)
    errors = p.validate()
    if errors:
        raise ValueError(errors)
    return p

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--policy", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--arm", choices=["eager","graph","specialized","max_autotune","ai"], required=True)
    ap.add_argument("--plan")
    args = ap.parse_args()
    if args.arm == "ai" and not args.plan:
        ap.error("AI arm requires an explicit one-shot CompilePlan")
    assert torch.cuda.is_available() and "5090" in torch.cuda.get_device_name(0)
    root = Path(os.environ["FLOWSPEC_HOME"])
    # At most four actual action-chunk observations per task.
    files = []
    for task in sorted(args.run.glob("task_[012]")):
        files += sorted((task / "eager/calibration").glob("chunk_*.pt"))[:4]
    if len(files) < 6:
        raise RuntimeError(f"Need >=6 real observations; found {len(files)}")
    if len({f.parent.parent.parent.name for f in files}) < 2:
        raise RuntimeError("Need observations from at least two actual manipulation tasks")
    data = [torch.load(f, map_location="cpu", weights_only=False) for f in files]
    samples = [(d["batch"], d["noise"]) for d in data]
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    policy = SmolVLAPolicy.from_pretrained(args.policy).to("cuda").eval()
    policy.config.device = "cuda"
    def batch_for(i):
        b,n = samples[i]
        return ({k:(v.to("cuda").clone() if torch.is_tensor(v) else copy.deepcopy(v))
                 for k,v in b.items()}, n.to("cuda").clone())
    def predict(i):
        b,n = batch_for(i)
        policy.reset()
        if args.arm != "eager":
            torch.compiler.cudagraph_mark_step_begin()
        return policy.predict_action_chunk(b, noise=n)
    result = {"arm":args.arm,"hardware":torch.cuda.get_device_name(0),
              "capability":list(torch.cuda.get_device_capability(0)),
              "observations":[{"file":str(f.relative_to(args.run)), "task_id":d["task_id"],
                               "chunk_index":d["chunk_index"],
                               "shapes":{k:list(v.shape) for k,v in d["batch"].items() if torch.is_tensor(v)}}
                              for f,d in zip(files,data)],
              "protocol":"real RGB/language/proprioception tensors; same noise; one process per arm",
              "threshold":0.03}
    cleanup = None
    try:
        with torch.inference_mode():
            if args.arm != "eager":
                p = make_plan(args.arm,root,args.plan)
                result["plan"] = p.to_dict()
                b,n = batch_for(0)
                t0 = time.perf_counter()
                _,report,cleanup = execute_plan(policy,b,n,p)
                result["install_s"] = time.perf_counter()-t0
                result["passes"] = report.get("passes",[])
                result["regions"] = report.get("regions",{})
            # Warm up on each actual input shape before timed measurements.
            for i in range(len(samples)):
                predict(i)
            torch.cuda.synchronize()
            refs = []
            for i in range(len(samples)):
                refs.append(predict(i).detach().cpu().clone())
            if args.arm == "eager":
                torch.save(refs,out/"eager_reference.pt")
                result["finite"] = all(bool(torch.isfinite(x).all()) for x in refs)
                result["gate_pass"] = result["finite"]
            else:
                baseline = torch.load(out/"eager_reference.pt",map_location="cpu",weights_only=True)
                if len(baseline)!=len(refs):
                    raise RuntimeError("Mismatched reference samples")
                errors = [float((a.float()-b.float()).abs().max()) if a.shape==b.shape else float("inf")
                          for a,b in zip(refs,baseline)]
                result["finite"] = all(bool(torch.isfinite(x).all()) for x in refs)
                result["obs_max_abs"] = errors
                result["gate_pass"] = result["finite"] and max(errors)<=0.03
            timings = []
            for j in range(60):
                i=j%len(samples)
                b,n=batch_for(i)
                policy.reset()
                if args.arm!="eager":
                    torch.compiler.cudagraph_mark_step_begin()
                start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                start.record()
                policy.predict_action_chunk(b,noise=n)
                end.record()
                torch.cuda.synchronize()
                timings.append(start.elapsed_time(end))
            result["p50_ms"]=statistics.median(timings)
            result["p95_ms"]=sorted(timings)[56]
            result["latency_ms"]=timings
    except Exception as exc:
        result["error"]=repr(exc)
        raise
    finally:
        if cleanup is not None:
            cleanup()
        (out/(args.arm+".json")).write_text(json.dumps(result,indent=2,default=str))
        print(json.dumps({k:v for k,v in result.items() if k!="latency_ms"},indent=2,default=str))

if __name__ == "__main__":
    main()
