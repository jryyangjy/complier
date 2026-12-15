"""Aggregate strict paired LIBERO rollout evidence without dropping failures.

Example:
  python benchmarks/summarize_matched_rollouts.py /path/to/fp32_ten --mode ten
Reports all 20 expected task/seed cases per arm, first-observation checks,
latency only on completed cases, and pairwise comparison on common cases.
"""
import argparse
import json
import math
import statistics
from pathlib import Path

ARMS = {
    "one": ("eager_one_step", "fast_one_step_licm", "fast_one_step_raw"),
    "ten": ("eager", "fast_native", "fast_exact", "fast_camera_native", "fast_camera"),
    "dp": ("eager_dp_cache", "fast_dp_cache_native", "fast_dp_cache_arch"),
    "transfer": ("eager", "fast_native", "fast_arch_plan", "eager_one_step", "fast_one_step_arch_plan"),
    "request_spatial": ("fast_arch_plan", "fast_request_region", "fast_request_exact"),
    "request_transfer": ("fast_arch_plan", "fast_request_region"),
}
ARCH_ARMS = {"one":"fast_one_step_arch_plan", "ten":"fast_arch_plan"}
PAIRS = tuple((s, t) for s in (44, 45) for t in range(10))
def median(xs):
    return statistics.median(xs) if xs else None

def collect(root, mode, architecture_root=None):
    rows = {}
    arms = list(ARMS[mode])
    if architecture_root is not None:
        if mode not in ARCH_ARMS: raise ValueError("architecture_root only applies to one/ten")
        arms.append(ARCH_ARMS[mode])
    expected = tuple((46,t) for t in range(10)) if mode in ("transfer","request_transfer") else PAIRS
    for arm in arms:
        source = architecture_root if architecture_root is not None and arm == ARCH_ARMS.get(mode) else root
        for seed, task in expected:
            base = source / f"seed_{seed}" / f"task_{task}" / arm
            path = base / "flowspec_demo_metrics.json"
            row = {"seed": seed, "task": task, "arm": arm, "status": "missing"}
            if path.exists():
                try:
                    d = json.loads(path.read_text())
                except (ValueError, OSError):
                    row["status"] = "unreadable"
                else:
                    ref = d.get("reference_math", {})
                    comp = d.get("compiled_math", ref if arm.startswith("eager") else {})
                    precision = all(flags.get(key) is False
                                    for flags in (ref, comp)
                                    for key in ("matmul_tf32", "cudnn_tf32"))
                    steps = 1 if mode=="one" or "one_step" in arm else 10
                    evaluations = 6 if mode=="dp" else steps
                    budget = d.get("expert_evaluations") == evaluations and d.get("euler_steps") == steps
                    if mode=="dp":
                        budget = budget and d.get("solver_schedule")=={"3":"hold","4":"hold","5":"hold","7":"hold"}
                    if not precision or not budget:
                        row["status"] = "protocol_mismatch"
                    else:
                        check = d.get("same_schedule_compiler_check" if mode=="dp" else
                                      "same_step_compiler_check" if steps==1 else "first_observation_check", {})
                        err = check.get("max_abs")
                        if isinstance(err,(int,float)) and not math.isfinite(err): err=None
                        horizon = d.get("executed_horizon_check") or {}
                        herror = horizon.get("max_abs")
                        hgate = (isinstance(herror,(int,float)) and math.isfinite(herror) and herror<=.03 and horizon.get("pass") is True) if horizon else None
                        if isinstance(herror,(int,float)) and not math.isfinite(herror): herror=None
                        gate = None if arm.startswith("eager") else (
                            isinstance(err,(int,float)) and math.isfinite(err) and
                            err <= .03 and check.get("pass") is True)
                        done = d.get("evaluation_completed") is True
                        latency = d.get("p50_ms")
                        good_latency = isinstance(latency,(int,float)) and math.isfinite(latency) and latency > 0
                        # Upstream evaluator metrics are nested; inspect only actual success keys,
                        # never treat compiler gate as task success.
                        def successes(x):
                            if isinstance(x,dict):
                                for k,v in x.items():
                                    if k=="success" and isinstance(v,bool):
                                        yield v
                                    else:
                                        yield from successes(v)
                            elif isinstance(x,list):
                                for v in x:
                                    yield from successes(v)
                        ss=list(successes(d))
                        row.update(status="completed" if done and good_latency and len(ss)==1
                                   else "failed" if d.get("error") else "incomplete",
                                   success=ss[0] if len(ss)==1 else None,
                                   latency_ms=latency if good_latency else None,
                                   gate=gate, error=err, failure=d.get("error"),
                                   approximation_error=(d.get("first_observation_check") or {}).get("max_abs") if mode=="dp" or steps==1 else None,
                                   horizon_error=herror, horizon_gate=hgate, horizon_steps=horizon.get("n_action_steps"),
                                   n_chunks=d.get("n_chunks"), peak_alloc_bytes=d.get("peak_alloc_bytes"))
            rows[(arm,seed,task)]=row
    summary={}
    for arm in arms:
        all_rows=[rows[arm,s,t] for s,t in expected]
        complete=[r for r in all_rows if r["status"]=="completed"]
        summary[arm]={"expected":len(expected),"completed":len(complete),
                      "successes":sum(r["success"] is True for r in complete),
                      "success_rate_completed":sum(r["success"] is True for r in complete)/len(complete) if complete else None,
                      "gate_pass":sum(r.get("gate") is True for r in all_rows),
                      "gate_fail":sum(r.get("gate") is False for r in all_rows),
                      "max_compiler_error":max((r["error"] for r in all_rows if r.get("gate") is not None and isinstance(r.get("error"),(int,float)) and math.isfinite(r["error"])),default=None),
                      "bit_exact":sum(r.get("gate") is True and r.get("error")==0 for r in all_rows),
                      "executed_horizon_pass":sum(r.get("horizon_gate") is True for r in all_rows),
                      "executed_horizon_fail":sum(r.get("horizon_gate") is False for r in all_rows),
                      "executed_horizon_max_error":max((r["horizon_error"] for r in all_rows if r.get("horizon_error") is not None),default=None),
                      "median_episode_p50_ms":median([r["latency_ms"] for r in complete]),
                      "status_counts":{k:sum(r["status"]==k for r in all_rows)
                                       for k in sorted({r["status"] for r in all_rows})}}
    pairs={}
    for arm in arms:
        base = "fast_arch_plan" if mode.startswith("request_") else "eager_dp_cache" if mode=="dp" else "eager_one_step" if mode=="one" or "one_step" in arm else "fast_native"
        if arm==base:continue
        matched=[(rows[base,s,t],rows[arm,s,t]) for s,t in expected
                 if rows[base,s,t]["status"]==rows[arm,s,t]["status"]=="completed"]
        pairs[arm]={"baseline":base,"paired_completed":len(matched),
                    "paired_success_baseline":sum(a["success"] is True for a,b in matched),
                    "paired_success_candidate":sum(b["success"] is True for a,b in matched),
                    "paired_success_agreement":sum(a["success"]==b["success"] for a,b in matched),
                    "median_paired_latency_reduction":median([1-b["latency_ms"]/a["latency_ms"] for a,b in matched]),
                    "paired_cases":[[a["seed"],a["task"]] for a,b in matched]}
    return {"mode":mode,"root":str(root),"summary":summary,"paired":pairs,
            "rows":list(rows.values())}

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("root",type=Path)
    ap.add_argument("--mode",choices=ARMS,required=True)
    ap.add_argument("--output",type=Path)
    ap.add_argument("--architecture-root",type=Path)
    a=ap.parse_args()
    result=collect(a.root,a.mode,a.architecture_root)
    if a.output:
        a.output.write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps({k:v for k,v in result.items() if k!="rows"},indent=2,allow_nan=False))
