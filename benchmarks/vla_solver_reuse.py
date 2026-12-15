#!/usr/bin/env python3
"""Calibrated expert reuse on SmolVLA, matched DP-Cache-inspired controls.

Select on tasks 0/1 ONLY; evaluate frozen schedules on task 2. Same original
Euler grid, noise, checkpoint and observation. Compare fixed-window hold,
phase-specific hold, and phase-specific linear reconstruction at equal
expert-evaluation budgets. Also measure exact solver and ordinary fewer-step
Euler separately in future; no claim of official DP-Cache code reproduction.
"""
import argparse
import copy
import itertools
import json
import os
import statistics
import time
from pathlib import Path
import torch
from ai_compiler.compiler import execute_plan
from ai_compiler.plan import CompilePlan
from ai_compiler.solver_reuse import SolverReuse, fixed_window, legal_schedule
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--run",type=Path,required=True)
    ap.add_argument("--policy",type=Path,required=True)
    ap.add_argument("--plan",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--frozen",type=Path,required=True)
    ap.add_argument("--backend",choices=["graph","grouped","eager","exact_prefix_controls"],required=True)
    args=ap.parse_args()
    assert torch.cuda.is_available() and "5090" in torch.cuda.get_device_name(0)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    policy=SmolVLAPolicy.from_pretrained(args.policy).to("cuda").eval()
    policy.config.device="cuda"
    steps=policy.config.num_steps
    assert steps==10
    files=[f for t in sorted(args.run.glob("task_[012]"))
           for f in sorted((t/"eager/calibration").glob("chunk_*.pt"))[:4]]
    data=[torch.load(f,map_location="cpu",weights_only=False) for f in files]
    cal=[i for i,d in enumerate(data) if d["task_id"] in (0,1)]
    test=[i for i,d in enumerate(data) if d["task_id"]==2]
    assert len(cal)==8 and len(test)==4
    result={"backend":args.backend,"hardware":torch.cuda.get_device_name(0),
            "threshold":.03,"selection_threshold":.024,
            "calibration":[str(files[i].relative_to(args.run)) for i in cal],
            "test":[str(files[i].relative_to(args.run)) for i in test],
            "measurements":[]}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    def save():
        args.output.write_text(json.dumps(result,indent=2))
    cleanup=None; reuse=None; prefix_cleanup=None
    def inputs(i):
        d=data[i]
        return ({k:v.to("cuda").clone() if torch.is_tensor(v) else copy.deepcopy(v)
                 for k,v in d["batch"].items()},d["noise"].to("cuda").clone())
    try:
        with torch.inference_mode():
            refs={}
            for i in cal+test:
                b,n=inputs(i); policy.reset()
                refs[i]=policy.predict_action_chunk(b,noise=n).cpu().clone()
            assert all(bool(torch.isfinite(x).all()) for x in refs.values())
            if args.backend!="eager":
                p=CompilePlan.from_dict(json.loads(args.plan.read_text()))
                assert not p.validate()
                assert p.denoise.cudagraph_scope=="per-unit" and p.mark_step_begin
                b,n=inputs(cal[0])
                _,report,cleanup=execute_plan(policy,b,n,p,grouped_preheader="compiled" if args.backend in ("grouped","exact_prefix_controls") else "off")
                result["plan"]=p.to_dict()
                result["passes"]=report.get("passes",[])
                if args.backend in ("grouped","exact_prefix_controls"):
                    result["grouped_preheader"]=report["grouped_preheader"]
                if args.backend=="exact_prefix_controls":
                    from ai_compiler.exact_prefix_graph import install_exact_prefix
                    stats,prefix_cleanup=install_exact_prefix(policy.model,"vlm")
                    result["exact_prefix_graph"]=stats
            reuse=SolverReuse(policy.model,steps); reuse.install()
            def predict(i,schedule,nsteps=steps):
                b,n=inputs(i); policy.reset(); reuse.steps=nsteps
                policy.config.num_steps=nsteps
                policy.model.config.num_steps=nsteps
                reuse.reset(schedule)
                torch.cuda.synchronize()
                start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                w=time.perf_counter();start.record()
                out=policy.predict_action_chunk(b,noise=n)
                end.record();torch.cuda.synchronize()
                wall=(time.perf_counter()-w)*1000
                reuse.finish()
                return out.cpu().clone(),start.elapsed_time(end),wall
            def measure(label,schedule,ids,split,repeats=1,record=True,nsteps=steps):
                assert legal_schedule(schedule,nsteps)
                predict(ids[0],schedule,nsteps)
                errors=[]; times=[]; walls=[]
                for _ in range(repeats):
                    for i in ids:
                        out,t,w=predict(i,schedule,nsteps)
                        err=float((out.float()-refs[i].float()).abs().max())
                        if not bool(torch.isfinite(out).all()):
                            err=1e9
                        errors.append(err); times.append(t); walls.append(w)
                rec={"label":label,"schedule":schedule,"split":split,
                     "expert_evals":nsteps-len(schedule),"euler_steps":nsteps,"max_abs":max(errors),
                     "gate_pass":max(errors)<=.03,"p50_ms":statistics.median(times),
                     "p95_ms":sorted(times)[int(.95*(len(times)-1))],
                     "wall_p50_ms":statistics.median(walls),"obs_max_abs":errors[:len(ids)]}
                if record:
                    result["measurements"].append(rec);save()
                    print(json.dumps(rec),flush=True)
                return rec
            if args.backend=="graph":
                exact=measure("exact",{},cal,"calibration")
                assert exact["gate_pass"], "base plan must pass before approximate optimization"
                # Search a fixed-window family for competitive baseline; all
                # selection happens on calibration, not test.
                fixed=[]
                for period in (2,3,4):
                    s=fixed_window(steps,period)
                    fixed.append(measure("fixed_period_"+str(period),s,cal,"calibration"))
                # Also allow each possible contiguous middle interval and phase
                # offset at periodic stride. Record the best fixed-hold candidate
                # per budget for same-number-of-expert-evaluations comparison.
                for lo in (1,2,3,4):
                    for hi in (6,7,8,9):
                        if lo>=hi: continue
                        s={i:"hold" for i in range(lo,hi) if (i-lo)%2==1}
                        if s and not any(r["schedule"]==s for r in fixed):
                            fixed.append(measure("fixed_window_"+str(lo)+"_"+str(hi),s,cal,"calibration"))
                chosen={}
                for budget in range(1,5):
                    candidates=[]
                    for i in range(1,steps-1):
                        if i in chosen: continue
                        for mode in ("hold","linear"):
                            s=dict(chosen);s[i]=mode
                            if legal_schedule(s,steps):
                                r=measure("candidate_"+str(budget)+"_"+str(i)+"_"+mode,s,cal,"calibration")
                                if r["max_abs"]<=.024:
                                    candidates.append(r)
                    if not candidates: break
                    winner=min(candidates,key=lambda r:(r["max_abs"],r["wall_p50_ms"]))
                    chosen=dict(winner["schedule"])
                # Record strongest fixed baseline by smallest error per budget,
                # as well as best feasible cache window independent of budget.
                matched=[r for r in fixed if len(r["schedule"])==len(chosen)]
                feasible=[r for r in fixed if r["gate_pass"]]
                schedules={"exact":{},"specialized":chosen,
                           "fixed_period_2":fixed[0]["schedule"],
                           "fixed_period_3":fixed[1]["schedule"]}
                if matched:
                    schedules["fixed_matched"]=min(matched,key=lambda r:r["max_abs"])["schedule"]
                if feasible:
                    schedules["fixed_best_feasible"]=min(feasible,key=lambda r:(-len(r["schedule"]),r["max_abs"]))["schedule"]
                args.frozen.write_text(json.dumps({"schedules":schedules,"selected_using":"task 0/1 only"},indent=2))
            else:
                schedules=json.loads(args.frozen.read_text())["schedules"]
                schedules={name:{int(i):m for i,m in s.items()} for name,s in schedules.items()}
            if args.backend=="exact_prefix_controls":
                exact=measure("exact_calibration",{},cal,"calibration")
                assert exact["gate_pass"]
                budget=len(schedules["specialized"])
                # Matched single-method controls: exhaustive hold-only and
                # linear-only schedules, with calibration-only selection.
                # Linear prediction is a TaylorSeer-inspired transfer, NOT
                # official TaylorSeer or MeanCache reproduction.
                for mode in ("hold","linear"):
                    candidates=[]
                    for indices in itertools.combinations(range(1,steps-1),budget):
                        ss={i:mode for i in indices}
                        if legal_schedule(ss,steps):
                            candidates.append(measure(mode+"_cal_"+str(indices),ss,cal,"calibration"))
                    winner=min(candidates,key=lambda r:r["max_abs"])
                    schedules[mode+"_best_matched"]=winner["schedule"]
                measure("fewer_euler_calibration",{},cal,"calibration",nsteps=steps-budget)
                measure("fewer_euler_matched",{},test,"test",repeats=10,nsteps=steps-budget)
            result["frozen_schedules"]=schedules
            # Evaluate all schedules after freezing; repeated per held-out input.
            for name,s in schedules.items():
                measure(name,s,test,"test",repeats=10)
            result["status"]="COMPLETED"
    except Exception as e:
        result["error"]=repr(e);result["status"]="ERROR";raise
    finally:
        policy.config.num_steps=steps
        policy.model.config.num_steps=steps
        if reuse is not None: reuse.uninstall()
        if prefix_cleanup is not None: prefix_cleanup()
        if cleanup is not None: cleanup()
        save()


if __name__=="__main__":
    main()
