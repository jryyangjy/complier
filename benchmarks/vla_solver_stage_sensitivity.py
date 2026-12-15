#!/usr/bin/env python3
"""Solver-stage FP8 sensitivity on real SmolVLA action chunks.

This is a numerical calibration experiment, not a claim of end-to-end
compiler speed. No steps or layers are skipped. The action expert uses the
same weights with hardware FP8 matmul on selected solver stages. Schedule
selection uses only tasks 0 and 1; task 2 is evaluated after freezing it.
"""
import argparse
import copy
import json
import math
import statistics
import time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

MAX_FP8=448.0

def quantize(x):
    xf=x.float()
    scale=xf.abs().amax().clamp_min(1e-8).reshape(1)/MAX_FP8
    q=(xf/scale).clamp(-MAX_FP8,MAX_FP8).to(torch.float8_e4m3fn)
    return q,scale

def fp8_linear(x,qw,sw,bias):
    shape=x.shape
    flat=x.reshape(-1,shape[-1])
    rows=flat.shape[0]
    pad=(-rows)%16
    if pad:
        flat=F.pad(flat,(0,0,0,pad))
    qx,sx=quantize(flat)
    # The transposed contiguous weight is column-major, as required by scaled_mm.
    y=torch._scaled_mm(qx,qw.t(),scale_a=sx,scale_b=sw,
                       out_dtype=torch.bfloat16,use_fast_accum=False)
    if isinstance(y,tuple):
        y=y[0]
    y=y[:rows].to(x.dtype)
    if bias is not None:
        y=y+bias.to(y.dtype)
    return y.reshape(*shape[:-1],qw.shape[0])

def install(model):
    state={"schedule":frozenset(),"step":0,"active":False,"calls":0}
    mods=[]
    for name,m in model.vlm_with_expert.lm_expert.named_modules():
        if not isinstance(m,nn.Linear) or m.in_features%16 or m.out_features%16:
            continue
        old=m.forward
        qw,sw=quantize(m.weight.detach())
        bias=None if m.bias is None else m.bias.detach()
        def forward(x,old=old,qw=qw,sw=sw,bias=bias):
            if not state["active"]:
                return old(x)
            state["calls"]+=1
            return fp8_linear(x,qw,sw,bias)
        m.forward=forward
        mods.append((name,m,old))
    assert mods
    raw=model.denoise_step
    def step(prefix_pad_masks,past_key_values,x_t,timestep):
        index=state["step"]
        state["step"]+=1
        state["active"]=index in state["schedule"]
        try:
            return raw(prefix_pad_masks,past_key_values,x_t,timestep)
        finally:
            state["active"]=False
    model.denoise_step=step
    def cleanup():
        model.denoise_step=raw
        for _,m,old in mods:
            m.forward=old
    return state,[name for name,_,_ in mods],cleanup

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--policy",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    assert torch.cuda.is_available() and "5090" in torch.cuda.get_device_name()
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    model=SmolVLAPolicy.from_pretrained(args.policy).to("cuda").eval()
    model.config.device="cuda"
    assert model.config.num_steps==10
    files=[f for task in sorted(args.run.glob("task_[012]"))
           for f in sorted((task/"eager/calibration").glob("chunk_*.pt"))[:4]]
    data=[torch.load(f,map_location="cpu",weights_only=False) for f in files]
    train=[i for i,d in enumerate(data) if d["task_id"] in (0,1)]
    test=[i for i,d in enumerate(data) if d["task_id"]==2]
    assert len(train)==8 and len(test)==4
    result={"hardware":torch.cuda.get_device_name(),"torch":torch.__version__,
            "calibration_files":[str(files[i].relative_to(args.run)) for i in train],
            "test_files":[str(files[i].relative_to(args.run)) for i in test],
            "threshold":0.03,"selection_threshold":0.024,"measurements":[]}
    cleanup=None
    args.output.parent.mkdir(parents=True,exist_ok=True)
    def save():
        args.output.write_text(json.dumps(result,indent=2))
    try:
        with torch.inference_mode():
            state,mods,cleanup=install(model.model)
            result["fp8_linear_modules"]=mods
            def predict(i,schedule):
                d=data[i]
                batch={k:v.to("cuda").clone() if torch.is_tensor(v) else copy.deepcopy(v)
                       for k,v in d["batch"].items()}
                noise=d["noise"].to("cuda").clone()
                model.reset()
                state.update(schedule=frozenset(schedule),step=0,active=False,calls=0)
                torch.cuda.synchronize()
                start=time.perf_counter()
                output=model.predict_action_chunk(batch,noise=noise)
                torch.cuda.synchronize()
                wall=(time.perf_counter()-start)*1000
                assert state["step"]==10
                if schedule:
                    assert state["calls"]>0
                return output.cpu().clone(),wall,state["calls"]
            refs={}
            for i in train:
                refs[i]=predict(i,[])[0]
            def measure(label,schedule,indices,split):
                errors=[];times=[];calls=[]
                # Warm a representative request, including FP8 hardware path.
                predict(indices[0],schedule)
                for i in indices:
                    out,wall,n=predict(i,schedule)
                    assert out.shape==refs[i].shape and bool(torch.isfinite(out).all())
                    errors.append(float((out.float()-refs[i].float()).abs().max()))
                    times.append(wall);calls.append(n)
                rec={"label":label,"split":split,"schedule":sorted(schedule),
                     "max_abs":max(errors),"obs_max_abs":errors,
                     "gate_pass":max(errors)<=0.03,"eager_wall_p50_ms":statistics.median(times),
                     "fp8_calls":calls}
                result["measurements"].append(rec)
                save(); print(json.dumps(rec),flush=True)
                return rec
            measure("precise",[],train,"calibration")
            singles=[measure("single_"+str(i),[i],train,"calibration") for i in range(10)]
            measure("uniform_fp8",list(range(10)),train,"calibration")
            # Error-sensitive schedule is frozen using actual combined errors, not
            # a sum-of-single-errors assumption. No task-2 output used in selection.
            chosen=[]
            for rec in sorted(singles,key=lambda x:x["max_abs"]):
                candidate=sorted(chosen+rec["schedule"])
                trial=measure("greedy_"+str(len(result["measurements"])),candidate,train,"calibration")
                if trial["max_abs"]<=result["selection_threshold"]:
                    chosen=candidate
            result["frozen_schedule"]=chosen
            save()
            for i in test:
                refs[i]=predict(i,[])[0]
            n=len(chosen)
            schedules=[("precise",[]),("uniform_fp8",list(range(10))),
                       ("early",list(range(n))),("late",list(range(10-n,10))),
                       ("solver_selected",chosen)]
            for label,schedule in schedules:
                measure(label,schedule,test,"test")
            result["status"]="COMPLETED"
    except Exception as exc:
        result["status"]="ERROR"
        result["error"]=repr(exc)
        raise
    finally:
        if cleanup: cleanup()
        save()

if __name__=="__main__":
    main()
