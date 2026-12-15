"""Diagnose numerical outliers on frozen real inputs.

Compare repeat eager, exact raw capture, native region compilation and
architecture IR with fresh independent input tensors and policy queues.
Trace each Euler step; distinguish drift in the incoming state from
local velocity error on an identical state using the eager trace.
"""
import argparse,copy,json,statistics,gc,time
from pathlib import Path
import torch
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from ai_compiler.plan import CompilePlan
from ai_compiler.ai_strategy import parse_plan
from ai_compiler.compiler import execute_plan

def main():
    ap=argparse.ArgumentParser()
    for arg in ("replay","plan","proposals","policy","output"):
        ap.add_argument("--"+arg,type=Path,required=True)
    ap.add_argument("--sample",type=Path,action="append",default=[])
    ap.add_argument("--arm",choices=("native","full","exact"))
    a=ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    assert torch.cuda.is_available() and "5090" in torch.cuda.get_device_name(0)
    policy=SmolVLAPolicy.from_pretrained(a.policy).to("cuda").eval()
    policy.config.device="cuda"
    assert policy.config.num_steps==10
    model=policy.model
    files=a.sample or sorted(a.replay.glob("chunk_*.pt"))
    assert len(files)>=2
    samples=[torch.load(f,map_location="cpu",weights_only=False) for f in files]
    base=CompilePlan.from_dict(json.loads(a.plan.read_text()))
    proposal=json.loads(a.proposals.read_text())["fast_arch_plan"]
    configs={
        "native":{"graph_passes":[],"architecture":{"prefix_graph":True}},
        "full":proposal,
        "exact":{"graph_passes":[],"denoise":{"compile":False,"cudagraph":False,"cudagraph_scope":"per-unit"},"architecture":{"prefix_graph":True,"camera_body":True,"exact_action":True}},
    }
    if a.arm: configs={a.arm:configs[a.arm]}
    import torch._inductor.config as cfg
    result={"files":[str(f) for f in files],"arms":{},"device":torch.cuda.get_device_name(0),"emulate_precision_casts":cfg.emulate_precision_casts}
    def save():
        a.output.write_text(json.dumps(result,indent=2,allow_nan=False))
    def inputs(i):
        d=samples[i]
        return ({k:v.to("cuda").clone() if torch.is_tensor(v) else copy.deepcopy(v) for k,v in d["batch"].items()},d["noise"].to("cuda").clone())
    def err(x,y):
        assert x.shape==y.shape and torch.isfinite(x).all() and torch.isfinite(y).all()
        return float((x.float()-y.float()).abs().max())
    def run(i,force=None):
        b,n=inputs(i)
        initial=n.clone()
        policy.reset()
        orig=model.denoise_step
        trace=[]
        def traced(prefix_pad_masks,past_key_values,x_t,timestep):
            j=len(trace)
            actual=x_t.detach().clone()
            query=actual if force is None else force[j][0].to(actual.device)
            y=orig(prefix_pad_masks,past_key_values,query,timestep)
            trace.append((actual.cpu(),y.detach().cpu().clone()))
            return y
        model.denoise_step=traced
        try:
            out=policy.predict_action_chunk(b,noise=n).detach().cpu().clone()
        finally:
            model.denoise_step=orig
        assert len(trace)==10
        return out,trace,err(n,initial)
    with torch.inference_mode():
        refs=[run(i) for i in range(len(samples))]
        result["eager_repeat"]=[]
        for i,(ref,tr,mut) in enumerate(refs):
            out,tt,mm=run(i)
            result["eager_repeat"].append({"sample":i,"error":err(out,ref),"noise_mutation":max(mut,mm),"step_error":[err(x[1],y[1]) for x,y in zip(tt,tr)]})
        save()
        for name,raw in configs.items():
            cleanup=None
            rows=[]
            result["arms"][name]=rows
            try:
                b,n=inputs(0)
                plan=parse_plan(raw,"ai-full",base)
                _,report,cleanup=execute_plan(policy,b,n,plan)
                for i,(ref,tr,_) in enumerate(refs):
                    out,tt,mm=run(i)
                    _,forced,_=run(i,force=tr)
                    delta=(out.float()-ref.float()).abs()
                    idx=int(delta.argmax()); t,dim=divmod(idx,delta.shape[-1])
                    horizon=int(policy.config.n_action_steps)
                    row={"sample":i,"final_error":err(out,ref),"horizon_error":float(delta[:,:horizon].max()),"max_at":{"token":t,"dim":dim,"eager":float(ref[0,t,dim]),"compiled":float(out[0,t,dim])},"noise_mutation":mm,
                         "state_error":[err(x[0],y[0]) for x,y in zip(tt,tr)],
                         "velocity_error":[err(x[1],y[1]) for x,y in zip(tt,tr)],
                         "same_state_velocity_error":[err(x[1],y[1]) for x,y in zip(forced,tr)],
                         "target_token_state_error":[err(x[0][:,t],y[0][:,t]) for x,y in zip(tt,tr)],
                         "target_dim_velocity_error":[float((x[1][0,t,dim].float()-y[1][0,t,dim].float()).abs()) for x,y in zip(tt,tr)],
                         "target_dim_same_state_velocity_error":[float((x[1][0,t,dim].float()-y[1][0,t,dim].float()).abs()) for x,y in zip(forced,tr)]}
                    rows.append(row);save();print(name,row,flush=True)
            finally:
                if cleanup:cleanup()
                gc.collect();torch.cuda.empty_cache()
        result["status"]="COMPLETED";save()
if __name__=="__main__": main()
