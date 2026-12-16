"""Isolate numerical differences caused by SmolVLA causal action-prefix slicing."""
import argparse
import json
from pathlib import Path
import torch
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from ai_compiler.executed_horizon import install_executed_horizon


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--sample",type=Path,required=True)
    ap.add_argument("--policy",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--steps",type=int,default=10,help="controller-consumed horizon")
    ap.add_argument("--compute-horizons",default="10,12,16,20,32")
    args=ap.parse_args()
    assert torch.cuda.is_available() and "5090" in torch.cuda.get_device_name(0)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    item=torch.load(args.sample,map_location="cpu",weights_only=False)
    batch={k:v.cuda().clone() if torch.is_tensor(v) else v for k,v in item["batch"].items()}
    noise=item["noise"].cuda().clone()
    policy=SmolVLAPolicy.from_pretrained(args.policy).cuda().eval()
    policy.config.device="cuda"
    model=policy.model
    model.config.num_steps=10
    policy.config.num_steps=10
    full=int(model.config.chunk_size)
    horizon=int(policy.config.n_action_steps)
    assert full==50 and horizon==args.steps
    original_step=model.denoise_step
    traces={}
    active={"name":None}
    def traced_step(*a,**kw):
        x=kw.get("x_t", a[0] if a else None)
        x_cpu=x.detach().float().cpu().clone() if torch.is_tensor(x) else None
        out=original_step(*a,**kw)
        traces.setdefault(active["name"],[]).append({
            "x":x_cpu,
            "v":out.detach().float().cpu().clone()
        })
        return out
    model.denoise_step=traced_step
    with torch.inference_mode():
        policy.reset()
        active["name"]="full"
        torch.cuda.synchronize()
        full_out=policy.predict_action_chunk(batch,noise=noise).detach().float().cpu()
        actual_horizon=int(policy.config.n_action_steps)
        horizon_results=[]
        for compute_horizon in [int(x) for x in args.compute_horizons.split(",")]:
            assert actual_horizon <= compute_horizon <= full
            policy.config.n_action_steps=compute_horizon
            stats,cleanup=install_executed_horizon(policy,model)
            try:
                policy.reset()
                active["name"]=f"short_{compute_horizon}"
                torch.cuda.synchronize()
                short_out=policy.predict_action_chunk(batch,noise=noise).detach().float().cpu()
            finally:
                cleanup()
                policy.config.n_action_steps=actual_horizon
            diff=(short_out[:,:actual_horizon]-full_out[:,:actual_horizon]).abs()
            idx=[int(x) for x in torch.unravel_index(diff.argmax(),diff.shape)]
            row={
              "compute_horizon":compute_horizon,
              "output_shape":list(short_out.shape),
              "prefix_max_abs":float(diff.max()),
              "prefix_p99_abs":float(torch.quantile(diff.flatten(),0.99)),
              "prefix_mean_abs":float(diff.mean()),
              "argmax":idx,
              "full_at_argmax":float(full_out[idx[0],idx[1],idx[2]]),
              "short_at_argmax":float(short_out[idx[0],idx[1],idx[2]]),
              "action_dim_max_abs":[float(x) for x in diff.amax(dim=(0,1))],
              "specialization":stats
            }
            if compute_horizon==actual_horizon:
                step_diffs=[]
                for i,(a,b) in enumerate(zip(traces["full"],traces[f"short_{compute_horizon}"])):
                    dx=(a["x"][:,:actual_horizon]-b["x"]).abs()
                    dv=(a["v"][:,:actual_horizon]-b["v"]).abs()
                    step_diffs.append({
                      "step":i,
                      "x_max_abs":float(dx.max()),
                      "v_max_abs":float(dv.max()),
                      "v_argmax":[int(x) for x in torch.unravel_index(dv.argmax(),dv.shape)]
                    })
                row["step_diffs"]=step_diffs
            horizon_results.append(row)
        policy.reset()
        active["name"]="restored"
        torch.cuda.synchronize()
        restored=policy.predict_action_chunk(batch,noise=noise).detach().float().cpu()
    model.denoise_step=original_step
    result={
      "sample":str(args.sample),"task_id":item.get("task_id"),"chunk_index":item.get("chunk_index"),
      "full_shape":list(full_out.shape),
      "controller_horizon":actual_horizon,
      "noise_prefix_bit_exact":True,
      "rollback_max_abs":float((restored-full_out).abs().max()),
      "rollback_bit_exact":bool(torch.equal(restored,full_out)),
      "horizon_results":horizon_results
    }
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2),flush=True)

if __name__=="__main__": main()
