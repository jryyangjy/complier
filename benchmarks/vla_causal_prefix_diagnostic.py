"""Isolate numerical differences caused by SmolVLA causal action-prefix slicing."""
import argparse
import json
from pathlib import Path
import torch
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from ai_compiler.executed_horizon import install_executed_horizon, install_fp32_attention, install_fp32_action_qkv, install_fp32_action_qkv_accum, install_shape_preserving_attention


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--sample",type=Path,required=True)
    ap.add_argument("--policy",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--steps",type=int,default=10,help="controller-consumed horizon")
    ap.add_argument("--compute-horizons",default="10,12,16,20,32")
    ap.add_argument("--action-expert-fp32",action="store_true")
    ap.add_argument("--fp32-attention",action="store_true")
    ap.add_argument("--no-projection-padding",action="store_true")
    ap.add_argument("--all-projection-padding",action="store_true")
    ap.add_argument("--fp32-qkv",action="store_true")
    ap.add_argument("--fp32-qkv-accum",action="store_true")
    ap.add_argument("--fp32-qkv-layers",default="")
    ap.add_argument("--shape-preserving-attention",action="store_true")
    args=ap.parse_args()
    if args.fp32_qkv_layers and not args.fp32_qkv:
        raise ValueError("--fp32-qkv-layers requires --fp32-qkv")
    if args.fp32_qkv and args.fp32_qkv_accum:
        raise ValueError("choose either --fp32-qkv or --fp32-qkv-accum")
    assert torch.cuda.is_available() and "5090" in torch.cuda.get_device_name(0)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    item=torch.load(args.sample,map_location="cpu",weights_only=False)
    batch={k:v.cuda().clone() if torch.is_tensor(v) else v for k,v in item["batch"].items()}
    noise=item["noise"].cuda().clone()
    policy=SmolVLAPolicy.from_pretrained(args.policy).cuda().eval()
    policy.config.device="cuda"
    model=policy.model
    native_full_out=None
    native_attention_out=None
    if (args.fp32_qkv or args.fp32_qkv_accum or args.fp32_attention) and not args.action_expert_fp32:
        with torch.inference_mode():
            policy.reset()
            native_full_out=policy.predict_action_chunk(batch,noise=noise).detach().float().cpu()
            native_attention_out=native_full_out.clone()
    if args.action_expert_fp32:
        model.vlm_with_expert.lm_expert.float()
    qkv_cleanup = install_fp32_action_qkv(
        model,
        layer_indices=([int(x) for x in args.fp32_qkv_layers.split(",") if x]
                       if args.fp32_qkv_layers else None),
    ) if args.fp32_qkv else (lambda: None)
    qkv_accum_cleanup = (
        install_fp32_action_qkv_accum(model)
        if args.fp32_qkv_accum else (lambda: None)
    )
    attention_cleanup = install_fp32_attention(model) if args.fp32_attention else (lambda: None)
    shape_attention_cleanup = (
        install_shape_preserving_attention(model, full_chunk=int(model.config.chunk_size))
        if args.shape_preserving_attention else (lambda: None)
    )
    model.config.num_steps=10
    policy.config.num_steps=10
    full=int(model.config.chunk_size)
    horizon=int(policy.config.n_action_steps)
    assert full==50 and horizon==args.steps
    original_step=model.denoise_step
    traces={}
    module_logs={}
    active={"name":None}
    def add_hook(name,module):
        def hook(_module,_inputs,output):
            if active["name"] not in ("full","short_10"):
                return
            if torch.is_tensor(output):
                bucket=module_logs.setdefault(active["name"],{}).setdefault(name,[])
                if not bucket:
                    bucket.append(output.detach().float().cpu().clone())
        return module.register_forward_hook(hook)
    handles=[]
    for name in ("action_in_proj","action_time_mlp_in","action_time_mlp_out","action_out_proj"):
        handles.append(add_hook("model."+name,getattr(model,name)))
    for layer_idx,layer in enumerate(model.vlm_with_expert.lm_expert.layers):
        for name,module in (
            ("input_norm",layer.input_layernorm),
            ("q_proj",layer.self_attn.q_proj),
            ("k_proj",layer.self_attn.k_proj),
            ("v_proj",layer.self_attn.v_proj),
            ("o_proj",layer.self_attn.o_proj),
            ("post_norm",layer.post_attention_layernorm),
            ("mlp",layer.mlp),
        ):
            handles.append(add_hook(f"expert.{layer_idx}.{name}",module))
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
            stats,cleanup=install_executed_horizon(
                policy,model,
                preserve_projection_shape=args.all_projection_padding,
                preserve_qkv_shape=not args.no_projection_padding and not args.all_projection_padding,
            )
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
    shape_attention_cleanup()
    attention_cleanup()
    qkv_accum_cleanup()
    qkv_cleanup()
    for handle in handles:
        handle.remove()
    module_diffs=[]
    full_logs=module_logs.get("full",{})
    short_logs=module_logs.get("short_10",{})
    for name in sorted(set(full_logs)&set(short_logs)):
        a_list,b_list=full_logs[name],short_logs[name]
        if len(a_list)!=len(b_list):
            module_diffs.append({"module":name,"full_calls":len(a_list),"short_calls":len(b_list)})
            continue
        max_err=0.0
        for a,b in zip(a_list,b_list):
            if a.ndim>=3 and b.ndim>=3 and a.shape[0]==b.shape[0] and a.shape[2:]==b.shape[2:] and a.shape[1]>=actual_horizon and b.shape[1]>=actual_horizon:
                d=(a[:,:actual_horizon]-b[:,:actual_horizon]).abs()
            elif a.shape==b.shape:
                d=(a-b).abs()
            else:
                continue
            max_err=max(max_err,float(d.max()))
        module_diffs.append({"module":name,"max_abs":max_err})
    native_delta=None
    native_delta_prefix=None
    if native_full_out is not None:
        native_delta=(full_out-native_full_out).abs()
        native_delta_prefix=(full_out[:,:actual_horizon]-native_full_out[:,:actual_horizon]).abs()
    result={
      "sample":str(args.sample),"task_id":item.get("task_id"),"chunk_index":item.get("chunk_index"),
      "native_to_modified_full_max_abs":float(native_delta.max()) if native_delta is not None else None,
      "native_to_modified_full_p99_abs":float(torch.quantile(native_delta.flatten(),0.99)) if native_delta is not None else None,
      "native_to_modified_full_mean_abs":float(native_delta.mean()) if native_delta is not None else None,
      "native_to_modified_full_prefix_max_abs":float(native_delta_prefix.max()) if native_delta_prefix is not None else None,
      "native_to_modified_full_prefix_p99_abs":float(torch.quantile(native_delta_prefix.flatten(),0.99)) if native_delta_prefix is not None else None,
      "native_to_modified_full_prefix_mean_abs":float(native_delta_prefix.mean()) if native_delta_prefix is not None and args.fp32_qkv else None,
      "native_to_fp32_attention_max_abs":float(native_delta.max()) if native_delta is not None and args.fp32_attention else None,
      "native_to_fp32_attention_p99_abs":float(torch.quantile(native_delta.flatten(),0.99)) if native_delta is not None and args.fp32_attention else None,
      "native_to_fp32_attention_mean_abs":float(native_delta.mean()) if native_delta is not None and args.fp32_attention else None,
      "native_to_fp32_attention_prefix_max_abs":float(native_delta_prefix.max()) if native_delta_prefix is not None and args.fp32_attention else None,
      "native_to_fp32_attention_prefix_p99_abs":float(torch.quantile(native_delta_prefix.flatten(),0.99)) if native_delta_prefix is not None and args.fp32_attention else None,
      "native_to_fp32_attention_prefix_mean_abs":float(native_delta_prefix.mean()) if native_delta_prefix is not None and args.fp32_attention else None,
      "module_diffs":sorted(module_diffs,key=lambda x:x.get("max_abs",0),reverse=True),
      "full_shape":list(full_out.shape),
      "controller_horizon":actual_horizon,
      "model_dtype":str(next(model.parameters()).dtype),
      "action_in_proj_dtype":str(model.action_in_proj.weight.dtype),
      "expert_q_dtype":str(model.vlm_with_expert.lm_expert.layers[0].self_attn.q_proj.weight.dtype),
      "action_expert_fp32":args.action_expert_fp32,
      "fp32_attention":args.fp32_attention,
      "fp32_qkv":args.fp32_qkv,
      "fp32_qkv_accum":args.fp32_qkv_accum,
      "fp32_qkv_layers":(
          [int(x) for x in args.fp32_qkv_layers.split(",") if x]
          if args.fp32_qkv_layers else None
      ),
      "shape_preserving_attention":args.shape_preserving_attention,
      "projection_padding_mode":(
          "none" if args.no_projection_padding else
          "all" if args.all_projection_padding else "qkv"
      ),
      "noise_prefix_bit_exact":True,
      "rollback_max_abs":float((restored-full_out).abs().max()),
      "rollback_bit_exact":bool(torch.equal(restored,full_out)),
      "horizon_results":horizon_results
    }
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2),flush=True)

if __name__=="__main__": main()
