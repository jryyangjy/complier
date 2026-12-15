"""Same-device, same-process, interleaved block ablation of architecture plans.

Replay fresh real observations from completed strict eager rollouts. Freeze
the sample set before any candidate is installed. Each block installs one
plan, warms it, checks every sample, measures, rolls back, and checks the
original eager output. Never keep two monkey-patched policies installed.
Balanced block order mitigates thermal/timing drift; report every block.
"""
import argparse, copy, gc, hashlib, json, os, statistics, time
from pathlib import Path
import torch
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from ai_compiler.plan import CompilePlan
from ai_compiler.ai_strategy import parse_plan
from ai_compiler.compiler import execute_plan

def median(xs): return statistics.median(xs)
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--replay",type=Path,required=True)
    p.add_argument("--plan",type=Path,required=True)
    p.add_argument("--proposals",type=Path,required=True)
    p.add_argument("--policy",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--steps",type=int,choices=[1,10],required=True)
    p.add_argument("--request-region",action="store_true")
    p.add_argument("--diagnostic",type=Path)
    p.add_argument("--single-arm",choices=["native","per_step_exact","loop_exact","request_hoist","request_layout","request_arena","ir_loop","ir_step","native_control","final_compiled","final_exact"])
    p.add_argument("--all-recorded",action="store_true",help="Use all recorded chunks from each expected suite case")
    p.add_argument("--extra-replay",type=Path,action="append",default=[])
    p.add_argument("--compile-on-diagnostic",action="store_true")
    args=p.parse_args()
    assert torch.cuda.is_available() and "5090" in torch.cuda.get_device_name(0)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    files=[]
    # Fixed before testing; include the difficult task 5, not just successes.
    roots=[(args.replay,s,t) for s in (44,45) for t in range(10)] if args.all_recorded else [(args.replay,44,t) for t in range(6)]
    if args.extra_replay:
        assert args.all_recorded
        roots.extend((p,46,t) for p in args.extra_replay for t in range(10))
    for replay,seed,task in roots:
        root=replay/f"seed_{seed}"/f"task_{task}"/"eager"
        meta=json.loads((root/"flowspec_demo_metrics.json").read_text())
        assert meta["evaluation_completed"] and meta["reference_math"]=={"matmul_tf32":False,"cudnn_tf32":False}
        candidates=sorted((root/"calibration").glob("chunk_*.pt"))
        assert len(candidates)>=(1 if args.all_recorded else 2),root
        if args.all_recorded:
            files.extend(candidates)
        else:
            ids=sorted({0,len(candidates)//3,2*len(candidates)//3,len(candidates)-1})
            files.extend(candidates[i] for i in ids)
    if args.diagnostic is not None:
        files.append(args.diagnostic)
    if args.compile_on_diagnostic:
        assert args.diagnostic is not None
        files.insert(0,files.pop())
    data=[torch.load(f,map_location="cpu",weights_only=False) for f in files]
    base=CompilePlan.from_dict(json.loads(args.plan.read_text()))
    proposals=json.loads(args.proposals.read_text())
    if args.request_region:
        assert args.steps==10
        from ai_compiler.request_action_region import install_request_action_region
        exact_base={"graph_passes":[],"denoise":{"compile":False,"cudagraph":False,"cudagraph_scope":"per-unit"},"architecture":{"prefix_graph":True,"camera_body":True}}
        raw={
            "native":proposals["fast_arch_plan"],
            "final_compiled":proposals["fast_request_region"],
            "final_exact":proposals["fast_request_exact"],
            "per_step_exact":{**exact_base,"architecture":{**exact_base["architecture"],"exact_action":True}},
            "loop_exact":exact_base,
            "request_hoist":exact_base,
            "request_layout":exact_base,
            "request_arena":exact_base,
            "native_control":{"graph_passes":[],"architecture":{"prefix_graph":True,"camera_body":True}},
            "ir_step":{**proposals["fast_arch_plan"],"denoise":{"compile":True,"cudagraph":False,"mode":"default","cudagraph_scope":"per-unit"}},
            "ir_loop":{**proposals["fast_arch_plan"],"denoise":{"compile":True,"cudagraph":False,"mode":"default","cudagraph_scope":"per-unit"}},
        }
        order=[["native","per_step_exact","request_hoist","loop_exact","request_layout"],
               ["per_step_exact","loop_exact","native","request_hoist","request_layout"],
               ["loop_exact","request_hoist","per_step_exact","native","request_layout"],
               ["request_hoist","native","loop_exact","per_step_exact","request_layout"]]
    elif args.steps==10:
        raw={
            "native":{"graph_passes":[],"architecture":{"prefix_graph":True}},
            "ir":{"architecture":{"prefix_graph":True,"grouped_preheader":"compiled"}},
            "camera_native":{"graph_passes":[],"architecture":{"prefix_graph":True,"camera_body":True}},
            "full":proposals["fast_arch_plan"],
        }
        order=[["native","ir","full","camera_native"],
               ["ir","camera_native","native","full"],
               ["camera_native","full","ir","native"],
               ["full","native","camera_native","ir"]]
    else:
        raw={
            "exact":{"graph_passes":[],"denoise":{"compile":False,"cudagraph":False,"cudagraph_scope":"per-unit"},"architecture":{"prefix_graph":True,"exact_action":True}},
            "full":proposals["fast_one_step_arch_plan"],
        }
        order=[["exact","full"],["full","exact"],["full","exact"],["exact","full"]]
    if args.single_arm:
        assert args.request_region
        raw={args.single_arm:raw[args.single_arm]}
        order=[[args.single_arm]]
    plans={k:parse_plan(v,"ai-full",base) for k,v in raw.items()}
    policy=SmolVLAPolicy.from_pretrained(args.policy).to("cuda").eval()
    policy.config.device="cuda"
    policy.config.num_steps=args.steps
    policy.model.config.num_steps=args.steps
    result={"steps":args.steps,"device":torch.cuda.get_device_name(0),
            "device_uuid":str(getattr(torch.cuda.get_device_properties(0),"uuid","unknown")),
            "torch":torch.__version__,"samples":[{"path":str(f),"sha256":hashlib.sha256(f.read_bytes()).hexdigest()} for f in files],
            "plans":{k:{"plan":v.to_dict(),"fingerprint":v.execution_fingerprint()} for k,v in plans.items()},
            "order":order,"compile_on_diagnostic":args.compile_on_diagnostic,"blocks":[]}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    def save():
        tmp=args.output.with_suffix(".tmp")
        tmp.write_text(json.dumps(result,indent=2,default=str,allow_nan=False))
        tmp.replace(args.output)
    def inputs(i):
        d=data[i]
        return ({k:v.to("cuda").clone() if torch.is_tensor(v) else copy.deepcopy(v) for k,v in d["batch"].items()},d["noise"].to("cuda").clone())
    def predict(i,timed=False):
        b,n=inputs(i)
        policy.reset()
        torch.cuda.synchronize()
        if not timed:
            return policy.predict_action_chunk(b,noise=n).detach().cpu().clone()
        a,z=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        w=time.perf_counter()
        a.record(); policy.predict_action_chunk(b,noise=n); z.record()
        torch.cuda.synchronize()
        return a.elapsed_time(z),(time.perf_counter()-w)*1000
    with torch.inference_mode():
        refs=[predict(i) for i in range(len(data))]
        assert all(torch.isfinite(x).all() for x in refs)
        for rnd,names in enumerate(order):
            for name in names:
                cleanup=None
                row={"round":rnd,"arm":name}
                result["blocks"].append(row)
                try:
                    b,n=inputs(0)
                    t=time.perf_counter()
                    _,report,cleanup=execute_plan(policy,b,n,plans[name])
                    if args.request_region and name in ("loop_exact","request_hoist","request_layout","request_arena","ir_loop"):
                        report["request_action_region"],undo=install_request_action_region(policy.model,hoist=name not in ("loop_exact","ir_loop"),consumer_layout=name in ("request_layout","request_arena"),suffix_arena=name=="request_arena")
                        base_cleanup=cleanup
                        def cleanup():
                            try: undo()
                            finally: base_cleanup()
                    assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
                    for i in range(len(data)):predict(i)
                    row["install_warm_s"]=time.perf_counter()-t
                    outs=[predict(i) for i in range(len(data))]
                    errs=[float((x.float()-y.float()).abs().max()) if x.shape==y.shape and torch.isfinite(x).all() else None for x,y in zip(outs,refs)]
                    row["errors"]=errs
                    horizon=int(policy.config.n_action_steps)
                    assert 0<horizon<=refs[0].shape[1]
                    row["executed_horizon"]=horizon
                    row["horizon_errors"]=[float((x[:,:horizon].float()-y[:,:horizon].float()).abs().max()) if e is not None else None for x,y,e in zip(outs,refs,errs)]
                    row["horizon_pass_count"]=sum(e is not None and e<=.03 for e in row["horizon_errors"])
                    row["full_pass_count"]=sum(e is not None and e<=.03 for e in errs)
                    row["gate_pass"]=all(e is not None and e<=.03 for e in errs)
                    row["bit_exact"]=all(e==0 for e in errs)
                    torch.cuda.reset_peak_memory_stats()
                    times=[predict(i,True) for _ in range(2) for i in range(len(data))]
                    row["gpu_ms"]=[x[0] for x in times]
                    row["wall_ms"]=[x[1] for x in times]
                    row["p50_ms"]=median(row["gpu_ms"])
                    row["p95_ms"]=sorted(row["gpu_ms"])[int(.95*(len(times)-1))]
                    row["peak_alloc_bytes"]=torch.cuda.max_memory_allocated()
                    row["regions"]={k:report[k] for k in ("architecture","licm","camera_graph","exact_prefix_graph","exact_action_graph","request_action_region","fx_nodes_before","fx_nodes_after") if k in report}
                except Exception as exc:
                    row["failure"]=repr(exc)
                    raise
                finally:
                    if cleanup is not None: cleanup()
                    save()
                    gc.collect();torch.cuda.empty_cache()
                # No hidden changes to eager policy across repeated installations.
                probe=predict((rnd+len(result["blocks"]))%len(data))
                ref=refs[(rnd+len(result["blocks"]))%len(data)]
                row["rollback_max_abs"]=float((probe.float()-ref.float()).abs().max())
                assert row["rollback_max_abs"]==0, row
                save()
                print(rnd,name,row["p50_ms"],row["gate_pass"],row["bit_exact"],flush=True)
        result["summary"]={}
        for name in plans:
            rows=[x for x in result["blocks"] if x["arm"]==name]
            result["summary"][name]={"median_block_p50_ms":median([x["p50_ms"] for x in rows]),
                "all_gates":all(x["gate_pass"] for x in rows),"all_bit_exact":all(x["bit_exact"] for x in rows),
                "max_error":max(e for x in rows for e in x["errors"] if e is not None)}
        result["paired_reduction"]={}
        baseline=args.single_arm or ("loop_exact" if args.request_region else "native" if args.steps==10 else "exact")
        for name in plans:
            if name==baseline:continue
            diffs=[]
            for rnd in range(len(order)):
                rows={r["arm"]:r for r in result["blocks"] if r["round"]==rnd}
                diffs.append(1-rows[name]["p50_ms"]/rows[baseline]["p50_ms"])
            result["paired_reduction"][name]={"rounds":diffs,"median":median(diffs),"wins":sum(x>0 for x in diffs)}
        result["status"]="COMPLETED"
        save()
        print(json.dumps({"summary":result["summary"],"paired":result["paired_reduction"]},indent=2),flush=True)

if __name__=="__main__":main()
