#!/usr/bin/env python3
"""Real LIBERO ten-step solver specialization vs native torch.compile and identical FlowSpec control."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import statistics
import time

import torch
from ai_compiler.compiler import execute_plan
from ai_compiler.plan import CompilePlan
from ai_compiler.solver_affine import install_solver_affine
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--policy", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--plan", type=Path, required=True)
    ap.add_argument("--arm", choices=["eager", "tc_default", "tc_ro", "tc_ma", "graph", "graph_ma", "split", "collapse", "collapse_ma", "grouped", "grouped_compiled", "grouped_ma", "tc_ma_nocg", "regional_ro", "regional_ma", "full_graph_ro", "full_grouped_ro", "full_graph_ma", "full_grouped_ma", "exact_vlm", "exact_embed", "exact_both", "exact_vlm_grouped", "exact_vlm_transport", "exact_vlm_transport_grouped", "exact_vlm_native", "exact_vlm_promote", "bridge_fused","bridge_live_abi","bridge_condition","bridge_abi_condition","bridge_gqa_expert","bridge_gqa_all","exact_vlm_camera_image","exact_vlm_camera_body","exact_vlm_camera_batch"], required=True)
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--steps",type=int,choices=[1,6,10],default=10)
    args = ap.parse_args()
    assert torch.cuda.is_available() and "5090" in torch.cuda.get_device_name(0)
    assert args.iters >= 20
    files = [f for t in sorted(args.run.glob("task_[012]"))
             for f in sorted((t / "eager/calibration").glob("chunk_*.pt"))[:4]]
    assert len(files) >= 6 and len({f.parent.parent.parent.name for f in files}) >= 2
    data = [torch.load(f, map_location="cpu", weights_only=False) for f in files]
    sample_ids = [str(f.relative_to(args.run)) for f in files]
    # Fixed controls: full model, weights, inputs, initial noise, Euler steps.
    # No alternate precision or shortened solver.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    policy = SmolVLAPolicy.from_pretrained(args.policy).to("cuda").eval()
    policy.config.device = "cuda"
    assert policy.config.num_steps == 10
    model = policy.model
    policy.config.num_steps=args.steps
    model.config.num_steps=args.steps
    raw_step = model.denoise_step

    def inputs(i):
        d = data[i]
        return ({k: v.to("cuda").clone() if torch.is_tensor(v) else copy.deepcopy(v)
                 for k, v in d["batch"].items()}, d["noise"].to("cuda").clone())

    def predict(i):
        b, n = inputs(i)
        policy.reset()
        if args.arm.startswith("tc_"):
            torch.compiler.cudagraph_mark_step_begin()
        return policy.predict_action_chunk(b, noise=n)

    results = {"arm": args.arm, "sample_ids": sample_ids, "threshold": 0.03,
               "hardware": torch.cuda.get_device_name(0),
               "device_capability": torch.cuda.get_device_capability(0),
               "torch": torch.__version__, "num_steps": policy.config.num_steps,
               "plan_sha256": hashlib.sha256(args.plan.read_bytes()).hexdigest()}
    cleanup = None
    special_cleanup = None
    prefix_cleanup = None
    camera_cleanup = None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.reference.parent.mkdir(parents=True, exist_ok=True)
    try:
        with torch.inference_mode():
            if args.arm == "eager":
                refs = [predict(i).cpu().clone() for i in range(len(data))]
                assert all(bool(torch.isfinite(x).all()) for x in refs)
                results["gate_pass"] = True
                torch.save({"sample_ids":sample_ids,"outputs":refs},args.reference)
            else:
                reference = torch.load(args.reference,map_location="cpu",weights_only=True)
                assert reference["sample_ids"] == sample_ids
                if args.arm.startswith("tc_"):
                    mode={"tc_default":"default","tc_ro":"reduce-overhead","tc_ma":"max-autotune","tc_ma_nocg":"max-autotune-no-cudagraphs"}[args.arm]
                    original=model.sample_actions
                    t0=time.perf_counter()
                    model.sample_actions=torch.compile(original,mode=mode)
                    def cleanup():
                        model.sample_actions=original
                    results["compile_mode"]=mode
                    results["install_s"]=time.perf_counter()-t0
                else:
                    p = CompilePlan.from_dict(json.loads(args.plan.read_text()))
                    if args.arm.endswith("_ma"):
                        p.denoise.mode="max-autotune"
                    if args.arm.startswith("full_"):
                        p.prefill.compile=True
                        p.prefill.scope="prefill"
                        p.prefill.mode="max-autotune" if args.arm.endswith("_ma") else "reduce-overhead"
                        p.prefill.vision="cg_consolidated_ma" if args.arm.endswith("_ma") else "cg_consolidated"
                        p.prefill.kv_clone=True
                        p.vision_batch_cameras=True
                    if args.arm.startswith("regional_"):
                        p.graph_passes=[]
                        p.prefill.compile=True
                        p.prefill.scope="prefill"
                        p.prefill.mode="max-autotune" if args.arm.endswith("_ma") else "reduce-overhead"
                        p.prefill.kv_clone=True
                    if args.arm=="exact_vlm_native":
                        p.graph_passes=[]
                    if args.arm=="exact_vlm_promote":
                        p.licm.hoist_chains=False
                    assert not p.validate(), p.validate()
                    assert p.cache.functionalize == "static_cache"
                    assert "per_request_licm" in p.graph_passes or args.arm.startswith("regional_") or args.arm=="exact_vlm_native"
                    assert p.denoise.cudagraph_scope == "per-unit" and not p.autotune_pin
                    assert p.fp32_precision == "highest"
                    results["plan"]=p.to_dict()
                    if args.arm.startswith(("split","collapse")):
                        captured=[]
                        def observe(prefix_pad_masks,past_key_values,x_t,timestep):
                            captured.append((x_t.detach().clone(),timestep.detach().clone()))
                            return raw_step(prefix_pad_masks,past_key_values,x_t,timestep)
                        model.denoise_step=observe
                        try:
                            predict(0)
                        finally:
                            model.denoise_step=raw_step
                        mode="split" if args.arm=="split" else "collapse"
                        stats,special_cleanup=install_solver_affine(model,captured,mode)
                        results["specialization"]=stats
                    b,n=inputs(0)
                    t0=time.perf_counter()
                    grouping = ("compiled" if args.arm in ("grouped_compiled","grouped_ma","full_grouped_ro","full_grouped_ma","exact_vlm_grouped","exact_vlm_transport_grouped","exact_vlm_camera_image","exact_vlm_camera_body","exact_vlm_camera_batch","bridge_fused","bridge_live_abi","bridge_condition","bridge_abi_condition","bridge_gqa_expert","bridge_gqa_all")
                                else "eager" if args.arm == "grouped" else "off")
                    _,report,cleanup=execute_plan(policy,b,n,p,grouped_preheader=grouping,extend_licm_transport="transport" in args.arm,fuse_prefix_bridge=args.arm.startswith("bridge_"),prune_prefix_abi=args.arm in ("bridge_live_abi","bridge_abi_condition"),hoist_request_condition=args.arm in ("bridge_condition","bridge_abi_condition"),grouped_attention=("expert" if args.arm=="bridge_gqa_expert" else "all" if args.arm=="bridge_gqa_all" else "off"))
                    if grouping != "off":
                        results["grouped_preheader"]=report["grouped_preheader"]
                    results["install_s"]=time.perf_counter()-t0
                    if args.arm.startswith("bridge_"):
                        results["fused_prefix_bridge"]=report["fused_prefix_bridge"]
                    if args.arm.startswith("exact_"):
                        from ai_compiler.exact_prefix_graph import install_exact_prefix
                        mode=args.arm.removeprefix("exact_").split("_camera_")[0].removesuffix("_grouped").removesuffix("_transport").removesuffix("_native").removesuffix("_promote")
                        assert not p.prefill.compile or p.prefill.scope=="eager"
                        stats,prefix_cleanup=install_exact_prefix(model,mode)
                        results["exact_prefix_graph"]=stats
                    if "_camera_" in args.arm:
                        from ai_compiler.vision_static import install_static_camera_graph
                        results["camera_graph"],camera_cleanup=install_static_camera_graph(model,args.arm.split("_camera_")[1])
                    results["grouped_attention"]=report.get("grouped_attention")
                    results["request_condition"]=report.get("request_condition")
                    results["licm"]=report.get("licm")
                    results["fx_nodes_before"]=report.get("fx_nodes_before")
                    results["fx_nodes_after"]=report.get("fx_nodes_after")
                    results["fx_gemm_nodes_before"]=report.get("fx_gemm_nodes_before")
                    results["fx_gemm_nodes_after"]=report.get("fx_gemm_nodes_after")
                    results["passes"]=report.get("passes",[])
                    results["regions"]=report.get("regions",{})
                    assert (report.get("per_request_licm") or args.arm.startswith("regional_") or args.arm=="exact_vlm_native") and not report.get("stale_cache_caveat")
                t0=time.perf_counter()
                for i in range(len(data)):
                    predict(i)
                torch.cuda.synchronize()
                results["first_warmup_s"]=time.perf_counter()-t0
                refs=[predict(i).cpu().clone() for i in range(len(data))]
                errors=[float((a.float()-b.float()).abs().max()) if a.shape==b.shape else float("inf")
                        for a,b in zip(refs,reference["outputs"])]
                results["obs_max_abs"]=errors
                results["gate_pass"]=(all(bool(torch.isfinite(x).all()) for x in refs)
                                       and max(errors)<=results["threshold"])
            # Identical synchronized steady-state measurement. Guard, gather,
            # prefill, hoisted projections and all 10 iterations are timed.
            for i in range(len(data)):
                predict(i)
            torch.cuda.synchronize()
            timings, walls = [], []
            for j in range(args.iters):
                b, n = inputs(j % len(data))
                policy.reset()
                if args.arm.startswith("tc_"):
                    torch.compiler.cudagraph_mark_step_begin()
                torch.cuda.synchronize()
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                w = time.perf_counter()
                start.record()
                policy.predict_action_chunk(b, noise=n)
                end.record()
                torch.cuda.synchronize()
                walls.append((time.perf_counter() - w) * 1000)
                timings.append(start.elapsed_time(end))
            results.update(p50_ms=statistics.median(timings),
                           p95_ms=sorted(timings)[int(.95*(len(timings)-1))],
                           wall_p50_ms=statistics.median(walls),
                           latency_ms=timings, wall_latency_ms=walls,
                           peak_alloc_bytes=torch.cuda.max_memory_allocated())
            results["status"] = "PASS" if results["gate_pass"] else "GATE_FAIL"
    except Exception as exc:
        results["error"] = repr(exc)
        raise
    finally:
        if camera_cleanup is not None:
            camera_cleanup()
        if prefix_cleanup is not None:
            prefix_cleanup()
        if cleanup is not None:
            cleanup()
        if special_cleanup is not None:
            special_cleanup()
        args.output.write_text(json.dumps(results, indent=2, default=str))
        print(json.dumps({k:v for k,v in results.items()
                          if k not in ("latency_ms","wall_latency_ms")}, indent=2, default=str))


if __name__ == "__main__":
    main()
