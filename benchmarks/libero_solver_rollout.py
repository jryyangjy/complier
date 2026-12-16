"""Closed-loop diagnostic for fixed-window caching and solver-aware compilation.

Uses the official LeRobot evaluator, checkpoint, preprocessing, action queue
and renderer. The FlowSpec arm installs an unpinned, workload-adapted plan
on its first real observation; it must pass a same-input numerical check
before issuing actions. Never reuse the synthetic-input pin table.
"""
import atexit
import copy
import json
import os
import statistics
import sys
import time
from pathlib import Path
from ai_compiler.solver_reuse import SolverReuse, legal_schedule, fixed_window

import torch
# The upstream evaluator imports the optional training-dataset package even
# for ordinary video-only evaluation. Load the same evaluator with that
# import deferred to its actual recording branch; never replace the policy,
# simulator, or rollout implementation.
import importlib.util
import types
spec = importlib.util.find_spec("lerobot.scripts.lerobot_eval")
source = Path(spec.origin).read_text()
dataset_import = "from lerobot.datasets.lerobot_dataset import LeRobotDataset"
recording_branch = "    if recording_dir is not None and env_features is not None:"
assert source.count(dataset_import) == 1 and source.count(recording_branch) >= 1
source = source.replace(dataset_import, "if TYPE_CHECKING:\n    " + dataset_import, 1)
source = source.replace(recording_branch, recording_branch + "\n        " + dataset_import, 1)
ev = types.ModuleType(spec.name)
ev.__file__ = spec.origin
ev.__package__ = "lerobot.scripts"
sys.modules[spec.name] = ev
exec(compile(source, spec.origin, "exec"), ev.__dict__)

ROOT = Path(os.environ["FLOWSPEC_HOME"])
ARM = os.environ["FLOWSPEC_DEMO_ARM"]
OUT = Path(os.environ["FLOWSPEC_DEMO_OUTPUT"])
record = {"arm": ARM, "checkpoint": "lerobot/smolvla_libero",
          "task": os.environ.get("FLOWSPEC_DEMO_SUITE","libero_spatial"), "task_id": int(os.environ.get("FLOWSPEC_DEMO_TASK_ID", "0")), "seed": int(os.environ.get("FLOWSPEC_SOLVER_SEED","42")),
          "latency_ms": [], "scope": "closed-loop simulation; independent demo workload"}
cleanup = None
setup_pause_s = 0.0

# Use the same genuine upstream RGB frames, with the already installed
# imageio-ffmpeg encoder instead of the optional PyAV dependency.
video_errors = []
def encode_video(video_path, stacked_frames, fps):
    import imageio.v2 as imageio
    import numpy as np
    path = Path(video_path)
    tmp = path.with_name(path.stem + ".partial.mp4")
    try:
        assert len(stacked_frames) > 0
        path.parent.mkdir(parents=True, exist_ok=True)
        with imageio.get_writer(tmp, fps=fps, codec="libx264",
                                pixelformat="yuv420p", macro_block_size=2,
                                output_params=["-movflags", "+faststart"]) as writer:
            for frame in stacked_frames:
                frame = np.asarray(frame)
                h, w = frame.shape[:2]
                assert frame.ndim == 3 and frame.shape[2] == 3
                writer.append_data(np.ascontiguousarray(frame[:h-h%2, :w-w%2]))
        assert tmp.stat().st_size > 1024
        tmp.replace(path)
    except BaseException as exc:
        video_errors.append(repr(exc))
        raise
    finally:
        tmp.unlink(missing_ok=True)
ev.write_video = encode_video


def save():
    ts = sorted(record["latency_ms"])
    if ts:
        record["n_chunks"] = len(ts)
        record["p50_ms"] = statistics.median(ts)
        record["p95_ms"] = ts[min(len(ts)-1, int(.95*len(ts)))]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "flowspec_demo_metrics.json").write_text(json.dumps(record, indent=2))
atexit.register(save)

def demo_plan():
    from ai_compiler.plan import CompilePlan
    if ARM in {"tc_default", "tc_reduce_overhead"}:
        mode = "default" if ARM == "tc_default" else "reduce-overhead"
        # Same fixed non-AI baselines as task26_p8_methods.fixed_methods.
        return CompilePlan.from_dict({"graph_passes": [],
            "prefill": {"compile": True, "scope": "prefill", "mode": mode},
            "denoise": {"compile": True, "mode": mode,
                        "cudagraph": ARM == "tc_reduce_overhead", "granularity": 1},
            "cache": "static_cache", "source": "rules"})
    d = json.loads((ROOT / "configs/final_plans/B1.json").read_text())
    d.pop("_comment", None)
    d.pop("autotune_pin", None)
    d.pop("robust", None)
    # LIBERO has different observation/feature shapes and a different checkpoint.
    # Reuse transformations, not the base-model tuning table or its speed claim.
    d["prefill"]["mode"] = "reduce-overhead"
    d["prefill"]["vision"] = "cg_consolidated"
    d["denoise"]["mode"] = "reduce-overhead"
    d["attention_qk_dtype"] = "fp32"
    d["fp32_precision"] = "highest"
    # Optional independently calibrated plan, not the synthetic-input pin table.
    override = os.environ.get("FLOWSPEC_MANIPULATION_PLAN")
    if override:
        d = json.loads(Path(override).read_text())
        if d.get("autotune_pin"):
            raise ValueError("A new workload pin table requires its own validation")
    p = CompilePlan.from_dict(d)
    return p

make_policy_orig = ev.make_policy
def make_policy(*args, **kwargs):
    global cleanup
    policy = make_policy_orig(*args, **kwargs)
    original_chunk = policy._get_action_chunk
    device = torch.device(policy.config.device)
    rng = torch.Generator(device=device).manual_seed(2026+record["seed"]-42)
    installed = False
    reuse = None
    schedule = {}
    fast = ARM.startswith("fast_")
    bridge = ARM in {"fast_bridge_gqa","fast_bridge_gqa_abi"}
    raw_action = ARM in {"fast_raw","fast_one_step_raw"}
    camera = ARM in {"fast_camera","fast_camera_native"}
    architecture_plan = ARM in {"fast_arch_plan","fast_one_step_arch_plan","fast_dp_cache_arch","fast_request_region","fast_request_exact","fast_executed_horizon"}
    horizon_slice = ARM == "fast_executed_horizon"
    dp_cache = ARM in {"eager_dp_cache","fast_dp_cache_native","fast_dp_cache_arch"}
    if os.environ.get("FLOWSPEC_REQUIRE_MATCHED_FP32")=="1":
        assert not torch.backends.cuda.matmul.allow_tf32
        assert not torch.backends.cudnn.allow_tf32
    record["reference_math"]={"matmul_tf32":torch.backends.cuda.matmul.allow_tf32,
                              "cudnn_tf32":torch.backends.cudnn.allow_tf32}
    solver_arm = ARM.removeprefix("fast_")
    original_steps = policy.config.num_steps
    target_steps = 1 if solver_arm in {"one_step","one_step_licm","one_step_raw","one_step_arch_plan","eager_one_step"} else (6 if solver_arm=="fewer_euler" else original_steps)
    eager_backend = ARM in {"eager","eager_one_step","eager_dp_cache"}
    one_step = target_steps == 1
    frozen = json.loads(Path(os.environ["FLOWSPEC_SOLVER_FROZEN"]).read_text())["schedules"]
    if solver_arm in {"fixed_matched","specialized","specialized_grouped","hold_best_matched","linear_best_matched"}:
        key = "specialized" if solver_arm=="specialized_grouped" else solver_arm
        schedule = {int(k):v for k,v in frozen[key].items()}
    if dp_cache:
        # ICML 2026 DP-Cache mechanism transfer: fixed normalized middle
        # 20%-80% window, S=4 (one true evaluation per four iterations).
        # SmolVLA uses ten Euler steps; retain original Euler update grid.
        schedule = fixed_window(original_steps,4)
        record["dp_cache_protocol"]={"paper":"ICML 2026 Zhou et al., sec 5.2.2","period":4,"window_fraction":[.2,.8],"transfer":"velocity output hold on SmolVLA; not official code"}
    assert legal_schedule(schedule,policy.config.num_steps)
    record["solver_schedule"]=schedule
    record["expert_evaluations"]=target_steps-len(schedule)
    record["euler_steps"]=target_steps
    record["diagnostic_allow_gate_failure"]=os.environ.get("FLOWSPEC_DIAGNOSTIC_ALLOW_GATE_FAILURE")=="1"

    def set_steps(n):
        policy.config.num_steps=n
        policy.model.config.num_steps=n

    def run_chunk(batch, **kw):
        if reuse is not None: reuse.reset(schedule)
        out=original_chunk(batch,**kw)
        if reuse is not None: reuse.finish()
        return out

    def chunk(batch, *, noise=None, **kw):
        nonlocal installed, reuse
        global cleanup, setup_pause_s
        if noise is None:
            b = batch["observation.state"].shape[0]
            noise = torch.randn((b, policy.config.chunk_size, policy.config.max_action_dim),
                                generator=rng, device=device, dtype=torch.float32)
        # Record real preprocessed inputs for offline compilation calibration.
        # Sample at chunk boundaries, not from random tensors or simulator GT.
        # Host copies and file I/O are explicitly excluded from timed rollout.
        if ARM == "eager" and len(record["latency_ms"]) < 6:
            capture_start = time.perf_counter()
            snap = {k: (v.detach().cpu().clone() if torch.is_tensor(v) else copy.deepcopy(v))
                    for k, v in batch.items()}
            dest = OUT / "calibration"
            dest.mkdir(parents=True, exist_ok=True)
            torch.save({"batch": snap, "noise": noise.detach().cpu().clone(),
                        "task_id": record["task_id"], "chunk_index": len(record["latency_ms"])},
                       dest / f"chunk_{len(record['latency_ms']):03d}.pt")
            setup_pause_s += time.perf_counter() - capture_start
        with torch.inference_mode():
            if not installed:
                setup_start = time.perf_counter()
                if eager_backend:
                    if one_step:
                        ref = original_chunk(dict(batch), noise=noise, **kw).detach().clone()
                        set_steps(1)
                        one = original_chunk(dict(batch), noise=noise, **kw).detach().clone()
                        error = float((one.float()-ref.float()).abs().max().item())
                        finite = bool(torch.isfinite(one).all())
                        record["first_observation_check"]={"shape":list(one.shape),"max_abs":error,"finite":finite,"threshold":0.03,"pass":finite and error<=0.03}
                        if not finite: raise RuntimeError("nonfinite single-step output")
                    if dp_cache:
                        ref=original_chunk(dict(batch),noise=noise,**kw).detach().clone()
                        reuse=SolverReuse(policy.model,original_steps); reuse.install()
                        approx=run_chunk(dict(batch),noise=noise,**kw).detach().clone()
                        err=float((approx.float()-ref.float()).abs().max())
                        finite=bool(torch.isfinite(approx).all())
                        record["first_observation_check"]={"max_abs":err,"threshold":.03,"finite":finite,"pass":finite and err<=.03}
                        if not finite: raise RuntimeError("nonfinite DP-Cache output")
                    for _ in range(3):
                        run_chunk(dict(batch), noise=noise, **kw)
                    torch.cuda.synchronize()
                    setup_pause_s += time.perf_counter() - setup_start
                    installed = True
            if not eager_backend and not installed:
                from ai_compiler.compiler import execute_plan
                p = demo_plan()
                if raw_action:
                    p.graph_passes=[]
                    p.denoise.compile=False
                    p.denoise.cudagraph=False
                elif ARM in {"fast_native","fast_camera_native","fast_dp_cache_native"}:
                    p.graph_passes=[]
                elif ARM=="fast_promote":
                    p.licm.hoist_chains=False
                if architecture_plan:
                    from ai_compiler.ai_strategy import parse_plan
                    # Frozen one-shot proposal supplied by the research assistant;
                    # no online search, no task/seed-specific decisions.
                    proposal = json.loads(Path(os.environ["FLOWSPEC_ARCH_PROPOSALS"]).read_text())["fast_arch_plan" if ARM=="fast_dp_cache_arch" else ARM]
                    p = parse_plan(proposal,"ai-full",p)
                    record["architecture_proposal"] = proposal
                record["plan"] = p.to_dict()
                policy._get_action_chunk = original_chunk
                diagnose = os.environ.get("FLOWSPEC_GATE_DIAGNOSTIC")=="1"
                try:
                    if diagnose:
                        snapshot={k:v.detach().cpu().clone() if torch.is_tensor(v) else copy.deepcopy(v) for k,v in batch.items()}
                        snap_noise=noise.detach().cpu().clone()
                    ref = original_chunk(dict(batch), noise=noise, **kw).detach().clone()
                    if diagnose:
                        ref_repeat=original_chunk(dict(batch),noise=noise,**kw).detach().clone()
                        record["gate_diagnostic"]={"eager_repeat_error":float((ref.float()-ref_repeat.float()).abs().max()),
                            "noise_changed_before_compile":float((noise.detach().cpu()-snap_noise).abs().max())}
                    if one_step:
                        set_steps(1)
                        ref_one = original_chunk(dict(batch), noise=noise, **kw).detach().clone()
                        set_steps(original_steps)
                    if dp_cache:
                        reference_reuse=SolverReuse(policy.model,original_steps)
                        reference_reuse.install()
                        try:
                            reference_reuse.reset(schedule)
                            ref_dp=original_chunk(dict(batch),noise=noise,**kw).detach().clone()
                            reference_reuse.finish()
                        finally:
                            reference_reuse.uninstall()
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    _, report, cleanup = execute_plan(policy, dict(batch), noise, p, grouped_preheader="compiled" if (fast and not raw_action and not architecture_plan and ARM not in {"fast_native","fast_promote","fast_licm","fast_one_step_licm","fast_camera_native","fast_dp_cache_native"}) or ARM=="specialized_grouped" else "off",
                        fuse_prefix_bridge=bridge, prune_prefix_abi=ARM=="fast_bridge_gqa_abi",
                        grouped_attention="expert" if bridge else "off")
                    record["compiled_math"]={"matmul_tf32":torch.backends.cuda.matmul.allow_tf32,
                                              "cudnn_tf32":torch.backends.cudnn.allow_tf32}
                    if os.environ.get("FLOWSPEC_REQUIRE_MATCHED_FP32")=="1":
                        assert record["reference_math"]==record["compiled_math"]
                    if bridge:
                        record["fused_prefix_bridge"]=report["fused_prefix_bridge"]
                        record["grouped_attention"]=report["grouped_attention"]
                        record["licm"]=report.get("licm")
                    if architecture_plan:
                        for key in ("architecture","exact_prefix_graph","camera_graph","exact_action_graph","request_action_region","executed_horizon"):
                            if key in report:
                                record[key]=report[key]
                    if fast and not bridge and not architecture_plan:
                        from ai_compiler.exact_prefix_graph import install_exact_prefix
                        prefix_stats,prefix_cleanup=install_exact_prefix(policy.model,"vlm")
                        base_cleanup=cleanup
                        def clean_both():
                            prefix_cleanup()
                            base_cleanup()
                        cleanup=clean_both
                        record["exact_prefix_graph"]=prefix_stats
                    if camera:
                        from ai_compiler.vision_static import install_static_camera_graph
                        record["camera_graph"],camera_cleanup=install_static_camera_graph(policy.model,"body")
                        base_cleanup_camera=cleanup
                        def clean_camera():
                            camera_cleanup()
                            base_cleanup_camera()
                        cleanup=clean_camera
                    if raw_action:
                        from ai_compiler.exact_prefix_graph import install_exact_action_graph
                        record["exact_action_graph"],action_cleanup=install_exact_action_graph(policy.model)
                        previous_cleanup=cleanup
                        def clean_action():
                            action_cleanup()
                            previous_cleanup()
                        cleanup=clean_action
                    set_steps(target_steps)
                    if "request_action_region" in report:
                        assert not schedule and target_steps==original_steps
                        # Request region owns its entire solver; a per-step Python
                        # reuse counter would not execute during graph replay.
                        assert report["request_action_region"]["expert_evaluations"]==target_steps
                    elif schedule and not horizon_slice:
                        reuse=SolverReuse(policy.model,policy.config.num_steps)
                        reuse.install()
                    else:
                        reuse=None
                    record["grouped_preheader"]=report.get("grouped_preheader")
                    torch.compiler.cudagraph_mark_step_begin()
                    result = run_chunk(dict(batch), noise=noise, **kw)
                    torch.cuda.synchronize()
                    finite = bool(torch.isfinite(result).all())
                    horizon_ref=ref_one if one_step else ref_dp if dp_cache else ref
                    horizon=int(policy.config.n_action_steps)
                    if horizon_slice:
                        assert 0<horizon<=horizon_ref.shape[1] and result.shape[1]==horizon
                        prefix_delta=(result.float()-horizon_ref[:,:horizon].float()).abs()
                        error=float(prefix_delta.max())
                        passed=finite and error<=0.03
                        record["first_observation_check"]={"shape":list(result.shape),
                            "reference_shape":list(horizon_ref.shape),
                            "comparison":"executed_action_prefix_only",
                            "max_abs":error,"finite":finite,"threshold":0.03,"pass":passed}
                        record["executed_horizon_check"]={"n_action_steps":horizon,
                            "model_chunk_size":int(policy.model.config.chunk_size),
                            "computed_action_tokens":int(result.shape[1]),
                            "reference_chunk_size":int(horizon_ref.shape[1]),
                            "max_abs":error,"unexecuted_tail_computed":False,
                            "full_chunk_max_abs":None,"threshold":0.03,"pass":passed,
                            "comparison":"same_full_solver_executed_prefix"}
                    else:
                        error = float((result.float() - ref.float()).abs().max().item())
                        passed = result.shape == ref.shape and finite and error <= 0.03
                        record["first_observation_check"] = {"shape": list(result.shape),
                            "max_abs": error, "finite": finite, "threshold": 0.03, "pass": passed}
                        assert 0<horizon<=result.shape[1] and horizon_ref.shape==result.shape
                        delta=(result.float()-horizon_ref.float()).abs()
                        executed_error=float(delta[:,:horizon].max())
                        record["executed_horizon_check"]={"n_action_steps":horizon,
                            "chunk_size":int(result.shape[1]),
                            "max_abs":executed_error,
                            "unexecuted_tail_max_abs":float(delta[:,horizon:].max()) if horizon<result.shape[1] else None,
                            "full_chunk_max_abs":float(delta.max()),
                            "threshold":.03,"pass":finite and executed_error<=.03,
                            "comparison":"same_step" if one_step else "same_schedule" if dp_cache else "original_full_solver"}

                    if diagnose:
                        result_first=result.detach().clone()
                        torch.compiler.cudagraph_mark_step_begin()
                        result_repeat=run_chunk(dict(batch),noise=noise,**kw).detach().clone()
                        diag=record["gate_diagnostic"]
                        diag["compiled_repeat_error"]=float((result_first.float()-result_repeat.float()).abs().max())
                        diag["compiled_repeat_reference_error"]=float((result_repeat.float()-(ref[:,:horizon] if horizon_slice else ref).float()).abs().max())
                        diag["noise_changed_after_compile"]=float((noise.detach().cpu()-snap_noise).abs().max())
                        diag["input_changes"]={k:float((batch[k].detach().cpu().float()-v.float()).abs().max())
                            for k,v in snapshot.items() if torch.is_tensor(v) and torch.is_tensor(batch.get(k)) and v.shape==batch[k].shape and v.numel()}
                        OUT.mkdir(parents=True,exist_ok=True)
                        torch.save({"batch":snapshot,"noise":snap_noise,"eager":ref.cpu(),"eager_repeat":ref_repeat.cpu(),
                                    "compiled_first":result_first.cpu(),"compiled_repeat":result_repeat.cpu(),
                                    "task_id":record["task_id"],"seed":record["seed"]},OUT/"gate_diagnostic.pt")
                        print("GATE_DIAGNOSTIC",json.dumps(diag),flush=True)
                    if one_step:
                        err_one = float((result.float()-ref_one.float()).abs().max().item())
                        record["same_step_compiler_check"]={"max_abs":err_one,"threshold":0.03,"pass":finite and err_one<=0.03}
                        if not finite or err_one>0.03: raise RuntimeError(f"single-step compiler gate failed: {err_one}")
                    if dp_cache:
                        err_dp=float((result.float()-ref_dp.float()).abs().max())
                        record["same_schedule_compiler_check"]={"max_abs":err_dp,"threshold":.03,"pass":finite and err_dp<=.03}
                        if not finite: raise RuntimeError("nonfinite compiled DP-Cache output")
                    record["install_and_first_call_s"] = time.perf_counter()-t0
                    record["installed_passes"] = report.get("passes", [])
                    save()
                    if not passed and (not record["diagnostic_allow_gate_failure"] or not finite):
                        raise RuntimeError(f"LIBERO first-observation numerical gate failed: {error}")
                    # Exclude setup and first-call compilation from steady-state latency.
                    for _ in range(3):
                        torch.compiler.cudagraph_mark_step_begin()
                        run_chunk(dict(batch), noise=noise, **kw)
                    torch.cuda.synchronize()
                    installed = True
                    setup_pause_s += time.perf_counter() - setup_start
                finally:
                    policy._get_action_chunk = chunk
            if not eager_backend:
                torch.compiler.cudagraph_mark_step_begin()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            out = run_chunk(batch, noise=noise, **kw)
            end.record()
            torch.cuda.synchronize()
            record["latency_ms"].append(start.elapsed_time(end))
            return out

    policy._get_action_chunk = chunk
    return policy


# Use the actual upstream rendering callback; record one timestamp per frame.
# Exclude only the measured one-time warmup / compilation interval.
# Timing retains simulation, rendering, preprocessing and inference overhead.
rollout_orig = ev.rollout
def timed_rollout(*args, **kwargs):
    global setup_pause_s
    callback = kwargs.get("render_callback")
    stamps = []
    start = time.perf_counter()
    pause_at_start = setup_pause_s
    try:
        env = kwargs.get("env")
        record["task_description"] = str(env.call("task_description")[0])
    except Exception:
        pass
    if callback is not None:
        def timed_render(env):
            callback(env)
            stamps.append(time.perf_counter() - start - (setup_pause_s - pause_at_start))
        kwargs["render_callback"] = timed_render
    result = rollout_orig(*args, **kwargs)
    elapsed = time.perf_counter() - start - (setup_pause_s - pause_at_start)
    # Only evaluate a single environment and one episode per process.
    record["rollout"] = {
        "frame_time_s": [max(0.0, t-stamps[0]) for t in stamps] if stamps else [],
        "wall_s": max(0.0, elapsed-(stamps[0] if stamps else 0.0)),
        "steps": int(result["done"].shape[1]),
        "success": bool(result["success"][0].any().item()),
        "excluded_setup_s": setup_pause_s - pause_at_start,
        "excluded_calibration_io": ARM == "eager",
    }
    save()
    return result

if __name__ == "__main__":
    if ARM not in {"eager", "exact", "fixed_matched", "specialized", "specialized_grouped","fast_exact","fast_fixed_matched","fast_hold_best_matched","fast_linear_best_matched","fast_specialized","fast_fewer_euler","fast_one_step","eager_one_step","fast_native","fast_promote","fast_licm","fast_bridge_gqa","fast_bridge_gqa_abi","fast_one_step_licm","fast_raw","fast_one_step_raw","fast_camera","fast_camera_native","fast_arch_plan","fast_one_step_arch_plan","eager_dp_cache","fast_dp_cache_native","fast_dp_cache_arch","fast_request_region","fast_request_exact","fast_executed_horizon","best_plan"}:
        raise ValueError(ARM)
    print("GPU:", torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0), flush=True)
    assert torch.cuda.is_available() and "5090" in torch.cuda.get_device_name(0)
    ev.make_policy = make_policy
    ev.rollout = timed_rollout
    try:
        ev.main()
        if video_errors or not list((OUT / "videos").rglob("eval_episode_0.mp4")):
            raise RuntimeError("Actual video encoding failed: " + repr(video_errors))
        record["evaluation_completed"] = True
    except BaseException as exc:
        record["error"] = repr(exc)
        raise
    finally:
        if cleanup is not None:
            cleanup()
        save()
