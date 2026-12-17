"""FlowSpec P2 · Denoise CUDA-Graph scope: per-unit / grouped / full-loop.

The denoise region is the euler loop (lerobot flow_matching.euler_integrate),
which calls a fixed ``denoise_fn(x_t, time_tensor)`` (capturing the prefix
pads + past_key_values) ``num_steps`` times. We monkeypatch
``modeling_smolvla.euler_integrate`` with a compiled *chunk* loop:

  - granularity=1  (per-unit): each step is one compiled unit  (10 replays);
  - granularity=G  (grouped):  G consecutive steps in one unit (num_steps/G);
  - granularity=10 (full-loop): the whole 10-step loop is ONE graph.

The chunk reproduces euler_integrate's timestep schedule *exactly*
(noise_at_one: time_k = 1 + k*dt, dt = -1/num_steps) and calls the same
denoise_fn, so the math is unchanged. For RTC/time-grid/hard-prefix/step-aware
calls it falls back to the original euler_integrate verbatim.
"""
from __future__ import annotations
import inspect
import torch


def _prepare_explicit_solver_context(denoise_fn):
    """Move SmolVLA request-dependent LICM inputs outside the captured loop."""
    try:
        nonlocals = inspect.getclosurevars(denoise_fn).nonlocals
    except (TypeError, ValueError):
        return None
    prefix_pad_masks = nonlocals.get("prefix_pad_masks")
    past_key_values = nonlocals.get("past_key_values")
    if prefix_pad_masks is None or past_key_values is None:
        return None
    for owner in nonlocals.values():
        step = getattr(owner, "denoise_step", None)
        prepare = getattr(step, "_flowspec_prepare_solver_context", None)
        compiled_step = getattr(step, "_flowspec_compiled_solver_step", None)
        if callable(prepare) and callable(compiled_step):
            # The preheader performs all Python cache identity checks and
            # projection hoists before torch.compile sees the solver body.
            return compiled_step, tuple(prepare(prefix_pad_masks, past_key_values))
    return None


try:
    import lerobot.policies.smolvla.modeling_smolvla as _ms
    from lerobot.policies.common.flow_matching import FlowConvention
    _HAS = True
except Exception:
    _ms, FlowConvention = None, None
    _HAS = False


def install_chunk_euler(denoise_mode, granularity):
    """Patch euler_integrate to a compiled G-step chunk loop. Returns uninstall."""
    if not _HAS:
        raise RuntimeError("lerobot not importable")
    orig = _ms.euler_integrate
    # AEEF installs its projection/Euler descriptor on the original integrator.
    # Carry that descriptor into the compiled chunk so the Triton epilogue is
    # captured by the same full-loop CUDA graph instead of launching eagerly.
    action_head = getattr(orig, "_flowspec_action_head_euler", None)
    if action_head is not None and action_head.get("op") is None:
        raise RuntimeError(
            "full-loop AEEF requires torch.library.custom_op support"
        )
    schedule_cache = {}
    full_loop_graph_cache = {}

    def compiled_euler(*args, **kwargs):
        denoise_fn = args[0]; noise = args[1]
        num_steps = args[2] if len(args) > 2 else kwargs.get("num_steps")
        conv = kwargs.get("convention", FlowConvention.NOISE_AT_ONE)
        processor = kwargs.get("rtc_processor")
        rtc_debug = bool(
            processor is not None
            and callable(getattr(processor, "is_debug_enabled", None))
            and processor.is_debug_enabled()
        )
        # Fallback for any non-plain path (RTC guidance, time grid, scale, prefix, step-aware).
        if (kwargs.get("rtc_enabled") or rtc_debug
                or kwargs.get("time_grid") is not None
                or kwargs.get("velocity_scale") is not None
                or kwargs.get("hard_prefix") is not None
                or kwargs.get("hard_prefix_mask") is not None
                or kwargs.get("inference_delay") is not None
                or kwargs.get("prev_chunk_left_over") is not None
                or kwargs.get("execution_horizon") is not None
                or kwargs.get("step_aware")):
            return orig(*args, **kwargs)
        bsize = int(noise.shape[0]); device = noise.device
        steps = int(num_steps)
        noise_at_one = conv is FlowConvention.NOISE_AT_ONE
        uniform_dt = (-1.0 if noise_at_one else 1.0) / steps
        G = max(1, min(int(granularity), steps))
        prepared = _prepare_explicit_solver_context(denoise_fn)
        prepared_step, solver_context = (
            prepared if prepared is not None else (None, ())
        )
        # The VLA schedule is fixed and batch-shared; one device tensor replaces
        # one torch.full launch per Euler step.
        schedule_key = (str(device), steps, noise_at_one)
        times = schedule_cache.get(schedule_key)
        if times is None:
            times = torch.tensor(
                [(1.0 + k * uniform_dt) if noise_at_one else (k * uniform_dt)
                 for k in range(steps)],
                dtype=torch.float32,
                device=device,
            )
            schedule_cache[schedule_key] = times

        def make_chunk(start):
            def chunk(x_t, *context):
                for k in range(start, min(start + G, steps)):
                    tt = times[k].expand(bsize)
                    hidden_or_velocity = (
                        prepared_step(x_t, tt, *context)
                        if prepared_step is not None else denoise_fn(x_t, tt)
                    )
                    if action_head is not None:
                        if not noise_at_one:
                            raise RuntimeError("AEEF requires NOISE_AT_ONE convention")
                        x_t = action_head["op"](
                            hidden_or_velocity, x_t,
                            action_head["weight"], action_head["bias"],
                            uniform_dt,
                        )
                    else:
                        x_t = x_t + uniform_dt * hidden_or_velocity
                return x_t
            return chunk

        # For a true full-loop VLA solver, capture the Python Euler loop once
        # with request-dependent LICM tensors as explicit static-buffer inputs.
        # This avoids asking Dynamo to trace the stateful torch.export GraphModule
        # (which PyTorch deliberately marks as non-traceable), while retaining
        # one replayable CUDA graph for all ten solver steps and the fused head.
        if (
            G >= steps
            and prepared_step is not None
            and noise.is_cuda
            and torch.cuda.is_available()
            and all(torch.is_tensor(x) for x in solver_context)
        ):
            def tensor_sig(x):
                return (
                    tuple(x.shape), str(x.dtype), str(x.device), tuple(x.stride())
                )

            cache_key = (
                tensor_sig(noise),
                tuple(tensor_sig(x) for x in solver_context),
                steps,
                noise_at_one,
                action_head is not None,
            )
            entry = full_loop_graph_cache.get(cache_key)
            if entry is None:
                static_noise = torch.empty_like(noise)
                static_context = tuple(torch.empty_like(x) for x in solver_context)
                static_noise.copy_(noise)
                for dst, src in zip(static_context, solver_context):
                    dst.copy_(src)

                full_loop = make_chunk(0)
                current_stream = torch.cuda.current_stream(device=device)
                warmup_stream = torch.cuda.Stream(device=device)
                warmup_stream.wait_stream(current_stream)
                with torch.cuda.stream(warmup_stream):
                    for _ in range(3):
                        full_loop(static_noise, *static_context)
                current_stream.wait_stream(warmup_stream)
                torch.cuda.synchronize(device)

                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=current_stream):
                    graph_output = full_loop(static_noise, *static_context)
                entry = {
                    "graph": graph,
                    "noise": static_noise,
                    "context": static_context,
                    "output": graph_output,
                }
                full_loop_graph_cache[cache_key] = entry

            entry["noise"].copy_(noise)
            for dst, src in zip(entry["context"], solver_context):
                dst.copy_(src)
            entry["graph"].replay()
            return entry["output"].clone()

        compiled = {}
        x_t = noise
        for start in range(0, num_steps, G):
            if start not in compiled:
                # The primary full-loop candidate must be one graph, not a
                # silently segmented Dynamo program. Graph breaks are compile
                # errors and therefore cannot masquerade as full-loop capture.
                compiled[start] = torch.compile(
                    make_chunk(start),
                    mode=denoise_mode,
                    fullgraph=(G >= steps),
                )
            x_t = compiled[start](x_t, *solver_context)
        return x_t

    _ms.euler_integrate = compiled_euler

    def uninstall():
        _ms.euler_integrate = orig
    return uninstall
