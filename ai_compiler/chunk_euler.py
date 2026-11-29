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
import torch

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

    def compiled_euler(*args, **kwargs):
        denoise_fn = args[0]; noise = args[1]
        num_steps = args[2] if len(args) > 2 else kwargs.get("num_steps")
        conv = kwargs.get("convention", FlowConvention.NOISE_AT_ONE)
        # Fallback for any non-plain path (RTC guidance, time grid, scale, prefix, step-aware).
        if (kwargs.get("rtc_enabled")
                or (kwargs.get("rtc_processor") is not None
                    and kwargs["rtc_processor"].is_debug_enabled())
                or kwargs.get("time_grid") is not None
                or kwargs.get("velocity_scale") is not None
                or kwargs.get("hard_prefix") is not None
                or kwargs.get("step_aware")):
            return orig(*args, **kwargs)
        bsize = noise.shape[0]; device = noise.device
        noise_at_one = conv is FlowConvention.NOISE_AT_ONE
        uniform_dt = (-1.0 if noise_at_one else 1.0) / num_steps
        G = max(1, min(int(granularity), int(num_steps)))

        def make_chunk(start):
            def chunk(x_t):
                for k in range(start, min(start + G, num_steps)):
                    tv = (1.0 + k * uniform_dt) if noise_at_one else (k * uniform_dt)
                    tt = torch.full((bsize,), tv, dtype=torch.float32, device=device)
                    x_t = x_t + uniform_dt * denoise_fn(x_t, tt)
                return x_t
            return chunk

        compiled = {}
        x_t = noise
        for start in range(0, num_steps, G):
            if start not in compiled:
                compiled[start] = torch.compile(make_chunk(start), mode=denoise_mode)
            x_t = compiled[start](x_t)
        return x_t

    _ms.euler_integrate = compiled_euler

    def uninstall():
        _ms.euler_integrate = orig
    return uninstall
