"""FlowSpec Pass: Static Cache / IR Functionalization (Core Task 1).

Replaces LeRobot's `transformers.DynamicCache` (used by SmolVLA's denoising
loop) with an *immutable-prefix + explicit-tensor* drop-in. The official path
mutates the cache in place every step (torch.cat resize + data-dependent
crop); that in-place, shape-varying mutation is what breaks CUDA-graph capture
(inductor reports "mutated inputs" and fails to record the graph).

Our cache keeps the SAME values and the SAME public API, but:
  * the per-layer PREFIX K/V is stored once (from prefill) and treated as an
    immutable input,
  * `update()` returns `[prefix ; suffix]` as a FRESH tensor via torch.cat with
    a constant shape (no in-place write to a shared buffer, no shape that varies
    from tensor data),
  * `crop()`/`get_seq_length()` are pure bookkeeping (no tensor op).
So the denoise step becomes a pure function of (immutable prefix KV, suffix, x_t,
timestep) with constant shapes and no mutated inputs -> exportable + CUDA-graph
capturable. Numerics are identical to DynamicCache (same K/V values).

Usage:
    from ai_compiler.passes.static_cache import install_static_cache
    _inst, uninstall = install_static_cache(num_layers=model.config.num_vlm_layers)
    ... run inference ...; uninstall()
"""
from __future__ import annotations
import torch


class _StaticLayer:
    __slots__ = ("_prefix_k", "_prefix_v")
    def __init__(self):
        self._prefix_k = None  # [B, H, prefix_len, D], immutable
        self._prefix_v = None

    @property
    def keys(self):
        # cross-attention layers read back the immutable VLM prefix K/V
        return self._prefix_k

    @property
    def values(self):
        return self._prefix_v

    def update(self, k, v):
        # k, v: [B, H, seq, D]
        if self._prefix_k is None:
            # prefill (once per request): store the prefix as an immutable input
            self._prefix_k = k.detach()
            self._prefix_v = v.detach()
            return k, v
        # denoise step: build [prefix ; suffix] as a fresh, constant-shape tensor
        return torch.cat([self._prefix_k, k], dim=2), torch.cat([self._prefix_v, v], dim=2)

    def get_seq_length(self):
        return self._prefix_k.shape[-2] if self._prefix_k is not None else 0

    def crop(self, n):
        # bookkeeping only: the prefix is immutable, nothing to restore.
        if n > 0:
            raise ValueError(f"crop expects a non-positive value, got {n}")

    def reset(self):
        self._prefix_k = None
        self._prefix_v = None


class StaticCache:
    """Drop-in for transformers.DynamicCache (immutable-prefix, no mutation)."""
    def __init__(self, num_layers):
        self.layers = [_StaticLayer() for _ in range(num_layers)]

    def update(self, k, v, layer_idx):
        return self.layers[layer_idx].update(k, v)

    def get_seq_length(self):
        return max((l.get_seq_length() for l in self.layers), default=0)

    def reset(self):
        for l in self.layers:
            l.reset()


def install_static_cache(num_layers):
    """Patch smolvlm_with_expert.DynamicCache -> StaticCache factory.

    Returns (unused_inst, uninstall_fn). Each prefill builds a fresh cache and
    (re)derives the immutable prefix from the current input — so different
    observation requests always recompute their own prefix (no stale reuse).
    """
    import importlib
    mod = importlib.import_module("lerobot.policies.smolvla.smolvlm_with_expert")
    orig = mod.DynamicCache
    mod.DynamicCache = lambda *a, **kw: StaticCache(num_layers)
    def _uninstall():
        mod.DynamicCache = orig
    return None, _uninstall
