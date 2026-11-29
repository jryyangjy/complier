"""FlowSpec Pass: Static Cache / IR Functionalization (Core Task 1).

Replaces LeRobot's `transformers.DynamicCache` (used by SmolVLA's denoising loop)
with a *static-buffer* drop-in. The official denoise path does, every step:
    key, value = past_key_values.update(k, v, layer_idx)   # torch.cat resize
    ...
    for layer in past_key_values.layers:
        layer.crop(prefix_len - layer.get_seq_length())     # data-dependent shape
That in-place, data-dependent resize/crop is precisely what breaks CUDA-graph
capture. Our cache keeps the SAME values and the SAME public API, but:
  * K/V live in a pre-allocated fixed buffer (grown only during warm-up),
  * `update` writes a fixed slice (no torch.cat),
  * `crop`/`get_seq_length` move a Python length pointer (no tensor op, no
    data-dependent GPU shape).
So the denoise step becomes a pure function of (static prefix KV, suffix, x_t,
timestep) with constant shapes -> exportable + CUDA-graph-capturable.

Numerics are identical to DynamicCache (same K/V values, same returned views).

Usage:
    from ai_compiler.passes.static_cache import install_static_cache, uninstall_static_cache
    uninstall = install_static_cache(num_layers=model.config.num_vlm_layers)
    ... run inference ...
    uninstall()
"""
from __future__ import annotations
import torch


class _BufferPool:
    """Holds per-layer K/V buffers; grows once (warm-up), then is static."""
    def __init__(self):
        self._k: dict[int, torch.Tensor] = {}
        self._v: dict[int, torch.Tensor] = {}

    def get(self, li, device, dtype, min_len=0):
        bk, bv = self._k.get(li), self._v.get(li)
        if bk is None or bk.shape[-2] < min_len:
            # allocate / grow to (B, H, max(old, min_len), D)
            B, H, _, D = (bk.shape if bk is not None else (0, 0, 0, 0))
            # infer B,H,D from a real buffer if present, else from next write
            new_len = max(min_len, bk.shape[-2] if bk is not None else 0)
            if bk is None:
                # can't know B,H,D yet; caller passes a tensor to size from
                raise RuntimeError("pool.get must be called after an update has B,H,D")
            bk2 = bk.new_empty(B, H, new_len, D)
            bk2[:, :, :bk.shape[-2]] = bk
            bv2 = bv.new_empty(B, H, new_len, D)
            bv2[:, :, :bv.shape[-2]] = bv
            self._k[li], self._v[li] = bk2, bv2
            bk, bv = bk2, bv2
        return bk, bv

    def init_from(self, li, k, v):
        """Allocate from the first real update (fixes B,H,D)."""
        if li not in self._k:
            self._k[li] = k.contiguous().clone()
            self._v[li] = v.contiguous().clone()


class _StaticLayer:
    __slots__ = ("_pool", "li", "_len")
    def __init__(self, pool, li):
        self._pool = pool
        self.li = li
        self._len = 0

    @property
    def keys(self):
        bk, bv = self._pool._k[self.li], self._pool._v[self.li]
        return bk[:, :, :self._len]

    @property
    def values(self):
        bk, bv = self._pool._k[self.li], self._pool._v[self.li]
        return bv[:, :, :self._len]

    def update(self, k, v):
        # k, v: [B, H, seq, D]
        self._pool.init_from(self.li, k, v)
        need = self._len + k.shape[-2]
        bk, bv = self._pool.get(self.li, k.device, k.dtype, min_len=need)
        bk[:, :, self._len:need] = k
        bv[:, :, self._len:need] = v
        self._len = need
        return bk[:, :, :self._len], bv[:, :, :self._len]

    def get_seq_length(self):
        return self._len

    def crop(self, n):
        # Match DynamicCache: positive is an error, 0 is a no-op (cross-attn layers
        # that never appended report crop(0)), negative removes tokens from the end.
        if n > 0:
            raise ValueError(f"crop expects a non-positive value, got {n}")
        self._len += n

    def reset(self):
        self._len = 0


class StaticCache:
    """Drop-in for transformers.DynamicCache backed by a fixed buffer pool."""
    def __init__(self, num_layers, pool):
        self._pool = pool
        self.layers = [_StaticLayer(pool, i) for i in range(num_layers)]

    def update(self, k, v, layer_idx):
        return self.layers[layer_idx].update(k, v)

    def get_seq_length(self):
        return max((l.get_seq_length() for l in self.layers), default=0)

    def reset(self):
        for l in self.layers:
            l.reset()


class _Installer:
    def __init__(self, num_layers):
        self.num_layers = num_layers
        self._mod = None
        self._orig = None
        self.pool = _BufferPool()

    def install(self):
        import smolvlm_with_expert  # noqa
        return self
    def _install(self, smolvlm_with_expert_mod):
        self._mod = smolvlm_with_expert_mod
        self._orig = smolvlm_with_expert_mod.DynamicCache
        pool, n = self.pool, self.num_layers
        def _factory(*a, **kw):
            return StaticCache(n, pool)
        smolvlm_with_expert_mod.DynamicCache = _factory
    def uninstall(self):
        if self._mod is not None:
            self._mod.DynamicCache = self._orig
            self._mod = None


def install_static_cache(num_layers):
    """Patch smolvlm_with_expert.DynamicCache -> StaticCache factory.

    Returns (installer, uninstall_fn). Call uninstall_fn() to restore.
    The buffer pool persists across calls, so buffers stabilize after the first
    (warm-up) inference and are reused -> CUDA-graph-stable.
    """
    import importlib
    mod = importlib.import_module("lerobot.policies.smolvla.smolvlm_with_expert")
    inst = _Installer(num_layers)
    inst._install(mod)
    def _uninstall():
        inst.uninstall()
    return inst, _uninstall
