"""Phase VI Task 22: cross-camera vision batching (plan axis
``vision_batch_cameras``).

Mechanism
---------
``VLAFlowMatching.embed_prefix`` loops over the camera images and calls
``vlm_with_expert.embed_image`` once per camera. With vision=cg_consolidated
each of those calls replays the same captured vision-body region: for the
3-camera benchmark workload that is 3 sequential vision calls per predict —
3 eager patch-embed convs and 3 CG replays at M=256 patches each. The
Task-22a microbenchmark (job 29381) shows the MLP GEMMs at M=256 run ~1.54x
less efficiently per row than one M=768 call (3x55.2us -> 107.7us = 35%
reduction on the fc1+fc2 pair; wave quantization: ~96 blocks on 170 SMs at
M=256 vs 288 at M=768).

This module rebinds ``model.embed_prefix`` to a thin wrapper that:
  1. stacks all camera images into ONE tensor and makes ONE ``embed_image``
     call (batched conv + one captured-region replay at the batched shape);
  2. swaps ``vlm_with_expert.embed_image`` for an iterator handing out the
     precomputed per-camera slices IN ORDER, so the ORIGINAL embed_prefix
     body runs verbatim (embedding scaling, mask assembly, special tokens,
     prefix padding — zero duplication, zero semantics drift);
  3. restores the original ``embed_image`` in a finally block (the swap is
     transient; the only persistent patch is the embed_prefix rebind, which
     execute_plan's existing rollback restores).

Preconditions (checked at install; skips with a report reason otherwise):
  * ``vlm_with_expert.embed_image`` exists;
  * the prefill scope does not compile/replace embed_prefix itself
    (scope in {embed, full, embed_export} — dynamo would guard-fail on the
    per-call embed_image swap; the current best system uses scope=prefill,
    which leaves embed_prefix eager and is unaffected).
At runtime, non-batchable inputs (single image, non-uniform shapes) fall
back to the original per-image path.

Numerics note
-------------
The batched GEMMs use a different tiling than the per-camera calls, so bf16
rounding differs — outputs are NOT bit-identical to the unbatched system.
The usual output-difference convention applies (gate: obs-A max_abs < 0.03,
recorded, not assumed).
"""
from __future__ import annotations

import torch

# Prefill scopes that compile or replace embed_prefix itself: the per-call
# embed_image swap would invalidate dynamo guards on every predict.
_SCOPE_CONFLICTS = ("embed", "full", "embed_export")


def install_vision_batching(model, report, prefill_scope=None):
    """Rebind ``model.embed_prefix`` to the cross-camera batched variant.

    Returns ``(installed: bool, reason: str)``. The install is idempotent
    with respect to rollback: execute_plan's existing
    ``model.embed_prefix = orig_embed`` restore covers this rebind.
    """
    if prefill_scope in _SCOPE_CONFLICTS:
        reason = (f"prefill scope '{prefill_scope}' compiles/replaces "
                  "embed_prefix itself; vision batching skipped (dynamo "
                  "guard-fail on the per-call embed_image swap)")
        report["vision_batch"] = {"installed": False, "reason": reason}
        return False, reason

    ve = getattr(model, "vlm_with_expert", None)
    if ve is None or not hasattr(ve, "embed_image"):
        reason = "vlm_with_expert.embed_image not found"
        report["vision_batch"] = {"installed": False, "reason": reason}
        return False, reason

    embed_orig = model.embed_prefix          # bound method, pre-rebind

    def batched_embed_prefix(images, img_masks, lang_tokens, lang_masks,
                             state=None, **kw):
        we = model.vlm_with_expert
        n = len(images)
        batched = (n >= 2
                   and all(img.dim() == 4 and img.shape == images[0].shape
                           for img in images)
                   and not getattr(we, "_flowspec_vision_batch_active", False))
        if not batched:
            # original behavior (single image / non-uniform shapes)
            return embed_orig(images, img_masks, lang_tokens, lang_masks,
                              state=state, **kw)
        # ONE batched vision call for all cameras (conv + captured region).
        # images are [B, C, H, W] each -> cat gives [n*B, C, H, W].
        stacked = torch.cat(list(images))
        all_emb = we.embed_image(stacked)                 # [n*B, T, D]
        b = images[0].shape[0]
        slices = list(all_emb.reshape(n, b, *all_emb.shape[1:]).unbind(0))
        it = iter(slices)

        real_embed_image = we.embed_image

        def precomputed_embed_image(img):
            # cameras are consumed in order by the original loop body; a
            # different call count raises StopIteration (fail loud — the
            # silent-skip lesson), never a wrong result.
            return next(it)

        we.embed_image = precomputed_embed_image
        we._flowspec_vision_batch_active = True
        try:
            return embed_orig(images, img_masks, lang_tokens, lang_masks,
                              state=state, **kw)
        finally:
            we.embed_image = real_embed_image
            we._flowspec_vision_batch_active = False

    model.embed_prefix = batched_embed_prefix
    report["vision_batch"] = {
        "installed": True,
        "mechanism": ("cross-camera batching: one batched embed_image call + "
                      "precomputed-slice swap; original embed_prefix body "
                      "runs verbatim"),
        "numerics": ("batched GEMM tiling differs from per-camera calls — "
                     "NOT bit-identical; output-difference gate applies"),
    }
    return True, "installed"


__all__ = ["install_vision_batching"]