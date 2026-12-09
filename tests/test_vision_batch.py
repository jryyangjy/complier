"""CPU-only regression tests for the Task-22 cross-camera vision-batching
wrapper (ai_compiler/vision_batch.py). The wrapper's contract:

  1. >=2 uniform-shape images  -> ONE batched embed_image call on the stacked
     tensor; the original embed_prefix body runs verbatim over precomputed
     per-camera slices (values identical to the per-image path for any
     row-independent embed_image);
  2. 1 image / non-uniform shapes -> original per-image behavior;
  3. embed_image is ALWAYS restored after the call (transient swap);
  4. conflicting prefill scopes refuse the install (report reason);
  5. an embed_prefix that consumes embed_image a different number of times
     fails loud (StopIteration) — never a wrong result (silent-skip lesson).

The real-module/GPU verification lives in benchmarks/task22_visionbatch_e2e.py
(paired benchmark on the 3-camera SmolVLA workload)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from ai_compiler.vision_batch import install_vision_batching


class _FakeVE:
    """vlm_with_expert stand-in. embed_image is row-independent (mean over
    the flattened image), so batched and per-image calls give identical
    per-row values — the test can then demand exact equality."""

    def __init__(self):
        self.calls = []          # shapes seen by embed_image

    def embed_image(self, img):
        self.calls.append(tuple(img.shape))
        b = img.shape[0]
        v = img.reshape(b, -1).float().mean(dim=1)      # [b]
        return v.view(b, 1, 1).expand(b, 2, 4).clone()  # [b, 2, 4]


class _FakeModel:
    def __init__(self, extra_embed_image_calls=0):
        self.vlm_with_expert = _FakeVE()
        self._extra = extra_embed_image_calls

    def embed_prefix(self, images, img_masks, lang_tokens, lang_masks,
                     state=None):
        # mirrors the real loop: ONE embed_image call per camera, in order
        embs = []
        for img in images:
            embs.append(self.vlm_with_expert.embed_image(img))
            for _ in range(self._extra):
                embs.append(self.vlm_with_expert.embed_image(img))
        return torch.cat(embs, dim=1)


def _images(n, shape=(1, 3, 8, 8)):
    return [torch.randn(*shape) for _ in range(n)]


def test_batched_path_single_call_and_exact_values():
    m = _FakeModel()
    rep = {}
    ok, _ = install_vision_batching(m, rep, prefill_scope="prefill")
    assert ok and rep["vision_batch"]["installed"] is True
    imgs = _images(3)
    ve = m.vlm_with_expert
    out = m.embed_prefix(imgs, [None] * 3, None, None, state=None)
    # exactly ONE embed_image call, on the stacked [n*B, ...] tensor
    assert ve.calls == [(3, 3, 8, 8)], ve.calls
    # values identical to the per-image reference (row-independent embed)
    ref = _FakeModel()
    ref_out = ref.embed_prefix(imgs, [None] * 3, None, None, state=None)
    assert torch.equal(out, ref_out)
    # per-cam [1,2,4] concatenated along the sequence dim -> [1, 6, 4]
    assert out.shape == (1, 6, 4), out.shape
    # transient swap fully rolled back
    assert not hasattr(ve, "_flowspec_vision_batch_active") or \
        ve._flowspec_vision_batch_active is False
    # bound method restored (compare __func__: bound-method objects are
    # recreated on every attribute access, so `is` on them is meaningless)
    assert ve.embed_image.__func__ is _FakeVE.embed_image


def test_single_image_falls_back():
    m = _FakeModel()
    rep = {}
    install_vision_batching(m, rep, prefill_scope="prefill")
    ve = m.vlm_with_expert
    imgs = _images(1)
    out = m.embed_prefix(imgs, [None], None, None, state=None)
    assert ve.calls == [(1, 3, 8, 8)], ve.calls   # per-image path, no stacking
    ref = _FakeModel()
    assert torch.equal(out, ref.embed_prefix(imgs, [None], None, None))


def test_non_uniform_shapes_fall_back():
    m = _FakeModel()
    install_vision_batching(m, {}, prefill_scope="prefill")
    ve = m.vlm_with_expert
    imgs = [torch.randn(1, 3, 8, 8), torch.randn(1, 3, 16, 16)]
    m.embed_prefix(imgs, [None, None], None, None, state=None)
    assert ve.calls == [(1, 3, 8, 8), (1, 3, 16, 16)], ve.calls


def test_conflicting_scope_refuses_install():
    m = _FakeModel()
    rep = {}
    for scope in ("embed", "full", "embed_export"):
        ok, reason = install_vision_batching(m, rep, prefill_scope=scope)
        assert not ok and "scope" in reason
        assert rep["vision_batch"]["installed"] is False
    orig = m.embed_prefix
    # untouched: still the original function (bound-method objects are
    # recreated per access — compare __func__)
    assert m.embed_prefix.__func__ is orig.__func__


def test_extra_consumption_fails_loud():
    # a (buggy) embed_prefix consuming embed_image 2x per camera must raise,
    # not silently return wrong results — and the swap must still roll back.
    m = _FakeModel(extra_embed_image_calls=1)
    install_vision_batching(m, {}, prefill_scope="prefill")
    ve = m.vlm_with_expert
    try:
        m.embed_prefix(_images(2), [None, None], None, None, state=None)
        raised = False
    except StopIteration:
        raised = True
    assert raised, "extra embed_image consumption must fail loud"
    assert ve.embed_image.__func__ is _FakeVE.embed_image  # restored


def test_rollback_restores_original():
    m = _FakeModel()
    orig = m.embed_prefix          # bound method
    install_vision_batching(m, {}, prefill_scope="prefill")
    # rebound to the wrapper closure (a plain function, not the bound method)
    assert m.embed_prefix is not orig
    assert m.embed_prefix.__name__ == "batched_embed_prefix"
    m.embed_prefix = orig          # execute_plan's _rollback does exactly this
    ve = m.vlm_with_expert
    m.embed_prefix(_images(2), [None, None], None, None, state=None)
    assert ve.calls == [(1, 3, 8, 8), (1, 3, 8, 8)], ve.calls


if __name__ == "__main__":
    fails = 0
    names = ["test_batched_path_single_call_and_exact_values",
             "test_single_image_falls_back",
             "test_non_uniform_shapes_fall_back",
             "test_conflicting_scope_refuses_install",
             "test_extra_consumption_fails_loud",
             "test_rollback_restores_original"]
    for name in names:
        try:
            globals()[name](); print("PASS", name)
        except Exception as e:
            fails += 1; print("FAIL", name, "->", repr(e))
    print(f"\n{len(names) - fails}/{len(names)} passed")
    sys.exit(1 if fails else 0)