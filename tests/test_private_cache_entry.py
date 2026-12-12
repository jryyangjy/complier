"""CPU-only unit tests for Task 25z48 (§10.88): the unified-entry private
inductor cache enforcement (_ensure_private_inductor_cache in
ai_compiler.compiler). The helper is stdlib+torch-import only (no GPU),
so it runs on the login node. Tests save/restore the process env and the
module global; created temp dirs are removed."""
import importlib
import os
import shutil
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ai_compiler.compiler as comp
from ai_compiler.plan import CompilePlan


def _pin_plan():
    d = CompilePlan().to_dict()
    d["autotune_pin"] = "results/fake_table.json"
    d["denoise"]["mode"] = "max-autotune"
    return CompilePlan.from_dict(d)


def _reset(env, owner=None):
    comp._PRIVATE_INDIR_OWNER = owner
    for k, v in env.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


class _PoolStub:
    def __init__(self, misses):
        self._m = misses

    def cache_info(self):
        class CI:
            pass
        ci = CI()
        ci.misses = self._m
        return ci


def test_non_pinned_plan_untouched():
    _reset({"TORCHINDUCTOR_CACHE_DIR": None, "FLOWSPEC_PIN_CACHE_BASE": None})
    p = CompilePlan()
    assert comp._ensure_private_inductor_cache(p, {}) is None
    assert "TORCHINDUCTOR_CACHE_DIR" not in os.environ
    assert comp._PRIVATE_INDIR_OWNER is None


def test_harness_convention_dir_accepted():
    _reset({"TORCHINDUCTOR_CACHE_DIR": "/tmp/flowspec_pin_ind_abc123",
            "FLOWSPEC_PIN_CACHE_BASE": None})
    r = comp._ensure_private_inductor_cache(_pin_plan(), {})
    assert r["private_dir"] == "/tmp/flowspec_pin_ind_abc123"
    assert "harness" in r["established_by"]
    assert os.environ["TORCHINDUCTOR_CACHE_DIR"] == "/tmp/flowspec_pin_ind_abc123"
    assert comp._PRIVATE_INDIR_OWNER == "/tmp/flowspec_pin_ind_abc123"
    # second call reuses (process-level idempotency)
    r2 = comp._ensure_private_inductor_cache(_pin_plan(), {})
    assert r2["private_dir"] == r["private_dir"]
    assert "earlier call" in r2["established_by"]


def test_entry_establishes_when_worker_absent():
    base = "/tmp"
    _reset({"TORCHINDUCTOR_CACHE_DIR": None,
            "FLOWSPEC_PIN_CACHE_BASE": base})
    import torch._inductor.async_compile as ac
    real = ac.AsyncCompile.process_pool
    ac.AsyncCompile.process_pool = _PoolStub(misses=0)
    try:
        r = comp._ensure_private_inductor_cache(_pin_plan(), {})
        assert r["ambient"] is None
        p = r["private_dir"]
        assert os.path.basename(p).startswith("flowspec_pin_ind_")
        assert os.path.isdir(p)
        assert os.environ["TORCHINDUCTOR_CACHE_DIR"] == p
        assert comp._PRIVATE_INDIR_OWNER == p
    finally:
        ac.AsyncCompile.process_pool = real
        shutil.rmtree(p, ignore_errors=True)
        _reset({"TORCHINDUCTOR_CACHE_DIR": None,
                "FLOWSPEC_PIN_CACHE_BASE": None})


def test_entry_raises_when_worker_exists():
    _reset({"TORCHINDUCTOR_CACHE_DIR": "/shared/ambient",
            "FLOWSPEC_PIN_CACHE_BASE": None})
    import torch._inductor.async_compile as ac
    real = ac.AsyncCompile.process_pool
    ac.AsyncCompile.process_pool = _PoolStub(misses=1)   # pool exists
    try:
        try:
            comp._ensure_private_inductor_cache(_pin_plan(), {})
            raise AssertionError("expected RuntimeError (worker exists)")
        except RuntimeError as e:
            assert "BEFORE the first" in str(e)
            assert "cannot reach existing workers" in str(e)
        # env NOT modified on the failure path
        assert os.environ["TORCHINDUCTOR_CACHE_DIR"] == "/shared/ambient"
        assert comp._PRIVATE_INDIR_OWNER is None
    finally:
        ac.AsyncCompile.process_pool = real


def test_ambient_dir_replaced_at_entry():
    # A custom non-convention dir with NO worker yet: entry replaces it
    # with a fresh private dir (the protocol requires FRESH per pinned
    # process; provenance recorded).
    _reset({"TORCHINDUCTOR_CACHE_DIR": "/custom/stable",
            "FLOWSPEC_PIN_CACHE_BASE": None})
    import torch._inductor.async_compile as ac
    real = ac.AsyncCompile.process_pool
    ac.AsyncCompile.process_pool = _PoolStub(misses=0)
    try:
        r = comp._ensure_private_inductor_cache(_pin_plan(), {})
        assert r["ambient"] == "/custom/stable"
        assert r["private_dir"] != "/custom/stable"
        assert os.path.basename(r["private_dir"]).startswith("flowspec_pin_ind_")
    finally:
        ac.AsyncCompile.process_pool = real
        shutil.rmtree(os.environ.get("TORCHINDUCTOR_CACHE_DIR", ""),
                      ignore_errors=True)
        _reset({"TORCHINDUCTOR_CACHE_DIR": None,
                "FLOWSPEC_PIN_CACHE_BASE": None})