"""CPU-only tests for Phase VIII §3 (§10.91): capture provenance recording
+ candidate legality checks (table_compatibility + the parse_plan
pre-check + PinPipeline provenance injection)."""
import json
import os
import sys
import tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ai_compiler import ai_strategy as ais
from ai_compiler.autotune_pin import capture_provenance, table_compatibility
from ai_compiler.plan import CompilePlan

PIN_FORMAT = "flowspec-autotune-pin-v1"


def _ma_plan():
    return CompilePlan.from_dict({
        "graph_passes": ["per_request_licm", "fuse_shared_input_linears"],
        "prefill": {"compile": True, "mode": "reduce-overhead",
                    "scope": "prefill", "vision": "cg_consolidated",
                    "kv_clone": False},
        "denoise": {"compile": True, "mode": "max-autotune",
                    "cudagraph": True, "granularity": 1,
                    "cudagraph_scope": "per-unit"},
        "cache": "static_cache", "mark_step_begin": True,
        "fp32_precision": "high", "vision_batch_cameras": True,
        "attention_qk_dtype": "bf16"})


def test_capture_provenance_records_all_axes():
    p = _ma_plan()
    prov = capture_provenance(p)
    assert prov["graph_passes"] == sorted(p.graph_passes)
    assert prov["fp32_precision"] == "high"
    assert prov["attention_qk_dtype"] == "bf16"
    assert prov["mark_step_begin"] is True
    assert prov["vision_batch_cameras"] is True
    assert prov["denoise"]["mode"] == "max-autotune"
    assert prov["denoise"]["cudagraph_scope"] == "per-unit"
    assert prov["prefill"]["kv_clone"] is False
    assert prov["prefill"]["vision"] == "cg_consolidated"
    assert prov["kernel_tier"] == "default"


def test_compat_fp32_mismatch_is_problem():
    p = _ma_plan()                       # fp32 high
    meta = {"torch": "999.0", "fp32_precision": "highest"}
    probs, _ = table_compatibility(meta, p)
    assert any("fp32_precision" in s for s in probs)
    assert any("torch" in s for s in probs)


def test_compat_fp32_match_no_problem():
    p = _ma_plan()
    meta = {"fp32_precision": "high"}
    probs, warns = table_compatibility(meta, p)
    assert not any("fp32_precision" in s for s in probs)


def test_compat_workload_mismatch():
    p = _ma_plan()
    meta = {"workload": "B=2"}
    probs, _ = table_compatibility(meta, p, batch=1)
    assert any("workload" in s for s in probs)
    probs, _ = table_compatibility(meta, p, batch=2)
    assert not any("workload" in s for s in probs)
    # batch=None skips the workload check (decision-time unknown)
    probs, _ = table_compatibility(meta, p)
    assert not any("workload" in s for s in probs)


def test_compat_missing_provenance_warns_only():
    p = _ma_plan()
    meta = {"fp32_precision": "high"}
    probs, warns = table_compatibility(meta, p)
    assert not probs
    assert any("capture_provenance" in s for s in warns)


def test_compat_no_meta_is_problem():
    probs, _ = table_compatibility({}, _ma_plan())
    assert probs and "no meta" in probs[0]


def test_compat_provenance_match_clean():
    p = _ma_plan()
    meta = {"fp32_precision": "high",
            "capture_provenance": capture_provenance(p)}
    probs, warns = table_compatibility(meta, p)
    assert not probs and not warns


def test_compat_provenance_graph_mismatch():
    p = _ma_plan()
    meta = {"fp32_precision": "high",
            "capture_provenance": capture_provenance(p)}
    p2 = _ma_plan()
    p2.graph_passes = ["cse"]
    probs, _ = table_compatibility(meta, p2)
    assert any("graph_passes" in s for s in probs)


def test_compat_provenance_denoise_mismatch():
    p = _ma_plan()
    meta = {"capture_provenance": capture_provenance(p)}
    p2 = _ma_plan()
    p2.denoise.granularity = 5
    probs, _ = table_compatibility(meta, p2)
    assert any("granularity" in s for s in probs)


def _write_table(meta):
    fd, path = tempfile.mkstemp(suffix=".json")
    with os.fdopen(fd, "w") as f:
        json.dump({"format": PIN_FORMAT, "meta": meta}, f)
    return path


def test_parse_plan_precheck_rejects_incompatible_table():
    base = CompilePlan.from_dict({"denoise": {"mode": "max-autotune"},
                                  "fp32_precision": "high"})
    # table captured under 'highest' + plan 'high' -> rejected at
    # decision time (not at execute_plan's later load())
    path = _write_table({"fp32_precision": "highest"})
    try:
        try:
            ais.parse_plan({"autotune_pin": path,
                            "denoise": {"mode": "max-autotune"}},
                           "ai-region", base)
            raise SystemExit("expected compatibility rejection")
        except ValueError as e:
            assert "incompatible" in str(e)
            assert "fp32_precision" in str(e)
    finally:
        os.unlink(path)


def test_parse_plan_precheck_accepts_compatible_and_provenanceless():
    base = CompilePlan.from_dict({"denoise": {"mode": "max-autotune"},
                                  "fp32_precision": "high"})
    # compatible WITH provenance: the provenance must match the plan
    # parse_plan PRODUCES (baseline + raw merge), so build it the same way
    prov_plan = CompilePlan.from_dict({"denoise": {"mode": "max-autotune"},
                                       "fp32_precision": "high"})
    path_ok = _write_table({"fp32_precision": "high",
                            "capture_provenance": capture_provenance(prov_plan)})
    # provenanceless (historical) -> warning-only, still accepted
    path_warn = _write_table({"fp32_precision": "high"})
    try:
        p1 = ais.parse_plan({"autotune_pin": path_ok,
                             "denoise": {"mode": "max-autotune"}},
                            "ai-region", base)
        assert p1.autotune_pin == path_ok
        p2 = ais.parse_plan({"autotune_pin": path_warn,
                             "denoise": {"mode": "max-autotune"}},
                            "ai-region", base)
        assert p2.autotune_pin == path_warn
    finally:
        os.unlink(path_ok)
        os.unlink(path_warn)


def test_parse_plan_missing_table_deferred():
    base = CompilePlan.from_dict({"denoise": {"mode": "max-autotune"},
                                  "fp32_precision": "high"})
    p = ais.parse_plan(
        {"autotune_pin": "results/no_such_table_xyz.json",
         "denoise": {"mode": "max-autotune"}}, "ai-region", base)
    assert p.autotune_pin == "results/no_such_table_xyz.json"


def test_pin_pipeline_injects_provenance():
    from ai_compiler.pin_pipeline import PinPipeline
    p = _ma_plan()
    wd = tempfile.mkdtemp()
    pp = PinPipeline(policy=None, obs=None, ref=None,
                     plan_base=CompilePlan(), plan_ma=p,
                     gate_check=None, bit_hash=None, workdir=wd)
    assert pp.provenance == capture_provenance(p)
    assert pp.provenance["denoise"]["mode"] == "max-autotune"