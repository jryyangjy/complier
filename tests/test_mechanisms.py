"""CPU-only tests for the Phase VIII §3 mechanism registry (§10.92):
every entry must carry honest provenance fields, the static GPU context
must be complete, and build_context/render_prompt must surface both."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ai_compiler import ai_strategy as ais
from ai_compiler.mechanisms import mechanism_registry, gpu_constraints, static_knowledge

REQUIRED_FIELDS = ("id", "layer", "axis", "verdict", "measured", "evidence")
VALID_VERDICTS = {"win", "blocked", "toxic", "contract"}


def test_registry_entries_complete():
    regs = mechanism_registry()
    assert len(regs) >= 10
    seen_ids = set()
    for m in regs:
        for f in REQUIRED_FIELDS:
            assert m.get(f), f"entry {m.get('id')!r} missing {f}"
        assert m["verdict"] in VALID_VERDICTS, m["id"]
        assert m["id"] not in seen_ids, f"duplicate id {m['id']}"
        seen_ids.add(m["id"])
        # every entry must cite REAL provenance (task/section/job)
        assert any(t in m["evidence"] for t in
                   ("§", "Task", "task", "job", "25z", "registry")), m["id"]


def test_verdicts_cover_the_measured_history():
    regs = {m["id"]: m for m in mechanism_registry()}
    # all measured wins present
    for wid in ("mark_step_begin", "kv_clone_off", "fp32_tf32",
                "attn_qk_bf16", "vision_batch_cameras",
                "pin_exhaustive_hybrid_b1", "pin_exhaustive_hybrid_b2",
                "budget_reallocation_b1", "adopted_graph_passes"):
        assert wid in regs and regs[wid]["verdict"] == "win", wid
    # blocked corners + toxicity keep their failure evidence
    for bid in ("m50_standalone_flips", "h_m50_keep_all", "liho_no_e2e_win"):
        assert regs[bid]["verdict"] == "blocked", bid
    for tid in ("atlc_flag_toxic", "shared_cache_dir_leak",
                "unpinned_bc_self_contamination"):
        assert regs[tid]["verdict"] == "toxic", tid
    assert regs["robustness_contract"]["verdict"] == "contract"


def test_win_entries_record_numbers_or_honest_evidence_level():
    for m in mechanism_registry():
        if m["verdict"] == "win":
            # a win must cite a real measurement; where the evidence is
            # qualitative the entry must SAY so ('unknown'/'a priori')
            assert (any(c.isdigit() for c in m["measured"])
                    or "unknown" in m["measured"]
                    or "a priori" in m["measured"]), m["id"]


def test_conditions_recorded_for_convention_changes():
    regs = {m["id"]: m for m in mechanism_registry()}
    # numerics-convention changes must say so; pin tables must state
    # workload/protocol conditions
    assert "numerics convention change" in regs["fp32_tf32"]["conditions"]
    assert "numerics convention change" in regs["attn_qk_bf16"]["conditions"]
    assert "workload" in regs["pin_exhaustive_hybrid_b1"]["conditions"]


def test_gpu_constraints_complete():
    g = gpu_constraints()
    for k in ("gpu", "arch", "sms", "torch", "triton", "wave_quantization_note"):
        assert g.get(k), k
    assert g["sms"] == 170
    assert "sm_120" in g["arch"]


def test_static_knowledge_shape():
    sk = static_knowledge()
    assert sk["mechanisms"] == mechanism_registry()
    assert sk["gpu_constraints"] == gpu_constraints()


def _dummy_ctx_kwargs():
    return dict(ir_summary={"nodes": 0, "top_ops": [], "dtype": "fp32"},
                shapes={}, region_times_ms={}, hw={}, historical_perf={})


def test_build_context_surfaces_registry():
    ctx = ais.build_context(**_dummy_ctx_kwargs())
    assert ctx["mechanisms"] == mechanism_registry()
    assert ctx["gpu_constraints"] == gpu_constraints()


def test_render_prompt_mentions_mechanisms():
    ctx = ais.build_context(**_dummy_ctx_kwargs())
    prompt = ais.render_prompt(ctx, "ai-graph", ais.CompilePlan())
    assert "mechanisms[]" in prompt
    assert "never assume a mechanism" in prompt


# ---- §10.93: GPU-side gather_context artifact consumption ----

def test_profile_context_info_summarizes_artifact():
    import json as _json
    import os as _os
    from pathlib import Path as _P
    res = _P(__file__).resolve().parents[1] / "results"
    # a name sorting after any real artifact name so cands[-1] picks it
    p = res / "task3_context_profile_zz_unittest.json"
    assert not p.exists()
    art = {
        "format": "flowspec-context-profile-v1",
        "provenance": {"device": "RTX 5090", "code_version": "0" * 40,
                       "table": "results/x.json"},
        "arms": {"pinned_best": {
            "e2e": {"p50_ms": 17.9},
            "region_ms": {"embed_prefix": 3.5, "denoise_step": 1.3,
                          "counts": {}},
            "profiler": {"graph_replays": 30, "launch_bound_ratio": 0.4,
                         "categories_ms": {"gemm": {"count": 400,
                                                    "cuda_ms": 9.0},
                                           "cudagraph_replay": {"count": 30,
                                                                "cuda_ms": 13.0}},
                         "top_kernels": [["k", 1, 2.0, "gemm"]] * 15},
            "peak_mem_mb": 5432.1,
            "pin_stats": {"misses": 0},
            "numerics": {"finite": True, "max_abs_vs_eager": 0.027},
        }},
    }
    try:
        p.write_text(_json.dumps(art))
        info = ais.profile_context_info()
        assert info["artifact"] == "task3_context_profile_zz_unittest.json"
        assert info["device"] == "RTX 5090"
        a = info["arms"]["pinned_best"]
        assert a["e2e_ms"] == {"p50_ms": 17.9}
        assert a["pin_misses"] == 0
        assert "gemm" in a["kernel_categories_ms"]
        # full top_kernels excluded (prompt budget)
        assert "top_kernels" not in _json.dumps(a)
    finally:
        p.unlink(missing_ok=True)
    assert ais.profile_context_info().get(
        "artifact") != "task3_context_profile_zz_unittest.json"


def test_build_context_profile_key_absent_or_dict():
    ctx = ais.build_context(**_dummy_ctx_kwargs())
    assert isinstance(ctx["profile"], dict)