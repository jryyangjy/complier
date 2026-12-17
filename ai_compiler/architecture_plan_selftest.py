"""CPU-side contract checks for frozen architecture proposals."""
import json
import os
from pathlib import Path
from .plan import CompilePlan
from .ai_strategy import parse_plan

def main():
    baseline=CompilePlan.from_dict(json.loads(Path(os.environ["FLOWSPEC_MANIPULATION_PLAN"]).read_text()))
    proposals=json.loads(Path(os.environ["FLOWSPEC_ARCH_PROPOSALS"]).read_text())
    assert not baseline.validate(), baseline.validate()
    assert "architecture" in baseline.execution_dict()
    assert baseline.execution_dict()["architecture"] == {}
    assert "architecture" not in baseline.to_dict()
    for arm,proposal in proposals.items():
        p=parse_plan(proposal,"ai-full",baseline)
        assert p.architecture==proposal["architecture"]
        assert not p.validate()
        assert p.execution_fingerprint()!=baseline.execution_fingerprint()
        assert CompilePlan.from_dict(p.to_dict()).execution_fingerprint()==p.execution_fingerprint()
        print(arm,p.execution_fingerprint(),p.architecture,flush=True)
    # The main VLA-specific pass must compose with the repository's
    # verified best compiler plan (LICM + fused shared input linears +
    # torch.compile/reduce-overhead + per-unit CUDA graph).
    horizon_best_dict=baseline.to_dict()
    horizon_best_dict["architecture"]={
        "executed_horizon":"causal_truncate",
        "executed_horizon_steps":20,
        "executed_horizon_preserve_qkv_shape":True,
        "action_qkv_fp32_accum":True,
        "action_qkv_fp32_layers":[8,9,10,11,12,13,14,15],
    }
    horizon_best=CompilePlan.from_dict(horizon_best_dict)
    assert not horizon_best.validate(), horizon_best.validate()
    assert horizon_best.denoise.compile and horizon_best.denoise.cudagraph
    assert "per_request_licm" in horizon_best.graph_passes
    print("best-plan + causal-horizon legality PASS",flush=True)

    # Executed-horizon slicing is action-suffix-only and must compose with the
    # strongest compiled prefill/VLM baseline (unlike prefix graph rewrites).
    final_plan_path=Path(__file__).resolve().parents[1] / "configs" / "final_plans" / "B1.json"
    if final_plan_path.exists():
        final_plan=CompilePlan.from_dict(json.loads(final_plan_path.read_text()))
        final_dict=final_plan.to_dict()
        final_dict["autotune_pin"]=""
        final_dict["attention_qk_dtype"]="fp32"
        final_dict["architecture"]={"executed_horizon":"causal_truncate",
                                    "executed_horizon_steps":10}
        composed=CompilePlan.from_dict(final_dict)
        assert not composed.validate(), composed.validate()
        assert composed.prefill.compile
        print("compiled-prefill + causal-horizon composition PASS",flush=True)

        fsape_dict=final_plan.to_dict()
        fsape_dict["architecture"]={"finite_step_action":"affine"}
        fsape_plan=CompilePlan.from_dict(fsape_dict)
        assert not fsape_plan.validate(), fsape_plan.validate()
        assert fsape_plan.prefill.compile and fsape_plan.denoise.compile
        assert fsape_plan.denoise.cudagraph
        assert fsape_plan.denoise.cudagraph_scope=="per-unit"
        assert "per_request_licm" in fsape_plan.graph_passes
        print("compiled B1 + finite-step action partial evaluation composition PASS",flush=True)

    for proposal in (
        {"architecture":{"camera_body":"yes"}},
        {"architecture":{"made_up":True}},
        {"architecture":{"exact_action":True}},
        {"architecture":{"grouped_preheader":"compiled"},"graph_passes":[]},
        {"architecture":{"camera_body":True},"vision_batch_cameras":True},
        {"architecture":{"finite_step_action":"unknown"},
         "prefill":{"compile":False,"vision":"off"},
         "denoise":{"compile":False,"cudagraph":False,"cudagraph_scope":"per-unit"}},
        {"architecture":{"finite_step_action":"affine"},
         "denoise":{"cudagraph_scope":"grouped"}},
        {"architecture":{"finite_step_action":"affine","request_region":"compiled"},
         "prefill":{"compile":False,"vision":"off"},
         "denoise":{"compile":False,"cudagraph":False,"cudagraph_scope":"per-unit"}},
        {"architecture":{"action_qkv_fp32":True,"action_qkv_fp32_accum":True}},
        {"architecture":{"executed_horizon_preserve_qkv_shape":True}},
    ):
        try:
            parse_plan(proposal,"ai-full",baseline)
        except ValueError:
            continue
        raise AssertionError("invalid architecture proposal accepted: "+str(proposal))
    print("architecture plan contract PASS",flush=True)

if __name__=="__main__":
    main()
