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
    assert "architecture" not in baseline.execution_dict()
    assert "architecture" not in baseline.to_dict()
    for arm,proposal in proposals.items():
        p=parse_plan(proposal,"ai-full",baseline)
        assert p.architecture==proposal["architecture"]
        assert not p.validate()
        assert p.execution_fingerprint()!=baseline.execution_fingerprint()
        assert CompilePlan.from_dict(p.to_dict()).execution_fingerprint()==p.execution_fingerprint()
        print(arm,p.execution_fingerprint(),p.architecture,flush=True)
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
         "prefill":{"compile":False,"vision":"off"},
         "denoise":{"compile":True,"cudagraph":False,"cudagraph_scope":"per-unit"}},
        {"architecture":{"finite_step_action":"affine","request_region":"exact_layout"},
         "prefill":{"compile":False,"vision":"off"},
         "denoise":{"compile":False,"cudagraph":False,"cudagraph_scope":"per-unit"}},
    ):
        try:
            parse_plan(proposal,"ai-full",baseline)
        except ValueError:
            continue
        raise AssertionError("invalid architecture proposal accepted: "+str(proposal))
    print("architecture plan contract PASS",flush=True)

if __name__=="__main__":
    main()
