"""CPU-only analysis of actual closed-loop first-observation diagnostic snapshots."""
import argparse,json
from pathlib import Path
import torch

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("root",type=Path)
    ap.add_argument("--output",type=Path,required=True)
    a=ap.parse_args()
    result={}
    snapshots={}
    for arm in ("fast_native","fast_arch_plan","fast_raw"):
        path=a.root/arm/"gate_diagnostic.pt"
        d=torch.load(path,map_location="cpu",weights_only=False)
        snapshots[arm]=d
        e=d["eager"].float(); c=d["compiled_first"].float()
        assert e.shape==c.shape and e.ndim==3 and e.shape[0]==1
        diff=(c-e).abs()[0]
        idx=int(diff.argmax()); t,dim=divmod(idx,diff.shape[-1])
        result[arm]={"shape":list(e.shape),"max_abs":float(diff.max()),
            "mean_abs":float(diff.mean()),"per_action_dim_max":diff.max(0).values.tolist(),
            "per_action_dim_mean":diff.mean(0).tolist(),
            "max_error_at":{"step":t,"dim":dim,"eager":float(e[0,t,dim]),"compiled":float(c[0,t,dim])},
            "number_gt_003":int((diff>.03).sum()),"number_gt_01":int((diff>.1).sum()),
            "first_executed_10_max":float(diff[:10].max()),
            "eager_repeat_max":float((e-d["eager_repeat"].float()).abs().max()),
            "compiled_repeat_max":float((c-d["compiled_repeat"].float()).abs().max())}
    d=snapshots["fast_raw"]
    comparisons={}
    for arm in ("fast_native","fast_arch_plan"):
        x=snapshots[arm]
        comparisons[arm]={"noise_same":bool(torch.equal(d["noise"],x["noise"])),
            "batch_tensor_equal":{k:bool(torch.equal(v,x["batch"][k])) for k,v in d["batch"].items() if torch.is_tensor(v)},
            "eager_max_difference":float((d["eager"].float()-x["eager"].float()).abs().max())}
    payload={"arms":result,"cross_arm_reference_comparison":comparisons}
    a.output.write_text(json.dumps(payload,indent=2))
    print(json.dumps(payload,indent=2))

if __name__=="__main__":main()
