"""Report every numerical outlier and compare the frozen plans on identical replay inputs."""
import argparse,json,math
from pathlib import Path

def main():
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    a=p.parse_args()
    runs={k:json.loads((a.root/f"{k}.json").read_text()) for k in ("native","final_compiled","final_exact")}
    first=runs["native"]
    assert all(x["samples"]==first["samples"] and x["status"]=="COMPLETED" for x in runs.values())
    rows={k:v["blocks"][0] for k,v in runs.items()}
    outliers=[]
    for i,s in enumerate(first["samples"]):
        full={k:r["errors"][i] for k,r in rows.items()}
        horizon={k:r["horizon_errors"][i] for k,r in rows.items()}
        if any(e is None or not math.isfinite(e) or e>.03 for e in (*full.values(),*horizon.values())):
            outliers.append({"index":i,"path":s["path"],"sha256":s["sha256"],"full_errors":full,"horizon_errors":horizon})
    result={"n":len(first["samples"]),"outliers":outliers,
            "same_full_errors":rows["native"]["errors"]==rows["final_compiled"]["errors"],
            "same_horizon_errors":rows["native"]["horizon_errors"]==rows["final_compiled"]["horizon_errors"]}
    (a.root/"outliers.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))

if __name__=="__main__":main()
