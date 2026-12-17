#!/usr/bin/env python
"""Alternating paired validation for a selected agentic VLA compile plan."""
from __future__ import annotations
import argparse, json, random, statistics, sys, time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/"benchmarks"))
import torch
from ai_compiler.plan import CompilePlan
from p2_multilevel import load_policy, measure
from run_smolvla import build_batch


def bootstrap_ci(values, seed=20261217, samples=10000):
    rng=random.Random(seed)
    means=[]
    for _ in range(samples):
        draw=[values[rng.randrange(len(values))] for _ in values]
        means.append(statistics.mean(draw))
    means.sort()
    return [means[int(.025*(samples-1))],means[int(.975*(samples-1))]]


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--batch",type=int,choices=[1,2],required=True)
    ap.add_argument("--result",required=True)
    ap.add_argument("--pairs",type=int,default=5)
    ap.add_argument("--iters",type=int,default=40)
    ap.add_argument("--warmup",type=int,default=8)
    ap.add_argument("--tag",default="")
    a=ap.parse_args()

    torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    gen=torch.Generator().manual_seed(0)
    policy=load_policy()
    batch,noise=build_batch(policy,"cuda",gen,B=a.batch)
    with torch.inference_mode():
        ref=policy.predict_action_chunk(batch,noise=noise).detach().cpu()

    result_path=Path(a.result)
    result=json.loads(result_path.read_text())
    if not result.get("best_plan"):
        raise RuntimeError(f"no selected best_plan in {result_path}")
    baseline=CompilePlan.from_dict(
        json.loads((ROOT/"configs"/"final_plans"/f"B{a.batch}.json").read_text()),
        source="paired-vla-baseline")
    candidate=CompilePlan.from_dict(result["best_plan"],source="paired-agent-selected")
    if baseline.execution_fingerprint()==candidate.execution_fingerprint():
        raise RuntimeError("selected candidate is identical to baseline")

    rows=[]
    for pair in range(a.pairs):
        order=("baseline","candidate","candidate","baseline") if pair%2==0 else (
            "candidate","baseline","baseline","candidate")
        pair_rows=[]
        for arm in order:
            plan=baseline if arm=="baseline" else candidate
            m=measure(policy,batch,noise,plan,warm=a.warmup,iters=a.iters,ref=ref)
            row={"arm":arm,"p50_ms":m["p50"],"p95_ms":m["p95"],
                 "max_abs_diff":m["max_abs_diff"],"mae":m["mae"],
                 "finite":m["finite"],"peak_mem_mb":m["peak_mem_mb"],
                 "install_s":m["timings"]["install_s"],
                 "first_call_s":m["timings"]["first_call_s"]}
            pair_rows.append(row)
            print(f"pair={pair+1}/{a.pairs} arm={arm} p50={m['p50']:.3f} "
                  f"p95={m['p95']:.3f} diff={m['max_abs_diff']:.6f}",flush=True)
        b=[x["p50_ms"] for x in pair_rows if x["arm"]=="baseline"]
        c=[x["p50_ms"] for x in pair_rows if x["arm"]=="candidate"]
        bp=statistics.median(b); cp=statistics.median(c)
        rows.append({"pair":pair+1,"order":list(order),"baseline_p50_ms":bp,
                     "candidate_p50_ms":cp,"delta_ms":bp-cp,
                     "speedup_pct":100*(bp/cp-1),"measurements":pair_rows})

    speedups=[r["speedup_pct"] for r in rows]
    baseline_values=[r["baseline_p50_ms"] for r in rows]
    candidate_values=[r["candidate_p50_ms"] for r in rows]
    diffs=[x["max_abs_diff"] for r in rows for x in r["measurements"]
           if x["arm"]=="candidate"]
    out={
        "format":"flowspec-vla-paired-validation-v1",
        "batch":a.batch,"pairs":a.pairs,"iters":a.iters,"warmup":a.warmup,
        "result_source":str(result_path),
        "candidate":result.get("best_candidate"),
        "candidate_fingerprint":candidate.execution_fingerprint(),
        "baseline_fingerprint":baseline.execution_fingerprint(),
        "baseline_p50_median_ms":statistics.median(baseline_values),
        "candidate_p50_median_ms":statistics.median(candidate_values),
        "paired_speedup_median_pct":statistics.median(speedups),
        "paired_speedup_mean_pct":statistics.mean(speedups),
        "paired_speedup_bootstrap_95pct_ci":bootstrap_ci(speedups),
        "candidate_max_abs_diff":max(diffs),
        "correctness_pass":all(x["finite"] and x["max_abs_diff"]<=0.03
                                for r in rows for x in r["measurements"]
                                if x["arm"]=="candidate"),
        "pairs_detail":rows,
        "device":torch.cuda.get_device_name(0),
        "protocol":"fixed seed/input/noise; ABBA/BAAB alternating paired order; CUDA-event steady-state P50",
    }
    tag=a.tag or f"B{a.batch}_{result_path.stem}"
    outpath=ROOT/"results"/f"paired_vla_{tag}.json"
    outpath.write_text(json.dumps(out,indent=2))
    print(json.dumps({k:v for k,v in out.items() if k!="pairs_detail"},indent=2),flush=True)
    print("output:",outpath,flush=True)


if __name__=="__main__":
    main()
