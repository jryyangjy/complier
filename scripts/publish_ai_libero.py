#!/usr/bin/env python3
"""Render and publish genuine multi-method comparisons from verified rollouts."""
import bisect, hashlib, json, subprocess, tempfile
from pathlib import Path
import cv2
import imageio.v2 as imageio
import numpy as np
root=Path("/cluster/data/users/yjy/FlowSpec/artifacts/libero_demo")
old=root/"run_20261215_080230"
new=root/"ai_verify_20261215"
out=new/"comparisons"; out.mkdir(exist_ok=True)
labels={"eager":"PyTorch Eager","tc_default":"torch.compile default","tc_reduce_overhead":"torch.compile reduce-overhead","flowspec":"FlowSpec"}
def load(t,a):
    run=old if t in (1,2) and a in ("eager","flowspec") else new
    p=run/f"task_{t}"/a
    m=json.loads((p/"flowspec_demo_metrics.json").read_text())
    assert m["task_id"]==t and m["seed"]==42 and m["checkpoint"]=="lerobot/smolvla_libero"
    assert m["arm"]==a and (p/"exit_status").read_text().strip()=="0" and m["evaluation_completed"]
    if a!="eager":assert m["first_observation_check"]["pass"]
    v=list((p/"videos").rglob("eval_episode_0.mp4"));assert len(v)==1
    stamps=m["rollout"]["frame_time_s"];frames=[]
    with imageio.get_reader(v[0]) as reader:
        for i,f in enumerate(reader):
            assert i<len(stamps)
            frames.append(f)
    assert frames
    return m,frames,stamps[:len(frames)],run.name
def panel(item,a,t):
    m,frames,stamps,_=item;r=m["rollout"]
    p=np.full((384,480,3),(22,30,43),np.uint8)
    i=max(0,min(bisect.bisect_right(stamps,t)-1,len(frames)-1))
    f=frames[i];ratio=min(470/f.shape[1],270/f.shape[0])
    h,w=int(f.shape[0]*ratio),int(f.shape[1]*ratio)
    p[42:42+h,(480-w)//2:(480+w)//2]=cv2.resize(f,(w,h))
    def text(s,xy,scale=.58,color=(238,241,247)):
        cv2.putText(p,s,xy,cv2.FONT_HERSHEY_SIMPLEX,scale,color,1,cv2.LINE_AA)
    text(labels[a],(12,25),.58)
    done=t>=r["wall_s"]
    text(("SUCCESS" if r["success"] else "NOT SUCCESSFUL") if done else "RUNNING",(12,340),.68,(110,225,150) if done and r["success"] else (235,240,245))
    text(f"{min(t,r['wall_s']):.2f}s | P50 {m['p50_ms']:.2f} ms",(12,367))
    return p
entries=[]
for t in (0,):
    arms=["eager","flowspec"]
    data={a:load(t,a) for a in arms}
    stem=f"libero_spatial_{t}_"+"ai_pair"
    video=out/(stem+".mp4"); metrics=out/(stem+".json")
    end=max(x[0]["rollout"]["wall_s"] for x in data.values())
    with imageio.get_writer(video,fps=30,codec="libx264",quality=7,pixelformat="yuv420p",macro_block_size=2,output_params=["-movflags","+faststart"]) as writer:
        for k in range(int((end+1.5)*30)+1):
            writer.append_data(np.concatenate([panel(data[a],a,k/30) for a in arms],axis=1))
    assert video.stat().st_size>1024
    with video.open("rb") as f:assert b"ftyp" in f.read(32)
    d={"task_id":t,"task":"libero_spatial","seed":42,"checkpoint":"lerobot/smolvla_libero","timing":"Measured rollout wall-clock excluding setup; all arms actual independent rollouts.","methods":{}}
    for a,(m,_,_,run) in data.items():
        d["methods"][a]={"run_id":run,"p50_ms":m["p50_ms"],"p95_ms":m["p95_ms"],"wall_s":m["rollout"]["wall_s"],"success":m["rollout"]["success"],"first_observation_check":m.get("first_observation_check")}
    if t==4:
        d["rejected"]={a:json.loads((new/f"task_{t}"/a/"flowspec_demo_metrics.json").read_text())["first_observation_check"] for a in ("tc_default","tc_reduce_overhead")}
    cal=json.loads((new/"calibration/ai.json").read_text())
    assert cal["gate_pass"] and max(cal["obs_max_abs"])<=0.03
    d["calibration"]=cal
    d["video_sha256"]=hashlib.sha256(video.read_bytes()).hexdigest()
    metrics.write_text(json.dumps(d,indent=2))
    cap="；".join(f"{labels[a]}：{d['methods'][a]['p50_ms']:.2f} ms / {d['methods'][a]['wall_s']:.2f} s（{'成功' if d['methods'][a]['success'] else '未成功'}）" for a in arms)
    if t==4:cap+="；两种 torch.compile 基线未通过 0.03 数值门控。"
    entries.append({"title":f"LIBERO-Spatial 任务 {t+1} · "+"AI 编译计划闭环对照","video":"media/"+video.name,"metrics":"media/"+metrics.name,"caption":cap})
    print(stem,video.stat().st_size,flush=True)
def git(*args,cwd=None):
    return subprocess.check_output(["git",*args],cwd=cwd,text=True).strip()
with tempfile.TemporaryDirectory(prefix="publish_extended_",dir=root) as tmp:
    checkout=Path(tmp)/"site"
    git("clone","--depth=1","--filter=blob:none","--sparse","--branch","master","git@github.com:jryyangjy/jryyangjy.github.io.git",str(checkout))
    git("sparse-checkout","set","projects/Complier",cwd=checkout)
    media=checkout/"projects/Complier/media"
    import shutil
    for e in entries:
        for key in ("video","metrics"):
            f=Path(e[key]).name;shutil.copyfile(out/f,media/f)
    manifest=media/"manifest.json";items=json.loads(manifest.read_text())
    items=[x for x in items if x["video"] not in {e["video"] for e in entries}]+entries
    manifest.write_text(json.dumps(items,indent=2,ensure_ascii=False))
    git("add","--","projects/Complier/media",cwd=checkout)
    assert all(x.startswith("projects/Complier/media/") for x in git("diff","--cached","--name-only",cwd=checkout).splitlines())
    git("commit","-m","Publish independently verified AI plan task 0 comparison",cwd=checkout)
    git("push","origin","HEAD:master",cwd=checkout)
    print("Published",git("rev-parse","HEAD",cwd=checkout),flush=True)
