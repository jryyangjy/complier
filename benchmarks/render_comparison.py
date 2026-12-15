"""Compose verified paired robot rollouts on a shared real-time clock.

No fabricated speedup: resample each original recorded frame at its measured
wall-clock timestamp; hold the last real frame after termination. The excluded
first-call setup interval is documented in each rollout's JSON.
"""
import bisect
import json
import sys
from pathlib import Path
import cv2
import imageio.v2 as imageio
import numpy as np

task = Path(sys.argv[1])
fps = 30
def load(arm):
    root = task / arm
    m = json.loads((root / "flowspec_demo_metrics.json").read_text())
    assert m.get("evaluation_completed") and m.get("rollout"), f"{arm}: incomplete"
    if arm == "flowspec":
        assert m["first_observation_check"]["pass"], "Numerics gate failed"
    assert (root / "exit_status").read_text().strip() == "0"
    videos = sorted((root / "videos").rglob("eval_episode_0.mp4"))
    assert len(videos) == 1, videos
    # FFmpeg readers report an unbounded length hint; list(reader) can try
    # allocating an enormous array. Explicit iteration is bounded by actual
    # measured frame timestamps.
    t = m["rollout"]["frame_time_s"]
    frames = []
    with imageio.get_reader(videos[0]) as reader:
        for i, frame in enumerate(reader):
            if i >= len(t):
                raise RuntimeError("Video has more frames than recorded timestamps")
            frames.append(frame)
    assert len(t) >= len(frames) > 0, (len(t),len(frames))
    t = t[:len(frames)]
    assert all(b >= a for a,b in zip(t,t[1:])), "Non-monotonic timestamps"
    return m, frames, t

e, ef, et = load("eager")
f, ff, ft = load("flowspec")
assert (e["task"], e["task_id"], e["seed"], e["checkpoint"]) == (f["task"],f["task_id"],f["seed"],f["checkpoint"])
width,height = 640,512
def text(img, s, xy, scale=.62, color=(235,240,245), thickness=1):
    cv2.putText(img,s,xy,cv2.FONT_HERSHEY_SIMPLEX,scale,color,thickness,cv2.LINE_AA)
def panel(m, frames, stamps, t, label):
    p = np.full((height,width,3), (22,30,43), np.uint8)
    r = m["rollout"]
    i = max(0, min(bisect.bisect_right(stamps,t)-1,len(frames)-1))
    src = np.asarray(frames[i])[:,:,:3]
    ratio = min(width/src.shape[1], 380/src.shape[0])
    h,w = int(src.shape[0]*ratio),int(src.shape[1]*ratio)
    pic = cv2.resize(src,(w,h),interpolation=cv2.INTER_LINEAR)
    p[60:60+h,(width-w)//2:(width+w)//2] = pic
    text(p,label,(18,34),.85,thickness=2)
    done = t >= r["wall_s"]
    state = ("SUCCESS" if r["success"] else "NOT SUCCESSFUL") if done else "RUNNING"
    color=(110,225,150) if done and r["success"] else (245,165,115) if done else (180,205,245)
    text(p,state,(18,472),.7,color,2)
    text(p,f"{min(t,r['wall_s']):.2f} s | chunk P50 {m['p50_ms']:.2f} ms",(18,500),.59)
    return p
duration = max(e["rollout"]["wall_s"],f["rollout"]["wall_s"])
out = task / "comparison.mp4"
with imageio.get_writer(out, fps=fps, codec="libx264", quality=7, pixelformat="yuv420p", macro_block_size=2) as writer:
    for k in range(int((duration+1.5)*fps)+1):
        t = k/fps
        writer.append_data(np.concatenate([panel(e,ef,et,t,"PyTorch Eager"),panel(f,ff,ft,t,"FlowSpec")],axis=1))
summary = {"task":e["task"],"task_id":e["task_id"],"seed":e["seed"],"checkpoint":e["checkpoint"],
    "timing":"Measured rollout wall clock excluding one-time warmup/compilation; includes simulation/rendering. Original videos retained.",
    "eager":{k:e[k] for k in ("p50_ms","p95_ms","n_chunks")},
    "flowspec":{k:f[k] for k in ("p50_ms","p95_ms","n_chunks")},
    "both_success":e["rollout"]["success"] and f["rollout"]["success"]}
for name,m in (("eager",e),("flowspec",f)):
    summary[name].update({k:m["rollout"][k] for k in ("wall_s","steps","success","excluded_setup_s")})
(task / "comparison.json").write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))
