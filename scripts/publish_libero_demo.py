#!/usr/bin/env python3
"""Publish only actual, complete matched LIBERO comparisons to the course page.
Run on login5090 using the user's existing GitHub SSH authorization.
Never push experiment logs, checkpoints, cache contents, credentials or unrelated files.
"""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

root = Path("/cluster/data/users/yjy/FlowSpec/artifacts/libero_demo").resolve()
run = Path(sys.argv[1]).resolve()
if run.parent != root or not re.fullmatch(r"run_\d{8}_\d{6}", run.name):
    raise ValueError("Only a recorded FlowSpec LIBERO run is allowed")

def git(*args, cwd=None):
    return subprocess.check_output(["git", *args], cwd=cwd, text=True).strip()

pairs = []
for task in sorted(run.glob("task_[012]")):
    mfile, video = task / "comparison.json", task / "comparison.mp4"
    if not (mfile.is_file() and video.is_file()):
        continue
    d = json.loads(mfile.read_text())
    assert d["task"] == "libero_spatial" and d["seed"] == 42
    assert d["task_id"] == int(task.name.split("_")[-1])
    assert d["checkpoint"] == "lerobot/smolvla_libero"
    for arm in ("eager", "flowspec"):
        p = task / arm
        assert (p / "exit_status").read_text().strip() == "0"
        m = json.loads((p / "flowspec_demo_metrics.json").read_text())
        assert m["evaluation_completed"] and m["rollout"]
        assert m["task_id"] == d["task_id"] and m["seed"] == d["seed"]
        assert m["rollout"]["success"] == d[arm]["success"]
        assert m["p50_ms"] == d[arm]["p50_ms"]
        if arm == "flowspec":
            assert m["first_observation_check"]["pass"]
    assert 1024 < video.stat().st_size < 90 * 1024**2
    with video.open("rb") as fp:
        assert b"ftyp" in fp.read(32), "Not a complete MP4 container"
    digest = hashlib.sha256()
    with video.open("rb") as fp:
        for block in iter(lambda: fp.read(1024 * 1024), b""):
            digest.update(block)
    d["video_sha256"] = digest.hexdigest()
    d["run_id"] = run.name
    pairs.append((task, d, video))

if not pairs:
    print("No validated paired MP4; nothing to publish.")
    sys.exit(0)

with tempfile.TemporaryDirectory(prefix="publish_", dir=root) as tmp:
    checkout = Path(tmp) / "site"
    git("clone", "--depth=1", "--filter=blob:none", "--sparse", "--branch", "master",
        "git@github.com:jryyangjy/jryyangjy.github.io.git", str(checkout))
    git("sparse-checkout", "set", "projects/Complier", cwd=checkout)
    media = checkout / "projects/Complier/media"
    media.mkdir(parents=True, exist_ok=True)
    manifest = media / "manifest.json"
    items = json.loads(manifest.read_text()) if manifest.exists() else []
    for task, d, video in pairs:
        stem = "libero_spatial_" + str(d["task_id"])
        name = stem + ".mp4"
        metrics = stem + ".json"
        shutil.copyfile(video, media / name)
        (media / metrics).write_text(json.dumps(d, indent=2, ensure_ascii=False))
        e, f = d["eager"], d["flowspec"]
        outcome = lambda x: "成功" if x["success"] else "未成功"
        caption = ("同一模型、任务和初始随机种子；Eager：%.2f s（%s），"
                   "FlowSpec：%.2f s（%s）。动作块 P50 延迟 %.2f → %.2f ms。"
                   "统一真实时间轴，扣除一次性编译及预热时间。") % (
                       e["wall_s"], outcome(e), f["wall_s"], outcome(f),
                       e["p50_ms"], f["p50_ms"])
        entry = {"title": "LIBERO-Spatial 任务 " + str(d["task_id"] + 1),
                 "video": "media/" + name, "metrics": "media/" + metrics,
                 "caption": caption}
        items = [x for x in items if x.get("video") != entry["video"]]
        items.append(entry)
    manifest.write_text(json.dumps(sorted(items, key=lambda x: x["video"]),
                                   ensure_ascii=False, indent=2))
    git("add", "--", "projects/Complier/media", cwd=checkout)
    status = git("diff", "--cached", "--name-only", cwd=checkout).splitlines()
    assert all(p.startswith("projects/Complier/media/") for p in status)
    if not status:
        print("Already published; no changes.")
        sys.exit(0)
    git("commit", "-m", "Publish verified FlowSpec LIBERO closed-loop comparisons", cwd=checkout)
    print(git("push", "origin", "HEAD:master", cwd=checkout))
    print("Published commit:", git("rev-parse", "HEAD", cwd=checkout))
