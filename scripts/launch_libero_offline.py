#!/usr/bin/env python3
"""Admit verified local assets and submit original three-task demo offline."""
import datetime
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

base=Path("/cluster/data/users/yjy/FlowSpec")
demo=base/"artifacts/libero_demo"
ready=demo/"verified_assets.json"
venv=base/"environments/flowspec_libero_demo"
if not ready.is_file():
    print("Offline launch: verified assets incomplete")
    sys.exit(0)
def can_submit():
    runs=sorted(demo.glob("run_20*"))
    if not runs:
        return True
    if "--retry-failed" not in sys.argv:
        return False
    last=runs[-1]
    job=(last/"job_id").read_text().strip()
    assert job.isdecimal()
    live=subprocess.check_output(["squeue","-h","-j",job],text=True).strip()
    if live or any(last.rglob("comparison.mp4")):
        return False
    status=[last/f"task_{i}"/arm/"exit_status" for i in range(3) for arm in ("eager","flowspec")]
    # Retry a terminal run only when all arms have exited and there is
    # no paired video. Preserve its real metrics and logs for comparison.
    return all(p.is_file() for p in status) and not any(last.rglob("eval_episode_0.mp4"))
if not can_submit():
    print("Offline launch: existing live or nonfailed run; no duplicate")
    sys.exit(0)
# Avoid racing the original dependency installer or its submit step.
for line in subprocess.check_output(["ps","-u","yjy","-o","args="],text=True).splitlines():
    if line.startswith("bash ") and str(demo/"demo_libero.sh")+" prepare" in line:
        print("Offline launch: original preparation still active")
        sys.exit(0)
py=venv/"bin/python"
if not py.is_file():
    print("Offline launch: demo venv missing")
    sys.exit(0)
probe=subprocess.run([str(py),"-c","import importlib.util; print(importlib.util.find_spec('libero').origin)"],
                     capture_output=True,text=True)
if probe.returncode:
    print("Offline launch: dependency install incomplete")
    sys.exit(0)
package=Path(probe.stdout.strip()).parent/"libero"
assert package.is_relative_to(venv)
assets=Path(json.loads(ready.read_text())["root"]).resolve()
assert assets== (demo/"verified_libero_assets").resolve()
link=package/"assets"
if link.is_symlink():
    assert link.resolve()==assets
elif link.exists():
    raise RuntimeError("Asset directory already exists; no overwrite")
else:
    link.symlink_to(assets,target_is_directory=True)
config=demo/"libero_config"
config.mkdir(exist_ok=True)
# hf-libero expects this file at import; JSON is a valid YAML subset.
(config/"config.yaml").write_text(json.dumps({
    "benchmark_root":str(package),"bddl_files":str(package/"bddl_files"),
    "init_states":str(package/"init_files"),"datasets":str(base/"datasets"),
    "assets":str(assets)},indent=2))
env=dict(os.environ,LIBERO_CONFIG_PATH=str(config),HF_HUB_OFFLINE="1",
         MUJOCO_GL="egl",PYOPENGL_PLATFORM="egl")
with (demo/"offline_launch.lock").open("a") as lock:
    fcntl.flock(lock.fileno(),fcntl.LOCK_EX)
    if not can_submit(): sys.exit(0)
    # EGL is supplied by the GPU compute node, not the login host. Rendering imports belong in Slurm.
    check=subprocess.run([str(py),"-c","import libero.libero, imageio, cv2; import importlib.metadata as m; print('CPU-side dependencies verified:', m.version('robosuite'), m.version('mujoco'))"],
                         env=env,capture_output=True,text=True)
    (demo/"logs/offline_import.log").write_text(check.stdout+check.stderr)
    if check.returncode:
        print("Offline launch: dependency check failed, see offline_import.log")
        sys.exit(1)
    run=demo/("run_"+datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
    run.mkdir()
    job=subprocess.check_output(["sbatch","--parsable","-p","compute","-w","gpu5090",
        "--gres=gpu:rtx_5090:1","--cpus-per-task=8","--mem=32G","--time=02:00:00",
        "--job-name=flowspec_libero_demo","--output="+str(demo/"logs/%x-%j.out"),
        str(demo/"demo_libero.sh"),"run",str(run)],env=env,text=True).strip()
    (run/"job_id").write_text(job+"\n")
    print("Submitted offline real LIBERO demo:",job,run)
