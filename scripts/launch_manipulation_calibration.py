#!/usr/bin/env python3
"""Submit calibration once real paired-rollout observations exist."""
import fcntl
import json
from pathlib import Path
import subprocess
import sys

root = Path("/cluster/data/users/yjy/FlowSpec/artifacts/libero_demo")
runs = sorted(p for p in root.glob("run_20*") if p.is_dir())
if not runs:
    print("Calibration not submitted: no rollout directory yet.")
    sys.exit(0)
run = runs[-1]
observations = []
for task in sorted(run.glob("task_[012]")):
    eager = task / "eager"
    status = eager / "exit_status"
    if status.is_file() and status.read_text().strip() == "0":
        files = sorted((eager / "calibration").glob("chunk_*.pt"))
        if files:
            observations.append((task.name, len(files)))
if len(observations) < 2 or sum(min(n, 4) for _, n in observations) < 6:
    print("Calibration not submitted: need at least six real observations across two tasks.", observations)
    sys.exit(0)
# Preserve first video delivery: do not compete with any still-running demo.
if not all((run / f"task_{i}" / arm / "exit_status").is_file()
           for i in range(3) for arm in ("eager", "flowspec")):
    print("Calibration not submitted: first three paired rollouts have not exited.")
    sys.exit(0)
out = run / "manipulation_calibration"
out.mkdir(exist_ok=True)
with (out / "submit.lock").open("a") as lock:
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
    marker = out / "job_id"
    if marker.exists():
        print("Existing calibration job:", marker.read_text().strip())
        sys.exit(0)
    job = subprocess.check_output(
        ["sbatch", "--parsable", "--output=" + str(out / "slurm-%j.out"),
         str(root / "calibrate_manipulation.sbatch"), str(run)],
        text=True).strip()
    marker.write_text(job + "\n")
    print(json.dumps({"job_id": job, "run": str(run), "actual_observations": observations}))
