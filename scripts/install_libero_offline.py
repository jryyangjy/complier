#!/usr/bin/env python3
"""Finish the isolated demo environment from staged Linux archives.

Never modify the original FlowSpec Python environment. Preserve the original
download process unless every resolved archive is already available locally.
"""
import fcntl, hashlib, json, os, re, shutil, signal, subprocess, sys, tarfile, time, zipfile
from pathlib import Path

base=Path("/cluster/data/users/yjy/FlowSpec")
demo=base/"artifacts/libero_demo"
venv=base/"environments/flowspec_libero_demo"
py=venv/"bin/python"
wheelhouse=demo/"wheelhouse"
wheelhouse.mkdir(exist_ok=True)
logs=demo/"logs"
ready=demo/"offline_dependencies.json"

def archive_valid(p):
    try:
        if p.name.endswith(".whl"):
            with zipfile.ZipFile(p) as z:
                return z.testzip() is None
        if p.name.endswith(".tar.gz"):
            with tarfile.open(p) as t:
                return len(t.getmembers())>0
    except (OSError,tarfile.TarError,zipfile.BadZipFile,EOFError):
        pass
    return False

def processes():
    result={}
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():continue
        try:
            if p.stat().st_uid!=os.getuid():continue
            args=(p/"cmdline").read_bytes().decode(errors="replace").split("\0")[:-1]
            status=(p/"status").read_text()
            parent=int(re.search(r"^PPid:\s+(\d+)",status,re.M).group(1))
            start=(p/"stat").read_text().rsplit(")",1)[1].split()[19]
            result[int(p.name)]=(parent,args,start)
        except (OSError,AttributeError,IndexError,ValueError):
            continue
    return result

def stop_redundant_prepare():
    ps=processes()
    roots={pid for pid,(_,args,_) in ps.items()
           if len(args)>=3 and Path(args[0]).name=="bash"
           and args[1]==str(demo/"demo_libero.sh") and args[2]=="prepare"}
    ids=set(roots)
    while True:
        more={pid for pid,(ppid,_,_) in ps.items() if ppid in ids}
        if more<=ids:break
        ids|=more
    if not ids:return
    # Terminate only the identified project preparation tree.
    for pid in sorted(ids,key=lambda x:x not in roots):
        now=processes().get(pid)
        if now and now[2]==ps[pid][2]:
            os.kill(pid,signal.SIGTERM)
    for _ in range(20):
        now=processes()
        if not any(pid in now and now[pid][2]==ps[pid][2] for pid in ids):return
        time.sleep(.5)
    raise RuntimeError("Old preparation process did not exit; avoiding concurrent pip")

def main():
    if any(demo.glob("run_20*")):
        print("Existing rollout directory; no competing install or submit.")
        return
    if ready.is_file():
        print("Offline dependency environment already prepared.")
    else:
        names=set(re.findall(r"Downloading\s+([A-Za-z0-9_.+-]+(?:\.whl|\.tar\.gz))(?:\.metadata)?\s",
                             (logs/"prepare.log").read_text()))
        if not names:raise RuntimeError("No resolved Linux dependency filenames")
        # Collect complete archives from the original pip temporary directories.
        for p in (base/"cache/tmp").glob("pip-*/**/*"):
            if p.name not in names or not p.is_file():continue
            dest=wheelhouse/p.name
            if not dest.exists() and archive_valid(p):
                shutil.copyfile(p,dest)
        missing=sorted(n for n in names if not (wheelhouse/n).is_file() or not archive_valid(wheelhouse/n))
        print(json.dumps({"resolved_packages":len(names),"missing":missing},indent=2),flush=True)
        if missing:return
        if not py.is_file():
            print("Demo virtualenv missing; refusing to alter base environment.")
            return
        stop_redundant_prepare()
        env=dict(os.environ,PIP_NO_INDEX="1",PIP_DISABLE_PIP_VERSION_CHECK="1",
                 PYTHONUNBUFFERED="1")
        with (logs/"offline_install.log").open("w") as f:
            result=subprocess.run([str(py),"-m","pip","install","--no-index",
                "--find-links",str(wheelhouse),"--no-build-isolation","--no-cache-dir",
                "-c",str(demo/"constraints.txt"),"hf-libero==0.1.5","imageio[ffmpeg]"],
                stdout=f,stderr=subprocess.STDOUT,env=env)
        if result.returncode:
            raise RuntimeError("Offline pip failed; inspect offline_install.log")
        # Confirm that the original Torch version survived installation.
        info=subprocess.check_output([str(py),"-c","import torch,importlib.metadata as m; print(torch.__version__); print(m.version('hf-libero'))"],text=True).strip().splitlines()
        if info[-2:]!=["2.9.1+cu128","0.1.5"]:
            raise RuntimeError("Unexpected Torch or LIBERO version: "+str(info))
        (demo/"dependencies.txt").write_text(subprocess.check_output([str(py),"-m","pip","freeze"],text=True))
        ready.write_text(json.dumps({"torch":info[-2],"hf_libero":info[-1],
                                    "resolved_archives":len(names)},indent=2))
        print("Offline dependencies installed and verified.",flush=True)
    # Reconstruct exact public asset revision and launch only when complete.
    subprocess.run([str(base/"environments/flowspec/bin/python"),
                    str(demo/"recover_libero_assets.py")],check=True)
    subprocess.run([str(base/"environments/flowspec/bin/python"),
                    str(demo/"launch_libero_offline.py")],check=True)

with (demo/"offline_install.lock").open("a") as lock:
    try:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        print("Offline install already active.");sys.exit(0)
    if "--watch" not in sys.argv:
        main()
    else:
        deadline=time.monotonic()+3300
        while time.monotonic()<deadline:
            main()
            if any(demo.glob("run_20*")):
                print("Rollout submitted or already present.",flush=True)
                break
            print("Awaiting verified staged archives or assets.",flush=True)
            time.sleep(60)
