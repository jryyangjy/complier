#!/usr/bin/env python3
"""Recover LIBERO public assets from verified upstream sources, without credentials.

Each file is verified against the exact Hugging Face dataset revision's Git
blob or LFS SHA256. Only complete verified asset trees are admitted.
"""
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

base=Path("/cluster/data/users/yjy/FlowSpec")
demo=base/"artifacts/libero_demo"
reference=demo/"asset_checkout"
rev="0b3ea86be5fe169d0fd036ae63d1070ec09e90f6"
upstream=demo/"upstream_libero/libero/libero/assets"
incoming=demo/"local_assets"
cache=base/"cache/huggingface/hub/datasets--lerobot--libero-assets/blobs"
target=demo/"verified_libero_assets"
target.mkdir(exist_ok=True)
ready=demo/"verified_assets.json"

def git(*a):
    return subprocess.check_output(["git","-C",str(reference),*a])

assert git("rev-parse","HEAD").decode().strip()==rev
entries=[]
for row in git("ls-tree","-r","-z",rev).split(b"\0"):
    if not row: continue
    meta,p=row.split(b"\t",1)
    mode,typ,sha=meta.decode().split()
    rel=Path(p.decode())
    assert not rel.is_absolute() and ".." not in rel.parts
    if rel.name==".gitattributes": continue
    assert typ=="blob" and mode in {"100644","100755"}
    entries.append((rel,sha))

verified,missing=[],[]
for rel,sha in entries:
    raw=git("cat-file","blob",sha)
    if raw.startswith(b"version https://git-lfs.github.com/spec/v1\n"):
        fields=dict(line.split(" ",1) for line in raw.decode().strip().splitlines())
        oid=fields["oid"].removeprefix("sha256:")
        size=int(fields["size"])
        def matches(p):
            if not p.is_file() or p.stat().st_size!=size: return False
            h=hashlib.sha256()
            with p.open("rb") as f:
                for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
            return h.hexdigest()==oid
        dest=target/rel
        for src in (dest,cache/oid,upstream/rel,incoming/rel):
            if matches(src):
                if src!=dest:
                    dest.parent.mkdir(parents=True,exist_ok=True)
                    shutil.copyfile(src,dest)
                verified.append(str(rel))
                break
        else: missing.append({"path":str(rel),"sha256":oid,"bytes":size})
    else:
        assert hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()==sha
        dest=target/rel
        dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists() or dest.read_bytes()!=raw: dest.write_bytes(raw)
        verified.append(str(rel))
result={"revision":rev,"total":len(entries),"verified":len(verified),"missing":missing}
(demo/"asset_verification.json").write_text(json.dumps(result,indent=2))
if not missing:
    ready.write_text(json.dumps({"revision":rev,"files":len(verified),"root":str(target)},indent=2))
print(json.dumps({"revision":rev,"verified":len(verified),"total":len(entries),"missing":len(missing)},indent=2))
