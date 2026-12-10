"""SASS-level diff of two triton cache dirs: for every kernel_name+keydir
entry, run cuobjdump -sass on both cubins and report whether the SASS
(instruction stream) is identical. cubin byte diffs can come from embedded
debug metadata (paths); SASS identity is what matters for numerics.
Usage: python3 scripts/scratch_sass_diff.py <dirA/triton> <dirB/triton> [cuobjdump]
"""
import re, subprocess, sys
from pathlib import Path

CUOBJDUMP = sys.argv[3] if len(sys.argv) > 3 else (
    "/cluster/data/users/yjy/FlowSpec/environments/flowspec/lib/python"
    "3.12/site-packages/triton/backends/nvidia/bin/cuobjdump")


def scan(root: Path):
    out = {}
    for kd in sorted(root.iterdir()):
        if not kd.is_dir():
            continue
        for f in sorted(kd.glob("*.cubin")):
            out[(f.name[:-6], kd.name)] = f
    return out


def sass(p: Path):
    r = subprocess.run([CUOBJDUMP, "-sass", str(p)],
                       capture_output=True, text=True, timeout=60)
    if r.returncode != 0:
        return None
    # keep only instruction lines: drop comments/headers/section banners
    keep = []
    for l in r.stdout.splitlines():
        s = l.strip()
        if not s or s.startswith("//") or s.startswith(".") \
                or "Function :" in s or "section" in s.lower():
            continue
        keep.append(s)
    return "\n".join(keep)


def main():
    A = scan(Path(sys.argv[1]))
    B = scan(Path(sys.argv[2]))
    common = sorted(set(A) & set(B))
    only_a = sorted(set(A) - set(B))
    only_b = sorted(set(B) - set(A))
    identical, differ, errors = 0, [], []
    for k in common:
        try:
            sa, sb = sass(A[k]), sass(B[k])
        except Exception as e:
            errors.append((k, repr(e)[:120]))
            continue
        if sa is None or sb is None:
            errors.append((k, "cuobjdump failed"))
        elif sa == sb:
            identical += 1
        else:
            la, lb = sa.splitlines(), sb.splitlines()
            nd = sum(1 for x, y in zip(la, lb) if x != y)
            nd += abs(len(la) - len(lb))
            differ.append((k[0][:60], k[1][:12], len(la), len(lb), nd))
    print(f"common={len(common)} only_A={len(only_a)} only_B={len(only_b)}")
    print(f"SASS-identical={identical} SASS-differ={len(differ)} errors={len(errors)}")
    for d in differ[:20]:
        print("DIFFER:", d)
    for e in errors[:10]:
        print("ERROR:", e)


if __name__ == "__main__":
    main()