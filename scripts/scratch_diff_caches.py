"""Offline diff of two triton cache dirs: kernel_name -> (source hash,
cubin hash). Reports population diffs and same-kernel drift."""
import hashlib, json, sys
from pathlib import Path


def scan(root: Path):
    out = {}
    if not root.exists():
        return out
    for kd in sorted(root.iterdir()):
        if not kd.is_dir():
            continue
        for f in sorted(kd.iterdir()):
            if not f.name.endswith(".cubin"):
                continue
            kn = f.name[:-len(".cubin")]
            src = kd / (kn + ".source")
            def h(p):
                if not p.exists():
                    return None
                data = p.read_bytes()
                if p.suffix == ".source":
                    # strip #loc debug metadata: embeds the absolute
                    # generated-code path (cache-dir-specific), not code
                    lines = [l for l in data.split(b"\n")
                             if not l.startswith(b"#loc")]
                    data = b"\n".join(lines)
                return hashlib.sha256(data).hexdigest()[:16]
            out.setdefault(kn, []).append({
                "keydir": kd.name[:12], "cubin": h(f),
                "source": h(src), "ttgir": h(kd / (kn + ".ttgir"))})
    return out


def main():
    a, b = Path(sys.argv[1]), Path(sys.argv[2])
    A, B = scan(a), scan(b)
    ka, kb = set(A), set(B)
    only_a = sorted(ka - kb)
    only_b = sorted(kb - ka)
    common = ka & kb
    src_drift, bin_drift, multi = [], [], []
    for kn in sorted(common):
        la, lb = A[kn], B[kn]
        if len(la) > 1 or len(lb) > 1:
            multi.append((kn, len(la), len(lb)))
        sa = {e["source"] for e in la}
        sb = {e["source"] for e in lb}
        ca = {e["cubin"] for e in la}
        cb = {e["cubin"] for e in lb}
        if sa != sb:
            src_drift.append((kn, sorted(x or "-" for x in sa),
                              sorted(x or "-" for x in sb)))
        elif ca != cb:
            bin_drift.append((kn, sorted(x or "-" for x in ca),
                              sorted(x or "-" for x in cb)))
    print(json.dumps({
        "n_kernels_A": len(ka), "n_kernels_B": len(kb),
        "only_in_A": only_a, "only_in_B": only_b,
        "n_common": len(common),
        "source_drift": src_drift, "binary_drift_same_source": bin_drift,
        "multi_entry_kernels": multi[:20],
    }, indent=1))


if __name__ == "__main__":
    main()