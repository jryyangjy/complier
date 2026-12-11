"""B=2 EXHAUSTIVE capture vs DEFAULT (table_iter5) per-slot perf comparison.

Matches cache_keys by parsing the stringified (device, dtype, *shape) tuple,
NOT by short prefixes (ambiguous: multiple keys share the first 40 chars).
Offline analysis only — reads artifact tables, no GPU needed.
"""
import ast
import json

EXH = ("/cluster/data/users/yjy/FlowSpec/artifacts/"
       "task25z25_t25z36_att1_1797018806/gemm_pw_table.json")
DEF = "/cluster/data/users/yjy/FlowSpec/artifacts/task25m/table_iter5.json"


def parse_key(ck):
    """'[('cuda', 'torch.bfloat16', 100, 720, 720, ...)]' -> tuple, or None."""
    try:
        v = ast.literal_eval(ck)
    except (ValueError, SyntaxError):
        return ("RAW", ck)
    return v


def norm(ck):
    v = parse_key(ck)
    if isinstance(v, tuple) and len(v) == 1:
        v = v[0]
    return repr(v)


def main():
    exh = json.load(open(EXH))
    default = json.load(open(DEF))

    exh_index = {}
    for op, cks in exh["choices"].items():
        for ck, eprecs in cks.items():
            exh_index.setdefault(op, {})[norm(ck)] = (ck, eprecs)

    total_exh = total_def = 0.0
    rows = []
    for op, cks in default["choices"].items():
        for ck, dprecs in cks.items():
            nk = norm(ck)
            match = exh_index.get(op, {}).get(nk)
            assert match is not None, f"no EXH match: {op} {nk[:80]}"
            ek, eprecs = match
            for prec, dslot in dprecs.items():
                dw = min(dslot.items(), key=lambda kv: kv[1])
                eslot = eprecs.get(prec)
                assert eslot is not None, f"no EXH prec: {op} {nk[:60]} {prec}"
                ew = min(eslot.items(), key=lambda kv: kv[1])
                gain = dw[1] - ew[1]
                total_def += dw[1]
                total_exh += ew[1]
                rows.append((gain, prec, dw[0], ew[0], dw[1], ew[1], len(eslot)))

    rows.sort(reverse=True)
    print(f"{'gain_us':>9} {'prec':>5} {'DEF winner':>34} {'EXH winner':>34} "
          f"{'def_t':>9} {'exh_t':>9} ncand")
    for g, p, dn, en, dt, et, n in rows:
        print(f"{g * 1000:9.2f} {p:>5} {dn:>34} {en:>34} {dt:9.6f} {et:9.6f} {n}")
    print(f"TOTAL predict: def={total_def:.6f} exh={total_exh:.6f} "
          f"gain={(total_def - total_exh) * 1000:.2f}us "
          f"({(total_def - total_exh) / total_def * 100:.2f}%)")


if __name__ == "__main__":
    main()