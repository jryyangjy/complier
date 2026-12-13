"""Inline test runner (no pytest in env): import each tests/test_*.py, run all
argument-less test_* functions, report per-file and total PASS/FAIL."""
import importlib.util
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

files = sorted((ROOT / "tests").glob("test_*.py"))
total_pass = total_fail = 0
failures = []
for path in files:
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except Exception:
        total_fail += 1
        failures.append((path.name, "<import>", traceback.format_exc()))
        print(f"[IMPORT-FAIL] {path.name}")
        continue
    n_pass = n_fail = 0
    for name in sorted(dir(mod)):
        if not name.startswith("test_"):
            continue
        fn = getattr(mod, name)
        if not callable(fn):
            continue
        try:
            fn()
            n_pass += 1
        except Exception:
            n_fail += 1
            failures.append((path.name, name, traceback.format_exc()))
    total_pass += n_pass
    total_fail += n_fail
    print(f"{path.name}: {n_pass} pass, {n_fail} fail")

print(f"\nTOTAL: {total_pass}/{total_pass + total_fail} PASS "
      f"({len(files)} files)")
if failures:
    print("\n--- FAILURES ---")
    for fname, tname, tb in failures:
        print(f"\n=== {fname}::{tname} ===\n{tb}")
    sys.exit(1)