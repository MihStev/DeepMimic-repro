"""Minimal test runner: runs every test_* function of a module, reports TODO for NotImplementedError."""
import sys
import traceback


def run(namespace):
    counts = {"OK": 0, "TODO": 0, "FAIL": 0}
    for name, fn in list(namespace.items()):
        if not (name.startswith("test_") and callable(fn)):
            continue
        try:
            fn()
            status, detail = "OK", ""
        except NotImplementedError:
            status, detail = "TODO", "not implemented yet"
        except Exception as exc:
            status = "FAIL"
            frame = traceback.extract_tb(exc.__traceback__)[-1]
            detail = f"{type(exc).__name__}: {exc} (line {frame.lineno}: {frame.line})"
        counts[status] += 1
        print(f"{status:<5} {name}" + (f"  {detail}" if detail else ""))
    print(" | ".join(f"{k} {v}" for k, v in counts.items()))
    sys.exit(1 if counts["FAIL"] or counts["TODO"] else 0)
