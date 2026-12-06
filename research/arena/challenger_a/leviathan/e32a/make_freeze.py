"""Pin the E32A design, engine, tests and synthetic evidence (LF SHA-256). python -B make_freeze.py [--check]"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILES = ("E32A_DESIGN.md", "e32a_pooling.py", "test_e32a.py", "synthetic_oc.py", "make_frontier.py",
         "SYNTHETIC_OC.json", "SYNTHETIC_FRONTIER.json")
NOTE = ("SYNTHETIC_OC.json was produced before a reporting-only fix in solve_ppc (tau = inf objective was NaN; "
        "fitted lambdas were unaffected because no sweep runs at tau = inf).")


def pins() -> dict:
    d = {f: hashlib.sha256((HERE / f).read_bytes().replace(b"\r\n", b"\n")).hexdigest() for f in FILES}
    return {"id": "E32A", "status": "design frozen; not run; no runner or scorer yet", "date": "2026-12-06",
            "files_lf_sha256": d,
            "manifest_sha256": hashlib.sha256("".join(f"{k}\t{d[k]}\n" for k in sorted(d)).encode()).hexdigest(),
            "note": NOTE}


if __name__ == "__main__":
    out = HERE / "E32A_FREEZE.json"
    cur = pins()
    if "--check" in sys.argv:
        ok = json.loads(out.read_text(encoding="utf-8")) == cur
        print("E32A freeze", "OK" if ok else "DIFFERS")
        sys.exit(0 if ok else 1)
    out.write_text(json.dumps(cur, indent=1) + "\n", encoding="utf-8")
    print(cur["manifest_sha256"])
