"""E30C extra checks requested by the independent audit (AUDIT_E30C.md), run on the retrieved receipt.

They are reported next to the frozen scorer verdict (`score_e30c/1`), never in place of it:
  P1  every reported interval satisfies lower <= mean <= upper (the scorer only checks lower <= upper);
  P2  the PERSONAL / apply_eb parity on CLEAN is finite and <= 1e-9 (a NaN would be hidden by max()).
Aggregates only: the receipt holds no participant-level value.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path


def _intervals(node, path=""):
    if isinstance(node, dict):
        if "mean" in node and isinstance(node.get("ci95"), list) and len(node["ci95"]) == 2:
            yield path, node["mean"], node["ci95"]
        for k, v in node.items():
            yield from _intervals(v, f"{path}/{k}")
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from _intervals(v, f"{path}[{i}]")


def check(receipt: dict) -> dict:
    a = (receipt.get("E30C") or {}).get("analysis") or {}
    bad, n = [], 0
    for path, m, (lo, hi) in _intervals(a):
        n += 1
        ok = all(isinstance(x, (int, float)) and math.isfinite(x) for x in (m, lo, hi)) and lo <= m <= hi
        if not ok:
            bad.append(path)
    par = (a.get("meta") or {}).get("personal_parity_max_abs")
    p2 = isinstance(par, (int, float)) and math.isfinite(par) and par <= 1e-9
    return {"P1_intervals_checked": n, "P1_bad": bad, "P1_ok": n > 0 and not bad,
            "P2_parity": par, "P2_ok": p2}


if __name__ == "__main__":
    r = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    out = check(r)
    print(json.dumps(out, indent=1))
    sys.exit(0 if out["P1_ok"] and out["P2_ok"] else 1)
