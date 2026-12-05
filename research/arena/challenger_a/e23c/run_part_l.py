"""E23C Part L (labels, local) + Part S (fold-seed full-pipeline sensitivity) + descriptive labels C1.

    python -B research/arena/challenger_a/e23c/run_part_l.py --labels L --participants P --out OUT.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research" / "arena" / "challenger_a"))
import calibration_boundary as CB  # noqa: E402
from physiotrust import e23c_interaction as E  # noqa: E402
from physiotrust.raw import extract as X  # noqa: E402


def frame(labels: Path, participants: Path):
    elig, ev = CB.allowlist(labels, participants)
    f = CB.load(labels, elig)
    f["ctx_order"] = f.order.astype(float)
    f["ctx_day"] = f.day.astype(float)
    f["ctx_duration"] = np.nan
    f["ctx_exposure"] = 1.0
    for c in X.FEATURES:
        f[c] = np.nan
    return f, ev


def part_s(f, seeds=range(1, 21)) -> dict:
    vals = []
    for s in seeds:
        g = f.copy()
        g["fold"] = g.pid.map(lambda p: int(hashlib.sha256(f"{s}:{p}".encode()).hexdigest(), 16) % 5)
        p = CB.predictions(g)
        vals.append(CB.concordance(p, ["A1", "B1"], {"d": ("A1", "B1")}, n_boot=1)["contrasts"]["d"]["mean"])
    v = np.asarray(vals)
    return {"seeds": list(seeds), "A1_minus_B1_point_estimates": vals, "sd": float(v.std(ddof=1)),
            "min": float(v.min()), "max": float(v.max()), "frozen_original_fold_estimate": 0.04220}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--participants", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    t0 = time.time()
    freeze = ROOT / "physiotrust" / "FREEZE_E23C.md"
    f, ev = frame(a.labels, a.participants)
    res = E.evaluate(f, E.CTX_L, None, with_e22_c1=True)
    dec = E.decide(res, "L")
    out = {"schema": "physiotrust.e23c.part_l/1", "part": "L (labels, local CPU; exposed population)",
           "freeze_lf_sha256": hashlib.sha256(freeze.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
           "eligibility": ev, "analysis": res, "decision": dec, "part_s": part_s(f),
           "runtime_seconds": round(time.time() - t0, 1)}
    a.out.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"decision": dec, "dd": {k: v for k, v in res.get("dd", {}).items() if k != "contrasts"},
                      "contrasts": res.get("dd", {}).get("contrasts"), "wp": res.get("wp_taste_control"),
                      "c1": {k: v for k, v in res.get("e22_closure", {}).get("c1", {}).items() if k != "group_sizes"},
                      "part_s": {k: out["part_s"][k] for k in ("sd", "min", "max")}}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
