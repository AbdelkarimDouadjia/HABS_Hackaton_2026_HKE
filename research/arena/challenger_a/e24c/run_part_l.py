"""E24C Part L (labels, local CPU; exposed population -> explanatory) per physiotrust/FREEZE_E24C.md.

    python -B research/arena/challenger_a/e24c/run_part_l.py --labels L --participants P --out OUT.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research" / "arena" / "challenger_a"))
sys.path.insert(0, str(ROOT / "research" / "arena" / "challenger_a" / "e23c"))
warnings.filterwarnings("ignore", category=Warning, module="pandas")
import run_part_l as E23L  # noqa: E402  (E23C labels frame builder, unchanged)
from physiotrust import e24c_ordinal as O  # noqa: E402


def part_s(f, seeds=range(1, 11)) -> dict:
    acc, ll = [], []
    for s in seeds:
        g = f.copy()
        g["fold"] = g.pid.map(lambda p: int(hashlib.sha256(f"{s}:{p}".encode()).hexdigest(), 16) % 5)
        r = O.evaluate(g, None, n_boot=1, n_ctrl=0, with_control=False)
        acc.append(r["contrasts"]["T_vs_REF:acc"]["mean"])
        ll.append(r["contrasts"]["T_vs_REF:ll_reduction"]["mean"])
    return {"seeds": list(seeds), "T_vs_REF_acc": acc, "T_vs_REF_ll_reduction": ll,
            "acc_sd": float(np.std(acc, ddof=1)), "acc_min": float(min(acc)), "acc_max": float(max(acc)),
            "ll_sd": float(np.std(ll, ddof=1))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--participants", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    t0 = time.time()
    freeze = ROOT / "physiotrust" / "FREEZE_E24C.md"
    code = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "physiotrust", "research/arena/challenger_a/e24c/run_part_l.py"],
                           capture_output=True, text=True).stdout.strip()
    f, ev = E23L.frame(a.labels, a.participants)
    res = O.evaluate(f, None)
    dec = O.decide_l(res)
    t1 = time.time()
    dd = O.e23c_scale_challenge(f, ["ctx_order", "ctx_day", "ctx_norm"])
    t2 = time.time()
    ps = part_s(f)
    out = {"schema": "physiotrust.e24c.part_l/1", "part": "L (labels, local CPU; exposed population; explanatory)",
           "code_sha": code, "worktree_clean_for_code": dirty == "",
           "freeze_lf_sha256": hashlib.sha256(freeze.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
           "eligibility": ev, "analysis": res, "decision": dec, "e23c_scale_challenge": dd, "part_s": ps,
           "runtime_seconds": {"primary": round(t1 - t0, 1), "scale_challenge": round(t2 - t1, 1),
                               "part_s": round(time.time() - t2, 1)}}
    a.out.write_text(json.dumps(out, indent=1, default=float) + "\n", encoding="utf-8")
    print(json.dumps({"decision": {k: v for k, v in dec.items()}, "design": res.get("design"),
                      "arms": {k: {m: round(x, 4) for m, x in v.items()} for k, v in res.get("arms", {}).items()},
                      "contrasts": {k: [round(v["mean"], 4)] + [round(x, 4) for x in v["ci95"]]
                                    for k, v in res.get("contrasts", {}).items()},
                      "donor_control": res.get("donor_control"),
                      "scale_challenge": {"arms": dd.get("arm_mean_dd_concordance"), "dd": dd.get("dd"),
                                          "contrasts": dd.get("contrasts")},
                      "part_s": {k: ps[k] for k in ("acc_sd", "acc_min", "acc_max", "ll_sd")},
                      "runtime": out["runtime_seconds"]}, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
