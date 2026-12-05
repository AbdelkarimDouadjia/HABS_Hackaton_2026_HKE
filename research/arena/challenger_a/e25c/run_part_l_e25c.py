"""E25C Part L (labels, local CPU; exposed population -> explanatory) per FREEZE_E25C.md. One run, no tuning.

    python -B research/arena/challenger_a/e25c/run_part_l_e25c.py --labels L --participants P --out OUT.json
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

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path[:0] = [str(ROOT), str(HERE), str(ROOT / "research" / "arena" / "challenger_a"),
                str(ROOT / "research" / "arena" / "challenger_a" / "e23c")]
warnings.filterwarnings("ignore")
import e25c_rank as R  # noqa: E402
import run_part_l as E23L  # noqa: E402
from physiotrust import e24c_ordinal as O  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--participants", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    t0 = time.time()
    git = lambda *x: subprocess.run(["git", "-C", str(ROOT), *x], capture_output=True, text=True).stdout.strip()
    code = git("rev-parse", "HEAD")
    dirty = git("status", "--porcelain", "research/arena/challenger_a/e25c", "physiotrust")
    lf = lambda p: hashlib.sha256((HERE / p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    f, ev = E23L.frame(a.labels, a.participants)
    Bn = O.build(f)                                   # frozen E24C numeric references (matched keys)
    num = Bn["pairs"][["pid", "day", "va", "vb", "p_B0", "p_REF", "p_T"]]
    t1 = time.time()
    res = R.evaluate(f, numeric=num)
    dec = R.decide(res)
    out = {"schema": "physiotrust.e25c.part_l/1", "part": "L (labels, local CPU; exposed population; explanatory)",
           "code_sha": code, "worktree_clean_for_code": dirty == "",
           "freeze_lf_sha256": lf("FREEZE_E25C.md"), "module_lf_sha256": lf("e25c_rank.py"),
           "inputs_sha256": {"labels": hashlib.sha256(a.labels.read_bytes()).hexdigest(),
                             "participants": hashlib.sha256(a.participants.read_bytes()).hexdigest()},
           "analysis": res, "decision": dec,
           "runtime_seconds": {"numeric_reference": round(t1 - t0, 1), "e25c": round(time.time() - t1, 1)}}
    a.out.write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print(json.dumps({"decision": dec, "arms": res["arms"], "design": res["design"],
                      "decision_changes": res["decision_changes"], "control": res["control"],
                      "contrasts": res["contrasts"], "runtime": out["runtime_seconds"]}, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
