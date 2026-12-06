"""E32A synthetic operating characteristics (synthetic data only; no participant data; selects nothing on real data).

    python -B synthetic_oc.py [replicates]

For each truth (homogeneous vs heterogeneous personal signal across modalities) and replicate: fit every tuned arm on
an 80-session synthetic training set, then score signed max regret (reference: the A0 arms on the TEST set) on 200
fresh synthetic test sessions. Writes SYNTHETIC_OC.json. This characterises the method under declared synthetic truths;
it is not evidence about physiology.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import e32a_pooling as E  # noqa: E402

TRUTHS = {"homogeneous": (0.5, 0.5, 0.5, 0.5), "heterogeneous": (1.0, 0.5, 0.0, 0.3)}


def test_max_regret(test, sol) -> dict:
    ref, _ = E.references(test)
    lam = np.asarray(sol["lam"], float)
    r = sol.get("radius", np.inf)
    per = {e: E.risk(test, e, lam, r) - ref[e] for e in E.SIGNED}
    return {"max_regret": max(per.values()), "clean": E.risk(test, "CLEAN", lam, r)}


def run(reps: int = 4) -> dict:
    out = {"design": {"train_sessions": 80, "test_sessions": 200, "replicates": reps, "truths": TRUTHS,
                      "evidence_class": "synthetic operating characteristic"}, "results": {}}
    for name, sig in TRUTHS.items():
        rows = []
        for rep in range(reps):
            t0 = time.time()
            tr = E.synthetic_training(seed=1000 + rep, sessions=80, signal=sig)
            te = E.synthetic_training(seed=5000 + rep, sessions=200, signal=sig)
            f = E.fit_fold(tr)
            row = {a: test_max_regret(te, f[a]) for a in ("SHRINK_T", "CLIP_T", "MOD_T", "PP_T", "PPC_T")}
            ref, _ = E.references(te)
            pers = {e: E.a0_risk(te, e)["PERSONAL"] - ref[e] for e in E.SIGNED}
            row["PERSONAL"] = {"max_regret": max(pers.values()), "clean": E.a0_risk(te, "CLEAN")["PERSONAL"]}
            row["PP_T_tau"] = f["PP_T"]["tau"]
            row["PPC_T_tau"] = f["PPC_T"]["tau"]
            row["PPC_T_effective_parameters"] = f["PPC_T"]["effective_parameters"]
            row["CLIP_T_radius"] = f["CLIP_T"]["radius"]
            row["PP_T_effective_parameters"] = f["PP_T"]["effective_parameters"]
            row["seconds"] = time.time() - t0
            rows.append(row)
            print(name, rep, {a: round(row[a]["max_regret"], 5) for a in ("SHRINK_T", "CLIP_T", "MOD_T", "PP_T", "PPC_T")},
                  "tau", row["PP_T_tau"], row["PPC_T_tau"], "eff", row["PP_T_effective_parameters"],
                  row["PPC_T_effective_parameters"], "r", row["CLIP_T_radius"], f"{row['seconds']:.0f}s",
                  flush=True)
        diff = [r["SHRINK_T"]["max_regret"] - r["PP_T"]["max_regret"] for r in rows]
        dclean = [r["PP_T"]["clean"] - r["PERSONAL"]["clean"] for r in rows]
        dppc = [r["CLIP_T"]["max_regret"] - r["PPC_T"]["max_regret"] for r in rows]
        out["results"][name] = {"replicates": rows, "SHRINK_minus_PP": diff, "mean_SHRINK_minus_PP": float(np.mean(diff)),
                                "CLIP_minus_PPC": dppc, "mean_CLIP_minus_PPC": float(np.mean(dppc)),
                                "clean_PP_minus_PERSONAL": dclean,
                                "clean_PPC_minus_PERSONAL": [r["PPC_T"]["clean"] - r["PERSONAL"]["clean"] for r in rows],
                                "best_arm_by_test_max_regret": [min(("SHRINK_T", "CLIP_T", "MOD_T", "PP_T", "PPC_T"),
                                                                    key=lambda a: r[a]["max_regret"]) for r in rows]}
    return out


if __name__ == "__main__":
    res = run(int(sys.argv[1]) if len(sys.argv) > 1 else 4)
    (HERE / "SYNTHETIC_OC.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
