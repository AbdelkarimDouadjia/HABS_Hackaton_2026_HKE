"""LEVIATHAN §7: modality heterogeneity in the pinned E30C receipt (post-hoc, descriptive, exposed population).

    python -B research/arena/challenger_a/leviathan/modality_heterogeneity.py

Reads only aggregate per-modality MAEs from e30c/mounted/physiotrust_e30c_study.json (sha256 pinned below). Regret is
computed per modality against the best of the seven E30C arms in that modality and condition, exactly as
dominion/regret_analysis.py does for the equal-modality endpoint. Writes MODALITY_HETEROGENEITY.json.

Caveats carried into the JSON: chosen after the receipt was seen; per-modality means are averaged over sessions where
the modality is available, so they do NOT recombine into the participant-balanced equal-modality endpoint when
availability differs; normalised MAE levels are not comparable across modalities as sensor quality.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RECEIPT = HERE.parent / "e30c" / "mounted" / "physiotrust_e30c_study.json"
RECEIPT_SHA256 = "db9e12e5d1c60154"   # prefix; the full hash is checked against dominion/E30C_REGRET_ANALYSIS.json


def analyse() -> dict:
    raw = RECEIPT.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    pinned = json.loads((HERE.parent / "dominion" / "E30C_REGRET_ANALYSIS.json").read_text(encoding="utf-8"))
    if not sha.startswith(RECEIPT_SHA256) or pinned["source"]["receipt_sha256"] != sha:
        raise SystemExit("receipt hash differs from the pinned E30C receipt")
    a = json.loads(raw)["E30C"]["analysis"]
    mm = a["mae_modality"]
    conds, arms = list(mm), list(mm["CLEAN"])
    mods = list(mm["CLEAN"]["POP"])
    out = {"source": {"receipt": "e30c/mounted/physiotrust_e30c_study.json", "sha256": sha},
           "evidence_class": "measured aggregates, post-hoc descriptive (exposed E19 population)",
           "caveats": ["chosen after the receipt was seen; selects no method",
                       "per-modality means do not recombine into the equal-modality endpoint when availability "
                       "differs across sessions",
                       "a larger normalised EDA MAE is not evidence of poorer EDA sensor quality",
                       "max regret against the best of the seven E30C arms per modality and condition"],
           "modalities": {}}
    for m in mods:
        clean_pop, clean_per = mm["CLEAN"]["POP"][m], mm["CLEAN"]["PERSONAL"][m]
        ref = {e: min(mm[e][x][m] for x in arms) for e in conds}
        mr = {x: max(mm[e][x][m] - ref[e] for e in conds) for x in arms}
        best = min(mr, key=mr.get)
        out["modalities"][m] = {
            "clean_POP": clean_pop, "clean_PERSONAL": clean_per,
            "clean_relative_improvement_pct": 100 * (clean_pop - clean_per) / clean_pop,
            "max_regret": mr, "best_max_regret_arm": best, "best_max_regret": mr[best],
            "worst_condition_of_PERSONAL": max(conds, key=lambda e: mm[e]["PERSONAL"][m] - ref[e])}
    return out


if __name__ == "__main__":
    res = analyse()
    (HERE / "MODALITY_HETEROGENEITY.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    for m, v in res["modalities"].items():
        print(f"{m:12s} POP {v['clean_POP']:.6f} PERSONAL {v['clean_PERSONAL']:.6f} "
              f"gain {v['clean_relative_improvement_pct']:.4f}%  best max-regret {v['best_max_regret_arm']} "
              f"{v['best_max_regret']:.6f}  PERSONAL worst {v['worst_condition_of_PERSONAL']}")
