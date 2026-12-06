"""Training-only safety frontier on ONE declared synthetic training set (for the demo panel and the paper figure).

    python -B make_frontier.py        -> SYNTHETIC_FRONTIER.json

Global shrinkage lam_g on a 0.01 grid gives (training clean risk, training signed max regret); the Pareto-efficient
points form the frontier. The four tuned arms are fitted on the same training set. Nothing here touches real data.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import e32a_pooling as E  # noqa: E402

SEED, SESSIONS, SIGNAL = 1, 80, (1.0, 0.5, 0.0, 0.3)


def main() -> dict:
    ts = E.synthetic_training(seed=SEED, sessions=SESSIONS, signal=SIGNAL)
    ref, cap = E.references(ts)
    curve = [{"lam_g": float(g), "clean": E.risk(ts, "CLEAN", np.full(4, g)),
              "max_regret": max(E.risk(ts, e, np.full(4, g)) - ref[e] for e in E.SIGNED)} for g in E.LAM_GRID]
    f = E.fit_fold(ts)
    arms = {}
    for a in ("SHRINK_T", "CLIP_T", "MOD_T", "PP_T", "PPC_T"):
        v = f[a]
        arms[a] = {"clean": v["training_clean"], "max_regret": v["training_max_regret"],
                   "lam": [round(x, 4) for x in v["lam"]], "effective_parameters": v["effective_parameters"],
                   **({"radius": v["radius"]} if "radius" in v else {}), **({"tau": v["tau"]} if a in ("PP_T", "PPC_T") else {})}
    a0 = {a: {"clean": E.a0_risk(ts, "CLEAN")[a],
              "max_regret": max(E.a0_risk(ts, e)[a] - ref[e] for e in E.SIGNED)} for a in ("POP", "PERSONAL")}
    out = {"evidence_class": "SYNTHETIC training set; illustrates the method, says nothing about physiology",
           "generator": {"seed": SEED, "sessions": SESSIONS, "signal_by_modality": dict(zip(E.MODS, SIGNAL))},
           "clean_cap": cap, "curve": curve, "frontier": E.training_frontier(ts), "arms": arms, "a0": a0}
    (HERE / "SYNTHETIC_FRONTIER.json").write_text(json.dumps(out, indent=1, default=float) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    o = main()
    print({a: (round(v["clean"], 5), round(v["max_regret"], 5), v["effective_parameters"]) for a, v in o["arms"].items()},
          o["a0"], "cap", round(o["clean_cap"], 5), "frontier pts", len(o["frontier"]))
