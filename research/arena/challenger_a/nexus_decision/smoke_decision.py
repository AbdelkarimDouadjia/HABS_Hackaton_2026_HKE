"""Synthetic smoke for decision_study.py (no HABS data)."""
import sys, time, warnings
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[3]))
import numpy as np
import decision_study as S
from physiotrust import synthetic, engine as E
from physiotrust.method import session_models as sm
warnings.simplefilter("ignore")
frame = synthetic.cohort(n_people=48, seed=5)
outer = sm.folds(frame, 4, "session-outer", E.config()["seed"])
t = time.time()
part = S.fold((sorted(outer.unique())[0], frame, outer))
for kind in ("risk", "action"):
    print(kind, {p: {k: round(v, 3) for k, v in S.rates(part["res"][kind]["rows"][p]).items()} for p in S.POLICIES})
r = part["res"]["risk"]["rows"]
assert S.rates(r["REVIEW"])["action"] == 0 and S.rates(r["POINT"])["action"] > 0.9
print("ok", round(time.time() - t, 1), "s")
