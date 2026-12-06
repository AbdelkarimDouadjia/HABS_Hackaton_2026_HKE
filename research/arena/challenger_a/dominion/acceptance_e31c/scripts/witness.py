"""Held/training separation witness on the fixture frame: full session_records pipeline, fold 0 compared."""
import pickle, sys, time
from pathlib import Path
root = Path(sys.argv[1]); S = Path(sys.argv[2]); sys.path.insert(0, str(root))
import numpy as np, warnings
warnings.simplefilter("ignore")
from physiotrust import e31c_ambiguity as A, engine as E, study
from physiotrust.method import session_models as sm
frame = pickle.load(open(S / "fx_frame.pkl", "rb"))
cfg = E.config()
outer = sm.folds(frame, study.OUTER_FOLDS, "session-outer", cfg["seed"])
F0 = int(sorted(outer.unique())[0])
held_idx = frame.index[outer == F0]; train_idx = frame.index[outer != F0]
T = [c for c in E.TARGETS if c in frame.columns]
print("targets", len(T), "fold", F0, "held rows", len(held_idx), "train rows", len(train_idx))
def run(fr):
    t = time.time(); recs, meta = A.session_records(fr, cfg); return recs, meta, time.time() - t
def fold_view(recs, meta, f):
    fw = meta["folds"][f]
    sc = np.array([[r["score"][(a, p)] for a in A.ARMS for p in A.VARIANTS] for r in recs if r["fold"] == f])
    return fw, sc
rng = np.random.default_rng(99)
recs0, meta0, t0 = run(frame)
print("baseline session_records seconds", round(t0, 1), "sessions", len(recs0))
# (a) change held-fold targets drastically
fh = frame.copy()
fh.loc[held_idx, T] = frame.loc[held_idx, T].to_numpy() * -2.0 + rng.normal(0, 5, (len(held_idx), len(T)))
fh.loc[held_idx, T] = fh.loc[held_idx, T].where(frame.loc[held_idx, T].notna())
recs1, meta1, _ = run(fh)
w0, s0 = fold_view(recs0, meta0, F0); w1, s1 = fold_view(recs1, meta1, F0)
same = all(np.array_equal(list(w0["weights"][k].values()), list(w1["weights"][k].values())) for k in w0["weights"])
print("(a) held targets changed: fold weights identical", same, "| cap identical", w0["training_clean_cap"] == w1["training_clean_cap"],
      "| selected identical", w0["selected_arm"] == w1["selected_arm"], "| training_max_regret identical", w0["training_max_regret"] == w1["training_max_regret"],
      "| held scores changed", bool(np.nanmax(np.abs(s0 - s1)) > 1e-6) if s0.shape == s1.shape else "shape differs")
print("    weights fold0", {k: {b: round(v, 4) for b, v in w0["weights"][k].items()} for k in w0["weights"]})
# (b) change training-participant targets (sanity: weights can move)
ft = frame.copy()
ft.loc[train_idx, T] = frame.loc[train_idx, T].to_numpy() + rng.standard_t(1.5, (len(train_idx), len(T))) * 2.0
ft.loc[train_idx, T] = ft.loc[train_idx, T].where(frame.loc[train_idx, T].notna())
recs2, meta2, _ = run(ft)
w2, _ = fold_view(recs2, meta2, F0)
moved = {k: not np.array_equal(list(w0["weights"][k].values()), list(w2["weights"][k].values())) for k in w0["weights"]}
print("(b) training targets changed: weights moved", moved, "cap moved", w0["training_clean_cap"] != w2["training_clean_cap"])
print("    weights fold0 after", {k: {b: round(v, 4) for b, v in w2["weights"][k].items()} for k in w2["weights"]})
