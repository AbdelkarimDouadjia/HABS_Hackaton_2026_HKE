import pickle, sys, time, warnings
from pathlib import Path
root = Path(sys.argv[1]); S = Path(sys.argv[2]); sys.path.insert(0, str(root))
warnings.simplefilter("ignore")
import numpy as np
from threadpoolctl import threadpool_limits
from physiotrust import e31c_ambiguity as A, e30c_reference as R30, engine as E
frame = pickle.load(open(S / "fx_frame.pkl", "rb")); cfg = E.config()
with threadpool_limits(limits=1):
    t = time.time(); R30.session_records(frame, cfg); t30 = time.time() - t
    t = time.time(); recs, meta = A.session_records(frame, cfg); t31 = time.time() - t
    print(f"fixture session_records: E30C {t30:.1f}s  E31C {t31:.1f}s  ratio {t31/t30:.2f}")
    # realistic-size synthetic TrainingSet for the grid solver: 82 sessions x 38 queries
    rng = np.random.default_rng(0); ts = A.TrainingSet()
    rules = [("normal", 5.0), ("huber", 3.0), ("laplace", 2.0)] * 3 + [("normal", 4.0)]
    t = time.time()
    for _ in range(82):
        lvl = rng.normal(0.2, 0.6, A.J); V = lvl + rng.normal(0, .7, (5, A.J)); V[rng.random(V.shape) < .15] = np.nan
        B = lvl + rng.normal(0, .8, (38, A.J)); B[rng.random(B.shape) < .2] = np.nan
        ts.add_session(V, rng.normal(0, .2, A.J), rules, B)
    tb = time.time() - t
    t = time.time(); fw = A.fit_fold_weights(ts); tf = time.time() - t
    print(f"realistic TrainingSet build {tb:.1f}s, fit_fold_weights {tf:.1f}s per fold (x4 folds = {4*tf:.0f}s); cells CLEAN {len(ts.stacked('CLEAN')[0])}")
