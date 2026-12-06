import sys, time
from pathlib import Path
root = Path(sys.argv[1]); sys.path.insert(0, str(root))
import numpy as np
from physiotrust import e31c_ambiguity as A
J = A.J

def make_ts(seed, sessions=40, shift=0.3, heavy=True, kinds=None, n_sup=5):
    rng = np.random.default_rng(seed); ts = A.TrainingSet()
    rules = kinds or [("normal", 5.0), ("huber", 3.0), ("laplace", 2.0), ("normal", 2.0), ("huber", 6.0),
                      ("laplace", 4.0), ("normal", 8.0), ("zero", 1.0), ("huber", 1.0), ("normal", 3.0)]
    for _ in range(sessions):
        lvl = rng.normal(shift, 0.6, J)
        noise = rng.standard_t(2, (n_sup, J)) * 0.6 if heavy else rng.normal(0, 0.7, (n_sup, J))
        V = lvl + noise; V[rng.random(V.shape) < 0.15] = np.nan
        B = lvl + rng.normal(0, 0.8, (12, J)); B[rng.random(B.shape) < 0.2] = np.nan
        pr = rng.normal(0, 0.2, J)
        ts.add_session(V, pr, rules, B)
    return ts

def objective(ts, w, ref, conds=A.FAMILY):
    return max(A.risk(ts, e, w) - ref[e] for e in conds)

def brute(ts, step, free, cap):
    G = A.simplex_grid(step, free)
    R = A.grid_risks(ts, G, set(A.FAMILY))
    ref = {e: min(A.risk(ts, e, a) for a in A._a0_weights()) for e in A.FAMILY}
    val = np.max(np.stack([R[e] - ref[e] for e in A.FAMILY]), axis=0)
    val[R["CLEAN"] > cap + 1e-12] = np.inf
    k = int(np.argmin(val)); return G[k], val[k], ref

for seed, kw in ((1, {}), (2, {"shift": 0.0}), (3, {"heavy": False}), (4, {"sessions": 15, "shift": 1.0}), (5, {"n_sup": 3})):
    t = time.time(); ts = make_ts(seed, **kw); fw = A.fit_fold_weights(ts); dt = time.time() - t
    cap = fw["training_clean_cap"]
    wb, vb, ref = brute(ts, 0.002, (0, 1, 2), cap)
    ws, vs, _ = brute(ts, 0.0005, (0, 1), cap)
    om, osh = objective(ts, fw["MIX_T"], ref), objective(ts, fw["SHRINK_T"], ref)
    rc = {k: A.risk(ts, "CLEAN", fw[k]) for k in ("SHRINK_T", "MIX_T", "CLEAN_FIT")}
    Gc = A.simplex_grid(0.002); Rc = A.grid_risks(ts, Gc, {"CLEAN"})["CLEAN"]
    print(f"seed{seed} {kw} fit {dt:.1f}s  MIX_T={np.round(fw['MIX_T'],3)} obj={om:.6f} brute0.002={vb:.6f} gap={om-vb:+.2e} "
          f"| SHRINK_T={np.round(fw['SHRINK_T'],4)} obj={osh:.6f} brute1D0.0005={vs:.6f} gap={osh-vs:+.2e} "
          f"| nest {om <= osh + 1e-6} trimW_shrink={fw['SHRINK_T'][2]} cap_ok {rc['SHRINK_T'] <= cap+1e-12 and rc['MIX_T'] <= cap+1e-12} "
          f"| CLEAN_FIT={np.round(fw['CLEAN_FIT'],3)} gap={rc['CLEAN_FIT']-Rc.min():+.2e} sel={fw['selected_arm']} sums={[float(fw[k].sum()) for k in ('SHRINK_T','MIX_T','CLEAN_FIT')]}")

# degenerate cases
print("== degenerate")
def tryit(name, fn):
    try:
        r = fn(); print(name, "-> returned", {k: (np.round(v, 3).tolist() if isinstance(v, np.ndarray) else v) for k, v in r.items() if k in ("SHRINK_T", "MIX_T", "selected_arm", "training_sessions")})
    except Exception as e:
        print(name, "-> raised", type(e).__name__, str(e)[:80])
tryit("empty TrainingSet", lambda: A.fit_fold_weights(A.TrainingSet()))
def allnan():
    ts = A.TrainingSet(); ts.add_session(np.zeros((5, J)), np.zeros(J), [("normal", 5.0)] * J, np.full((4, J), np.nan)); return A.fit_fold_weights(ts)
tryit("all-NaN targets", allnan)
def nanprior():
    ts = A.TrainingSet(); ts.add_session(np.zeros((5, J)), np.full(J, np.nan), [("normal", 5.0)] * J, np.ones((4, J))); return A.fit_fold_weights(ts)
tryit("all-NaN prior", nanprior)
def single():
    ts = A.TrainingSet(); ts.add_session(np.random.default_rng(0).normal(size=(5, J)), np.zeros(J), [("normal", 5.0)] * J, np.ones((4, J))); return A.fit_fold_weights(ts)
tryit("single session", single)
def emptysupport():
    ts = A.TrainingSet()
    for s in range(5): ts.add_session(np.full((5, J), np.nan), np.zeros(J), [("normal", 5.0)] * J, np.random.default_rng(s).normal(size=(4, J)))
    return A.fit_fold_weights(ts)
tryit("all sessions empty support (all arms identical)", emptysupport)
def infeasible():
    ts = make_ts(1); return {"MIX_T": A.solve_weights(ts, clean_cap=-1.0)}
tryit("infeasible cap", infeasible)
# grid size / determinism
print("coarse grid points", len(A.simplex_grid(0.01)), "edge", len(A.simplex_grid(0.01, (0, 1))))
ts = make_ts(1); a, b = A.fit_fold_weights(ts), A.fit_fold_weights(ts)
print("deterministic", all(np.array_equal(a[k], b[k]) for k in ("SHRINK_T", "MIX_T", "CLEAN_FIT")))
print("float sums exact 1?", [repr(float(w.sum())) for w in A.simplex_grid(0.001)[:0]], max(abs(w.sum() - 1) for w in A.simplex_grid(0.001)))
