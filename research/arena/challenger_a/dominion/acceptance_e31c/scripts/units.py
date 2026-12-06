import sys, itertools, time
from pathlib import Path
root = Path(sys.argv[1]); sys.path.insert(0, str(root))
import numpy as np
from physiotrust import e31c_ambiguity as A, e30c_reference as R30
J = A.J
out = {}

# ---------------- #5 slot semantics, adversarial missingness
print("== #5 slot")
V = np.array([[np.nan]*J,                                         # row 0 empty
              [np.nan, 0.1, np.nan, 0.2, np.nan, np.nan, 0.3, np.nan, np.nan, np.nan],   # slot: 3 observed
              [1.0]*J,
              [0.5, np.nan, 0.5, np.nan, 0.5, 0.5, np.nan, np.nan, 0.5, np.nan],
              [np.nan]*J])
for k in ("SLOT_SPIKE_POS", "SLOT_SPIKE_NEG"):
    W = A.perturb(V, k)
    nan_same = np.array_equal(np.isnan(W), np.isnan(V))
    d = np.nan_to_num(W - V)
    rows = sorted({int(i) for i in np.nonzero(d)[0]})
    print(k, "nan_pattern_same", nan_same, "rows_changed", rows, "n_changed", int((d != 0).sum()),
          "values", sorted(set(np.round(d[d != 0], 9).tolist())), "input_unchanged", np.isnan(V[0]).all())
acc = A.slot_accounting(V)
print("accounting", acc)
# expected: valid_clips 3 (rows 1,2,3), slot_row 1, affected 3, unavailable_on_slot_but_observed_elsewhere = coords observed anywhere (all 10: col7,9 observed in row2) minus 3 = 7
exp = {"nominal_clips": 5, "valid_clips": 3, "slot_perturbed": 1, "slot_row": 1, "affected_coordinates": 3,
       "unavailable_on_slot_but_observed_elsewhere": 7, "coordinates_with_support": 10}
print("accounting_matches_hand", acc == exp)
# coordinate spike for comparison hits rows 1,2,3
Wc = A.perturb(V, "COORD_SPIKE_POS"); print("COORD rows", sorted({int(i) for i in np.nonzero(np.nan_to_num(Wc - V))[0]}))
# zero-row support and all-NaN support
for X in (np.empty((0, J)), np.full((5, J), np.nan)):
    W = A.perturb(X, "SLOT_SPIKE_POS"); print("degenerate shape", X.shape, "unchanged", np.array_equal(np.isnan(W), np.isnan(X)), A.slot_accounting(X))
# inf in support? slot_row uses isfinite -> inf row is not "observed"
Vi = V.copy(); Vi[1, :] = np.nan; Vi[1, 0] = np.inf
print("inf-only row treated as unobserved: slot_row", A.slot_row(Vi))
# accounting identities on random masks
bad = 0
rng = np.random.default_rng(3)
for _ in range(2000):
    n = int(rng.integers(0, 6)); X = rng.normal(size=(n, J)); X[rng.random(X.shape) < rng.random()] = np.nan
    a = A.slot_accounting(X); W = A.perturb(X, "SLOT_SPIKE_NEG")
    ch = np.nan_to_num(W - X) != 0
    ok = (a["affected_coordinates"] == int(ch.sum()) and a["valid_clips"] <= min(n, 5) and
          a["affected_coordinates"] + a["unavailable_on_slot_but_observed_elsewhere"] == a["coordinates_with_support"]
          and a["slot_perturbed"] == int(ch.any() or (a["slot_row"] >= 0)) and np.array_equal(np.isnan(W), np.isnan(X)))
    bad += not ok
print("random accounting violations", bad)

# ---------------- #6 score identity incl. non-finite priors and empty modalities
print("== #6 score identity")
rng = np.random.default_rng(11)
worst, nanmis, cases = 0.0, 0, 0
for it in range(3000):
    nq = int(rng.integers(1, 15)); B = rng.normal(size=(nq, J))
    B[rng.random(B.shape) < rng.random() * 0.9] = np.nan
    if it % 5 == 0:
        B[:, A.MOD_IDX[list(A.MOD_IDX)[it % 4]]] = np.nan          # one modality with no finite targets
    pr = rng.normal(size=J)
    if it % 3 == 0:
        pr[rng.random(J) < 0.3] = np.nan                            # non-finite priors
    rules = [("normal", 5.0), ("huber", 3.0), ("laplace", 2.0), ("zero", 1.0)] * 3
    Vs = rng.normal(size=(5, J)); Vs[rng.random(Vs.shape) < 0.3] = np.nan
    th = A.base_estimates(Vs, pr, rules[:J])
    c = A.term_weights(B, np.isfinite(pr))
    for w in (np.array([1., 0, 0]), np.array([0, 1., 0]), np.array([.3, .5, .2]), rng.dirichlet([1, 1, 1])):
        theta = w @ th
        want = R30._session_scores(B, theta)[0]; got = A.session_score(B, theta, c); cases += 1
        if np.isnan(want) or np.isnan(got):
            nanmis += int(np.isnan(want) != np.isnan(got))
        else:
            worst = max(worst, abs(got - want))
print("cases", cases, "max_abs_diff", worst, "nan_mismatch", nanmis)
# Does a NaN prior give finite PERSONAL/TRIM1 for huber/laplace? (would break the ok_j <=> NaN-theta equivalence)
for kind in ("normal", "huber", "laplace", "zero"):
    est = A.base_estimates(np.array([[0.2]*J, [0.4]*J, [1.5]*J]), np.full(J, np.nan), [(kind, 3.0)]*J)
    print("NaN prior ->", kind, "finite POP/PERS/TRIM", [bool(np.isfinite(est[i, 0])) for i in range(3)])
# ok_j effect: finite prior but caller masks -> both agree only when theta NaN; record if session score with all c=0 -> NaN
B = rng.normal(size=(3, J)); print("all-prior-NaN session score", A.session_score(B, np.zeros(J), A.term_weights(B, np.zeros(J, bool))))
