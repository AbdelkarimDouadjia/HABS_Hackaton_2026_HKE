"""LEVIATHAN: bounded personalization for physiological forecasting (mathematics and executable witnesses).

Notation. yhat0 in R^J is a fixed reference prediction (here: the population model plus the rest-conditioned prior).
A personal correction d in R^J gives yhat_P = yhat0 + d. Loss L_a(y, yhat) = sum_j a_j |y_j - yhat_j| with fixed
nonnegative weights a. Everything here is deterministic arithmetic: no data, no participants.

Results (proofs in LEVIATHAN_MATHEMATICS.md; each has a witness below and a test in test_leviathan.py):

T1  excess-loss bound   L_a(y, yhat0 + d) - L_a(y, yhat0) <= sum_j a_j |d_j|           for every finite y.
T2  tightness           sup_y [L_a(y, yhat0 + d) - L_a(y, yhat0)] = sum_j a_j |d_j|, attained at y = yhat0;
                        inf_y [...] = -sum_j a_j |d_j|, attained at y = yhat0 + d.
T3  impossibility       for d != 0 and a_j > 0 on supp(d), some y makes yhat0 + d strictly worse (y = yhat0).
                        Scalar: personal strictly better iff (y - yhat0 - d/2) * d > 0 (beyond the midpoint).
T4  expected gain       for scalar d > 0 and outcome distribution F: E|Y - yhat0| - E|Y - yhat0 - d|
                        = integral_{yhat0}^{yhat0+d} (1 - 2 F(t)) dt; positive whenever F(t) < 1/2 on that
                        interval, i.e. the correction does not overshoot the conditional median.
T5  support sensitivity two admissible corrections with |d_j|, |d'_j| <= r_j: |L(y, yhat0+d) - L(y, yhat0+d')|
                        <= sum_j a_j |d_j - d'_j| <= 2 sum_j a_j r_j (tight). A changed anchor adds sum a_j |e_j|,
                        which no correction budget controls.
T6  missingness         (A) fixed requested coordinates and fixed weights: bound sum_j a_j |d_j|.
                        (B) retrospective score over observed coordinates with any nonnegative weights summing to 1
                        (the equal-modality score is one such scheme for every mask): bound max_{j observed} |d_j|
                        <= max_j r_j. A weighted budget computed under the full mask does NOT bound (B): a mask that
                        keeps only the largest correction attains max_j |d_j|, up to 1/min_j a_j times the full-mask budget.
T7  max-regret difference
                        min_e [R_e(S) - R_e(M)] <= MaxRegret(S) - MaxRegret(M) <= max_e [R_e(S) - R_e(M)];
                        with simultaneous bounds L <= D_{a,e,b} <= U: max L <= MaxRegret(a) <= max U.
T8  direction           pooling the +/- variants of an intervention answers the 50/50 mixture question, not the
                        worst-direction question (witness: 0.8/1.2 vs 1.0/1.0).
"""
from __future__ import annotations

import itertools

import numpy as np


# ------------------------------------------------------------------------------------------------ corrections
def loss(y, yhat, a=None) -> float:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    a = np.ones_like(y) if a is None else np.asarray(a, float)
    return float(np.sum(a * np.abs(y - yhat)))


def clip_correction(d, r) -> np.ndarray:
    """Coordinate-wise projection onto {|d_j| <= r_j} (the nearest point in every l_p norm)."""
    d, r = np.asarray(d, float), np.asarray(r, float)
    if np.any(r < 0):
        raise ValueError("radius must be nonnegative")
    return np.clip(d, -r, r)


def project_weighted_l1(d, a, B) -> np.ndarray:
    """Euclidean projection onto {sum_j a_j |d_j| <= B} with a_j > 0 (weighted soft threshold, bisection on tau)."""
    d, a = np.asarray(d, float), np.asarray(a, float)
    if B < 0 or np.any(a <= 0):
        raise ValueError("need B >= 0 and positive weights")
    if np.sum(a * np.abs(d)) <= B:
        return d.copy()
    lo, hi = 0.0, float(np.max(np.abs(d) / a))
    for _ in range(200):
        tau = 0.5 * (lo + hi)
        x = np.sign(d) * np.maximum(np.abs(d) - tau * a, 0.0)
        lo, hi = (tau, hi) if np.sum(a * np.abs(x)) > B else (lo, tau)
    tau = hi
    return np.sign(d) * np.maximum(np.abs(d) - tau * a, 0.0)


def excess_bound(d, a=None) -> float:
    d = np.asarray(d, float)
    a = np.ones_like(d) if a is None else np.asarray(a, float)
    return float(np.sum(a * np.abs(d)))


def scalar_improves(y: float, y0: float, d: float) -> bool:
    """T3: |y - y0 - d| < |y - y0|  <=>  (y - y0 - d/2) * d > 0."""
    return (y - y0 - d / 2.0) * d > 0


def expected_gain(sample: np.ndarray, y0: float, d: float) -> float:
    """Empirical E|Y - y0| - E|Y - y0 - d| (used to check T4 against its integral form)."""
    s = np.asarray(sample, float)
    return float(np.mean(np.abs(s - y0)) - np.mean(np.abs(s - y0 - d)))


def expected_gain_integral(sample: np.ndarray, y0: float, d: float, n: int = 20001) -> float:
    """T4 integral form with the empirical CDF: integral over [y0, y0+d] of (1 - 2 F(t)) dt (sign-aware)."""
    s = np.sort(np.asarray(sample, float))
    t = np.linspace(y0, y0 + d, n)
    F = np.searchsorted(s, t, side="right") / s.size
    f = 1.0 - 2.0 * F
    return float(np.sum((f[1:] + f[:-1]) * 0.5 * np.diff(t)))   # trapezoid; d < 0 integrates backwards


# ------------------------------------------------------------------------------------------------ missingness
def retrospective_weights(mask: np.ndarray, modality: np.ndarray) -> np.ndarray:
    """Equal-modality weights for one query's observed mask: 1/(#observed modalities * #observed coords in its
    modality) on observed coordinates, 0 elsewhere. Nonnegative and summing to 1 whenever anything is observed."""
    mask = np.asarray(mask, bool)
    w = np.zeros(mask.size)
    mods = [m for m in np.unique(modality) if np.any(mask & (modality == m))]
    for m in mods:
        idx = mask & (modality == m)
        w[idx] = 1.0 / (len(mods) * idx.sum())
    return w


def worst_mask_excess(d: np.ndarray, modality: np.ndarray) -> tuple[float, np.ndarray]:
    """Max over all nonempty observed masks of the retrospective excess bound sum_j w_j(M) |d_j| (brute force)."""
    J = len(d)
    best, arg = -1.0, None
    for bits in itertools.product([0, 1], repeat=J):
        m = np.array(bits, bool)
        if not m.any():
            continue
        v = float(np.sum(retrospective_weights(m, modality) * np.abs(d)))
        if v > best:
            best, arg = v, m
    return best, arg


# ------------------------------------------------------------------------------------------------ regret algebra
def max_regret(R: dict[str, dict[str, float]], arms, ref_arms) -> dict[str, float]:
    conds = list(next(iter(R.values())).keys())
    ref = {e: min(R[b][e] for b in ref_arms) for e in conds}
    return {a: max(R[a][e] - ref[e] for e in conds) for a in arms}


def mr_difference_bounds(R, S: str, M: str) -> tuple[float, float]:
    conds = list(R[S].keys())
    diffs = [R[S][e] - R[M][e] for e in conds]
    return min(diffs), max(diffs)


# ------------------------------------------------------------------------------------------------ witnesses
def witnesses() -> dict[str, dict]:
    rng = np.random.default_rng(20261206)
    out: dict[str, dict] = {}

    # T1/T2: random checks plus the attaining outcomes
    worst = 0.0
    for _ in range(20000):
        J = int(rng.integers(1, 8))
        a, y0, d = rng.random(J), rng.normal(size=J), rng.normal(size=J) * 3
        y = rng.normal(size=J) * 4
        worst = max(worst, loss(y, y0 + d, a) - loss(y, y0, a) - excess_bound(d, a))
    a, y0, d = np.array([0.5, 0.2, 0.3]), np.array([1.0, -2.0, 0.5]), np.array([0.4, -1.0, 0.0])
    out["T1_T2"] = {"max_violation_random": worst,
                    "attained_sup": loss(y0, y0 + d, a) - loss(y0, y0, a), "bound": excess_bound(d, a),
                    "attained_inf": loss(y0 + d, y0 + d, a) - loss(y0 + d, y0, a)}

    # T3: minimal scalar witness and the half-line characterisation
    agree = all(scalar_improves(y, 0.0, 1.0) == (abs(y - 1.0) < abs(y)) for y in np.linspace(-3, 3, 6001))
    out["T3"] = {"witness": {"yhat0": 0.0, "d": 1.0, "y": 0.0, "reference_loss": 0.0, "personal_loss": 1.0},
                 "midpoint_rule_agrees_on_grid": bool(agree)}

    # T4: integral identity on a skewed sample; positive gain when not overshooting the median
    s = rng.gamma(2.0, 1.0, 200001)
    med = float(np.median(s))
    out["T4"] = {"gain_toward_median": expected_gain(s, 0.0, 0.8 * med),
                 "gain_integral": expected_gain_integral(s, 0.0, 0.8 * med),
                 "gain_overshoot": expected_gain(s, 0.0, 3.0 * med)}

    # T5: tight support sensitivity
    r = np.array([0.3, 0.1])
    yt = y0[:2] + r
    out["T5"] = {"bound_2r": 2 * float(np.sum(r)),
                 "attained": loss(yt, y0[:2] - r) - loss(yt, y0[:2] + r),
                 "anchor_shift_example": {"anchor_error": 1.0, "budget": 0.1,
                                          "excess_vs_clean_anchor": loss([0.0], [1.0 + 0.1]) - loss([0.0], [0.0])}}

    # T6: missingness contracts
    modality = np.array([0, 0, 0, 0, 1, 1, 2, 2, 3, 3])          # HABS layout: EEG(4) ECG(2) EDA(2) RESP(2)
    J = modality.size
    a_full = retrospective_weights(np.ones(J, bool), modality)
    d = np.zeros(J)
    d[6] = 1.0                                                    # one large EDA correction
    full_budget = excess_bound(d, a_full)
    worst_v, worst_m = worst_mask_excess(d, modality)
    r_unif = 0.25
    d_u = clip_correction(rng.normal(size=J) * 2, np.full(J, r_unif))
    wu, _ = worst_mask_excess(d_u, modality)
    out["T6"] = {"full_mask_weighted_budget": full_budget, "worst_mask_excess": worst_v,
                 "worst_mask_keeps": np.flatnonzero(worst_m).tolist(), "ratio": worst_v / full_budget,
                 "uniform_radius": r_unif, "uniform_radius_worst_mask_excess": wu}

    # T7: max-regret difference bounds (random check) and a non-necessity witness
    viol = 0.0
    for _ in range(5000):
        conds = ["C", "S", "H", "G"]
        R = {k: {e: float(rng.random()) for e in conds} for k in ("P", "Q", "S0", "M0")}
        mr = max_regret(R, ["S0", "M0"], ["P", "Q"])
        lo, hi = mr_difference_bounds(R, "S0", "M0")
        dlt = mr["S0"] - mr["M0"]
        viol = max(viol, lo - dlt, dlt - hi)
    Rn = {"P": {"C": 1.0, "X": 1.0}, "S0": {"C": 1.0, "X": 1.5}, "M0": {"C": 1.2, "X": 1.1}}
    mrn = max_regret(Rn, ["S0", "M0"], ["P"])
    out["T7"] = {"max_violation_random": viol,
                 "not_necessary_witness": {"MaxRegret_S": mrn["S0"], "MaxRegret_M": mrn["M0"],
                                           "M_worse_in_C_by": Rn["M0"]["C"] - Rn["S0"]["C"]}}

    # T8: direction witness
    A, Bm = {"pos": 0.8, "neg": 1.2}, {"pos": 1.0, "neg": 1.0}
    out["T8"] = {"pooled_A": (A["pos"] + A["neg"]) / 2, "pooled_B": (Bm["pos"] + Bm["neg"]) / 2,
                 "worst_A": max(A.values()), "worst_B": max(Bm.values())}
    return out


if __name__ == "__main__":
    import json
    print(json.dumps(witnesses(), indent=1, default=float))
