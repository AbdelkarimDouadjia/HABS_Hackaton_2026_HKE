"""Reference-stability certification: exact deletion envelopes for the personal reference correction.

The personal correction is estimated from a few support residuals r_1..r_n (one coordinate). Two estimator families are
in use:

* research/h100/calibration.py `correction` (= physiotrust/method/calibration.py:98): b = sum(r) / (n + 5);
* the operational M18 path (`robust_rest_eb.apply_eb`): per coordinate one of
  zero   : theta = pi (the rest-predicted prior)
  normal : theta = pi + sum(r - pi) / (n + lam)          (`correction` is pi = 0, lam = 5)
  huber  : argmin sum huber_1(r - theta) + lam/2 (theta - pi)^2
  laplace: argmin sum |r - theta|        + lam/2 (theta - pi)^2

Question answered here: if an adversary (or a sensor fault) may delete up to b support values, how far can the
estimate move? The answer is an *exact* envelope, attained by specific deletions.

THEOREM (deletion envelope). Let theta_m: R^m -> R be, for every m, symmetric and nondecreasing in each argument,
with theta_0 = pi. For values r with order statistics r_(1) <= ... <= r_(n) and a budget b, put D = min(b, n) and
    L_d = theta_{n-d}(r_(1), ..., r_(n-d)),    U_d = theta_{n-d}(r_(d+1), ..., r_(n)),    d = 0..D.
Then for every subset S with |S| >= n - b:  min_d L_d <= theta_|S|(r_S) <= max_d U_d, and both ends are attained.
PROOF. Fix d and S with |S| = m = n - d, sorted s_(1) <= ... <= s_(m). Each s_(i) is the i-th smallest of a subset of
r, so s_(i) >= r_(i) and s_(i) <= r_(d+i) (order-statistic dominance). By symmetry theta_m(r_S) = theta_m(s_(1..m)), and
by monotonicity theta_m(r_(1..m)) <= theta_m(s) <= theta_m(r_(d+1..n)). Taking min/max over d gives the bound; the
subsets {r_(1..n-d)} and {r_(d+1..n)} attain it.  QED
LEMMA. zero, normal, huber and laplace (lam > 0; lam = 0 is the median) are symmetric and nondecreasing in each r_t.
zero is constant; normal has weight 1/(m + lam) > 0 on every r_t. For huber/laplace, F(theta) = sum rho(r_t - theta)
+ lam/2 (theta - pi)^2 is strictly convex; its (sub)derivative -sum psi(r_t - theta) + lam (theta - pi), with psi
nondecreasing, decreases pointwise when any r_t increases, so the unique minimiser cannot move left.
A minimum-support fallback (theta_m = pi when m < min_support) keeps both properties for each fixed m.

Scope (what the envelope is NOT):
* it bounds *deletions* only, not replaced or corrupted clean values;
* it does not identify the true reference or say which value is wrong;
* coherent shift (CORRECTED 6 Dec 2026, after E30C; the frozen text in 87bea58 said "the envelope then stays
  narrow", which is false in general). With the prior held FIXED, a shift delta of every support value changes the
  width by at most |delta| (c(n) - c(n-D)), c(m) = m/(m+lam), c(0) = 0, for the normal rule, and by at most |delta|
  for huber/laplace; it is not invariant (pi = 0, lam = 5, [0]*5 -> [1]*5, b = 1: width 0 -> 1/18). The width IS
  invariant when support and prior shift together, and each fixed-cardinality width U_d - L_d is invariant for the
  normal rule. Whatever the width does, no support-only statistic can tell a sensor offset from a genuine level
  change: sensitivity is not identification. Witnesses: research/arena/challenger_a/dominion/math_witnesses.py;
* in strict (complete-row) mode one deleted row removes a value from every coordinate: the per-coordinate envelope
  is exact per coordinate and an outer bound for joint row deletions;
* with duplicate slots (one physical clip feeding k values), use `value_budget` to convert a physical budget into an
  outer value budget.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .method import robust_rest_eb as rr

KINDS = ("zero", "normal", "huber", "laplace")


def estimate(values: np.ndarray, *, prior: float = 0.0, lam: float = 5.0, kind: str = "normal",
             min_support: int = 0) -> float:
    """The operational estimator for one coordinate (finite values only); `correction` is kind='normal', pi=0, lam=5."""
    r = np.asarray(values, float)
    r = r[np.isfinite(r)]
    if kind not in KINDS:
        raise ValueError(f"unknown kind {kind!r}")
    if r.size == 0 or r.size < min_support or kind == "zero":
        return float(prior)
    if kind == "normal":
        den = r.size + lam
        return float(prior) if not np.isfinite(lam) or den <= 0 else float(prior + np.sum(r - prior) / den)
    if kind == "huber":
        return rr.huber_eb_1d(r, float(prior), lam, 1.0)
    return rr.laplace_eb_1d(r, float(prior), lam)


@dataclass(frozen=True)
class Envelope:
    n: int                       # finite support values
    budget: int                  # requested deletion budget (values)
    estimate: float              # no deletion
    lower: float
    upper: float
    argmin_d: int                # number of deletions attaining the lower end
    argmax_d: int
    lower_by_d: tuple = field(repr=False)
    upper_by_d: tuple = field(repr=False)

    @property
    def width(self) -> float:
        return self.upper - self.lower

    @property
    def midpoint(self) -> float:
        """Minimises the worst-case distance to any reachable estimate; NOT a minimax-prediction-error estimator."""
        return 0.5 * (self.lower + self.upper)


def envelope(values: np.ndarray, budget: int, *, prior: float = 0.0, lam: float = 5.0, kind: str = "normal",
             min_support: int = 0) -> Envelope:
    """Exact deletion envelope (theorem above). O(n log n + b) for 'normal', O(b) estimator calls otherwise."""
    if int(budget) != budget or budget < 0:
        raise ValueError("budget must be a non-negative integer")
    r = np.asarray(values, float)
    r = np.sort(r[np.isfinite(r)])
    n, D = int(r.size), int(min(budget, r.size))
    est = estimate(r, prior=prior, lam=lam, kind=kind, min_support=min_support)
    if kind == "normal":
        c = r - prior                                   # centred: sums stay small when values sit near the prior
        lo_pref = np.concatenate([[0.0], np.cumsum(c)])            # sum of the smallest j
        hi_pref = np.concatenate([[0.0], np.cumsum(c[::-1])])      # sum of the largest j
        lows, ups = [], []
        for d in range(D + 1):
            m = n - d
            den = m + lam
            if m == 0 or m < min_support or not np.isfinite(lam) or den <= 0:
                lows.append(float(prior)); ups.append(float(prior)); continue
            lows.append(float(prior + lo_pref[m] / den))
            ups.append(float(prior + hi_pref[m] / den))
    else:
        f: Callable[[np.ndarray], float] = lambda x: estimate(x, prior=prior, lam=lam, kind=kind,
                                                              min_support=min_support)
        lows = [f(r[:n - d]) for d in range(D + 1)]
        ups = [f(r[d:]) for d in range(D + 1)]
    lo_i, up_i = int(np.argmin(lows)), int(np.argmax(ups))
    return Envelope(n=n, budget=int(budget), estimate=est, lower=min(lows[lo_i], est), upper=max(ups[up_i], est),
                    argmin_d=lo_i, argmax_d=up_i, lower_by_d=tuple(lows), upper_by_d=tuple(ups))


def exhaustive_envelope(values: np.ndarray, budget: int, **kw) -> tuple[float, float]:
    """Brute force over every subset with at most `budget` deletions (tests only; exponential)."""
    from itertools import combinations
    r = np.asarray(values, float)
    r = r[np.isfinite(r)]
    n = r.size
    vals = []
    for d in range(min(budget, n) + 1):
        for keep in combinations(range(n), n - d):
            vals.append(estimate(r[list(keep)], **kw))
    return float(min(vals)), float(max(vals))


def value_budget(multiplicities: np.ndarray, physical_budget: int) -> int:
    """Outer value budget for deleting `physical_budget` physical clips that feed `multiplicities` values each."""
    m = np.sort(np.asarray(multiplicities, int))[::-1]
    return int(m[:max(0, int(physical_budget))].sum())


def coordinate_envelopes(support_residuals: np.ndarray, budget: int, *, priors: np.ndarray | None = None,
                         rules: list[tuple[str, float]] | None = None, strict: bool = False,
                         min_support: int = 0) -> list[Envelope]:
    """Per-coordinate envelopes for a support matrix (rows = clips, columns = coordinates).

    rules: per-coordinate (kind, lam) as returned by `robust_rest_eb.select_eb_rules`; default ('normal', 5) with
    prior 0 reproduces `correction`. strict=True keeps only complete rows, as `correction(missingness=False)` does.
    """
    X = np.asarray(support_residuals, float)
    if X.ndim != 2:
        raise ValueError("support_residuals must be 2-D")
    if strict:
        X = X[np.isfinite(X).all(axis=1)]
    k = X.shape[1]
    priors = np.zeros(k) if priors is None else np.asarray(priors, float)
    rules = [("normal", 5.0)] * k if rules is None else rules
    return [envelope(X[:, j], budget, prior=float(priors[j]), lam=float(rules[j][1]), kind=rules[j][0],
                     min_support=min_support) for j in range(k)]
