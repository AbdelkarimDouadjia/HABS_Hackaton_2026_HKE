"""ATLAS: exact catalog design for a within-theme fixed-effect slope, its inverse problem, baselines and
certificates. Research use; independent of Neon's implementation.

**Objective:** within-theme information I(S) = sum over themes t of the within-theme sum of squares of the stimulus
descriptor over the selected clips S_t (the information of a theme-fixed-effect OLS slope up to sigma²). It is
additive over themes. Adding a clip never lowers a theme's sum of squares, so OPT(N) is non-decreasing in N while
unused clips exist.

**Exactness:**

- **Per theme:** all subsets of each theme are enumerated (themes are small); the best value for each subset size,
  and optionally cost, is kept. No prefix-plus-suffix theorem is used.
- **Across themes:** a multiple-choice knapsack is solved by dynamic programming over themes, on exact cardinality
  or integer cost.
- **Precision:** information values are floats (double precision). Ties between designs of equal information are
  broken by first index, not reported; the optimal *value* is unaffected.

**What these numbers are not:** catalog geometry of a chosen descriptor. They are not physiological effect sizes,
prediction accuracy or participant time savings.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np


def _ss(x) -> float:
    x = np.asarray(x, float)
    return float(((x - x.mean()) ** 2).sum()) if x.size else 0.0


@dataclass(frozen=True)
class Catalog:
    values: np.ndarray        # descriptor per clip
    themes: np.ndarray        # theme label per clip
    costs: np.ndarray         # positive integer cost per clip (1 = cardinality)

    @staticmethod
    def make(values, themes, costs=None) -> "Catalog":
        v = np.asarray(values, float)
        t = np.asarray(themes)
        c = np.ones(len(v), int) if costs is None else np.asarray(costs, int)
        if len(v) != len(t) or len(v) != len(c) or (c <= 0).any() or not np.isfinite(v).all():
            raise ValueError("invalid catalog")
        return Catalog(v, t, c)

    def theme_groups(self):
        return [np.flatnonzero(self.themes == u) for u in np.unique(self.themes)]


def theme_options(cat: Catalog, idx: np.ndarray, max_enum: int = 12) -> dict:
    """Best (information, clip subset) per total cost within one theme, by exhaustive enumeration."""
    if len(idx) > max_enum:
        raise ValueError("theme too large for exhaustive enumeration")
    best = {0: (0.0, ())}
    for k in range(1, len(idx) + 1):
        for sub in itertools.combinations(idx.tolist(), k):
            c = int(cat.costs[list(sub)].sum())
            val = _ss(cat.values[list(sub)])
            if c not in best or val > best[c][0]:
                best[c] = (val, sub)
    return best


def solve_exact(cat: Catalog, budget: int, exact: bool = False) -> dict:
    """Maximum within-theme information with total cost <= budget (or == budget if exact).

    Dynamic programming over themes. With unit costs and exact=True this is the exact-cardinality problem."""
    NEG = -math.inf
    dp = np.full(budget + 1, NEG)
    dp[0] = 0.0
    choice = []
    for g in cat.theme_groups():
        opts = theme_options(cat, g)
        new = np.full(budget + 1, NEG)
        arg = np.full(budget + 1, -1, int)
        for b in range(budget + 1):
            if dp[b] == NEG:
                continue
            for c, (val, _) in opts.items():
                if b + c <= budget and dp[b] + val > new[b + c]:
                    new[b + c], arg[b + c] = dp[b] + val, c
        choice.append((opts, arg, dp.copy()))
        dp = new
    target = budget if exact else int(np.argmax(np.where(np.isfinite(dp), dp, NEG)))
    if not np.isfinite(dp[target]):
        return {"status": "infeasible", "budget": budget}
    sel, b = [], target
    for opts, arg, _ in reversed(choice):
        c = int(arg[b])
        sel += list(opts[c][1])
        b -= c
    sel = sorted(sel)
    return {"status": "optimal_by_exhaustive_dp", "budget": budget, "exact_budget": exact, "cost_used": int(target),
            "information": float(dp[target]), "selection": sel,
            "recomputed_information": information(cat, sel)}


def information(cat: Catalog, sel) -> float:
    sel = np.asarray(sel, int)
    return float(sum(_ss(cat.values[sel[cat.themes[sel] == u]]) for u in np.unique(cat.themes[sel]))) if sel.size else 0.0


def frontier(cat: Catalog, budgets) -> dict:
    """OPT(N) for unit costs and exact cardinality N, computed in one DP pass."""
    if not (cat.costs == 1).all():
        raise ValueError("frontier is defined for unit costs (clip counts); use solve_exact for costs")
    budgets = list(budgets)
    nmax = max(budgets)
    NEG = -math.inf
    dp = np.full(nmax + 1, NEG)
    dp[0] = 0.0
    for g in cat.theme_groups():
        opts = theme_options(cat, g)
        new = np.full(nmax + 1, NEG)
        for c, (val, _) in opts.items():
            if c > nmax:
                continue
            sh = np.full(nmax + 1, NEG)
            sh[c:] = dp[: nmax + 1 - c] + val
            new = np.maximum(new, sh)
        dp = new
    return {int(n): float(dp[n]) for n in budgets}


# ---------------------------------------------------------------- baselines (exact expectations where possible)
def uniform_expectation(cat: Catalog, n: int) -> float:
    """E[I] for n distinct clips drawn uniformly without replacement from the whole catalog.

    For a theme with N_t clips and within-theme sum of squares SS_t, given k selected clips (hypergeometric):
    E[SS_k | k] = (k - 1)_+ * SS_t / (N_t - 1)  (simple random sample: E[sample SS] = (k - 1) S²);
    so E = sum_t SS_t / (N_t - 1) * (E[k_t] - 1 + P(k_t = 0)). Themes with N_t = 1 contribute 0."""
    M = len(cat.values)
    if not 0 <= n <= M:
        raise ValueError("budget outside [0, catalog size]")
    tot = 0.0
    for g in cat.theme_groups():
        Nt = len(g)
        if Nt < 2:
            continue
        ss = _ss(cat.values[g])
        ek = n * Nt / M
        p0 = math.comb(M - Nt, n) / math.comb(M, n) if n <= M - Nt else 0.0
        tot += ss / (Nt - 1) * (ek - 1 + p0)
    return tot


def paired_theme_expectations(cat: Catalog, n_themes: int) -> dict:
    """Random n_themes themes (uniform, without replacement) and two clips each: a random pair, or the most
    contrasting pair. Exact expectations: (n_themes / T) * sum over themes of E[pair SS] or max pair SS."""
    groups = [g for g in cat.theme_groups() if len(g) >= 2]
    T = len(groups)
    if not 0 <= n_themes <= T:
        raise ValueError("n_themes outside [0, eligible themes]")
    rnd = sum(_ss(cat.values[g]) / (len(g) - 1) for g in groups)  # E[SS of a random pair] = S² = SS/(N-1)
    mx = sum(max(_ss(cat.values[list(p)]) for p in itertools.combinations(g.tolist(), 2)) for g in groups)
    return {"random_pair": n_themes / T * rnd, "max_contrast_pair": n_themes / T * mx, "eligible_themes": T}


def greedy(cat: Catalog, n: int) -> dict:
    """Greedy over clips by marginal information gain (myopic: a lone clip gains 0)."""
    sel, left = [], set(range(len(cat.values)))
    while len(sel) < n:
        base = information(cat, sel)
        j = max(sorted(left), key=lambda c: information(cat, sel + [c]) - base)
        sel.append(j)
        left.remove(j)
    return {"information": information(cat, sel), "selection": sorted(sel)}


def local_search(cat: Catalog, n: int, rng, restarts: int = 5, iters: int = 4000) -> dict:
    """Swap-move hill climbing from random starts (heuristic; no guarantee)."""
    M = len(cat.values)
    best = (-1.0, None)
    for _ in range(restarts):
        sel = list(rng.choice(M, n, replace=False))
        cur = information(cat, sel)
        for _ in range(iters):
            i, j = rng.integers(n), int(rng.integers(M))
            if j in sel:
                continue
            cand = sel.copy()
            cand[i] = j
            v = information(cat, cand)
            if v >= cur:
                sel, cur = cand, v
        if cur > best[0]:
            best = (cur, sorted(int(x) for x in sel))
    return {"information": best[0], "selection": best[1]}


def uniform_equivalent_budget(cat: Catalog, info: float) -> int | None:
    """Smallest n with E[I_uniform(n)] >= info (a model-based expected-information comparison only)."""
    for n in range(len(cat.values) + 1):
        if uniform_expectation(cat, n) >= info - 1e-12:
            return n
    return None


# ---------------------------------------------------------------- two theme-disjoint visits: optimality interval
def two_visit_interval(cat: Catalog, n_per_visit: int, rng, restarts: int = 200) -> dict:
    """Max over theme-disjoint visit designs (exactly n clips each) of min(I1, I2).

    Upper bound: the union of two theme-disjoint visits is a feasible single-visit design with 2n clips and, by
    additivity over themes, I1 + I2 = I(union) <= OPT(2n); so min(I1, I2) <= OPT(2n) / 2.
    Lower bound: a feasible design found by partitioning optimal-union themes and by local search (heuristic);
    its value is recomputed from the selected clips."""
    opt2n = solve_exact(cat, 2 * n_per_visit, exact=True)
    ub = opt2n["information"] / 2
    sel = np.asarray(opt2n["selection"], int)
    th = cat.themes[sel]
    units = [(u, sel[th == u].tolist()) for u in np.unique(th)]
    sizes = [len(c) for _, c in units]
    vals = [_ss(cat.values[c]) for _, c in units]
    best = (-1.0, None)
    for _ in range(restarts):  # random balanced partitions of the union's themes with exact clip counts
        order = rng.permutation(len(units))
        a, b, na, nb, ia, ib = [], [], 0, 0, 0.0, 0.0
        for k in order:
            if na + sizes[k] <= n_per_visit and (ia <= ib or nb + sizes[k] > n_per_visit):
                a.append(k); na += sizes[k]; ia += vals[k]
            elif nb + sizes[k] <= n_per_visit:
                b.append(k); nb += sizes[k]; ib += vals[k]
        if na != n_per_visit or nb != n_per_visit:
            continue
        improved = True
        while improved:  # pairwise swaps that keep both counts and raise the minimum
            improved = False
            for x in list(a):
                for y in list(b):
                    if sizes[x] == sizes[y]:
                        na_i, nb_i = ia - vals[x] + vals[y], ib - vals[y] + vals[x]
                        if min(na_i, nb_i) > min(ia, ib) + 1e-15:
                            a.remove(x); b.remove(y); a.append(y); b.append(x); ia, ib = na_i, nb_i
                            improved = True
                            break
                if improved:
                    break
        if min(ia, ib) > best[0]:
            v1 = sorted(c for k in a for c in units[k][1])
            v2 = sorted(c for k in b for c in units[k][1])
            best = (min(ia, ib), (v1, v2))
    if best[1] is None:
        return {"status": "no_feasible_partition_found", "upper_bound": ub}
    v1, v2 = best[1]
    i1, i2 = information(cat, v1), information(cat, v2)
    if set(cat.themes[v1]) & set(cat.themes[v2]) or not len(v1) == len(v2) == n_per_visit:
        raise RuntimeError("two-visit design violates theme-disjointness or clip counts")
    lb = min(i1, i2)
    return {"status": "optimality_interval", "n_per_visit": n_per_visit, "lower_bound_feasible": lb,
            "visit_information": [i1, i2], "upper_bound": ub, "absolute_gap": ub - lb,
            "relative_gap": (ub - lb) / ub if ub > 0 else 0.0, "selection": {"visit1": v1, "visit2": v2},
            "certificate": "UB = OPT_exact(2n)/2 by union feasibility and additivity over disjoint themes"}


# ---------------------------------------------------------------- inverse problem
def minimum_budget(cat: Catalog, sigma: float | None, target_se: float, nmax: int | None = None) -> dict:
    """Smallest exact clip count N with OPT(N) >= sigma² / target_se² (homoscedastic fixed-effect model,
    Var(beta_hat) = sigma² / I). Certified because OPT is computed exactly and is non-decreasing in N."""
    if sigma is None or not np.isfinite(sigma) or sigma <= 0:
        return {"status": "insufficient_information_noise_scale_unknown"}
    if not np.isfinite(target_se) or target_se <= 0:
        raise ValueError("target standard error must be positive and finite")
    need = sigma ** 2 / target_se ** 2
    full = len(cat.values)
    nmax = full if nmax is None else int(nmax)
    if not 0 <= nmax <= full:
        raise ValueError("nmax outside [0, catalog size]")
    fr = frontier(cat, range(nmax + 1))
    if fr[nmax] < need:
        status = "impossible_with_entire_inventory" if nmax == full else "impossible_within_declared_maximum"
        return {"status": status, "required_information": need, "maximum_information": fr[nmax], "nmax": nmax}
    n = min(k for k, v in fr.items() if v >= need)
    return {"status": "feasible", "required_information": need, "minimum_clips": n,
            "information_at_minimum": fr[n], "information_one_fewer": fr[n - 1] if n > 0 else None,
            "certificate": "OPT computed exactly by DP; OPT(N-1) < required <= OPT(N)"}


# ---------------------------------------------------------------- partial identification of slope heterogeneity
def minimum_heterogeneity(lo, hi, w=None) -> dict:
    """V_min = min over theta_i in [lo_i, hi_i] of the weighted variance of theta, equal to
    min over mu of sum w_i dist(mu, [lo_i, hi_i])² (with weights normalized to 1). The objective is convex and
    piecewise quadratic in mu, so it is minimized exactly by checking the stationary point of each piece."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    if lo.shape != hi.shape or (lo > hi).any() or not (np.isfinite(lo).all() and np.isfinite(hi).all()):
        raise ValueError("invalid intervals")
    w = np.ones_like(lo) if w is None else np.asarray(w, float)
    w = w / w.sum()

    def f(mu):
        d = np.where(mu < lo, lo - mu, np.where(mu > hi, mu - hi, 0.0))
        return float((w * d ** 2).sum())

    knots = np.unique(np.r_[lo, hi])
    cand = list(knots)
    for a, b in zip(knots[:-1], knots[1:]):
        m = 0.5 * (a + b)
        act_lo, act_hi = m < lo, m > hi
        den = (w * act_lo).sum() + (w * act_hi).sum()
        if den > 0:
            mu = ((w * lo * act_lo).sum() + (w * hi * act_hi).sum()) / den
            if a <= mu <= b:
                cand.append(mu)
    mu = min(cand, key=f)
    v = f(mu)
    return {"v_min": v, "mu": float(mu), "common_intersection": bool(lo.max() <= hi.min()),
            "reading": "partial identification under the stated bounds, not a variance estimate"}
