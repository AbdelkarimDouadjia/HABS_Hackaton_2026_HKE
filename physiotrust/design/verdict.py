"""VERDICT: corrected finite-population evaluation, authoritative eligibility, common-audience partial
identification, participant-clustered directional certificate, closed-form acquisition (catalog evidence).

**Estimands (kept separate):**

1. **Observed-rater finite-population information:** I_R(S) = a_R^T P_S a_R, with a_R the pooled mean of the
   held-out raters (panels B ∪ C). It is computed **exactly**, so no interval is involved.
2. **Participant-adjusted contrast:** u^T mu under Y = X mu + Z alpha + e (participant × theme intercepts).
3. **Common-audience hypothetical mean:** mu_v = mean over all N eligible participants of their (possibly
   unobserved) rating. Bounded-outcome partial identification, with ratings in [1, 9].

The CONVERGENCE "[I_cross, I_cross + D]" interval is **withdrawn**: it is not a valid identification or confidence
interval (counterexample in `test_verdict.py`).
"""
from __future__ import annotations

from fractions import Fraction
import hashlib
import itertools
import math
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from physiotrust.design import catalog_design as CD
from physiotrust.raw import cohort_filter as CF

LO, HI = 1.0, 9.0


# ---------------------------------------------------------------- 1. authoritative eligibility (set, not count)
def authoritative_allowlist(labels: Path, participants: Path) -> tuple[set, dict]:
    """Reconstruct the pinned non-C1 eligibility predicate with the project's own `cohort_filter.read_assignments`
    (pinned hashes are enforced there). Eligible = codes with a single non-1 cohort, not C1, not ambiguous, not
    masked. Only hashes of the sorted ID set are reported."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        shutil.copyfile(labels, root / "labels_train.csv")
        shutil.copyfile(participants, root / "participants_train.csv")
        policy, _, _ = CF.read_assignments(root, pin=True)
    eligible = {c for c, coh in policy.cohorts.items() if c not in policy.excluded and coh != "1"}
    return eligible, {"policy": CF.POLICY_ID, "pinned_hashes_verified": True,
                      "c1_excluded": len(policy.c1), "ambiguous_excluded": len(policy.ambiguous),
                      "masked_excluded": len(policy.masked), "eligible_codes": len(eligible),
                      "eligible_set_sha256": hashlib.sha256(",".join(sorted(eligible)).encode()).hexdigest()}


def verify_selection(selected: set, eligible: set) -> dict:
    return {"selected_codes": len(selected), "selected_subset_of_eligible": selected <= eligible,
            "sets_equal": selected == eligible, "selected_not_eligible": len(selected - eligible),
            "eligible_not_selected": len(eligible - selected),
            "selected_set_sha256": hashlib.sha256(",".join(sorted(selected)).encode()).hexdigest()}


def load_ratings(labels: Path, eligible: set) -> pd.DataFrame:
    f = pd.read_csv(labels, usecols=["participant_id", "day", "video", "video_theme", "rating_arousal", "cohort"])
    f["rating_arousal"] = pd.to_numeric(f.rating_arousal, errors="coerce")
    f["pid"] = f.participant_id.astype(str).str.strip()
    f = f[f.pid.isin(eligible) & f.video_theme.astype(str).ne("testsubject")].dropna(subset=["rating_arousal", "video"])
    if not f.rating_arousal.between(LO, HI).all():
        raise ValueError("ratings outside [1, 9]")
    return f


# ---------------------------------------------------------------- 2. direct held-rater finite-population evaluation
def info_of(a: np.ndarray, themes: np.ndarray, sel) -> float:
    sel = np.asarray(sel, int)
    return float(sum(CD._ss(a[sel[themes[sel] == t]]) for t in np.unique(themes[sel])))


def greedy_allocation(a: np.ndarray, themes: np.ndarray, n: int) -> list[int]:
    """Greedy over theme options (0 → best pair → triple) by information gain per added clip."""
    groups = {t: np.flatnonzero(themes == t) for t in np.unique(themes)}
    state = {t: () for t in groups}
    used = 0
    while used < n:
        best = None
        for t, g in groups.items():
            cur = state[t]
            opts = [p for p in itertools.combinations(g.tolist(), 2)] if len(cur) == 0 else (
                [tuple(g.tolist())] if len(cur) == 2 and len(g) == 3 else [])
            for o in opts:
                add = len(o) - len(cur)
                if used + add > n:
                    continue
                gain = (CD._ss(a[list(o)]) - (CD._ss(a[list(cur)]) if cur else 0.0)) / add
                if best is None or gain > best[0]:
                    best = (gain, t, o, add)
        if best is None:
            break
        _, t, o, add = best
        state[t], used = o, used + add
    return sorted(c for v in state.values() for c in v)


def matched_comparison(f: pd.DataFrame, reps: int = 200, n: int = 50, z: float = 1.0, seed: int = 20261203) -> dict:
    """Predeclared: select on panel A (training-only), evaluate the exact held-rater target I_R on B ∪ C.

    - **Eligibility:** clips need >= 2 panel-A raters. Selected clips without a held rater are counted as failures
      and never replaced.
    - **Arms:** uniform, top-contrast, greedy allocation, exact point DP, robust exact (z = 1, fixed in advance).
    - **Primary contrast:** robust exact − top-contrast."""
    from physiotrust.design import panels as P
    pm = f.groupby(["video", "pid"]).agg(r=("rating_arousal", "mean"), theme=("video_theme", "first")).reset_index()
    videos = np.array(sorted(pm.video.unique()))
    themes = pm.groupby("video").theme.first().reindex(videos).astype(str).to_numpy()
    people = pm.pid.unique()
    rng = np.random.default_rng(seed)
    rows, failures = [], 0
    for _ in range(reps):
        lab = dict(zip(rng.permutation(people), np.arange(len(people)) % 3))
        p = pm.pid.map(lab)
        A = pm[p == 0].groupby("video").r.agg(["mean", "std", "count"]).reindex(videos)
        R = pm[p != 0].groupby("video").r.mean().reindex(videos)
        idx = np.flatnonzero(A["count"].fillna(0).to_numpy() >= 2)
        th, a = themes[idx], A["mean"].to_numpy()[idx]
        se = (A["std"] / np.sqrt(A["count"])).to_numpy()[idx]
        aR = R.to_numpy()[idx]
        cat = CD.Catalog.make(a, th)
        sel = {"top_contrast": P.top_pairs(lambda pr: CD._ss(a[list(pr)]), th, n),
               "greedy_allocation": greedy_allocation(a, th, n),
               "exact_point": CD.solve_exact(cat, n, exact=True)["selection"],
               "robust_exact": P.robust_exact(a, se * z, th, n)}
        row = {}
        for m, s in sel.items():
            if len(s) != n:
                raise RuntimeError(f"{m}: {len(s)} clips")
            miss = np.isnan(aR[s]).sum()
            failures += int(miss > 0)
            row[m] = info_of(aR, th, s) if miss == 0 else np.nan
        row["uniform"] = float(np.nanmean([info_of(aR, th, rng.choice(len(idx), n, replace=False)) for _ in range(50)]))
        rows.append(row)
    d = pd.DataFrame(rows)
    q = lambda x: {"mean": float(np.nanmean(x)), "q10": float(np.nanquantile(x, .1)), "median": float(np.nanmedian(x)),
                   "q90": float(np.nanquantile(x, .9)), "share_gt_zero": float(np.nanmean(np.asarray(x) > 0))}
    arms = ["uniform", "top_contrast", "greedy_allocation", "exact_point", "robust_exact"]
    return {"estimand": "observed-rater finite-population within-theme information of the held-out raters (exact)",
            "reps": reps, "budget": n, "robust_z": z, "evaluation_failures": failures,
            "by_arm": {m: q(d[m]) for m in arms},
            "primary_robust_exact_minus_top_contrast": q(d.robust_exact - d.top_contrast),
            "secondary_vs_top_contrast": {m: q(d[m] - d.top_contrast) for m in ("greedy_allocation", "exact_point", "uniform")},
            "reading": "partitions reuse the same participants: descriptive partition variability, not independent studies"}


# ---------------------------------------------------------------- 3. common-audience partial identification
def common_audience(f: pd.DataFrame, N: int) -> dict:
    """mu_v in [(T_v + 1 (N - n_v)) / N, (T_v + 9 (N - n_v)) / N] (unrestricted missing ratings in [1, 9]).

    - **Necessary condition:** if n_a + n_b <= N, the sign of mu_a - mu_b is not identified, whatever the observed
      values: L_a - U_b <= 8 (n_a + n_b - N) / N <= 0.
    - **Information bounds:** continuous relaxation over the box. The lower bound is the minimum centered SS over the
      box; the upper bound is the maximum over box vertices."""
    pm = f.groupby(["video", "pid"]).agg(r=("rating_arousal", "mean"), theme=("video_theme", "first")).reset_index()
    g = pm.groupby("video").agg(n=("r", "size"), T=("r", "sum"), theme=("theme", "first"))
    g["lo"] = (g["T"] + LO * (N - g["n"])) / N
    g["hi"] = (g["T"] + HI * (N - g["n"])) / N
    pairs = sign_id = coverage_impossible = 0
    lo_info = hi_info = 0.0
    for t, d in g.groupby("theme"):
        d = d.reset_index()
        for i, j in itertools.combinations(range(len(d)), 2):
            pairs += 1
            a, b = d.loc[i], d.loc[j]
            if a.n + b.n <= N:
                coverage_impossible += 1
            if a.lo > b.hi or b.lo > a.hi:
                sign_id += 1
        r = CD.minimum_heterogeneity(d.lo.to_numpy(), d.hi.to_numpy())
        lo_info += len(d) * r["v_min"]
        hi_info += max(CD._ss(np.array(v)) for v in itertools.product(*zip(d.lo, d.hi)))
    return {"estimand": "common-audience hypothetical mean rating over all N eligible participants",
            "N_eligible": int(N), "raters_per_video_min_median_max": [int(g.n.min()), float(g.n.median()), int(g.n.max())],
            "mean_identified_width": float((g.hi - g.lo).mean()),
            "within_theme_pairs": pairs, "sign_identified_pairs": sign_id, "not_sign_identified": pairs - sign_id,
            "pairs_impossible_from_coverage_alone(n_a+n_b<=N)": coverage_impossible,
            "within_theme_information_bounds_continuous_relaxation": [lo_info, hi_info],
            "observed_rater_within_theme_ss_for_reference": float(sum(CD._ss((d["T"] / d["n"]).to_numpy()) for _, d in g.groupby("theme"))),
            "assumptions": ["the hypothetical rating is well defined for every eligible participant",
                            "ratings in [1, 9]; missing ratings unrestricted",
                            "continuous relaxation (discrete ratings would give a weakly narrower identified set)"],
            "resolution": "sign identification needs n_a + n_b > N, or an assumption restricting missing ratings "
                          "(e.g. missing-at-random given covariates)"}


# ---------------------------------------------------------------- 4. participant-clustered directional certificate
def _weights_ls(blocks, k_index, u):
    """Least-squares (block-adjusted) weights: h_b = C_b (L^+ u)[C_b]."""
    k = len(u)
    L = np.zeros((k, k))
    for _, c in blocks:
        m = len(c)
        if m >= 2:
            L[np.ix_(c, c)] += np.eye(m) - 1.0 / m
    w = np.linalg.pinv(L) @ u
    return [(pid, c, (w[c] - w[c].mean()) if len(c) >= 2 else np.zeros(len(c))) for pid, c in blocks], L


def _weights_irls(blocks, u, h0, iters=40):
    """Approximately minimize sum_i ||h_i||_1^2 subject to X^T h = u, block sums zero, by iteratively reweighted
    least squares. It uses the design only (no outcomes). Any feasible h gives a valid certificate; optimization
    only tightens it."""
    obs = [(bi, pid, j) for bi, (pid, c, _) in enumerate(blocks) for j in c]
    nobs, k = len(obs), len(u)
    A = np.zeros((k + len(blocks), nobs))
    for col, (bi, pid, j) in enumerate(obs):
        A[j, col] = 1.0
        A[k + bi, col] = 1.0
    rhs = np.r_[u, np.zeros(len(blocks))]
    h = np.concatenate([b[2] for b in blocks])
    pids = np.array([pid for _, pid, _ in obs])
    for _ in range(iters):
        l1 = pd.Series(np.abs(h)).groupby(pids).transform("sum").to_numpy()
        winv = np.maximum(np.abs(h), 1e-9) / np.maximum(l1, 1e-9)  # IRLS weights for (sum |h|)^2
        M = (A * winv) @ A.T
        h = winv * (A.T @ np.linalg.lstsq(M, rhs, rcond=None)[0])
    out, pos = [], 0
    for pid, c, _ in blocks:
        out.append((pid, c, h[pos:pos + len(c)]))
        pos += len(c)
    return out, float(np.abs(A @ h - rhs).max())


def hoeffding_radius(weighted_blocks, alpha: float) -> float:
    l1 = pd.Series({}, dtype=float)
    acc = {}
    for pid, _, w in weighted_blocks:
        acc[pid] = acc.get(pid, 0.0) + float(np.abs(w).sum())
    return math.sqrt(32 * math.log(1 / alpha) * sum(v * v for v in acc.values()))


def directional_certificate(f: pd.DataFrame, n: int = 50, alpha: float = 0.05, seed: int = 20261203) -> dict:
    """Panel A (half of participants) selects the top-contrast design S and direction u = P_S a_A / ||P_S a_A||.
    On panel V (the other half), h^T Y estimates u^T mu (participant-adjusted contrast) under
    Y = X mu + Z alpha + e. The one-sided lower bound is h^T Y - r_alpha(h), and I(S) >= max(0, bound)²."""
    pm = f.groupby(["video", "pid"]).agg(r=("rating_arousal", "mean"), theme=("video_theme", "first")).reset_index()
    rng = np.random.default_rng(seed)
    people = pm.pid.unique()
    A_ids = set(rng.permutation(people)[: len(people) // 2])
    from physiotrust.design import panels as P
    A = pm[pm.pid.isin(A_ids)].groupby("video").agg(m=("r", "mean"), c=("r", "size"), theme=("theme", "first"))
    A = A[A.c >= 2]
    vids, th, a = A.index.to_numpy(), A.theme.astype(str).to_numpy(), A.m.to_numpy()
    sel = P.top_pairs(lambda pr: CD._ss(a[list(pr)]), th, n)
    sv, sth = vids[sel], th[sel]
    u = np.zeros(len(sel))
    for t in np.unique(sth):
        m = sth == t
        u[m] = a[np.array(sel)[m]] - a[np.array(sel)[m]].mean()
    u = u / np.linalg.norm(u)
    assert abs(np.linalg.norm(u) - 1) < 1e-12  # the quadratic information bound needs a unit direction
    pos = {v: i for i, v in enumerate(sv)}
    V = pm[~pm.pid.isin(A_ids) & pm.video.isin(sv)]
    blocks, ys = [], []
    for (pid, t), b in V.groupby(["pid", "theme"]):
        c = [pos[v] for v in b.video]
        blocks.append((pid, c, None))
        ys.append(b.r.to_numpy())
    wls, L = _weights_ls([(p_, c) for p_, c, _ in blocks], None, u)
    in_range = float(np.abs(L @ np.linalg.pinv(L) @ u - u).max()) < 1e-8
    est_ls = float(sum(w @ y for (_, _, w), y in zip(wls, ys)))
    r_ls = hoeffding_radius(wls, alpha)
    wopt, resid = _weights_irls(wls, u, None)
    est_opt = float(sum(w @ y for (_, _, w), y in zip(wopt, ys)))
    r_opt = hoeffding_radius(wopt, alpha)
    lb = lambda e, r: max(0.0, e - r) ** 2
    return {"estimand": "participant-adjusted within-theme information of the panel-A-selected design, via direction u",
            "alpha": alpha, "budget": n, "validation_participants": int(V.pid.nunique()),
            "direction_in_estimable_subspace": in_range,
            "least_squares": {"estimate": est_ls, "radius": r_ls, "lower_info_bound": lb(est_ls, r_ls)},
            "irls_optimized": {"estimate": est_opt, "radius": r_opt, "lower_info_bound": lb(est_opt, r_opt),
                               "constraint_residual": resid},
            "radius_reduction": 1 - r_opt / r_ls,
            "precommitted_weight_rule": "irls (design-only, fixed before outcomes); least squares is a diagnostic, "
                                        "never selected after seeing outcomes",
            "certified_lower_info_bound": lb(est_opt, r_opt),
            "assumptions": ["validation participants independent", "conditional mean Y = X mu + Z alpha (no "
                            "preference x stimulus interaction; informative assignment would violate it)",
                            "weights depend on the validation design (who rated what), not on outcomes",
                            "ratings bounded in [1, 9]; arbitrary dependence within a participant"],
            "status": ("certified_positive" if lb(est_opt, r_opt) > 0 else "zero_certificate")
                      if in_range else "not_identified"}


# ---------------------------------------------------------------- 5. closed-form acquisition
def pair_blocks_needed(r0: float, sigma2: float, target_se: float) -> dict:
    """n independent direct pair blocks give R_n = R0 / (1 + n R0 / 2); need sigma² R_n <= target_se²."""
    r_star = target_se ** 2 / sigma2
    if r0 <= r_star:
        return {"n": 0, "r_star": r_star}
    n = math.ceil(2 * (r0 - r_star) / (r0 * r_star) - 1e-12)
    return {"n": n, "r_star": r_star, "formula": "n = ceil(2 (R0 - R*) / (R0 R*))"}


def _to_frac(value: float | int | Fraction | str) -> Fraction:
    if isinstance(value, bool):
        raise ValueError("Boolean value is invalid for rational arithmetic")
    if isinstance(value, Fraction):
        return value
    if isinstance(value, int):
        return Fraction(value, 1)
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Non-finite float is invalid for rational arithmetic")
    return Fraction(str(value))


# ---------------------------------------------------------------- 6. exact discrete acquisition and fixed-policy checks
def min_cost_completion(items: list[tuple[float | int | Fraction, int, int]], need: float | int | Fraction) -> dict:
    """Exact rational minimum total cost of integer counts x_i <= max_i with sum x_i gain_i >= need.
    items = (gain_per_unit, cost_per_unit, max_units). Exhaustive over counts with exact Fraction arithmetic
    (never accepts a plan falling below `need` by a float tolerance)."""
    need_f = _to_frac(need)
    gains_f = [_to_frac(gi) for gi, _, _ in items]
    costs = [int(ci) for _, ci, _ in items]
    caps = [int(m) for _, _, m in items]
    best = None
    for xs in itertools.product(*[range(m + 1) for m in caps]):
        g = sum((x * gf for x, gf in zip(xs, gains_f)), Fraction(0, 1))
        if g >= need_f:
            c = sum(x * ci for x, ci in zip(xs, costs))
            if best is None or c < best[0]:
                best = (c, xs, g)
    if best is None:
        return {"status": "infeasible", "need": float(need_f)}
    return {"status": "feasible", "cost": int(best[0]), "counts": list(best[1]), "gain": float(best[2]),
            "gain_exact": f"{best[2].numerator}/{best[2].denominator}" if best[2].denominator != 1 else str(best[2].numerator)}


def bounded_residual_bias_bound(h, h0, low: float = 1.0, high: float = 9.0) -> dict:
    """Bounded-observation residual allowance when weight vector h deviates slightly from exact feasible h0:
        |E[h^T (Y - (low+high)/2)] - u^T mu| <= ((high - low) / 2) * ||h - h0||_1
    (= 4 ||h - h0||_1 for [1, 9]), requiring Y in [low, high]^n, E[Y|X,Z] = X mu + Z alpha, X^T h0 = u, Z^T h0 = 0,
    and 1 in col(Z) (block/participant intercept so h0^T 1 = 0)."""
    h_arr = np.asarray(h, dtype=float)
    h0_arr = np.asarray(h0, dtype=float)
    if h_arr.shape != h0_arr.shape or h_arr.ndim != 1:
        raise ValueError("h and h0 must be 1D vectors of identical shape")
    half_range = 0.5 * (float(high) - float(low))
    l1_diff = float(np.sum(np.abs(h_arr - h0_arr)))
    return {
        "half_range": half_range,
        "l1_weight_deviation": l1_diff,
        "max_residual_bias_allowance": half_range * l1_diff,
        "requires": ["Y in [low, high]^n", "E[Y|X,Z] = X mu + Z alpha", "X^T h0 = u, Z^T h0 = 0", "1 in col(Z)"],
    }


def fixed_policy_pass_probability(m: int, true_risk: float) -> float:
    """P(zero observed errors in m independent participants) when the fixed policy's true error rate is true_risk."""
    return (1 - true_risk) ** m


def binomial_upper_bound(k: int, m: int, alpha: float = 0.05) -> float:
    """Exact one-sided (Clopper-Pearson) upper confidence bound for a fixed policy's error rate."""
    from scipy.stats import beta
    return 1.0 if k >= m else float(beta.ppf(1 - alpha, k + 1, m - k))
