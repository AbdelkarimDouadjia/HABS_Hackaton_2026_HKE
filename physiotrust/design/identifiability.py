"""ECLIPSE: identification and minimum-identifiable-experiment tools for individual stimulus-response slopes.

Model (per trial t of person i on day d, video v(t) with external property A_v and theme th(v)):

    y = g_i * ( a_id + (beta + u_i + v_id) * A_v + w_{i,th(v)} + e_idt )

- g_i: person-persistent measurement gain;
- u_i: stable reactivity;
- v_id: session-specific reactivity;
- w_{i,th}: person x theme affinity;
- e: trial error (possibly autocorrelated, heteroscedastic, heavy-tailed).

What a design identifies is a property of the covariance of estimated slopes, not of an estimator:

- **Cross-day covariance of OLS slopes:** it contains Var(g(beta+u)) plus the theme-affinity covariance carried by
  themes shared across days. A persistent gain therefore looks like stable reactivity; that is not identified without
  a gain reference.
- **Within-session cross-half covariance:** it contains the latent session-slope variance, plus theme affinity shared
  by the halves, plus error covariance between interleaved halves (autocorrelation).
- **The replicate ratio** (cross-day half covariance / within-day half covariance) estimates latent stability only
  under the parallel-replicate assumption (no shared nuisance covariance). It is reported with a sensitivity region,
  never clipped. A non-positive within-day covariance is reported as estimator insufficiency.

Prior art: errors-in-variables and attenuation correction (Spearman; Lord & Novick), test-retest of experimental
effects (Hedge, Powell & Sumner 2018; Rouder & Haaf 2019; Chen et al. 2021), stimuli as random factors (Judd,
Westfall & Kenny 2012). Nothing here is a new theorem; the contribution is the explicit identification accounting
for this design.
"""
from __future__ import annotations

import numpy as np

STATUS = ("identified", "identified_under_assumption", "not_identified")


# ---------------------------------------------------------------- slope information under the design
def ols_slope_variance(a, sigma2: float = 1.0, ar1: float = 0.0) -> float:
    """Exact Var(OLS slope) for errors with AR(1) correlation `ar1` in presentation order (a in that order)."""
    a = np.asarray(a, float)
    c = a - a.mean()
    s = float(c @ c)
    if s <= 0:
        return np.inf
    if ar1 == 0.0:
        return sigma2 / s
    idx = np.arange(len(a))
    r = ar1 ** np.abs(idx[:, None] - idx[None, :])
    return sigma2 * float(c @ r @ c) / s ** 2


def within_theme_information(a, themes) -> tuple[float, float]:
    """(total S_AA, within-theme S_AA): the information a theme-fixed-effect slope can use."""
    a, themes = np.asarray(a, float), np.asarray(themes)
    total = float(((a - a.mean()) ** 2).sum())
    within = 0.0
    for t in np.unique(themes):
        x = a[themes == t]
        within += float(((x - x.mean()) ** 2).sum())
    return total, within


def select_videos(A, themes, n: int, policy: str, rng=None, theme_cap: int | None = None):
    """Choose n videos from an inventory using the stimulus property only (never a participant's physiology).

    Policies: 'uniform' (random), 'balanced' (stratified over quantiles of A), 'theme_balanced' (round-robin over
    themes), 'extreme' (D-optimal for a linear slope: maximize S_AA, half lowest and half highest A, at most
    `theme_cap` videos per theme)."""
    A, themes = np.asarray(A, float), np.asarray(themes)
    rng = rng or np.random.default_rng(0)
    idx = np.arange(len(A))
    if policy == "uniform":
        return rng.choice(idx, n, replace=False)
    if policy == "balanced":
        order = idx[np.argsort(A, kind="mergesort")]
        bins = np.array_split(order, n)
        return np.array([rng.choice(b) for b in bins])
    if policy == "theme_balanced":
        by = {t: list(rng.permutation(idx[themes == t])) for t in rng.permutation(np.unique(themes))}
        out = []
        while len(out) < n:
            for t in list(by):
                if by[t]:
                    out.append(by[t].pop())
                if len(out) == n:
                    break
        return np.array(out)
    if policy == "extreme":
        cap = theme_cap or n
        out, count = [], {}
        lo, hi = list(idx[np.argsort(A, kind="mergesort")]), list(idx[np.argsort(-A, kind="mergesort")])
        side = 0
        while len(out) < n and (lo or hi):
            src = lo if side == 0 else hi
            while src:
                j = src.pop(0)
                if j not in out and count.get(themes[j], 0) < cap:
                    out.append(j)
                    count[themes[j]] = count.get(themes[j], 0) + 1
                    break
            side ^= 1
        return np.array(out)
    raise ValueError(policy)


def half_reliability(var_latent_slope: float, sigma2: float, s_aa_half: float) -> float:
    """Reliability of a half-session slope: latent variance / (latent + estimation variance)."""
    ev = sigma2 / s_aa_half
    return var_latent_slope / (var_latent_slope + ev)


def trials_for_reliability(target: float, var_latent_slope: float, sigma2: float, sd_a: float) -> float:
    """Trials per session so that a full-session OLS slope reaches reliability `target` (i.i.d. errors)."""
    if not 0 < target < 1 or var_latent_slope <= 0:
        return np.inf
    return sigma2 * target / ((1 - target) * var_latent_slope * sd_a ** 2)


# ---------------------------------------------------------------- replicate-based latent stability
def _corr(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        return np.nan
    x, y = x[ok] - x[ok].mean(), y[ok] - y[ok].mean()
    d = np.sqrt((x @ x) * (y @ y))
    return float(x @ y / d) if d > 0 else np.nan


def replicate_stats(h: np.ndarray, form: str = "e18") -> dict:
    """h: people x 2 days x 2 halves (0 = odd, 1 = even positions) of slope estimates.

    form 'e18' reproduces campaign_e18.Paired.stats exactly: each half centred within day (E18 centres within
    cohort x day), within-day r = corr(stack(odd1, odd2), stack(even1, even2)), cross-day r =
    corr(stack(odd1, even1), stack(even2, odd2)). form 'mean' averages per-day r and the four cross-day pairs."""
    if form == "e18":
        c = h - np.nanmean(h, axis=0, keepdims=True)
        rw = _corr(np.r_[c[:, 0, 0], c[:, 1, 0]], np.r_[c[:, 0, 1], c[:, 1, 1]])
        rx = _corr(np.r_[c[:, 0, 0], c[:, 0, 1]], np.r_[c[:, 1, 1], c[:, 1, 0]])
    else:
        rw = np.nanmean([_corr(h[:, d, 0], h[:, d, 1]) for d in (0, 1)])
        rx = np.nanmean([_corr(h[:, 0, a], h[:, 1, b]) for a in (0, 1) for b in (0, 1)])
    return {"r_within": rw, "r_cross": rx, "ratio": rx / rw if np.isfinite(rw) and rw > 0 else np.nan}


def fisher_ci(r: float, n: int, level: float = 0.95) -> tuple[float, float]:
    """Approximate Fisher-z interval for a correlation from n people (normality assumed; no bootstrap)."""
    from statistics import NormalDist
    z, se = np.arctanh(r), 1 / np.sqrt(max(n - 3, 1))
    q = NormalDist().inv_cdf(0.5 + level / 2)
    return float(np.tanh(z - q * se)), float(np.tanh(z + q * se))


def latent_stability(h: np.ndarray, boot: int = 400, seed: int = 0, form: str = "e18") -> dict:
    """Replicate ratio with a participant bootstrap. Fails closed: status 'insufficient_within_day_covariance' when
    the within-day half correlation is not credibly positive (its 2.5% bound <= 0)."""
    rng = np.random.default_rng(seed)
    pt = replicate_stats(h, form)
    n = h.shape[0]
    b = [replicate_stats(h[rng.integers(0, n, n)], form) for _ in range(boot)]
    rw = np.array([x["r_within"] for x in b])
    ratio = np.array([x["ratio"] for x in b])
    rw_lo = float(np.nanquantile(rw, 0.025))
    out = {**pt, "r_within_ci95": [rw_lo, float(np.nanquantile(rw, 0.975))], "n": int(n)}
    if not np.isfinite(pt["r_within"]) or pt["r_within"] <= 0 or rw_lo <= 0:
        out |= {"status": "insufficient_within_day_covariance", "ratio_ci95": [None, None]}
    else:
        fin = ratio[np.isfinite(ratio)]
        out |= {"status": "estimated_under_parallel_replicates",
                "ratio_ci95": [float(np.quantile(fin, 0.025)), float(np.quantile(fin, 0.975))]}
    return out


def latent_region(r_within: float, r_cross: float, within_nuisance_share: float, cross_nuisance_share: float):
    """Latent stability when a share of the observed within-day (cross-day) half covariance is nuisance (theme
    affinity, autocorrelation, gain). Shares in [0, 1). Returns NaN when the latent variance is not positive."""
    lat_var = r_within * (1 - within_nuisance_share)
    lat_cov = r_cross * (1 - cross_nuisance_share)
    return lat_cov / lat_var if lat_var > 0 else np.nan


# ---------------------------------------------------------------- identification accounting
def identification(design: dict) -> dict:
    """Which estimands a design identifies, from the covariance algebra in the module docstring.

    design keys: sessions_per_person (int), gain_reference (bool), repeated_videos (bool),
    within_theme_share (float, share of S_AA inside themes), noise_scale_persistent (bool or None if unknown)."""
    s = int(design.get("sessions_per_person", 1))
    gain_ref = bool(design.get("gain_reference", False))
    rep = bool(design.get("repeated_videos", False))
    wts = float(design.get("within_theme_share", 0.0))
    nsp = design.get("noise_scale_persistent")
    out = {}
    out["population_reactivity"] = ("identified", "conditional on the stimulus sample; a stimulus-random-effects "
                                    "interval needs videos resampled")
    if s < 2:
        out["stability_of_individual_slopes"] = ("not_identified", "needs at least two sessions per person")
    else:
        out["stability_of_individual_slopes"] = ("identified", "observed slope estimates; attenuated by estimation error")
    if s < 2:
        out["latent_stability"] = ("not_identified", "needs at least two sessions")
    else:
        out["latent_stability"] = ("identified_under_assumption",
                                   "parallel replicates: no theme, autocorrelation or gain covariance shared by halves; "
                                   + ("a third session lets the stationarity assumption be tested" if s >= 3 else
                                      "with two sessions, stationarity cannot be tested"))
    if gain_ref:
        out["reactivity_vs_gain"] = ("identified", "a known-amplitude reference separates g_i from u_i")
    elif nsp is False:
        out["reactivity_vs_gain"] = ("identified_under_assumption", "standardized slopes are gain-free if the trial-noise "
                                     "scale is not itself person-persistent")
    else:
        out["reactivity_vs_gain"] = ("not_identified", "persistent gain and stable reactivity give the same slope "
                                     "covariance; more trials do not help")
    # Weak identification, not non-identification: a theme-fixed-effect slope keeps the within-theme share of the
    # information (variance x 1/share). Without an assumption on person x theme affinity it is observationally
    # near-equivalent to reactivity; if affinity is unrelated to theme arousal, a crossed random-effects model
    # separates them from between-theme pairs.
    if wts < 0.25:
        out["reactivity_vs_theme_affinity"] = ("identified_under_assumption",
                                               f"only {wts:.1%} of the stimulus-property variation lies within themes: a "
                                               f"theme-fixed-effect slope keeps that share (variance x{1 / max(wts, 1e-9):.0f}); "
                                               "otherwise separation requires person x theme affinity unrelated to theme "
                                               "arousal (crossed random effects)")
    else:
        out["reactivity_vs_theme_affinity"] = ("identified", "within-theme variation supports a theme-fixed-effect slope")
    out["person_x_video_response"] = (("identified_under_assumption", "repeated videos across visits; assumes no "
                                       "repetition (habituation) effect, or a modelled one") if rep else
                                      ("not_identified", "no video is repeated across a person's visits"))
    return out
