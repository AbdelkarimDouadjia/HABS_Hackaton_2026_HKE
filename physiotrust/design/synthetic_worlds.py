"""ECLIPSE synthetic ground truth for individual stimulus-response slopes (code validation only, no HABS data).

The inventory mimics the audited HABS stimulus design (cohorts 2-5 label audit, ECLIPSE design audit): 252 videos in
84 themes, the external property A is mostly a theme property (about 4% of its variation lies within themes), each
person-day sees ~50 distinct videos, Day 2 uses different videos but themes recur across days.

Truth: latent stability rho* = Var(u) / (Var(u) + Var(v)) of the gain-free session slope beta + u_i + v_id; it is
undefined when Var(u) + Var(v) = 0.
"""
from __future__ import annotations

import zlib

import numpy as np

from physiotrust.design import identifiability as ID

WORLDS = {
    "stable_reactivity":   dict(var_u=0.25, var_v=0.05),
    "no_individual_reactivity": dict(),
    "session_changing_reactivity": dict(var_v=0.25),
    "persistent_gain_only": dict(gain_sd=0.5),
    "gain_and_persistent_noise_scale": dict(gain_sd=0.5, noise_sd_persistent=0.5),
    "theme_affinity_only": dict(theme_sd=0.6),
    "stable_reactivity_ar1_errors": dict(var_u=0.25, var_v=0.05, ar1=0.6),
    "stable_reactivity_drift": dict(var_u=0.25, var_v=0.05, drift=1.5),
    "stable_reactivity_heavy_tails": dict(var_u=0.25, var_v=0.05, heavy=True),
    "stable_reactivity_mnar_missing": dict(var_u=0.25, var_v=0.05, mnar=0.3),
    "stable_reactivity_other_inventory": dict(var_u=0.25, var_v=0.05, day2_sd=0.5),
    # added after the ECLIPSE adversarial review (M4, M10)
    "stable_reactivity_ar1_theme_adjacent_order": dict(var_u=0.25, var_v=0.05, ar1=0.5, adjacent=0.33),
    "affinity_tied_to_theme_arousal": dict(affinity_slope_sd=0.5),
    "stable_reactivity_session_gain": dict(var_u=0.25, var_v=0.05, session_gain_sd=0.4),
}


def inventory(rng, n_themes=84, per_theme=3, within_sd=0.2):
    theme_mean = rng.normal(0, 1, n_themes)
    themes = np.repeat(np.arange(n_themes), per_theme)
    A = theme_mean[themes] + rng.normal(0, within_sd, len(themes))
    return (A - A.mean()) / A.std(), themes


def _session_videos(rng, themes, n, exclude=(), keep_themes=None, shared=0.7):
    """Theme-clustered playlist (as audited: about half of theme strata hold >= 2 videos): two videos per theme,
    unseen videos only; on Day 2 about `shared` of the themes recur from Day 1. Presentation order is shuffled."""
    seen = set(np.asarray(exclude, int).tolist())
    all_t = rng.permutation(np.unique(themes))
    if keep_themes is not None:
        k = rng.permutation(np.asarray(sorted(keep_themes)))[: int(round(shared * len(keep_themes)))]
        all_t = np.concatenate([k, [t for t in all_t if t not in set(k.tolist())]])
    out = []
    for t in all_t:
        free = [j for j in np.flatnonzero(themes == t) if j not in seen]
        out += list(rng.permutation(free)[:2])
        if len(out) >= n:
            break
    return np.array(out[:n])  # theme pairs adjacent; the caller decides the presentation order


def simulate(world: dict, n_people=100, trials=50, seed=0, beta=1.0, sigma=1.0):
    """Return per-person-day arrays and the truth. Observations follow the module-level model."""
    rng = np.random.default_rng(seed)
    A, themes = inventory(rng)
    A_obs = A + rng.normal(0, 0.2, len(A))  # other-rater norm error (split-rater reliability ~0.95 audited)
    u = rng.normal(0, np.sqrt(world.get("var_u", 0.0)), n_people)
    g = np.exp(rng.normal(0, world.get("gain_sd", 0.0), n_people))
    s_noise = np.exp(rng.normal(0, world.get("noise_sd_persistent", 0.0), n_people))
    w = rng.normal(0, world.get("theme_sd", 0.0), (n_people, themes.max() + 1))
    theme_A = np.array([A[themes == t].mean() for t in range(themes.max() + 1)])
    w = w + rng.normal(0, world.get("affinity_slope_sd", 0.0), (n_people, 1)) * theme_A[None, :]  # affinity ~ theme arousal
    sessions = []
    for i in range(n_people):
        seen, day1_themes = [], None
        for d in (0, 1):
            vids = _session_videos(rng, themes, trials, exclude=seen, keep_themes=day1_themes)
            pairs = [vids[k:k + 2] for k in range(0, len(vids), 2)]
            keep_adj = rng.random(len(pairs)) < world.get("adjacent", 0.0)  # share of theme pairs shown adjacently
            blocks = [list(p_) for p_, k_ in zip(pairs, keep_adj) if k_] + [[x] for p_, k_ in zip(pairs, keep_adj) if not k_ for x in p_]
            vids = np.array([x for b_ in [blocks[j] for j in rng.permutation(len(blocks))] for x in b_])
            seen += list(vids)
            day1_themes = set(themes[vids].tolist())
            a = A[vids]
            if d == 1 and "day2_sd" in world:
                a = a * world["day2_sd"]
            v = rng.normal(0, np.sqrt(world.get("var_v", 0.0)))
            phi = world.get("ar1", 0.0)
            z = rng.standard_t(3, trials) / np.sqrt(3) if world.get("heavy") else rng.normal(0, 1, trials)
            e = np.empty(trials)
            e[0] = z[0]
            for t in range(1, trials):
                e[t] = phi * e[t - 1] + np.sqrt(1 - phi ** 2) * z[t]
            t_idx = np.arange(trials)
            g_s = g[i] * np.exp(rng.normal(0, world.get("session_gain_sd", 0.0)))
            y = g_s * (rng.normal(0, 1) + (beta + u[i] + v) * a + w[i, themes[vids]]
                        + world.get("drift", 0.0) * t_idx / trials + sigma * s_noise[i] * e)
            keep = np.ones(trials, bool)
            if world.get("mnar"):
                keep &= ~((e > np.quantile(e, 1 - world["mnar"])) & (rng.random(trials) < 0.8))
            a_obs = A_obs[vids] * (world["day2_sd"] if d == 1 and "day2_sd" in world else 1.0)
            sessions.append(dict(i=i, d=d, y=y[keep], a=a_obs[keep], th=themes[vids][keep],
                                 g_ref=g_s * np.exp(rng.normal(0, 0.05)), lag1_A=float(np.corrcoef(a[:-1], a[1:])[0, 1])))
    vu, vv = world.get("var_u", 0.0), world.get("var_v", 0.0)
    truth = vu / (vu + vv) if vu + vv > 0 else None
    return sessions, truth


def _ols(a, y):
    c = a - a.mean()
    s = c @ c
    if s <= 0 or len(a) < 4:
        return np.nan, np.nan
    b = c @ (y - y.mean()) / s
    r = y - y.mean() - b * c
    return b, np.sqrt(r @ r / max(len(a) - 2, 1))


def _huber(a, y, k=1.345, it=20):
    b, sd = _ols(a, y)
    if not np.isfinite(b):
        return np.nan
    x = np.column_stack([np.ones_like(a), a])
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    for _ in range(it):
        r = y - x @ beta
        s = np.median(np.abs(r - np.median(r))) / 0.6745 or 1.0
        wgt = np.minimum(1.0, k / np.maximum(np.abs(r / s), 1e-12))
        xw = x * wgt[:, None]
        beta = np.linalg.solve(x.T @ xw, xw.T @ y)
    return beta[1]


def _theme_fe(a, y, th):
    a2, y2 = a.copy(), y.copy()
    for t in np.unique(th):
        m = th == t
        a2[m] -= a[m].mean()
        y2[m] -= y[m].mean()
    s = a2 @ a2
    return (a2 @ y2) / s if s > 1e-9 else np.nan


ESTIMATORS = ("ols", "standardized", "gain_reference", "theme_fixed_effect", "huber")


def slopes(sessions, n_people, estimator: str) -> np.ndarray:
    """people x 2 days x 2 halves (odd/even over surviving positions, as E18)."""
    h = np.full((n_people, 2, 2), np.nan)
    for s in sessions:
        for k in (0, 1):
            a, y, th = s["a"][k::2], s["y"][k::2], s["th"][k::2]
            if estimator == "ols":
                b = _ols(a, y)[0]
            elif estimator == "standardized":
                b, sd = _ols(a, y)
                b = b / sd if sd > 0 else np.nan
            elif estimator == "gain_reference":
                b = _ols(a, y / s["g_ref"])[0]
            elif estimator == "theme_fixed_effect":
                b = _theme_fe(a, y, th)
            elif estimator == "huber":
                b = _huber(a, y)
            else:
                raise ValueError(estimator)
            h[s["i"], s["d"], k] = b
    return h


def evaluate(reps=30, n_people=100, trials=50, boot=200, seed=20261130) -> dict:
    out = {}
    for name, world in WORLDS.items():
        rows = {e: [] for e in ESTIMATORS}
        truth, lag1 = None, []
        for r in range(reps):
            sessions, truth = simulate(world, n_people, trials, seed=seed + 1000 * r + zlib.crc32(name.encode()) % 997)
            for e in ESTIMATORS:
                h = slopes(sessions, n_people, e)
                with np.errstate(all="ignore"), __import__("warnings").catch_warnings():
                    __import__("warnings").simplefilter("ignore", RuntimeWarning)
                    full = np.nanmean(h, axis=2)
                raw = ID._corr(full[:, 0], full[:, 1])
                ls = ID.latent_stability(h, boot=boot, seed=r)  # E18's exact half definitions
                lm = ID.replicate_stats(h, "mean")
                cov = (None if truth is None or ls["ratio_ci95"][0] is None else
                       bool(ls["ratio_ci95"][0] <= truth <= ls["ratio_ci95"][1]))
                rows[e].append((raw, ls["ratio"], ls["status"], cov, ls["r_within"], lm["ratio"]))
            lag1.append(np.mean([s_["lag1_A"] for s_ in sessions]))
        res = {"truth_latent_stability": truth, "world": world, "lag1_autocorr_A_mean": float(np.mean(lag1))}
        for e, v in rows.items():
            raw = np.array([x[0] for x in v], float)
            ratio = np.array([x[1] for x in v], float)
            ins = np.mean([x[2] != "estimated_under_parallel_replicates" for x in v])
            covs = [x[3] for x in v if x[3] is not None]
            res[e] = {"raw_rho_mean": float(np.nanmean(raw)),
                      "replicate_ratio_median": float(np.nanmedian(ratio)) if np.isfinite(ratio).any() else None,
                      "r_within_median": float(np.nanmedian([x[4] for x in v])),
                      "ratio_mean_form_median": float(np.nanmedian([x[5] for x in v])) if np.isfinite([x[5] for x in v]).any() else None,
                      "insufficient_share": float(ins),
                      "ci_coverage_conditional_on_estimated_status": float(np.mean(covs)) if covs else None,
                      "n_estimated_with_defined_truth": len(covs), "reps": len(v)}
        out[name] = res
    return out


if __name__ == "__main__":
    import json
    import sys
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    print(json.dumps(evaluate(reps=reps), indent=1))
