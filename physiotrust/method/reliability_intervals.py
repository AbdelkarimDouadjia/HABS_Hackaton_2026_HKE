# Generated from research/h100/reliability_intervals.py at 56bb131de33c by physiotrust/tools/vendor_method.py (eye-free fork).
# Do not edit by hand: change the generator and regenerate.
"""Pre-query reliability intervals, session ranking and calibration-acquisition value around M18 (pre-video, no eye).

Frozen in RELIABILITY_INTERVALS_FREEZE.md. Only aggregates leave this module: no participant codes, no per-ID or
per-query values. The M18 point prediction is recomputed exactly as in session_models.evaluate_folds.
"""
from __future__ import annotations

import warnings
from functools import partial

import numpy as np
from scipy.stats import spearmanr

from . import calibration as cal
from . import robust_rest_eb as rr
from . import session_models as sm
from .median_baseline import common_median, select_alphas
from .ratings import grid_digest

BUDGETS = (0, 3, 5, 10)
DECISION_BUDGET = 5
PSEUDOCOUNT = 5.0
FLOOR = 1e-6
LEVELS = (0.80, 0.90)
NE_GROUPS = {m: [cal.OUTCOMES.index(c) for c in cols] for m, cols in cal.TARGETS.items()}
NE_INDEX = sorted(sum(NE_GROUPS.values(), []))
ARMS = ("personal", "global", "raw", "shuffled")
SEED, DRAWS, RHOS = 301126, 4000, (0.25, 0.5, 0.75)
CALIBRATION_FOLDS = 3


# ---------------------------------------------------------------- point predictor (exact M18 path)
def fit_m18(pool, test, train_stim, cfg, available, task="pre_video"):
    """M18 exactly as session_models.evaluate_folds; pool = all rows of the training IDs."""
    train = pool[train_stim.loc[pool.index]]
    actual = train if available else train.dropna(subset=cal.OUTCOMES)
    if len(actual) < 30 or actual.participant_id.nunique() < 2:
        raise ValueError("insufficient_training")
    alpha_s, _ = select_alphas(train, cfg)
    alpha_ne, _ = select_alphas(train, cfg, outcomes=sm.NON_EYE_OUTCOMES)
    alpha = np.where(np.isnan(alpha_ne), alpha_s, alpha_ne)
    baseline = partial(common_median, alphas=alpha)
    residual, scale, _ = sm.predictions(train, test, cfg, task, available, baseline)
    if not available:
        residual.loc[test[cal.OUTCOMES].isna().any(axis=1)] = np.nan
    rest_m, rules, _, _ = rr.train_m13_calibrators(
        pool, train_stim, cfg, task, available, scale, baseline,
        folds_fn=sm.folds, predictions_fn=sm.predictions, sessions_fn=sm.sessions, eb_penalty_fn=sm.eb_penalty)
    return residual, rest_m, rules


def session_records(test, residual, rest_m, rules, train_stim, query_stim, available, design=None, seen=None, themes=None):
    """Per held session: M18 query errors at every budget plus pre-query support diagnostics (budget 5)."""
    out = []
    for support, q in sm.sessions(test, train_stim, query_stim, available):
        q = q[residual.loc[q.index].notna().any(axis=1)]
        if q.empty:
            continue
        if design in {"held_clip", "held_theme"} and seen is not None and set(q.video) & (seen | set(support.video)):
            raise ValueError("stimulus leakage")
        if design == "held_theme" and themes is not None and set(q.theme) & (themes | set(support.theme)):
            raise ValueError("theme leakage")
        base = residual.loc[q.index].to_numpy(dtype=float)
        prior = rr.predict_rest(rest_m, {rc: rr.rest_value_from(q, rc) for rc in rr.REST_FEATURE_COLS})
        err = {k: np.abs(base - rr.apply_eb(support, residual, k, prior, rules)) for k in BUDGETS}
        loo, raw = [], []
        for idx in support.index[support.order.le(DECISION_BUDGET)]:
            r_s = residual.loc[idx].to_numpy(dtype=float)
            loo.append(np.abs(r_s - rr.apply_eb(support.drop(index=idx), residual, DECISION_BUDGET, prior, rules)))
            raw.append(np.abs(r_s))
        shape = (len(loo), len(cal.OUTCOMES))
        out.append({"pid": str(q.participant_id.iloc[0]), "index": q.index.to_numpy(), "err": err,
                    "loo": np.asarray(loo, float).reshape(shape), "raw": np.asarray(raw, float).reshape(shape)})
    return out


def run_folds(frame, fold_of, train_stim, query_stim, cfg, available, design=None):
    recs = {}
    for f in sorted(fold_of.unique()):
        pool, test = frame[fold_of != f], frame[fold_of == f]
        residual, rest_m, rules = fit_m18(pool, test, train_stim, cfg, available)
        train = pool[train_stim.loc[pool.index]]
        recs[f] = session_records(test, residual, rest_m, rules, train_stim, query_stim, available, design,
                                  set(train.video), set(train.theme))
    return recs


# ---------------------------------------------------------------- scales and conformal calibration
def id_mean(per_id_rows):
    vals = np.array([np.nanmean(a, axis=0) if len(a) else np.full(len(cal.OUTCOMES), np.nan) for a in per_id_rows])
    with np.errstate(invalid="ignore"):
        return np.nanmean(vals, axis=0) if len(vals) else np.full(len(cal.OUTCOMES), np.nan)


def shrunk_scale(values, prior):
    n = np.isfinite(values).sum(axis=0)
    total = np.nansum(values, axis=0) if len(values) else np.zeros(len(prior))
    return np.maximum((total + PSEUDOCOUNT * prior) / (n + PSEUDOCOUNT), FLOOR)


def fold_priors(cal_recs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        tau = id_mean([r["err"][DECISION_BUDGET] for r in cal_recs])
        tau_raw = id_mean([r["raw"] for r in cal_recs if len(r["raw"])])
    fallbacks = int((~np.isfinite(tau[NE_INDEX])).sum() + (~np.isfinite(tau_raw[NE_INDEX])).sum())
    return np.maximum(np.nan_to_num(tau, nan=1.0), FLOOR), np.maximum(np.nan_to_num(tau_raw, nan=1.0), FLOOR), fallbacks


def scales(rec, tau, tau_raw):
    return {"personal": shrunk_scale(rec["loo"], tau), "global": np.ones(len(tau)), "raw": shrunk_scale(rec["raw"], tau_raw)}


def cluster_quantile(score_lists, level):
    """Smallest score whose ID-cluster-weighted CDF (weight 1/(N+1) per ID, split over its queries) reaches `level`."""
    groups = [s[np.isfinite(s)] for s in score_lists]
    groups = [s for s in groups if s.size]
    n = len(groups)
    if n == 0:
        return np.inf, True
    vals = np.concatenate(groups)
    wts = np.concatenate([np.full(s.size, 1.0 / ((n + 1) * s.size)) for s in groups])
    order = np.argsort(vals, kind="mergesort")
    cum = np.cumsum(wts[order])
    hit = np.flatnonzero(cum >= level - 1e-12)
    if hit.size == 0:
        return float(vals.max()), True
    return float(vals[order][hit[0]]), False


def calibrate(cal_recs, tau, tau_raw):
    mult, caps = {}, 0
    for arm in ("personal", "global", "raw"):
        for level in LEVELS:
            t = np.full(len(cal.OUTCOMES), np.nan)
            for j in NE_INDEX:
                lists = [r["err"][DECISION_BUDGET][:, j] / scales(r, tau, tau_raw)[arm][j] for r in cal_recs]
                t[j], cap = cluster_quantile(lists, level)
                caps += cap
            mult[(arm, level)] = t
    for level in LEVELS:
        mult[("shuffled", level)] = mult[("personal", level)]
    return mult, caps


def derange(n):
    return np.roll(np.arange(n), 1) if n > 1 else np.arange(n)


# ---------------------------------------------------------------- aggregation helpers
def per_query(x, groups=None):
    groups = groups or NE_GROUPS
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mods = np.stack([np.nanmean(x[:, idx], axis=1) for idx in groups.values()], axis=1)
        return np.nanmean(mods, axis=1)


def tie_cumsum(score, value):
    """Cumulative expected sum of `value` in ascending score order under uniform random tie-breaking (exact)."""
    order = np.argsort(score, kind="mergesort")
    s, v = np.asarray(score, float)[order], np.asarray(value, float)[order]
    _, start, counts = np.unique(s, return_index=True, return_counts=True)
    means = np.add.reduceat(v, start) / counts
    return np.concatenate([[0.0], np.cumsum(np.repeat(means, counts))])


def tie_sum(score, value, m):
    c = tie_cumsum(score, value)
    lo = int(np.floor(m + 1e-12))
    return float(c[lo] + (m - lo) * (c[min(lo + 1, len(c) - 1)] - c[lo]))


def aurc(score, loss):
    c = tie_cumsum(score, loss)
    return float(np.mean(c[1:] / np.arange(1, len(loss) + 1)))


def risk_at(score, loss, c):
    m = c * len(loss)
    return float(tie_sum(score, loss, m) / m)


def acquisition_value(score, l5, l10, rho):
    """MAE_random - MAE_policy when the rho share with the HIGHEST score is extended from 5 to 10 clips."""
    gain = l5 - l10
    n = len(gain)
    return float(tie_sum(-score, gain, rho * n) / n - rho * gain.mean())


# ---------------------------------------------------------------- study
def held_with_intervals(frame, cfg, design, available):
    train_stim, query_stim = sm.permitted(frame, design, cfg)
    outer = sm.folds(frame, cfg["outer_folds"], "session-outer", cfg["seed"])
    held_all, caps, fallbacks, folds_info = [], 0, 0, []
    for f in sorted(outer.unique()):
        pool, test = frame[outer != f], frame[outer == f]
        residual, rest_m, rules = fit_m18(pool, test, train_stim, cfg, available)
        train = pool[train_stim.loc[pool.index]]
        held = session_records(test, residual, rest_m, rules, train_stim, query_stim, available, design,
                               set(train.video), set(train.theme))
        calf = sm.folds(pool, CALIBRATION_FOLDS, "reliability-cal", cfg["seed"])
        cal_recs = sum(run_folds(pool, calf, train_stim, train_stim, cfg, available).values(), [])
        tau, tau_raw, fb = fold_priors(cal_recs)
        mult, cap = calibrate(cal_recs, tau, tau_raw)
        caps += cap
        fallbacks += fb
        sig = [scales(r, tau, tau_raw) for r in held]
        perm = derange(len(held))
        for i, r in enumerate(held):
            r["sigma"] = dict(sig[i], shuffled=sig[perm[i]]["personal"])
            r["mult"], r["fold"] = mult, int(f)
        folds_info.append({"fold": int(f), "held_sessions": len(held), "calibration_sessions": len(cal_recs),
                           "calibration_ids": len({r["pid"] for r in cal_recs})})
        held_all += held
    return held_all, caps, fallbacks, folds_info


def id_table(held):
    rows = {}
    for r in held:
        e = r["err"][DECISION_BUDGET]
        d = rows.setdefault(r["pid"], {"q": [], **{f"L{k}": [] for k in BUDGETS}})
        for k in BUDGETS:
            d[f"L{k}"].append(per_query(r["err"][k]))
        for arm in ARMS:
            for lv in LEVELS:
                w = r["mult"][(arm, lv)] * r["sigma"][arm]
                cov = np.where(np.isfinite(e), (e <= w).astype(float), np.nan)
                isc = np.where(np.isfinite(e), 2 * w + (2 / (1 - lv)) * np.maximum(e - w, 0), np.nan)
                d.setdefault(("cov", arm, lv), []).append(per_query(cov))
                d.setdefault(("isc", arm, lv), []).append(per_query(isc))
                d.setdefault(("wid", arm, lv), []).append(per_query(np.where(np.isfinite(e), 2 * w, np.nan)))
                for m, idx in NE_GROUPS.items():
                    d.setdefault(("mcov", arm, lv, m), []).append(per_query(cov, {m: idx}))
                    d.setdefault(("misc", arm, lv, m), []).append(per_query(isc, {m: idx}))
        for arm in ("personal", "raw"):
            d.setdefault(("score", arm), []).append(float(np.mean([np.mean(r["mult"][(arm, .90)][idx] * r["sigma"][arm][idx])
                                                                  for idx in NE_GROUPS.values()])))
        d["q"].append(r["index"])
    out = {}
    for pid, d in rows.items():
        keep = np.isfinite(np.concatenate(d[f"L{DECISION_BUDGET}"]))
        if not keep.any():
            continue
        item = {"queries": int(keep.sum()), "index": np.concatenate(d["q"])[keep]}
        for key, vals in d.items():
            if key == "q":
                continue
            if isinstance(key, tuple) and key[0] == "score":
                item[key] = float(np.mean(vals))
                continue
            v = np.concatenate(vals)[keep]
            item[key] = float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")
        out[pid] = item
    return out


def _ci(stat_fn, sample):
    return np.quantile(np.array([stat_fn(ix) for ix in sample]), [.025, .975]).tolist()


def summarize(ids, frame, caps, folds_info):
    pids = sorted(ids)
    n = len(pids)
    T = {k: np.array([ids[p][k] for p in pids]) for k in ids[pids[0]] if k != "index"}
    sample = np.random.default_rng(SEED).integers(0, n, (DRAWS, n))
    idx = np.concatenate([ids[p]["index"] for p in pids])
    out = {"ids": n, "queries": int(T["queries"].sum()), "query_key_sha256": grid_digest(frame.loc[idx]),
           "conformal_cap_hits": int(caps), "folds": folds_info,
           "mae_no_eye_by_budget": {str(k): float(T[f"L{k}"].mean()) for k in BUDGETS}}
    intervals = {}
    for lv in LEVELS:
        node = {}
        for arm in ARMS:
            c = T[("cov", arm, lv)]
            node[arm] = {"coverage": float(c.mean()), "coverage_ci95": _ci(lambda ix: c[ix].mean(), sample),
                         "coverage_min_id": float(c.min()), "ids_under_by_10pp": int((c < lv - 0.10).sum()),
                         "width": float(T[("wid", arm, lv)].mean()), "interval_score": float(T[("isc", arm, lv)].mean()),
                         "modality_coverage": {m: float(np.nanmean(T[("mcov", arm, lv, m)])) for m in NE_GROUPS},
                         "modality_interval_score": {m: float(np.nanmean(T[("misc", arm, lv, m)])) for m in NE_GROUPS}}
        for comp in ("global", "shuffled", "raw"):
            g = T[("isc", comp, lv)] - T[("isc", "personal", lv)]
            node[f"{comp}-personal"] = {"gain": float(g.mean()), "percent": float(100 * g.mean() / T[("isc", comp, lv)].mean()),
                                        "id_ci95": _ci(lambda ix: g[ix].mean(), sample),
                                        "improved": int((g > 1e-12).sum()), "worsened": int((g < -1e-12).sum())}
        intervals[f"{int(lv * 100)}"] = node
    out["intervals"] = intervals
    L5, L10 = T["L5"], T["L10"]
    scores = {"personal": T[("score", "personal")], "raw": T[("score", "raw")], "oracle_error": L5, "oracle_gain": L5 - L10}

    def sel(ix):
        loss = L5[ix]
        r = {"random": float(loss.mean())}
        for arm in ("personal", "raw", "oracle_error"):
            r[arm] = aurc(scores[arm][ix], loss)
        r["r50_personal"] = risk_at(scores["personal"][ix], loss, .5)
        r["r50_raw"] = risk_at(scores["raw"][ix], loss, .5)
        return r

    def acq(ix):
        return {f"{arm}@{rho}": acquisition_value(scores[arm][ix], L5[ix], L10[ix], rho)
                for arm in ("personal", "raw", "oracle_gain") for rho in RHOS}

    full_sel, full_acq = sel(np.arange(n)), acq(np.arange(n))
    boot_sel = [sel(ix) for ix in sample]
    boot_acq = [acq(ix) for ix in sample]

    def bci(boot, f):
        return np.quantile([f(b) for b in boot], [.025, .975]).tolist()

    out["selective"] = {
        "aurc": {k: full_sel[k] for k in ("random", "personal", "raw", "oracle_error")},
        "r50": {"personal": full_sel["r50_personal"], "raw": full_sel["r50_raw"], "full": full_sel["random"]},
        "random-personal_aurc": {"gain": full_sel["random"] - full_sel["personal"],
                                 "percent": 100 * (full_sel["random"] - full_sel["personal"]) / full_sel["random"],
                                 "id_ci95": bci(boot_sel, lambda b: b["random"] - b["personal"])},
        "raw-personal_aurc": {"gain": full_sel["raw"] - full_sel["personal"],
                              "id_ci95": bci(boot_sel, lambda b: b["raw"] - b["personal"])},
        "random-raw_aurc": {"gain": full_sel["random"] - full_sel["raw"],
                            "id_ci95": bci(boot_sel, lambda b: b["random"] - b["raw"])},
        "full-r50_personal": {"gain": full_sel["random"] - full_sel["r50_personal"],
                              "percent": 100 * (full_sel["random"] - full_sel["r50_personal"]) / full_sel["random"],
                              "id_ci95": bci(boot_sel, lambda b: b["random"] - b["r50_personal"])},
        "spearman_personal_score_vs_L5": float(spearmanr(scores["personal"], L5)[0]),
        "spearman_raw_score_vs_L5": float(spearmanr(scores["raw"], L5)[0]),
    }
    acqout = {"mean_gain_5_to_10": float((L5 - L10).mean()),
              "mean_gain_5_to_10_percent": float(100 * (L5 - L10).mean() / L5.mean()),
              "ids_gaining": int(((L5 - L10) > 1e-12).sum()),
              "spearman_personal_score_vs_gain": float(spearmanr(scores["personal"], L5 - L10)[0]),
              "spearman_raw_score_vs_gain": float(spearmanr(scores["raw"], L5 - L10)[0]),
              "spearman_L5_vs_gain": float(spearmanr(L5, L5 - L10)[0])}
    for key, v in full_acq.items():
        rho = key.split("@")[1]
        orc = full_acq[f"oracle_gain@{rho}"]
        acqout[key] = {"value": v, "percent_of_mean_L5": 100 * v / L5.mean(), "id_ci95": bci(boot_acq, lambda b: b[key]),
                       "share_of_oracle": v / orc if orc > 0 else None}
    out["acquisition"] = acqout
    return out


def _finite(value):
    """The receipt writer forbids NaN/inf (allow_nan=False); undefined statistics become null."""
    if isinstance(value, dict):
        return {k: _finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def evaluate(frame, cfg, design="held_id", task="pre_video", available=True):
    """Aggregate reliability node for one design (available coordinates, pre-video, no-eye scoring)."""
    if task != "pre_video" or not available:
        raise ValueError("reliability intervals are defined for pre_video / available only")
    cfg = cfg | sm.protocol()  # the runner passes runner.protocol() only; merge exactly as session_study.evaluate does
    held, caps, fallbacks, info = held_with_intervals(frame, cfg, design, available)
    ids = id_table(held)
    if len(ids) < 5:
        return {"status": "insufficient_ids", "design": design, "evaluated_sessions": len(held)}
    out = _finite(summarize(ids, frame, caps, info))
    return {"status": "scored", "design": design, "task": task, "population": "available", "scoring": "no_eye",
            "predictor": "M18", "evaluated_sessions": len(held), "tau_fallbacks": int(fallbacks), **out}
