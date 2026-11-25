"""Budget-generalized pre-query reliability around the eye-free M18 point predictor.

At nominal budget 5 every function here reproduces research/h100/reliability_intervals.py exactly (tests check it):
the personal scale is the shrunk mean leave-one-support-out absolute error, the raw scale is the shrunk mean absolute
support residual, and the interval multiplier is the participant-cluster split-conformal quantile of
|error| / scale over calibration sessions (weight 1/(N+1) per calibration participant, split over its queries).
"""
from __future__ import annotations

import warnings

import numpy as np

from .method import calibration as cal
from .method import reliability_intervals as ri
from .method import robust_rest_eb as rr

BUDGETS = (0, 1, 3, 5, 10)
LEVELS = ri.LEVELS
ARMS = ("personal", "global", "raw")
N_TARGETS = len(cal.OUTCOMES)


def diagnostics(support, residual, prior, rules, k):
    """Pre-query support diagnostics at nominal budget k: |leave-one-out error| and |support residual| per clip."""
    loo, raw = [], []
    for idx in support.index[support.order.le(k)]:
        r_s = residual.loc[idx].to_numpy(dtype=float)
        loo.append(np.abs(r_s - rr.apply_eb(support.drop(index=idx), residual, k, prior, rules)))
        raw.append(np.abs(r_s))
    shape = (len(loo), N_TARGETS)
    return np.asarray(loo, float).reshape(shape), np.asarray(raw, float).reshape(shape)


def priors(cal_recs, k):
    """Population scale priors at budget k from calibration sessions (ID-balanced mean |error|; fallback 1)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        tau = ri.id_mean([r["err"][k] for r in cal_recs])
        raws = [r["raw"][k] for r in cal_recs if len(r["raw"][k])]
        tau_raw = ri.id_mean(raws) if raws else np.full(N_TARGETS, np.nan)
    fallbacks = int((~np.isfinite(tau)).sum() + (~np.isfinite(tau_raw)).sum())
    return (np.maximum(np.nan_to_num(tau, nan=1.0), ri.FLOOR), np.maximum(np.nan_to_num(tau_raw, nan=1.0), ri.FLOOR),
            fallbacks)


def scales(loo, raw, tau, tau_raw):
    return {"personal": ri.shrunk_scale(loo, tau), "global": np.ones(N_TARGETS), "raw": ri.shrunk_scale(raw, tau_raw)}


def calibrate(cal_recs, k):
    """Conformal multipliers per arm and level at budget k; also the calibration sessions' reliability scores."""
    tau, tau_raw, fallbacks = priors(cal_recs, k)
    sig = [scales(r["loo"][k], r["raw"][k], tau, tau_raw) for r in cal_recs]
    mult, caps = {}, 0
    for arm in ARMS:
        for level in LEVELS:
            t = np.full(N_TARGETS, np.nan)
            for j in range(N_TARGETS):
                t[j], cap = ri.cluster_quantile([r["err"][k][:, j] / s[arm][j] for r, s in zip(cal_recs, sig)], level)
                caps += cap
            mult[(arm, level)] = t
    scores = np.array([score(mult, s) for s in sig])
    return {"tau": tau, "tau_raw": tau_raw, "mult": mult, "caps": caps, "fallbacks": fallbacks,
            "calibration_scores": scores, "calibration_ids": len({r["pid"] for r in cal_recs}),
            "calibration_sessions": len(cal_recs)}


def score(mult, sigma, arm="personal"):
    """Session reliability score: mean over modalities of the mean 90% half-width (normalized units); the H100 score."""
    return float(np.mean([np.mean(mult[(arm, .90)][idx] * sigma[arm][idx]) for idx in ri.NE_GROUPS.values()]))
