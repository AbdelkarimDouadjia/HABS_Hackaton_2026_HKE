"""Campaign E8: how much individual calibration survives a change of recording day (FREEZE_E8.md, with amendment A1).

Runs on the HABS organizer mount only after explicit owner approval (process.py routes /data here). Locally it runs on
synthetic fixtures, which test the code and carry no scientific weight. Aggregates only: recorded codes stay in memory
(and in the runner's temporary stage files, which are deleted); neither codes nor per-ID values are written to outputs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
import warnings
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import campaign_e6_e7 as C67
from . import cloud
from . import engine as E
from . import study
from .method import reliability_intervals as ri
from .method import robust_rest_eb as rr
from .method import session_models as sm
from .method.median_baseline import common_median, select_alphas
from .raw import cohort_filter as C
from .raw import extract as X
from .raw import full_data as F

HERE = Path(__file__).resolve().parent
REPORT = "physiotrust_e8_study.json"
COVERAGE = "PHYSIOTRUST_E8_COVERAGE.json"
PLAN = {"wall_seconds": 3300, "extraction_seconds": 1500, "analysis_seconds": 1500, "finalize_seconds": 90}
TRANSITIONS = {"T2": 2, "T3": 3}
KS = (0, 1, 3, 5)
MIN_IDS = 8
MIN_CELL = 5
MIN_PROFILE_CLIPS = 5
MIN_COEF_SESSIONS = 10
MIN_KEPT_DRAWS = 0.5
PRACTICAL = 0.01
TIE = 1e-12
SEED = ri.SEED  # 301126, as frozen
OUTER_NAMESPACE, INNER_NAMESPACE = "e8-outer", "e8-inner"
INNER_FOLDS = 3
J = len(E.TARGETS)
ARMS = ("POP", "PREV_RAW", "PREV", *(f"REST_{k}" for k in KS), *(f"COMB_{k}" for k in KS), "DONOR_0", "DONOR_5")
STAGE_NAMES = tuple(f"E8_fold{f}" for f in range(study.OUTER_FOLDS))


def code_manifest() -> dict:
    """Platform-independent (POSIX-sorted) sha256 manifest for the E8 campaign package."""
    files = [*HERE.glob("*.py"), *HERE.glob("method/*"), *HERE.glob("raw/*"),
             HERE / "FREEZE_E8.md", HERE / "capabilities.json"]
    digest = {p.relative_to(HERE).as_posix(): hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
              for p in files if p.is_file() and p.suffix in {".py", ".json", ".md"}}
    whole = hashlib.sha256("".join(f"{k}\t{digest[k]}\n" for k in sorted(digest)).encode()).hexdigest()
    return {"files": digest, "sha256": whole}


def _code_hash(pid) -> str:
    return hashlib.sha256(str(pid).encode("utf-8")).hexdigest()


def all_day_sessions(frame, train_stim, query_stim, available, audit=None, all_days=False):
    """Calibrator session iterator over every recording day.

    train_m13_calibrators calls its session function with all_days=False, so this wrapper forces all days whatever
    the caller passes (FREEZE_E8 A1, fix of a defect found in pre-dispatch review).
    """
    return C67.day_sessions(frame, train_stim, query_stim, available, audit, all_days=True)


# ---------------------------------------------------------------- population model (M18, calibrators on all days)
class E8Population:
    """M18 trained on every day of the training IDs; rest calibrators and EB rules use sessions of all days."""

    def __init__(self, pool: pd.DataFrame, cfg: dict):
        if len(pool) < 30 or pool.participant_id.nunique() < 2:
            raise E.EngineError("INSUFFICIENT_TRAINING", "too few training rows")
        self.pool, self.cfg = pool, cfg
        stim = pd.Series(True, index=pool.index)
        alpha_s, _ = select_alphas(pool, cfg)
        alpha_ne, _ = select_alphas(pool, cfg, outcomes=sm.NON_EYE_OUTCOMES)
        self.alpha = np.where(np.isnan(alpha_ne), alpha_s, alpha_ne)
        self.baseline = partial(common_median, alphas=self.alpha)
        self.scale = sm.scale_for(pool)
        self.rest_m, self.rules, _, _ = rr.train_m13_calibrators(
            pool, stim, cfg, E.TASK, True, self.scale, self.baseline,
            folds_fn=sm.folds, predictions_fn=sm.predictions, sessions_fn=all_day_sessions,
            eb_penalty_fn=sm.eb_penalty)

    def residualize(self, held: pd.DataFrame) -> pd.DataFrame:
        if set(self.pool.participant_id) & set(held.participant_id):
            raise E.EngineError("ID_LEAKAGE", "a held participant also appears in the training data")
        y, fit_scale, _ = self.baseline(self.pool, held, self.cfg, E.TASK, True)
        base = y * fit_scale
        return pd.DataFrame((held[E.TARGETS].to_numpy(float) - base) / self.scale, columns=E.TARGETS, index=held.index)


def profile(source: pd.DataFrame, residual: pd.DataFrame):
    """Earlier-visit profile p (mean residual of exposure-1 clips; NaN where fewer than 5 finite) and |residual| rows."""
    rows = source[source.exposure.eq(1)]
    r = residual.loc[rows.index].to_numpy(dtype=float).reshape(len(rows), J)
    n = np.isfinite(r).sum(axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        p = np.where(n >= MIN_PROFILE_CLIPS, np.nanmean(r, axis=0) if len(r) else np.nan, np.nan)
    return p, np.abs(r)


def _new_audit() -> dict:
    return {n: {"evaluable": 0, "no_earlier_day": 0, "target_session_not_evaluable": 0, "no_finite_queries": 0,
                "no_usable_earlier_profile": 0} for n in TRANSITIONS}


def target_records(pop: E8Population, test: pd.DataFrame, fold: int, audit: dict):
    """Yield one record per evaluable target session (Day 2 or Day 3 with an earlier day) of the held rows.

    Source = most recent earlier day. A target whose source profile has no usable coordinate is excluded and counted
    (A1). Recorded codes stay in memory only (donor ordering, hashed query keys).
    """
    residual = pop.residualize(test)
    for pid, person in test.groupby("participant_id"):
        days = sorted(int(d) for d in person.day.unique())
        stim = pd.Series(True, index=person.index)
        for name, t in TRANSITIONS.items():
            if t not in days:
                continue
            earlier = [d for d in days if d < t]
            if not earlier:
                audit[name]["no_earlier_day"] += 1
                continue
            sess = list(C67.day_sessions(person, stim, stim, True, target_day=t))
            if not sess:
                audit[name]["target_session_not_evaluable"] += 1
                continue
            support, q = sess[0]
            q = q[residual.loc[q.index].notna().any(axis=1)]
            if q.empty:
                audit[name]["no_finite_queries"] += 1
                continue
            src_day = max(earlier)
            source = person[person.day.eq(src_day)]
            p, raw_prev = profile(source, residual)
            if not np.isfinite(p).any():
                audit[name]["no_usable_earlier_profile"] += 1
                continue
            rest = rr.predict_rest(pop.rest_m, {rc: rr.rest_value_from(q, rc) for rc in rr.REST_FEATURE_COLS})
            audit[name]["evaluable"] += 1
            yield {
                "pid": str(pid), "transition": name, "fold": int(fold), "cohort": str(q.cohort.iloc[0]),
                "source_day": int(src_day), "R": residual.loc[q.index].to_numpy(dtype=float),
                "keys": sorted(f"{_code_hash(pid)[:16]}:{t}:{int(o)}" for o in q.order),
                "seen_on_source_share": float(q.video.isin(set(source.video)).mean()),
                "support": support, "support_residual": residual.loc[support.index], "rules": pop.rules,
                "rest": np.asarray(rest, float), "p": p, "raw_prev": raw_prev,
            }


# ---------------------------------------------------------------- frozen coefficients (inner records, T2 only)
def coefficients(recs: list[dict]) -> dict:
    """Session-balanced least squares, no intercept, per coordinate.

    Fewer than 10 usable sessions: beta = 0, a = 1, b = 0. Rest column without variation (no accepted rest model, so
    the rest prior is constant): a = 1, b = beta, counted as rank-deficient (A1).
    """
    beta, a, b = np.zeros(J), np.ones(J), np.zeros(J)
    used, rank_deficient = np.zeros(J, dtype=int), np.zeros(J, dtype=int)
    for j in range(J):
        rows = []
        for r in recs:
            col = r["R"][:, j]
            if not np.isfinite(col).any():
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                y = float(np.nanmean(col))
            if np.isfinite(y) and np.isfinite(r["p"][j]) and np.isfinite(r["rest"][j]):
                rows.append((y, r["p"][j], r["rest"][j]))
        used[j] = len(rows)
        if len(rows) < MIN_COEF_SESSIONS:
            continue
        y, pj, rj = (np.array(v, float) for v in zip(*rows))
        if pj @ pj > 0:
            beta[j] = float(pj @ y / (pj @ pj))
        X2 = np.column_stack([rj, pj])
        if np.linalg.matrix_rank(X2) == 2:
            a[j], b[j] = np.linalg.lstsq(X2, y, rcond=None)[0]
        else:
            a[j], b[j], rank_deficient[j] = 1.0, beta[j], 1
    return {"beta": beta, "a": a, "b": b, "sessions": used, "rank_deficient": rank_deficient}


def _session_mae(err: np.ndarray) -> float:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return float(np.nanmean(ri.per_query(err)))


def _modality_mae(err: np.ndarray) -> dict:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return {m: float(np.nanmean(np.nanmean(err[:, idx], axis=1))) for m, idx in ri.NE_GROUPS.items()}


def arm_errors(rec: dict, coef: dict, donor_p: np.ndarray) -> dict:
    """|error| matrices (queries x targets) for every frozen arm of one target session."""
    R, sup, sres, rules = rec["R"], rec["support"], rec["support_residual"], rec["rules"]
    p, dp = np.nan_to_num(rec["p"], nan=0.0), np.nan_to_num(donor_p, nan=0.0)
    rest = rec["rest"]
    comb_prior = coef["a"] * rest + coef["b"] * p
    donor_prior = coef["a"] * rest + coef["b"] * dp
    shifts = {"POP": np.zeros(J), "PREV_RAW": p, "PREV": coef["beta"] * p}
    for k in KS:
        shifts[f"REST_{k}"] = rr.apply_eb(sup, sres, k, rest.copy(), rules)
        shifts[f"COMB_{k}"] = rr.apply_eb(sup, sres, k, comb_prior.copy(), rules)
    for k in (0, 5):
        shifts[f"DONOR_{k}"] = rr.apply_eb(sup, sres, k, donor_prior.copy(), rules)
    return {arm: np.abs(R - s) for arm, s in shifts.items()}


def donors(recs: list[dict]) -> list:
    """Wrong-person profiles: within (fold, transition), order by code hash and rotate by one."""
    out: list = [None] * len(recs)
    groups: dict = {}
    for i, r in enumerate(recs):
        groups.setdefault((r["fold"], r["transition"]), []).append(i)
    for idx in groups.values():
        idx = sorted(idx, key=lambda i: _code_hash(recs[i]["pid"]))
        rot = idx[1:] + idx[:1] if len(idx) > 1 else idx
        for i, d in zip(idx, rot):
            out[i] = recs[d]["p"] if d != i else np.full(J, np.nan)
    return out


# ---------------------------------------------------------------- cold-start intervals from the earlier visit (H4)
def _interval_stats(err: np.ndarray, half: np.ndarray, alpha: float):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ok = np.isfinite(err) & np.isfinite(half)
        cov = np.where(ok, (err <= half).astype(float), np.nan)
        isc = np.where(ok, 2 * half + (2 / alpha) * np.maximum(0.0, err - half), np.nan)
    return _session_mae(cov), _session_mae(isc)


def interval_arms(recs: list[dict], errs: list[dict], cal_recs: list[dict]) -> tuple[list[dict], int, int]:
    """Coverage and interval score at 80/90 for global and earlier-visit scales around REST_0, per held session.

    Scale prior and conformal multipliers come from the inner (training-ID) records of the same transition (A1).
    REST_0's shift is today's rest prior, so its calibration errors are |R - rest|.
    """
    out: list = [None] * len(recs)
    caps = 0
    nonfinite = 0
    for name in TRANSITIONS:
        members = [i for i, r in enumerate(recs) if r["transition"] == name]
        if not members:
            continue
        cal = [c for c in cal_recs if c["transition"] == name]
        cal_err = [np.abs(c["R"] - c["rest"]) for c in cal]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            tau = ri.id_mean(cal_err) if cal else np.full(J, np.nan)
        tau = np.maximum(np.nan_to_num(tau, nan=1.0), ri.FLOOR)

        def scale_of(rec, arm):
            return np.ones(J) if arm == "global" else ri.shrunk_scale(rec["raw_prev"], tau)

        cal_scale = {arm: [scale_of(c, arm) for c in cal] for arm in ("global", "earlier")}
        mult = {}
        for level in ri.LEVELS:
            for arm in ("global", "earlier"):
                m = np.full(J, np.nan)
                for j in range(J):
                    lists = [e[:, j] / s[j] for e, s in zip(cal_err, cal_scale[arm])]
                    m[j], cap = ri.cluster_quantile(lists, level)
                    caps += int(cap)
                nonfinite += int((~np.isfinite(m)).sum())
                mult[(arm, level)] = m
        for i in members:
            res = {}
            for level in ri.LEVELS:
                for arm in ("global", "earlier"):
                    half = np.broadcast_to(mult[(arm, level)] * scale_of(recs[i], arm), errs[i]["REST_0"].shape)
                    c, s = _interval_stats(errs[i]["REST_0"], half, 1.0 - level)
                    res[f"{arm}_{int(round(level * 100))}"] = {"coverage": c, "interval_score": s}
            out[i] = res
    return out, caps, nonfinite


# ---------------------------------------------------------------- one outer fold (a parallel stage)
def fold_result(frame: pd.DataFrame, fold: int) -> dict:
    """Held records of one outer fold, scored with coefficients and conformal multipliers learned inside its
    training IDs only (inner 3-fold cross-fitting). Returns numeric per-session summaries for aggregation."""
    cfg = E.config()
    outer = sm.folds(frame, study.OUTER_FOLDS, OUTER_NAMESPACE, SEED)
    train, held = frame[outer != fold], frame[outer == fold]
    audit = _new_audit()
    if held.empty:
        return {"fold": fold, "records": [], "audit": audit, "coef": None, "caps": 0, "nonfinite_multipliers": 0,
                "inner_records": 0}
    recs = list(target_records(E8Population(train, cfg), held, fold, audit))
    inner = sm.folds(train, INNER_FOLDS, INNER_NAMESPACE, SEED)
    inner_recs, inner_audit = [], _new_audit()
    for g in sorted(inner.unique()):
        sub = train[inner != g]
        if len(sub) < 30 or sub.participant_id.nunique() < 2:
            continue
        inner_recs += list(target_records(E8Population(sub, cfg), train[inner == g], -1, inner_audit))
    coef = coefficients([r for r in inner_recs if r["transition"] == "T2"])
    dons = donors(recs)
    errs = [arm_errors(r, coef, d) for r, d in zip(recs, dons)]
    ivals, caps, nonfinite = interval_arms(recs, errs, inner_recs)
    out = []
    for r, e, iv, d in zip(recs, errs, ivals, dons):
        out.append({"transition": r["transition"], "cohort": r["cohort"], "source_day": r["source_day"],
                    "queries": int(len(r["R"])),
                    # only a digest of this session's hashed query keys leaves the stage (A2)
                    "key_digest": hashlib.sha256("\n".join(r["keys"]).encode()).hexdigest(),
                    "seen_on_source_share": r["seen_on_source_share"],
                    "donor_profile_usable": bool(np.isfinite(d).any()),
                    "profile_usable": float(np.isfinite(r["p"]).mean()),
                    "mae": {arm: _session_mae(e[arm]) for arm in ARMS},
                    "mae_by_modality": {arm: _modality_mae(e[arm]) for arm in ARMS}, "intervals": iv})
    return {"fold": fold, "records": out, "audit": audit, "caps": caps, "nonfinite_multipliers": nonfinite,
            "inner_records": len(inner_recs),
            "coef": {k: [float(x) for x in v] for k, v in coef.items()}}


def stage_fold(frame: pd.DataFrame, path: str, *, fold: int) -> None:
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = fold_result(frame, fold)
    Path(path).write_text(json.dumps(ri._finite(out), allow_nan=False), encoding="utf-8")


# ---------------------------------------------------------------- frozen statistics and aggregation
def _counts(d: np.ndarray) -> dict:
    d = d[np.isfinite(d)]
    return {"improved": int((d > TIE).sum()), "worsened": int((d < -TIE).sum()), "tied": int((np.abs(d) <= TIE).sum())}


def contrast(a: np.ndarray, b: np.ndarray, seed: int) -> dict:
    """Paired per-ID difference a - b (positive: b has lower error)."""
    d = a - b
    out = C67._boot_mean_and_p(d, seed)
    out |= _counts(d)
    base = float(np.nanmean(a)) if np.isfinite(a).any() else None
    out["relative_to_first"] = (out["mean"] / base) if out["mean"] is not None and base else None
    return out


def ratio(num: np.ndarray, den: np.ndarray, seed: int) -> dict:
    ok = np.isfinite(num) & np.isfinite(den)
    num, den = num[ok], den[ok]
    if num.size < MIN_IDS:
        return {"n": int(num.size), "estimate": None, "id_ci95": None, "dropped_draws": None}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, num.size, (ri.DRAWS, num.size))
    n_b, d_b = num[idx].mean(axis=1), den[idx].mean(axis=1)
    keep = d_b > 0
    est = float(num.mean() / den.mean()) if den.mean() > 0 else None
    ci = ([float(v) for v in np.quantile(n_b[keep] / d_b[keep], [0.025, 0.975])]
          if keep.mean() >= MIN_KEPT_DRAWS else None)
    return {"n": int(num.size), "estimate": est, "id_ci95": ci, "dropped_draws": int((~keep).sum())}


def label_h(main: dict, control: dict) -> str:
    if main["mean"] is None:
        return "insufficient_data"
    lo, hi = main["id_ci95"]
    if main["mean"] > 0 and lo > 0:
        return ("earlier_visit_improves_cold_start" if control["mean"] is not None and control["id_ci95"][0] > 0
                else "improvement_not_person_specific")
    if hi < 0:
        return "earlier_visit_worsens_cold_start"
    return "not_resolved"


def label_h4(gain: dict, cov90, cov80) -> str:
    if gain["mean"] is None or cov90 is None or cov80 is None:
        return "insufficient_data"
    lo, hi = gain["id_ci95"]
    if gain["mean"] > 0 and lo > 0 and cov90 >= 0.85 and cov80 >= 0.75:
        return "earlier_visit_intervals_help"
    if hi < 0:
        return "earlier_visit_intervals_worse"
    return "not_resolved"


def _nanmean(values) -> float | None:
    """Mean ignoring NaN and JSON nulls; None when nothing is finite (written as null)."""
    a = np.array([np.nan if v is None else v for v in values], dtype=float)
    return float(np.nanmean(a)) if np.isfinite(a).any() else None


def summarize(folds: list[dict]) -> dict:
    recs = [r for f in folds for r in f["records"]]
    out = {}
    for name in TRANSITIONS:
        rs = [r for r in recs if r["transition"] == name]
        if len(rs) < MIN_IDS:
            out[name] = {"status": "insufficient_data", "ids": len(rs)}
            continue
        mae = {arm: np.array([np.nan if r["mae"][arm] is None else r["mae"][arm] for r in rs], float) for arm in ARMS}
        h1 = contrast(mae["REST_0"], mae["COMB_0"], SEED)
        c1 = contrast(mae["DONOR_0"], mae["COMB_0"], SEED + 1)
        h2 = contrast(mae["REST_5"], mae["COMB_5"], SEED + 2)
        c2 = contrast(mae["DONOR_5"], mae["COMB_5"], SEED + 3)
        keys_iv = list(rs[0]["intervals"])
        iv = {k: np.array([np.nan if r["intervals"][k]["interval_score"] is None else r["intervals"][k]["interval_score"]
                           for r in rs], float) for k in keys_iv}
        cv = {k: np.array([np.nan if r["intervals"][k]["coverage"] is None else r["intervals"][k]["coverage"]
                           for r in rs], float) for k in keys_iv}
        h4 = contrast(iv["global_90"], iv["earlier_90"], SEED + 4)
        cov = {k: _nanmean(v) for k, v in cv.items()}
        by_cohort = {}
        for c in sorted({r["cohort"] for r in rs}):
            cx = [i for i, r in enumerate(rs) if r["cohort"] == c]
            by_cohort[c] = ({"ids": len(cx), "suppressed": True} if len(cx) < MIN_CELL else
                            {"ids": len(cx), **{arm: _nanmean(mae[arm][cx])
                                                for arm in ("POP", "REST_0", "COMB_0", "PREV", "REST_5", "COMB_5")}})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            modality = {arm: {m: _nanmean([r["mae_by_modality"][arm][m] for r in rs]) for m in ri.NE_GROUPS}
                        for arm in ARMS}
        digests = sorted(r["key_digest"] for r in rs)
        out[name] = {
            "status": "computed", "role": "primary" if name == "T2" else "secondary",
            "ids": len(rs), "sessions": len(rs), "queries": int(sum(r["queries"] for r in rs)),
            "query_key_sha256": hashlib.sha256("\n".join(digests).encode()).hexdigest(),
            "degenerate_donor_profiles": int(sum(not r["donor_profile_usable"] for r in rs)),
            "source_days": {str(d): int(sum(r["source_day"] == d for r in rs)) for d in (1, 2)},
            "profile_coordinates_usable_share": float(np.mean([r["profile_usable"] for r in rs])),
            "query_videos_seen_on_source_share": float(np.mean([r["seen_on_source_share"] for r in rs])),
            "mae": {arm: _nanmean(v) for arm, v in mae.items()},
            "mae_by_modality": modality,
            "by_cohort": by_cohort,
            "H1_cold_start": {"rest0_minus_comb0": h1, "donor0_minus_comb0": c1, "label": label_h(h1, c1),
                              "practically_relevant": bool(h1["relative_to_first"] is not None
                                                           and h1["relative_to_first"] >= PRACTICAL)},
            "H2_five_slots": {"rest5_minus_comb5": h2, "donor5_minus_comb5": c2, "label": label_h(h2, c2)},
            "H3_survival": {"r5": ratio(mae["POP"] - mae["PREV"], mae["POP"] - mae["REST_5"], SEED + 5),
                            "r0": ratio(mae["POP"] - mae["PREV"], mae["POP"] - mae["REST_0"], SEED + 6)},
            "H4_cold_start_intervals": {"global90_minus_earlier90_isc": h4, "coverage": cov,
                                        "interval_score": {k: _nanmean(v) for k, v in iv.items()},
                                        "label": label_h4(h4, cov.get("earlier_90"), cov.get("earlier_80"))},
        }
    coefs = [f["coef"] for f in folds if f.get("coef")]
    if coefs:
        out["coefficients_fold_mean"] = {k: dict(zip(E.TARGETS, np.mean([c[k] for c in coefs], axis=0).tolist()))
                                         for k in ("beta", "a", "b")}
        out["coefficient_sessions_min"] = int(min(min(c["sessions"]) for c in coefs))
        out["rank_deficient_coordinates_by_fold"] = [int(sum(c["rank_deficient"])) for c in coefs]
    out["inner_records_by_fold"] = [int(f.get("inner_records", 0)) for f in folds]
    out["conformal_cap_hits"] = int(sum(int(f.get("caps", 0)) for f in folds))
    out["nonfinite_multipliers"] = int(sum(int(f.get("nonfinite_multipliers", 0)) for f in folds))
    out["audit"] = {n: {k: int(sum(f["audit"][n][k] for f in folds)) for k in folds[0]["audit"][n]}
                    for n in TRANSITIONS} if folds else {}
    out["status"] = "computed"
    return out


def analyse(frame: pd.DataFrame) -> dict:
    """Serial reference path (tests): every outer fold in this process, then the same aggregation."""
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        folds = [json.loads(json.dumps(ri._finite(fold_result(frame, f)))) for f in range(study.OUTER_FOLDS)]
    return summarize(folds)


# ---------------------------------------------------------------- job (same guarded extraction as E6-E7)
def run(data_dir, out_dir, *, mounted: bool, workers: int = 4) -> dict:
    started = time.monotonic()
    deadline = started + PLAN["wall_seconds"]
    root, out = Path(data_dir).resolve(strict=True), Path(out_dir).resolve()
    if mounted != (root == cloud.MOUNT):
        raise ValueError("the organizer mount is read only in mounted mode, and mounted mode reads only the mount")
    if out.is_relative_to(root):
        raise ValueError("output must lie outside the input tree")
    out.mkdir(parents=True, exist_ok=True)
    if (out / REPORT).exists():
        raise FileExistsError("use a fresh output directory")
    cfg = cloud.config()
    manifest = code_manifest()
    receipt = {
        "study": "PhysioTrust Campaign E8 (cross-day calibration survival)",
        "mode": "organizer_mount" if mounted else "synthetic_fixture",
        "protocol_sha256": manifest["files"]["FREEZE_E8.md"],
        "code_sha256": manifest["sha256"],
        "code_files": manifest["files"],
        "job_status": "started",
        "device": "cpu",
        "versions": cloud._versions(),
        "effective_cpu_count": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count(),
    }
    cloud._write(out / REPORT, receipt)
    if mounted:
        excluded, cohort_evidence = C.mounted_exclusions(root)
    else:
        excluded, cohort_evidence = frozenset(), {"fixture": True}
    recordings, released, _ = X.inventory(root, excluded, prospective=True)
    if any(C.cohort(r.trials[0]["cohort"]) in {None, "1"} for r in recordings):
        raise ValueError("Protected or ambiguous cohort entered the extraction plan")
    if mounted:
        for name in list(released):
            if name.startswith("reserved_"):
                released["metadata_excluded_" + name.removeprefix("reserved_")] = released.pop(name)
        released["masked_recorded_ids"] = cohort_evidence["masked_recorded_codes_excluded"]
    tasks = sorted(recordings, key=lambda r: hashlib.sha256(r.bdf.name.encode()).hexdigest())
    receipt |= {"job_status": "extraction_started", "cohort_exclusion": cohort_evidence, "inventory": released,
                "declared_streams": F.channels(tasks)}
    cloud._write(out / REPORT, receipt)
    stop = min(started + PLAN["extraction_seconds"], deadline - PLAN["analysis_seconds"] - PLAN["finalize_seconds"])

    def checkpoint(counts, attempted, pending, rows):
        cloud._write(out / COVERAGE, {"status": "extracting", "attempted": attempted, "pending": pending, "rows": rows,
                                      "eye_access_violations": int(counts.get("eye_access_violations", 0))})

    t = time.monotonic()
    results, counts, runtimes, unresolved = F.run_extraction(tasks, cfg, workers, stop, cloud.measure, checkpoint)
    counts = dict(counts)
    counts.setdefault("eye_access_violations", 0)
    receipt["extraction"] = {
        "counts": counts,
        "recordings_planned": len(tasks),
        "workers": workers,
        "wall_seconds": round(time.monotonic() - t, 3),
        "median_recording_seconds": float(np.median(runtimes)) if runtimes else None,
        "unresolved_recording_manifest_sha256": unresolved,
        "eye_access_violations": int(counts["eye_access_violations"]),
        "recordings_without_violation_report": int(counts.get("timed_out_recordings", 0)
                                                   + counts.get("unattempted_recordings", 0)),
    }
    if not results:
        receipt["job_status"] = "no_rows"
        cloud._write(out / REPORT, receipt)
        return receipt
    frame = X.frame_from(results)
    receipt["population"] = cloud.population(frame)
    receipt["coverage_audit"] = C67.coverage_audit(frame)
    receipt["job_status"] = "analysis_started"
    cloud._write(out / REPORT, receipt)
    budget = min(PLAN["analysis_seconds"], deadline - time.monotonic() - PLAN["finalize_seconds"])
    stages = cloud._bounded({name: (partial(stage_fold, fold=f), frame) for f, name in enumerate(STAGE_NAMES)}, budget)
    receipt["stages"] = {name: phase for name, (_, phase) in stages.items()}
    if all(p["status"] == "computed" for _, p in stages.values()):
        try:
            receipt["E8"] = summarize([stages[name][0] for name in STAGE_NAMES])
            receipt["job_status"] = "completed"
        except Exception as err:  # noqa: BLE001 - recorded, never partial
            receipt["E8"] = None
            receipt["job_status"] = f"aggregation_failed:{type(err).__name__}"
    else:
        receipt["E8"] = None
        receipt["job_status"] = "partial_stages"
    receipt["elapsed_seconds"] = round(time.monotonic() - started, 3)
    cloud._write(out / REPORT, receipt)
    cloud._write(out / COVERAGE, {"status": "final", "inventory": released, "extraction": receipt["extraction"],
                                  "population": receipt["population"], "coverage_audit": receipt["coverage_audit"]})
    sums = "".join(f"{hashlib.sha256((out / n).read_bytes()).hexdigest()}  {n}\n" for n in (REPORT, COVERAGE))
    (out / "SHA256SUMS.txt").write_text(sums, encoding="utf-8")
    return receipt


def process(data_dir, out_dir):
    """HABS dispatch enters here only for the organizer mount after explicit owner approval."""
    receipt = run(data_dir, out_dir, mounted=True)
    if receipt["job_status"] != "completed":
        raise RuntimeError(f"campaign E8 incomplete: {receipt['job_status']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    a = parser.parse_args()
    r = run(a.data, a.out, mounted=False, workers=a.workers)
    print(r["job_status"], r.get("elapsed_seconds"))
