"""Full-dataset eye-free campaign E6-E7 (FREEZE_E6_E7.md):
- Stage A: Complete Cohort x Day coverage and missingness audit across all authorized non-C1 days and cohorts.
- Campaign E6: Separate Day-1 within-session reliability (held-ID budgets 0/1/3/5/10, one-slot contrast, 4-cohort LOCO,
  and held-theme double-unseen check) trained strictly on Day-1 sessions (zero Day-2/Day-3 leakage).
- Campaign E7: Modality-specific reliability mechanism decomposition (coverage, width, undercoverage penalty,
  heteroscedasticity, usable support rate, and Holm-Bonferroni multiplicity control across EEG/ECG/EDA/Respiration)
  evaluated separately on clean Day-2 and clean Day-1 populations.

Uses physiotrust/raw (eye-free guarded extractor) exclusively; CPU-only by design; aggregate-only receipts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
import warnings
from collections import Counter
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from threadpoolctl import threadpool_limits

from . import cloud
from . import engine as E
from . import reliability as rel
from . import study
from .method import calibration as cal
from .method import reliability_intervals as ri
from .method import robust_rest_eb as rr
from .method import session_models as sm
from .method.median_baseline import common_median, select_alphas
from .raw import cohort_filter as C
from .raw import extract as X
from .raw import full_data as F

HERE = Path(__file__).resolve().parent
REPORT = "physiotrust_e6_e7_study.json"
COVERAGE = "PHYSIOTRUST_E6_E7_COVERAGE.json"
PLAN = {"wall_seconds": 3300, "extraction_seconds": 1500, "analysis_seconds": 1500, "finalize_seconds": 90}
MODALITIES = ("EEG", "ECG", "EDA", "Respiration")
MODALITY_IDX = {m: [E.TARGETS.index(c) for c in cal.TARGETS[m]] for m in MODALITIES}
E7_BUDGETS = (1, 5)
MIN_E7_SESSIONS = 8
STAGE_NAMES = ("E6a_E7_day1", "E6b_day1_loco", "E6c_day1_held_theme", "E7_day2")


def code_manifest() -> dict:
    """Platform-independent (POSIX-sorted) sha256 manifest for the E6-E7 campaign package."""
    files = [*HERE.glob("*.py"), *HERE.glob("method/*"), *HERE.glob("raw/*"),
             HERE / "FREEZE_E6_E7.md", HERE / "capabilities.json"]
    digest = {p.relative_to(HERE).as_posix(): hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
              for p in files if p.is_file() and p.suffix in {".py", ".json", ".md"}}
    whole = hashlib.sha256("".join(f"{k}\t{digest[k]}\n" for k in sorted(digest)).encode()).hexdigest()
    return {"files": digest, "sha256": whole}


def day_sessions(frame: pd.DataFrame, train_stim: pd.Series, query_stim: pd.Series,
                 available: bool, audit=None, all_days: bool = False, *, target_day: int = 1):
    """Session iterator identical to session_models.sessions, targeting a specific recording day."""
    eligible = frame if all_days else frame.loc[frame.day.eq(target_day)]
    for _, session in eligible.groupby(["participant_id", "day"]):
        s = session.sort_values("order")
        if (s.order.duplicated().any() or s.cohort.nunique() != 1
                or not np.isfinite(s[["start_s", "end_s"]]).all().all()
                or (s.end_s <= s.start_s).any()
                or (s.start_s.to_numpy()[1:] < s.end_s.to_numpy()[:-1]).any()):
            if audit is not None:
                audit["invalid_chronology_or_cohort_sessions"] += 1
            continue
        early = s[s.order.le(10)]
        later = s[s.order.gt(10) & s.exposure.eq(1) & ~s.video.isin(early.video) & query_stim.loc[s.index]]
        if not early.empty:
            later = later[later.start_s.ge(early.end_s.max())]
        support = early[early.exposure.eq(1) & train_stim.loc[early.index]]
        complete = s[cal.OUTCOMES].notna()
        valid = complete.any(axis=1) if available else complete.all(axis=1)
        later = later.loc[valid.loc[later.index]]
        if not later.empty:
            yield support, later
        elif audit is not None:
            audit["no_late_matched_queries_sessions"] += 1


class DayPopulation:
    """Eye-free M18 population model bound to a specified recording day (strictly day-separated when fit_all_days=False)."""

    def __init__(self, pool: pd.DataFrame, cfg: dict, target_day: int):
        if len(pool) < 30 or pool.participant_id.nunique() < 2:
            raise E.EngineError("INSUFFICIENT_TRAINING", "too few training rows")
        self.pool, self.cfg, self.target_day = pool, cfg, int(target_day)
        stim = pd.Series(True, index=pool.index)
        alpha_s, _ = select_alphas(pool, cfg)
        alpha_ne, _ = select_alphas(pool, cfg, outcomes=sm.NON_EYE_OUTCOMES)
        self.alpha = np.where(np.isnan(alpha_ne), alpha_s, alpha_ne)
        self.baseline = partial(common_median, alphas=self.alpha)
        self.scale = sm.scale_for(pool)
        sess_fn = partial(day_sessions, target_day=self.target_day)
        self.rest_m, self.rules, _, _ = rr.train_m13_calibrators(
            pool, stim, cfg, E.TASK, True, self.scale, self.baseline,
            folds_fn=sm.folds, predictions_fn=sm.predictions, sessions_fn=sess_fn, eb_penalty_fn=sm.eb_penalty)

    def residualize(self, held: pd.DataFrame):
        if set(self.pool.participant_id) & set(held.participant_id):
            raise E.EngineError("ID_LEAKAGE", "a held participant also appears in the training data")
        y, fit_scale, _ = self.baseline(self.pool, held, self.cfg, E.TASK, True)
        base = y * fit_scale
        residual = pd.DataFrame((held[E.TARGETS].to_numpy(float) - base) / self.scale, columns=E.TARGETS, index=held.index)
        return residual, base


def day_evaluation_records(pop: DayPopulation, test: pd.DataFrame, target_day: int,
                           train_stim: pd.Series | None = None, query_stim: pd.Series | None = None,
                           budgets=rel.BUDGETS):
    residual, _ = pop.residualize(test)
    t_stim = pd.Series(True, index=test.index) if train_stim is None else train_stim.loc[test.index]
    q_stim = pd.Series(True, index=test.index) if query_stim is None else query_stim.loc[test.index]
    out = []
    for support, q in day_sessions(test, t_stim, q_stim, True, target_day=target_day):
        q = q[residual.loc[q.index].notna().any(axis=1)]
        if q.empty:
            continue
        _, shift, diag = E._session_core(pop, support, q, residual, budgets)
        base = residual.loc[q.index].to_numpy(dtype=float)
        sup_obs = {k: {m: int(support[support.order.le(k)][cal.TARGETS[m]].notna().any(axis=1).sum())
                       for m in MODALITIES} for k in budgets}
        out.append({"pid": str(q.participant_id.iloc[0]), "index": q.index.to_numpy(),
                    "err": {k: np.abs(base - shift[k]) for k in budgets},
                    "loo": {k: diag[k][0] for k in budgets}, "raw": {k: diag[k][1] for k in budgets},
                    "usable_support": {k: int(len(diag[k][0])) for k in budgets},
                    "usable_support_by_modality": sup_obs})
    return out


def fit_day_fold(train: pd.DataFrame, target_day: int, cfg: dict):
    pop = DayPopulation(train, cfg, target_day)
    folds = sm.folds(train, E.CALIBRATION_FOLDS, "reliability-cal", cfg["seed"])
    cal_recs = []
    for f in sorted(folds.unique()):
        tr_sub, te_sub = train[folds != f], train[folds == f]
        if len(tr_sub) < 30 or tr_sub.participant_id.nunique() < 2:
            continue
        cal_recs += day_evaluation_records(DayPopulation(tr_sub, cfg, target_day), te_sub, target_day)
    if len({r["pid"] for r in cal_recs}) < 5:
        raise E.EngineError("INSUFFICIENT_CALIBRATION", f"fewer than 5 calibration participants for day {target_day}")
    return pop, {k: rel.calibrate(cal_recs, k) for k in rel.BUDGETS}


def day_held(frame: pd.DataFrame, target_day: int, *, fit_all_days: bool = False, seed: int | None = None):
    """4-fold outer held-ID evaluation for a specific recording day."""
    cfg = E.config()
    src = frame if fit_all_days else frame[frame.day.eq(target_day)].copy()
    if len(src) < 30 or src.participant_id.nunique() < E.MIN_TRAINING_IDS:
        return [], {}
    outer = sm.folds(src, study.OUTER_FOLDS, "session-outer", cfg["seed"] if seed is None else seed)
    records, calib = [], {}
    for f in sorted(outer.unique()):
        pop, cal_map = fit_day_fold(src[outer != f], target_day, cfg)
        recs = day_evaluation_records(pop, src[outer == f], target_day)
        for r in recs:
            r["fold"] = int(f)
        records += recs
        calib[int(f)] = cal_map
    return records, calib


def day_loco(frame: pd.DataFrame, target_day: int, cohort: str, budgets=(0, 1, 5, 10)):
    """Leave-one-cohort-out strictly within target_day (zero cross-day rows)."""
    cfg = E.config()
    day_df = frame[frame.day.eq(target_day)].copy()
    cohorts = day_df.cohort.astype(str)
    train, test = day_df[cohorts != cohort], day_df[cohorts == cohort]
    try:
        if train.participant_id.nunique() < E.MIN_TRAINING_IDS:
            raise E.EngineError("INSUFFICIENT_TRAINING", "fewer than minimum training participants")
        pop, cal_map = fit_day_fold(train, target_day, cfg)
    except E.EngineError as err:
        return {"status": "training_refused", "code": err.code}
    recs = day_evaluation_records(pop, test, target_day)
    ids_held = len({r["pid"] for r in recs})
    seen = set(train.video)
    q_index = np.concatenate([r["index"] for r in recs]) if recs else np.array([], dtype=int)
    base = {
        "day": int(target_day),
        "held_ids": ids_held,
        "held_sessions": len(recs),
        "training_ids": int(train.participant_id.nunique()),
        "training_cohorts": sorted(set(cohorts[cohorts != cohort])),
        "query_video_seen_in_training_share": float(test.loc[q_index, "video"].isin(seen).mean()) if len(q_index) else None,
        "conformal_cap_hits": {str(k): int(cal_map[k]["caps"]) for k in rel.BUDGETS},
    }
    if ids_held < study.MIN_HELD_COHORT_IDS:
        return base | {"status": "insufficient_held_ids", "minimum": study.MIN_HELD_COHORT_IDS}
    for r in recs:
        r["fold"] = 0
    calib = {0: cal_map}
    nodes = {}
    for k in budgets:
        view = study.budget_view(recs, calib, k)
        ids = ri.id_table(view)
        node = ri._finite(ri.summarize(ids, test, int(cal_map[k]["caps"]), []))
        node.pop("acquisition", None)
        node.pop("folds", None)
        flag = ri._finite(study.flag_endpoint(view, ids))
        nodes[str(k)] = {"node": node, "flag": flag, "rules": study.rules(node, flag, k),
                         "mean_usable_support_clips": float(np.mean([r["usable_support"] for r in view]))}
    evaluable = {k: int(v["node"]["ids"]) for k, v in nodes.items()}
    if min(evaluable.values()) < study.MIN_HELD_COHORT_IDS:
        return base | {"status": "insufficient_held_ids", "minimum": study.MIN_HELD_COHORT_IDS, "evaluable_ids": evaluable}
    return base | {"status": "scored", "budgets": nodes}


def day_held_theme(frame: pd.DataFrame, target_day: int, seed: int | None = None):
    """Double-unseen (held participant + held stimulus theme) descriptive check at budget 5 on target_day."""
    cfg = E.config()
    day_df = frame[frame.day.eq(target_day)].copy()
    if len(day_df) < 30 or day_df.participant_id.nunique() < E.MIN_TRAINING_IDS:
        return {"status": "insufficient_data"}
    train_stim, query_stim = sm.permitted(day_df, "held_theme", cfg)
    outer = sm.folds(day_df, study.OUTER_FOLDS, "session-outer", cfg["seed"] if seed is None else seed)
    records, calib = [], {}
    for f in sorted(outer.unique()):
        tr = day_df[(outer != f) & train_stim]
        te = day_df[outer == f]
        if len(tr) < 30 or tr.participant_id.nunique() < E.MIN_TRAINING_IDS:
            continue
        try:
            pop, cal_map = fit_day_fold(tr, target_day, cfg)
        except E.EngineError:
            continue
        recs = day_evaluation_records(pop, te, target_day, train_stim=train_stim, query_stim=query_stim)
        for r in recs:
            r["fold"] = int(f)
        records += recs
        calib[int(f)] = cal_map
    if len({r["pid"] for r in records}) < study.MIN_HELD_COHORT_IDS:
        return {"status": "insufficient_held_ids", "ids": len({r["pid"] for r in records})}
    view = study.budget_view(records, calib, 5)
    ids = ri.id_table(view)
    node = ri._finite(ri.summarize(ids, day_df, sum(int(calib[f][5]["caps"]) for f in calib), []))
    node.pop("acquisition", None)
    node.pop("folds", None)
    flag = ri._finite(study.flag_endpoint(view, ids))
    return {"status": "computed", "node": node, "flag": flag, "rules": study.rules(node, flag, 5)}


def coverage_audit(frame: pd.DataFrame) -> dict:
    """Complete Cohort x Day coverage and exclusion audit (aggregate only)."""
    by_day, by_cohort_day = {}, {}
    stim = pd.Series(True, index=frame.index)
    for day in sorted(int(d) for d in frame.day.dropna().unique()):
        df_d = frame[frame.day.eq(day)]
        audit = Counter()
        valid_sessions = list(day_sessions(df_d, stim, stim, True, audit=audit, target_day=day))
        by_day[str(day)] = {
            "rows": int(len(df_d)),
            "recorded_ids": int(df_d.participant_id.nunique()),
            "extracted_sessions": int(df_d[["participant_id", "day"]].drop_duplicates().shape[0]),
            "evaluable_sessions": int(len(valid_sessions)),
            "evaluable_late_queries": int(sum(len(q) for _, q in valid_sessions)),
            "excluded_invalid_chronology_or_cohort": int(audit["invalid_chronology_or_cohort_sessions"]),
            "excluded_no_late_matched_queries": int(audit["no_late_matched_queries_sessions"]),
            "cohorts": sorted(df_d.cohort.astype(str).unique()),
            "finite_target_share_by_modality": {
                m: float(df_d[cal.TARGETS[m]].notna().mean().mean()) for m in MODALITIES
            },
            "rest_feature_share": {r: float(df_d[r].notna().mean()) for r in E.REST if r in df_d},
        }
        for cohort in sorted(df_d.cohort.astype(str).unique()):
            sub = df_d[df_d.cohort.astype(str).eq(cohort)]
            c_audit = Counter()
            c_sess = list(day_sessions(sub, stim, stim, True, audit=c_audit, target_day=day))
            by_cohort_day[f"cohort_{cohort}_day_{day}"] = {
                "cohort": cohort,
                "day": int(day),
                "rows": int(len(sub)),
                "recorded_ids": int(sub.participant_id.nunique()),
                "evaluable_sessions": int(len(c_sess)),
                "evaluable_late_queries": int(sum(len(q) for _, q in c_sess)),
                "excluded_invalid_chronology_or_cohort": int(c_audit["invalid_chronology_or_cohort_sessions"]),
                "excluded_no_late_matched_queries": int(c_audit["no_late_matched_queries_sessions"]),
                "finite_target_share_by_modality": {
                    m: float(sub[cal.TARGETS[m]].notna().mean().mean()) for m in MODALITIES
                },
            }
    return {"by_day": by_day, "by_cohort_day": by_cohort_day}


def _holm_bonferroni(pvals: dict[str, float | None]) -> dict[str, float | None]:
    """Holm-Bonferroni step-down adjusted p-values across finite endpoints."""
    valid = [(k, float(v)) for k, v in pvals.items() if v is not None and np.isfinite(v)]
    out: dict[str, float | None] = {k: None for k in pvals}
    if not valid:
        return out
    m = len(valid)
    valid.sort(key=lambda kv: (kv[1], kv[0]))
    running = 0.0
    for i, (k, p) in enumerate(valid):
        adj = min(1.0, (m - i) * p)
        running = max(running, adj)
        out[k] = float(running)
    return out


def _boot_mean_and_p(values: np.ndarray, seed: int) -> dict:
    v = values[np.isfinite(values)]
    if v.size < MIN_E7_SESSIONS:
        return {"n": int(v.size), "mean": None, "id_ci95": None, "p_two_sided": None}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, v.size, (ri.DRAWS, v.size))
    boots = v[idx].mean(axis=1)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    # Two-sided bootstrap p-value against zero (smoothed with +1 / (B+1))
    p = float(2.0 * min((np.sum(boots <= 0.0) + 1) / (ri.DRAWS + 1),
                        (np.sum(boots >= 0.0) + 1) / (ri.DRAWS + 1)))
    return {"n": int(v.size), "mean": float(v.mean()), "id_ci95": [float(lo), float(hi)], "p_two_sided": min(1.0, p)}


def _boot_spearman_and_p(x: np.ndarray, y: np.ndarray, seed: int) -> dict:
    ok = np.isfinite(x) & np.isfinite(y)
    xv, yv = x[ok], y[ok]
    if xv.size < MIN_E7_SESSIONS or np.std(xv) <= 1e-12 or np.std(yv) <= 1e-12:
        return {"n": int(xv.size), "spearman": None, "id_ci95": None, "p_two_sided": None}
    obs = float(spearmanr(xv, yv).statistic)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, xv.size, (ri.DRAWS, xv.size))
    rx = rankdata(xv[idx], axis=1)
    ry = rankdata(yv[idx], axis=1)
    dx = rx - rx.mean(axis=1, keepdims=True)
    dy = ry - ry.mean(axis=1, keepdims=True)
    denom = np.sqrt(np.sum(dx * dx, axis=1) * np.sum(dy * dy, axis=1))
    valid = denom > 1e-12
    arr = np.sum(dx[valid] * dy[valid], axis=1) / denom[valid]
    arr = arr[np.isfinite(arr)]
    if arr.size < 100:
        return {"n": int(xv.size), "spearman": obs if np.isfinite(obs) else None, "id_ci95": None, "p_two_sided": None}
    lo, hi = np.quantile(arr, [0.025, 0.975])
    p = float(2.0 * min((np.sum(arr <= 0.0) + 1) / (arr.size + 1),
                        (np.sum(arr >= 0.0) + 1) / (arr.size + 1)))
    return {"n": int(xv.size), "spearman": obs, "id_ci95": [float(lo), float(hi)], "p_two_sided": min(1.0, p)}


def _classify(est: float | None, ci95: list[float] | None, p_holm: float | None) -> str:
    if est is None or ci95 is None or p_holm is None:
        return "undefined"
    if est > 0 and ci95[0] > 0 and p_holm < 0.05:
        return "confirmed_exposed"
    if est < 0 and ci95[1] < 0 and p_holm < 0.05:
        return "worse_exposed"
    return "not_resolved"


def modality_mechanism(records: list[dict], calib: dict, budgets=E7_BUDGETS) -> dict:
    """E7: per-modality 90% interval-score decomposition, error ranking, and Holm-Bonferroni control."""
    if not records:
        return {"status": "insufficient_data"}
    alpha = 0.10  # 90% interval
    out = {}
    for k in budgets:
        # Build per-session modality arrays matched across all arms at budget k.
        per_mod = {m: {arm: {"cov": [], "width": [], "penalty": [], "isc": []}
                       for arm in ("personal", "global", "raw", "shuffled")}
                   | {"scale": [], "mae": [], "has_support": []}
                   for m in MODALITIES}
        for f in sorted({r["fold"] for r in records}):
            rs = [r for r in records if r["fold"] == f]
            c = calib[f][k]
            sig = [rel.scales(r["loo"][k], r["raw"][k], c["tau"], c["tau_raw"]) for r in rs]
            perm = ri.derange(len(rs))
            mult = dict(c["mult"])
            mult[("shuffled", 0.90)] = mult[("personal", 0.90)]
            for i, r in enumerate(rs):
                err = r["err"][k]
                s_map = dict(sig[i], shuffled=sig[perm[i]]["personal"])
                for m in MODALITIES:
                    cols = MODALITY_IDX[m]
                    em = err[:, cols]
                    if not np.isfinite(em).any():
                        continue
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        per_mod[m]["mae"].append(float(np.nanmean(em)))
                        per_mod[m]["scale"].append(float(np.mean(mult[("personal", 0.90)][cols] * s_map["personal"][cols])))
                        sup_m = (r.get("usable_support_by_modality") or {}).get(k, {}).get(m, 0)
                        per_mod[m]["has_support"].append(float(sup_m > 0))
                        for arm in ("personal", "global", "raw", "shuffled"):
                            hw = mult[(arm, 0.90)][cols] * s_map[arm][cols]
                            hw_b = np.broadcast_to(hw[None, :], em.shape)
                            fin = np.isfinite(em) & np.isfinite(hw_b)
                            if not fin.any():
                                per_mod[m][arm]["cov"].append(np.nan)
                                per_mod[m][arm]["width"].append(np.nan)
                                per_mod[m][arm]["penalty"].append(np.nan)
                                per_mod[m][arm]["isc"].append(np.nan)
                            else:
                                cov = (em <= hw_b)[fin].mean()
                                width = (2.0 * hw_b)[fin].mean()
                                pen = ((2.0 / alpha) * np.maximum(0.0, em - hw_b))[fin].mean()
                                per_mod[m][arm]["cov"].append(float(cov))
                                per_mod[m][arm]["width"].append(float(width))
                                per_mod[m][arm]["penalty"].append(float(pen))
                                per_mod[m][arm]["isc"].append(float(width + pen))

        gain_pvals, rank_pvals = {}, {}
        raw_nodes = {}
        for mi, m in enumerate(MODALITIES):
            d = per_mod[m]
            g_isc = np.asarray(d["global"]["isc"], dtype=float)
            p_isc = np.asarray(d["personal"]["isc"], dtype=float)
            r_isc = np.asarray(d["raw"]["isc"], dtype=float)
            s_isc = np.asarray(d["shuffled"]["isc"], dtype=float)
            mae = np.asarray(d["mae"], dtype=float)
            scl = np.asarray(d["scale"], dtype=float)
            gp = _boot_mean_and_p(g_isc - p_isc, ri.SEED + 100 * k + mi)
            sp = _boot_mean_and_p(s_isc - p_isc, ri.SEED + 200 * k + mi)
            rp = _boot_mean_and_p(r_isc - p_isc, ri.SEED + 300 * k + mi)
            rk = _boot_spearman_and_p(scl, mae, ri.SEED + 400 * k + mi)
            gain_pvals[m] = gp["p_two_sided"]
            rank_pvals[m] = rk["p_two_sided"]
            fin_mae = mae[np.isfinite(mae)]
            het = (float((np.quantile(fin_mae, 0.75) - np.quantile(fin_mae, 0.25)) / np.median(fin_mae))
                   if fin_mae.size >= MIN_E7_SESSIONS and np.median(fin_mae) > 1e-12 else None)
            both_gp = np.isfinite(g_isc) & np.isfinite(p_isc)
            g_mean = float(np.mean(g_isc[both_gp])) if both_gp.any() else None
            pct = (float(100.0 * gp["mean"] / g_mean) if (gp["mean"] is not None and g_mean and g_mean > 0) else None)
            raw_nodes[m] = {
                "sessions": int(len(mae)),
                "usable_support_rate": float(np.mean(d["has_support"])) if d["has_support"] else None,
                "error_heteroscedasticity_iqr_over_median": het,
                "arms_90": {
                    arm: {
                        "coverage": float(np.nanmean(d[arm]["cov"])) if np.isfinite(d[arm]["cov"]).any() else None,
                        "width": float(np.nanmean(d[arm]["width"])) if np.isfinite(d[arm]["width"]).any() else None,
                        "undercoverage_penalty": float(np.nanmean(d[arm]["penalty"])) if np.isfinite(d[arm]["penalty"]).any() else None,
                        "interval_score": float(np.nanmean(d[arm]["isc"])) if np.isfinite(d[arm]["isc"]).any() else None,
                    }
                    for arm in ("personal", "global", "raw", "shuffled")
                },
                "global_minus_personal_isc90": gp | {"percent_of_global": pct},
                "shuffled_minus_personal_isc90": sp,
                "raw_minus_personal_isc90": rp,
                "scale_vs_error_ranking": rk,
            }
        holm_gain = _holm_bonferroni(gain_pvals)
        holm_rank = _holm_bonferroni(rank_pvals)
        for m in MODALITIES:
            gp = raw_nodes[m]["global_minus_personal_isc90"]
            gp["p_holm"] = holm_gain[m]
            gp["reading"] = _classify(gp["mean"], gp["id_ci95"], holm_gain[m])
            rk = raw_nodes[m]["scale_vs_error_ranking"]
            rk["p_holm"] = holm_rank[m]
            rk["reading"] = _classify(rk["spearman"], rk["id_ci95"], holm_rank[m])
        out[str(k)] = raw_nodes
    return {"status": "computed", "budgets": out}


def stage_e6a_e7_day1(frame: pd.DataFrame, path: str) -> None:
    """E6a (Day-1 held-ID) plus E7 on Day-1 (shared Day-1 outer-fold records)."""
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        d1 = frame[frame.day.eq(1)].copy()
        recs, calib = day_held(d1, target_day=1, fit_all_days=False)
        if recs:
            e6a = {
                "status": "computed",
                "ids": len({r["pid"] for r in recs}),
                "usable_support": study.usable_support(recs),
                "one_slot_contrast": study.one_slot_contrast(recs, calib),
                "budgets": study.budget_nodes(recs, calib, d1),
                "conformal_cap_hits": {str(k): sum(int(calib[f][k]["caps"]) for f in calib) for k in rel.BUDGETS},
            }
            e7_d1 = modality_mechanism(recs, calib)
        else:
            e6a = {"status": "insufficient_data", "ids": 0}
            e7_d1 = {"status": "insufficient_data"}
        out = {"E6a_day1_held_id": e6a, "E7_day1": e7_d1}
    Path(path).write_text(json.dumps(ri._finite(out), allow_nan=False), encoding="utf-8")


def stage_e6b_day1_loco(frame: pd.DataFrame, path: str) -> None:
    """E6b (Day-1 4-cohort Leave-One-Cohort-Out strictly within Day-1)."""
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        d1 = frame[frame.day.eq(1)].copy()
        cohorts = sorted(d1.cohort.astype(str).unique())
        out = {c: day_loco(d1, target_day=1, cohort=c) for c in cohorts}
    Path(path).write_text(json.dumps(ri._finite(out), allow_nan=False), encoding="utf-8")


def stage_e6c_day1_held_theme(frame: pd.DataFrame, path: str) -> None:
    """E6c (Day-1 held-theme double-unseen descriptive check at budget 5)."""
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        d1 = frame[frame.day.eq(1)].copy()
        out = day_held_theme(d1, target_day=1)
    Path(path).write_text(json.dumps(ri._finite(out), allow_nan=False), encoding="utf-8")


def stage_e7_day2(frame: pd.DataFrame, path: str) -> None:
    """E7 on clean Day-2 sessions (strictly reusing the established Day-2 outer-fold held records)."""
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        recs, calib = day_held(frame, target_day=2, fit_all_days=True)
        out = {"E7_day2": modality_mechanism(recs, calib) if recs else {"status": "insufficient_data"},
               "day2_ids": len({r["pid"] for r in recs})}
    Path(path).write_text(json.dumps(ri._finite(out), allow_nan=False), encoding="utf-8")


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
        "study": "PhysioTrust Full-Dataset Campaign E6-E7 (Day-1 Coverage, 4-Cohort LOCO, Modality Mechanism)",
        "mode": "organizer_mount" if mounted else "synthetic_fixture",
        "protocol_sha256": manifest["files"]["FREEZE_E6_E7.md"],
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
    receipt["coverage_audit"] = coverage_audit(frame)
    receipt["job_status"] = "analysis_started"
    cloud._write(out / REPORT, receipt)
    budget = min(PLAN["analysis_seconds"], deadline - time.monotonic() - PLAN["finalize_seconds"])
    stages = cloud._bounded({
        "E6a_E7_day1": (stage_e6a_e7_day1, frame),
        "E6b_day1_loco": (stage_e6b_day1_loco, frame),
        "E6c_day1_held_theme": (stage_e6c_day1_held_theme, frame),
        "E7_day2": (stage_e7_day2, frame),
    }, budget)
    receipt["stages"] = {name: phase for name, (_, phase) in stages.items()}
    s_a, s_b, s_c, s_2 = (stages[n][0] or {} for n in STAGE_NAMES)
    receipt["E6"] = {
        "E6a_day1_held_id": s_a.get("E6a_day1_held_id"),
        "E6b_day1_loco": s_b or None,
        "E6c_day1_held_theme": s_c or None,
    }
    receipt["E7"] = {"day1": s_a.get("E7_day1"), "day2": s_2.get("E7_day2"), "day2_ids": s_2.get("day2_ids")}
    receipt["elapsed_seconds"] = round(time.monotonic() - started, 3)
    receipt["job_status"] = "completed" if all(p["status"] == "computed" for _, p in stages.values()) else "partial_stages"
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
        raise RuntimeError(f"campaign E6-E7 incomplete: {receipt['job_status']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    a = parser.parse_args()
    r = run(a.data, a.out, mounted=False, workers=a.workers)
    print(r["job_status"], r.get("elapsed_seconds"))
