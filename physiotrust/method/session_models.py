# Generated from research/h100/session_models.py at 56bb131de33c by physiotrust/tools/vendor_method.py (eye-free fork).
# Do not edit by hand: change the generator and regenerate.
"""Out-of-fold rest and chronological support predictions. Individual rows stay in memory."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from . import calibration as cal
from .ratings import fraction, grid_digest
from functools import partial

from .median_baseline import common_median, select_alphas
from . import cross_day_rest, robust_rest_eb

# M7-M14 exist only for the pre-video gating cells; conditional and non-gating cells use the first eight.
# M15-M17: cross-visit rest mechanism arms (CROSS_DAY_REST_FREEZE.md); M13 rest models and EB rules, other rest input.
ARMS = ("M0", "full", "M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9", "M10", "M11", "M12", "M13", "M14",
        "M15", "M16", "M17", "M18")
# M18 (EYE_FREE_SELECTION_FREEZE.md): M13 with non-eye penalties chosen on rows complete on the non-eye coordinates.
NON_EYE_OUTCOMES = list(cal.OUTCOMES)  # eye-free fork: every target is non-eye
RESP = cal.OUTCOMES.index("resp_log_amplitude")
CHANGE = np.array([c in sum(cal.CHANGES.values(), []) for c in cal.OUTCOMES])
LEVEL = np.array([c in sum(cal.LEVELS.values(), []) for c in cal.OUTCOMES])
COLS = ["participant_id", "day", "start_s", "video", "theme", "cohort"]


def protocol():
    return json.loads(Path(__file__).with_name("session_protocol.json").read_text())


def folds(rows, count, namespace, seed):
    ids = sorted(rows.participant_id.unique(), key=lambda x: (fraction(x, seed, namespace), x))
    return rows.participant_id.map({pid: i % count for i, pid in enumerate(ids)})


def permitted(frame, design, cfg):
    if design in {"held_id","all_days_held_id"}:
        return pd.Series(True, index=frame.index), pd.Series(True, index=frame.index)
    field = "video" if design == "held_clip" else "theme"
    valid = frame.video.ne("")
    if field == "theme":
        valid &= frame.theme.ne("") & frame.groupby("video").theme.transform("nunique").eq(1)
    held = frame[field].map({v: fraction(v, cfg["seed"], "stimulus/" + field) < 1/3 for v in frame[field].unique()})
    return valid & ~held, valid & held


def scale_for(train):
    values = train[cal.OUTCOMES]
    robust = ((values.quantile(.75) - values.quantile(.25)) / 1.349).to_numpy()
    sd = values.std(ddof=0).to_numpy()
    return np.where(robust > 1e-10, robust, np.where(sd > 1e-10, sd, 1.))


def predictions(train, held, cfg, task, available, baseline=None):
    if not available:
        train = train.dropna(subset=cal.OUTCOMES)
    if len(train) < 30 or train.participant_id.nunique() < 2:
        raise ValueError("insufficient_training")
    if set(train.participant_id) & set(held.participant_id):
        raise ValueError("ID leakage")
    y, fit_scale, _ = (baseline or cal.common)(train, held, cfg, task, available)
    scale = scale_for(train)
    return pd.DataFrame((held[cal.OUTCOMES].to_numpy() - y * fit_scale) / scale,
                        columns=cal.OUTCOMES, index=held.index), scale, train


def sessions(frame, train_stim, query_stim, available, audit=None, all_days=False):
    eligible = frame if all_days else frame.loc[frame.day.eq(2)]
    for _, session in eligible.groupby(["participant_id","day"]):
        s = session.sort_values("order")
        if (s.order.duplicated().any() or s.cohort.nunique() != 1 or not np.isfinite(s[["start_s","end_s"]]).all().all()
                or (s.end_s <= s.start_s).any() or (s.start_s.to_numpy()[1:] < s.end_s.to_numpy()[:-1]).any()):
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


def support_shift(s, residual, k, weight, prior):
    vals = residual.loc[s.index[s.order.le(k)]].to_numpy() - prior
    return np.nansum(vals, axis=0) / (np.isfinite(vals).sum(axis=0) + 5.) * weight


def eb_penalty(profiles):
    """Training-only within/between variance ratio per coordinate (inf when not identifiable)."""
    penalty = np.full(len(cal.OUTCOMES), np.inf)
    for j in range(len(cal.OUTCOMES)):
        obs = [r[np.isfinite(r[:, j]), j] for r in profiles]
        obs = [r for r in obs if r.size]
        n = np.array([r.size for r in obs])
        dof = n.sum() - n.size
        if n.size < 3 or dof <= 0:
            continue
        within = sum(((r - r.mean()) ** 2).sum() for r in obs) / dof
        between = np.var([r.mean() for r in obs], ddof=1) - within * (1 / n).mean()
        if between > 1e-12:
            penalty[j] = within / between
    return penalty


def eb_shift(s, residual, k, prior, penalty):
    """Level-only empirical-Bayes posterior offset around a prior mean; zero support returns the prior offset 0."""
    vals = residual.loc[s.index[s.order.le(k)]].to_numpy() - prior
    n = np.isfinite(vals).sum(axis=0)
    return np.divide(np.nansum(vals, axis=0), n + penalty, out=np.zeros(len(penalty)), where=(n > 0) & np.isfinite(penalty))


def rest_offset(model, amplitude):
    rest = np.zeros(len(cal.OUTCOMES))
    if model is not None and np.isfinite(amplitude):
        center, spread, bias, slope = model
        rest[RESP] = bias + slope * np.clip((amplitude - center) / spread, -4, 4)
    return rest


def train_calibrators(outer, pool_mask, cfg, task, available, scale, weights, baseline=None):
    inner = folds(outer, cfg["inner_folds"], "session-inner", cfg["seed"])
    profiles, tune, early = [], [], []
    for f in sorted(inner.unique()):
        source = outer[(inner != f) & pool_mask.loc[outer.index]]
        test = outer[inner == f]
        if not len(test) or len(source.dropna(subset=cal.OUTCOMES) if not available else source) < 30:
            continue
        if source.participant_id.nunique() < 2:
            continue
        residual, subscale, _ = predictions(source, test, cfg, task, available, baseline)
        if not available:
            residual.loc[test[cal.OUTCOMES].isna().any(axis=1)] = np.nan
        for support, q in sessions(test, pool_mask, pool_mask, available):
            r = residual.loc[q.index]
            amp = r.iloc[:, RESP].groupby(q.video).mean().dropna()
            rest = q.rest_amplitude.iloc[0]
            if len(amp) >= cfg["minimum_training_clips"] and np.isfinite(rest):
                profiles.append((rest, amp.mean() * subscale[RESP] / scale[RESP]))
            e = residual.loc[support.index[support.order.le(cfg["primary_budget"])]].to_numpy() * subscale / scale
            if len(e):
                early.append((e, q.rest_amplitude.iloc[0]))
            shift = support_shift(support, residual, cfg["primary_budget"], weights, np.zeros(len(weights)))
            vals = []
            for strength in cfg["change_strengths"]:
                e = (r - shift * strength).abs()
                loss = pd.concat([e[c].mean(axis=1) for c in cal.CHANGES.values()], axis=1).mean(axis=1)
                vals.append(loss.groupby(q.video).mean().mean())
            if np.isfinite(vals).all():
                tune.append(vals)
    factor = cfg["change_strengths"][np.argmin(np.mean(tune, axis=0))] if tune else 1.
    model = None
    if len(profiles) >= cfg["minimum_training_profiles"]:
        x, y = np.asarray(profiles).T
        center = np.median(x)
        spread = np.subtract(*np.quantile(x, [.75, .25]))
        spread = spread if spread > 1e-8 else 1.
        fit = Ridge(alpha=cfg["rest_ridge"]).fit(np.clip((x-center)/spread, -4, 4)[:, None], y)
        model = center, spread, float(fit.intercept_), float(fit.coef_[0])
    penalties = (eb_penalty([e for e, _ in early]), eb_penalty([e - rest_offset(model, a) for e, a in early]))
    return model, factor, len(profiles), len(tune), penalties


def evaluate_folds(frame, cfg, design, task, available):
    train_stim, query_stim = permitted(frame, design, cfg)
    outer = folds(frame, cfg["outer_folds"], "session-outer", cfg["seed"])
    weights = np.repeat([cfg["modality_weights"][m] for m in cal.TARGETS], [len(v) for v in cal.TARGETS.values()])
    batches = {k: [] for k in cfg["support_budgets"]}
    fits, union = [], set()
    for f in sorted(outer.unique()):
        train = frame[(outer != f) & train_stim]
        test = frame[outer == f]
        actual = train if available else train.dropna(subset=cal.OUTCOMES)
        if len(actual) < 30 or actual.participant_id.nunique() < 2:
            fits.append({"fold": int(f), "status": "insufficient_training"})
            continue
        residual, scale, actual = predictions(train, test, cfg, task, available)
        if not available:
            residual.loc[test[cal.OUTCOMES].isna().any(axis=1)] = np.nan
        model, factor, n, ntune, (pen_eb, pen_rest) = train_calibrators(frame[outer != f], train_stim, cfg, task, available, scale, weights)
        # Median arms only in the gating cells (pre-video; strict designs and held-ID available) to bound runtime.
        median = task == "pre_video" and (not available or design == "held_id")
        if median:
            residual_m, scale_m, _ = predictions(train, test, cfg, task, available, common_median)
            if not available:
                residual_m.loc[test[cal.OUTCOMES].isna().any(axis=1)] = np.nan
            if not (np.array_equal(scale_m, scale) and np.array_equal(residual_m.isna().to_numpy(), residual.isna().to_numpy())):
                raise ValueError("median_baseline_scale_or_mask_mismatch")
            model_m, _, n_m, _, (pen_eb_m, pen_rest_m) = train_calibrators(frame[outer != f], train_stim, cfg, task, available,
                                                                          scale, weights, common_median)
            # M10-M12: per-coordinate penalty chosen once per outer fold on that fold's training rows only.
            alpha_s, alpha_folds = select_alphas(train, cfg)
            cv_baseline = partial(common_median, alphas=alpha_s)
            residual_s, scale_s, _ = predictions(train, test, cfg, task, available, cv_baseline)
            if not available:
                residual_s.loc[test[cal.OUTCOMES].isna().any(axis=1)] = np.nan
            if not (np.array_equal(scale_s, scale) and np.array_equal(residual_s.isna().to_numpy(), residual.isna().to_numpy())):
                raise ValueError("cv_baseline_scale_or_mask_mismatch")
            model_s, _, n_s, _, (_, pen_rest_s) = train_calibrators(frame[outer != f], train_stim, cfg, task, available,
                                                                   scale, weights, cv_baseline)
            rest_m13, rules_m13, rest_m14, rules_m14 = robust_rest_eb.train_m13_calibrators(
                frame[outer != f], train_stim, cfg, task, available, scale, cv_baseline,
                folds_fn=folds, predictions_fn=predictions, sessions_fn=sessions, eb_penalty_fn=eb_penalty,
            )
            alpha_ne, _ = select_alphas(train, cfg, outcomes=NON_EYE_OUTCOMES)
            alpha_18 = np.where(np.isnan(alpha_ne), alpha_s, alpha_ne)
            m18_same = bool(np.array_equal(alpha_18, alpha_s))
            if m18_same:  # identical penalties -> identical fits on every coordinate (exact invariant)
                residual_18, rest_m18, rules_m18 = residual_s, rest_m13, rules_m13
            else:
                baseline_18 = partial(common_median, alphas=alpha_18)
                residual_18, scale_18, _ = predictions(train, test, cfg, task, available, baseline_18)
                if not available:
                    residual_18.loc[test[cal.OUTCOMES].isna().any(axis=1)] = np.nan
                if not (np.array_equal(scale_18, scale) and np.array_equal(residual_18.isna().to_numpy(), residual.isna().to_numpy())):
                    raise ValueError("m18_baseline_scale_or_mask_mismatch")
                rest_m18, rules_m18, _, _ = robust_rest_eb.train_m13_calibrators(
                    frame[outer != f], train_stim, cfg, task, available, scale, baseline_18,
                    folds_fn=folds, predictions_fn=predictions, sessions_fn=sessions, eb_penalty_fn=eb_penalty,
                )
        trained = set(actual.participant_id)
        union |= trained
        seen = set(actual.video)
        fit_queries = []
        audit = {"invalid_chronology_or_cohort_sessions":0, "no_late_matched_queries_sessions":0}
        rest_tab = cross_day_rest.session_rest_table(test) if median else {}
        donors = cross_day_rest.donor_map(rest_tab, cfg["seed"]) if median else {}
        cross_sessions = donor_sessions = 0
        for support, q in sessions(test, train_stim, query_stim, available, audit, design == "all_days_held_id"):
            q = q[residual.loc[q.index].notna().any(axis=1)]
            if q.empty:
                continue
            if design in {"held_clip","held_theme"} and set(q.video) & (seen | set(support.video)):
                raise ValueError("stimulus leakage")
            if design == "held_theme" and set(q.theme) & (set(actual.theme) | set(support.theme)):
                raise ValueError("theme leakage")
            fit_queries.append(q)
            base = residual.loc[q.index].to_numpy()
            rest = np.zeros(len(weights))
            usable = model is not None and np.isfinite(q.rest_amplitude.iloc[0])
            if usable:
                center, spread, bias, slope = model
                rest[RESP] = bias + slope * np.clip((q.rest_amplitude.iloc[0]-center)/spread, -4, 4)
            key = (str(q.participant_id.iloc[0]), float(q.day.iloc[0]))
            prev_rest = cross_day_rest.previous_visit(rest_tab, *key) if median else None
            donor_rest = rest_tab.get(donors.get(key)) if median else None
            prior_day = bool(median and cross_day_rest.complete(rest_tab.get(key)) and cross_day_rest.complete(prev_rest))
            cross_sessions += prior_day
            donor_sessions += donor_rest is not None
            for k in cfg["support_budgets"]:
                full = support_shift(support, residual, k, np.ones_like(weights), 0.)
                adaptive = full * weights
                remaining = support_shift(support, residual, k, weights, rest)
                m6 = np.where(LEVEL, eb_shift(support, residual, k, 0., pen_eb), adaptive)
                m5 = rest + np.where(LEVEL, eb_shift(support, residual, k, rest, pen_rest), remaining)
                if not (np.array_equal(m5[CHANGE], adaptive[CHANGE]) and np.array_equal(m6[CHANGE], adaptive[CHANGE])):
                    raise ValueError("change_coordinates_must_equal_adaptive")
                shifts = [0., full, adaptive, rest, rest+remaining, rest+remaining*np.where(CHANGE, factor, 1.), m5, m6]
                errors = [np.abs(base - delta) for delta in shifts]
                if median:
                    base_m = residual_m.loc[q.index].to_numpy()
                    rest_m = rest_offset(model_m, q.rest_amplitude.iloc[0])
                    adaptive_m = support_shift(support, residual_m, k, weights, 0.)
                    remaining_m = support_shift(support, residual_m, k, weights, rest_m)
                    m7 = rest_m + np.where(LEVEL, eb_shift(support, residual_m, k, rest_m, pen_rest_m), remaining_m)
                    if not np.array_equal(m7[CHANGE], adaptive_m[CHANGE]):
                        raise ValueError("change_coordinates_must_equal_adaptive")
                    errors += [np.abs(base_m - delta) for delta in (m7, adaptive_m, 0.)]
                    base_s = residual_s.loc[q.index].to_numpy()
                    rest_s = rest_offset(model_s, q.rest_amplitude.iloc[0])
                    adaptive_s = support_shift(support, residual_s, k, weights, 0.)
                    remaining_s = support_shift(support, residual_s, k, weights, rest_s)
                    m10 = rest_s + np.where(LEVEL, eb_shift(support, residual_s, k, rest_s, pen_rest_s), remaining_s)
                    if not np.array_equal(m10[CHANGE], adaptive_s[CHANGE]):
                        raise ValueError("change_coordinates_must_equal_adaptive")
                    errors += [np.abs(base_s - delta) for delta in (m10, 0., adaptive_s)]
                    rdict_q = {rc: robust_rest_eb.rest_value_from(q, rc) for rc in robust_rest_eb.REST_FEATURE_COLS}
                    m13 = robust_rest_eb.apply_eb(support, residual_s, k, robust_rest_eb.predict_rest(rest_m13, rdict_q), rules_m13)
                    m14 = robust_rest_eb.apply_eb(support, residual_s, k, robust_rest_eb.predict_rest(rest_m14, rdict_q), rules_m14)
                    errors += [np.abs(base_s - m13), np.abs(base_s - m14)]
                    no_rest = np.zeros(len(cal.OUTCOMES))
                    p15 = robust_rest_eb.predict_rest(rest_m13, prev_rest) if prev_rest is not None else no_rest
                    p16 = robust_rest_eb.predict_rest(rest_m13, donor_rest) if donor_rest is not None else no_rest
                    errors += [np.abs(base_s - robust_rest_eb.apply_eb(support, residual_s, k, p, rules_m13))
                               for p in (p15, p16, no_rest)]
                    m18 = robust_rest_eb.apply_eb(support, residual_18, k, robust_rest_eb.predict_rest(rest_m18, rdict_q), rules_m18)
                    errors += [np.abs(residual_18.loc[q.index].to_numpy() - m18)]
                errors = np.stack(errors, axis=1)
                if np.isinf(errors).any() or not np.array_equal(np.isfinite(errors), np.broadcast_to(np.isfinite(base)[:,None,:], errors.shape)):
                    raise ValueError("nonfinite_model_or_mask_mismatch")
                meta = q[COLS].assign(rest_used=bool(usable), rest_present=np.isfinite(q.rest_amplitude),
                                      seen=q.video.isin(seen), complete=np.isfinite(base).all(axis=1),
                                      prior_day_rest=prior_day)
                batches[k].append((meta, errors))
        fq = pd.concat(fit_queries) if fit_queries else test.iloc[0:0]
        fits.append({"fold": int(f), "status": "scored" if len(fq) else "empty_grid",
                     "training_ids": len(trained), "training_rows": len(actual), "train_key_sha256": grid_digest(actual),
                     "evaluation_ids": fq.participant_id.nunique(), "queries": len(fq), "query_key_sha256": grid_digest(fq),
                     "rest_training_profiles": n, "rest_fit": model is not None, "tuning_ids": ntune,
                     "change_multiplier": float(factor), "session_exclusions": audit,
                     "eb_identified_levels": int(np.isfinite(pen_eb[LEVEL]).sum()),
                     "eb_rest_identified_levels": int(np.isfinite(pen_rest[LEVEL]).sum()),
                     "median_arms": median, "median_rest_fit": bool(median and model_m is not None),
                     "median_rest_training_profiles": n_m if median else 0,
                     "median_eb_rest_identified_levels": int(np.isfinite(pen_rest_m[LEVEL]).sum()) if median else 0,
                     "cv_alphas": alpha_s.tolist() if median else None,
                     "cv_selection_folds_used": alpha_folds if median else 0,
                     "cv_rest_fit": bool(median and model_s is not None),
                     "cv_eb_rest_identified_levels": int(np.isfinite(pen_rest_s[LEVEL]).sum()) if median else 0,
                     "m13_arms": median,
                     "m13_rest_fitted_coords": len(rest_m13) if median else 0,
                     "m14_rest_fitted_coords": len(rest_m14) if median else 0,
                     "m13_active_eb_coords": sum(r[0] != "zero" for r in rules_m13) if median else 0,
                     "m15_prior_visit_sessions": int(cross_sessions), "m16_donor_sessions": int(donor_sessions),
                     "m18_penalties_changed": bool(median and not m18_same)})
    return batches, fits, len(union)
