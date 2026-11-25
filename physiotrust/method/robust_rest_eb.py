# Generated from research/h100/robust_rest_eb.py at 56bb131de33c by physiotrust/tools/vendor_method.py (eye-free fork).
# Do not edit by hand: change the generator and regenerate.
"""M13 / M14: Noise-Guarded Operator-Matched Multimodal Pre-Video Rest (Zero Eye)
+ Unified Out-of-Fold Exact Laplace/Huber/Normal MAP Empirical Bayes on the M11 Nested-Penalty
Median Baseline (`4b9a453`).

Designed as an additive, zero-leakage challenger to M10 (`1.028972`) and M7 (`1.044535`) for the
pre-video H100 task:
- Preserves M0-M12 bit-identically (`train_calibrators` and `median_baseline` untouched).
- Strictly zero-eye: never opens or reads eye-tracking streams.
- Strictly matched Day-2 inner calibration scope (`all_days=False`), identical to M5/M6/M7/M10.
- Fits all resting priors, cross-fitted variance ratios, and EB rules strictly inside outer training folds.
- Enforces an intercept-only null guard in `_fit_1d_robust_prior` so pure-noise resting features
  cannot pass via a constant bias term.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import linalg

from . import calibration as cal

REST_ALPHAS = (0.1, 0.5, 2.0, 10.0, 50.0, 250.0)
REST_DELTAS = (0.5, np.inf)

MATCHED_LEVEL_SPECS: dict[str, str] = {
    "clean_0_1_relative": "rest_clean_0_1_relative",
    "clean_2_2_relative": "rest_clean_2_2_relative",
    "clean_1_3_relative": "rest_clean_1_3_relative",
    "rr_mad": "rest_rr_mad",
    "resp_log_amplitude": "rest_resp_log_amplitude",
}

EDA_REST_SPECS: dict[str, str] = {
    "eda_late_change": "rest_eda_std",
    "eda_rise": "rest_eda_std",
}

FULL_REST_SPECS: dict[str, str] = MATCHED_LEVEL_SPECS | EDA_REST_SPECS
REST_FEATURE_COLS: tuple[str, ...] = tuple(sorted(set(FULL_REST_SPECS.values())))


def laplace_eb_1d(values: np.ndarray, prior: float, lam: float) -> float:
    """Exact O(n log n) global minimizer of sum_t |r_t - theta| + 0.5 * lam * (theta - prior)^2."""
    r = np.asarray(values, dtype=float)
    r = r[np.isfinite(r)]
    n = r.size
    if n == 0 or not np.isfinite(lam):
        return float(prior)
    if lam <= 0.0:
        return float(np.median(r))
    grid = prior + (n - 2.0 * np.arange(n + 1, dtype=float)) / lam
    return float(np.median(np.concatenate([r, grid])))


def huber_eb_1d(values: np.ndarray, prior: float, lam: float, delta: float = 1.0) -> float:
    """Global minimizer of sum_t phi_delta(r_t - theta) + 0.5 * lam * (theta - prior)^2."""
    r = np.asarray(values, dtype=float)
    r = r[np.isfinite(r)]
    n = r.size
    if n == 0 or not np.isfinite(lam):
        return float(prior)
    if not np.isfinite(delta):
        return float(prior + np.sum(r - prior) / (n + lam))
    if delta <= 1e-6:
        return laplace_eb_1d(r, prior, lam)
    theta = laplace_eb_1d(r, prior, lam) if delta <= 1.0 else float(prior + np.sum(r - prior) / (n + lam))
    for _ in range(25):
        diff = np.abs(r - theta)
        w = 1.0 / np.maximum(diff, delta) if delta <= 1.0 else 1.0 / np.maximum(1.0, diff / delta)
        new_theta = float((np.sum(w * r) + lam * prior) / (np.sum(w) + lam))
        if abs(new_theta - theta) < 1e-12:
            return new_theta
        theta = new_theta
    return theta


def _solve_2d_irls(z: np.ndarray, y: np.ndarray, delta: float, alpha: float, iterations: int = 15, tol: float = 1e-8) -> tuple[float, float]:
    """Solve 1D weighted ridge / Huber-IRLS with unpenalized intercept: returns (intercept b0, slope b1)."""
    xd = np.column_stack([z, np.ones(len(z), dtype=float)])
    pen = np.array([alpha, 0.0], dtype=float)
    w = np.ones(len(z), dtype=float)

    def step(w_cur: np.ndarray) -> np.ndarray:
        gram = xd.T @ (xd * w_cur[:, None])
        gram[0, 0] += pen[0]
        gram[1, 1] += pen[1]
        rhs = xd.T @ (w_cur * y)
        try:
            c, low = linalg.cho_factor(gram, overwrite_a=True, check_finite=False)
            return linalg.cho_solve((c, low), rhs, check_finite=False)
        except linalg.LinAlgError:
            gram[0, 0] += 1e-10
            gram[1, 1] += 1e-10
            return np.linalg.solve(gram, rhs)

    beta = step(w)
    if not np.isfinite(delta):
        return float(beta[1]), float(beta[0])
    for _ in range(iterations):
        r = np.abs(y - xd @ beta)
        w_eff = w / np.maximum(r, delta) if delta <= 1.0 else w / np.maximum(1.0, r / delta)
        new_beta = step(w_eff)
        if float(np.max(np.abs(new_beta - beta))) < tol:
            beta = new_beta
            break
        beta = new_beta
    return float(beta[1]), float(beta[0])


def _fit_1d_robust_prior(x: np.ndarray, y: np.ndarray, pids: np.ndarray) -> tuple[float, float, float, float, bool]:
    """Fit 1D robust resting prior with strict ID-grouped CV and intercept-only null rejection.

    A resting predictor is accepted ONLY if out-of-fold CV MAE strictly beats BOTH predicting zero
    AND an intercept-only (out-of-fold median) model, preventing pure-noise predictors from passing
    via a constant residual shift.
    """
    center = float(np.median(x))
    iqr = float(np.quantile(x, 0.75) - np.quantile(x, 0.25))
    spread = iqr if iqr > 1e-8 else 1.0
    z = np.clip((x - center) / spread, -4.0, 4.0)
    if np.std(z) < 1e-12:
        return center, spread, 0.0, 0.0, False

    uniq_pids = sorted(set(pids))
    n_splits = min(len(uniq_pids), 5)
    if n_splits < 2:
        return center, spread, 0.0, 0.0, False
    pid_to_fold = {pid: idx % n_splits for idx, pid in enumerate(uniq_pids)}
    fold_ids = np.array([pid_to_fold[p] for p in pids])

    # Compare against matched intercept-only CV models (zero, L2 mean, L1 median, and each REST_DELTA)
    # and enforce a paired participant-level 1-SE rule so pure-noise resting predictors cannot pass.
    null_errs = [np.abs(y)]
    for delta in (*REST_DELTAS, 1e-3):
        intercept_preds = np.empty(len(y), dtype=float)
        for f in range(n_splits):
            tr_m, va_m = fold_ids != f, fold_ids == f
            if tr_m.sum() < 4:
                intercept_preds[va_m] = 0.0
            elif not np.isfinite(delta):
                intercept_preds[va_m] = float(np.mean(y[tr_m]))
            elif delta <= 1e-2:
                intercept_preds[va_m] = float(np.median(y[tr_m]))
            else:
                b0_null, _ = _solve_2d_irls(np.zeros(int(tr_m.sum()), dtype=float), y[tr_m], delta, 1e12)
                intercept_preds[va_m] = b0_null
        null_errs.append(np.abs(y - intercept_preds))
    null_err = null_errs[int(np.argmin([e.mean() for e in null_errs]))]
    best_mae = float(null_err.mean())
    best_err: np.ndarray | None = None
    best_cfg: tuple[float, float] | None = None

    for delta in REST_DELTAS:
        for alpha in REST_ALPHAS:
            preds = np.empty(len(z), dtype=float)
            for f in range(n_splits):
                tr_m, va_m = fold_ids != f, fold_ids == f
                if tr_m.sum() < 4:
                    preds[va_m] = 0.0
                else:
                    b0, b1 = _solve_2d_irls(z[tr_m], y[tr_m], delta, alpha)
                    preds[va_m] = b0 + b1 * z[va_m]
            err = np.abs(y - preds)
            mae = float(err.mean())
            if mae < best_mae - 1e-9:
                best_mae = mae
                best_err = err
                best_cfg = (delta, alpha)

    if best_cfg is None or best_err is None:
        return center, spread, 0.0, 0.0, False
    diff_by_pid = pd.Series(null_err - best_err).groupby(pids).mean().to_numpy()
    se = float(np.std(diff_by_pid, ddof=1) / np.sqrt(len(diff_by_pid))) if len(diff_by_pid) >= 2 else 0.0
    if float(diff_by_pid.mean()) <= se:
        return center, spread, 0.0, 0.0, False
    b0, b1 = _solve_2d_irls(z, y, best_cfg[0], best_cfg[1])
    return center, spread, b0, b1, True


def rest_value_from(rows: pd.DataFrame, col_name: str) -> float:
    if col_name in rows.columns:
        v = rows[col_name].iloc[0]
        if pd.notna(v) and np.isfinite(float(v)):
            return float(v)
    if col_name == "rest_resp_log_amplitude" and "rest_amplitude" in rows.columns:
        v = rows["rest_amplitude"].iloc[0]
        if pd.notna(v) and np.isfinite(float(v)):
            return float(v)
    return np.nan


def fit_rest_models(records: list[dict], specs: dict[str, str], cfg: dict, *, exclude_fold: int | None = None) -> dict:
    models = {}
    min_prof = int(cfg["minimum_training_profiles"])
    for outcome_name, feat_col in specs.items():
        j = cal.OUTCOMES.index(outcome_name)
        xs, ys, pids = [], [], []
        for rec in records:
            if exclude_fold is not None and rec["fold"] == exclude_fold:
                continue
            xv = rec["rest"].get(feat_col, np.nan)
            yv = rec["target_med"][j]
            if np.isfinite(xv) and np.isfinite(yv):
                xs.append(xv)
                ys.append(yv)
                pids.append(rec["pid"])
        if len(xs) >= min_prof:
            c, sp, b0, b1, used = _fit_1d_robust_prior(np.asarray(xs), np.asarray(ys), np.asarray(pids))
            if used:
                models[j] = (c, sp, b0, b1, feat_col)
    return models


def predict_rest(models: dict, rest_dict: dict[str, float]) -> np.ndarray:
    out = np.zeros(len(cal.OUTCOMES), dtype=float)
    for j, (c, sp, b0, b1, feat_col) in models.items():
        xv = rest_dict.get(feat_col, np.nan)
        if np.isfinite(xv):
            out[j] = b0 + b1 * float(np.clip((xv - c) / sp, -4.0, 4.0))
    return out


def robust_laplace_penalties(profiles: list[np.ndarray]) -> np.ndarray:
    """50%-breakdown MAD/ln(2) within-session Laplace scale over robust between-session median variance."""
    pen = np.full(len(cal.OUTCOMES), np.inf)
    for j in range(len(cal.OUTCOMES)):
        obs = [r[np.isfinite(r[:, j]), j] for r in profiles]
        obs = [r for r in obs if r.size > 0]
        if len(obs) < 4:
            continue
        multi = [r for r in obs if r.size >= 2]
        if not multi:
            continue
        w_devs = []
        for r in multi:
            d = np.sort(np.abs(r - np.median(r)))
            w_devs.append(d[1:] if (r.size % 2 == 1) else d)
        pooled = np.concatenate(w_devs)
        if pooled.size == 0:
            continue
        b_w = float(np.median(pooled) / np.log(2.0))
        if not np.isfinite(b_w) or b_w <= 1e-12:
            continue
        meds = np.array([float(np.median(r)) for r in obs], dtype=float)
        n_arr = np.array([float(r.size) for r in obs], dtype=float)
        mad_between = float(1.4826 * np.median(np.abs(meds - np.median(meds))))
        tau_b_sq = mad_between ** 2 - (b_w ** 2) * float(np.mean(1.0 / n_arr))
        if tau_b_sq > 1e-12:
            pen[j] = float(b_w / tau_b_sq)
    return pen


def _eval_eb_1d(early_j: np.ndarray, prior_j: float, kind: str, lam: float) -> float:
    if kind == "zero" or early_j.size == 0 or not np.isfinite(lam):
        return float(prior_j)
    if kind == "normal":
        v = early_j - prior_j
        fin = np.isfinite(v)
        n = int(fin.sum())
        return float(prior_j) + (float(v[fin].sum()) / (n + lam) if n > 0 else 0.0)
    if kind == "huber":
        return huber_eb_1d(early_j, float(prior_j), lam, 1.0)
    if kind == "laplace":
        return laplace_eb_1d(early_j, float(prior_j), lam)
    raise ValueError(f"Unknown EB rule: {kind}")


def select_eb_rules(inner_records: list[dict], oof_priors: list[np.ndarray], eb_penalty_fn) -> list[tuple[str, float]]:
    """Select per-coordinate MAP EB rule via strictly out-of-fold variance ratios and inner OOF MAE."""
    adj_all = [s["early"] - pr for s, pr in zip(inner_records, oof_priors) if len(s["early"]) > 0]
    full_l2 = eb_penalty_fn(adj_all) if adj_all else np.full(len(cal.OUTCOMES), np.inf)
    full_l1 = robust_laplace_penalties(adj_all) if adj_all else np.full(len(cal.OUTCOMES), np.inf)

    folds_present = sorted({rec["fold"] for rec in inner_records})
    use_oof_pen = len(folds_present) >= 2
    fold_l2: dict[int, np.ndarray] = {}
    fold_l1: dict[int, np.ndarray] = {}
    if use_oof_pen:
        for fi in folds_present:
            adj_ex = [s["early"] - pr for s, pr in zip(inner_records, oof_priors) if s["fold"] != fi and len(s["early"]) > 0]
            fold_l2[fi] = eb_penalty_fn(adj_ex) if adj_ex else np.full(len(cal.OUTCOMES), np.inf)
            fold_l1[fi] = robust_laplace_penalties(adj_ex) if adj_ex else np.full(len(cal.OUTCOMES), np.inf)

    rules: list[tuple[str, float]] = []
    for j in range(len(cal.OUTCOMES)):
        specs: list[tuple[str, float, float]] = [("zero", 0.0, float("inf"))]
        if np.isfinite(full_l2[j]):
            specs.append(("normal", 1.0, float(full_l2[j])))
            specs.append(("huber", 1.0, float(full_l2[j])))
        if np.isfinite(full_l1[j]):
            specs.append(("laplace", 1.0, float(full_l1[j])))
            specs.append(("laplace", 2.0, float(2.0 * full_l1[j])))

        best_rule = ("zero", float("inf"))
        best_loss = np.inf
        for kind, mult, final_lam in specs:
            losses = []
            for s, pr in zip(inner_records, oof_priors):
                q_vals = s["query_clip_vals"][:, j]
                good_q = np.isfinite(q_vals)
                if not good_q.any():
                    continue
                if kind == "zero" or len(s["early"]) == 0:
                    theta = float(pr[j])
                else:
                    if use_oof_pen:
                        base_lam = fold_l2[s["fold"]][j] if kind in ("normal", "huber") else fold_l1[s["fold"]][j]
                        lam_use = float(mult * base_lam) if np.isfinite(base_lam) else float("inf")
                    else:
                        lam_use = final_lam
                    theta = _eval_eb_1d(s["early"][:, j], float(pr[j]), kind, lam_use)
                losses.append(float(np.mean(np.abs(q_vals[good_q] - theta))))
            if losses:
                avg = float(np.mean(losses))
                if avg < best_loss - 1e-12:
                    best_loss = avg
                    best_rule = (kind, final_lam)
        rules.append(best_rule)
    return rules


def apply_eb(support: pd.DataFrame, residual: pd.DataFrame, k: int, prior: np.ndarray, rules: list[tuple[str, float]]) -> np.ndarray:
    vals = residual.loc[support.index[support.order.le(k)]].to_numpy(dtype=float)
    out = prior.copy()
    if vals.shape[0] == 0:
        return out
    for j, (kind, lam) in enumerate(rules):
        out[j] = _eval_eb_1d(vals[:, j], float(prior[j]), kind, lam)
    return out


def train_m13_calibrators(
    outer: pd.DataFrame,
    pool_mask: pd.Series,
    cfg: dict,
    task: str,
    available: bool,
    scale: np.ndarray,
    baseline_fn,
    *,
    folds_fn,
    predictions_fn,
    sessions_fn,
    eb_penalty_fn,
) -> tuple[dict, list[tuple[str, float]], dict, list[tuple[str, float]]]:
    """Fit cross-fitted M13 (exact same-operator level OMR + unified EB) and M14 (+ exploratory
    cross-operator rest_eda_std) on outer training IDs using the exact same Day-2 calibration
    session scope (`all_days=False`) as `session_models.train_calibrators`."""
    inner = folds_fn(outer, cfg["inner_folds"], "session-inner", cfg["seed"])
    records = []

    for f in sorted(inner.unique()):
        source = outer[(inner != f) & pool_mask.loc[outer.index]]
        test = outer[inner == f]
        if not len(test) or len(source.dropna(subset=cal.OUTCOMES) if not available else source) < 30:
            continue
        if source.participant_id.nunique() < 2:
            continue
        residual, subscale, _ = predictions_fn(source, test, cfg, task, available, baseline_fn)
        if not available:
            residual.loc[test[cal.OUTCOMES].isna().any(axis=1)] = np.nan
        ratio = subscale / scale
        for support, q in sessions_fn(test, pool_mask, pool_mask, available, all_days=False):
            r_q = residual.loc[q.index] * ratio
            by_clip = r_q.groupby(q.video).mean()
            target_med = np.full(len(cal.OUTCOMES), np.nan)
            for j in range(len(cal.OUTCOMES)):
                col_vals = by_clip.iloc[:, j].dropna().to_numpy()
                if len(col_vals) >= int(cfg["minimum_training_clips"]):
                    target_med[j] = float(np.median(col_vals))
            e_arr = residual.loc[support.index[support.order.le(cfg["primary_budget"])]].to_numpy(dtype=float) * ratio
            rdict = {rc: rest_value_from(q, rc) for rc in REST_FEATURE_COLS}
            records.append(
                {
                    "fold": int(f),
                    "pid": str(q.participant_id.iloc[0]),
                    "rest": rdict,
                    "target_med": target_med,
                    "early": e_arr,
                    "query_clip_vals": by_clip.to_numpy(dtype=float),
                }
            )

    folds_present = sorted({rec["fold"] for rec in records})

    def fit_one_spec(specs: dict[str, str]):
        full_m = fit_rest_models(records, specs, cfg, exclude_fold=None)
        fold_m = {fi: fit_rest_models(records, specs, cfg, exclude_fold=fi) for fi in folds_present}
        oof_pr = [predict_rest(fold_m[rec["fold"]], rec["rest"]) for rec in records]
        rules = select_eb_rules(records, oof_pr, eb_penalty_fn)
        return full_m, rules

    rest_m13, rules_m13 = fit_one_spec(MATCHED_LEVEL_SPECS)
    rest_m14, rules_m14 = fit_one_spec(FULL_REST_SPECS)
    return rest_m13, rules_m13, rest_m14, rules_m14
