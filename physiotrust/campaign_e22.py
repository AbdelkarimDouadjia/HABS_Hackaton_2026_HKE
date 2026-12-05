"""Campaign E22: Tail-Equalized Lagrangian & Policy-Calibrated Adaptive Session-Fraction Assurance.

FREEZE_E22.md. Preserves E19 Day-2 baseline (K=5, M18 predictions, query-key parity, participant-deduplicated
session_fraction_quantile) while evaluating:
  - E19_INCUMBENT
  - C1_LAGRANGIAN_TAIL_BOX (FIT-only 2-fold OOF convex water-filling Lagrangian tail weights w_j^*)
  - C2_ADAPTIVE_TAIL_ASSURED (FIT-only w_j^* + FIT-only causal stopping tau_stop in {3..10} + global CAL q)
  - NC_INVERTED_TAIL_WEIGHTS (1 / w_j^*)
  - NC_CAUSAL_PERTURBATION (strict prefix invariance k > k_stop -> max |diff| == 0.0)
  - NC_SMALL_M8_ABSTENTION (m_eff = 8 CAL slice -> exact +inf abstention)

Outputs aggregates only; `_write` refuses participant-code patterns. CPU only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
import warnings
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import campaign_e13 as C13
from . import campaign_e16 as C16
from . import campaign_e19 as C19
from . import campaign_e6_e7 as C67
from . import cloud
from . import engine as E
from . import receipt_contract as RC
from . import reliability as rel
from . import study
from .method import session_models as sm
from .raw import cohort_filter as C
from .raw import extract as X
from .raw import full_data as F

HERE = Path(__file__).resolve().parent
REPORT = "physiotrust_e22_study.json"
COVERAGE = "PHYSIOTRUST_E22_COVERAGE.json"
EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()
PLAN = {"wall_seconds": 3300, "extraction_seconds": 1500, "analysis_seconds": 1500, "finalize_seconds": 90}
WORKERS = 8

K = C16.K
DAY = C16.DAY
J = C16.J
MOD_IDX = C16.MOD_IDX
MODALITIES = C13.MODALITIES
BOOT = 1000
SEED = 20261205
SESSION_FRACTION_EPS = C19.SESSION_FRACTION_EPS
SESSION_FRACTION_DELTA = C19.SESSION_FRACTION_DELTA

ALPHA_LO = 0.004
ALPHA_HI = 0.060
ALPHA_UNIFORM = 0.020
EB_PSEUDOCOUNT = 50.0
MIN_RESIDUALS_PER_COORD = 20
TAIL_WEIGHT_MIN = 0.05
TAIL_WEIGHT_MAX = 20.0

LATE_HORIZON_START = 10
MIN_K_STOP = 3
MAX_K_STOP = 10

CANDIDATE_ARMS = ("C1_LAGRANGIAN_TAIL_BOX", "C2_ADAPTIVE_TAIL_ASSURED")
ALL_ARMS = ("E19_INCUMBENT", "C1_LAGRANGIAN_TAIL_BOX", "C2_ADAPTIVE_TAIL_ASSURED", "NC_INVERTED_TAIL_WEIGHTS")


def code_manifest() -> dict[str, Any]:
    """Platform-independent (POSIX-sorted) LF SHA-256 manifest for E22."""
    files = [
        *HERE.glob("*.py"),
        *HERE.glob("method/*"),
        *HERE.glob("raw/*"),
        HERE / "FREEZE_E22.md",
        HERE / "capabilities.json",
    ]
    digest = {
        p.relative_to(HERE).as_posix(): hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        for p in files
        if p.is_file() and p.suffix in {".py", ".json", ".md"}
    }
    whole = hashlib.sha256("".join(f"{k}\t{digest[k]}\n" for k in sorted(digest)).encode()).hexdigest()
    return {"files": digest, "sha256": whole}


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return v if math.isfinite(v) else None
    return obj


# ================================================================= Convex Water-Filling Lagrangian
def _greatest_convex_minorant(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Lower convex hull (Greatest Convex Minorant) on sorted x via Andrew's monotone chain."""
    pts = [(float(xi), float(yi)) for xi, yi in zip(x, y)]
    hull: list[tuple[float, float]] = []
    for p in pts:
        while len(hull) >= 2:
            x1, y1 = hull[-2]
            x2, y2 = hull[-1]
            x3, y3 = p
            if (x2 - x1) * (y3 - y1) - (y2 - y1) * (x3 - x1) <= 1e-15:
                hull.pop()
            else:
                break
        hull.append(p)
    hx = np.array([p[0] for p in hull], dtype=float)
    hy = np.array([p[1] for p in hull], dtype=float)
    return np.interp(x, hx, hy)


def _solve_piecewise_quadratic_min(
    grid: np.ndarray,
    env: np.ndarray,
    gamma: float,
    alpha_0: float,
    lam: float,
) -> float:
    """Exact continuous minimizer of convex piecewise-linear env(a) + 0.5*gamma*(a-a0)^2 + lam*a on [grid[0], grid[-1]]."""
    dx = np.diff(grid)
    slopes = np.diff(env) / dx
    # Candidate minimizer inside each segment [grid[k], grid[k+1]]
    a_star_seg = np.clip(alpha_0 - (slopes + lam) / gamma, grid[:-1], grid[1:])
    val_seg = env[:-1] + slopes * (a_star_seg - grid[:-1]) + 0.5 * gamma * (a_star_seg - alpha_0) ** 2 + lam * a_star_seg
    best_idx = int(np.argmin(val_seg))
    return float(a_star_seg[best_idx])


def solve_lagrangian_tail_weights(
    r_mat: np.ndarray,
    bar_sigma: np.ndarray,
    c: np.ndarray | None = None,
    *,
    alpha_lo: float = ALPHA_LO,
    alpha_hi: float = ALPHA_HI,
    alpha_uniform: float = ALPHA_UNIFORM,
    eb_pseudocount: float = EB_PSEUDOCOUNT,
    min_samples: int = MIN_RESIDUALS_PER_COORD,
) -> dict[str, Any]:
    """Solve convex water-filling Lagrangian over FIT-only standardized residuals |e| / sigma.

    Minimizes sum_j (GCM(bar_sigma_j * Q_j(1 - alpha_j)) + 0.5 * gamma_j * (alpha_j - 0.02)^2)
    subject to sum_j alpha_j = B = 0.02 * J, alpha_j in [0.004, 0.060], with empirical-Bayes
    shrinkage toward uniform 1.0 and safe fallbacks for degenerate or zero-residual coordinates.
    """
    r_arr = np.asarray(r_mat, dtype=float)
    sig_arr = np.asarray(bar_sigma, dtype=float)
    n_coords = int(sig_arr.shape[0])
    if r_arr.ndim != 2 or r_arr.shape[1] != n_coords:
        raise ValueError(f"residual matrix shape {r_arr.shape} incompatible with bar_sigma length {n_coords}")
    c_arr = np.ones(n_coords, dtype=float) if c is None else np.asarray(c, dtype=float)

    grid = np.linspace(alpha_lo, alpha_hi, 113)
    active: list[int] = []
    degenerate: list[int] = []
    clean_cols: dict[int, np.ndarray] = {}
    curves: dict[int, np.ndarray] = {}
    gammas: dict[int, float] = {}
    n_samples = [0] * n_coords

    for j in range(n_coords):
        col = r_arr[:, j]
        col = col[np.isfinite(col) & (col >= 0.0)]
        n_samples[j] = int(col.size)
        if (
            col.size < min_samples
            or not math.isfinite(float(sig_arr[j]))
            or float(sig_arr[j]) <= 0.0
            or not math.isfinite(float(c_arr[j]))
            or float(c_arr[j]) <= 0.0
        ):
            degenerate.append(j)
            continue
        q_vals = np.quantile(col, 1.0 - grid)
        q_spread = float(np.max(q_vals) - np.min(q_vals))
        q_top = float(q_vals[0])
        if not np.isfinite(q_vals).all() or q_top <= 1e-12 or q_spread <= 1e-12:
            degenerate.append(j)
            continue
        clean_cols[j] = col
        env = _greatest_convex_minorant(grid, float(sig_arr[j]) * q_vals)
        scale_j = max(float(sig_arr[j] * np.quantile(col, 1.0 - alpha_uniform)), 1e-9)
        gamma_j = scale_j * (eb_pseudocount / (col.size + eb_pseudocount)) * 10.0 + 1e-6 * scale_j
        curves[j] = env
        gammas[j] = float(gamma_j)
        active.append(j)

    if len(active) < 2:
        return {
            "alphas": [float(alpha_uniform)] * n_coords,
            "w_star": [1.0] * n_coords,
            "q_star": [float(c_arr[j]) if math.isfinite(float(c_arr[j])) else 1.0 for j in range(n_coords)],
            "n_samples": n_samples,
            "fallback_used": True,
            "degenerate_coords": list(range(n_coords)),
            "dual_lambda": 0.0,
            "budget_error": 0.0,
        }

    b_target = alpha_uniform * len(active)
    dx = np.diff(grid)
    all_slopes = []
    for j in active:
        seg_s = np.diff(curves[j]) / dx
        g_left = seg_s + gammas[j] * (grid[:-1] - alpha_uniform)
        g_right = seg_s + gammas[j] * (grid[1:] - alpha_uniform)
        all_slopes.extend([float(np.min(g_left)), float(np.max(g_right))])
    s_min = min(all_slopes)
    s_max = max(all_slopes)
    lam_lo = -s_max - 1.0
    lam_hi = -s_min + 1.0

    for _ in range(90):
        lam_mid = 0.5 * (lam_lo + lam_hi)
        s_val = sum(_solve_piecewise_quadratic_min(grid, curves[j], gammas[j], alpha_uniform, lam_mid) for j in active)
        if s_val > b_target:
            lam_lo = lam_mid
        else:
            lam_hi = lam_mid
    lam_star = 0.5 * (lam_lo + lam_hi)

    alphas = np.full(n_coords, alpha_uniform, dtype=float)
    for j in active:
        alphas[j] = _solve_piecewise_quadratic_min(grid, curves[j], gammas[j], alpha_uniform, lam_star)
    # Exact budget projection onto interior active coordinates (absorbs <1e-7 kink rounding)
    rem = b_target - float(np.sum(alphas[active]))
    if abs(rem) > 1e-14:
        interior = [j for j in active if (alpha_lo + 1e-12) < alphas[j] < (alpha_hi - 1e-12)]
        if interior:
            share = rem / len(interior)
            for j in interior:
                alphas[j] = float(np.clip(alphas[j] + share, alpha_lo, alpha_hi))
    budget_err = abs(float(np.sum(alphas[active])) - b_target)

    w_raw = np.ones(n_coords, dtype=float)
    q_star_out = np.ones(n_coords, dtype=float)
    for j in range(n_coords):
        if j in clean_cols:
            q_val = float(np.quantile(clean_cols[j], 1.0 - float(alphas[j])))
            q_star_out[j] = q_val
            rho_j = len(clean_cols[j]) / (len(clean_cols[j]) + eb_pseudocount)
            ratio = max(q_val / max(float(c_arr[j]), 1e-9), 1e-6)
            w_j = math.exp(rho_j * math.log(ratio))
            w_raw[j] = float(np.clip(w_j, TAIL_WEIGHT_MIN, TAIL_WEIGHT_MAX))
        else:
            q_star_out[j] = float(c_arr[j]) if math.isfinite(float(c_arr[j])) else 1.0
            w_raw[j] = 1.0

    gmean = float(np.exp(np.mean(np.log(w_raw))))
    w_star = w_raw / gmean
    return {
        "alphas": [float(a) for a in alphas],
        "w_star": [float(w) for w in w_star],
        "q_star": [float(q) for q in q_star_out],
        "n_samples": n_samples,
        "fallback_used": len(degenerate) > 0,
        "degenerate_coords": degenerate,
        "dual_lambda": float(lam_star),
        "budget_error": float(budget_err),
    }


def fit_tail_and_stop_params(fit: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, Any]:
    """Fit tau, tau_raw, c, Lagrangian tail weights w_star, and causal tau_stop strictly inside FIT."""
    tau, tau_raw, c = C16.fit_score_function(fit, cfg)
    f2 = sm.folds(fit, 2, "e16-tau", cfg["seed"])
    fit_recs: list[dict[str, Any]] = []
    for k_sub in (0, 1):
        tr_sub, te_sub = fit[f2 != k_sub], fit[f2 == k_sub]
        if len(tr_sub) >= 30 and tr_sub.participant_id.nunique() >= 2:
            fit_recs += C13.records(C67.DayPopulation(tr_sub, cfg, DAY), te_sub)

    r_blocks: list[np.ndarray] = []
    sig_rows: list[np.ndarray] = []
    fit_sig_medians: list[float] = []
    for r in fit_recs:
        sg = C16.sigma(r, tau, tau_raw)
        if np.isfinite(sg).any():
            sig_rows.append(sg)
            fit_sig_medians.append(float(np.nanmedian(sg)))
        err_k = np.asarray(r["err"][K], dtype=float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            r_blocks.append(err_k / sg)

    if r_blocks and sig_rows:
        r_mat = np.vstack(r_blocks)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            bar_sig = np.nanmedian(np.vstack(sig_rows), axis=0)
        lag_res = solve_lagrangian_tail_weights(r_mat, bar_sig, c)
    else:
        lag_res = {
            "alphas": [float(ALPHA_UNIFORM)] * J,
            "w_star": [1.0] * J,
            "q_star": [float(x) for x in c],
            "n_samples": [0] * J,
            "fallback_used": True,
            "degenerate_coords": list(range(J)),
            "dual_lambda": 0.0,
            "budget_error": 0.0,
        }

    tau_stop = float(np.median(fit_sig_medians)) if fit_sig_medians else 1.5
    return {
        "tau": tau,
        "tau_raw": tau_raw,
        "c": c,
        "w_star": np.asarray(lag_res["w_star"], dtype=float),
        "tau_stop": tau_stop,
        "lagrangian": lag_res,
    }


# ================================================================= Strictly Prefix-Causal C2 Stopping
def decide_stop_prefix_e22(
    sup_obs_prefix: np.ndarray,
    sig_prefix: np.ndarray,
    tau_stop: float,
    *,
    min_k: int = MIN_K_STOP,
    max_k: int = MAX_K_STOP,
) -> int:
    """Strictly causal FIT-selected prefix stopping decision using indices 0..k-1 only."""
    n_avail = min(int(sup_obs_prefix.shape[0]), int(sig_prefix.shape[0]), int(max_k))
    if n_avail <= min_k:
        return max(1, n_avail)
    for k in range(min_k, n_avail + 1):
        sub_obs = sup_obs_prefix[:k]
        sub_sig = sig_prefix[:k]
        fin_rows = int(np.isfinite(sub_obs).any(axis=1).sum())
        sig_k = sub_sig[k - 1]
        if fin_rows >= min_k and np.isfinite(sig_k).any() and float(np.nanmean(sig_k)) <= float(tau_stop):
            return int(k)
    return int(n_avail)


def evaluate_c2_session(
    pop_s: C67.DayPopulation,
    sup_df: pd.DataFrame,
    q_df: pd.DataFrame,
    residual_df: pd.DataFrame,
    tau: np.ndarray,
    tau_raw: np.ndarray,
    tau_stop: float,
    *,
    min_k: int = MIN_K_STOP,
    max_k: int = MAX_K_STOP,
) -> dict[str, Any]:
    """Execute C2 causally on one session: stops the moment k_stop triggers without touching order > k_stop."""
    from .method import robust_rest_eb as rr

    sup_obs_prefix = np.full((max_k, J), np.nan, dtype=float)
    sig_prefix = np.full((max_k, J), np.nan, dtype=float)
    prior = rr.predict_rest(pop_s.rest_m, {rc: rr.rest_value_from(q_df, rc) for rc in E.REST})

    chosen_k = max_k
    chosen_sig: np.ndarray | None = None
    chosen_sup: pd.DataFrame | None = None

    for b_step in range(1, max_k + 1):
        sup_b = sup_df[sup_df.order.le(b_step)]
        row_b = sup_b[sup_b.order.eq(b_step)]
        if not row_b.empty:
            sup_obs_prefix[b_step - 1] = row_b[E.TARGETS].iloc[0].to_numpy(dtype=float)
        if b_step < min_k:
            continue

        loo_b, raw_b = rel.diagnostics(sup_b, residual_df, prior, pop_s.rules, b_step)
        sig_b = rel.scales(loo_b, raw_b, tau, tau_raw)["personal"]
        sig_prefix[b_step - 1] = sig_b
        k_cand = decide_stop_prefix_e22(
            sup_obs_prefix[:b_step],
            sig_prefix[:b_step],
            tau_stop,
            min_k=min_k,
            max_k=b_step,
        )
        if (
            k_cand == b_step
            and int(np.isfinite(sup_obs_prefix[:b_step]).any(axis=1).sum()) >= min_k
            and np.isfinite(sig_b).any()
            and float(np.nanmean(sig_b)) <= float(tau_stop)
        ):
            chosen_k = b_step
            chosen_sig = sig_b
            chosen_sup = sup_b
            break
        if b_step == max_k:
            chosen_k = max_k
            chosen_sig = sig_b
            chosen_sup = sup_b

    assert chosen_sig is not None and chosen_sup is not None
    chosen_shift = rr.apply_eb(chosen_sup, residual_df, chosen_k, prior, pop_s.rules)
    base_q = residual_df.loc[q_df.index].to_numpy(dtype=float)
    err_k = np.abs(base_q - chosen_shift)
    usable = int(chosen_sup[E.TARGETS].notna().any(axis=1).sum())
    return {
        "k_stop": int(chosen_k),
        "usable_support": usable,
        "pred": np.asarray(chosen_shift, dtype=float),
        "sig": np.asarray(chosen_sig, dtype=float),
        "err": err_k,
    }


# ================================================================= Negative Control Audits
def run_causal_perturbation_audit_e22(seed: int = SEED) -> dict[str, Any]:
    """Synthetic prefix invariance check proving decide_stop_prefix_e22 never inspects indices >= k_stop."""
    rng = np.random.default_rng(seed)
    n_t = 10
    tau_sig = 1.15
    sig_base = np.full((n_t, J), 1.5, dtype=float)
    sig_base[:5, :] = 1.05
    obs_base = np.abs(rng.normal(0.5, 0.25, size=(n_t, J)))

    k_base = decide_stop_prefix_e22(obs_base, sig_base, tau_sig, min_k=MIN_K_STOP, max_k=MAX_K_STOP)

    obs_fut, sig_fut = obs_base.copy(), sig_base.copy()
    obs_fut[k_base:, :] = 999.0
    sig_fut[k_base:, :] = 50.0
    k_fut = decide_stop_prefix_e22(obs_fut, sig_fut, tau_sig, min_k=MIN_K_STOP, max_k=MAX_K_STOP)

    obs_miss, sig_miss = obs_base.copy(), sig_base.copy()
    obs_miss[k_base:, :] = np.nan
    sig_miss[k_base:, :] = np.nan
    k_miss = decide_stop_prefix_e22(obs_miss, sig_miss, tau_sig, min_k=MIN_K_STOP, max_k=MAX_K_STOP)

    obs_flip = obs_base.copy()
    obs_flip[k_base:, :] = -obs_base[k_base:, :]
    k_flip = decide_stop_prefix_e22(obs_flip, sig_base, tau_sig, min_k=MIN_K_STOP, max_k=MAX_K_STOP)

    return {
        "k_stop": int(k_base),
        "future_support_invariant": bool(k_base == k_fut),
        "future_missingness_invariant": bool(k_base == k_miss),
        "future_outcome_invariant": bool(k_base == k_flip),
        "all_invariant": bool(k_base == k_fut == k_miss == k_flip),
    }


def audit_live_c2_prefix_invariance(
    pop_s: C67.DayPopulation,
    sup_df: pd.DataFrame,
    q_df: pd.DataFrame,
    residual_df: pd.DataFrame,
    tau: np.ndarray,
    tau_raw: np.ndarray,
    tau_stop: float,
    q_cal: float,
    w_star: np.ndarray,
    c: np.ndarray,
    units: np.ndarray,
) -> dict[str, Any]:
    """Mutate support, sigma/residuals, and held y strictly past k_stop on a live session; assert max |diff| == 0.0."""
    res_base = evaluate_c2_session(pop_s, sup_df, q_df, residual_df, tau, tau_raw, tau_stop)
    k_stop = res_base["k_stop"]
    half_base = q_cal * res_base["sig"] * c * w_star * units

    sup_mut = sup_df.copy()
    res_mut = residual_df.copy()
    q_mut = q_df.copy()
    future_sup_idx = sup_mut.index[sup_mut.order.gt(k_stop)]
    if len(future_sup_idx) > 0:
        sup_mut.loc[future_sup_idx, E.TARGETS] = 999.0
        res_mut.loc[future_sup_idx, E.TARGETS] = -999.0
    q_mut.loc[:, E.TARGETS] = -123.0
    res_mut.loc[q_mut.index, E.TARGETS] = -123.0

    res_pert = evaluate_c2_session(pop_s, sup_mut, q_mut, res_mut, tau, tau_raw, tau_stop)
    half_pert = q_cal * res_pert["sig"] * c * w_star * units

    k_diff = abs(int(res_base["k_stop"]) - int(res_pert["k_stop"]))
    pred_diff = float(np.max(np.abs(res_base["pred"] - res_pert["pred"])))
    if math.isinf(q_cal):
        half_diff = 0.0 if np.all(np.isinf(half_base) & np.isinf(half_pert)) else math.inf
    else:
        half_diff = float(np.max(np.abs(half_base - half_pert)))
    return {
        "k_stop": int(k_stop),
        "k_stop_diff": int(k_diff),
        "pred_max_abs_diff": pred_diff,
        "half_width_max_abs_diff": half_diff,
        "passed": bool(k_diff == 0 and pred_diff == 0.0 and half_diff == 0.0),
    }


# ================================================================= Arm Evaluation & Aggregation
def _eval_arm_session(
    err_mat: np.ndarray,
    sig_vec: np.ndarray,
    scale_vec: np.ndarray,
    q_cal: float,
    units: np.ndarray,
    usable_support: int,
) -> dict[str, Any]:
    """Compute per-session metrics, query-level coverage/availability numerators, and per-modality wid/isc."""
    half = q_cal * sig_vec * scale_vec
    row = C16.session_row({"err": {K: err_mat}}, half, 0.90, units)

    u_e = err_mat * units
    w_full = np.broadcast_to(half * units, u_e.shape)
    fin_e = np.isfinite(u_e)
    any_mask = fin_e.any(axis=1)
    joint_hits = np.all(np.where(fin_e, np.where(np.isinf(w_full), True, u_e <= w_full), True), axis=1)
    q_fin_obs = np.all(np.where(fin_e, np.isfinite(w_full), True), axis=1)

    n_any = int(any_mask.sum())
    q_fin_any = q_fin_obs[any_mask]
    q_cov_any = joint_hits[any_mask]
    sf_cov = float(np.mean(q_cov_any)) if n_any > 0 else float("nan")
    sf_pass = (1.0 if sf_cov + 1e-12 >= (1.0 - SESSION_FRACTION_EPS) else 0.0) if n_any > 0 else float("nan")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        wid_mod = {m: float(np.nanmean(row["wid_j"][idx])) if np.isfinite(row["wid_j"][idx]).any() else np.nan for m, idx in MOD_IDX.items()}
        isc_mod = {m: float(np.nanmean(row["isc_j"][idx])) if np.isfinite(row["isc_j"][idx]).any() else np.nan for m, idx in MOD_IDX.items()}

    return {
        "row": row,
        "wid_by_mod": wid_mod,
        "isc_by_mod": isc_mod,
        "usable_support": int(usable_support),
        "n_queries": n_any,
        "n_finite_queries": int(np.sum(q_fin_any)) if n_any > 0 else 0,
        "n_covered_queries": int(np.sum(q_cov_any)) if n_any > 0 else 0,
        "n_fin_and_cov_queries": int(np.sum(q_fin_any & q_cov_any)) if n_any > 0 else 0,
        "pid_fin_avail": float(np.mean(q_fin_any)) if n_any > 0 else float("nan"),
        "pid_formal_joint": float(np.mean(q_cov_any)) if n_any > 0 else float("nan"),
        "pid_useful_cov": float(np.mean(q_fin_any & q_cov_any)) if n_any > 0 else float("nan"),
        "sf_pass": sf_pass,
    }


def _aggregate_arm(
    records_by_pid: list[tuple[str, dict[str, Any]]],
    fold_cal_info: list[dict[str, Any]],
    boot_indices: np.ndarray,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Aggregate arm metrics and extract participant-cluster arrays aligned to sorted PID order."""
    # Group by participant_id (Day-2 normally has 1 session per PID; grouping preserves cluster validity)
    by_pid: dict[str, list[dict[str, Any]]] = {}
    for pid, rec in records_by_pid:
        by_pid.setdefault(pid, []).append(rec)
    pids = sorted(by_pid)
    p_cnt = len(pids)

    sf_vec = np.full(p_cnt, np.nan, dtype=float)
    wid_vec = np.full(p_cnt, np.nan, dtype=float)
    isc_vec = np.full(p_cnt, np.nan, dtype=float)
    fin_pb_vec = np.full(p_cnt, np.nan, dtype=float)
    joint_pb_vec = np.full(p_cnt, np.nan, dtype=float)
    useful_pb_vec = np.full(p_cnt, np.nan, dtype=float)

    all_rows: list[dict[str, Any]] = []
    tot_q = 0
    tot_fin = 0
    tot_cov = 0
    tot_fin_cov = 0
    supports: list[int] = []

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for idx_p, pid in enumerate(pids):
            plist = by_pid[pid]
            sf_vec[idx_p] = float(np.nanmean([x["sf_pass"] for x in plist]))
            wid_vec[idx_p] = float(np.nanmean([x["row"]["wid"] for x in plist]))
            isc_vec[idx_p] = float(np.nanmean([x["row"]["isc"] for x in plist]))
            fin_pb_vec[idx_p] = float(np.nanmean([x["pid_fin_avail"] for x in plist]))
            joint_pb_vec[idx_p] = float(np.nanmean([x["pid_formal_joint"] for x in plist]))
            useful_pb_vec[idx_p] = float(np.nanmean([x["pid_useful_cov"] for x in plist]))
            for x in plist:
                all_rows.append(x["row"])
                tot_q += x["n_queries"]
                tot_fin += x["n_finite_queries"]
                tot_cov += x["n_covered_queries"]
                tot_fin_cov += x["n_fin_and_cov_queries"]
                supports.append(x["usable_support"])

    fin_sf = sf_vec[np.isfinite(sf_vec)]
    if len(fin_sf) >= 2:
        sf_mean = float(np.mean(fin_sf))
        sf_draws = [float(np.nanmean(sf_vec[b])) for b in boot_indices if np.isfinite(sf_vec[b]).any()]
        sf_ci = [float(np.quantile(sf_draws, 0.025)), float(np.quantile(sf_draws, 0.975))] if sf_draws else [None, None]
    else:
        sf_mean = float(fin_sf[0]) if len(fin_sf) == 1 else None
        sf_ci = [None, None]

    cov_by_mod = {m: C16._mean(all_rows, f"cov_{m}") for m in MODALITIES}
    wid_by_mod = {m: C16._mean([{"v": x["wid_by_mod"][m]} for _, x in records_by_pid], "v") for m in MODALITIES}
    isc_by_mod = {m: C16._mean([{"v": x["isc_by_mod"][m]} for _, x in records_by_pid], "v") for m in MODALITIES}
    fin_mod_covs = [v for v in cov_by_mod.values() if v is not None]

    finite_avail = float(tot_fin / tot_q) if tot_q > 0 else 0.0
    formal_q_joint = float(tot_cov / tot_q) if tot_q > 0 else 0.0
    useful_rate = float(tot_fin_cov / tot_q) if tot_q > 0 else 0.0

    m_effs = [int(fc["m_eff"]) for fc in fold_cal_info]
    inf_folds = sum(1 for fc in fold_cal_info if fc["is_infinite"])

    summary = {
        "sessions": len(all_rows),
        "participants": p_cnt,
        "queries": int(tot_q),
        "mean_usable_support": float(np.mean(supports)) if supports else None,
        "session_fraction_ge80_rate": sf_mean,
        "ci95": sf_ci,
        "finite_availability": finite_avail,
        "inf_share": 1.0 - finite_avail,
        "cov": C16._mean(all_rows, "cov"),
        "joint": C16._mean(all_rows, "joint"),
        "wid": C16._mean(all_rows, "wid"),
        "isc": C16._mean(all_rows, "isc"),
        "mae": C16._mean(all_rows, "mae"),
        "worst_modality_cov": min(fin_mod_covs) if fin_mod_covs else None,
        "cov_by_modality": cov_by_mod,
        "wid_by_modality": wid_by_mod,
        "isc_by_modality": isc_by_mod,
        "cov_by_coordinate": dict(zip(E.TARGETS, C16._vec(all_rows, "cov_j"))),
        "width_by_coordinate": dict(zip(E.TARGETS, C16._vec(all_rows, "wid_j"))),
        "isc_by_coordinate": dict(zip(E.TARGETS, C16._vec(all_rows, "isc_j"))),
        "min_m_eff": min(m_effs) if m_effs else 0,
        "cal_effective_participants_by_fold": m_effs,
        "infinite_cal_folds": int(inf_folds),
        "fold_cal_records": fold_cal_info,
        "fold_thresholds_tagged": [fc["q_tagged"] for fc in fold_cal_info],
        "useful_and_covered_rate": useful_rate,
        "formal_query_joint_coverage": formal_q_joint,
        "useful_and_covered_numerator": int(tot_fin_cov),
        "useful_and_covered_denominator": int(tot_q),
        "finite_queries_numerator": int(tot_fin),
        "formal_joint_covered_queries_numerator": int(tot_cov),
        "useful_and_covered_rate_participant_balanced": float(np.nanmean(useful_pb_vec)) if np.isfinite(useful_pb_vec).any() else None,
        "finite_interval_availability_participant_balanced": float(np.nanmean(fin_pb_vec)) if np.isfinite(fin_pb_vec).any() else None,
        "formal_joint_coverage_participant_balanced": float(np.nanmean(joint_pb_vec)) if np.isfinite(joint_pb_vec).any() else None,
    }
    vectors = {"wid": wid_vec, "isc": isc_vec}
    return summary, vectors


def _paired_ratio_boot(
    num_vec: np.ndarray,
    den_vec: np.ndarray,
    boot_indices: np.ndarray,
) -> dict[str, Any]:
    """Paired participant-cluster bootstrap ratio mean(num) / mean(den) + one-sided p vs H0: ratio >= 1.0."""
    ok = np.isfinite(num_vec) & np.isfinite(den_vec)
    if int(np.sum(ok)) < 2 or not np.any(den_vec[ok] > 0.0):
        return {"ratio": None, "ci95": [None, None], "p_raw": None, "valid_clusters": int(np.sum(ok))}
    mean_num = float(np.nanmean(num_vec[ok]))
    mean_den = float(np.nanmean(den_vec[ok]))
    if mean_den <= 0.0:
        return {"ratio": None, "ci95": [None, None], "p_raw": None, "valid_clusters": int(np.sum(ok))}
    point_ratio = mean_num / mean_den

    ratios: list[float] = []
    for idx_b in boot_indices:
        nb = num_vec[idx_b]
        db = den_vec[idx_b]
        ok_b = np.isfinite(nb) & np.isfinite(db)
        if np.any(ok_b):
            d_mean = float(np.mean(db[ok_b]))
            if d_mean > 0.0:
                ratios.append(float(np.mean(nb[ok_b])) / d_mean)
    if len(ratios) < 10:
        return {"ratio": point_ratio, "ci95": [None, None], "p_raw": None, "valid_clusters": int(np.sum(ok))}
    r_arr = np.asarray(ratios, dtype=float)
    ge_one = int(np.sum(r_arr >= 1.0))
    p_raw = float((1 + ge_one) / (len(r_arr) + 1))
    return {
        "ratio": float(point_ratio),
        "ci95": [float(np.quantile(r_arr, 0.025)), float(np.quantile(r_arr, 0.975))],
        "p_raw": p_raw,
        "valid_clusters": int(np.sum(ok)),
    }


# ================================================================= Core E22 Analysis
def analyse(frame: pd.DataFrame) -> dict[str, Any]:
    cfg = E.config()
    outer = sm.folds(frame, study.OUTER_FOLDS, "session-outer", cfg["seed"])

    arm_session_records: dict[str, list[tuple[str, dict[str, Any]]]] = {a: [] for a in ALL_ARMS}
    arm_fold_cal: dict[str, list[dict[str, Any]]] = {a: [] for a in ALL_ARMS}
    fit_tail_params_by_fold: list[dict[str, Any]] = []
    fold_commitments: list[dict[str, Any]] = []
    verify_keys_cf: list[str] = []
    verify_keys_sp: list[str] = []
    seen_held_pids: set[str] = set()
    live_c2_audit: dict[str, Any] | None = None
    nc_m8_res: dict[str, Any] | None = None

    for f in sorted(outer.unique()):
        train, held = frame[outer != f], frame[outer == f]
        pop, _, _, _ = C13.fit_fold(train, cfg)
        test_cf = C13.records(pop, held)
        fold_pids = [str(r["pid"]) for r in test_cf]
        if len(fold_pids) != len(set(fold_pids)) or (seen_held_pids & set(fold_pids)):
            raise RuntimeError(f"fold {f}: Day-2 grouping violated one-held-session-per-ID invariant")
        seen_held_pids.update(fold_pids)

        split = sm.folds(train, 3, "e16-split", cfg["seed"])
        fit, cal_ = train[split != 0], train[split == 0]

        pop_s = C67.DayPopulation(fit, cfg, DAY)
        units = np.asarray(pop_s.scale, float) / np.asarray(pop.scale, float)

        # FIT-only parameters (never touches cal_ or held)
        fit_params = fit_tail_and_stop_params(fit, cfg)
        tau = fit_params["tau"]
        tau_raw = fit_params["tau_raw"]
        c = fit_params["c"]
        w_star = fit_params["w_star"]
        w_inv = 1.0 / w_star
        tau_stop = fit_params["tau_stop"]
        fit_tail_params_by_fold.append({
            "fold": int(f),
            "tau_stop": float(tau_stop),
            "c": [float(x) for x in c],
            "w_star": [float(x) for x in w_star],
            "lagrangian": fit_params["lagrangian"],
        })

        cal_recs = C13.records(pop_s, cal_)
        test_sp = C13.records(pop_s, held)

        kc = sorted(C16._key(r["pid"], i) for r in test_cf for i in r["index"])
        ks = sorted(C16._key(r["pid"], i) for r in test_sp for i in r["index"])
        if kc != ks:
            raise RuntimeError(f"fold {f}: split and cross-fitted constructions do not share the query set")
        verify_keys_cf.extend(kc)
        verify_keys_sp.extend(ks)

        fold_mask_digest = hashlib.sha256(
            ",".join(
                f"{C16._key(r['pid'], idx)}:{''.join('1' if v else '0' for v in np.isfinite(r['err'][K][row_i]))}"
                for r in sorted(test_sp, key=lambda x: str(x["pid"]))
                for row_i, idx in enumerate(r["index"])
            ).encode("utf-8")
        ).hexdigest()
        fold_commitments.append({
            "fold": int(f),
            "held_sessions": len(test_sp),
            "held_queries": len(ks),
            "query_key_sha256": hashlib.sha256("\n".join(ks).encode()).hexdigest(),
            "target_mask_sha256": fold_mask_digest,
        })

        # CAL calibration bags for fixed K=5 arms: E19_INCUMBENT, C1_LAGRANGIAN_TAIL_BOX, NC_INVERTED_TAIL_WEIGHTS
        fixed_scales = {
            "E19_INCUMBENT": c,
            "C1_LAGRANGIAN_TAIL_BOX": c * w_star,
            "NC_INVERTED_TAIL_WEIGHTS": c * w_inv,
        }
        q_cal_fixed: dict[str, float] = {}
        for arm_name, sc_vec in fixed_scales.items():
            bags_by_pid: dict[str, list[float]] = {}
            for rc in cal_recs:
                pid = str(rc["pid"])
                sig_rc = C16.sigma(rc, tau, tau_raw)
                ms = C19.joint_max_score(rc["err"][K], sig_rc, sc_vec)
                bags_by_pid.setdefault(pid, []).extend(ms.tolist())
            sf_res = C19.session_fraction_quantile(bags_by_pid, epsilon=SESSION_FRACTION_EPS, delta=SESSION_FRACTION_DELTA)
            q_cal_fixed[arm_name] = float(sf_res["q"])
            arm_fold_cal[arm_name].append({
                "fold": int(f),
                "m_eff": int(sf_res["effective_groups"]),
                "dedup_participants": int(sf_res["dedup_participants"]),
                "q_tagged": RC.encode_unbounded(sf_res["q"]),
                "is_infinite": bool(sf_res["is_infinite"]),
            })
            # NC_SMALL_M8_ABSTENTION on first fold with >= 8 CAL participants (or exact 8-bag slice)
            if nc_m8_res is None and arm_name == "E19_INCUMBENT" and len(bags_by_pid) >= 8:
                first_8_pids = sorted(bags_by_pid)[:8]
                m8_slice = {p: bags_by_pid[p] for p in first_8_pids}
                m8_q = C19.session_fraction_quantile(m8_slice, epsilon=SESSION_FRACTION_EPS, delta=SESSION_FRACTION_DELTA)
                nc_m8_res = {
                    "source": "fold_cal_8_participant_slice",
                    "fold": int(f),
                    "effective_groups": int(m8_q["effective_groups"]),
                    "dedup_participants": int(m8_q["dedup_participants"]),
                    "is_infinite": bool(m8_q["is_infinite"]),
                    "q_tagged": RC.encode_unbounded(m8_q["q"]),
                    "passed": bool(m8_q["is_infinite"] is True and int(m8_q["effective_groups"]) == 8),
                }

        # C2_ADAPTIVE_TAIL_ASSURED: causal stopping on CAL sessions -> global q_cal_adaptive across CAL participant bags
        residual_cal, _ = pop_s.residualize(cal_)
        stim_c = pd.Series(True, index=cal_.index)
        cal_bags_c2: dict[str, list[float]] = {}
        for sup_c, q_c in C67.day_sessions(cal_, stim_c, stim_c, True, target_day=DAY):
            q_c = q_c[residual_cal.loc[q_c.index].notna().any(axis=1)]
            if q_c.empty:
                continue
            pid_c = str(q_c.participant_id.iloc[0])
            c2_cal_eval = evaluate_c2_session(pop_s, sup_c, q_c, residual_cal, tau, tau_raw, tau_stop)
            ms_c2 = C19.joint_max_score(c2_cal_eval["err"], c2_cal_eval["sig"], c * w_star)
            cal_bags_c2.setdefault(pid_c, []).extend(ms_c2.tolist())
        sf_c2 = C19.session_fraction_quantile(cal_bags_c2, epsilon=SESSION_FRACTION_EPS, delta=SESSION_FRACTION_DELTA)
        q_cal_c2 = float(sf_c2["q"])
        arm_fold_cal["C2_ADAPTIVE_TAIL_ASSURED"].append({
            "fold": int(f),
            "m_eff": int(sf_c2["effective_groups"]),
            "dedup_participants": int(sf_c2["dedup_participants"]),
            "q_tagged": RC.encode_unbounded(sf_c2["q"]),
            "is_infinite": bool(sf_c2["is_infinite"]),
        })

        # Evaluate HELD sessions identically on matched query set
        residual_h, _ = pop_s.residualize(held)
        stim_h = pd.Series(True, index=held.index)
        held_sessions_by_pid: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {}
        for sup_h, q_h in C67.day_sessions(held, stim_h, stim_h, True, target_day=DAY):
            q_h = q_h[residual_h.loc[q_h.index].notna().any(axis=1)]
            if not q_h.empty:
                held_sessions_by_pid[str(q_h.participant_id.iloc[0])] = (sup_h, q_h)

        for rs in test_sp:
            pid = str(rs["pid"])
            sg = C16.sigma(rs, tau, tau_raw)
            for arm_name, sc_vec in fixed_scales.items():
                arm_session_records[arm_name].append((
                    pid,
                    _eval_arm_session(rs["err"][K], sg, sc_vec, q_cal_fixed[arm_name], units, K),
                ))
            sup_h, q_h = held_sessions_by_pid[pid]
            c2_h = evaluate_c2_session(pop_s, sup_h, q_h, residual_h, tau, tau_raw, tau_stop)
            arm_session_records["C2_ADAPTIVE_TAIL_ASSURED"].append((
                pid,
                _eval_arm_session(c2_h["err"], c2_h["sig"], c * w_star, q_cal_c2, units, c2_h["usable_support"]),
            ))
            if live_c2_audit is None:
                live_c2_audit = audit_live_c2_prefix_invariance(
                    pop_s, sup_h, q_h, residual_h, tau, tau_raw, tau_stop, q_cal_c2, w_star, c, units
                )

    sha_cf = hashlib.sha256("\n".join(sorted(verify_keys_cf)).encode()).hexdigest()
    sha_sp = hashlib.sha256("\n".join(sorted(verify_keys_sp)).encode()).hexdigest()
    parity_ok = (sha_cf == sha_sp)

    # Fallback synthetic 8-bag test only if every fold had < 8 CAL participants (e.g. tiny unit test)
    if nc_m8_res is None:
        synth_m8 = {f"P_M8_{i}": [0.5 + 0.1 * i] * 5 for i in range(8)}
        m8_q = C19.session_fraction_quantile(synth_m8, epsilon=SESSION_FRACTION_EPS, delta=SESSION_FRACTION_DELTA)
        nc_m8_res = {
            "source": "synthetic_8_participant_fallback",
            "fold": None,
            "effective_groups": int(m8_q["effective_groups"]),
            "dedup_participants": int(m8_q["dedup_participants"]),
            "is_infinite": bool(m8_q["is_infinite"]),
            "q_tagged": RC.encode_unbounded(m8_q["q"]),
            "passed": bool(m8_q["is_infinite"] is True and int(m8_q["effective_groups"]) == 8),
        }

    synth_causal = run_causal_perturbation_audit_e22(seed=SEED)
    if live_c2_audit is None:
        live_c2_audit = {"passed": False, "reason": "no_held_sessions"}

    # Paired participant-cluster bootstrap (BOOT=1000, seed=20261205)
    n_clusters = len({pid for pid, _ in arm_session_records["E19_INCUMBENT"]})
    rng = np.random.default_rng(SEED)
    boot_indices = rng.integers(0, max(n_clusters, 1), size=(BOOT, max(n_clusters, 1))) if n_clusters > 0 else np.empty((0, 0), dtype=int)

    arms_out: dict[str, Any] = {}
    arm_vecs: dict[str, dict[str, np.ndarray]] = {}
    for arm_name in ALL_ARMS:
        summ, vecs = _aggregate_arm(arm_session_records[arm_name], arm_fold_cal[arm_name], boot_indices)
        arms_out[arm_name] = summ
        arm_vecs[arm_name] = vecs

    e19_summ = arms_out["E19_INCUMBENT"]
    c1_summ = arms_out["C1_LAGRANGIAN_TAIL_BOX"]
    nc_inv_summ = arms_out["NC_INVERTED_TAIL_WEIGHTS"]

    comparisons: dict[str, Any] = {}
    for arm_name in ("C1_LAGRANGIAN_TAIL_BOX", "C2_ADAPTIVE_TAIL_ASSURED", "NC_INVERTED_TAIL_WEIGHTS"):
        wr = _paired_ratio_boot(arm_vecs[arm_name]["wid"], arm_vecs["E19_INCUMBENT"]["wid"], boot_indices)
        ir = _paired_ratio_boot(arm_vecs[arm_name]["isc"], arm_vecs["E19_INCUMBENT"]["isc"], boot_indices)
        pw = wr["p_raw"]
        pi = ir["p_raw"]
        if pw is not None and pi is not None:
            p_arm_raw = min(1.0, 2.0 * min(pw, pi))
        elif pw is not None:
            p_arm_raw = pw
        elif pi is not None:
            p_arm_raw = pi
        else:
            p_arm_raw = None
        comparisons[arm_name] = {
            "width_ratio": wr,
            "isc_ratio": ir,
            "p_arm_raw": p_arm_raw if arm_name in CANDIDATE_ARMS else None,
            "p_arm_holm": None,
            "holm_rejected": False,
        }

    # Holm-Bonferroni step-down across the 2 candidate arms (C1, C2) at FWER alpha=0.05
    valid_cand = [(a, comparisons[a]["p_arm_raw"]) for a in CANDIDATE_ARMS if comparisons[a]["p_arm_raw"] is not None]
    if len(valid_cand) == 2:
        valid_cand.sort(key=lambda kv: kv[1])
        (a0, p0), (a1, p1) = valid_cand
        h0 = min(1.0, 2.0 * float(p0))
        h1 = min(1.0, max(h0, 1.0 * float(p1)))
        comparisons[a0]["p_arm_holm"] = h0
        comparisons[a1]["p_arm_holm"] = h1
        comparisons[a0]["holm_rejected"] = bool(h0 < 0.05)
        comparisons[a1]["holm_rejected"] = bool(h1 < 0.05)
    elif len(valid_cand) == 1:
        a0, p0 = valid_cand[0]
        h0 = min(1.0, 2.0 * float(p0))
        comparisons[a0]["p_arm_holm"] = h0
        comparisons[a0]["holm_rejected"] = bool(h0 < 0.05)

    # Negative-control check for NC_INVERTED_TAIL_WEIGHTS
    weights_non_uniform = any(
        any(abs(w - 1.0) > 1e-6 for w in fp["w_star"])
        for fp in fit_tail_params_by_fold
    )
    c1_beats_nc_inv = (
        (c1_summ["wid"] is not None and nc_inv_summ["wid"] is not None and c1_summ["wid"] < nc_inv_summ["wid"])
        or (c1_summ["isc"] is not None and nc_inv_summ["isc"] is not None and c1_summ["isc"] < nc_inv_summ["isc"])
    ) if weights_non_uniform else True

    e19_worst = e19_summ.get("worst_modality_cov")
    for arm_name in CANDIDATE_ARMS:
        s = arms_out[arm_name]
        cmp = comparisons[arm_name]
        ci_lo = (s.get("ci95") or [None, None])[0]
        fin_av = s.get("finite_availability")
        min_m = s.get("min_m_eff", 0)
        w_mod = s.get("worst_modality_cov")
        w_rat = cmp["width_ratio"]["ratio"]
        i_rat = cmp["isc_ratio"]["ratio"]

        val_ok = bool(ci_lo is not None and ci_lo >= 0.85)
        fin_ok = bool(fin_av is not None and fin_av >= 0.70)
        meff_ok = bool(isinstance(min_m, int) and min_m >= 9)
        mod_ok = bool(w_mod is not None and e19_worst is not None and w_mod >= e19_worst - 0.02 - 1e-12)
        eff_ok = bool((w_rat is not None and w_rat <= 0.85) or (i_rat is not None and i_rat <= 0.85))
        holm_ok = bool(cmp["holm_rejected"])
        nc_ok = bool(c1_beats_nc_inv) if arm_name == "C1_LAGRANGIAN_TAIL_BOX" else True

        cmp["advancement_checks"] = {
            "validity_ci_lo_ge_0p85": val_ok,
            "finite_availability_ge_0p70": fin_ok,
            "min_m_eff_ge_9": meff_ok,
            "worst_modality_parity": mod_ok,
            "efficiency_margin_le_0p85": eff_ok,
            "holm_significant": holm_ok,
            "nc_inverted_beaten": nc_ok,
            "passed_all": bool(val_ok and fin_ok and meff_ok and mod_ok and eff_ok and holm_ok and nc_ok),
        }

    negative_controls = {
        "NC_INVERTED_TAIL_WEIGHTS": {
            "weights_non_uniform": bool(weights_non_uniform),
            "c1_strictly_better_on_width_or_isc": bool(c1_beats_nc_inv),
            "summary": nc_inv_summ,
            "passed": bool(c1_beats_nc_inv),
        },
        "NC_CAUSAL_PERTURBATION": {
            "synthetic_audit": synth_causal,
            "live_held_audit": live_c2_audit,
            "passed": bool(synth_causal.get("all_invariant") is True and live_c2_audit.get("passed") is True),
        },
        "NC_SMALL_M8_ABSTENTION": nc_m8_res,
        "all_passed": bool(
            c1_beats_nc_inv
            and synth_causal.get("all_invariant") is True
            and live_c2_audit.get("passed") is True
            and nc_m8_res.get("passed") is True
        ),
    }

    return _json_safe({
        "sessions": e19_summ["sessions"],
        "queries": e19_summ["queries"],
        "query_key_sha256": sha_sp,
        "stage_a_query_key_parity": bool(parity_ok),
        "fold_commitments": fold_commitments,
        "fit_tail_params_by_fold": fit_tail_params_by_fold,
        "arms": arms_out,
        "comparisons_vs_e19": comparisons,
        "negative_controls": negative_controls,
        "bootstrap": {
            "boot": BOOT,
            "seed": SEED,
            "cluster_level": "deduplicated_participant_cluster",
            "n_clusters": int(n_clusters),
            "holm_arms": len(CANDIDATE_ARMS),
            "fwer_alpha": 0.05,
        },
    })


def decide(
    a: dict[str, Any],
    *,
    mounted_provenance_verified: bool = False,
    mode: str = "synthetic_fixture",
) -> dict[str, Any]:
    """Frozen FREEZE_E22 decision engine & exact fallback rules."""
    parity_ok = bool(a.get("stage_a_query_key_parity", False))
    arms = a.get("arms") or {}
    e19 = arms.get("E19_INCUMBENT") or {}
    e19_min_m = e19.get("min_m_eff", 0)
    nc = a.get("negative_controls") or {}
    nc_causal_ok = bool((nc.get("NC_CAUSAL_PERTURBATION") or {}).get("passed", False))
    nc_m8_ok = bool((nc.get("NC_SMALL_M8_ABSTENTION") or {}).get("passed", False))
    nc_inv_ok = bool((nc.get("NC_INVERTED_TAIL_WEIGHTS") or {}).get("passed", False))

    cmps = a.get("comparisons_vs_e19") or {}
    c1_pass = bool(((cmps.get("C1_LAGRANGIAN_TAIL_BOX") or {}).get("advancement_checks") or {}).get("passed_all", False))
    c2_pass = bool(((cmps.get("C2_ADAPTIVE_TAIL_ASSURED") or {}).get("advancement_checks") or {}).get("passed_all", False))

    if not parity_ok or not isinstance(e19_min_m, int) or e19_min_m < 9 or not nc_causal_ok or not nc_m8_ok:
        decision = "NO_GO_TECHNICAL"
        selected_arm = "E19_INCUMBENT"
        reason = "technical_gate_or_structural_nc_failed"
    elif (c1_pass or c2_pass) and not nc_inv_ok:
        decision = "NO_GO_TECHNICAL"
        selected_arm = "E19_INCUMBENT"
        reason = "nc_inverted_tail_weights_not_beaten_by_c1"
    elif c1_pass or c2_pass:
        if c1_pass and c2_pass:
            c1_arm = arms["C1_LAGRANGIAN_TAIL_BOX"]
            c2_arm = arms["C2_ADAPTIVE_TAIL_ASSURED"]
            c2_better = (
                (c2_arm.get("isc") or math.inf) <= (c1_arm.get("isc") or math.inf)
                or ((c2_arm.get("wid") or math.inf) <= (c1_arm.get("wid") or math.inf))
            )
            selected_arm = "C2_ADAPTIVE_TAIL_ASSURED" if c2_better else "C1_LAGRANGIAN_TAIL_BOX"
        elif c2_pass:
            selected_arm = "C2_ADAPTIVE_TAIL_ASSURED"
        else:
            selected_arm = "C1_LAGRANGIAN_TAIL_BOX"

        if mode == "organizer_mount" and mounted_provenance_verified:
            decision = "PROMOTE_TO_CHAMPION"
            reason = "mounted_provenance_verified_and_advancement_gates_passed"
        else:
            decision = "PROVISIONALLY_STRONG_LOCAL_ONLY"
            reason = "advancement_gates_passed_local_or_unverified_provenance"
    else:
        decision = "NEGATIVE_RESULT"
        selected_arm = "E19_INCUMBENT"
        reason = "neither_c1_nor_c2_cleared_all_advancement_gates_fallback_e19"

    return {
        "decision": decision,
        "selected_arm": selected_arm,
        "reason": reason,
        "c1_passed": bool(c1_pass),
        "c2_passed": bool(c2_pass),
        "negative_controls_passed": bool(nc_causal_ok and nc_m8_ok and nc_inv_ok),
    }


def stage_analysis(frame: pd.DataFrame, path: str) -> None:
    """Top-level multiprocessing worker running bounded E22 analysis."""
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            out_d = {"status": "computed", **analyse(frame)}
        except E.EngineError as err:
            out_d = {"status": "failed", "error": f"{type(err).__name__}:{err.code}", "detail": str(err)}
        except Exception as err:  # noqa: BLE001
            out_d = {"status": "failed", "error": type(err).__name__}
    Path(path).write_text(json.dumps(_json_safe(out_d), allow_nan=False), encoding="utf-8")


def run(data_dir, out_dir, *, mounted: bool, workers: int = WORKERS) -> dict[str, Any]:
    """End-to-end E22 runner on mounted organizer data or synthetic raw BDF fixture."""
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
    receipt: dict[str, Any] = {
        "contract_version": RC.CONTRACT_VERSION,
        "study": "PhysioTrust Campaign E22 (Tail-Equalized Lagrangian & Adaptive Session-Fraction Assurance)",
        "mode": "organizer_mount" if mounted else "synthetic_fixture",
        "protocol_lf_sha256": manifest["files"]["FREEZE_E22.md"],
        "code_sha256": manifest["sha256"],
        "code_files": manifest["files"],
        "job_status": "started",
        "device": "cpu",
        "versions": cloud._versions(),
        "effective_cpu_count": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count(),
    }
    cloud._write(out / REPORT, receipt)

    excluded, cohort_evidence = C.mounted_exclusions(root) if mounted else (frozenset(), {"fixture": True})
    recordings, released, _ = X.inventory(root, excluded, prospective=True)
    if any(C.cohort(r.trials[0]["cohort"]) in {None, "1"} for r in recordings):
        raise ValueError("Protected or ambiguous cohort entered the extraction plan")
    if mounted:
        for name in list(released):
            if name.startswith("reserved_"):
                released["metadata_excluded_" + name.removeprefix("reserved_")] = released.pop(name)
        released["masked_recorded_ids"] = cohort_evidence["masked_recorded_codes_excluded"]

    tasks = sorted(recordings, key=lambda r: hashlib.sha256(r.bdf.name.encode()).hexdigest())
    receipt |= {
        "job_status": "extraction_started",
        "cohort_exclusion": cohort_evidence,
        "inventory": released,
        "declared_streams": F.channels(tasks),
    }
    cloud._write(out / REPORT, receipt)
    stop = min(started + PLAN["extraction_seconds"], deadline - PLAN["analysis_seconds"] - PLAN["finalize_seconds"])

    def checkpoint(counts, attempted, pending, rows):
        cloud._write(
            out / COVERAGE,
            {
                "status": "extracting",
                "attempted": attempted,
                "pending": pending,
                "rows": rows,
                "eye_access_violations": int(counts.get("eye_access_violations", 0)),
            },
        )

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
        "recordings_without_violation_report": int(
            counts.get("timed_out_recordings", 0) + counts.get("unattempted_recordings", 0)
        ),
    }
    extraction_complete = bool(
        tasks
        and unresolved == EMPTY_SHA256
        and int(counts.get("timed_out_recordings", 0)) == 0
        and int(counts.get("unattempted_recordings", 0)) == 0
        and int(counts.get("attempted_recordings", 0)) == len(tasks)
    )
    if not results or not extraction_complete:
        receipt["job_status"] = "no_rows" if not results else "incomplete_extraction"
        receipt["elapsed_seconds"] = round(time.monotonic() - started, 3)
        cloud._write(out / REPORT, receipt)
        cloud._write(out / COVERAGE, {"status": receipt["job_status"], "inventory": released, "extraction": receipt["extraction"]})
        sums = "".join(f"{hashlib.sha256((out / n).read_bytes()).hexdigest()}  {n}\n" for n in (REPORT, COVERAGE))
        (out / "SHA256SUMS.txt").write_text(sums, encoding="utf-8")
        return receipt

    frame = X.frame_from(results)
    receipt["population"] = cloud.population(frame)
    receipt["coverage_audit"] = C67.coverage_audit(frame)
    receipt["job_status"] = "analysis_started"
    cloud._write(out / REPORT, receipt)

    budget = min(PLAN["analysis_seconds"], deadline - time.monotonic() - PLAN["finalize_seconds"])
    stages = cloud._bounded({"E22_assurance": (stage_analysis, frame)}, budget)
    receipt["stages"] = {name: phase for name, (_, phase) in stages.items()}
    st_val, st_phase = stages["E22_assurance"]
    if st_phase["status"] == "computed" and st_val.get("status") == "failed":
        receipt["E22"] = None
        receipt["job_status"] = "analysis_failed:" + st_val["error"]
    elif st_phase["status"] == "computed":
        try:
            receipt["E22"] = {
                "status": "computed",
                "analysis": st_val,
                "decisions": decide(st_val, mounted_provenance_verified=False, mode=receipt["mode"]),
            }
            receipt["job_status"] = "completed"
        except Exception as err:  # noqa: BLE001
            receipt["E22"] = None
            receipt["job_status"] = f"aggregation_failed:{type(err).__name__}"
    else:
        receipt["E22"] = None
        receipt["job_status"] = "partial_stages"

    receipt["elapsed_seconds"] = round(time.monotonic() - started, 3)
    cloud._write(out / REPORT, receipt)
    cloud._write(
        out / COVERAGE,
        {
            "status": "final",
            "inventory": released,
            "extraction": receipt["extraction"],
            "population": receipt["population"],
            "coverage_audit": receipt["coverage_audit"],
        },
    )
    sums = "".join(f"{hashlib.sha256((out / n).read_bytes()).hexdigest()}  {n}\n" for n in (REPORT, COVERAGE))
    (out / "SHA256SUMS.txt").write_text(sums, encoding="utf-8")
    return receipt


def process(data_dir, out_dir) -> None:
    """HABS dispatch entry point (organizer mount only after explicit owner approval)."""
    receipt = run(data_dir, out_dir, mounted=True)
    if receipt["job_status"] != "completed":
        raise RuntimeError(f"campaign E22 incomplete: {receipt['job_status']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    a = parser.parse_args()
    r = run(a.data, a.out, mounted=False, workers=a.workers)
    print(r["job_status"], r.get("elapsed_seconds"))
    raise SystemExit(0 if r["job_status"] == "completed" else 1)
