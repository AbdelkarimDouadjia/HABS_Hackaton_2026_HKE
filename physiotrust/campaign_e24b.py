"""Campaign E24-B: Feasibility-Aware Capped Nested Hierarchical Assurance.

Fixes ALL P0 Findings (6.1-6.7) while implementing capped nested conformal prediction
with FIT-frozen coordinate caps b_j, feasibility score R(x, y), C_max saturation
recovery, sharper conditional bound min(k, F)/(m + 1), and 5 negative controls.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import binomtest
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
from .method import robust_rest_eb as rr
from .method import session_models as sm
from .raw import cohort_filter as C
from .raw import extract as X
from .raw import full_data as F

HERE = Path(__file__).resolve().parent
PROTOCOL_PATH = HERE / "FREEZE_E24B.md"
REPORT = "physiotrust_e24b_study.json"
COVERAGE = "PHYSIOTRUST_E24B_COVERAGE.json"
EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()
PLAN = {"wall_seconds": 3300, "extraction_seconds": 1500, "analysis_seconds": 1500, "finalize_seconds": 90}
WORKERS = 8

DAY = C16.DAY
K = C19.K
J = C19.J
BOOT = 1000
SEED = 20261205
WALL_BUDGET_SECONDS = 3300

SESSION_FRACTION_EPS = 0.20
SESSION_FRACTION_DELTA = 0.10
MIN_M_EFF = 9
TWO_POLICY_BONFERRONI_MIN_M_EFF = 19
THREE_POLICY_BONFERRONI_MIN_M_EFF = 29

ALPHA_MIN = 0.004
ALPHA_MAX = 0.060
ALPHA_UNIFORM = 0.020
BUDGET_TOTAL = J * ALPHA_UNIFORM
PRIOR_PSEUDOCOUNT = 50.0
GAMMA_REG = 12.0
CAP_MULTIPLIER = 1.15

MIN_K_STOP = 3
MAX_K_STOP = 10

MODALITIES = ("EEG", "ECG", "EDA", "Respiration")
MODALITY_INDICES: dict[str, list[int]] = {
    m: [E.TARGETS.index(t) for t in C13.cal.TARGETS[m]]
    for m in MODALITIES
}

PRIMARY_HOLM_ARMS = ("E24B_CAPPED_NESTED", "E24B_FIT_SELECTOR_CAPPED")
ALL_ARMS = (
    "E19_INCUMBENT",
    "B_SIMPLE_QUANTILE_BOX",
    "E24B_DISCARD_CAP",
    "E24B_SATURATION_CMAX",
    "E24B_CAPPED_NESTED",
    "E24B_FIT_SELECTOR_CAPPED",
    "NC_INVERTED_TAIL_WEIGHTS",
)
SELECTOR_POLICIES = (
    "P0_E19_CAPPED",
    "P1_B_SIMPLE_CAPPED",
    "P2_C1_CAPPED",
    "P3_C2_CAPPED",
)

MOUNTED_E19_REFERENCE: dict[str, Any] = {
    "workflow_run_id": "47458157945",
    "sessions": 109,
    "queries": 4195,
    "query_key_sha256": "85c7cded8625d710b8cdfc0cfed871d09daba569174ecb26683d86fa11be433c",
    "cal_effective_participants_by_fold": [29, 27, 30, 26],
    "fold_thresholds": [8.201763264504697, 9.656737814247196, 8.225833932931083, 8.96278481446197],
    "session_fraction_ge80_rate": 0.908256880733945,
    "wid": 10.07769923149687,
    "isc": 10.913442684441595,
    "worst_modality_cov": 0.9409445527741173,
    "useful_and_covered_rate": 0.9079856972586412,
    "useful_and_covered_rate_participant_balanced": 0.9102367966955798,
    "per_query_prediction_parity_available_in_mounted_e19_receipt": False,
}

_MANIFEST_TOP_FILES = (
    "FREEZE_E24B.md",
    "campaign_e24b.py",
    "score_e24b.py",
    "evidence_engine_neon.py",
    "campaign_e19.py",
    "campaign_e16.py",
    "campaign_e13.py",
    "campaign_e6_e7.py",
    "cloud.py",
    "engine.py",
    "receipt_contract.py",
    "reliability.py",
    "study.py",
    "capabilities.json",
)


def code_manifest() -> dict[str, Any]:
    """Collision-free explicit POSIX-sorted LF SHA-256 manifest for E24-B."""
    files = [
        *(HERE / name for name in _MANIFEST_TOP_FILES),
        *HERE.glob("method/*"),
        *HERE.glob("raw/*"),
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
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    return obj


# ================================================================= FIT-Only Convex Tail & Cap Solvers
def _greatest_convex_minorant(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    hull: list[tuple[float, float]] = []
    for xi, yi in zip(x, y):
        while len(hull) >= 2:
            x1, y1 = hull[-2]
            x2, y2 = hull[-1]
            if (x2 - x1) * (yi - y1) - (y2 - y1) * (xi - x1) <= 0.0:
                hull.pop()
            else:
                break
        hull.append((float(xi), float(yi)))
    hx = np.array([p[0] for p in hull], dtype=float)
    hy = np.array([p[1] for p in hull], dtype=float)
    return np.interp(x, hx, hy)


def _solve_piecewise_quadratic_min(alphas_grid: np.ndarray, slopes: np.ndarray, lam: float, gamma: float) -> float:
    k = len(alphas_grid) - 1
    for idx in range(k):
        cand = ALPHA_UNIFORM - (slopes[idx] + lam) / gamma
        if alphas_grid[idx] <= cand <= alphas_grid[idx + 1]:
            return float(cand)
        if idx == 0 and cand < alphas_grid[0]:
            return float(alphas_grid[0])
        if idx < k - 1 and alphas_grid[idx + 1] < cand < ALPHA_UNIFORM - (slopes[idx + 1] + lam) / gamma:
            return float(alphas_grid[idx + 1])
    return float(alphas_grid[-1])


def solve_lagrangian_tail_weights(
    r_mat: np.ndarray,
    bar_sig: np.ndarray,
    c: np.ndarray,
    *,
    alpha_min: float = ALPHA_MIN,
    alpha_max: float = ALPHA_MAX,
    gamma_reg: float = GAMMA_REG,
    prior_n: float = PRIOR_PSEUDOCOUNT,
) -> dict[str, Any]:
    alphas_grid = np.linspace(alpha_min, alpha_max, 29, dtype=float)
    active: list[int] = []
    degenerate: list[int] = []
    n_samples = [0] * J
    curves: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    for j in range(J):
        col = np.asarray(r_mat[:, j], dtype=float)
        col = col[np.isfinite(col)]
        n_j = int(col.size)
        n_samples[j] = n_j
        if n_j < 10 or float(np.nanstd(col)) <= 1e-12 or not np.isfinite(bar_sig[j]) or float(bar_sig[j]) <= 0.0:
            degenerate.append(j)
            continue
        raw_y = float(bar_sig[j]) * np.quantile(col, 1.0 - alphas_grid)
        if float(raw_y[0]) - float(raw_y[-1]) <= 1e-12:
            degenerate.append(j)
            continue
        gcm_y = _greatest_convex_minorant(alphas_grid, raw_y)
        slopes = np.maximum.accumulate(np.diff(gcm_y) / np.diff(alphas_grid))
        active.append(j)
        curves[j] = (gcm_y, slopes)

    alphas_out = np.full(J, ALPHA_UNIFORM, dtype=float)
    dual_lam = 0.0
    fallback_used = len(active) <= 1

    if not fallback_used:
        target_sum = len(active) * ALPHA_UNIFORM
        slope_vals = [float(s) for j in active for s in curves[j][1]]
        lo = -max(abs(min(slope_vals)), 1.0) - gamma_reg * (alpha_max - alpha_min) - 10.0
        hi = max(abs(max(slope_vals)), 1.0) + gamma_reg * (alpha_max - alpha_min) + 10.0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            s_sum = sum(_solve_piecewise_quadratic_min(alphas_grid, curves[j][1], mid, gamma_reg) for j in active)
            if s_sum > target_sum:
                lo = mid
            else:
                hi = mid
        dual_lam = 0.5 * (lo + hi)
        for j in active:
            alphas_out[j] = _solve_piecewise_quadratic_min(alphas_grid, curves[j][1], dual_lam, gamma_reg)

    q_star = np.array(c, dtype=float)
    log_w = np.zeros(J, dtype=float)
    for j in active:
        col = np.asarray(r_mat[:, j], dtype=float)
        col = col[np.isfinite(col)]
        q_j = float(np.quantile(col, 1.0 - float(alphas_out[j])))
        q_star[j] = q_j
        if q_j > 1e-12 and float(c[j]) > 1e-12:
            rho_j = float(n_samples[j]) / (float(n_samples[j]) + prior_n)
            log_w[j] = rho_j * math.log(q_j / float(c[j]))

    if active:
        log_w -= float(np.mean(log_w))
    w_star = np.exp(np.clip(log_w, math.log(0.25), math.log(4.0)))
    w_star /= float(np.exp(np.mean(np.log(w_star))))
    if fallback_used and not active:
        w_star = np.ones(J, dtype=float)

    return {
        "alphas": [float(x) for x in alphas_out],
        "w_star": [float(x) for x in w_star],
        "q_star": [float(x) for x in q_star],
        "n_samples": n_samples,
        "fallback_used": bool(fallback_used),
        "degenerate_coords": degenerate,
        "dual_lambda": float(dual_lam),
        "budget_error": float(abs(np.sum(alphas_out) - BUDGET_TOTAL)),
    }


def solve_simple_quantile_weights(
    r_mat: np.ndarray,
    c: np.ndarray,
    *,
    alpha: float = ALPHA_UNIFORM,
    prior_n: float = PRIOR_PSEUDOCOUNT,
) -> dict[str, Any]:
    q_simple = np.array(c, dtype=float)
    log_w = np.zeros(J, dtype=float)
    degenerate: list[int] = []
    n_samples = [0] * J

    for j in range(J):
        col = np.asarray(r_mat[:, j], dtype=float)
        col = col[np.isfinite(col)]
        n_j = int(col.size)
        n_samples[j] = n_j
        if n_j < 10 or float(np.nanstd(col)) <= 1e-12 or float(c[j]) <= 1e-12:
            degenerate.append(j)
            continue
        q_j = float(np.quantile(col, 1.0 - float(alpha)))
        q_simple[j] = q_j
        if q_j > 1e-12:
            rho_j = float(n_j) / (float(n_j) + prior_n)
            log_w[j] = rho_j * math.log(q_j / float(c[j]))

    active = [j for j in range(J) if j not in degenerate]
    fallback_used = len(active) <= 1
    if active:
        log_w -= float(np.mean(log_w))
    w_simple = np.exp(np.clip(log_w, math.log(0.25), math.log(4.0)))
    w_simple /= float(np.exp(np.mean(np.log(w_simple))))
    if fallback_used and not active:
        w_simple = np.ones(J, dtype=float)

    return {
        "alpha": float(alpha),
        "w_simple": [float(x) for x in w_simple],
        "q_simple": [float(x) for x in q_simple],
        "n_samples": n_samples,
        "fallback_used": bool(fallback_used),
        "degenerate_coords": degenerate,
    }


def _score_params_from_oof(recs: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if len({r["pid"] for r in recs}) < 3:
        raise E.EngineError("INSUFFICIENT_CALIBRATION", "too few FIT participants for score function")
    tau, tau_raw, _ = rel.priors(recs, K)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        per_id = [np.nanmedian(r["err"][K] / C16.sigma(r, tau, tau_raw), axis=0) for r in recs]
        c = np.nanmedian(np.vstack(per_id), axis=0)
    return tau, tau_raw, np.where(np.isfinite(c) & (c > 0), c, 1.0)


def fit_tail_caps_and_stop_params(
    fit: pd.DataFrame,
    cfg: dict[str, Any],
    units: np.ndarray,
    *,
    cap_multiplier: float = CAP_MULTIPLIER,
) -> dict[str, Any]:
    """Fit tau, tau_raw, c, w_star, w_simple, tau_stop, and FIT coordinate caps b_j strictly in FIT."""
    f2 = sm.folds(fit, 2, "e16-tau", cfg["seed"])
    fit_recs: list[dict[str, Any]] = []
    for k_sub in (0, 1):
        tr_sub, te_sub = fit[f2 != k_sub], fit[f2 == k_sub]
        if len(tr_sub) >= 30 and tr_sub.participant_id.nunique() >= 2:
            fit_recs += C13.records(C67.DayPopulation(tr_sub, cfg, DAY), te_sub)

    tau, tau_raw, c = _score_params_from_oof(fit_recs)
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
        simple_res = solve_simple_quantile_weights(r_mat, c)
    else:
        bar_sig = np.ones(J, dtype=float)
        lag_res = {"alphas": [float(ALPHA_UNIFORM)] * J, "w_star": [1.0] * J, "q_star": [float(x) for x in c], "n_samples": [0] * J, "fallback_used": True, "degenerate_coords": list(range(J)), "dual_lambda": 0.0, "budget_error": 0.0}
        simple_res = {"alpha": float(ALPHA_UNIFORM), "w_simple": [1.0] * J, "q_simple": [float(x) for x in c], "n_samples": [0] * J, "fallback_used": True, "degenerate_coords": list(range(J))}

    tau_stop = float(np.median(fit_sig_medians)) if fit_sig_medians else 1.5
    w_star = np.asarray(lag_res["w_star"], dtype=float)
    w_simple = np.asarray(simple_res["w_simple"], dtype=float)

    # Compute FIT coordinate caps b_j in common pop_s units (6.1: units applied consistently!)
    # Use FIT-only 2-fold OOF session-fraction quantile proxy for scale c * w_star
    bags_fit: dict[str, list[float]] = {}
    for r in fit_recs:
        sg = C16.sigma(r, tau, tau_raw)
        # Note: (err * units) / (sg * c * w_star * units) == err / (sg * c * w_star)
        ms = C19.joint_max_score(r["err"][K] * units[None, :], sg, c * w_star * units)
        bags_fit.setdefault(str(r["pid"]), []).extend(ms.tolist())
    q_sf = C19.session_fraction_quantile(bags_fit, epsilon=SESSION_FRACTION_EPS, delta=SESSION_FRACTION_DELTA)
    if math.isfinite(q_sf["q"]):
        q_fit_ref = float(q_sf["q"])
    else:
        bag_80 = [float(np.quantile(np.asarray(v, dtype=float), 0.80)) for v in bags_fit.values() if len(v) > 0]
        q_fit_ref = float(np.quantile(bag_80, 0.90)) if bag_80 else 3.0

    # Coordinate caps b_j in pop_s units: b_j = cap_multiplier * q_fit_ref * bar_sig_j * c_j * w_star_j * units_j
    safe_bar_sig = np.where(np.isfinite(bar_sig) & (bar_sig > 0.0), bar_sig, 1.0)
    caps_b = np.maximum(1e-6, float(cap_multiplier) * q_fit_ref * safe_bar_sig * (c * w_star * units))
    w_max_fit = float(np.mean(2.0 * caps_b))

    return {
        "tau": tau,
        "tau_raw": tau_raw,
        "c": c,
        "w_star": w_star,
        "w_simple": w_simple,
        "tau_stop": tau_stop,
        "caps_b": caps_b,
        "w_max_fit": w_max_fit,
        "lagrangian": lag_res,
        "simple_quantile": simple_res,
    }


# ================================================================= Strict Support Accounting & C2 Causality
def _audit_support_prefix_strict(sup_df: pd.DataFrame, k_nom: int) -> dict[str, Any]:
    k_int = int(k_nom)
    if sup_df.empty or "order" not in sup_df.columns:
        return {
            "nominal_slots_consumed": k_int,
            "observed_rows": 0,
            "unique_valid_slots": 0,
            "nonfinite_inf_cells": 0,
            "nan_cells": int(k_int * J),
            "duplicated_slot_ids": [],
            "missing_slot_ids": list(range(1, k_int + 1)),
            "valid_support_obs_by_modality": {m: 0 for m in MODALITIES},
            "valid_support_rows_by_modality": {m: 0 for m in MODALITIES},
            "effective_calibration_info": 0.0,
            "policy_stopping_point": k_int,
        }

    orders_all = sup_df["order"].to_numpy(dtype=int)
    in_range = sup_df[(orders_all >= 1) & (orders_all <= k_int)].copy()
    observed_rows = int(len(in_range))
    if observed_rows == 0:
        return {
            "nominal_slots_consumed": k_int,
            "observed_rows": 0,
            "unique_valid_slots": 0,
            "nonfinite_inf_cells": 0,
            "nan_cells": int(k_int * J),
            "duplicated_slot_ids": [],
            "missing_slot_ids": list(range(1, k_int + 1)),
            "valid_support_obs_by_modality": {m: 0 for m in MODALITIES},
            "valid_support_rows_by_modality": {m: 0 for m in MODALITIES},
            "effective_calibration_info": 0.0,
            "policy_stopping_point": k_int,
        }

    vals_all = in_range[E.TARGETS].to_numpy(dtype=float)
    nonfinite_inf_cells = int(np.isinf(vals_all).sum())
    nan_cells = int(np.isnan(vals_all).sum())

    in_orders = in_range["order"].to_numpy(dtype=int)
    vals, counts = np.unique(in_orders, return_counts=True)
    duplicated_slot_ids = [int(v) for v, cnt in zip(vals, counts) if cnt > 1]

    dedup = in_range.drop_duplicates(subset=["order"], keep="first")
    dedup_vals = dedup[E.TARGETS].to_numpy(dtype=float)
    dedup_orders = dedup["order"].to_numpy(dtype=int)
    fin_mask = np.isfinite(dedup_vals)
    row_has_fin = fin_mask.any(axis=1)
    valid_orders = set(int(o) for o, ok in zip(dedup_orders, row_has_fin) if ok)
    missing_slot_ids = [slot for slot in range(1, k_int + 1) if slot not in valid_orders]

    obs_by_mod = {m: int(fin_mask[:, MODALITY_INDICES[m]].sum()) for m in MODALITIES}
    rows_by_mod = {m: int(fin_mask[:, MODALITY_INDICES[m]].any(axis=1).sum()) for m in MODALITIES}
    eff_info = min(1.0, float(fin_mask.sum()) / float(max(k_int * J, 1)))

    return {
        "nominal_slots_consumed": k_int,
        "observed_rows": observed_rows,
        "unique_valid_slots": len(valid_orders),
        "nonfinite_inf_cells": nonfinite_inf_cells,
        "nan_cells": nan_cells,
        "duplicated_slot_ids": duplicated_slot_ids,
        "missing_slot_ids": missing_slot_ids,
        "valid_support_obs_by_modality": obs_by_mod,
        "valid_support_rows_by_modality": rows_by_mod,
        "effective_calibration_info": eff_info,
        "policy_stopping_point": k_int,
    }


def decide_stop_prefix_e24b(
    sup_obs_prefix: np.ndarray,
    sig_prefix: np.ndarray,
    tau_stop: float,
    *,
    min_k: int = MIN_K_STOP,
    max_k: int = MAX_K_STOP,
) -> int:
    b_limit = min(int(max_k), len(sup_obs_prefix), len(sig_prefix))
    for b in range(int(min_k), b_limit + 1):
        obs_finite_rows = int(np.isfinite(sup_obs_prefix[:b]).any(axis=1).sum())
        sig_b = sig_prefix[b - 1]
        if obs_finite_rows >= int(min_k) and np.isfinite(sig_b).any() and float(np.nanmean(sig_b)) <= float(tau_stop):
            return int(b)
    return int(max_k)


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
        k_cand = decide_stop_prefix_e24b(sup_obs_prefix[:b_step], sig_prefix[:b_step], tau_stop, min_k=min_k, max_k=b_step)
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
    return {
        "k_stop": int(chosen_k),
        "support_audit": _audit_support_prefix_strict(sup_df, chosen_k),
        "pred": np.asarray(chosen_shift, dtype=float),
        "sig": np.asarray(chosen_sig, dtype=float),
        "err": err_k,
    }


# ================================================================= Feasibility Score R(x, y) & Capped Bag Calibration
def compute_feasibility_scores(
    err: np.ndarray,
    sig: np.ndarray,
    scale: np.ndarray,
    units: np.ndarray,
    caps_b: np.ndarray,
    req_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Compute feasibility-aware nonconformity R(x, y) in common pop_s units.

    R(x, y) = max_{j in req} |u_e_j| / (s_j * units_j) if |u_e_j| <= b_j and s_j > 0 finite for all req, else +inf.
    """
    err_arr = np.asarray(err, dtype=float)
    sig_arr = np.asarray(sig, dtype=float)
    if sig_arr.ndim == 1:
        sig_arr = np.broadcast_to(sig_arr, err_arr.shape)
    u_e = err_arr * np.asarray(units, dtype=float)[None, :]
    s_u = sig_arr * (np.asarray(scale, dtype=float) * np.asarray(units, dtype=float))[None, :]
    n_q, n_j = err_arr.shape
    req = np.asarray(req_mask, dtype=bool) if req_mask is not None else np.ones((n_q, n_j), dtype=bool)
    caps = np.asarray(caps_b, dtype=float)

    scores = np.empty(n_q, dtype=float)
    for q in range(n_q):
        rq = req[q]
        if not rq.any():
            scores[q] = 0.0
            continue
        if np.any(~np.isfinite(s_u[q, rq]) | (s_u[q, rq] <= 0.0)):
            scores[q] = math.inf
            continue
        fin_e = rq & np.isfinite(u_e[q])
        if not fin_e.any():
            scores[q] = 0.0
            continue
        if np.any(u_e[q, fin_e] > caps[fin_e] + 1e-12):
            scores[q] = math.inf
            continue
        scores[q] = float(np.max(u_e[q, fin_e] / s_u[q, fin_e]))
    return scores


def calibrate_capped_nested_bags(
    bags_by_pid: dict[str, list[float]],
    *,
    epsilon: float = SESSION_FRACTION_EPS,
    delta: float = SESSION_FRACTION_DELTA,
    saturate_on_f_lt_k: bool = True,
) -> dict[str, Any]:
    """Calibrate participant bags with sharp min(k, F)/(m+1) & 1 - delta - P(T_new=+inf) bounds."""
    pids = sorted(bags_by_pid)
    m = len(pids)
    if m == 0:
        return {
            "q": math.inf,
            "is_infinite": True,
            "saturated_at_cmax": False,
            "status": "INSUFFICIENT_CAL_M_EFF",
            "m_eff": 0,
            "k_rank": 1,
            "feasible_bags_F": 0,
            "min_k_F_over_m1": 0.0,
            "one_minus_delta_minus_pinf_est": 0.0,
            "bag_scores_finite": 0,
        }

    bag_scores: list[float] = []
    for p in pids:
        arr = np.sort(np.asarray(bags_by_pid[p], dtype=float))
        n_i = arr.size
        if n_i == 0:
            bag_scores.append(math.inf)
            continue
        k_bag = max(1, math.ceil((1.0 - float(epsilon)) * n_i))
        bag_scores.append(float(arr[k_bag - 1]))

    k_rank = math.ceil((m + 1) * (1.0 - float(delta)))
    f_finite = sum(1 for t in bag_scores if math.isfinite(t))
    p_inf_est = float((m - f_finite) / m)
    lower_uncond = float(1.0 - float(delta) - p_inf_est)

    if k_rank > m:
        return {
            "q": math.inf,
            "is_infinite": True,
            "saturated_at_cmax": False,
            "status": "INSUFFICIENT_CAL_M_EFF",
            "m_eff": m,
            "k_rank": k_rank,
            "feasible_bags_F": f_finite,
            "min_k_F_over_m1": 0.0,
            "one_minus_delta_minus_pinf_est": lower_uncond,
            "bag_scores_finite": f_finite,
        }

    min_k_f_over_m1 = float(min(k_rank, f_finite) / (m + 1))
    sorted_t = sorted(bag_scores)

    if f_finite == 0:
        return {
            "q": math.inf,
            "is_infinite": True,
            "saturated_at_cmax": False,
            "status": "FAMILY_CAP_INFEASIBLE",
            "m_eff": m,
            "k_rank": k_rank,
            "feasible_bags_F": 0,
            "min_k_F_over_m1": 0.0,
            "one_minus_delta_minus_pinf_est": lower_uncond,
            "bag_scores_finite": 0,
        }

    if f_finite < k_rank:
        if saturate_on_f_lt_k:
            finite_vals = [t for t in sorted_t if math.isfinite(t)]
            return {
                "q": float(finite_vals[-1]),
                "is_infinite": False,
                "saturated_at_cmax": True,
                "status": "SATURATED_AT_CMAX",
                "m_eff": m,
                "k_rank": k_rank,
                "feasible_bags_F": f_finite,
                "min_k_F_over_m1": min_k_f_over_m1,
                "one_minus_delta_minus_pinf_est": lower_uncond,
                "bag_scores_finite": f_finite,
            }
        return {
            "q": math.inf,
            "is_infinite": True,
            "saturated_at_cmax": False,
            "status": "FAMILY_CAP_INFEASIBLE",
            "m_eff": m,
            "k_rank": k_rank,
            "feasible_bags_F": f_finite,
            "min_k_F_over_m1": min_k_f_over_m1,
            "one_minus_delta_minus_pinf_est": lower_uncond,
            "bag_scores_finite": f_finite,
        }

    q_val = float(sorted_t[k_rank - 1])
    return {
        "q": q_val,
        "is_infinite": False,
        "saturated_at_cmax": False,
        "status": "FINITE_CERTIFIED",
        "m_eff": m,
        "k_rank": k_rank,
        "feasible_bags_F": f_finite,
        "min_k_F_over_m1": min_k_f_over_m1,
        "one_minus_delta_minus_pinf_est": lower_uncond,
        "bag_scores_finite": f_finite,
    }


# ================================================================= P0 6.5 Honest +inf Inner FIT Selector
def select_policy_in_fit(
    fit: pd.DataFrame,
    cfg: dict[str, Any],
    units: np.ndarray,
    *,
    cap_multiplier: float = CAP_MULTIPLIER,
) -> dict[str, Any]:
    """3-way participant-disjoint inner FIT CV selector with honest +inf handling (P0 6.5).

    NEVER strips +inf to substitute an empirical quantile. Distinguishes:
      - insufficient_inner_cal_m_eff (m_eff < 9 -> clean deterministic fallback)
      - genuinely_infinite_scores (m_eff >= 9 yet inner calibration is +inf -> candidate disqualified)
    """
    inner_split = sm.folds(fit, 3, "e24b-inner-sel", cfg["seed"])
    fit_tr = fit[inner_split == 2]
    fit_inner_cal = fit[inner_split == 1]
    fit_inner_val = fit[inner_split == 0]

    n_tr = int(fit_tr.participant_id.nunique()) if not fit_tr.empty else 0
    n_cal = int(fit_inner_cal.participant_id.nunique()) if not fit_inner_cal.empty else 0
    n_val = int(fit_inner_val.participant_id.nunique()) if not fit_inner_val.empty else 0

    if n_cal < MIN_M_EFF:
        return {
            "selected_policy": "P2_C1_CAPPED",
            "selection_mode": "insufficient_inner_cal_m_eff",
            "inner_counts": {"fit_tr": n_tr, "fit_inner_cal": n_cal, "fit_inner_val": n_val},
            "disqualified_genuinely_infinite": [],
            "candidates": {},
        }
    if n_tr < 3 or n_val < 2 or len(fit_tr) < 30:
        return {
            "selected_policy": "P2_C1_CAPPED",
            "selection_mode": "insufficient_inner_tr_or_val",
            "inner_counts": {"fit_tr": n_tr, "fit_inner_cal": n_cal, "fit_inner_val": n_val},
            "disqualified_genuinely_infinite": [],
            "candidates": {},
        }

    try:
        pop_in = C67.DayPopulation(fit_tr, cfg, DAY)
        fp_in = fit_tail_caps_and_stop_params(fit_tr, cfg, units, cap_multiplier=cap_multiplier)
    except Exception:
        return {
            "selected_policy": "P2_C1_CAPPED",
            "selection_mode": "fallback_inner_fit_error",
            "inner_counts": {"fit_tr": n_tr, "fit_inner_cal": n_cal, "fit_inner_val": n_val},
            "disqualified_genuinely_infinite": [],
            "candidates": {},
        }

    tau_in, tau_raw_in, c_in = fp_in["tau"], fp_in["tau_raw"], fp_in["c"]
    w_star_in, w_simple_in, tau_stop_in, caps_in = fp_in["w_star"], fp_in["w_simple"], fp_in["tau_stop"], fp_in["caps_b"]

    cal_recs_in = C13.records(pop_in, fit_inner_cal)
    val_recs_in = C13.records(pop_in, fit_inner_val)
    resid_cal_in, _ = pop_in.residualize(fit_inner_cal)
    resid_val_in, _ = pop_in.residualize(fit_inner_val)
    stim_cal_in = pd.Series(True, index=fit_inner_cal.index)
    stim_val_in = pd.Series(True, index=fit_inner_val.index)

    candidates: dict[str, Any] = {}
    disqualified: list[str] = []

    fixed_scales = {
        "P0_E19_CAPPED": c_in,
        "P1_B_SIMPLE_CAPPED": c_in * w_simple_in,
        "P2_C1_CAPPED": c_in * w_star_in,
    }
    for pname, sc_v in fixed_scales.items():
        bags: dict[str, list[float]] = {}
        for rc in cal_recs_in:
            sg = C16.sigma(rc, tau_in, tau_raw_in)
            rs_scores = compute_feasibility_scores(rc["err"][K], sg, sc_v, units, caps_in)
            bags.setdefault(str(rc["pid"]), []).extend(rs_scores.tolist())
        # Strict capped check (no C_max saturation inside selector so genuinely infeasible candidates are disqualified!)
        cal_res = calibrate_capped_nested_bags(bags, saturate_on_f_lt_k=False)
        if cal_res["is_infinite"]:
            disqualified.append(pname)
            candidates[pname] = {
                "status": "genuinely_infinite_scores",
                "feasible_bags_F": cal_res["feasible_bags_F"],
                "m_eff": cal_res["m_eff"],
                "inner_val_width": None,
                "inner_val_ge80": 0.0,
            }
            continue
        q_in = float(cal_res["q"])
        wids_v, ge80_v = [], []
        for rv in val_recs_in:
            sg = C16.sigma(rv, tau_in, tau_raw_in)
            hw = np.minimum(q_in * sg * (sc_v * units)[None, :], caps_in[None, :])
            wids_v.append(float(np.nanmean(2.0 * hw)))
            u_e = rv["err"][K] * units[None, :]
            cov_q = np.all(np.where(np.isfinite(u_e), u_e <= hw + 1e-12, True), axis=1)
            ge80_v.append(1.0 if float(np.mean(cov_q)) >= 0.80 - 1e-12 else 0.0)
        candidates[pname] = {
            "status": "finite_feasible",
            "q_inner": q_in,
            "inner_val_width": float(np.mean(wids_v)) if wids_v else None,
            "inner_val_ge80": float(np.mean(ge80_v)) if ge80_v else 0.0,
        }

    # P3_C2_CAPPED inner FIT evaluation
    bags_c2: dict[str, list[float]] = {}
    for sup_c, q_c in C67.day_sessions(fit_inner_cal, stim_cal_in, stim_cal_in, True, target_day=DAY):
        q_c = q_c[resid_cal_in.loc[q_c.index].notna().any(axis=1)]
        if q_c.empty:
            continue
        c2_c = evaluate_c2_session(pop_in, sup_c, q_c, resid_cal_in, tau_in, tau_raw_in, tau_stop_in)
        rs_scores = compute_feasibility_scores(c2_c["err"], c2_c["sig"], c_in * w_star_in, units, caps_in)
        bags_c2.setdefault(str(q_c.participant_id.iloc[0]), []).extend(rs_scores.tolist())
    cal_c2 = calibrate_capped_nested_bags(bags_c2, saturate_on_f_lt_k=False)
    if cal_c2["is_infinite"]:
        disqualified.append("P3_C2_CAPPED")
        candidates["P3_C2_CAPPED"] = {
            "status": "genuinely_infinite_scores",
            "feasible_bags_F": cal_c2["feasible_bags_F"],
            "m_eff": cal_c2["m_eff"],
            "inner_val_width": None,
            "inner_val_ge80": 0.0,
        }
    else:
        q_c2_in = float(cal_c2["q"])
        wids_c2_v, ge80_c2_v = [], []
        for sup_v, q_v in C67.day_sessions(fit_inner_val, stim_val_in, stim_val_in, True, target_day=DAY):
            q_v = q_v[resid_val_in.loc[q_v.index].notna().any(axis=1)]
            if q_v.empty:
                continue
            c2_v = evaluate_c2_session(pop_in, sup_v, q_v, resid_val_in, tau_in, tau_raw_in, tau_stop_in)
            hw = np.minimum(q_c2_in * c2_v["sig"] * (c_in * w_star_in * units)[None, :], caps_in[None, :])
            wids_c2_v.append(float(np.nanmean(2.0 * hw)))
            u_e = c2_v["err"] * units[None, :]
            cov_q = np.all(np.where(np.isfinite(u_e), u_e <= hw + 1e-12, True), axis=1)
            ge80_c2_v.append(1.0 if float(np.mean(cov_q)) >= 0.80 - 1e-12 else 0.0)
        candidates["P3_C2_CAPPED"] = {
            "status": "finite_feasible",
            "q_inner": q_c2_in,
            "inner_val_width": float(np.mean(wids_c2_v)) if wids_c2_v else None,
            "inner_val_ge80": float(np.mean(ge80_c2_v)) if ge80_c2_v else 0.0,
        }

    feasible = [
        (p, nd)
        for p, nd in candidates.items()
        if nd["status"] == "finite_feasible" and nd["inner_val_width"] is not None
    ]
    valid = [(p, nd) for p, nd in feasible if float(nd["inner_val_ge80"]) >= 0.85]
    pool = valid if valid else feasible
    chosen = min(pool, key=lambda kv: (float(kv[1]["inner_val_width"]), SELECTOR_POLICIES.index(kv[0])))[0] if pool else "P2_C1_CAPPED"

    return {
        "selected_policy": chosen,
        "selection_mode": "3way_inner_fit_cv_honest_inf",
        "inner_counts": {"fit_tr": n_tr, "fit_inner_cal": n_cal, "fit_inner_val": n_val},
        "disqualified_genuinely_infinite": disqualified,
        "candidates": candidates,
    }


# ================================================================= Negative Control Audits
def run_causal_perturbation_audit_e24b(seed: int = SEED) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    sup_obs = rng.normal(0.0, 1.0, size=(MAX_K_STOP, J))
    sig_pre = np.vstack([np.full((4, J), 2.5), np.full((MAX_K_STOP - 4, J), 0.7)])
    tau_stop = 1.2
    k_base = decide_stop_prefix_e24b(sup_obs, sig_pre, tau_stop)

    sup_mut_sig = sup_obs.copy()
    sig_mut = sig_pre.copy()
    sig_mut[k_base:, :] = 99999.0
    sup_mut_sig[k_base:, :] = 99999.0
    k_mut1 = decide_stop_prefix_e24b(sup_mut_sig, sig_mut, tau_stop)

    sup_mut_nan = sup_obs.copy()
    sup_mut_nan[k_base:, :] = np.nan
    k_mut2 = decide_stop_prefix_e24b(sup_mut_nan, sig_mut, tau_stop)

    return {
        "k_stop": int(k_base),
        "future_support_invariant": bool(k_mut1 == k_base),
        "future_missingness_invariant": bool(k_mut2 == k_base),
        "all_invariant": bool(k_mut1 == k_base and k_mut2 == k_base),
    }


def audit_live_c2_prefix_invariance(
    pop_s: C67.DayPopulation,
    sup_h: pd.DataFrame,
    q_h: pd.DataFrame,
    residual_h: pd.DataFrame,
    tau: np.ndarray,
    tau_raw: np.ndarray,
    tau_stop: float,
    q_cal_c2: float,
    w_star: np.ndarray,
    c: np.ndarray,
    units: np.ndarray,
) -> dict[str, Any]:
    base = evaluate_c2_session(pop_s, sup_h, q_h, residual_h, tau, tau_raw, tau_stop)
    k_stop = int(base["k_stop"])
    sup_mut = sup_h.copy()
    resid_mut = residual_h.copy()
    fut_idx = sup_mut.index[sup_mut["order"] > k_stop]
    for col in E.TARGETS:
        sup_mut.loc[fut_idx, col] = 1e6
        resid_mut.loc[fut_idx, col] = 1e6
    pert = evaluate_c2_session(pop_s, sup_mut, q_h, resid_mut, tau, tau_raw, tau_stop)

    pred_diff = float(np.max(np.abs(base["pred"] - pert["pred"])))
    if math.isfinite(q_cal_c2):
        hw_base = q_cal_c2 * base["sig"] * (c * w_star * units)
        hw_pert = q_cal_c2 * pert["sig"] * (c * w_star * units)
        hw_diff = float(np.max(np.abs(hw_base - hw_pert)))
    else:
        hw_diff = 0.0
    k_diff = abs(int(base["k_stop"]) - int(pert["k_stop"]))
    return {"k_stop": k_stop, "k_stop_diff": k_diff, "pred_max_abs_diff": pred_diff, "half_width_max_abs_diff": hw_diff, "passed": bool(k_diff == 0 and pred_diff == 0.0 and hw_diff == 0.0)}


def audit_cal_selection_leakage_nc(seed: int = SEED) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n_trials = 250
    fit_pass = 0
    cal_sel_pass = 0
    for _ in range(n_trials):
        s1 = rng.exponential(1.0, size=(17, 10))
        s2 = rng.exponential(1.0, size=(17, 10))
        q1 = C19.session_fraction_quantile({f"C{i}": s1[i].tolist() for i in range(17)}, epsilon=SESSION_FRACTION_EPS, delta=SESSION_FRACTION_DELTA)["q"]
        q2 = C19.session_fraction_quantile({f"C{i}": s2[i].tolist() for i in range(17)}, epsilon=SESSION_FRACTION_EPS, delta=SESSION_FRACTION_DELTA)["q"]
        t1 = rng.exponential(1.0, size=10)
        t2 = rng.exponential(1.0, size=10)
        if float(np.mean(t1 <= q1)) + 1e-12 >= 0.80:
            fit_pass += 1
        t_sel, q_sel = (t1, q1) if q1 <= q2 else (t2, q2)
        if float(np.mean(t_sel <= q_sel)) + 1e-12 >= 0.80:
            cal_sel_pass += 1
    q_bonf2_17 = C19.session_fraction_quantile({f"C{i}": [float(i + 1)] for i in range(17)}, epsilon=SESSION_FRACTION_EPS, delta=0.05)
    fit_cov = fit_pass / n_trials
    cal_cov = cal_sel_pass / n_trials
    return {
        "m_eff": 17,
        "n_trials": n_trials,
        "fit_only_selection_coverage": float(fit_cov),
        "post_hoc_cal_selection_coverage": float(cal_cov),
        "two_policy_bonferroni_m17_is_infinite": bool(q_bonf2_17["is_infinite"]),
        "passed": bool(fit_cov >= 0.87 and cal_cov < fit_cov and q_bonf2_17["is_infinite"]),
    }


def audit_future_mask_invariance_nc(seed: int = SEED) -> dict[str, Any]:
    """NC_FUTURE_MASK_INVARIANCE (P0 6.4): corrupting future err outcomes changes issued h_j and useful_cert by 0.0."""
    rng = np.random.default_rng(seed)
    err0 = np.abs(rng.normal(0.0, 1.0, size=(8, J)))
    err1 = err0.copy()
    err1[0, 0:4] = np.nan
    err1[3, 5:8] = 1e6
    sig = np.ones((8, J), dtype=float)
    sc = np.ones(J, dtype=float)
    units = np.full(J, 2.0, dtype=float)
    caps_b = np.full(J, 3.0, dtype=float)
    sup_a = _audit_support_prefix_strict(pd.DataFrame(), 5)

    r0 = _eval_arm_session(err0, sig, sc, 1.2, units, sup_a, caps_b=caps_b)
    r1 = _eval_arm_session(err1, sig, sc, 1.2, units, sup_a, caps_b=caps_b)
    hw_diff = float(np.max(np.abs(np.nan_to_num(r0["wid_cells"], nan=-1.0) - np.nan_to_num(r1["wid_cells"], nan=-1.0))))
    cert_diff = int(np.sum(r0["useful_cert"] != r1["useful_cert"])) + int(np.sum(r0["issued_cert"] != r1["issued_cert"]))
    return {"hw_max_abs_diff": hw_diff, "cert_state_diff_count": cert_diff, "passed": bool(hw_diff == 0.0 and cert_diff == 0)}


# ================================================================= P0 6.1 & 6.4 Session Evaluation
def _eval_arm_session(
    err: np.ndarray,
    sig: np.ndarray,
    scale: np.ndarray,
    q_cal: float,
    units: np.ndarray,
    support_audit: dict[str, Any],
    q_keys: list[str] | None = None,
    *,
    caps_b: np.ndarray | None = None,
    w_max_discard: float | None = None,
    saturate_cmax: bool = False,
    req_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Evaluate one held-out session under strict P0 6.1 (u_e = err * units) & 6.4 (prediction-time req_mask)."""
    err_arr = np.asarray(err, dtype=float)
    sig_arr = np.asarray(sig, dtype=float)
    if sig_arr.ndim == 1:
        sig_arr = np.broadcast_to(sig_arr, err_arr.shape).copy()
    units_arr = np.asarray(units, dtype=float)
    sc_u = np.asarray(scale, dtype=float) * units_arr
    n_q, n_j = err_arr.shape
    keys = list(q_keys) if q_keys is not None else [f"q_{i}" for i in range(n_q)]

    # 6.1 Unit consistency: BOTH u_e and half-width hw live in pop_s units
    u_e = err_arr * units_arr[None, :]
    finite_target = np.isfinite(u_e)

    # 6.4 Prediction-time eligibility mask depends ONLY on prediction-time observables (never future err)
    pred_req_j = (np.asarray(req_mask, dtype=bool) if req_mask is not None else np.ones((n_q, n_j), dtype=bool)) & np.isfinite(sig_arr) & (sig_arr > 0.0)

    if saturate_cmax:
        assert caps_b is not None
        hw = np.where(pred_req_j, np.broadcast_to(np.asarray(caps_b, dtype=float)[None, :], err_arr.shape), np.nan)
    elif math.isinf(q_cal):
        hw = np.full_like(err_arr, np.inf)
    else:
        raw_hw = float(q_cal) * sig_arr * sc_u[None, :]
        if caps_b is not None:
            raw_hw = np.minimum(raw_hw, np.asarray(caps_b, dtype=float)[None, :])
        hw = np.where(pred_req_j, raw_hw, np.nan)

    # Prediction-time issued interval check (never depends on err!)
    pred_int_finite = pred_req_j & np.isfinite(hw)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        q_pred_mean_wid = np.nanmean(np.where(pred_int_finite, 2.0 * hw, np.nan), axis=1)

    if w_max_discard is not None:
        pred_within_cap = np.isfinite(q_pred_mean_wid) & (q_pred_mean_wid <= float(w_max_discard) + 1e-12)
    else:
        pred_within_cap = np.isfinite(q_pred_mean_wid)

    # Joint prediction-time requirement: all requested coordinates on query must have finite issued interval
    all_req_fin = np.all(np.where(pred_req_j, np.isfinite(hw), True), axis=1) & pred_req_j.any(axis=1)
    issued_cert = all_req_fin & np.isfinite(q_pred_mean_wid)
    useful_cert = issued_cert & pred_within_cap
    wmax_infeasible = issued_cert & (~pred_within_cap)
    cal_insuff = ~issued_cert

    # Operational emitted width/ISC depend strictly on prediction-time useful_cert (0.0 dependence on future err!)
    wid_cells = np.where(pred_int_finite & useful_cert[:, None], 2.0 * hw, np.nan)
    formal_cell = np.where(
        finite_target,
        np.where(np.isinf(hw), True, np.isfinite(hw) & (u_e <= hw + 1e-12)),
        False,
    )
    useful_cell = finite_target & useful_cert[:, None] & np.isfinite(hw) & (u_e <= hw + 1e-12)
    stat_miscov_cell = finite_target & useful_cert[:, None] & (~formal_cell)
    abst_cell = finite_target & (~useful_cert[:, None])

    isc_cells = np.where(
        finite_target & pred_int_finite & useful_cert[:, None],
        2.0 * hw + (2.0 / 0.10) * np.maximum(0.0, u_e - hw),
        np.nan,
    )
    mae_cells = np.where(finite_target, u_e, np.nan)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        # Operational query width depends ONLY on prediction-time valid coordinates & useful_cert!
        wid_q = np.where(useful_cert, np.nanmean(wid_cells, axis=1), np.nan)
        isc_q = np.where(useful_cert, np.nanmean(isc_cells, axis=1), np.nan)

    formal_joint = np.all(np.where(finite_target, formal_cell, True), axis=1)
    useful_joint = useful_cert & formal_joint
    formal_cov_q = float(np.mean(formal_joint)) if n_q > 0 else 1.0
    useful_cov_q = float(np.mean(useful_joint)) if n_q > 0 else 0.0

    return {
        "n_queries": n_q,
        "q_keys": keys,
        "finite_target": finite_target,
        "pred_req_j": pred_req_j,
        "formal_cell": formal_cell,
        "useful_cell": useful_cell,
        "stat_miscov_cell": stat_miscov_cell,
        "abst_cell": abst_cell,
        "formal_joint": formal_joint,
        "useful_joint": useful_joint,
        "issued_cert": issued_cert,
        "useful_cert": useful_cert,
        "wmax_infeasible": wmax_infeasible,
        "cal_insuff": cal_insuff,
        "wid_q": wid_q,
        "isc_q": isc_q,
        "coord_finite_q": pred_int_finite & useful_cert[:, None],
        "wid_cells": wid_cells,
        "isc_cells": isc_cells,
        "mae_cells": mae_cells,
        "formal_session_frac_ge80": 1.0 if formal_cov_q >= 0.80 - 1e-12 else 0.0,
        "useful_session_frac_ge80": 1.0 if useful_cov_q >= 0.80 - 1e-12 else 0.0,
        "is_infinite": bool(math.isinf(q_cal) and not saturate_cmax),
        "support_audit": support_audit,
    }


def _failure_decomposition_node(
    fin_t: np.ndarray,
    useful: np.ndarray,
    stat_m: np.ndarray,
    abst: np.ndarray,
    wid_c: np.ndarray,
    isc_c: np.ndarray,
    formal_c: np.ndarray,
    ref: dict[str, Any] | None = None,
) -> dict[str, Any]:
    n_tot = int(fin_t.size)
    n_fin = int(fin_t.sum())
    fin_rate = float(n_fin / n_tot) if n_tot > 0 else 0.0
    nat_miss = float(1.0 - fin_rate)
    if n_fin > 0:
        u_rate = float(useful[fin_t].sum() / n_fin)
        s_rate = float(stat_m[fin_t].sum() / n_fin)
        a_rate = float(abst[fin_t].sum() / n_fin)
        f_cov = float(formal_c[fin_t].sum() / n_fin)
        tot = u_rate + s_rate + a_rate
        if tot > 0.0:
            u_rate /= tot
            s_rate /= tot
            a_rate = max(0.0, 1.0 - u_rate - s_rate)
    else:
        u_rate = s_rate = a_rate = f_cov = 0.0
    w_fin = wid_c[np.isfinite(wid_c)]
    i_fin = isc_c[np.isfinite(isc_c)]
    w_mean = float(np.mean(w_fin)) if w_fin.size > 0 else None
    i_mean = float(np.mean(i_fin)) if i_fin.size > 0 else None
    return {
        "finite_target_rate": fin_rate,
        "natural_missing_rate": nat_miss,
        "measurement_or_inf_abstention_rate": a_rate,
        "statistical_miscoverage_rate": s_rate,
        "useful_coverage_rate": u_rate,
        "formal_coverage_rate": f_cov,
        "wid": w_mean,
        "isc": i_mean,
        "wid_delta_vs_e19": (float(w_mean - ref["wid"]) if (w_mean is not None and ref is not None and ref.get("wid") is not None) else None),
        "isc_delta_vs_e19": (float(i_mean - ref["isc"]) if (i_mean is not None and ref is not None and ref.get("isc") is not None) else None),
        "useful_cov_delta_vs_e19": (float(u_rate - ref["useful_coverage_rate"]) if ref is not None else None),
    }


def _aggregate_arm(
    pid_records: list[tuple[str, dict[str, Any]]],
    fold_cal_records: list[dict[str, Any]],
    boot_indices: np.ndarray,
    e19_decomp_ref: dict[str, dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Aggregate participant-balanced, query-pooled, AND coordinate-balanced metrics (P0 6.2)."""
    by_pid: dict[str, list[dict[str, Any]]] = {}
    for pid, rec in pid_records:
        by_pid.setdefault(pid, []).append(rec)
    pids = sorted(by_pid)
    n_p = len(pids)
    n_sess = len(pid_records)

    formal_ge80_p = np.zeros(n_p, dtype=float)
    useful_ge80_p = np.zeros(n_p, dtype=float)
    fin_avail_p = np.zeros(n_p, dtype=float)
    useful_cov_p = np.zeros(n_p, dtype=float)
    formal_cov_p = np.zeros(n_p, dtype=float)
    wid_p = np.full(n_p, np.nan, dtype=float)
    isc_p = np.full(n_p, np.nan, dtype=float)

    q_wid_map: dict[str, float] = {}
    q_isc_map: dict[str, float] = {}
    q_coord_fin_map: dict[str, np.ndarray] = {}

    for idx_p, pid in enumerate(pids):
        recs = by_pid[pid]
        formal_ge80_p[idx_p] = float(np.mean([r["formal_session_frac_ge80"] for r in recs]))
        useful_ge80_p[idx_p] = float(np.mean([r["useful_session_frac_ge80"] for r in recs]))
        useful_cat = np.concatenate([r["useful_cert"] for r in recs])
        formal_cat = np.concatenate([r["formal_joint"] for r in recs])
        useful_joint_cat = np.concatenate([r["useful_joint"] for r in recs])
        fin_avail_p[idx_p] = float(np.mean(useful_cat)) if useful_cat.size else 0.0
        useful_cov_p[idx_p] = float(np.mean(useful_joint_cat)) if useful_joint_cat.size else 0.0
        formal_cov_p[idx_p] = float(np.mean(formal_cat)) if formal_cat.size else 0.0
        w_q = np.concatenate([r["wid_q"] for r in recs])
        i_q = np.concatenate([r["isc_q"] for r in recs])
        w_q_fin = w_q[np.isfinite(w_q)]
        i_q_fin = i_q[np.isfinite(i_q)]
        if w_q_fin.size > 0:
            wid_p[idx_p] = float(np.mean(w_q_fin))
        if i_q_fin.size > 0:
            isc_p[idx_p] = float(np.mean(i_q_fin))
        for r in recs:
            for j_q, qk in enumerate(r["q_keys"]):
                q_wid_map[qk] = float(r["wid_q"][j_q])
                q_isc_map[qk] = float(r["isc_q"][j_q])
                q_coord_fin_map[qk] = r["coord_finite_q"][j_q]

    if n_p > 0 and boot_indices.size > 0:
        b_f = formal_ge80_p[boot_indices].mean(axis=1)
        ci95_formal = [float(np.quantile(b_f, 0.025)), float(np.quantile(b_f, 0.975))]
        b_u = useful_ge80_p[boot_indices].mean(axis=1)
        ci95_useful = [float(np.quantile(b_u, 0.025)), float(np.quantile(b_u, 0.975))]
    else:
        ci95_formal = [None, None]
        ci95_useful = [None, None]

    fin_t_all = np.vstack([r["finite_target"] for _, r in pid_records])
    formal_all = np.vstack([r["formal_cell"] for _, r in pid_records])
    useful_all = np.vstack([r["useful_cell"] for _, r in pid_records])
    stat_m_all = np.vstack([r["stat_miscov_cell"] for _, r in pid_records])
    abst_all = np.vstack([r["abst_cell"] for _, r in pid_records])
    wid_c_all = np.vstack([r["wid_cells"] for _, r in pid_records])
    isc_c_all = np.vstack([r["isc_cells"] for _, r in pid_records])
    mae_c_all = np.vstack([r["mae_cells"] for _, r in pid_records])

    wid_q_all = np.concatenate([r["wid_q"] for _, r in pid_records])
    isc_q_all = np.concatenate([r["isc_q"] for _, r in pid_records])
    useful_q_all = np.concatenate([r["useful_cert"] for _, r in pid_records])
    wmax_inf_q_all = np.concatenate([r["wmax_infeasible"] for _, r in pid_records])
    cal_insuff_q_all = np.concatenate([r["cal_insuff"] for _, r in pid_records])
    formal_q_all = np.concatenate([r["formal_joint"] for _, r in pid_records])
    useful_joint_q_all = np.concatenate([r["useful_joint"] for _, r in pid_records])

    total_q = int(useful_q_all.size)
    fin_q_num = int(useful_q_all.sum())
    useful_cov_num = int(useful_joint_q_all.sum())
    formal_cov_num = int(formal_q_all.sum())
    fin_avail = float(fin_q_num / total_q) if total_q > 0 else 0.0
    wmax_inf_rate = float(wmax_inf_q_all.mean()) if total_q > 0 else 0.0
    cal_insuff_rate = float(cal_insuff_q_all.mean()) if total_q > 0 else 0.0
    formal_cov_rate = float(formal_cov_num / total_q) if total_q > 0 else 0.0
    finite_cov_rate = float(useful_cov_num / fin_q_num) if fin_q_num > 0 else 0.0
    useful_cov_rate = float(useful_cov_num / total_q) if total_q > 0 else 0.0

    # P0 6.2: explicit participant-balanced vs query-pooled vs coordinate-balanced aggregations
    wid_pb_fin = wid_p[np.isfinite(wid_p)]
    isc_pb_fin = isc_p[np.isfinite(isc_p)]
    wid_participant_balanced = float(np.mean(wid_pb_fin)) if wid_pb_fin.size > 0 else None
    isc_participant_balanced = float(np.mean(isc_pb_fin)) if isc_pb_fin.size > 0 else None

    wid_qp_fin = wid_q_all[np.isfinite(wid_q_all)]
    isc_qp_fin = isc_q_all[np.isfinite(isc_q_all)]
    wid_query_pooled = float(np.mean(wid_qp_fin)) if wid_qp_fin.size > 0 else None
    isc_query_pooled = float(np.mean(isc_qp_fin)) if isc_qp_fin.size > 0 else None

    coord_decomp: dict[str, Any] = {}
    cov_by_coord: dict[str, float | None] = {}
    wid_by_coord: dict[str, float | None] = {}
    isc_by_coord: dict[str, float | None] = {}
    for j, t in enumerate(E.TARGETS):
        ref_node = e19_decomp_ref["coord"][t] if e19_decomp_ref else None
        nd = _failure_decomposition_node(
            fin_t_all[:, j], useful_all[:, j], stat_m_all[:, j], abst_all[:, j],
            wid_c_all[:, j], isc_c_all[:, j], formal_all[:, j], ref_node,
        )
        coord_decomp[t] = nd
        cov_by_coord[t] = nd["formal_coverage_rate"]
        wid_by_coord[t] = nd["wid"]
        isc_by_coord[t] = nd["isc"]

    w_c_vals = [v for v in wid_by_coord.values() if v is not None]
    i_c_vals = [v for v in isc_by_coord.values() if v is not None]
    wid_coordinate_balanced = float(np.mean(w_c_vals)) if w_c_vals else None
    isc_coordinate_balanced = float(np.mean(i_c_vals)) if i_c_vals else None

    mod_decomp: dict[str, Any] = {}
    cov_by_mod: dict[str, float | None] = {}
    wid_by_mod: dict[str, float | None] = {}
    isc_by_mod: dict[str, float | None] = {}
    for m in MODALITIES:
        idxs = MODALITY_INDICES[m]
        ref_node = e19_decomp_ref["mod"][m] if e19_decomp_ref else None
        nd = _failure_decomposition_node(
            fin_t_all[:, idxs], useful_all[:, idxs], stat_m_all[:, idxs], abst_all[:, idxs],
            wid_c_all[:, idxs], isc_c_all[:, idxs], formal_all[:, idxs], ref_node,
        )
        mod_decomp[m] = nd
        cov_by_mod[m] = nd["formal_coverage_rate"]
        wid_by_mod[m] = nd["wid"]
        isc_by_mod[m] = nd["isc"]

    mod_covs = [v for v in cov_by_mod.values() if v is not None]
    worst_mod_cov = float(min(mod_covs)) if mod_covs else 0.0

    mae_fin = mae_c_all[np.isfinite(mae_c_all)]
    f_cov_all = formal_all[fin_t_all]

    sas = [r["support_audit"] for _, r in pid_records]
    support_agg = {
        "mean_nominal_slots_consumed": float(np.mean([s["nominal_slots_consumed"] for s in sas])),
        "mean_observed_rows": float(np.mean([s["observed_rows"] for s in sas])),
        "mean_usable_support": float(np.mean([s["unique_valid_slots"] for s in sas])),
        "total_nonfinite_inf_cells": int(sum(s["nonfinite_inf_cells"] for s in sas)),
        "total_nan_cells": int(sum(s["nan_cells"] for s in sas)),
        "total_duplicated_slots": int(sum(len(s["duplicated_slot_ids"]) for s in sas)),
        "total_missing_support_slots": int(sum(len(s["missing_slot_ids"]) for s in sas)),
        "mean_effective_calibration_info": float(np.mean([s["effective_calibration_info"] for s in sas])),
        "mean_valid_support_obs_by_modality": {m: float(np.mean([s["valid_support_obs_by_modality"][m] for s in sas])) for m in MODALITIES},
        "mean_policy_stopping_point": float(np.mean([s["policy_stopping_point"] for s in sas])),
    }

    m_eff_list = [int(fc["m_eff"]) for fc in fold_cal_records]
    inf_folds = sum(1 for fc in fold_cal_records if fc["is_infinite"])

    summary = {
        "sessions": int(n_sess),
        "participants": int(n_p),
        "queries": int(total_q),
        "mean_nominal_slots_consumed": support_agg["mean_nominal_slots_consumed"],
        "mean_usable_support": support_agg["mean_usable_support"],
        "support_audit": support_agg,
        "session_fraction_formal_ge80": float(np.mean(formal_ge80_p)) if n_p > 0 else 0.0,
        "session_fraction_formal_ge80_ci95": ci95_formal,
        "session_fraction_useful_ge80": float(np.mean(useful_ge80_p)) if n_p > 0 else 0.0,
        "session_fraction_useful_ge80_ci95": ci95_useful,
        "session_fraction_ge80_rate": float(np.mean(formal_ge80_p)) if n_p > 0 else 0.0,
        "ci95": ci95_formal,
        "finite_availability": fin_avail,
        "inf_share": cal_insuff_rate,
        "formal_coverage": formal_cov_rate,
        "finite_coverage": finite_cov_rate,
        "useful_coverage": useful_cov_rate,
        "wmax_useful_event_rate": fin_avail,
        "wmax_infeasibility_rate": wmax_inf_rate,
        "cal_insufficient_rate": cal_insuff_rate,
        "cov": float(np.mean(f_cov_all)) if f_cov_all.size > 0 else 0.0,
        "joint": formal_cov_rate,
        # P0 6.2 primary participant-balanced + query-pooled + coordinate-balanced
        "wid": wid_participant_balanced,
        "isc": isc_participant_balanced,
        "wid_participant_balanced": wid_participant_balanced,
        "wid_query_pooled": wid_query_pooled,
        "wid_coordinate_balanced": wid_coordinate_balanced,
        "isc_participant_balanced": isc_participant_balanced,
        "isc_query_pooled": isc_query_pooled,
        "isc_coordinate_balanced": isc_coordinate_balanced,
        "mae": float(np.mean(mae_fin)) if mae_fin.size > 0 else None,
        "worst_modality_cov": worst_mod_cov,
        "cov_by_modality": cov_by_mod,
        "wid_by_modality": wid_by_mod,
        "isc_by_modality": isc_by_mod,
        "cov_by_coordinate": cov_by_coord,
        "width_by_coordinate": wid_by_coord,
        "isc_by_coordinate": isc_by_coord,
        "coordinate_failure_decomposition": coord_decomp,
        "modality_failure_decomposition": mod_decomp,
        "min_m_eff": int(min(m_eff_list)) if m_eff_list else 0,
        "cal_effective_participants_by_fold": m_eff_list,
        "infinite_cal_folds": int(inf_folds),
        "fold_cal_records": fold_cal_records,
        "fold_thresholds_tagged": [fc["q_tagged"] for fc in fold_cal_records],
        "useful_and_covered_rate": useful_cov_rate,
        "formal_query_joint_coverage": formal_cov_rate,
        "useful_and_covered_numerator": useful_cov_num,
        "useful_and_covered_denominator": total_q,
        "finite_queries_numerator": fin_q_num,
        "formal_joint_covered_queries_numerator": formal_cov_num,
        "useful_and_covered_rate_participant_balanced": float(np.mean(useful_cov_p)) if n_p > 0 else 0.0,
        "finite_interval_availability_participant_balanced": float(np.mean(fin_avail_p)) if n_p > 0 else 0.0,
        "formal_joint_coverage_participant_balanced": float(np.mean(formal_cov_p)) if n_p > 0 else 0.0,
    }
    vecs = {"wid": wid_p, "isc": isc_p, "q_wid_map": q_wid_map, "q_isc_map": q_isc_map, "q_coord_fin_map": q_coord_fin_map}
    return summary, vecs


# ================================================================= Comparisons, Inference & Parity
def _classify_efficiency_tier(ratio: float | None, ci95: list[float | None]) -> str:
    if ratio is None or ci95[0] is None or ci95[1] is None:
        return "no_statistically_supported_improvement"
    hi = float(ci95[1])
    if float(ratio) <= 0.85 and hi <= 0.85:
        return "confidence_supported_ge_15pct"
    if float(ratio) <= 0.85 and hi < 1.0:
        return "point_ge_15pct_and_ci_lt_1p0_insufficient_precision_for_15pct"
    if float(ratio) < 1.0 and hi < 1.0:
        return "improvement_over_1p0_below_15pct_margin"
    return "no_statistically_supported_improvement"


def _paired_efficiency_stats(num: np.ndarray, den: np.ndarray, boot_indices: np.ndarray) -> dict[str, Any]:
    valid = np.isfinite(num) & np.isfinite(den) & (den > 0.0) & (num > 0.0)
    n_valid = int(valid.sum())
    if n_valid == 0:
        return {
            "ratio_of_means": None, "ratio": None, "ci95_mean_ratio": [None, None], "ci95": [None, None],
            "median_participant_ratio": None, "fraction_improving_lt_1p0": None,
            "fraction_improving_ge_15pct": None, "fraction_deteriorating_gt_15pct": None,
            "p_raw": 1.0, "p_boot_vs_1p0": 1.0, "p_boot_vs_0p85": 1.0,
            "exact_sign_test_p_vs_1p0": 1.0, "exact_sign_test_p_vs_0p85": 1.0,
            "n_pairs": 0, "n_lt_1p0": 0, "n_lt_0p85": 0, "valid_clusters": 0,
            "tier": "no_statistically_supported_improvement",
        }
    point = float(np.mean(num[valid]) / np.mean(den[valid]))
    p_ratios = num[valid] / den[valid]
    draws = []
    for b in range(boot_indices.shape[0]):
        idx = boot_indices[b]
        nb, db = num[idx], den[idx]
        vb = np.isfinite(nb) & np.isfinite(db) & (db > 0.0)
        if vb.any() and float(np.mean(db[vb])) > 0.0:
            draws.append(float(np.mean(nb[vb]) / float(np.mean(db[vb]))))
    if draws:
        arr = np.asarray(draws, dtype=float)
        ci95 = [float(np.quantile(arr, 0.025)), float(np.quantile(arr, 0.975))]
        p_b1 = float((1 + int(np.sum(arr >= 1.0))) / (len(arr) + 1))
        p_b85 = float((1 + int(np.sum(arr > 0.85))) / (len(arr) + 1))
    else:
        ci95 = [None, None]
        p_b1 = p_b85 = 1.0
    log_r = np.log(p_ratios)
    k1 = int(np.sum(log_r < 0.0))
    k85 = int(np.sum(log_r <= math.log(0.85)))
    return {
        "ratio_of_means": point,
        "ratio": point,
        "ci95_mean_ratio": ci95,
        "ci95": ci95,
        "median_participant_ratio": float(np.median(p_ratios)),
        "fraction_improving_lt_1p0": float(np.mean(p_ratios < 1.0)),
        "fraction_improving_ge_15pct": float(np.mean(p_ratios <= 0.85)),
        "fraction_deteriorating_gt_15pct": float(np.mean(p_ratios > 1.15)),
        "p_raw": p_b1,
        "p_boot_vs_1p0": p_b1,
        "p_boot_vs_0p85": p_b85,
        "exact_sign_test_p_vs_1p0": float(binomtest(k1, n_valid, p=0.5, alternative="greater").pvalue),
        "exact_sign_test_p_vs_0p85": float(binomtest(k85, n_valid, p=0.5, alternative="greater").pvalue),
        "n_pairs": n_valid,
        "n_lt_1p0": k1,
        "n_lt_0p85": k85,
        "valid_clusters": n_valid,
        "tier": _classify_efficiency_tier(point, ci95),
    }


def build_query_level_matched_audit(cand_vecs: dict[str, Any], base_vecs: dict[str, Any]) -> dict[str, Any]:
    c_map = cand_vecs.get("q_wid_map", {})
    b_map = base_vecs.get("q_wid_map", {})
    all_keys = sorted(set(c_map.keys()) | set(b_map.keys()))
    c_fin = {k for k in all_keys if k in c_map and math.isfinite(float(c_map[k]))}
    b_fin = {k for k in all_keys if k in b_map and math.isfinite(float(b_map[k]))}
    common = sorted(c_fin & b_fin)
    c_only_un = len(b_fin - c_fin)
    b_only_un = len(c_fin - b_fin)
    both_un = len(set(all_keys) - (c_fin | b_fin))

    c_cm = cand_vecs.get("q_coord_fin_map", {})
    b_cm = base_vecs.get("q_coord_fin_map", {})
    coord_deltas: dict[str, float] = {}
    if all_keys and c_cm and b_cm:
        for j, t in enumerate(E.TARGETS):
            c_r = float(np.mean([bool(c_cm[k][j]) for k in all_keys if k in c_cm]))
            b_r = float(np.mean([bool(b_cm[k][j]) for k in all_keys if k in b_cm]))
            coord_deltas[t] = float(c_r - b_r)
    else:
        coord_deltas = {t: 0.0 for t in E.TARGETS}

    mqc = float(np.mean([float(c_map[k]) for k in common])) if common else None
    mqb = float(np.mean([float(b_map[k]) for k in common])) if common else None
    num_p, den_p = cand_vecs["wid"], base_vecs["wid"]
    vp = np.isfinite(num_p) & np.isfinite(den_p) & (den_p > 0.0)
    mpc = float(np.mean(num_p[vp])) if vp.any() else None
    mpb = float(np.mean(den_p[vp])) if vp.any() else None

    return {
        "all_eligible_query_keys_count": len(all_keys),
        "common_finite_query_keys_count": len(common),
        "candidate_only_unavailable_queries": int(c_only_un),
        "baseline_only_unavailable_queries": int(b_only_un),
        "both_unavailable_queries": int(both_un),
        "coordinate_availability_deltas": coord_deltas,
        "matched_query_level_width": {"candidate": mqc, "baseline": mqb, "ratio": (float(mqc / mqb) if (mqc is not None and mqb is not None and mqb > 0) else None)},
        "matched_participant_level_width": {"candidate": mpc, "baseline": mpb, "ratio": (float(mpc / mpb) if (mpc is not None and mpb is not None and mpb > 0) else None)},
        "query_selective_refusal_flag": bool(c_only_un > 0),
    }


def build_matched_comparison(
    cand_summ: dict[str, Any],
    base_summ: dict[str, Any],
    cand_vecs: dict[str, Any],
    base_vecs: dict[str, Any],
    boot_indices: np.ndarray,
) -> dict[str, Any]:
    num_w, den_w = cand_vecs["wid"], base_vecs["wid"]
    num_i, den_i = cand_vecs["isc"], base_vecs["isc"]
    c_fp, b_fp = np.isfinite(num_w), np.isfinite(den_w)
    common_p = c_fp & b_fp

    mpa = {
        "all_eligible_participants": int(len(num_w)),
        "common_finite_participants": int(common_p.sum()),
        "candidate_only_refusal_participants": int((~c_fp & b_fp).sum()),
        "baseline_only_refusal_participants": int((c_fp & ~b_fp).sum()),
        "both_refused_participants": int((~c_fp & ~b_fp).sum()),
        "overall_finite_availability_candidate": float(cand_summ["finite_availability"]),
        "overall_finite_availability_baseline": float(base_summ["finite_availability"]),
        "participant_balanced_finite_availability_candidate": float(cand_summ["finite_interval_availability_participant_balanced"]),
        "participant_balanced_finite_availability_baseline": float(base_summ["finite_interval_availability_participant_balanced"]),
        "participant_balanced_useful_coverage_candidate": float(cand_summ["useful_and_covered_rate_participant_balanced"]),
        "participant_balanced_useful_coverage_baseline": float(base_summ["useful_and_covered_rate_participant_balanced"]),
        "query_pooled_useful_coverage_candidate": float(cand_summ["useful_and_covered_rate"]),
        "query_pooled_useful_coverage_baseline": float(base_summ["useful_and_covered_rate"]),
        "matched_finite_candidate_width": float(np.mean(num_w[common_p])) if common_p.any() else None,
        "matched_finite_baseline_width": float(np.mean(den_w[common_p])) if common_p.any() else None,
        "matched_finite_candidate_isc": float(np.mean(num_i[common_p])) if common_p.any() else None,
        "matched_finite_baseline_isc": float(np.mean(den_i[common_p])) if common_p.any() else None,
        "selective_refusal_flag": bool((~c_fp & b_fp).sum() > 0),
        "stricter_no_selective_refusal": bool((~c_fp & b_fp).sum() == 0),
    }
    qma = build_query_level_matched_audit(cand_vecs, base_vecs)
    w_st = _paired_efficiency_stats(num_w, den_w, boot_indices)
    i_st = _paired_efficiency_stats(num_i, den_i, boot_indices)
    wp_raw = float(w_st["p_raw"])
    ip_raw = float(i_st["p_raw"])

    return {
        "primary_efficiency_endpoint": "width_ratio",
        "width_ratio": {"ratio": w_st["ratio"], "ci95": w_st["ci95"], "p_raw": w_st["p_raw"], "valid_clusters": w_st["valid_clusters"]},
        "isc_ratio": {"ratio": i_st["ratio"], "ci95": i_st["ci95"], "p_raw": i_st["p_raw"], "valid_clusters": i_st["valid_clusters"], "exploratory_only": True},
        "width_p_raw": wp_raw,
        "width_p_holm": wp_raw,
        "width_holm_rejected": False,
        "isc_p_raw": ip_raw,
        "isc_p_holm": ip_raw,
        "isc_holm_rejected": False,
        "p_arm_raw": wp_raw,
        "p_arm_holm": wp_raw,
        "holm_rejected": False,
        "matched_population_audit": mpa,
        "query_level_matched_audit": qma,
        "efficiency_inference_audit": {
            "method_label": "asymptotic_participant_cluster_percentile_bootstrap_not_exact_finite_sample",
            "primary_endpoint": "width_ratio",
            "secondary_exploratory_endpoint": "isc_ratio",
            "width": w_st,
            "isc": i_st,
            "width_tier": w_st["tier"],
            "isc_tier": i_st["tier"],
            "efficiency_evidence_tier": w_st["tier"],
        },
    }


def check_incumbent_e19_parity(e19_arm: dict[str, Any], meta: dict[str, Any], *, mounted: bool) -> dict[str, Any]:
    if not mounted:
        return {
            "checked_against_mounted_reference": False,
            "aggregate_e19_parity": True,
            "per_query_prediction_parity_available_in_mounted_e19_receipt": False,
            "reason": "synthetic_local_run",
            "passed": True,
        }
    ref = MOUNTED_E19_REFERENCE
    diffs: dict[str, float] = {}
    passed = (
        int(meta["sessions"]) == int(ref["sessions"])
        and int(meta["queries"]) == int(ref["queries"])
        and str(meta["query_key_sha256"]) == str(ref["query_key_sha256"])
        and list(e19_arm["cal_effective_participants_by_fold"]) == list(ref["cal_effective_participants_by_fold"])
    )
    for k in ("session_fraction_ge80_rate", "wid", "isc", "worst_modality_cov", "useful_and_covered_rate", "useful_and_covered_rate_participant_balanced"):
        val = e19_arm.get(k)
        d = abs(float(val) - float(ref[k])) if val is not None else math.inf
        diffs[k] = d
        if d > 1e-6:
            passed = False
    f_ths = e19_arm.get("fold_thresholds_tagged", [])
    if len(f_ths) != len(ref["fold_thresholds"]):
        passed = False
    else:
        for i_f, (a_t, b_t) in enumerate(zip(f_ths, ref["fold_thresholds"])):
            d = abs(float(a_t) - float(b_t)) if isinstance(a_t, (int, float)) else math.inf
            diffs[f"fold_threshold_{i_f}"] = d
            if d > 1e-6:
                passed = False
    return {
        "checked_against_mounted_reference": True,
        "reference_workflow_run_id": ref["workflow_run_id"],
        "aggregate_e19_parity": bool(passed),
        "per_query_prediction_parity_available_in_mounted_e19_receipt": False,
        "max_abs_diffs": diffs,
        "passed": bool(passed),
    }


# ================================================================= Main Analysis Pipeline
def analyse(frame: pd.DataFrame, *, mounted: bool = False) -> dict[str, Any]:
    cfg = E.config()
    outer = sm.folds(frame, study.OUTER_FOLDS, "session-outer", cfg["seed"])

    arm_session_records: dict[str, list[tuple[str, dict[str, Any]]]] = {a: [] for a in ALL_ARMS}
    arm_fold_cal: dict[str, list[dict[str, Any]]] = {a: [] for a in ALL_ARMS}
    fit_params_by_fold: list[dict[str, Any]] = []
    selector_by_fold: list[dict[str, Any]] = []
    fold_commitments: list[dict[str, Any]] = []
    verify_keys_cf: list[str] = []
    verify_keys_sp: list[str] = []
    seen_held_pids: set[str] = set()
    live_c2_audit: dict[str, Any] | None = None
    nc_m8_res: dict[str, Any] | None = None
    nc_inv_bag_80_ratios: list[float] = []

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

        fp = fit_tail_caps_and_stop_params(fit, cfg, units)
        sel_res = select_policy_in_fit(fit, cfg, units)
        sel_pol = str(sel_res["selected_policy"])

        tau, tau_raw, c = fp["tau"], fp["tau_raw"], fp["c"]
        w_star, w_simple, w_inv = fp["w_star"], fp["w_simple"], 1.0 / fp["w_star"]
        tau_stop, caps_b, w_max_f = fp["tau_stop"], fp["caps_b"], float(fp["w_max_fit"])

        selector_by_fold.append({"fold": int(f), **sel_res})
        fit_params_by_fold.append({
            "fold": int(f), "tau_stop": float(tau_stop), "w_max_fit": w_max_f, "selected_policy": sel_pol,
            "c": [float(x) for x in c], "w_star": [float(x) for x in w_star], "w_simple": [float(x) for x in w_simple],
            "caps_b": [float(x) for x in caps_b],
        })

        cal_recs = C13.records(pop_s, cal_)
        test_sp = C13.records(pop_s, held)

        kc = sorted(C16._key(r["pid"], i) for r in test_cf for i in r["index"])
        ks = sorted(C16._key(r["pid"], i) for r in test_sp for i in r["index"])
        if kc != ks:
            raise RuntimeError(f"fold {f}: split and cross-fitted constructions do not share query set")
        verify_keys_cf.extend(kc)
        verify_keys_sp.extend(ks)
        fold_commitments.append({
            "fold": int(f), "held_sessions": len(test_sp), "held_queries": len(ks),
            "query_key_sha256": hashlib.sha256("\n".join(ks).encode()).hexdigest(),
        })

        # Uncapped fixed calibration: E19, B_SIMPLE, E24B_DISCARD_CAP (uses c * w_star), NC_INVERTED
        uncapped_scales = {
            "E19_INCUMBENT": c,
            "B_SIMPLE_QUANTILE_BOX": c * w_simple,
            "E24B_DISCARD_CAP": c * w_star,
            "NC_INVERTED_TAIL_WEIGHTS": c * w_inv,
        }
        q_uncapped: dict[str, float] = {}
        cal_bag_wids: dict[str, float] = {}
        for arm_name, sc_v in uncapped_scales.items():
            bags: dict[str, list[float]] = {}
            for rc in cal_recs:
                sg = C16.sigma(rc, tau, tau_raw)
                # 6.1 exact consistency: (err * units) / (sg * sc_v * units)
                ms = C19.joint_max_score(rc["err"][K] * units[None, :], sg, sc_v * units)
                bags.setdefault(str(rc["pid"]), []).extend(ms.tolist())
            sf = C19.session_fraction_quantile(bags, epsilon=SESSION_FRACTION_EPS, delta=SESSION_FRACTION_DELTA)
            q_uncapped[arm_name] = float(sf["q"])
            arm_fold_cal[arm_name].append({
                "fold": int(f), "m_eff": int(sf["effective_groups"]),
                "dedup_participants": int(sf["dedup_participants"]),
                "q_tagged": RC.encode_unbounded(sf["q"]), "is_infinite": bool(sf["is_infinite"]),
            })
            # Track empirical 80%-bag width scale cleanly even when small-m_eff forces +inf
            b80 = [float(np.quantile(np.asarray(v, dtype=float), 0.80)) for v in bags.values() if len(v) > 0]
            if b80:
                cal_bag_wids[arm_name] = float(np.median(b80) * float(np.mean(sc_v * units)))
            if nc_m8_res is None and arm_name == "E19_INCUMBENT" and len(bags) >= 8:
                first_8 = sorted(bags)[:8]
                m8_q = C19.session_fraction_quantile({p: bags[p] for p in first_8}, epsilon=SESSION_FRACTION_EPS, delta=SESSION_FRACTION_DELTA)
                nc_m8_res = {
                    "source": "fold_cal_8_participant_slice", "fold": int(f),
                    "effective_groups": int(m8_q["effective_groups"]), "is_infinite": bool(m8_q["is_infinite"]),
                    "q_tagged": RC.encode_unbounded(m8_q["q"]),
                    "passed": bool(m8_q["is_infinite"] is True and int(m8_q["effective_groups"]) == 8),
                }
        if "NC_INVERTED_TAIL_WEIGHTS" in cal_bag_wids and "E24B_DISCARD_CAP" in cal_bag_wids:
            nc_inv_bag_80_ratios.append(cal_bag_wids["NC_INVERTED_TAIL_WEIGHTS"] / max(cal_bag_wids["E24B_DISCARD_CAP"], 1e-12))

        # Capped nested calibration for C1_CAPPED (E24B_CAPPED_NESTED) + diagnostic C_max ceiling
        bags_cn: dict[str, list[float]] = {}
        for rc in cal_recs:
            sg = C16.sigma(rc, tau, tau_raw)
            rs_sc = compute_feasibility_scores(rc["err"][K], sg, c * w_star, units, caps_b)
            bags_cn.setdefault(str(rc["pid"]), []).extend(rs_sc.tolist())
        cn_cal = calibrate_capped_nested_bags(bags_cn, saturate_on_f_lt_k=True)
        q_cn = float(cn_cal["q"])
        arm_fold_cal["E24B_CAPPED_NESTED"].append({
            "fold": int(f), "m_eff": int(cn_cal["m_eff"]), "dedup_participants": int(cn_cal["m_eff"]),
            "q_tagged": RC.encode_unbounded(q_cn), "is_infinite": bool(cn_cal["is_infinite"]),
            "saturated_at_cmax": bool(cn_cal["saturated_at_cmax"]),
            "k_rank": int(cn_cal["k_rank"]), "feasible_bags_F": int(cn_cal["feasible_bags_F"]),
            "min_k_F_over_m1": float(cn_cal["min_k_F_over_m1"]),
            "one_minus_delta_minus_pinf_est": float(cn_cal["one_minus_delta_minus_pinf_est"]),
            "status": str(cn_cal["status"]),
        })
        cmax_is_inf = bool(cn_cal["m_eff"] < MIN_M_EFF)
        arm_fold_cal["E24B_SATURATION_CMAX"].append({
            "fold": int(f), "m_eff": int(cn_cal["m_eff"]), "dedup_participants": int(cn_cal["m_eff"]),
            "q_tagged": RC.encode_unbounded(math.inf if cmax_is_inf else 1.0), "is_infinite": cmax_is_inf,
        })

        # Calibrate winning FIT selector policy once on CAL under capped nested feasibility
        residual_cal, _ = pop_s.residualize(cal_)
        stim_c = pd.Series(True, index=cal_.index)
        c2_cal_map: dict[str, dict[str, Any]] = {}
        if sel_pol == "P3_C2_CAPPED" or live_c2_audit is None:
            for sup_c, q_c in C67.day_sessions(cal_, stim_c, stim_c, True, target_day=DAY):
                q_c = q_c[residual_cal.loc[q_c.index].notna().any(axis=1)]
                if not q_c.empty:
                    c2_cal_map[str(q_c.participant_id.iloc[0])] = evaluate_c2_session(pop_s, sup_c, q_c, residual_cal, tau, tau_raw, tau_stop)

        sel_scale_map = {"P0_E19_CAPPED": c, "P1_B_SIMPLE_CAPPED": c * w_simple, "P2_C1_CAPPED": c * w_star, "P3_C2_CAPPED": c * w_star}
        sel_sc = sel_scale_map[sel_pol]
        bags_sel: dict[str, list[float]] = {}
        if sel_pol == "P3_C2_CAPPED":
            for pid_c, c2_res in c2_cal_map.items():
                rs_sc = compute_feasibility_scores(c2_res["err"], c2_res["sig"], sel_sc, units, caps_b)
                bags_sel.setdefault(pid_c, []).extend(rs_sc.tolist())
        else:
            for rc in cal_recs:
                sg = C16.sigma(rc, tau, tau_raw)
                rs_sc = compute_feasibility_scores(rc["err"][K], sg, sel_sc, units, caps_b)
                bags_sel.setdefault(str(rc["pid"]), []).extend(rs_sc.tolist())
        sel_cal = calibrate_capped_nested_bags(bags_sel, saturate_on_f_lt_k=True)
        q_sel = float(sel_cal["q"])
        arm_fold_cal["E24B_FIT_SELECTOR_CAPPED"].append({
            "fold": int(f), "m_eff": int(sel_cal["m_eff"]), "dedup_participants": int(sel_cal["m_eff"]),
            "q_tagged": RC.encode_unbounded(q_sel), "is_infinite": bool(sel_cal["is_infinite"]),
            "selected_policy": sel_pol, "saturated_at_cmax": bool(sel_cal["saturated_at_cmax"]),
            "min_k_F_over_m1": float(sel_cal["min_k_F_over_m1"]),
            "one_minus_delta_minus_pinf_est": float(sel_cal["one_minus_delta_minus_pinf_est"]),
        })

        # Evaluate HELD sessions
        residual_h, _ = pop_s.residualize(held)
        stim_h = pd.Series(True, index=held.index)
        held_sessions_by_pid: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {}
        for sup_h, q_h in C67.day_sessions(held, stim_h, stim_h, True, target_day=DAY):
            q_h = q_h[residual_h.loc[q_h.index].notna().any(axis=1)]
            if not q_h.empty:
                held_sessions_by_pid[str(q_h.participant_id.iloc[0])] = (sup_h, q_h)

        for rs in test_sp:
            pid = str(rs["pid"])
            q_keys = [C16._key(pid, idx) for idx in rs["index"]]
            sg = C16.sigma(rs, tau, tau_raw)
            sup_h, q_h = held_sessions_by_pid[pid]
            fixed_sup = _audit_support_prefix_strict(sup_h, K)

            arm_session_records["E19_INCUMBENT"].append((pid, _eval_arm_session(rs["err"][K], sg, c, q_uncapped["E19_INCUMBENT"], units, fixed_sup, q_keys)))
            arm_session_records["B_SIMPLE_QUANTILE_BOX"].append((pid, _eval_arm_session(rs["err"][K], sg, c * w_simple, q_uncapped["B_SIMPLE_QUANTILE_BOX"], units, fixed_sup, q_keys)))
            arm_session_records["E24B_DISCARD_CAP"].append((pid, _eval_arm_session(rs["err"][K], sg, c * w_star, q_uncapped["E24B_DISCARD_CAP"], units, fixed_sup, q_keys, w_max_discard=w_max_f)))
            arm_session_records["E24B_SATURATION_CMAX"].append((pid, _eval_arm_session(rs["err"][K], sg, c * w_star, math.inf if cmax_is_inf else 1.0, units, fixed_sup, q_keys, caps_b=caps_b, saturate_cmax=(not cmax_is_inf))))
            arm_session_records["E24B_CAPPED_NESTED"].append((pid, _eval_arm_session(rs["err"][K], sg, c * w_star, q_cn, units, fixed_sup, q_keys, caps_b=caps_b, saturate_cmax=bool(cn_cal["saturated_at_cmax"]))))
            arm_session_records["NC_INVERTED_TAIL_WEIGHTS"].append((pid, _eval_arm_session(rs["err"][K], sg, c * w_inv, q_uncapped["NC_INVERTED_TAIL_WEIGHTS"], units, fixed_sup, q_keys)))

            if sel_pol == "P3_C2_CAPPED" or live_c2_audit is None:
                c2_h = evaluate_c2_session(pop_s, sup_h, q_h, residual_h, tau, tau_raw, tau_stop)
                if live_c2_audit is None:
                    live_c2_audit = audit_live_c2_prefix_invariance(pop_s, sup_h, q_h, residual_h, tau, tau_raw, tau_stop, q_sel, w_star, c, units)
            if sel_pol == "P3_C2_CAPPED":
                sel_err, sel_sig, sel_sup = c2_h["err"], c2_h["sig"], c2_h["support_audit"]
            else:
                sel_err, sel_sig, sel_sup = rs["err"][K], sg, fixed_sup
            arm_session_records["E24B_FIT_SELECTOR_CAPPED"].append((
                pid, _eval_arm_session(sel_err, sel_sig, sel_sc, q_sel, units, sel_sup, q_keys, caps_b=caps_b, saturate_cmax=bool(sel_cal["saturated_at_cmax"])),
            ))

    sha_cf = hashlib.sha256("\n".join(sorted(verify_keys_cf)).encode()).hexdigest()
    sha_sp = hashlib.sha256("\n".join(sorted(verify_keys_sp)).encode()).hexdigest()
    parity_ok = (sha_cf == sha_sp)

    if nc_m8_res is None:
        m8_q = C19.session_fraction_quantile({f"B_M8_{i}": [0.5 + 0.1 * i] * 5 for i in range(8)}, epsilon=SESSION_FRACTION_EPS, delta=SESSION_FRACTION_DELTA)
        nc_m8_res = {"source": "synthetic_8_participant_fallback", "fold": None, "effective_groups": int(m8_q["effective_groups"]), "is_infinite": bool(m8_q["is_infinite"]), "q_tagged": RC.encode_unbounded(m8_q["q"]), "passed": bool(m8_q["is_infinite"] is True and int(m8_q["effective_groups"]) == 8)}

    synth_causal = run_causal_perturbation_audit_e24b(seed=SEED)
    if live_c2_audit is None:
        live_c2_audit = {"passed": False, "reason": "no_held_sessions"}
    nc_cal_sel = audit_cal_selection_leakage_nc(seed=SEED)
    nc_future_mask = audit_future_mask_invariance_nc(seed=SEED)

    n_clusters = len({pid for pid, _ in arm_session_records["E19_INCUMBENT"]})
    rng = np.random.default_rng(SEED)
    boot_indices = rng.integers(0, max(n_clusters, 1), size=(BOOT, max(n_clusters, 1))) if n_clusters > 0 else np.empty((0, 0), dtype=int)

    arms_out: dict[str, Any] = {}
    arm_vecs: dict[str, dict[str, Any]] = {}
    e19_summ, e19_vecs = _aggregate_arm(arm_session_records["E19_INCUMBENT"], arm_fold_cal["E19_INCUMBENT"], boot_indices, None)
    arms_out["E19_INCUMBENT"] = e19_summ
    arm_vecs["E19_INCUMBENT"] = e19_vecs
    e19_decomp_ref = {"coord": e19_summ["coordinate_failure_decomposition"], "mod": e19_summ["modality_failure_decomposition"]}

    for arm_name in ALL_ARMS:
        if arm_name == "E19_INCUMBENT":
            continue
        summ, vecs = _aggregate_arm(arm_session_records[arm_name], arm_fold_cal[arm_name], boot_indices, e19_decomp_ref)
        arms_out[arm_name] = summ
        arm_vecs[arm_name] = vecs

    comparisons: dict[str, Any] = {}
    for arm_name in PRIMARY_HOLM_ARMS:
        comparisons[arm_name] = build_matched_comparison(arms_out[arm_name], e19_summ, arm_vecs[arm_name], e19_vecs, boot_indices)

    ranked_w = sorted(PRIMARY_HOLM_ARMS, key=lambda a: comparisons[a]["width_p_raw"])
    prev_p = 0.0
    m_holm = len(PRIMARY_HOLM_ARMS)
    for rank, arm_name in enumerate(ranked_w):
        p_h = min(1.0, max(prev_p, comparisons[arm_name]["width_p_raw"] * (m_holm - rank)))
        prev_p = p_h
        comparisons[arm_name]["width_p_holm"] = p_h
        comparisons[arm_name]["width_holm_rejected"] = bool(p_h < 0.05)
        comparisons[arm_name]["p_arm_holm"] = p_h
        comparisons[arm_name]["holm_rejected"] = bool(p_h < 0.05)

    ranked_i = sorted(PRIMARY_HOLM_ARMS, key=lambda a: comparisons[a]["isc_p_raw"])
    prev_pi = 0.0
    for rank, arm_name in enumerate(ranked_i):
        p_hi = min(1.0, max(prev_pi, comparisons[arm_name]["isc_p_raw"] * (m_holm - rank)))
        prev_pi = p_hi
        comparisons[arm_name]["isc_p_holm"] = p_hi
        comparisons[arm_name]["isc_holm_rejected"] = bool(p_hi < 0.05)

    diagnostic_comparisons: dict[str, Any] = {
        "B_SIMPLE_QUANTILE_BOX_vs_E19": build_matched_comparison(arms_out["B_SIMPLE_QUANTILE_BOX"], e19_summ, arm_vecs["B_SIMPLE_QUANTILE_BOX"], e19_vecs, boot_indices),
        "E24B_DISCARD_CAP_vs_E19": build_matched_comparison(arms_out["E24B_DISCARD_CAP"], e19_summ, arm_vecs["E24B_DISCARD_CAP"], e19_vecs, boot_indices),
        "E24B_SATURATION_CMAX_vs_E19": build_matched_comparison(arms_out["E24B_SATURATION_CMAX"], e19_summ, arm_vecs["E24B_SATURATION_CMAX"], e19_vecs, boot_indices),
        "E24B_CAPPED_NESTED_vs_B_SIMPLE": build_matched_comparison(arms_out["E24B_CAPPED_NESTED"], arms_out["B_SIMPLE_QUANTILE_BOX"], arm_vecs["E24B_CAPPED_NESTED"], arm_vecs["B_SIMPLE_QUANTILE_BOX"], boot_indices),
    }

    nc_inv_comp = build_matched_comparison(arms_out["NC_INVERTED_TAIL_WEIGHTS"], e19_summ, arm_vecs["NC_INVERTED_TAIL_WEIGHTS"], e19_vecs, boot_indices)
    nc_inv_wid = arms_out["NC_INVERTED_TAIL_WEIGHTS"]["wid"]
    c1_wid = arms_out["E24B_CAPPED_NESTED"]["wid"]
    if nc_inv_wid is not None and c1_wid is not None:
        nc_inv_passed = bool(float(nc_inv_wid) > float(c1_wid))
        nc_inv_mode = "held_width_comparison"
    else:
        mean_r = float(np.mean(nc_inv_bag_80_ratios)) if nc_inv_bag_80_ratios else 0.0
        nc_inv_passed = bool(mean_r > 1.0)
        nc_inv_mode = f"small_cal_bag_scale_ratio:{mean_r:.4f}"

    negative_controls = {
        "NC_INVERTED_TAIL_WEIGHTS": {"summary": arms_out["NC_INVERTED_TAIL_WEIGHTS"], "vs_e19": nc_inv_comp, "mode": nc_inv_mode, "passed": nc_inv_passed},
        "NC_CAUSAL_PERTURBATION": {"synthetic_audit": synth_causal, "live_held_audit": live_c2_audit, "passed": bool(synth_causal["all_invariant"] and live_c2_audit["passed"])},
        "NC_SMALL_M8_ABSTENTION": nc_m8_res,
        "NC_CAL_SELECTION_LEAKAGE": nc_cal_sel,
        "NC_FUTURE_MASK_INVARIANCE": nc_future_mask,
        "all_passed": bool(nc_inv_passed and synth_causal["all_invariant"] and live_c2_audit["passed"] and nc_m8_res["passed"] and nc_cal_sel["passed"] and nc_future_mask["passed"]),
    }

    e19_worst = float(e19_summ["worst_modality_cov"])
    for arm_name in PRIMARY_HOLM_ARMS:
        arm_n = arms_out[arm_name]
        cmp_n = comparisons[arm_name]
        ci_lo = arm_n["session_fraction_formal_ge80_ci95"][0]
        w_ratio = cmp_n["width_ratio"]["ratio"]
        arm_wid = arm_n["wid"]
        nc_beat = (float(arm_wid) < float(nc_inv_wid)) if (arm_wid is not None and nc_inv_wid is not None) else nc_inv_passed
        checks = {
            "validity_ci_lo_ge_0p85": bool(ci_lo is not None and float(ci_lo) >= 0.85),
            "finite_availability_ge_0p70": bool(float(arm_n["finite_availability"]) >= 0.70),
            "min_m_eff_ge_9": bool(int(arm_n["min_m_eff"]) >= MIN_M_EFF),
            "worst_modality_parity": bool(float(arm_n["worst_modality_cov"]) >= e19_worst - 0.02),
            "width_margin_le_0p85": bool(w_ratio is not None and float(w_ratio) <= 0.85),
            "width_holm_significant": bool(cmp_n["width_holm_rejected"]),
            "stricter_no_selective_refusal": bool(cmp_n["matched_population_audit"]["stricter_no_selective_refusal"]),
            "query_no_selective_refusal": bool(not cmp_n["query_level_matched_audit"]["query_selective_refusal_flag"]),
            "nc_inverted_beaten": bool(nc_beat),
        }
        checks["passed_all"] = all(checks.values())
        cmp_n["advancement_checks"] = checks

    meta_out = {"sessions": int(e19_summ["sessions"]), "queries": int(e19_summ["queries"]), "query_key_sha256": sha_sp}
    incumbent_e19_parity_check = check_incumbent_e19_parity(e19_summ, meta_out, mounted=mounted)

    selection_safety_audit = {
        "fit_only_selections": ["tau", "tau_raw", "c", "w_star", "w_simple", "tau_stop", "caps_b", "w_max_fit", "selected_policy_E24B"],
        "cal_usage": "strictly_single_pass_threshold_calibration_no_model_or_policy_selection",
        "held_usage": "out_of_sample_evaluation_and_post_hoc_adjudication_only",
        "deployment_recalibration_required": True,
        "m_eff_bounds": {"single_policy_delta_0p10_min_m_eff": MIN_M_EFF, "two_policy_bonferroni_delta_0p05_min_m_eff": TWO_POLICY_BONFERRONI_MIN_M_EFF, "three_policy_bonferroni_delta_0p0333_min_m_eff": THREE_POLICY_BONFERRONI_MIN_M_EFF},
        "selector_by_fold": selector_by_fold,
        "observed_min_m_eff_by_arm": {a: int(arms_out[a]["min_m_eff"]) for a in ALL_ARMS},
    }

    return _json_safe({
        "campaign": "E24B",
        "protocol_file": "physiotrust/FREEZE_E24B.md",
        "primary_holm_family": list(PRIMARY_HOLM_ARMS),
        "boot": BOOT,
        "seed": SEED,
        "sessions": int(e19_summ["sessions"]),
        "queries": int(e19_summ["queries"]),
        "query_key_sha256_cf": sha_cf,
        "query_key_sha256_sp": sha_sp,
        "query_key_sha256": sha_sp,
        "stage_a_query_key_parity": bool(parity_ok),
        "fold_commitments": fold_commitments,
        "fit_params_by_fold": fit_params_by_fold,
        "arms": arms_out,
        "comparisons_vs_e19": comparisons,
        "diagnostic_prior_art_comparisons": diagnostic_comparisons,
        "negative_controls": negative_controls,
        "incumbent_e19_parity_check": incumbent_e19_parity_check,
        "selection_safety_audit": selection_safety_audit,
    })


def decide(analysis: dict[str, Any], *, mounted: bool) -> dict[str, Any]:
    problems: list[str] = []
    if not analysis.get("stage_a_query_key_parity"):
        problems.append("stage_a_query_key_parity_failed")
    if mounted and not analysis.get("incumbent_e19_parity_check", {}).get("passed"):
        problems.append("mounted_incumbent_e19_parity_failed")
    if not analysis.get("negative_controls", {}).get("all_passed"):
        problems.append("negative_controls_failed")

    cmps = analysis.get("comparisons_vs_e19", {})
    advancing = [a for a in PRIMARY_HOLM_ARMS if cmps.get(a, {}).get("advancement_checks", {}).get("passed_all")]
    selected_arm = "E24B_CAPPED_NESTED" if "E24B_CAPPED_NESTED" in advancing else (advancing[0] if advancing else "E19_INCUMBENT")

    if problems:
        decision = "NO_GO_TECHNICAL"
    elif advancing:
        decision = "PROMOTE_TO_CHAMPION" if mounted else "PROVISIONALLY_STRONG_LOCAL_ONLY"
    else:
        decision = "NEGATIVE_RESULT"

    return {"decision": decision, "selected_arm": selected_arm, "advancing_arms": advancing, "mounted": bool(mounted), "problems": problems}


def stage_analysis(payload: tuple[pd.DataFrame, bool], path: str) -> None:
    frame, mounted = payload
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            out_d = {"status": "computed", **analyse(frame, mounted=bool(mounted))}
        except E.EngineError as err:
            out_d = {"status": "failed", "error": f"{type(err).__name__}:{err.code}", "detail": str(err)}
        except Exception as err:  # noqa: BLE001
            out_d = {"status": "failed", "error": type(err).__name__}
    Path(path).write_text(json.dumps(_json_safe(out_d), allow_nan=False), encoding="utf-8")


def run(data_dir, out_dir, *, mounted: bool, workers: int = WORKERS) -> dict[str, Any]:
    started = time.monotonic()
    deadline = started + PLAN["wall_seconds"]
    root, out = Path(data_dir).resolve(strict=True), Path(out_dir).resolve()
    if mounted != (root == cloud.MOUNT):
        raise ValueError("the organizer mount is read only in mounted mode, and mounted mode reads only the mount")
    if out.is_relative_to(root):
        raise ValueError("output must lie outside the input tree")
    out.mkdir(parents=True, exist_ok=True)
    if (out / REPORT).exists():
        raise FileExistsError("Use a fresh output directory")

    cfg = cloud.config()
    manifest = code_manifest()
    protocol_sha = hashlib.sha256(PROTOCOL_PATH.read_bytes().replace(b"\r\n", b"\n")).hexdigest()

    receipt: dict[str, Any] = {
        "campaign": "E24B",
        "mode": "organizer_mount" if mounted else "synthetic_fixture",
        "job_status": "started",
        "wall_budget_seconds": WALL_BUDGET_SECONDS,
        "contract_version": RC.CONTRACT_VERSION,
        "provenance_version": RC.PROVENANCE_VERSION,
        "protocol_file": "physiotrust/FREEZE_E24B.md",
        "protocol_lf_sha256": protocol_sha,
        "code_manifest": manifest,
        "device": "cpu",
        "versions": cloud._versions(),
    }
    cloud._write(out / REPORT, receipt)

    excluded, cohort_evidence = C.mounted_exclusions(root) if mounted else (frozenset(), {"fixture": True})
    recordings, released, _ = X.inventory(root, excluded, prospective=True)
    if any(C.cohort(r.trials[0]["cohort"]) in {None, "1"} for r in recordings):
        raise ValueError("Protected or ambiguous cohort entered extraction plan")
    if mounted:
        for name in list(released):
            if name.startswith("reserved_"):
                released["metadata_excluded_" + name.removeprefix("reserved_")] = released.pop(name)
        released["masked_recorded_ids"] = cohort_evidence["masked_recorded_codes_excluded"]

    tasks = sorted(recordings, key=lambda r: hashlib.sha256(r.bdf.name.encode()).hexdigest())
    receipt |= {"job_status": "extraction_started", "cohort_exclusion": cohort_evidence, "inventory": released, "declared_streams": F.channels(tasks)}
    cloud._write(out / REPORT, receipt)
    stop = min(started + PLAN["extraction_seconds"], deadline - PLAN["analysis_seconds"] - PLAN["finalize_seconds"])

    def checkpoint(counts, attempted, pending, rows):
        cloud._write(out / COVERAGE, {"status": "extracting", "attempted": attempted, "pending": pending, "rows": rows, "eye_access_violations": int(counts.get("eye_access_violations", 0))})

    t = time.monotonic()
    results, counts, runtimes, unresolved = F.run_extraction(tasks, cfg, workers, stop, cloud.measure, checkpoint)
    counts = dict(counts)
    counts.setdefault("eye_access_violations", 0)
    receipt["extraction"] = {
        "counts": counts, "recordings_planned": len(tasks), "workers": workers,
        "wall_seconds": round(time.monotonic() - t, 3),
        "median_recording_seconds": float(np.median(runtimes)) if runtimes else None,
        "unresolved_recording_manifest_sha256": unresolved,
        "eye_access_violations": int(counts["eye_access_violations"]),
        "recordings_without_violation_report": int(counts.get("timed_out_recordings", 0) + counts.get("unattempted_recordings", 0)),
    }
    extraction_complete = bool(tasks and unresolved == EMPTY_SHA256 and int(counts.get("timed_out_recordings", 0)) == 0 and int(counts.get("unattempted_recordings", 0)) == 0 and int(counts.get("attempted_recordings", 0)) == len(tasks))
    if not results or not extraction_complete:
        receipt["job_status"] = "no_rows" if not results else "incomplete_extraction"
        receipt["elapsed_seconds"] = round(time.monotonic() - started, 3)
        cloud._write(out / REPORT, receipt)
        cloud._write(out / COVERAGE, {"status": receipt["job_status"], "inventory": released, "extraction": receipt["extraction"]})
        (out / "SHA256SUMS.txt").write_text("".join(f"{hashlib.sha256((out / n).read_bytes()).hexdigest()}  {n}\n" for n in (REPORT, COVERAGE)), encoding="utf-8")
        return receipt

    frame = X.frame_from(results)
    receipt["population"] = cloud.population(frame)
    receipt["coverage_audit"] = C67.coverage_audit(frame)
    receipt["job_status"] = "analysis_started"
    cloud._write(out / REPORT, receipt)

    budget = min(PLAN["analysis_seconds"], deadline - time.monotonic() - PLAN["finalize_seconds"])
    stages = cloud._bounded({"E24B_assurance": (stage_analysis, (frame, mounted))}, budget)
    receipt["stages"] = {name: phase for name, (_, phase) in stages.items()}
    st_val, st_phase = stages["E24B_assurance"]
    if st_phase["status"] == "computed" and st_val.get("status") == "failed":
        receipt["E24B"] = None
        receipt["job_status"] = "analysis_failed:" + st_val["error"]
        dec_node = {"decision": "NO_GO_TECHNICAL", "selected_arm": "E19_INCUMBENT", "advancing_arms": []}
    elif st_phase["status"] == "computed":
        dec_node = decide(st_val, mounted=bool(mounted))
        receipt["E24B"] = {"status": "computed", "analysis": st_val, "decision": dec_node}
        receipt["job_status"] = "completed"
    else:
        receipt["E24B"] = None
        receipt["job_status"] = "partial_stages"
        dec_node = {"decision": "NO_GO_TECHNICAL", "selected_arm": "E19_INCUMBENT", "advancing_arms": []}

    receipt["decision"] = str(dec_node["decision"])
    receipt["elapsed_seconds"] = round(time.monotonic() - started, 3)
    cloud._write(out / REPORT, receipt)
    cloud._write(out / COVERAGE, _json_safe({"campaign": "E24B", "status": "final", "mode": receipt["mode"], "protocol_lf_sha256": protocol_sha, "code_manifest_sha256": manifest["sha256"], "inventory": released, "extraction": receipt["extraction"], "population": receipt["population"], "coverage_audit": receipt["coverage_audit"], "decision": receipt["decision"]}))
    (out / "SHA256SUMS.txt").write_text("".join(f"{hashlib.sha256((out / n).read_bytes()).hexdigest()}  {n}\n" for n in (REPORT, COVERAGE)), encoding="utf-8")
    return json.loads((out / REPORT).read_text(encoding="utf-8"))


def process(data_dir, out_dir) -> None:
    run(data_dir, out_dir, mounted=True, workers=WORKERS)


def main() -> None:
    p = argparse.ArgumentParser(description="PhysioTrust E24-B Capped Nested Assurance Pipeline")
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--mounted", action="store_true")
    p.add_argument("--workers", type=int, default=WORKERS)
    args = p.parse_args()
    res = run(args.data, args.out, mounted=bool(args.mounted), workers=int(args.workers))
    print(json.dumps({"decision": res["decision"], "selected_arm": res["E24B"]["decision"]["selected_arm"]}))


if __name__ == "__main__":
    main()
