"""Campaign E22-B: Collision-Free Tail-Equalized Lagrangian & Policy-Calibrated Adaptive Session-Fraction Assurance.

FREEZE_E22B.md. Self-contained module (imports canonical shared modules; never imports campaign_e22)
preserving exact E19 Day-2 Stage-D parity while resolving Referee Findings 3.1-3.6 and comparing against
diagnostic prior-art comparator B_SIMPLE_QUANTILE_BOX. Outputs aggregates only; CPU only.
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
REPORT = "physiotrust_e22b_study.json"
COVERAGE = "PHYSIOTRUST_E22B_COVERAGE.json"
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
ALL_ARMS = (
    "E19_INCUMBENT",
    "C1_LAGRANGIAN_TAIL_BOX",
    "C2_ADAPTIVE_TAIL_ASSURED",
    "B_SIMPLE_QUANTILE_BOX",
    "NC_INVERTED_TAIL_WEIGHTS",
)

TIER_RANK = {
    "confidence_supported_ge_15pct": 0,
    "point_ge_15pct_and_ci_lt_1p0_insufficient_precision_for_15pct": 1,
    "improvement_over_1p0_below_15pct_margin": 2,
    "no_statistically_supported_improvement": 3,
}

# Verified authorized HABS E19 mounted run 47458157945 reference (Finding 3.3 parity check)
MOUNTED_E19_REFERENCE: dict[str, Any] = {
    "workflow_run_id": "47458157945",
    "sessions": 109,
    "queries": 4195,
    "query_key_sha256": "85c7cded8625d710b8cdfc0cfed871d09daba569174ecb26683d86fa11be433c",
    "fold_thresholds": [8.201763264504697, 9.656737814247196, 8.225833932931083, 8.96278481446197],
    "cal_effective_participants_by_fold": [29, 27, 30, 26],
    "session_fraction_ge80_rate": 0.908256880733945,
    "wid": 10.07769923149687,
    "isc": 10.913442684441595,
    "worst_modality_cov": 0.9409445527741173,
    "useful_and_covered_rate": 0.9079856972586412,
    "useful_and_covered_rate_participant_balanced": 0.9102367966955798,
}

_MANIFEST_TOP_FILES = (
    "FREEZE_E22B.md",
    "campaign_e22b.py",
    "score_e22b.py",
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
    """Collision-free explicit POSIX-sorted LF SHA-256 manifest for E22-B (identical on arena branch & origin/main overlay)."""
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
    return obj


# ================================================================= Convex Water-Filling Lagrangian & Prior-Art Comparator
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
    a_star_seg = np.clip(alpha_0 - (slopes + lam) / gamma, grid[:-1], grid[1:])
    val_seg = env[:-1] + slopes * (a_star_seg - grid[:-1]) + 0.5 * gamma * (a_star_seg - alpha_0) ** 2 + lam * a_star_seg
    return float(a_star_seg[int(np.argmin(val_seg))])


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
    """Solve convex water-filling Lagrangian over FIT-only standardized residuals |e| / sigma."""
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
        if not np.isfinite(q_vals).all() or float(q_vals[0]) <= 1e-12 or q_spread <= 1e-12:
            degenerate.append(j)
            continue
        clean_cols[j] = col
        curves[j] = _greatest_convex_minorant(grid, float(sig_arr[j]) * q_vals)
        scale_j = max(float(sig_arr[j] * np.quantile(col, 1.0 - alpha_uniform)), 1e-9)
        gammas[j] = float(scale_j * (eb_pseudocount / (col.size + eb_pseudocount)) * 10.0 + 1e-6 * scale_j)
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
    all_slopes: list[float] = []
    for j in active:
        seg_s = np.diff(curves[j]) / dx
        g_left = seg_s + gammas[j] * (grid[:-1] - alpha_uniform)
        g_right = seg_s + gammas[j] * (grid[1:] - alpha_uniform)
        all_slopes.extend([float(np.min(g_left)), float(np.max(g_right))])
    lam_lo = -max(all_slopes) - 1.0
    lam_hi = -min(all_slopes) + 1.0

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
            w_raw[j] = float(np.clip(math.exp(rho_j * math.log(ratio)), TAIL_WEIGHT_MIN, TAIL_WEIGHT_MAX))
        else:
            q_star_out[j] = float(c_arr[j]) if math.isfinite(float(c_arr[j])) else 1.0
            w_raw[j] = 1.0

    w_star = w_raw / float(np.exp(np.mean(np.log(w_raw))))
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


def solve_simple_quantile_weights(
    r_mat: np.ndarray,
    c: np.ndarray | None = None,
    *,
    alpha_uniform: float = ALPHA_UNIFORM,
    eb_pseudocount: float = EB_PSEUDOCOUNT,
    min_samples: int = MIN_RESIDUALS_PER_COORD,
) -> dict[str, Any]:
    """Diagnostic Section-6 prior-art comparator: uniform alpha=0.02 empirical quantile weights w_j = Q_j(0.98)/c_j."""
    r_arr = np.asarray(r_mat, dtype=float)
    n_coords = int(r_arr.shape[1])
    c_arr = np.ones(n_coords, dtype=float) if c is None else np.asarray(c, dtype=float)

    w_raw = np.ones(n_coords, dtype=float)
    q_simple = np.ones(n_coords, dtype=float)
    degenerate: list[int] = []
    for j in range(n_coords):
        col = r_arr[:, j]
        col = col[np.isfinite(col) & (col >= 0.0)]
        if col.size < min_samples or not math.isfinite(float(c_arr[j])) or float(c_arr[j]) <= 0.0:
            degenerate.append(j)
            q_simple[j] = float(c_arr[j]) if math.isfinite(float(c_arr[j])) else 1.0
            continue
        qv = float(np.quantile(col, 1.0 - alpha_uniform))
        if not math.isfinite(qv) or qv <= 1e-12:
            degenerate.append(j)
            q_simple[j] = float(c_arr[j])
            continue
        q_simple[j] = qv
        rho_j = col.size / (col.size + eb_pseudocount)
        ratio = max(qv / max(float(c_arr[j]), 1e-9), 1e-6)
        w_raw[j] = float(np.clip(math.exp(rho_j * math.log(ratio)), TAIL_WEIGHT_MIN, TAIL_WEIGHT_MAX))

    if len(degenerate) == n_coords:
        w_simple = np.ones(n_coords, dtype=float)
    else:
        w_simple = w_raw / float(np.exp(np.mean(np.log(w_raw))))
    return {
        "alpha": float(alpha_uniform),
        "w_simple": [float(w) for w in w_simple],
        "q_simple": [float(q) for q in q_simple],
        "fallback_used": len(degenerate) > 0,
        "degenerate_coords": degenerate,
    }


def fit_tail_and_stop_params(fit: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, Any]:
    """Fit tau, tau_raw, c, w_star, w_simple, and causal tau_stop strictly inside FIT."""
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
        simple_res = solve_simple_quantile_weights(r_mat, c)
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
        simple_res = {
            "alpha": float(ALPHA_UNIFORM),
            "w_simple": [1.0] * J,
            "q_simple": [float(x) for x in c],
            "fallback_used": True,
            "degenerate_coords": list(range(J)),
        }

    tau_stop = float(np.median(fit_sig_medians)) if fit_sig_medians else 1.5
    return {
        "tau": tau,
        "tau_raw": tau_raw,
        "c": c,
        "w_star": np.asarray(lag_res["w_star"], dtype=float),
        "w_simple": np.asarray(simple_res["w_simple"], dtype=float),
        "tau_stop": tau_stop,
        "lagrangian": lag_res,
        "simple_quantile": simple_res,
    }


# ================================================================= Finding 3.1 Support Symmetry Audit & C2 Causal Prefix
def _audit_support_prefix(sup_df: pd.DataFrame, k_nom: int) -> dict[str, Any]:
    """Audit nominal vs usable support identically across fixed (k_nom=5) and adaptive (k_nom=k_stop) arms."""
    k_int = int(k_nom)
    sub = sup_df[sup_df.order.le(k_int)]
    valid_rows = int(sub[E.TARGETS].notna().any(axis=1).sum())
    obs_by_mod = {m: int(sub[C13.cal.TARGETS[m]].notna().to_numpy().sum()) for m in MODALITIES}
    rows_by_mod = {m: int(sub[C13.cal.TARGETS[m]].notna().any(axis=1).sum()) for m in MODALITIES}
    fin_cells = int(sub[E.TARGETS].notna().to_numpy().sum())
    return {
        "nominal_slots_consumed": k_int,
        "valid_support_rows": valid_rows,
        "valid_support_obs_by_modality": obs_by_mod,
        "valid_support_rows_by_modality": rows_by_mod,
        "effective_calibration_info": float(fin_cells / max(1, k_int * J)),
        "missing_support_slots": int(max(0, k_int - valid_rows)),
        "repeated_support_orders": int(sub["order"].duplicated().sum()),
        "policy_stopping_point": k_int,
    }


def decide_stop_prefix_e22b(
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
    """Execute C2 causally on one session without ever inspecting rows with order > k_stop."""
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
        k_cand = decide_stop_prefix_e22b(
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
    return {
        "k_stop": int(chosen_k),
        "support_audit": _audit_support_prefix(sup_df, chosen_k),
        "pred": np.asarray(chosen_shift, dtype=float),
        "sig": np.asarray(chosen_sig, dtype=float),
        "err": err_k,
    }


# ================================================================= Negative Control Audits
def run_causal_perturbation_audit_e22b(seed: int = SEED) -> dict[str, Any]:
    """Synthetic prefix invariance check proving decide_stop_prefix_e22b never inspects indices >= k_stop."""
    rng = np.random.default_rng(seed)
    n_t = 10
    tau_sig = 1.15
    sig_base = np.full((n_t, J), 1.5, dtype=float)
    sig_base[:5, :] = 1.05
    obs_base = np.abs(rng.normal(0.5, 0.25, size=(n_t, J)))

    k_base = decide_stop_prefix_e22b(obs_base, sig_base, tau_sig, min_k=MIN_K_STOP, max_k=MAX_K_STOP)

    obs_fut, sig_fut = obs_base.copy(), sig_base.copy()
    obs_fut[k_base:, :] = 999.0
    sig_fut[k_base:, :] = 50.0
    k_fut = decide_stop_prefix_e22b(obs_fut, sig_fut, tau_sig, min_k=MIN_K_STOP, max_k=MAX_K_STOP)

    obs_miss, sig_miss = obs_base.copy(), sig_base.copy()
    obs_miss[k_base:, :] = np.nan
    sig_miss[k_base:, :] = np.nan
    k_miss = decide_stop_prefix_e22b(obs_miss, sig_miss, tau_sig, min_k=MIN_K_STOP, max_k=MAX_K_STOP)

    obs_flip = obs_base.copy()
    obs_flip[k_base:, :] = -obs_base[k_base:, :]
    k_flip = decide_stop_prefix_e22b(obs_flip, sig_base, tau_sig, min_k=MIN_K_STOP, max_k=MAX_K_STOP)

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


# ================================================================= Session Evaluation, Decomposition & Aggregation
def _eval_arm_session(
    err_mat: np.ndarray,
    sig_vec: np.ndarray,
    scale_vec: np.ndarray,
    q_cal: float,
    units: np.ndarray,
    support_audit: dict[str, Any],
) -> dict[str, Any]:
    """Compute per-session metrics, cell-level failure counts, and support audit."""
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

    # Cell counts over evaluated rows (any_mask) for exact Finding 3.5 failure decomposition
    u_eval = u_e[any_mask]
    w_eval = w_full[any_mask]
    fin_eval = np.isfinite(u_eval)
    fin_w_eval = np.isfinite(w_eval)
    cell_total = np.full(J, n_any, dtype=int)
    cell_fin_e = np.sum(fin_eval, axis=0).astype(int)
    cell_inf_w = np.sum(fin_eval & ~fin_w_eval, axis=0).astype(int)
    cell_fin_cov = np.sum(fin_eval & fin_w_eval & (u_eval <= w_eval), axis=0).astype(int)
    cell_fin_uncov = np.sum(fin_eval & fin_w_eval & (u_eval > w_eval), axis=0).astype(int)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        wid_mod = {m: float(np.nanmean(row["wid_j"][idx])) if np.isfinite(row["wid_j"][idx]).any() else np.nan for m, idx in MOD_IDX.items()}
        isc_mod = {m: float(np.nanmean(row["isc_j"][idx])) if np.isfinite(row["isc_j"][idx]).any() else np.nan for m, idx in MOD_IDX.items()}

    return {
        "row": row,
        "wid_by_mod": wid_mod,
        "isc_by_mod": isc_mod,
        "support_audit": support_audit,
        "n_queries": n_any,
        "n_finite_queries": int(np.sum(q_fin_any)) if n_any > 0 else 0,
        "n_covered_queries": int(np.sum(q_cov_any)) if n_any > 0 else 0,
        "n_fin_and_cov_queries": int(np.sum(q_fin_any & q_cov_any)) if n_any > 0 else 0,
        "pid_fin_avail": float(np.mean(q_fin_any)) if n_any > 0 else float("nan"),
        "pid_formal_joint": float(np.mean(q_cov_any)) if n_any > 0 else float("nan"),
        "pid_useful_cov": float(np.mean(q_fin_any & q_cov_any)) if n_any > 0 else float("nan"),
        "sf_pass": sf_pass,
        "cell_total": cell_total,
        "cell_fin_e": cell_fin_e,
        "cell_inf_w": cell_inf_w,
        "cell_fin_cov": cell_fin_cov,
        "cell_fin_uncov": cell_fin_uncov,
    }


def _failure_decomposition_node(
    tot: int,
    fin_e: int,
    inf_w: int,
    fin_cov: int,
    fin_uncov: int,
    wid_val: float | None,
    isc_val: float | None,
    e19_ref: dict[str, Any] | None = None,
) -> dict[str, Any]:
    fin_rate = float(fin_e / tot) if tot > 0 else 0.0
    nat_miss = float((tot - fin_e) / tot) if tot > 0 else 1.0
    if fin_e > 0:
        meas_abs = float(inf_w / fin_e)
        stat_miscov = float(fin_uncov / fin_e)
        useful_cov = float(fin_cov / fin_e)
        formal_cov = float((fin_cov + inf_w) / fin_e)
    else:
        meas_abs, stat_miscov, useful_cov, formal_cov = 1.0, 0.0, 0.0, 1.0
    wid_delta = (float(wid_val) - float(e19_ref["wid"])) if (wid_val is not None and e19_ref and e19_ref["wid"] is not None) else (0.0 if e19_ref is None else None)
    isc_delta = (float(isc_val) - float(e19_ref["isc"])) if (isc_val is not None and e19_ref and e19_ref["isc"] is not None) else (0.0 if e19_ref is None else None)
    uc_delta = (useful_cov - float(e19_ref["useful_coverage_rate"])) if (e19_ref and e19_ref.get("useful_coverage_rate") is not None) else (0.0 if e19_ref is None else None)
    return {
        "finite_target_rate": fin_rate,
        "natural_missing_rate": nat_miss,
        "measurement_or_inf_abstention_rate": meas_abs,
        "statistical_miscoverage_rate": stat_miscov,
        "useful_coverage_rate": useful_cov,
        "formal_coverage_rate": formal_cov,
        "wid": wid_val,
        "isc": isc_val,
        "wid_delta_vs_e19": wid_delta,
        "isc_delta_vs_e19": isc_delta,
        "useful_cov_delta_vs_e19": uc_delta,
    }


def _aggregate_arm(
    records_by_pid: list[tuple[str, dict[str, Any]]],
    fold_cal_info: list[dict[str, Any]],
    boot_indices: np.ndarray,
    e19_decomp_ref: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Aggregate arm metrics, Finding 3.1 support audit, Finding 3.5 failure decomposition, and participant vectors."""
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
    sup_audits: list[dict[str, Any]] = []
    tot_q = tot_fin = tot_cov = tot_fin_cov = 0
    sum_total = np.zeros(J, dtype=int)
    sum_fin_e = np.zeros(J, dtype=int)
    sum_inf_w = np.zeros(J, dtype=int)
    sum_fin_cov = np.zeros(J, dtype=int)
    sum_fin_uncov = np.zeros(J, dtype=int)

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
                sup_audits.append(x["support_audit"])
                tot_q += x["n_queries"]
                tot_fin += x["n_finite_queries"]
                tot_cov += x["n_covered_queries"]
                tot_fin_cov += x["n_fin_and_cov_queries"]
                sum_total += x["cell_total"]
                sum_fin_e += x["cell_fin_e"]
                sum_inf_w += x["cell_inf_w"]
                sum_fin_cov += x["cell_fin_cov"]
                sum_fin_uncov += x["cell_fin_uncov"]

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

    wid_by_coord = dict(zip(E.TARGETS, C16._vec(all_rows, "wid_j")))
    isc_by_coord = dict(zip(E.TARGETS, C16._vec(all_rows, "isc_j")))
    cov_by_coord = dict(zip(E.TARGETS, C16._vec(all_rows, "cov_j")))

    e19_coord_ref = (e19_decomp_ref or {}).get("coord") or {}
    e19_mod_ref = (e19_decomp_ref or {}).get("mod") or {}
    coord_decomp = {
        t: _failure_decomposition_node(
            int(sum_total[j_idx]),
            int(sum_fin_e[j_idx]),
            int(sum_inf_w[j_idx]),
            int(sum_fin_cov[j_idx]),
            int(sum_fin_uncov[j_idx]),
            wid_by_coord[t],
            isc_by_coord[t],
            e19_coord_ref.get(t) if e19_decomp_ref is not None else None,
        )
        for j_idx, t in enumerate(E.TARGETS)
    }
    mod_decomp = {
        m: _failure_decomposition_node(
            int(np.sum(sum_total[idx])),
            int(np.sum(sum_fin_e[idx])),
            int(np.sum(sum_inf_w[idx])),
            int(np.sum(sum_fin_cov[idx])),
            int(np.sum(sum_fin_uncov[idx])),
            wid_by_mod[m],
            isc_by_mod[m],
            e19_mod_ref.get(m) if e19_decomp_ref is not None else None,
        )
        for m, idx in MOD_IDX.items()
    }

    finite_avail = float(tot_fin / tot_q) if tot_q > 0 else 0.0
    formal_q_joint = float(tot_cov / tot_q) if tot_q > 0 else 0.0
    useful_rate = float(tot_fin_cov / tot_q) if tot_q > 0 else 0.0

    m_effs = [int(fc["m_eff"]) for fc in fold_cal_info]
    inf_folds = sum(1 for fc in fold_cal_info if fc["is_infinite"])

    support_audit_summary = {
        "mean_nominal_slots_consumed": float(np.mean([sa["nominal_slots_consumed"] for sa in sup_audits])) if sup_audits else None,
        "mean_usable_support": float(np.mean([sa["valid_support_rows"] for sa in sup_audits])) if sup_audits else None,
        "mean_valid_support_obs_by_modality": {
            m: float(np.mean([sa["valid_support_obs_by_modality"][m] for sa in sup_audits])) if sup_audits else None
            for m in MODALITIES
        },
        "mean_valid_support_rows_by_modality": {
            m: float(np.mean([sa["valid_support_rows_by_modality"][m] for sa in sup_audits])) if sup_audits else None
            for m in MODALITIES
        },
        "mean_effective_calibration_info": float(np.mean([sa["effective_calibration_info"] for sa in sup_audits])) if sup_audits else None,
        "total_missing_support_slots": int(sum(sa["missing_support_slots"] for sa in sup_audits)),
        "total_repeated_support_orders": int(sum(sa["repeated_support_orders"] for sa in sup_audits)),
        "mean_policy_stopping_point": float(np.mean([sa["policy_stopping_point"] for sa in sup_audits])) if sup_audits else None,
    }

    summary = {
        "sessions": len(all_rows),
        "participants": p_cnt,
        "queries": int(tot_q),
        "mean_nominal_slots_consumed": support_audit_summary["mean_nominal_slots_consumed"],
        "mean_usable_support": support_audit_summary["mean_usable_support"],
        "support_audit": support_audit_summary,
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
        "cov_by_coordinate": cov_by_coord,
        "width_by_coordinate": wid_by_coord,
        "isc_by_coordinate": isc_by_coord,
        "coordinate_failure_decomposition": coord_decomp,
        "modality_failure_decomposition": mod_decomp,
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


def _classify_efficiency_tier(ratio: float | None, ci95: list[float | None]) -> str:
    if ratio is None or ci95[0] is None or ci95[1] is None:
        return "no_statistically_supported_improvement"
    hi = float(ci95[1])
    if ratio <= 0.85 and hi <= 0.85:
        return "confidence_supported_ge_15pct"
    if ratio <= 0.85 and hi < 1.0:
        return "point_ge_15pct_and_ci_lt_1p0_insufficient_precision_for_15pct"
    if ratio < 1.0 and hi < 1.0:
        return "improvement_over_1p0_below_15pct_margin"
    return "no_statistically_supported_improvement"


def _paired_efficiency_stats(
    num_vec: np.ndarray,
    den_vec: np.ndarray,
    boot_indices: np.ndarray,
) -> dict[str, Any]:
    """Paired participant-cluster bootstrap + exact binomial sign test on matched finite participants."""
    ok = np.isfinite(num_vec) & np.isfinite(den_vec)
    n_common = int(np.sum(ok))
    if n_common < 2 or not np.any(den_vec[ok] > 0.0):
        return {
            "ratio": None,
            "ci95": [None, None],
            "p_raw": None,
            "p_boot_vs_1p0": None,
            "p_boot_vs_0p85": None,
            "exact_sign_test_p_vs_1p0": None,
            "exact_sign_test_p_vs_0p85": None,
            "n_pairs": n_common,
            "n_lt_1p0": 0,
            "n_lt_0p85": 0,
            "valid_clusters": n_common,
            "tier": "no_statistically_supported_improvement",
        }
    mean_num = float(np.mean(num_vec[ok]))
    mean_den = float(np.mean(den_vec[ok]))
    point_ratio = mean_num / mean_den if mean_den > 0.0 else None

    ratios: list[float] = []
    for idx_b in boot_indices:
        nb = num_vec[idx_b]
        db = den_vec[idx_b]
        ok_b = np.isfinite(nb) & np.isfinite(db)
        if np.any(ok_b):
            d_mean = float(np.mean(db[ok_b]))
            if d_mean > 0.0:
                ratios.append(float(np.mean(nb[ok_b])) / d_mean)

    if len(ratios) < 10 or point_ratio is None:
        ci95: list[float | None] = [None, None]
        p_1p0 = None
        p_085 = None
    else:
        r_arr = np.asarray(ratios, dtype=float)
        ci95 = [float(np.quantile(r_arr, 0.025)), float(np.quantile(r_arr, 0.975))]
        p_1p0 = float((1 + int(np.sum(r_arr >= 1.0))) / (len(r_arr) + 1))
        p_085 = float((1 + int(np.sum(r_arr > 0.85))) / (len(r_arr) + 1))

    pos_mask = ok & (num_vec > 0.0) & (den_vec > 0.0)
    if int(np.sum(pos_mask)) > 0:
        log_r = np.log(num_vec[pos_mask]) - np.log(den_vec[pos_mask])
        lt_1 = int(np.sum(log_r < 0.0))
        nt_1 = int(np.sum(log_r != 0.0))
        sign_p_1 = float(binomtest(lt_1, nt_1, p=0.5, alternative="greater").pvalue) if nt_1 > 0 else 1.0
        thr_log = math.log(0.85)
        lt_085 = int(np.sum(log_r < thr_log))
        nt_085 = int(np.sum(log_r != thr_log))
        sign_p_085 = float(binomtest(lt_085, nt_085, p=0.5, alternative="greater").pvalue) if nt_085 > 0 else 1.0
    else:
        lt_1, lt_085, sign_p_1, sign_p_085 = 0, 0, None, None

    tier = _classify_efficiency_tier(point_ratio, ci95)
    return {
        "ratio": float(point_ratio) if point_ratio is not None else None,
        "ci95": ci95,
        "p_raw": p_1p0,
        "p_boot_vs_1p0": p_1p0,
        "p_boot_vs_0p85": p_085,
        "exact_sign_test_p_vs_1p0": sign_p_1,
        "exact_sign_test_p_vs_0p85": sign_p_085,
        "n_pairs": int(np.sum(pos_mask)),
        "n_lt_1p0": lt_1,
        "n_lt_0p85": lt_085,
        "valid_clusters": n_common,
        "tier": tier,
    }


def build_matched_comparison(
    cand_summ: dict[str, Any],
    base_summ: dict[str, Any],
    cand_vecs: dict[str, np.ndarray],
    base_vecs: dict[str, np.ndarray],
    boot_indices: np.ndarray,
) -> dict[str, Any]:
    """Build Finding 3.2 matched_population_audit + Finding 3.4 efficiency_inference_audit comparison node."""
    cand_fin = np.isfinite(cand_vecs["wid"]) & np.isfinite(cand_vecs["isc"])
    base_fin = np.isfinite(base_vecs["wid"]) & np.isfinite(base_vecs["isc"])
    common = cand_fin & base_fin

    n_all = int(len(cand_fin))
    n_common = int(np.sum(common))
    cand_only_ref = int(np.sum(~cand_fin & base_fin))
    base_only_ref = int(np.sum(cand_fin & ~base_fin))
    both_ref = int(np.sum(~cand_fin & ~base_fin))

    matched_audit = {
        "all_eligible_participants": n_all,
        "common_finite_participants": n_common,
        "candidate_only_refusal_participants": cand_only_ref,
        "baseline_only_refusal_participants": base_only_ref,
        "both_refused_participants": both_ref,
        "overall_finite_availability_candidate": cand_summ["finite_availability"],
        "overall_finite_availability_baseline": base_summ["finite_availability"],
        "participant_balanced_finite_availability_candidate": cand_summ["finite_interval_availability_participant_balanced"],
        "participant_balanced_finite_availability_baseline": base_summ["finite_interval_availability_participant_balanced"],
        "participant_balanced_useful_coverage_candidate": cand_summ["useful_and_covered_rate_participant_balanced"],
        "participant_balanced_useful_coverage_baseline": base_summ["useful_and_covered_rate_participant_balanced"],
        "query_pooled_useful_coverage_candidate": cand_summ["useful_and_covered_rate"],
        "query_pooled_useful_coverage_baseline": base_summ["useful_and_covered_rate"],
        "matched_finite_candidate_width": float(np.mean(cand_vecs["wid"][common])) if n_common > 0 else None,
        "matched_finite_baseline_width": float(np.mean(base_vecs["wid"][common])) if n_common > 0 else None,
        "matched_finite_candidate_isc": float(np.mean(cand_vecs["isc"][common])) if n_common > 0 else None,
        "matched_finite_baseline_isc": float(np.mean(base_vecs["isc"][common])) if n_common > 0 else None,
        "selective_refusal_flag": bool(cand_only_ref > 0),
        "stricter_no_selective_refusal": bool(cand_only_ref == 0),
    }

    w_stats = _paired_efficiency_stats(cand_vecs["wid"], base_vecs["wid"], boot_indices)
    i_stats = _paired_efficiency_stats(cand_vecs["isc"], base_vecs["isc"], boot_indices)
    best_tier = min((w_stats["tier"], i_stats["tier"]), key=lambda t: TIER_RANK[t])

    pw, pi = w_stats["p_raw"], i_stats["p_raw"]
    if pw is not None and pi is not None:
        p_arm_raw = min(1.0, 2.0 * min(pw, pi))
    elif pw is not None:
        p_arm_raw = pw
    elif pi is not None:
        p_arm_raw = pi
    else:
        p_arm_raw = None

    inference_audit = {
        "method_label": "asymptotic_participant_cluster_percentile_bootstrap_not_exact_finite_sample",
        "width": w_stats,
        "isc": i_stats,
        "width_tier": w_stats["tier"],
        "isc_tier": i_stats["tier"],
        "efficiency_evidence_tier": best_tier,
    }
    return {
        "width_ratio": {
            "ratio": w_stats["ratio"],
            "ci95": w_stats["ci95"],
            "p_raw": w_stats["p_raw"],
            "valid_clusters": w_stats["valid_clusters"],
        },
        "isc_ratio": {
            "ratio": i_stats["ratio"],
            "ci95": i_stats["ci95"],
            "p_raw": i_stats["p_raw"],
            "valid_clusters": i_stats["valid_clusters"],
        },
        "p_arm_raw": p_arm_raw,
        "p_arm_holm": None,
        "holm_rejected": False,
        "matched_population_audit": matched_audit,
        "efficiency_inference_audit": inference_audit,
    }


def check_incumbent_e19_parity(
    e19_arm: dict[str, Any],
    analysis_meta: dict[str, Any],
    *,
    mounted: bool,
    tol: float = 1e-9,
) -> dict[str, Any]:
    """Finding 3.3 parity verification against mounted E19 run 47458157945."""
    if not mounted:
        return {
            "applicable": False,
            "mode": "synthetic_fixture",
            "passed": True,
            "note": "Local fixture population; mounted E19 parity audited on organizer_mount only.",
        }
    ref = MOUNTED_E19_REFERENCE
    mismatches: list[str] = []
    diffs: list[float] = []

    if analysis_meta.get("sessions") != ref["sessions"]:
        mismatches.append(f"sessions:{analysis_meta.get('sessions')}!={ref['sessions']}")
    if analysis_meta.get("queries") != ref["queries"]:
        mismatches.append(f"queries:{analysis_meta.get('queries')}!={ref['queries']}")
    if analysis_meta.get("query_key_sha256") != ref["query_key_sha256"]:
        mismatches.append("query_key_sha256_mismatch")
    if e19_arm.get("cal_effective_participants_by_fold") != ref["cal_effective_participants_by_fold"]:
        mismatches.append("cal_effective_participants_by_fold_mismatch")

    f_qs = [RC.decode_unbounded(x) for x in (e19_arm.get("fold_thresholds_tagged") or [])]
    if len(f_qs) != len(ref["fold_thresholds"]):
        mismatches.append("fold_thresholds_len_mismatch")
    else:
        for idx, (obs_q, exp_q) in enumerate(zip(f_qs, ref["fold_thresholds"])):
            if obs_q is None or not math.isfinite(obs_q):
                mismatches.append(f"fold_threshold_nonfinite:{idx}")
            else:
                d = abs(float(obs_q) - float(exp_q))
                diffs.append(d)
                if d > tol:
                    mismatches.append(f"fold_threshold_{idx}_diff:{d}")

    for key in (
        "session_fraction_ge80_rate",
        "wid",
        "isc",
        "worst_modality_cov",
        "useful_and_covered_rate",
        "useful_and_covered_rate_participant_balanced",
    ):
        ov = e19_arm.get(key)
        ev = ref[key]
        if ov is None or not math.isfinite(float(ov)):
            mismatches.append(f"{key}_missing_or_nonfinite")
        else:
            d = abs(float(ov) - float(ev))
            diffs.append(d)
            if d > tol:
                mismatches.append(f"{key}_diff:{d}")

    return {
        "applicable": True,
        "mode": "organizer_mount",
        "reference_workflow_run_id": ref["workflow_run_id"],
        "tolerance": tol,
        "max_abs_diff": max(diffs) if diffs else 0.0,
        "mismatches": mismatches,
        "passed": len(mismatches) == 0,
    }


# ================================================================= Core E22-B Analysis
def analyse(frame: pd.DataFrame, *, mounted: bool = False) -> dict[str, Any]:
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

        fit_params = fit_tail_and_stop_params(fit, cfg)
        tau = fit_params["tau"]
        tau_raw = fit_params["tau_raw"]
        c = fit_params["c"]
        w_star = fit_params["w_star"]
        w_simple = fit_params["w_simple"]
        w_inv = 1.0 / w_star
        tau_stop = fit_params["tau_stop"]
        fit_tail_params_by_fold.append({
            "fold": int(f),
            "tau_stop": float(tau_stop),
            "c": [float(x) for x in c],
            "w_star": [float(x) for x in w_star],
            "w_simple": [float(x) for x in w_simple],
            "lagrangian": fit_params["lagrangian"],
            "simple_quantile": fit_params["simple_quantile"],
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

        fixed_scales = {
            "E19_INCUMBENT": c,
            "C1_LAGRANGIAN_TAIL_BOX": c * w_star,
            "B_SIMPLE_QUANTILE_BOX": c * w_simple,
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

        # C2 causal calibration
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

        # Evaluate HELD sessions identically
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
            sup_h, q_h = held_sessions_by_pid[pid]
            fixed_support_audit = _audit_support_prefix(sup_h, K)
            for arm_name, sc_vec in fixed_scales.items():
                arm_session_records[arm_name].append((
                    pid,
                    _eval_arm_session(rs["err"][K], sg, sc_vec, q_cal_fixed[arm_name], units, fixed_support_audit),
                ))
            c2_h = evaluate_c2_session(pop_s, sup_h, q_h, residual_h, tau, tau_raw, tau_stop)
            arm_session_records["C2_ADAPTIVE_TAIL_ASSURED"].append((
                pid,
                _eval_arm_session(c2_h["err"], c2_h["sig"], c * w_star, q_cal_c2, units, c2_h["support_audit"]),
            ))
            if live_c2_audit is None:
                live_c2_audit = audit_live_c2_prefix_invariance(
                    pop_s, sup_h, q_h, residual_h, tau, tau_raw, tau_stop, q_cal_c2, w_star, c, units
                )

    sha_cf = hashlib.sha256("\n".join(sorted(verify_keys_cf)).encode()).hexdigest()
    sha_sp = hashlib.sha256("\n".join(sorted(verify_keys_sp)).encode()).hexdigest()
    parity_ok = (sha_cf == sha_sp)

    if nc_m8_res is None:
        synth_m8 = {f"B_M8_{i}": [0.5 + 0.1 * i] * 5 for i in range(8)}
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

    synth_causal = run_causal_perturbation_audit_e22b(seed=SEED)
    if live_c2_audit is None:
        live_c2_audit = {"passed": False, "reason": "no_held_sessions"}

    n_clusters = len({pid for pid, _ in arm_session_records["E19_INCUMBENT"]})
    rng = np.random.default_rng(SEED)
    boot_indices = rng.integers(0, max(n_clusters, 1), size=(BOOT, max(n_clusters, 1))) if n_clusters > 0 else np.empty((0, 0), dtype=int)

    arms_out: dict[str, Any] = {}
    arm_vecs: dict[str, dict[str, np.ndarray]] = {}
    e19_summ, e19_vecs = _aggregate_arm(arm_session_records["E19_INCUMBENT"], arm_fold_cal["E19_INCUMBENT"], boot_indices, None)
    arms_out["E19_INCUMBENT"] = e19_summ
    arm_vecs["E19_INCUMBENT"] = e19_vecs
    e19_decomp_ref = {
        "coord": e19_summ["coordinate_failure_decomposition"],
        "mod": e19_summ["modality_failure_decomposition"],
    }

    for arm_name in ALL_ARMS:
        if arm_name == "E19_INCUMBENT":
            continue
        summ, vecs = _aggregate_arm(arm_session_records[arm_name], arm_fold_cal[arm_name], boot_indices, e19_decomp_ref)
        arms_out[arm_name] = summ
        arm_vecs[arm_name] = vecs

    c1_summ = arms_out["C1_LAGRANGIAN_TAIL_BOX"]
    nc_inv_summ = arms_out["NC_INVERTED_TAIL_WEIGHTS"]

    comparisons: dict[str, Any] = {}
    for arm_name in ("C1_LAGRANGIAN_TAIL_BOX", "C2_ADAPTIVE_TAIL_ASSURED", "NC_INVERTED_TAIL_WEIGHTS"):
        cmp = build_matched_comparison(arms_out[arm_name], e19_summ, arm_vecs[arm_name], e19_vecs, boot_indices)
        if arm_name not in CANDIDATE_ARMS:
            cmp["p_arm_raw"] = None
        comparisons[arm_name] = cmp

    # Holm-Bonferroni step-down strictly across the 2 primary candidate arms (C1, C2)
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

    # Diagnostic prior-art comparisons kept OUTSIDE primary Holm family
    diagnostic_prior_art_comparisons = {
        "B_SIMPLE_QUANTILE_BOX_vs_E19": {
            **build_matched_comparison(
                arms_out["B_SIMPLE_QUANTILE_BOX"], e19_summ, arm_vecs["B_SIMPLE_QUANTILE_BOX"], e19_vecs, boot_indices
            ),
            "p_arm_raw": None,
            "p_arm_holm": None,
            "holm_rejected": False,
            "outside_primary_holm_family": True,
        },
        "C1_vs_B_SIMPLE_QUANTILE_BOX": {
            **build_matched_comparison(
                c1_summ, arms_out["B_SIMPLE_QUANTILE_BOX"], arm_vecs["C1_LAGRANGIAN_TAIL_BOX"], arm_vecs["B_SIMPLE_QUANTILE_BOX"], boot_indices
            ),
            "p_arm_raw": None,
            "p_arm_holm": None,
            "holm_rejected": False,
            "outside_primary_holm_family": True,
        },
    }

    weights_non_uniform = any(any(abs(w - 1.0) > 1e-6 for w in fp["w_star"]) for fp in fit_tail_params_by_fold)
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
        no_sel_ref = bool(cmp["matched_population_audit"]["stricter_no_selective_refusal"])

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
            "stricter_no_selective_refusal": no_sel_ref,
            "nc_inverted_beaten": nc_ok,
            "passed_all": bool(val_ok and fin_ok and meff_ok and mod_ok and eff_ok and holm_ok and no_sel_ref and nc_ok),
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

    analysis_meta = {
        "sessions": e19_summ["sessions"],
        "queries": e19_summ["queries"],
        "query_key_sha256": sha_sp,
    }
    parity_ref_check = check_incumbent_e19_parity(e19_summ, analysis_meta, mounted=mounted)

    observed_min_m_by_arm = {a: int(arms_out[a]["min_m_eff"]) for a in ALL_ARMS}
    selection_safety_audit = {
        "fit_only_selections": ["tau", "tau_raw", "c", "w_star", "w_simple", "tau_stop"],
        "cal_usage": "strictly_single_pass_threshold_calibration_no_model_or_weight_selection",
        "held_usage": "out_of_sample_evaluation_and_post_hoc_adjudication_only",
        "deployment_recalibration_required": True,
        "deployment_recalibration_note": (
            "Model/weight parameters are frozen on FIT; CAL calibrates a single-pass conformal quantile; "
            "selecting a winner on HELD requires an unexposed CAL split before fresh finite-sample deployment."
        ),
        "m_eff_bounds": {
            "single_policy_delta_0p10_min_m_eff": 9,
            "two_policy_bonferroni_delta_0p05_min_m_eff": 19,
            "historical_complete_required_min_m_eff": 17,
        },
        "observed_min_m_eff_by_arm": observed_min_m_by_arm,
        "two_policy_bonferroni_feasible_all_folds": bool(min(observed_min_m_by_arm.values()) >= 19),
    }

    return _json_safe({
        "sessions": e19_summ["sessions"],
        "queries": e19_summ["queries"],
        "query_key_sha256": sha_sp,
        "stage_a_query_key_parity": bool(parity_ok),
        "incumbent_e19_parity_check": parity_ref_check,
        "fold_commitments": fold_commitments,
        "fit_tail_params_by_fold": fit_tail_params_by_fold,
        "arms": arms_out,
        "comparisons_vs_e19": comparisons,
        "diagnostic_prior_art_comparisons": diagnostic_prior_art_comparisons,
        "negative_controls": negative_controls,
        "selection_safety_audit": selection_safety_audit,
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
    """Frozen FREEZE_E22B decision engine & exact fallback rules."""
    parity_ok = bool(a.get("stage_a_query_key_parity", False))
    e19_ref_ok = bool((a.get("incumbent_e19_parity_check") or {}).get("passed", mode != "organizer_mount"))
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

    if not parity_ok or (mode == "organizer_mount" and not e19_ref_ok) or not isinstance(e19_min_m, int) or e19_min_m < 9 or not nc_causal_ok or not nc_m8_ok:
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


def stage_analysis(payload: tuple[pd.DataFrame, bool], path: str) -> None:
    """Top-level multiprocessing worker running bounded E22-B analysis."""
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
    """End-to-end E22-B runner on mounted organizer data or synthetic raw BDF fixture."""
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
        "study": "PhysioTrust Campaign E22-B (Collision-Free Tail-Equalized Lagrangian & Adaptive Session-Fraction Assurance)",
        "mode": "organizer_mount" if mounted else "synthetic_fixture",
        "protocol_lf_sha256": manifest["files"]["FREEZE_E22B.md"],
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
    stages = cloud._bounded({"E22B_assurance": (stage_analysis, (frame, mounted))}, budget)
    receipt["stages"] = {name: phase for name, (_, phase) in stages.items()}
    st_val, st_phase = stages["E22B_assurance"]
    if st_phase["status"] == "computed" and st_val.get("status") == "failed":
        receipt["E22B"] = None
        receipt["job_status"] = "analysis_failed:" + st_val["error"]
    elif st_phase["status"] == "computed":
        try:
            receipt["E22B"] = {
                "status": "computed",
                "analysis": st_val,
                "decisions": decide(st_val, mounted_provenance_verified=False, mode=receipt["mode"]),
            }
            receipt["job_status"] = "completed"
        except Exception as err:  # noqa: BLE001
            receipt["E22B"] = None
            receipt["job_status"] = f"aggregation_failed:{type(err).__name__}"
    else:
        receipt["E22B"] = None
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
        raise RuntimeError(f"campaign E22-B incomplete: {receipt['job_status']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    a = parser.parse_args()
    r = run(a.data, a.out, mounted=False, workers=a.workers)
    print(r["job_status"], r.get("elapsed_seconds"))
    raise SystemExit(0 if r["job_status"] == "completed" else 1)
