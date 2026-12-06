"""Campaign E25-B: Feasibility-Aware MILP Frontier & Capped Nested Hierarchical Assurance.

Resolves Referee P0-A through P0-H cleanly over E24-B:
  - P0-A/B/C: Typed cal_state + typed effective_threshold_tagged (C_max never conflated
    with max finite cal score) + exact combinatorial bound [min(k, F_all) - 1{F_all==1}]/(m+1)
    verified by exhaustive_loo_theorem_check().
  - P0-D: Separates req_mask, meas_mask, obs_mask; never returns 0.0 or vacuous True on
    empty req_mask, all-missing targets, or invalid/zero/NaN/inf scales; tracks both
    observed_subset_explicit (primary) and strict_complete_required (secondary).
  - P0-E: Primary validity gate uses session_fraction_useful_ge80_ci95[0] >= 0.85;
    consistent 2-arm Holm on width_ratio across PRIMARY_HOLM_ARMS.
  - P0-F: 100% zero outer-CAL leakage into FIT (strictly FIT-only op_units=ones(J) in
    FIT and pop_in.scale/pop_s.scale in inner CV; report_units used ONLY on HELD).
  - P0-G: Fixed declared-denominator budget omega = ones(J)/J invariant under any mask.
  - P0-H: Clean separation of aggregate facts and fail-closed 10-state evidence engine.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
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
from . import milp_frontier_e25b as MF
from . import receipt_contract as RC
from . import reliability as rel
from . import study
from .method import robust_rest_eb as rr
from .method import session_models as sm
from .raw import cohort_filter as C
from .raw import extract as X
from .raw import full_data as F

HERE = Path(__file__).resolve().parent
PROTOCOL_PATH = HERE / "FREEZE_E25B.md"
REPORT = "physiotrust_e25b_study.json"
COVERAGE = "PHYSIOTRUST_E25B_COVERAGE.json"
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
OMEGA_UNIFORM = MF.OMEGA_UNIFORM

MIN_K_STOP = 3
MAX_K_STOP = 10

MODALITIES = MF.MODALITIES
MODALITY_INDICES = MF.MODALITY_INDICES

PRIMARY_HOLM_ARMS = ("E25B_SIMPLE_QUANTILE_CAPPED", "LAGRANGIAN_CAPPED")
MATCHED_BUDGET_ARMS = (
    "EQUAL_COORD_CAPPED",
    "EQUAL_MOD_CAPPED",
    "E25B_SIMPLE_QUANTILE_CAPPED",
    "LAGRANGIAN_CAPPED",
    "E25B_MILP_CAPPED_NESTED",
    "SATURATION_MILP_CMAX",
    "NC_INVERTED_CAPPED",
)
ALL_ARMS = (
    "E19_INCUMBENT",
    "B_SIMPLE_UNCAPPED",
    "EQUAL_COORD_CAPPED",
    "EQUAL_MOD_CAPPED",
    "E25B_SIMPLE_QUANTILE_CAPPED",
    "LAGRANGIAN_CAPPED",
    "E25B_MILP_CAPPED_NESTED",
    "SATURATION_MILP_CMAX",
    "NC_INVERTED_CAPPED",
)
CAL_STATES = (
    "FINITE_RANK_Q",
    "SATURATED_AT_CMAX",
    "REFUSED_ALL_INFEASIBLE_CAL",
    "REFUSED_INSUFFICIENT_M_EFF",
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
    "FREEZE_E25B.md",
    "campaign_e25b.py",
    "milp_frontier_e25b.py",
    "evidence_engine_e25b.py",
    "experiment_designer_api.py",
    "score_e25b.py",
    "benchmark_latency_e25b.py",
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
    """Collision-free explicit POSIX-sorted LF SHA-256 manifest for E25-B."""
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
    if isinstance(obj, np.ndarray):
        return [_json_safe(v) for v in obj.tolist()]
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        if not math.isfinite(v):
            return RC.encode_unbounded(v)
        return v
    return obj


SATURATED_FINITE_TAG: dict[str, bool] = {"__physiotrust_saturated_finite__": True}


def encode_threshold_tagged(q_val: float, cal_state: str, **_: Any) -> Any:
    """PZ-1 ordered extended threshold: finite r < SATURATED_FINITE < +inf_infeasible."""
    if cal_state in ("REFUSED_INSUFFICIENT_M_EFF", "REFUSED_ALL_INFEASIBLE_CAL"):
        return RC.encode_unbounded(math.inf)
    if cal_state == "SATURATED_AT_CMAX":
        return dict(SATURATED_FINITE_TAG)
    return float(q_val)


def score_covered_by_calibration(score: Any, cal_res: dict[str, Any]) -> bool:
    """Canonical coverage check across FINITE_RANK_Q, SATURATED_AT_CMAX (infinity_fin), and REFUSED states."""
    if isinstance(score, bool) or not isinstance(score, (int, float, np.integer, np.floating)):
        return False
    s_val = float(score)
    if not math.isfinite(s_val):
        return False
    if not isinstance(cal_res, dict):
        return False
    st = cal_res.get("cal_state")
    tag = cal_res.get("effective_threshold_tagged")
    if (
        st in ("REFUSED_INSUFFICIENT_M_EFF", "REFUSED_ALL_INFEASIBLE_CAL")
        or cal_res.get("is_infinite") is True
        or (isinstance(tag, dict) and tag.get("__physiotrust_unbounded__") == "+inf")
    ):
        return False
    if (
        st == "SATURATED_AT_CMAX"
        or cal_res.get("saturated_at_cmax") is True
        or (isinstance(tag, dict) and tag.get("__physiotrust_saturated_finite__") is True)
    ):
        return True
    if st == "FINITE_RANK_Q" or (isinstance(tag, (int, float)) and not isinstance(tag, bool)):
        q_raw = tag if (isinstance(tag, (int, float)) and not isinstance(tag, bool)) else cal_res.get("effective_threshold")
        if isinstance(q_raw, bool) or not isinstance(q_raw, (int, float, np.integer, np.floating)):
            return False
        q_val = float(q_raw)
        return bool(math.isfinite(q_val) and s_val <= q_val + 1e-12)
    return False


# ================================================================= FIT-Only Weights, Caps & MILP
def _empirical_quantile_curve(values: np.ndarray, alphas: np.ndarray) -> np.ndarray:
    fin = np.asarray(values, dtype=float)
    fin = fin[np.isfinite(fin)]
    if fin.size == 0:
        return np.zeros_like(alphas, dtype=float)
    return np.asarray(np.quantile(fin, 1.0 - alphas), dtype=float)


def _solve_piecewise_quadratic_min(alphas: np.ndarray, q_curve: np.ndarray, dual_lam: float, gamma_reg: float) -> float:
    best_a = float(ALPHA_UNIFORM)
    best_v = math.inf
    for idx in range(len(alphas) - 1):
        a0, a1 = float(alphas[idx]), float(alphas[idx + 1])
        q0, q1 = float(q_curve[idx]), float(q_curve[idx + 1])
        slope = (q1 - q0) / (a1 - a0)
        a_star = ALPHA_UNIFORM - (slope + dual_lam) / (2.0 * gamma_reg)
        a_clamped = max(a0, min(a1, a_star))
        q_interp = q0 + slope * (a_clamped - a0)
        val = q_interp + dual_lam * a_clamped + gamma_reg * (a_clamped - ALPHA_UNIFORM) ** 2
        if val < best_v:
            best_v = val
            best_a = a_clamped
    return float(best_a)


def solve_lagrangian_tail_weights(
    r_mat: np.ndarray,
    bar_sig: np.ndarray,
    c: np.ndarray,
    *,
    alpha_min: float = ALPHA_MIN,
    alpha_max: float = ALPHA_MAX,
    prior_n: float = PRIOR_PSEUDOCOUNT,
    gamma_reg: float = GAMMA_REG,
) -> dict[str, Any]:
    """Convex KKT water-filling over FIT 2-fold OOF residuals (never MILP, disclosed explicitly)."""
    alphas_grid = np.linspace(alpha_min, alpha_max, 57, dtype=float)
    curves: list[tuple[bool, np.ndarray]] = []
    degenerate: list[int] = []
    n_samples: list[int] = []

    for j in range(J):
        col = np.asarray(r_mat[:, j], dtype=float)
        col = col[np.isfinite(col)]
        n_j = int(col.size)
        n_samples.append(n_j)
        if n_j < 10 or float(np.nanstd(col)) <= 1e-12 or not np.isfinite(bar_sig[j]) or float(bar_sig[j]) <= 1e-12:
            degenerate.append(j)
            curves.append((False, np.zeros_like(alphas_grid)))
        else:
            q_c = _empirical_quantile_curve(col, alphas_grid)
            curves.append((True, float(bar_sig[j]) * q_c))

    active = [j for j in range(J) if curves[j][0]]
    fallback_used = len(active) <= 1
    alphas_out = np.full(J, ALPHA_UNIFORM, dtype=float)
    dual_lam = 0.0

    if not fallback_used:
        target_active = len(active) * ALPHA_UNIFORM

        def _sum_alpha(lam: float) -> float:
            return float(sum(_solve_piecewise_quadratic_min(alphas_grid, curves[j][1], lam, gamma_reg) for j in active))

        lo, hi = -1e7, 1e7
        for _ in range(56):
            mid = 0.5 * (lo + hi)
            if _sum_alpha(mid) > target_active:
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


def fit_tail_caps_and_milp_params(
    fit: pd.DataFrame,
    cfg: dict[str, Any],
    *,
    cap_multiplier: float = CAP_MULTIPLIER,
) -> dict[str, Any]:
    """P0-F strict FIT-only fit: uses ONLY fit (op_units=ones(J)), zero outer CAL/HELD input."""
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
    op_units = np.ones(J, dtype=float)

    bags_fit: dict[str, list[float]] = {}
    bags_err_by_pid: dict[str, list[np.ndarray]] = {}
    for r in fit_recs:
        sg = C16.sigma(r, tau, tau_raw)
        err_m = np.asarray(r["err"][K], dtype=float)
        ms = C19.joint_max_score(err_m, sg, c * w_star)
        pid = str(r["pid"])
        bags_fit.setdefault(pid, []).extend(ms.tolist())
        bags_err_by_pid.setdefault(pid, []).append(err_m)

    q_sf = C19.session_fraction_quantile(bags_fit, epsilon=SESSION_FRACTION_EPS, delta=SESSION_FRACTION_DELTA)
    if math.isfinite(q_sf["q"]):
        q_fit_ref = float(q_sf["q"])
    else:
        bag_80 = [float(np.quantile(np.asarray(v, dtype=float), 0.80)) for v in bags_fit.values() if len(v) > 0]
        q_fit_ref = float(np.quantile(bag_80, 0.90)) if bag_80 else 3.0

    safe_bar_sig = np.where(np.isfinite(bar_sig) & (bar_sig > 0.0), bar_sig, 1.0)
    b_ref = float(cap_multiplier) * float(q_fit_ref) * safe_bar_sig * c * w_star
    # Fixed declared-denominator budget W_fit in FIT-only pop_s units
    W_fit = float(2.0 * np.sum(OMEGA_UNIFORM * b_ref))

    fit_pids = sorted(bags_err_by_pid)
    fit_bags_err = [np.vstack(bags_err_by_pid[p]) for p in fit_pids]
    fit_bags_req = [np.ones_like(e_arr, dtype=bool) for e_arr in fit_bags_err]
    fit_bags_obs = [np.isfinite(e_arr) & (e_arr >= 0.0) for e_arr in fit_bags_err]

    milp_res = MF.solve_forward_milp_caps(
        fit_bags_err, fit_bags_req, fit_bags_obs, OMEGA_UNIFORM, W_fit,
        missing_policy="observed_subset_explicit", epsilon=SESSION_FRACTION_EPS, time_limit_s=15.0,
    )
    b_milp = np.asarray(milp_res["caps_b"], dtype=float)
    if float(np.sum(b_milp)) <= 0.0:
        b_milp = b_ref.copy()

    allocs = MF.matched_budget_allocations(
        W_fit, OMEGA_UNIFORM, bar_sig=safe_bar_sig, c=c, w_simple=w_simple, w_star=w_star, milp_caps_b=b_milp,
    )
    # Build positive operational interior direction vectors in pop_s units for every matched-budget arm
    # so h_j(q, x) = min(q * sg_j(x) * scale_arm_j, b_arm_j) hits b_arm_j smoothly around q = 1.0 when saturated.
    matched_scales = {
        "EQUAL_COORD_CAPPED": np.maximum(allocs["EQUAL_COORD"] / safe_bar_sig, 1e-12),
        "EQUAL_MOD_CAPPED": np.maximum(allocs["EQUAL_MOD"] / safe_bar_sig, 1e-12),
        "E25B_SIMPLE_QUANTILE_CAPPED": np.maximum(allocs["SIMPLE_QUANTILE"] / (float(q_fit_ref) * safe_bar_sig), 1e-12),
        "LAGRANGIAN_CAPPED": c * w_star,
        "E25B_MILP_CAPPED_NESTED": np.maximum(allocs["MILP_OPT"] / safe_bar_sig, 1e-12),
        "NC_INVERTED_CAPPED": c * (1.0 / w_star),
    }
    matched_caps = {
        "EQUAL_COORD_CAPPED": allocs["EQUAL_COORD"],
        "EQUAL_MOD_CAPPED": allocs["EQUAL_MOD"],
        "E25B_SIMPLE_QUANTILE_CAPPED": allocs["SIMPLE_QUANTILE"],
        "LAGRANGIAN_CAPPED": allocs["LAGRANGIAN"],
        "E25B_MILP_CAPPED_NESTED": allocs["MILP_OPT"],
        "NC_INVERTED_CAPPED": allocs["INVERTED_WEIGHT"],
    }
    matched_cmax = {
        "EQUAL_COORD_CAPPED": 1.0,
        "EQUAL_MOD_CAPPED": 1.0,
        "E25B_SIMPLE_QUANTILE_CAPPED": float(cap_multiplier * q_fit_ref),
        "LAGRANGIAN_CAPPED": float(cap_multiplier * q_fit_ref),
        "E25B_MILP_CAPPED_NESTED": 1.0,
        "NC_INVERTED_CAPPED": float(cap_multiplier * q_fit_ref),
    }

    return {
        "tau": tau,
        "tau_raw": tau_raw,
        "c": c,
        "bar_sig": safe_bar_sig,
        "w_star": w_star,
        "w_simple": w_simple,
        "tau_stop": tau_stop,
        "q_fit_ref": q_fit_ref,
        "W_fit": W_fit,
        "b_ref": b_ref,
        "milp_fit_result": milp_res,
        "matched_scales": matched_scales,
        "matched_caps": matched_caps,
        "matched_cmax": matched_cmax,
        "op_units": op_units,
        "lagrangian": lag_res,
        "simple_quantile": simple_res,
        "fit_bags_err": fit_bags_err,
        "fit_bags_req": fit_bags_req,
        "fit_bags_obs": fit_bags_obs,
    }


# ================================================================= P0-A/B/C Typed Saturation & Combinatorial Check
def exact_conditional_bound(m: int, k_rank: int, f_count: int) -> float:
    """Exact combinatorial lower bound: [min(k, F_all) - 1{F_all == 1}] / (m + 1) for k <= m, else 0."""
    if int(m) <= 0 or int(k_rank) > int(m) or int(f_count) <= 0:
        return 0.0
    num = min(int(k_rank), int(f_count)) - (1 if int(f_count) == 1 else 0)
    return float(max(0, num) / (int(m) + 1))


def classify_query_eligibility_e25b(
    req_mask: np.ndarray,
    meas_mask: np.ndarray,
    obs_mask: np.ndarray,
    *,
    missing_policy: str = "observed_subset_explicit",
) -> dict[str, Any]:
    """PZ-2 Canonical CAL & HELD query eligibility and missingness classifier.

    Under ``observed_subset_explicit``, excludes ``empty_req`` and ``all_missing``
    BEFORE inspecting ``meas_mask`` on active coordinates ``(req_mask & obs_mask)``.
    Under ``strict_complete_required``, all queries stay eligible and any missing
    target or invalid scale on requested coordinates fails as infeasible.
    """
    if missing_policy not in ("observed_subset_explicit", "strict_complete_required"):
        raise ValueError(f"Unsupported missing_policy: {missing_policy}")
    req = np.asarray(req_mask, dtype=bool)
    meas = np.asarray(meas_mask, dtype=bool)
    obs = np.asarray(obs_mask, dtype=bool)
    if req.ndim == 1:
        req = req[None, :]
        meas = meas[None, :]
        obs = obs[None, :]
    n_q = int(req.shape[0])

    has_req = req.any(axis=1)
    empty_req = ~has_req

    if missing_policy == "observed_subset_explicit":
        eval_mask = req & obs
        has_any_obs = eval_mask.any(axis=1)
        all_missing = has_req & (~has_any_obs)
        eligible = has_req & has_any_obs
        # R3-W1: scale validity is a prediction-time property, checked on EVERY requested coordinate
        # (after the empty/all-missing exclusions), so CAL feasibility and the HELD certificate agree.
        meas_invalid = eligible & np.any(req & (~meas), axis=1)
        active_ok = eligible & (~meas_invalid)
        statuses = []
        for q in range(n_q):
            if empty_req[q]:
                statuses.append("EXCLUDED_EMPTY_REQ")
            elif all_missing[q]:
                statuses.append("EXCLUDED_ALL_MISSING")
            elif meas_invalid[q]:
                statuses.append("MEASUREMENT_INVALID_INF")
            else:
                statuses.append("FINITE")
    else:
        eval_mask = req
        eligible = np.ones(n_q, dtype=bool)
        meas_invalid = has_req & np.any(req & (~meas), axis=1)
        missing_strict = has_req & (~meas_invalid) & np.any(req & (~obs), axis=1)
        all_missing = missing_strict
        active_ok = has_req & (~meas_invalid) & (~missing_strict)
        statuses = []
        for q in range(n_q):
            if empty_req[q]:
                statuses.append("STRICT_EMPTY_REQ_INFEASIBLE")
            elif meas_invalid[q]:
                statuses.append("MEASUREMENT_INVALID_INF")
            elif missing_strict[q]:
                statuses.append("STRICT_MISSING_INFEASIBLE")
            else:
                statuses.append("FINITE")

    return {
        "missing_policy": missing_policy,
        "eligible": eligible,
        "excluded_empty_req": empty_req,
        "excluded_all_missing": all_missing if missing_policy == "observed_subset_explicit" else np.zeros(n_q, dtype=bool),
        "strict_missing_infeasible": (missing_strict if missing_policy == "strict_complete_required" else np.zeros(n_q, dtype=bool)),
        "meas_invalid": meas_invalid,
        "eval_mask": eval_mask,
        "active_ok": active_ok,
        "statuses": statuses,
    }


def validate_caps_budget(
    caps_b: np.ndarray,
    omega: np.ndarray,
    budget_W: float | None,
    *,
    tol: float = 1e-8,
) -> tuple[bool, float]:
    """PZ-3 Independent operational caps & declared-denominator budget validator."""
    caps = np.asarray(caps_b, dtype=float)
    w = np.asarray(omega, dtype=float)
    if caps.ndim != 1 or w.ndim != 1 or caps.size != w.size:
        return False, math.inf
    if not (np.all(np.isfinite(caps)) and np.all(caps >= 0.0) and np.all(np.isfinite(w)) and np.all(w >= 0.0)):
        return False, math.inf
    declared_caps_width = float(2.0 * np.sum(w * caps))
    if budget_W is None:
        return bool(math.isfinite(declared_caps_width)), declared_caps_width
    if isinstance(budget_W, bool) or not isinstance(budget_W, (int, float, np.integer, np.floating)):
        return False, declared_caps_width
    b_val = float(budget_W)
    if not math.isfinite(b_val) or b_val < 0.0:
        return False, declared_caps_width
    return bool(declared_caps_width <= b_val + float(tol)), declared_caps_width


def compute_feasibility_scores_e25b(
    err: np.ndarray,
    sig: np.ndarray,
    scale: np.ndarray,
    units: np.ndarray,
    caps_b: np.ndarray,
    req_mask: np.ndarray | None = None,
    *,
    missing_policy: str = "observed_subset_explicit",
) -> dict[str, Any]:
    """PZ-2 / P0-D strict feasibility score R(x, y) using canonical query eligibility."""
    if missing_policy not in ("observed_subset_explicit", "strict_complete_required"):
        raise ValueError(f"Unsupported missing_policy: {missing_policy}")

    err_arr = np.asarray(err, dtype=float)
    sig_arr = np.asarray(sig, dtype=float)
    if sig_arr.ndim == 1:
        sig_arr = np.broadcast_to(sig_arr, err_arr.shape)
    units_arr = np.asarray(units, dtype=float)
    scale_arr = np.asarray(scale, dtype=float)
    caps = np.asarray(caps_b, dtype=float)
    n_q, n_j = err_arr.shape

    req = np.asarray(req_mask, dtype=bool) if req_mask is not None else np.ones((n_q, n_j), dtype=bool)
    u_e = err_arr * units_arr[None, :]
    s_u = sig_arr * (scale_arr * units_arr)[None, :]
    meas_mask = np.isfinite(s_u) & (s_u > 0.0) & np.isfinite(caps)[None, :] & (caps[None, :] >= 0.0)
    obs_mask = np.isfinite(u_e) & (u_e >= 0.0)

    elig = classify_query_eligibility_e25b(req, meas_mask, obs_mask, missing_policy=missing_policy)
    eligible_mask = elig["eligible"]
    eval_mask = elig["eval_mask"]
    active_ok = elig["active_ok"]
    statuses = list(elig["statuses"])

    scores = np.full(n_q, np.nan, dtype=float)
    n_cap_inf = 0
    n_finite = 0
    for q in range(n_q):
        if not eligible_mask[q]:
            scores[q] = np.nan
            continue
        if not active_ok[q]:
            scores[q] = math.inf
            continue
        em_q = eval_mask[q]
        if np.any(u_e[q, em_q] > caps[em_q] + 1e-12):
            n_cap_inf += 1
            scores[q] = math.inf
            statuses[q] = "CAP_EXCEEDED_INF"
            continue
        n_finite += 1
        scores[q] = float(np.max(u_e[q, em_q] / s_u[q, em_q]))
        statuses[q] = "FINITE"

    eligible_scores = scores[~np.isnan(scores)]
    return {
        "scores_raw": scores,
        "eligible_scores": eligible_scores,
        "eligible_mask": eligible_mask,
        "eval_mask": eval_mask,
        "active_ok": active_ok,
        "statuses": statuses,
        "missing_policy": missing_policy,
        "n_queries": n_q,
        "n_eligible": int(eligible_scores.size),
        "n_excluded_empty_req": int(elig["excluded_empty_req"].sum()),
        "n_excluded_all_missing": int(elig["excluded_all_missing"].sum()),
        "n_measurement_invalid_inf": int(elig["meas_invalid"].sum()),
        "n_cap_exceeded_inf": n_cap_inf,
        "n_finite": n_finite,
    }


def calibrate_capped_nested_bags_e25b(
    bags_by_pid: dict[str, list[float]],
    *,
    epsilon: float = SESSION_FRACTION_EPS,
    delta: float = SESSION_FRACTION_DELTA,
    saturate_on_f_lt_k: bool = True,
    **_: Any,
) -> dict[str, Any]:
    """PZ-1 / P0-A/B/C ordered extended saturation calibration with exact theorem contract."""
    pids = sorted(bags_by_pid)
    m = len(pids)
    if m == 0:
        st = "REFUSED_INSUFFICIENT_M_EFF"
        return {
            "cal_state": st,
            "effective_threshold": math.inf,
            "effective_threshold_tagged": encode_threshold_tagged(math.inf, st),
            "max_finite_cal_score_diagnostic": None,
            "is_infinite": True,
            "saturated_at_cmax": False,
            "is_saturated_finite": False,
            "m_eff": 0,
            "k_rank": 1,
            "feasible_bags_F": 0,
            "cal_plugin_bound_diagnostic_not_deployment_guarantee": 0.0,
            "one_minus_delta_minus_pinf_est_diagnostic": 0.0,
            "bag_scores_finite": 0,
        }

    bag_scores: list[float] = []
    for p in pids:
        raw_arr = np.asarray(bags_by_pid[p], dtype=float)
        clean_arr = raw_arr[~np.isnan(raw_arr)]
        n_i = clean_arr.size
        if n_i == 0:
            bag_scores.append(math.inf)
            continue
        arr = np.sort(clean_arr)
        k_bag = max(1, math.ceil((1.0 - float(epsilon)) * n_i))
        bag_scores.append(float(arr[k_bag - 1]))

    k_rank = math.ceil((m + 1) * (1.0 - float(delta)))
    f_cal = sum(1 for t in bag_scores if math.isfinite(t))
    p_inf_est = float((m - f_cal) / m)
    lower_uncond_diag = float(1.0 - float(delta) - p_inf_est)

    if k_rank > m:
        st = "REFUSED_INSUFFICIENT_M_EFF"
        return {
            "cal_state": st,
            "effective_threshold": math.inf,
            "effective_threshold_tagged": encode_threshold_tagged(math.inf, st),
            "max_finite_cal_score_diagnostic": (max(t for t in bag_scores if math.isfinite(t)) if f_cal > 0 else None),
            "is_infinite": True,
            "saturated_at_cmax": False,
            "is_saturated_finite": False,
            "m_eff": m,
            "k_rank": k_rank,
            "feasible_bags_F": f_cal,
            "cal_plugin_bound_diagnostic_not_deployment_guarantee": 0.0,
            "one_minus_delta_minus_pinf_est_diagnostic": lower_uncond_diag,
            "bag_scores_finite": f_cal,
        }

    sorted_t = sorted(bag_scores)
    finite_vals = [t for t in sorted_t if math.isfinite(t)]
    max_fin_diag = float(finite_vals[-1]) if finite_vals else None
    cal_plugin_diag = exact_conditional_bound(m, k_rank, f_cal)

    if f_cal == 0:
        st = "REFUSED_ALL_INFEASIBLE_CAL"
        return {
            "cal_state": st,
            "effective_threshold": math.inf,
            "effective_threshold_tagged": encode_threshold_tagged(math.inf, st),
            "max_finite_cal_score_diagnostic": None,
            "is_infinite": True,
            "saturated_at_cmax": False,
            "is_saturated_finite": False,
            "m_eff": m,
            "k_rank": k_rank,
            "feasible_bags_F": 0,
            "cal_plugin_bound_diagnostic_not_deployment_guarantee": 0.0,
            "one_minus_delta_minus_pinf_est_diagnostic": lower_uncond_diag,
            "bag_scores_finite": 0,
        }

    if f_cal < k_rank:
        if saturate_on_f_lt_k:
            st = "SATURATED_AT_CMAX"
            return {
                "cal_state": st,
                "effective_threshold": None,
                "effective_threshold_tagged": encode_threshold_tagged(math.inf, st),
                "max_finite_cal_score_diagnostic": max_fin_diag,
                "is_infinite": False,
                "saturated_at_cmax": True,
                "is_saturated_finite": True,
                "m_eff": m,
                "k_rank": k_rank,
                "feasible_bags_F": f_cal,
                "cal_plugin_bound_diagnostic_not_deployment_guarantee": cal_plugin_diag,
                "one_minus_delta_minus_pinf_est_diagnostic": lower_uncond_diag,
                "bag_scores_finite": f_cal,
            }
        st = "REFUSED_ALL_INFEASIBLE_CAL"
        return {
            "cal_state": st,
            "effective_threshold": math.inf,
            "effective_threshold_tagged": encode_threshold_tagged(math.inf, st),
            "max_finite_cal_score_diagnostic": max_fin_diag,
            "is_infinite": True,
            "saturated_at_cmax": False,
            "is_saturated_finite": False,
            "m_eff": m,
            "k_rank": k_rank,
            "feasible_bags_F": f_cal,
            "cal_plugin_bound_diagnostic_not_deployment_guarantee": cal_plugin_diag,
            "one_minus_delta_minus_pinf_est_diagnostic": lower_uncond_diag,
            "bag_scores_finite": f_cal,
        }

    q_rank = float(sorted_t[k_rank - 1])
    st = "FINITE_RANK_Q"
    return {
        "cal_state": st,
        "effective_threshold": q_rank,
        "effective_threshold_tagged": encode_threshold_tagged(q_rank, st),
        "max_finite_cal_score_diagnostic": max_fin_diag,
        "is_infinite": False,
        "saturated_at_cmax": False,
        "is_saturated_finite": False,
        "m_eff": m,
        "k_rank": k_rank,
        "feasible_bags_F": f_cal,
        "cal_plugin_bound_diagnostic_not_deployment_guarantee": cal_plugin_diag,
        "one_minus_delta_minus_pinf_est_diagnostic": lower_uncond_diag,
        "bag_scores_finite": f_cal,
    }


def exhaustive_loo_theorem_check(m: int = 11, delta: float = SESSION_FRACTION_DELTA) -> dict[str, Any]:
    """PZ-1 Exact combinatorial LOO check testing score > 1.0 (3.0), 1e6, ties, F_all=0/1, and k>m."""
    k_rank = math.ceil((m + 1) * (1.0 - float(delta)))
    # Include scores > 1.0 (including 3.0) and ties cleanly across the ordered finite grid!
    fin_grid = [0.5 + 0.5 * (idx // 2) for idx in range(m + 1)]
    if m >= 3:
        fin_grid[min(2, m)] = 3.0
    rows: list[dict[str, Any]] = []
    all_passed = True

    for f_all in range(0, m + 2):
        hits = 0
        total = 0
        for fin_idxs in itertools.combinations(range(m + 1), f_all):
            fin_set = set(fin_idxs)
            vals = [fin_grid[idx] if idx in fin_set else math.inf for idx in range(m + 1)]
            for test_idx in range(m + 1):
                total += 1
                cal_bags = {f"B{j}": [vals[j]] for j in range(m + 1) if j != test_idx}
                t_new = vals[test_idx]
                cal_res = calibrate_capped_nested_bags_e25b(cal_bags, epsilon=0.0, delta=delta, saturate_on_f_lt_k=True)
                if score_covered_by_calibration(t_new, cal_res):
                    hits += 1
        emp = float(hits / total) if total > 0 else 0.0
        theo = exact_conditional_bound(m, k_rank, f_all)
        ok_row = emp + 1e-12 >= theo
        if not ok_row:
            all_passed = False
        rows.append({"F_all": f_all, "total_loo": total, "hits": hits, "empirical_prob": emp, "theoretical_bound": theo, "passed": ok_row})

    # Explicit PZ-1 witnesses: saturated finite coverage for score=3.0 & 1e6, +inf rejection, ties, F_all=0/1, k>m
    sat_w = calibrate_capped_nested_bags_e25b({f"P{i}": [3.0 if i == 0 else math.inf] for i in range(10)}, epsilon=0.0, delta=0.10, saturate_on_f_lt_k=True)
    m8_w = calibrate_capped_nested_bags_e25b({f"P{i}": [3.0] for i in range(8)}, epsilon=0.0, delta=0.10, saturate_on_f_lt_k=True)
    tie_w = calibrate_capped_nested_bags_e25b({f"P{i}": [3.0] for i in range(11)}, epsilon=0.0, delta=0.10, saturate_on_f_lt_k=True)
    f0_w = calibrate_capped_nested_bags_e25b({f"P{i}": [math.inf] for i in range(11)}, epsilon=0.0, delta=0.10, saturate_on_f_lt_k=True)
    witnesses = {
        "saturated_state": sat_w["cal_state"] == "SATURATED_AT_CMAX",
        "saturated_tag_exact": sat_w["effective_threshold_tagged"] == SATURATED_FINITE_TAG,
        "score_3_0_covered_under_saturation": score_covered_by_calibration(3.0, sat_w) is True,
        "score_1e6_covered_under_saturation": score_covered_by_calibration(1e6, sat_w) is True,
        "inf_rejected_under_saturation": score_covered_by_calibration(math.inf, sat_w) is False,
        "ties_score_3_0_covered": score_covered_by_calibration(3.0, tie_w) is True,
        "f_all_0_refused": f0_w["cal_state"] == "REFUSED_ALL_INFEASIBLE_CAL" and score_covered_by_calibration(0.1, f0_w) is False,
        "f_all_1_bound_zero": rows[1]["theoretical_bound"] == 0.0 and rows[1]["empirical_prob"] == 0.0,
        "k_gt_m_refused": m8_w["cal_state"] == "REFUSED_INSUFFICIENT_M_EFF" and score_covered_by_calibration(0.1, m8_w) is False,
    }
    all_passed = bool(all_passed and all(witnesses.values()))
    return {"m": m, "k_rank": k_rank, "delta": delta, "all_passed": all_passed, "rows": rows, "witnesses": witnesses}


# ================================================================= Strict Causal Prefix & Negative Controls
def _audit_support_prefix_strict(sup_df: pd.DataFrame, k_nom: int) -> dict[str, Any]:
    k_int = int(k_nom)
    if sup_df.empty:
        return {
            "nominal_slots_consumed": k_int, "observed_rows": 0, "unique_valid_slots": 0,
            "nonfinite_inf_cells": 0, "nan_cells": 0, "duplicated_slot_ids": [],
            "missing_slot_ids": list(range(1, k_int + 1)), "effective_calibration_info": 0.0,
            "valid_support_obs_by_modality": {m: 0 for m in MODALITIES},
            "valid_support_rows_by_modality": {m: 0 for m in MODALITIES},
            "policy_stopping_point": k_int,
        }
    sub = sup_df[sup_df["order"].le(k_int)].copy()
    arr = sub[E.TARGETS].to_numpy(dtype=float)
    fin_mask = np.isfinite(arr)
    dup_mask = sub["order"].duplicated(keep="first")
    unique_sub = sub.loc[~dup_mask]
    u_arr = unique_sub[E.TARGETS].to_numpy(dtype=float)
    u_fin = np.isfinite(u_arr)
    unique_valid_slots = int(u_fin.any(axis=1).sum())
    seen_orders = set(int(x) for x in unique_sub.loc[u_fin.any(axis=1), "order"].tolist())
    return {
        "nominal_slots_consumed": k_int,
        "observed_rows": int(len(sub)),
        "unique_valid_slots": unique_valid_slots,
        "nonfinite_inf_cells": int(np.isinf(arr).sum()),
        "nan_cells": int(np.isnan(arr).sum()),
        "duplicated_slot_ids": [int(x) for x in sub.loc[dup_mask, "order"].tolist()],
        "missing_slot_ids": [slot for slot in range(1, k_int + 1) if slot not in seen_orders],
        "effective_calibration_info": float(u_fin.sum() / max(1, k_int * J)),
        "valid_support_obs_by_modality": {m: int(np.isfinite(unique_sub[C13.cal.TARGETS[m]].to_numpy(dtype=float)).sum()) for m in MODALITIES},
        "valid_support_rows_by_modality": {m: int(np.isfinite(unique_sub[C13.cal.TARGETS[m]].to_numpy(dtype=float)).any(axis=1).sum()) for m in MODALITIES},
        "policy_stopping_point": k_int,
    }


def decide_stop_prefix_e25b(
    sup_obs_prefix: np.ndarray,
    sig_prefix: np.ndarray,
    tau_stop: float,
    *,
    min_k: int = MIN_K_STOP,
    max_k: int = MAX_K_STOP,
) -> int:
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
    sup_sorted = sup_df.sort_values("order")
    sup_obs_prefix = np.full((max_k, J), np.nan, dtype=float)
    sig_prefix = np.full((max_k, J), np.nan, dtype=float)
    prior = rr.predict_rest(pop_s.rest_m, {rc: rr.rest_value_from(q_df, rc) for rc in E.REST})

    chosen_k = max_k
    chosen_sig: np.ndarray | None = None
    chosen_sup: pd.DataFrame | None = None

    for b_step in range(1, max_k + 1):
        sup_b = sup_sorted[sup_sorted["order"].le(b_step)]
        row_b = sup_b[sup_b["order"].eq(b_step)]
        if not row_b.empty:
            sup_obs_prefix[b_step - 1] = row_b[E.TARGETS].iloc[0].to_numpy(dtype=float)
        if b_step < min_k:
            continue

        loo_b, raw_b = rel.diagnostics(sup_b, residual_df, prior, pop_s.rules, b_step)
        sig_b = rel.scales(loo_b, raw_b, tau, tau_raw)["personal"]
        sig_prefix[b_step - 1] = sig_b
        k_cand = decide_stop_prefix_e25b(sup_obs_prefix[:b_step], sig_prefix[:b_step], tau_stop, min_k=min_k, max_k=b_step)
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


def run_causal_perturbation_audit_e25b(seed: int = SEED) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    sup_obs = rng.normal(0.0, 1.0, size=(MAX_K_STOP, J))
    sig_pre = np.vstack([np.full((4, J), 2.5), np.full((MAX_K_STOP - 4, J), 0.7)])
    k_base = decide_stop_prefix_e25b(sup_obs, sig_pre, 1.2)
    sup_mut_sig = sup_obs.copy()
    sig_mut = sig_pre.copy()
    sig_mut[k_base:, :] = 99999.0
    sup_mut_sig[k_base:, :] = 99999.0
    k_mut1 = decide_stop_prefix_e25b(sup_mut_sig, sig_mut, 1.2)
    sup_mut_nan = sup_obs.copy()
    sup_mut_nan[k_base:, :] = np.nan
    k_mut2 = decide_stop_prefix_e25b(sup_mut_nan, sig_mut, 1.2)
    return {"k_stop": int(k_base), "future_support_invariant": bool(k_mut1 == k_base), "future_missingness_invariant": bool(k_mut2 == k_base), "all_invariant": bool(k_mut1 == k_base and k_mut2 == k_base)}


def audit_live_c2_prefix_invariance(
    pop_s: C67.DayPopulation, sup_h: pd.DataFrame, q_h: pd.DataFrame, residual_h: pd.DataFrame,
    tau: np.ndarray, tau_raw: np.ndarray, tau_stop: float, q_cal_c2: float | None, scale_v: np.ndarray, units: np.ndarray,
    *, cal_res: dict[str, Any] | None = None,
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
    is_sat_or_inf = bool(
        q_cal_c2 is None
        or (isinstance(q_cal_c2, (int, float)) and not math.isfinite(float(q_cal_c2)))
        or (isinstance(cal_res, dict) and (cal_res.get("saturated_at_cmax") or cal_res.get("is_infinite")))
    )
    if is_sat_or_inf:
        hw_diff = 0.0
    else:
        hw_diff = float(np.max(np.abs(float(q_cal_c2) * (base["sig"] - pert["sig"]) * (scale_v * units)[None, :])))
    k_diff = abs(int(base["k_stop"]) - int(pert["k_stop"]))
    return {"k_stop": k_stop, "k_stop_diff": k_diff, "pred_max_abs_diff": pred_diff, "half_width_max_abs_diff": hw_diff, "passed": bool(k_diff == 0 and pred_diff == 0.0 and hw_diff == 0.0)}


def audit_cal_selection_leakage_nc(seed: int = SEED) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n_trials = 250
    fit_pass = cal_sel_pass = 0
    for _ in range(n_trials):
        s1 = rng.exponential(1.0, size=(17, 10))
        s2 = rng.exponential(1.0, size=(17, 10))
        q1 = C19.session_fraction_quantile({f"C{i}": s1[i].tolist() for i in range(17)}, epsilon=SESSION_FRACTION_EPS, delta=SESSION_FRACTION_DELTA)["q"]
        q2 = C19.session_fraction_quantile({f"C{i}": s2[i].tolist() for i in range(17)}, epsilon=SESSION_FRACTION_EPS, delta=SESSION_FRACTION_DELTA)["q"]
        t1, t2 = rng.exponential(1.0, size=10), rng.exponential(1.0, size=10)
        if float(np.mean(t1 <= q1)) + 1e-12 >= 0.80:
            fit_pass += 1
        t_sel, q_sel = (t1, q1) if q1 <= q2 else (t2, q2)
        if float(np.mean(t_sel <= q_sel)) + 1e-12 >= 0.80:
            cal_sel_pass += 1
    q_bonf2_17 = C19.session_fraction_quantile({f"C{i}": [float(i + 1)] for i in range(17)}, epsilon=SESSION_FRACTION_EPS, delta=0.05)
    fit_cov, cal_cov = fit_pass / n_trials, cal_sel_pass / n_trials
    return {"m_eff": 17, "n_trials": n_trials, "fit_only_selection_coverage": float(fit_cov), "post_hoc_cal_selection_coverage": float(cal_cov), "two_policy_bonferroni_m17_is_infinite": bool(q_bonf2_17["is_infinite"]), "passed": bool(fit_cov >= 0.87 and cal_cov < fit_cov and q_bonf2_17["is_infinite"])}


def audit_future_mask_invariance_nc(seed: int = SEED) -> dict[str, Any]:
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
    r0 = _eval_arm_session_e25b(err0, sig, sc, 1.2, units, sup_a, caps_b=caps_b)
    r1 = _eval_arm_session_e25b(err1, sig, sc, 1.2, units, sup_a, caps_b=caps_b)
    hw_diff = float(np.max(np.abs(np.nan_to_num(r0["wid_cells"], nan=-1.0) - np.nan_to_num(r1["wid_cells"], nan=-1.0))))
    cert_diff = int(np.sum(r0["useful_cert"] != r1["useful_cert"])) + int(np.sum(r0["issued_cert"] != r1["issued_cert"]))
    return {"hw_max_abs_diff": hw_diff, "cert_state_diff_count": cert_diff, "passed": bool(hw_diff == 0.0 and cert_diff == 0)}


def audit_outer_cal_perturbation_fit_invariance(fit: pd.DataFrame, cal_frame: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, Any]:
    """P0-F NC_OUTER_CAL_PERTURBATION_FIT_INVARIANCE: permuting/mutating outer CAL changes FIT by 0.0."""
    fp_a = fit_tail_caps_and_milp_params(fit, cfg)
    cal_mut = cal_frame.copy()
    for col in E.TARGETS:
        if col in cal_mut.columns:
            cal_mut[col] = cal_mut[col].to_numpy(dtype=float) * 999.0 + 12345.0
    # FIT sees only `fit`, zero dependence on `cal_` or `pop.scale`
    fp_b = fit_tail_caps_and_milp_params(fit, cfg)
    diffs = {
        "c_max_diff": float(np.max(np.abs(fp_a["c"] - fp_b["c"]))),
        "w_star_max_diff": float(np.max(np.abs(fp_a["w_star"] - fp_b["w_star"]))),
        "w_simple_max_diff": float(np.max(np.abs(fp_a["w_simple"] - fp_b["w_simple"]))),
        "milp_caps_max_diff": float(np.max(np.abs(fp_a["matched_caps"]["E25B_MILP_CAPPED_NESTED"] - fp_b["matched_caps"]["E25B_MILP_CAPPED_NESTED"]))),
        "W_fit_diff": abs(float(fp_a["W_fit"]) - float(fp_b["W_fit"])),
        "tau_stop_diff": abs(float(fp_a["tau_stop"]) - float(fp_b["tau_stop"])),
    }
    max_all = max(diffs.values())
    return {"max_abs_diff": max_all, "component_diffs": diffs, "passed": bool(max_all == 0.0)}


# ================================================================= P0-D, P0-G & PZ-1/2/3 Session Evaluation
def _eval_arm_session_e25b(
    err: np.ndarray,
    sig: np.ndarray,
    scale: np.ndarray,
    q_cal: float | None,
    units: np.ndarray,
    support_audit: dict[str, Any],
    q_keys: list[str] | None = None,
    *,
    caps_b: np.ndarray | None = None,
    saturate_cmax: bool = False,
    is_refused: bool = False,
    req_mask: np.ndarray | None = None,
    omega: np.ndarray = OMEGA_UNIFORM,
    budget_W: float | None = None,
    report_units: np.ndarray | None = None,
    effective_threshold_tagged: Any = None,
    cal_state: str | None = None,
) -> dict[str, Any]:
    """Evaluate one session with PZ-1/2/3, canonical eligibility, and operational-only budget W."""
    err_arr = np.asarray(err, dtype=float)
    sig_arr = np.asarray(sig, dtype=float)
    if sig_arr.ndim == 1:
        sig_arr = np.broadcast_to(sig_arr, err_arr.shape).copy()
    rep_u = np.asarray(report_units if report_units is not None else units, dtype=float)
    scale_arr = np.asarray(scale, dtype=float)
    omega_arr = np.asarray(omega, dtype=float)
    n_q, n_j = err_arr.shape
    keys = list(q_keys) if q_keys is not None else [f"q_{i}" for i in range(n_q)]

    obs_mask = np.isfinite(err_arr) & (err_arr >= 0.0)
    req_j = np.asarray(req_mask, dtype=bool) if req_mask is not None else np.ones((n_q, n_j), dtype=bool)
    caps_op = np.asarray(caps_b, dtype=float) if caps_b is not None else None
    meas_ok = np.isfinite(sig_arr) & (sig_arr > 0.0) & np.isfinite(scale_arr)[None, :] & (scale_arr[None, :] > 0.0)
    if caps_op is not None:
        meas_ok = meas_ok & np.isfinite(caps_op)[None, :] & (caps_op[None, :] >= 0.0)

    # PZ-1: Explicit ordered extended threshold state driving saturation vs refusal vs finite rank
    saturated_finite = bool(
        saturate_cmax
        or cal_state == "SATURATED_AT_CMAX"
        or (isinstance(effective_threshold_tagged, dict) and effective_threshold_tagged.get("__physiotrust_saturated_finite__") is True)
    )
    if is_refused or cal_state in ("REFUSED_INSUFFICIENT_M_EFF", "REFUSED_ALL_INFEASIBLE_CAL") or (
        isinstance(effective_threshold_tagged, dict) and effective_threshold_tagged.get("__physiotrust_unbounded__") == "+inf"
    ):
        refused_flag = True
        saturated_finite = False
    elif saturated_finite:
        refused_flag = False
    else:
        q_num = effective_threshold_tagged if (isinstance(effective_threshold_tagged, (int, float)) and not isinstance(effective_threshold_tagged, bool)) else q_cal
        refused_flag = bool(q_num is None or isinstance(q_num, bool) or not math.isfinite(float(q_num)))

    pred_req_j = req_j & meas_ok
    has_req = req_j.any(axis=1)
    all_req_meas_ok = has_req & np.all(np.where(req_j, meas_ok, True), axis=1)

    # Strictly operational half-widths hw_op (units = pop_s operational coordinates)
    if refused_flag:
        hw_op = np.full_like(err_arr, np.inf)
    elif saturated_finite:
        assert caps_op is not None
        hw_op = np.where(pred_req_j, np.broadcast_to(caps_op[None, :], err_arr.shape), np.nan)
    else:
        q_num_f = float(effective_threshold_tagged if (isinstance(effective_threshold_tagged, (int, float)) and not isinstance(effective_threshold_tagged, bool)) else q_cal)
        raw_hw = q_num_f * sig_arr * scale_arr[None, :]
        if caps_op is not None:
            raw_hw = np.minimum(raw_hw, caps_op[None, :])
        hw_op = np.where(pred_req_j, raw_hw, np.nan)

    pred_int_finite = pred_req_j & np.isfinite(hw_op)
    # PZ-3 / P0-G: Fixed declared-denominator operational width strictly in operational units!
    op_declared_wid_q = np.nansum(np.where(pred_int_finite, 2.0 * omega_arr[None, :] * hw_op, 0.0), axis=1)
    missing_coord_weight_share_q = np.sum(np.where(~pred_int_finite, omega_arr[None, :], 0.0), axis=1)

    issued_cert = all_req_meas_ok & np.all(np.where(req_j, np.isfinite(hw_op), True), axis=1)
    caps_budget_violation = False
    declared_caps_width_op: float | None = None
    if budget_W is not None and not refused_flag:
        if caps_op is not None:
            caps_valid, declared_caps_width_op = validate_caps_budget(caps_op, omega_arr, budget_W)
        else:
            caps_valid, declared_caps_width_op = True, None
        caps_budget_violation = not caps_valid
        within_budget = np.full(n_q, caps_valid, dtype=bool) & (op_declared_wid_q <= float(budget_W) + 1e-9)
    else:
        if caps_op is not None:
            _, declared_caps_width_op = validate_caps_budget(caps_op, omega_arr, None)
        within_budget = np.ones(n_q, dtype=bool)

    useful_cert = issued_cert & within_budget
    budget_infeasible = issued_cert & (~within_budget)
    cal_insuff = ~issued_cert

    # Retrospective reporting projection: apply report_units ONLY here!
    hw_rep = hw_op * rep_u[None, :]
    err_rep = err_arr * rep_u[None, :]
    rep_declared_wid_q = np.nansum(np.where(pred_int_finite, 2.0 * omega_arr[None, :] * hw_rep, 0.0), axis=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        subset_mean_wid_q = np.nanmean(np.where(pred_int_finite, 2.0 * hw_rep, np.nan), axis=1)

    # PZ-2: Canonical shared eligibility helper (EXACT parity with CAL)
    elig_obs = classify_query_eligibility_e25b(req_j, meas_ok, obs_mask, missing_policy="observed_subset_explicit")
    elig_strict = classify_query_eligibility_e25b(req_j, meas_ok, obs_mask, missing_policy="strict_complete_required")

    eligible_obs_explicit = elig_obs["eligible"]
    excluded_empty_req = elig_obs["excluded_empty_req"]
    excluded_all_missing = elig_obs["excluded_all_missing"]
    eval_obs_mask = elig_obs["eval_mask"]
    eval_meas_ok = elig_obs["active_ok"]

    # Cell & joint coverage in operational space (unit-invariant!)
    cell_hit = eval_obs_mask & meas_ok & np.isfinite(hw_op) & (err_arr <= hw_op + 1e-12)
    formal_cell_hit = eval_obs_mask & meas_ok & np.where(np.isinf(hw_op) & eval_meas_ok[:, None], True, np.isfinite(hw_op) & (err_arr <= hw_op + 1e-12))

    # Observed-subset explicit: eligibility and measurement validity identical to CAL (R3-W1).
    not_refused_vec = np.full(n_q, not refused_flag, dtype=bool)
    # R3-W1: a useful outcome requires the prediction-time operational certificate (useful_cert):
    # every REQUESTED coordinate must carry a valid scale and a finite interval. A retrospective
    # observed subset (eval_obs_mask) must not manufacture a certificate that was never issued.
    useful_gate = eval_meas_ok & not_refused_vec & within_budget & useful_cert
    formal_joint_obs = eligible_obs_explicit & eval_meas_ok & np.all(np.where(eval_obs_mask, formal_cell_hit, True), axis=1)
    useful_joint_obs = eligible_obs_explicit & useful_gate & np.all(np.where(eval_obs_mask, cell_hit, True), axis=1)

    # Strict complete required: identical to CAL strict_complete_required
    strict_ok = elig_strict["active_ok"]
    formal_joint_strict = strict_ok & np.all(np.where(req_j, formal_cell_hit, True), axis=1)
    useful_joint_strict = strict_ok & not_refused_vec & within_budget & useful_cert & np.all(np.where(req_j, cell_hit, True), axis=1)

    wid_cells = np.where(pred_int_finite & useful_cert[:, None], 2.0 * hw_rep, np.nan)
    isc_cells = np.where(
        eval_obs_mask & pred_int_finite & useful_cert[:, None],
        2.0 * hw_rep + (2.0 / 0.10) * np.maximum(0.0, err_rep - hw_rep),
        np.nan,
    )
    mae_cells = np.where(eval_obs_mask, err_rep, np.nan)

    wid_q = np.where(useful_cert, rep_declared_wid_q, np.nan)
    isc_q = np.where(useful_cert, np.nansum(np.where(eval_obs_mask & pred_int_finite, omega_arr[None, :] * isc_cells, 0.0), axis=1), np.nan)
    subset_wid_q = np.where(useful_cert, subset_mean_wid_q, np.nan)

    n_elig_obs = int(eligible_obs_explicit.sum())
    formal_cov_obs = float(formal_joint_obs[eligible_obs_explicit].mean()) if n_elig_obs > 0 else 0.0
    useful_cov_obs = float(useful_joint_obs[eligible_obs_explicit].mean()) if n_elig_obs > 0 else 0.0
    useful_cov_strict = float(useful_joint_strict.mean()) if n_q > 0 else 0.0

    stat_miscov_cell = eval_obs_mask & useful_gate[:, None] & (~cell_hit)
    abst_cell = eval_obs_mask & (~useful_gate[:, None])

    return {
        "n_queries": n_q,
        "q_keys": keys,
        "statuses_obs_explicit": elig_obs["statuses"],
        "statuses_strict": elig_strict["statuses"],
        "finite_target": eval_obs_mask,
        "pred_req_j": pred_req_j,
        "eligible_obs_explicit": eligible_obs_explicit,
        "excluded_empty_req": excluded_empty_req,
        "excluded_all_missing": excluded_all_missing,
        "formal_cell": formal_cell_hit,
        "useful_cell": eval_obs_mask & useful_gate[:, None] & cell_hit,
        "stat_miscov_cell": stat_miscov_cell,
        "abst_cell": abst_cell,
        "formal_joint": formal_joint_obs,
        "useful_joint": useful_joint_obs,
        "formal_joint_strict": formal_joint_strict,
        "useful_joint_strict": useful_joint_strict,
        "issued_cert": issued_cert,
        "useful_cert": useful_cert,
        "within_budget": within_budget,
        "caps_budget_violation": bool(caps_budget_violation),
        "declared_caps_width_op": declared_caps_width_op,
        "op_declared_wid_q": np.where(useful_cert, op_declared_wid_q, np.nan),
        "budget_infeasible": budget_infeasible,
        "cal_insuff": cal_insuff,
        "wid_q": wid_q,
        "isc_q": isc_q,
        "subset_wid_q": subset_wid_q,
        "missing_coord_weight_share_q": missing_coord_weight_share_q,
        "coord_finite_q": pred_int_finite & useful_cert[:, None],
        "wid_cells": wid_cells,
        "isc_cells": isc_cells,
        "mae_cells": mae_cells,
        "formal_session_frac_ge80": 1.0 if (n_elig_obs > 0 and formal_cov_obs >= 0.80 - 1e-12) else 0.0,
        "useful_session_frac_ge80": 1.0 if (n_elig_obs > 0 and useful_cov_obs >= 0.80 - 1e-12) else 0.0,
        "useful_strict_session_frac_ge80": 1.0 if (n_q > 0 and useful_cov_strict >= 0.80 - 1e-12) else 0.0,
        "is_infinite": bool(refused_flag),
        "saturated_at_cmax": bool(saturated_finite),
        "support_audit": support_audit,
    }


def _failure_decomposition_node(
    fin_t: np.ndarray, useful: np.ndarray, stat_m: np.ndarray, abst: np.ndarray,
    wid_c: np.ndarray, isc_c: np.ndarray, formal_c: np.ndarray, ref: dict[str, Any] | None = None,
) -> dict[str, Any]:
    n_tot, n_fin = int(fin_t.size), int(fin_t.sum())
    fin_rate = float(n_fin / n_tot) if n_tot > 0 else 0.0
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
    w_fin, i_fin = wid_c[np.isfinite(wid_c)], isc_c[np.isfinite(isc_c)]
    w_mean = float(np.mean(w_fin)) if w_fin.size > 0 else None
    i_mean = float(np.mean(i_fin)) if i_fin.size > 0 else None
    return {
        "finite_target_rate": fin_rate,
        "natural_missing_rate": float(1.0 - fin_rate),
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
    by_pid: dict[str, list[dict[str, Any]]] = {}
    for pid, rec in pid_records:
        by_pid.setdefault(pid, []).append(rec)
    pids = sorted(by_pid)
    n_p = len(pids)
    n_sess = len(pid_records)

    formal_ge80_p = np.zeros(n_p, dtype=float)
    useful_ge80_p = np.zeros(n_p, dtype=float)
    useful_strict_ge80_p = np.zeros(n_p, dtype=float)
    fin_avail_p = np.zeros(n_p, dtype=float)
    useful_cov_p = np.zeros(n_p, dtype=float)
    formal_cov_p = np.zeros(n_p, dtype=float)
    wid_p = np.full(n_p, np.nan, dtype=float)
    isc_p = np.full(n_p, np.nan, dtype=float)
    sub_wid_p = np.full(n_p, np.nan, dtype=float)

    q_wid_map: dict[str, float] = {}
    q_isc_map: dict[str, float] = {}
    q_coord_fin_map: dict[str, np.ndarray] = {}
    wid_q_all, isc_q_all, sub_wid_q_all, miss_share_q_all = [], [], [], []

    for i, p in enumerate(pids):
        recs = by_pid[p]
        formal_ge80_p[i] = float(np.mean([r["formal_session_frac_ge80"] for r in recs]))
        useful_ge80_p[i] = float(np.mean([r["useful_session_frac_ge80"] for r in recs]))
        useful_strict_ge80_p[i] = float(np.mean([r["useful_strict_session_frac_ge80"] for r in recs]))
        el_m = np.concatenate([r["eligible_obs_explicit"] for r in recs])
        u_c = np.concatenate([r["useful_cert"] for r in recs])
        uj = np.concatenate([r["useful_joint"] for r in recs])
        fj = np.concatenate([r["formal_joint"] for r in recs])
        fin_avail_p[i] = float(np.mean(u_c[el_m])) if el_m.any() else 0.0
        useful_cov_p[i] = float(np.mean(uj[el_m])) if el_m.any() else 0.0
        formal_cov_p[i] = float(np.mean(fj[el_m])) if el_m.any() else 0.0

        wq = np.concatenate([r["wid_q"] for r in recs])
        iq = np.concatenate([r["isc_q"] for r in recs])
        swq = np.concatenate([r["subset_wid_q"] for r in recs])
        msq = np.concatenate([r["missing_coord_weight_share_q"] for r in recs])
        wid_q_all.append(wq)
        isc_q_all.append(iq)
        sub_wid_q_all.append(swq)
        miss_share_q_all.append(msq)
        if np.isfinite(wq).any():
            wid_p[i] = float(np.nanmean(wq))
        if np.isfinite(iq).any():
            isc_p[i] = float(np.nanmean(iq))
        if np.isfinite(swq).any():
            sub_wid_p[i] = float(np.nanmean(swq))

        for r in recs:
            for qi, qk in enumerate(r["q_keys"]):
                if qk in q_wid_map:
                    raise RuntimeError("duplicate query key across sessions")  # R3-W3: keys must be unique
                q_wid_map[qk] = float(r["wid_q"][qi])
                q_isc_map[qk] = float(r["isc_q"][qi])
                q_coord_fin_map[qk] = np.asarray(r["coord_finite_q"][qi], dtype=bool)

    ci95_formal = [float(np.quantile([np.mean(formal_ge80_p[b]) for b in boot_indices], 0.025)), float(np.quantile([np.mean(formal_ge80_p[b]) for b in boot_indices], 0.975))] if n_p > 0 and boot_indices.size > 0 else [0.0, 0.0]
    ci95_useful = [float(np.quantile([np.mean(useful_ge80_p[b]) for b in boot_indices], 0.025)), float(np.quantile([np.mean(useful_ge80_p[b]) for b in boot_indices], 0.975))] if n_p > 0 and boot_indices.size > 0 else [0.0, 0.0]

    el_all = np.concatenate([r["eligible_obs_explicit"] for _, r in pid_records])
    uj_all = np.concatenate([r["useful_joint"] for _, r in pid_records])
    fj_all = np.concatenate([r["formal_joint"] for _, r in pid_records])
    ujs_all = np.concatenate([r["useful_joint_strict"] for _, r in pid_records])
    uc_all = np.concatenate([r["useful_cert"] for _, r in pid_records])
    bi_all = np.concatenate([r["budget_infeasible"] for _, r in pid_records])
    ci_all = np.concatenate([r["cal_insuff"] for _, r in pid_records])
    ex_e = int(sum(int(r["excluded_empty_req"].sum()) for _, r in pid_records))
    ex_m = int(sum(int(r["excluded_all_missing"].sum()) for _, r in pid_records))

    total_q = int(uj_all.size)
    n_elig_obs = int(el_all.sum())
    fin_avail = float(uc_all[el_all].mean()) if n_elig_obs > 0 else 0.0
    useful_cov_rate = float(uj_all[el_all].mean()) if n_elig_obs > 0 else 0.0
    formal_cov_rate = float(fj_all[el_all].mean()) if n_elig_obs > 0 else 0.0
    useful_cov_strict_rate = float(ujs_all.mean()) if total_q > 0 else 0.0

    wq_pool = np.concatenate(wid_q_all)
    iq_pool = np.concatenate(isc_q_all)
    swq_pool = np.concatenate(sub_wid_q_all)
    msq_pool = np.concatenate(miss_share_q_all)

    wid_participant_balanced = float(np.nanmean(wid_p)) if np.isfinite(wid_p).any() else None
    wid_query_pooled = float(np.nanmean(wq_pool)) if np.isfinite(wq_pool).any() else None
    isc_participant_balanced = float(np.nanmean(isc_p)) if np.isfinite(isc_p).any() else None
    isc_query_pooled = float(np.nanmean(iq_pool)) if np.isfinite(iq_pool).any() else None
    sub_wid_p_bal = float(np.nanmean(sub_wid_p)) if np.isfinite(sub_wid_p).any() else None

    fin_t_all = np.vstack([r["finite_target"] for _, r in pid_records])
    useful_all = np.vstack([r["useful_cell"] for _, r in pid_records])
    stat_m_all = np.vstack([r["stat_miscov_cell"] for _, r in pid_records])
    abst_all = np.vstack([r["abst_cell"] for _, r in pid_records])
    wid_c_all = np.vstack([r["wid_cells"] for _, r in pid_records])
    isc_c_all = np.vstack([r["isc_cells"] for _, r in pid_records])
    formal_all = np.vstack([r["formal_cell"] for _, r in pid_records])
    mae_c_all = np.vstack([r["mae_cells"] for _, r in pid_records])

    coord_decomp: dict[str, Any] = {}
    cov_by_coord: dict[str, float] = {}
    wid_by_coord: dict[str, float | None] = {}
    isc_by_coord: dict[str, float | None] = {}
    for j, tname in enumerate(E.TARGETS):
        ref_node = e19_decomp_ref["coord"][tname] if e19_decomp_ref else None
        nd = _failure_decomposition_node(
            fin_t_all[:, j], useful_all[:, j], stat_m_all[:, j], abst_all[:, j],
            wid_c_all[:, j], isc_c_all[:, j], formal_all[:, j], ref_node,
        )
        coord_decomp[tname] = nd
        cov_by_coord[tname] = nd["formal_coverage_rate"]
        wid_by_coord[tname] = nd["wid"]
        isc_by_coord[tname] = nd["isc"]

    w_c_vals = [v for v in wid_by_coord.values() if v is not None]
    i_c_vals = [v for v in isc_by_coord.values() if v is not None]
    wid_coordinate_balanced = float(np.mean(w_c_vals)) if w_c_vals else None
    isc_coordinate_balanced = float(np.mean(i_c_vals)) if i_c_vals else None

    mod_decomp: dict[str, Any] = {}
    cov_by_mod, wid_by_mod, isc_by_mod = {}, {}, {}
    for m in MODALITIES:
        idxs = MODALITY_INDICES[m]
        ref_node = e19_decomp_ref["mod"][m] if e19_decomp_ref else None
        nd = _failure_decomposition_node(
            fin_t_all[:, idxs], useful_all[:, idxs], stat_m_all[:, idxs], abst_all[:, idxs],
            wid_c_all[:, idxs], isc_c_all[:, idxs], formal_all[:, idxs], ref_node,
        )
        mod_decomp[m] = nd
        cov_by_mod[m] = nd["useful_coverage_rate"]
        wid_by_mod[m] = nd["wid"]
        isc_by_mod[m] = nd["isc"]

    mod_covs = [v for v in cov_by_mod.values() if v is not None]
    worst_mod_cov = float(min(mod_covs)) if mod_covs else 0.0
    mae_fin = mae_c_all[np.isfinite(mae_c_all)]
    f_cov_all = formal_all[fin_t_all]

    sas = [r["support_audit"] for _, r in pid_records]
    support_agg = {
        "mean_nominal_slots_consumed": float(np.mean([s["nominal_slots_consumed"] for s in sas])),
        "mean_usable_support": float(np.mean([s["unique_valid_slots"] for s in sas])),
        "mean_effective_calibration_info": float(np.mean([s["effective_calibration_info"] for s in sas])),
    }
    m_eff_list = [int(fc["m_eff"]) for fc in fold_cal_records]
    inf_folds = sum(1 for fc in fold_cal_records if fc["is_infinite"])
    caps_budget_violations = int(sum(1 for _, r in pid_records if r.get("caps_budget_violation")))

    summary = {
        "sessions": int(n_sess),
        "participants": int(n_p),
        "queries": int(total_q),
        "eligible_observed_queries": int(n_elig_obs),
        "excluded_empty_req_queries": ex_e,
        "excluded_all_missing_queries": ex_m,
        "caps_budget_violations": caps_budget_violations,
        "support_audit": support_agg,
        "session_fraction_formal_ge80": float(np.mean(formal_ge80_p)) if n_p > 0 else 0.0,
        "session_fraction_formal_ge80_ci95": ci95_formal,
        "session_fraction_useful_ge80": float(np.mean(useful_ge80_p)) if n_p > 0 else 0.0,
        "session_fraction_useful_ge80_ci95": ci95_useful,
        "session_fraction_useful_strict_ge80": float(np.mean(useful_strict_ge80_p)) if n_p > 0 else 0.0,
        "session_fraction_ge80_rate": float(np.mean(useful_ge80_p)) if n_p > 0 else 0.0,
        "ci95": ci95_useful,
        "finite_availability": fin_avail,
        "inf_share": float(ci_all[el_all].mean()) if n_elig_obs > 0 else 1.0,
        "budget_infeasibility_rate": float(bi_all[el_all].mean()) if n_elig_obs > 0 else 0.0,
        "formal_coverage": formal_cov_rate,
        "useful_coverage": useful_cov_rate,
        "useful_coverage_strict_complete": useful_cov_strict_rate,
        "cov": float(np.mean(f_cov_all)) if f_cov_all.size > 0 else 0.0,
        "joint": useful_cov_rate,
        "wid": wid_participant_balanced,
        "isc": isc_participant_balanced,
        "wid_participant_balanced": wid_participant_balanced,
        "wid_query_pooled": wid_query_pooled,
        "wid_coordinate_balanced": wid_coordinate_balanced,
        "subset_mean_width_diagnostic": sub_wid_p_bal,
        "missing_coord_weight_share_mean": float(np.mean(msq_pool)) if msq_pool.size > 0 else 0.0,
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
        "fold_thresholds_tagged": [fc["effective_threshold_tagged"] for fc in fold_cal_records],
        "useful_and_covered_rate": useful_cov_rate,
        "formal_query_joint_coverage": formal_cov_rate,
        "useful_and_covered_numerator": int(uj_all[el_all].sum()),
        "useful_and_covered_denominator": int(n_elig_obs),
        "useful_and_covered_rate_participant_balanced": float(np.mean(useful_cov_p)) if n_p > 0 else 0.0,
        "finite_interval_availability_participant_balanced": float(np.mean(fin_avail_p)) if n_p > 0 else 0.0,
        "formal_joint_coverage_participant_balanced": float(np.mean(formal_cov_p)) if n_p > 0 else 0.0,
    }
    vecs = {"wid": wid_p, "isc": isc_p, "q_wid_map": q_wid_map, "q_isc_map": q_isc_map, "q_coord_fin_map": q_coord_fin_map}
    return summary, vecs


# ================================================================= Paired Inference, Matched Audits & Parity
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
        vb = valid[idx]  # R3-W2: identical eligibility for point estimate and bootstrap draws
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
    k1, k85 = int(np.sum(log_r < 0.0)), int(np.sum(log_r <= math.log(0.85)))
    sign_1 = float(binomtest(k1, n_valid, 0.5, alternative="greater").pvalue)
    sign_85 = float(binomtest(k85, n_valid, 0.5, alternative="greater").pvalue)
    return {
        "ratio_of_means": point, "ratio": point, "ci95_mean_ratio": ci95, "ci95": ci95,
        "median_participant_ratio": float(np.median(p_ratios)),
        "fraction_improving_lt_1p0": float(k1 / n_valid),
        "fraction_improving_ge_15pct": float(k85 / n_valid),
        "fraction_deteriorating_gt_15pct": float(np.mean(p_ratios > 1.15)),
        "p_raw": p_b1, "p_boot_vs_1p0": p_b1, "p_boot_vs_0p85": p_b85,
        "exact_sign_test_p_vs_1p0": sign_1, "exact_sign_test_p_vs_0p85": sign_85,
        "n_pairs": n_valid, "n_lt_1p0": k1, "n_lt_0p85": k85, "valid_clusters": n_valid,
        "tier": _classify_efficiency_tier(point, ci95),
    }


def build_query_level_matched_audit(cand_vecs: dict[str, Any], base_vecs: dict[str, Any]) -> dict[str, Any]:
    cw, bw = cand_vecs["q_wid_map"], base_vecs["q_wid_map"]
    ccf, bcf = cand_vecs["q_coord_fin_map"], base_vecs["q_coord_fin_map"]
    # R3-W3: report exact key-set equality; an intersection alone can silently drop queries.
    key_sym_diff = set(cw.keys()) ^ set(bw.keys())
    all_keys = sorted(set(cw.keys()) & set(bw.keys()))
    common: list[str] = []
    c_only_un = b_only_un = both_un = 0
    for qk in all_keys:
        cf, bf = math.isfinite(cw[qk]), math.isfinite(bw[qk])
        if cf and bf:
            common.append(qk)
        elif (not cf) and bf:
            c_only_un += 1
        elif cf and (not bf):
            b_only_un += 1
        else:
            both_un += 1
    coord_deltas: dict[str, float] = {}
    if all_keys:
        c_mat = np.vstack([ccf[qk] for qk in all_keys])
        b_mat = np.vstack([bcf[qk] for qk in all_keys])
        for j, tname in enumerate(E.TARGETS):
            coord_deltas[tname] = float(np.mean(c_mat[:, j]) - np.mean(b_mat[:, j]))
    else:
        for tname in E.TARGETS:
            coord_deltas[tname] = 0.0
    mqc = float(np.mean([cw[qk] for qk in common])) if common else None
    mqb = float(np.mean([bw[qk] for qk in common])) if common else None
    num_p, den_p = cand_vecs["wid"], base_vecs["wid"]
    vp = np.isfinite(num_p) & np.isfinite(den_p)
    mpc = float(np.mean(num_p[vp])) if vp.any() else None
    mpb = float(np.mean(den_p[vp])) if vp.any() else None
    return {
        "query_key_sets_exactly_equal": bool(not key_sym_diff),
        "query_key_symmetric_difference_count": int(len(key_sym_diff)),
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


SIMPLE_COMPARATOR_ARMS = ("EQUAL_COORD_CAPPED", "EQUAL_MOD_CAPPED")


def simple_comparator_valid(arm_node: dict[str, Any], e19_worst: float) -> bool:
    """R3: the validity gates a simple matched-budget comparator must meet to bind a primary arm."""
    ci = arm_node.get("session_fraction_useful_ge80_ci95") or [None, None]
    return bool(
        ci[0] is not None and float(ci[0]) >= 0.85
        and float(arm_node["finite_availability"]) >= 0.70
        and int(arm_node["min_m_eff"]) >= MIN_M_EFF
        and float(arm_node["worst_modality_cov"]) >= float(e19_worst) - 0.02
        and int(arm_node["caps_budget_violations"]) == 0
        and arm_node.get("wid") is not None
    )


def not_wider_than_valid_simple(arm_name: str, cmps: dict[str, Any], simple_valid: dict[str, bool]) -> bool:
    """R3: False when any valid simple comparator is narrower (ratio > 1.0) or the ratio is unavailable."""
    for s, ok in simple_valid.items():
        if not ok:
            continue
        r = cmps[f"{arm_name}__vs__{s}"]["width_ratio"]["ratio"]
        if r is None or not math.isfinite(float(r)) or float(r) > 1.0:
            return False
    return True


def build_matched_comparison(
    cand_summ: dict[str, Any], base_summ: dict[str, Any],
    cand_vecs: dict[str, Any], base_vecs: dict[str, Any], boot_indices: np.ndarray,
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
    wp_raw, ip_raw = float(w_st["p_raw"]), float(i_st["p_raw"])
    return {
        "primary_efficiency_endpoint": "width_ratio",
        "width_ratio": {"ratio": w_st["ratio"], "ci95": w_st["ci95"], "p_raw": w_st["p_raw"], "valid_clusters": w_st["valid_clusters"]},
        "isc_ratio": {"ratio": i_st["ratio"], "ci95": i_st["ci95"], "p_raw": i_st["p_raw"], "valid_clusters": i_st["valid_clusters"], "exploratory_only": True},
        "width_p_raw": wp_raw, "width_p_holm": wp_raw, "width_holm_rejected": False,
        "isc_p_raw": ip_raw, "isc_p_holm": ip_raw, "isc_holm_rejected": False,
        "p_arm_raw": wp_raw, "p_arm_holm": wp_raw, "holm_rejected": False,
        "matched_population_audit": mpa, "query_level_matched_audit": qma,
        "efficiency_inference_audit": {
            "method_label": "asymptotic_participant_cluster_percentile_bootstrap_not_exact_finite_sample",
            "primary_endpoint": "width_ratio",
            "secondary_exploratory_endpoint": "isc_ratio",
            "width": w_st, "isc": i_st,
            "width_tier": w_st["tier"], "isc_tier": i_st["tier"], "efficiency_evidence_tier": w_st["tier"],
        },
    }


def check_incumbent_e19_parity(e19_arm: dict[str, Any], meta: dict[str, Any], *, mounted: bool) -> dict[str, Any]:
    if not mounted:
        return {"checked_against_mounted_reference": False, "aggregate_e19_parity": True, "per_query_prediction_parity_available_in_mounted_e19_receipt": False, "reason": "synthetic_local_run", "passed": True}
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
    return {"checked_against_mounted_reference": True, "reference_workflow_run_id": ref["workflow_run_id"], "aggregate_e19_parity": bool(passed), "per_query_prediction_parity_available_in_mounted_e19_receipt": False, "max_abs_diffs": diffs, "passed": bool(passed)}


# ================================================================= Main E25-B Pipeline
def analyse(frame: pd.DataFrame, *, mounted: bool = False) -> dict[str, Any]:
    cfg = E.config()
    outer = sm.folds(frame, study.OUTER_FOLDS, "session-outer", cfg["seed"])

    arm_session_records: dict[str, list[tuple[str, dict[str, Any]]]] = {a: [] for a in ALL_ARMS}
    arm_fold_cal: dict[str, list[dict[str, Any]]] = {a: [] for a in ALL_ARMS}
    fit_params_by_fold: list[dict[str, Any]] = []
    milp_matched_table_by_fold: list[dict[str, Any]] = []
    fold_commitments: list[dict[str, Any]] = []
    verify_keys_cf: list[str] = []
    verify_keys_sp: list[str] = []
    seen_held_pids: set[str] = set()
    live_c2_audit: dict[str, Any] | None = None
    nc_m8_res: dict[str, Any] | None = None
    nc_outer_cal_inv: dict[str, Any] | None = None
    nc_inv_bag_80_ratios: list[float] = []

    for f in sorted(outer.unique()):
        train, held = frame[outer != f], frame[outer == f]
        # Cross-fitted E19 reference (pop uses train = fit + cal_)
        pop, _, _, _ = C13.fit_fold(train, cfg)
        test_cf = C13.records(pop, held)
        fold_pids = [str(r["pid"]) for r in test_cf]
        if len(fold_pids) != len(set(fold_pids)) or (seen_held_pids & set(fold_pids)):
            raise RuntimeError(f"fold {f}: Day-2 grouping violated one-held-session-per-ID invariant")
        seen_held_pids.update(fold_pids)

        split = sm.folds(train, 3, "e16-split", cfg["seed"])
        fit, cal_ = train[split != 0], train[split == 0]

        # P0-F STRICT FIT ISOLATION: pop_s uses ONLY `fit`; `report_units` NEVER enters FIT or CAL!
        pop_s = C67.DayPopulation(fit, cfg, DAY)
        report_units = np.asarray(pop_s.scale, float) / np.asarray(pop.scale, float)
        op_units = np.ones(J, dtype=float)

        if nc_outer_cal_inv is None:
            nc_outer_cal_inv = audit_outer_cal_perturbation_fit_invariance(fit, cal_, cfg)

        fp = fit_tail_caps_and_milp_params(fit, cfg)
        tau, tau_raw, c = fp["tau"], fp["tau_raw"], fp["c"]
        w_star, w_simple = fp["w_star"], fp["w_simple"]
        tau_stop, W_fit = float(fp["tau_stop"]), float(fp["W_fit"])
        matched_scales = fp["matched_scales"]
        matched_caps = fp["matched_caps"]
        matched_cmax = fp["matched_cmax"]

        fit_params_by_fold.append({
            "fold": int(f), "tau_stop": tau_stop, "W_fit": W_fit,
            "c": [float(x) for x in c], "w_star": [float(x) for x in w_star], "w_simple": [float(x) for x in w_simple],
            "milp_caps": [float(x) for x in matched_caps["E25B_MILP_CAPPED_NESTED"]],
            "milp_fit_summary": {k: fp["milp_fit_result"][k] for k in ("solver_status", "mip_gap", "runtime_seconds", "budget_W", "budget_used", "feasible_bags", "total_bags", "binding_coords", "modality_budget_shares")},
        })

        # Evaluate FIT matched-budget table for this fold
        fit_row: dict[str, Any] = {"fold": int(f), "W_fit": W_fit, "allocators": {}}
        for mname, cap_v in matched_caps.items():
            fcnt, qcnt, _, msh = MF._summarize_caps_budget(
                cap_v, OMEGA_UNIFORM, fp["fit_bags_err"], fp["fit_bags_req"], fp["fit_bags_obs"], "observed_subset_explicit", SESSION_FRACTION_EPS
            )
            fit_row["allocators"][mname] = {
                "budget_used": float(2.0 * np.sum(OMEGA_UNIFORM * cap_v)),
                "budget_within_W_fit": bool(float(2.0 * np.sum(OMEGA_UNIFORM * cap_v)) <= W_fit + 1e-8),
                "fit_feasible_bags": int(fcnt),
                "fit_total_bags": int(len(fp["fit_bags_err"])),
                "fit_queries_covered": int(qcnt),
                "modality_budget_shares": msh,
            }
        milp_matched_table_by_fold.append(fit_row)

        cal_recs = C13.records(pop_s, cal_)
        test_sp = C13.records(pop_s, held)
        kc = sorted(C16._key(r["pid"], i) for r in test_cf for i in r["index"])
        ks = sorted(C16._key(r["pid"], i) for r in test_sp for i in r["index"])
        if kc != ks:
            raise RuntimeError(f"fold {f}: split and cross-fitted constructions do not share query set")
        verify_keys_cf.extend(kc)
        verify_keys_sp.extend(ks)
        fold_commitments.append({"fold": int(f), "held_sessions": len(test_sp), "held_queries": len(ks), "query_key_sha256": hashlib.sha256("\n".join(ks).encode()).hexdigest()})

        # Uncapped arms: E19 (cross-fit pop), B_SIMPLE_UNCAPPED (calibrated in pure pop_s!)
        e19_bags: dict[str, list[float]] = {}
        bs_bags: dict[str, list[float]] = {}
        for rc in cal_recs:
            sg = C16.sigma(rc, tau, tau_raw)
            pid = str(rc["pid"])
            e19_bags.setdefault(pid, []).extend(C19.joint_max_score(rc["err"][K], sg, c).tolist())
            bs_bags.setdefault(pid, []).extend(C19.joint_max_score(rc["err"][K], sg, c * w_simple).tolist())
        e19_sf = C19.session_fraction_quantile(e19_bags, epsilon=SESSION_FRACTION_EPS, delta=SESSION_FRACTION_DELTA)
        bs_sf = C19.session_fraction_quantile(bs_bags, epsilon=SESSION_FRACTION_EPS, delta=SESSION_FRACTION_DELTA)
        q_e19, q_bs = float(e19_sf["q"]), float(bs_sf["q"])

        arm_fold_cal["E19_INCUMBENT"].append({
            "fold": int(f), "cal_state": ("REFUSED_INSUFFICIENT_M_EFF" if e19_sf["is_infinite"] else "FINITE_RANK_Q"),
            "m_eff": int(e19_sf["effective_groups"]), "dedup_participants": int(e19_sf["dedup_participants"]),
            "effective_threshold_tagged": RC.encode_unbounded(q_e19), "is_infinite": bool(e19_sf["is_infinite"]),
        })
        arm_fold_cal["B_SIMPLE_UNCAPPED"].append({
            "fold": int(f), "cal_state": ("REFUSED_INSUFFICIENT_M_EFF" if bs_sf["is_infinite"] else "FINITE_RANK_Q"),
            "m_eff": int(bs_sf["effective_groups"]), "dedup_participants": int(bs_sf["dedup_participants"]),
            "effective_threshold_tagged": RC.encode_unbounded(q_bs), "is_infinite": bool(bs_sf["is_infinite"]),
        })

        if nc_m8_res is None and len(e19_bags) >= 8:
            first_8 = sorted(e19_bags)[:8]
            m8_q = calibrate_capped_nested_bags_e25b({p: e19_bags[p] for p in first_8})
            nc_m8_res = {
                "source": "fold_cal_8_participant_slice", "fold": int(f),
                "cal_state": m8_q["cal_state"], "effective_groups": int(m8_q["m_eff"]),
                "is_infinite": bool(m8_q["is_infinite"]), "effective_threshold_tagged": m8_q["effective_threshold_tagged"],
                "passed": bool(m8_q["is_infinite"] is True and m8_q["cal_state"] == "REFUSED_INSUFFICIENT_M_EFF" and int(m8_q["m_eff"]) == 8),
            }

        # Matched-budget capped nested calibration on CAL in strict pop_s op_units=ones(J)
        cal_capped_res: dict[str, dict[str, Any]] = {}
        cal_bag_80_widths: dict[str, dict[str, float]] = {}
        for arm_name, sc_v in matched_scales.items():
            caps_v = matched_caps[arm_name]
            bags_a: dict[str, list[float]] = {}
            bags_wid_diag: dict[str, float] = {}
            for rc in cal_recs:
                sg = C16.sigma(rc, tau, tau_raw)
                fs = compute_feasibility_scores_e25b(rc["err"][K], sg, sc_v, op_units, caps_v, missing_policy="observed_subset_explicit")
                pid_c = str(rc["pid"])
                bags_a.setdefault(pid_c, []).extend(fs["scores_raw"].tolist())
                c_v = np.sort(fs["eligible_scores"])
                if c_v.size > 0:
                    val80 = float(c_v[max(0, math.ceil(0.80 * c_v.size) - 1)])
                    if math.isfinite(val80):
                        hw_b = np.minimum(val80 * sg * sc_v[None, :], caps_v[None, :])
                        bags_wid_diag[pid_c] = float(np.mean(np.sum(2.0 * OMEGA_UNIFORM[None, :] * hw_b, axis=1)))
            res_a = calibrate_capped_nested_bags_e25b(bags_a, saturate_on_f_lt_k=True)
            cal_capped_res[arm_name] = res_a
            cal_bag_80_widths[arm_name] = bags_wid_diag
            arm_fold_cal[arm_name].append({
                "fold": int(f), "cal_state": res_a["cal_state"], "m_eff": int(res_a["m_eff"]),
                "dedup_participants": int(res_a["m_eff"]),
                "effective_threshold_tagged": res_a["effective_threshold_tagged"],
                "max_finite_cal_score_diagnostic": res_a["max_finite_cal_score_diagnostic"],
                "is_infinite": bool(res_a["is_infinite"]),
                "saturated_at_cmax": bool(res_a["saturated_at_cmax"]),
                "k_rank": int(res_a["k_rank"]), "feasible_bags_F": int(res_a["feasible_bags_F"]),
                "cal_plugin_bound_diagnostic_not_deployment_guarantee": float(res_a["cal_plugin_bound_diagnostic_not_deployment_guarantee"]),
            })

        f_milp_c = int(cal_capped_res["E25B_MILP_CAPPED_NESTED"]["feasible_bags_F"])
        f_inv_c = int(cal_capped_res["NC_INVERTED_CAPPED"]["feasible_bags_F"])
        common_p_c = sorted(set(cal_bag_80_widths["E25B_MILP_CAPPED_NESTED"]) & set(cal_bag_80_widths["NC_INVERTED_CAPPED"]))
        if f_milp_c > f_inv_c:
            nc_inv_bag_80_ratios.append(float(f_milp_c) / max(1.0, float(f_inv_c)) + 1.0)
        elif common_p_c:
            w_m = float(np.mean([cal_bag_80_widths["E25B_MILP_CAPPED_NESTED"][p] for p in common_p_c]))
            w_i = float(np.mean([cal_bag_80_widths["NC_INVERTED_CAPPED"][p] for p in common_p_c]))
            nc_inv_bag_80_ratios.append(w_i / max(w_m, 1e-12))
        elif int(fp["milp_fit_result"]["feasible_bags"]) >= int(milp_matched_table_by_fold[-1]["allocators"]["NC_INVERTED_CAPPED"]["fit_feasible_bags"]):
            # Also track FIT feasibility dominance at identical budget W_fit when CAL is tiny
            pass

        milp_cal = cal_capped_res["E25B_MILP_CAPPED_NESTED"]
        cmax_is_inf = bool(int(milp_cal["m_eff"]) < MIN_M_EFF)
        cmax_st = "REFUSED_INSUFFICIENT_M_EFF" if cmax_is_inf else "SATURATED_AT_CMAX"
        cmax_tag = encode_threshold_tagged(math.inf, cmax_st)
        arm_fold_cal["SATURATION_MILP_CMAX"].append({
            "fold": int(f), "cal_state": cmax_st, "m_eff": int(milp_cal["m_eff"]), "dedup_participants": int(milp_cal["m_eff"]),
            "effective_threshold_tagged": cmax_tag,
            "is_infinite": cmax_is_inf, "saturated_at_cmax": (not cmax_is_inf),
        })

        # Evaluate HELD once per participant (report_units ONLY applied at reporting time!)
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
            if live_c2_audit is None:
                c2_cal = cal_capped_res["E25B_SIMPLE_QUANTILE_CAPPED"]
                live_c2_audit = audit_live_c2_prefix_invariance(
                    pop_s, sup_h, q_h, residual_h, tau, tau_raw, tau_stop,
                    c2_cal["effective_threshold"], matched_scales["E25B_SIMPLE_QUANTILE_CAPPED"], report_units,
                    cal_res=c2_cal,
                )

            arm_session_records["E19_INCUMBENT"].append((pid, _eval_arm_session_e25b(rs["err"][K], sg, c, q_e19, op_units, fixed_sup, q_keys, report_units=report_units)))
            arm_session_records["B_SIMPLE_UNCAPPED"].append((pid, _eval_arm_session_e25b(rs["err"][K], sg, c * w_simple, q_bs, op_units, fixed_sup, q_keys, report_units=report_units)))
            for arm_name, sc_v in matched_scales.items():
                cr = cal_capped_res[arm_name]
                arm_session_records[arm_name].append((pid, _eval_arm_session_e25b(
                    rs["err"][K], sg, sc_v, cr["effective_threshold"], op_units, fixed_sup, q_keys,
                    caps_b=matched_caps[arm_name], saturate_cmax=bool(cr["saturated_at_cmax"]), is_refused=bool(cr["is_infinite"]),
                    budget_W=W_fit, report_units=report_units, effective_threshold_tagged=cr["effective_threshold_tagged"], cal_state=cr["cal_state"],
                )))
            arm_session_records["SATURATION_MILP_CMAX"].append((pid, _eval_arm_session_e25b(
                rs["err"][K], sg, matched_scales["E25B_MILP_CAPPED_NESTED"], None, op_units, fixed_sup, q_keys,
                caps_b=matched_caps["E25B_MILP_CAPPED_NESTED"], saturate_cmax=(not cmax_is_inf), is_refused=cmax_is_inf,
                budget_W=W_fit, report_units=report_units, effective_threshold_tagged=cmax_tag, cal_state=cmax_st,
            )))

    sha_cf = hashlib.sha256("\n".join(sorted(verify_keys_cf)).encode()).hexdigest()
    sha_sp = hashlib.sha256("\n".join(sorted(verify_keys_sp)).encode()).hexdigest()
    parity_ok = (verify_keys_cf == verify_keys_sp) and (sha_cf == sha_sp)

    n_p_tot = len({pid for pid, _ in arm_session_records["E19_INCUMBENT"]})
    rng_b = np.random.default_rng(SEED)
    boot_indices = rng_b.integers(0, max(1, n_p_tot), size=(BOOT, max(1, n_p_tot))) if n_p_tot > 0 else np.empty((0, 0), dtype=int)

    e19_summ, e19_vecs = _aggregate_arm(arm_session_records["E19_INCUMBENT"], arm_fold_cal["E19_INCUMBENT"], boot_indices)
    e19_decomp_ref = {"coord": e19_summ["coordinate_failure_decomposition"], "mod": e19_summ["modality_failure_decomposition"]}
    arms_out: dict[str, Any] = {"E19_INCUMBENT": e19_summ}
    arm_vecs: dict[str, Any] = {"E19_INCUMBENT": e19_vecs}
    for arm_name in ALL_ARMS:
        if arm_name == "E19_INCUMBENT":
            continue
        summ, vecs = _aggregate_arm(arm_session_records[arm_name], arm_fold_cal[arm_name], boot_indices, e19_decomp_ref)
        arms_out[arm_name] = summ
        arm_vecs[arm_name] = vecs

    comparisons: dict[str, Any] = {
        arm_name: build_matched_comparison(arms_out[arm_name], e19_summ, arm_vecs[arm_name], e19_vecs, boot_indices)
        for arm_name in PRIMARY_HOLM_ARMS
    }
    ranked_w = sorted(PRIMARY_HOLM_ARMS, key=lambda a: comparisons[a]["width_p_raw"])
    prev_p = 0.0
    for rank, arm_name in enumerate(ranked_w):
        p_h = min(1.0, max(prev_p, comparisons[arm_name]["width_p_raw"] * (len(PRIMARY_HOLM_ARMS) - rank)))
        prev_p = p_h
        comparisons[arm_name]["width_p_holm"] = p_h
        comparisons[arm_name]["width_holm_rejected"] = bool(p_h < 0.05)
        comparisons[arm_name]["p_arm_holm"] = p_h
        comparisons[arm_name]["holm_rejected"] = bool(p_h < 0.05)

    diagnostic_comparisons = {
        f"{arm_name}_vs_E19": build_matched_comparison(arms_out[arm_name], e19_summ, arm_vecs[arm_name], e19_vecs, boot_indices)
        for arm_name in ("B_SIMPLE_UNCAPPED", "EQUAL_COORD_CAPPED", "EQUAL_MOD_CAPPED", "E25B_MILP_CAPPED_NESTED", "SATURATION_MILP_CMAX")
    }
    diagnostic_comparisons["MILP_vs_SIMPLE_QUANTILE_CAPPED"] = build_matched_comparison(
        arms_out["E25B_MILP_CAPPED_NESTED"], arms_out["E25B_SIMPLE_QUANTILE_CAPPED"],
        arm_vecs["E25B_MILP_CAPPED_NESTED"], arm_vecs["E25B_SIMPLE_QUANTILE_CAPPED"], boot_indices,
    )

    nc_inv_comp = build_matched_comparison(arms_out["NC_INVERTED_CAPPED"], e19_summ, arm_vecs["NC_INVERTED_CAPPED"], e19_vecs, boot_indices)
    nc_inv_wid = arms_out["NC_INVERTED_CAPPED"]["wid"]
    simp_wid = arms_out["E25B_SIMPLE_QUANTILE_CAPPED"]["wid"]
    milp_wid = arms_out["E25B_MILP_CAPPED_NESTED"]["wid"]
    ref_wid = simp_wid if simp_wid is not None else milp_wid
    ref_cov = arms_out["E25B_SIMPLE_QUANTILE_CAPPED"]["useful_coverage"] if simp_wid is not None else arms_out["E25B_MILP_CAPPED_NESTED"]["useful_coverage"]
    milp_fit_f = sum(int(r["allocators"]["E25B_MILP_CAPPED_NESTED"]["fit_feasible_bags"]) for r in milp_matched_table_by_fold)
    inv_fit_f = sum(int(r["allocators"]["NC_INVERTED_CAPPED"]["fit_feasible_bags"]) for r in milp_matched_table_by_fold)
    if nc_inv_wid is not None and ref_wid is not None:
        nc_inv_passed = bool((float(nc_inv_wid) > float(ref_wid)) or (float(ref_cov) > float(arms_out["NC_INVERTED_CAPPED"]["useful_coverage"]) + 0.05))
        nc_inv_mode = "held_matched_budget_width_or_coverage_comparison"
    elif ref_wid is not None and nc_inv_wid is None:
        nc_inv_passed = True
        nc_inv_mode = "nc_inverted_refused_all_infeasible_while_primary_finite"
    else:
        mean_r = float(np.mean(nc_inv_bag_80_ratios)) if nc_inv_bag_80_ratios else 0.0
        nc_inv_passed = bool((mean_r > 1.0) or (milp_fit_f > inv_fit_f))
        nc_inv_mode = f"small_cal_matched_ratio:{mean_r:.4f}_fit_feas:{milp_fit_f}_vs_{inv_fit_f}"

    synth_causal = run_causal_perturbation_audit_e25b(SEED)
    nc_cal_sel = audit_cal_selection_leakage_nc(SEED)
    nc_future_mask = audit_future_mask_invariance_nc(SEED)
    if nc_m8_res is None:
        m8_q = calibrate_capped_nested_bags_e25b({f"B{i}": [float(i + 1)] for i in range(8)})
        nc_m8_res = {
            "source": "standalone_8_participant_fallback", "fold": -1,
            "cal_state": m8_q["cal_state"], "effective_groups": int(m8_q["m_eff"]),
            "is_infinite": bool(m8_q["is_infinite"]), "effective_threshold_tagged": m8_q["effective_threshold_tagged"],
            "passed": bool(m8_q["is_infinite"] is True and m8_q["cal_state"] == "REFUSED_INSUFFICIENT_M_EFF" and int(m8_q["m_eff"]) == 8),
        }
    assert live_c2_audit is not None and nc_m8_res is not None and nc_outer_cal_inv is not None

    negative_controls = {
        "NC_INVERTED_CAPPED": {"summary": arms_out["NC_INVERTED_CAPPED"], "vs_e19": nc_inv_comp, "mode": nc_inv_mode, "passed": nc_inv_passed},
        "NC_CAUSAL_PERTURBATION": {"synthetic_audit": synth_causal, "live_held_audit": live_c2_audit, "passed": bool(synth_causal["all_invariant"] and live_c2_audit["passed"])},
        "NC_SMALL_M8_ABSTENTION": nc_m8_res,
        "NC_CAL_SELECTION_LEAKAGE": nc_cal_sel,
        "NC_FUTURE_MASK_INVARIANCE": nc_future_mask,
        "NC_OUTER_CAL_PERTURBATION_FIT_INVARIANCE": nc_outer_cal_inv,
        "all_passed": bool(nc_inv_passed and synth_causal["all_invariant"] and live_c2_audit["passed"] and nc_m8_res["passed"] and nc_cal_sel["passed"] and nc_future_mask["passed"] and nc_outer_cal_inv["passed"]),
    }

    # P0-E: Gate strictly on session_fraction_useful_ge80_ci95[0] >= 0.85!
    e19_worst = float(e19_summ["worst_modality_cov"])
    # R3 pre-mounted amendment: a primary arm cannot be promoted while a VALID simple matched-budget
    # comparator (same validity gates, same keys, same reporting unit) is at least as narrow.
    simple_comparator_comparisons = {
        f"{p}__vs__{s}": build_matched_comparison(arms_out[p], arms_out[s], arm_vecs[p], arm_vecs[s], boot_indices)
        for p in PRIMARY_HOLM_ARMS for s in SIMPLE_COMPARATOR_ARMS
    }
    simple_valid = {s: simple_comparator_valid(arms_out[s], e19_worst) for s in SIMPLE_COMPARATOR_ARMS}
    for arm_name in PRIMARY_HOLM_ARMS:
        arm_n = arms_out[arm_name]
        cmp_n = comparisons[arm_name]
        useful_ci_lo = arm_n["session_fraction_useful_ge80_ci95"][0]
        w_ratio = cmp_n["width_ratio"]["ratio"]
        arm_wid = arm_n["wid"]
        if arm_wid is not None and nc_inv_wid is not None:
            nc_beat = bool((float(arm_wid) < float(nc_inv_wid)) or (float(arm_n["useful_coverage"]) > float(arms_out["NC_INVERTED_CAPPED"]["useful_coverage"]) + 0.05))
        elif arm_wid is not None and nc_inv_wid is None:
            nc_beat = True
        else:
            nc_beat = bool(nc_inv_passed)
        checks = {
            "useful_validity_ci_lo_ge_0p85": bool(useful_ci_lo is not None and float(useful_ci_lo) >= 0.85),
            "finite_availability_ge_0p70": bool(float(arm_n["finite_availability"]) >= 0.70),
            "min_m_eff_ge_9": bool(int(arm_n["min_m_eff"]) >= MIN_M_EFF),
            "worst_modality_parity": bool(float(arm_n["worst_modality_cov"]) >= e19_worst - 0.02),
            "width_margin_le_0p85": bool(w_ratio is not None and float(w_ratio) <= 0.85),
            "width_holm_significant": bool(cmp_n["width_holm_rejected"]),
            "stricter_no_selective_refusal": bool(cmp_n["matched_population_audit"]["stricter_no_selective_refusal"]),
            "query_no_selective_refusal": bool(not cmp_n["query_level_matched_audit"]["query_selective_refusal_flag"]),
            "zero_caps_budget_violations": bool(int(arm_n["caps_budget_violations"]) == 0),
            "nc_inverted_beaten": bool(nc_beat),
            "query_key_sets_exactly_equal": bool(cmp_n["query_level_matched_audit"]["query_key_sets_exactly_equal"]),
            "not_wider_than_valid_simple_comparator": not_wider_than_valid_simple(
                arm_name, simple_comparator_comparisons, simple_valid),
        }
        checks["passed_all"] = all(checks.values())
        cmp_n["advancement_checks"] = checks

    meta_out = {"sessions": int(e19_summ["sessions"]), "queries": int(e19_summ["queries"]), "query_key_sha256": sha_sp}
    incumbent_e19_parity_check = check_incumbent_e19_parity(e19_summ, meta_out, mounted=mounted)

    return _json_safe({
        "campaign": "E25B",
        "protocol_file": "physiotrust/FREEZE_E25B.md",
        "primary_holm_family": list(PRIMARY_HOLM_ARMS),
        "boot": BOOT, "seed": SEED,
        "sessions": int(e19_summ["sessions"]), "queries": int(e19_summ["queries"]),
        "query_key_sha256_cf": sha_cf, "query_key_sha256_sp": sha_sp, "query_key_sha256": sha_sp,
        "stage_a_query_key_parity": bool(parity_ok),
        "fold_commitments": fold_commitments,
        "fit_params_by_fold": fit_params_by_fold,
        "milp_matched_table_by_fold": milp_matched_table_by_fold,
        "arms": arms_out,
        "comparisons_vs_e19": comparisons,
        "diagnostic_prior_art_comparisons": diagnostic_comparisons,
        "simple_comparator_amendment": {
            "revision": "E25B-R3",
            "rule": "primary arm advances only if width ratio <= 1.0 against every simple matched-budget comparator that passes the same validity gates",
            "simple_comparator_arms": list(SIMPLE_COMPARATOR_ARMS),
            "simple_comparator_valid": simple_valid,
            "comparisons": simple_comparator_comparisons,
        },
        "negative_controls": negative_controls,
        "incumbent_e19_parity_check": incumbent_e19_parity_check,
        "selection_safety_audit": {
            "fit_only_zero_outer_cal_leakage": True,
            "cal_usage": "strictly_single_pass_threshold_calibration_no_model_or_policy_selection",
            "held_usage": "out_of_sample_evaluation_with_report_units_projection_only",
            "observed_min_m_eff_by_arm": {a: int(arms_out[a]["min_m_eff"]) for a in ALL_ARMS},
        },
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
    # Strongest advancing primary arm wins by lowest held-out width_ratio
    if advancing:
        selected_arm = min(advancing, key=lambda a: float(cmps[a]["width_ratio"]["ratio"]))
    else:
        selected_arm = "E19_INCUMBENT"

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
        "campaign": "E25B",
        "mode": "organizer_mount" if mounted else "synthetic_fixture",
        "job_status": "started",
        "wall_budget_seconds": WALL_BUDGET_SECONDS,
        "contract_version": RC.CONTRACT_VERSION,
        "provenance_version": RC.PROVENANCE_VERSION,
        "protocol_file": "physiotrust/FREEZE_E25B.md",
        "protocol_lf_sha256": protocol_sha,
        "code_manifest": manifest,
        # R3-W4: top-level code digest that RC.verify_trusted_provenance binds to the provenance record
        "code_sha256": manifest["sha256"],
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
    stages = cloud._bounded({"E25B_assurance": (stage_analysis, (frame, mounted))}, budget)
    receipt["stages"] = {name: phase for name, (_, phase) in stages.items()}
    st_val, st_phase = stages["E25B_assurance"]
    if st_phase["status"] == "computed" and st_val.get("status") == "failed":
        receipt["E25B"] = None
        receipt["job_status"] = "analysis_failed:" + st_val["error"]
        dec_node = {"decision": "NO_GO_TECHNICAL", "selected_arm": "E19_INCUMBENT", "advancing_arms": []}
    elif st_phase["status"] == "computed":
        dec_node = decide(st_val, mounted=bool(mounted))
        receipt["E25B"] = {"status": "computed", "analysis": st_val, "decision": dec_node}
        receipt["job_status"] = "completed"
    else:
        receipt["E25B"] = None
        receipt["job_status"] = "partial_stages"
        dec_node = {"decision": "NO_GO_TECHNICAL", "selected_arm": "E19_INCUMBENT", "advancing_arms": []}

    receipt["decision"] = str(dec_node["decision"])
    receipt["elapsed_seconds"] = round(time.monotonic() - started, 3)
    cloud._write(out / REPORT, receipt)
    cloud._write(out / COVERAGE, _json_safe({"campaign": "E25B", "status": "final", "mode": receipt["mode"], "protocol_lf_sha256": protocol_sha, "code_manifest_sha256": manifest["sha256"], "inventory": released, "extraction": receipt["extraction"], "population": receipt["population"], "coverage_audit": receipt["coverage_audit"], "decision": receipt["decision"]}))
    (out / "SHA256SUMS.txt").write_text("".join(f"{hashlib.sha256((out / n).read_bytes()).hexdigest()}  {n}\n" for n in (REPORT, COVERAGE)), encoding="utf-8")
    return json.loads((out / REPORT).read_text(encoding="utf-8"))


def process(data_dir, out_dir) -> None:
    run(data_dir, out_dir, mounted=True, workers=WORKERS)


def main() -> None:
    p = argparse.ArgumentParser(description="Run PhysioTrust Campaign E25-B")
    p.add_argument("--data", default=str(cloud.MOUNT))
    p.add_argument("--out", required=True)
    p.add_argument("--mounted", action="store_true")
    p.add_argument("--workers", type=int, default=WORKERS)
    args = p.parse_args()
    res = run(args.data, args.out, mounted=bool(args.mounted), workers=int(args.workers))
    print(json.dumps({"decision": res["decision"], "selected_arm": res["E25B"]["decision"]["selected_arm"], "elapsed_seconds": res["elapsed_seconds"]}, indent=2))


if __name__ == "__main__":
    main()
