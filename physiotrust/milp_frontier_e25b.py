"""Exact SciPy HiGHS MILP Frontier & Matched-Budget Allocators for E25-B.

Implements Sections 12, 13, and 14:
  - solve_forward_milp_caps: maximizes feasible FIT participant bags subject to fixed
    declared-denominator uncertainty budget 2 * sum_j omega_j * b_j <= W.
  - solve_inverse_min_budget_milp: minimizes budget 2 * sum_j omega_j * b_j subject to
    feasible FIT participant bags >= target_B.
  - Matched-budget allocators at identical W: EQUAL_COORD, EQUAL_MOD, SIMPLE_QUANTILE,
    LAGRANGIAN, MILP_OPT, and INVERTED_WEIGHT.
"""
from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from . import campaign_e13 as C13
from . import engine as E

J = len(E.TARGETS)
MODALITIES = ("EEG", "ECG", "EDA", "Respiration")
MODALITY_INDICES: dict[str, list[int]] = {
    m: [E.TARGETS.index(t) for t in C13.cal.TARGETS[m]]
    for m in MODALITIES
}
OMEGA_UNIFORM = np.full(J, 1.0 / J, dtype=float)
DEFAULT_EPSILON = 0.20


def _prepare_bag_queries(
    fit_bags_err: list[np.ndarray],
    fit_bags_req: list[np.ndarray],
    fit_bags_obs: list[np.ndarray],
    *,
    missing_policy: str,
    epsilon: float = DEFAULT_EPSILON,
) -> tuple[list[tuple[int, int, np.ndarray, np.ndarray]], list[int], int]:
    """Return active query constraints and exact bag cover targets k_i = ceil((1-eps)*n_i).

    Never treats empty req_mask or missing observations as trivially covered:
    missing/infeasible queries have z_iq fixed to 0 (excluded from feasible coverage).
    """
    if missing_policy not in ("observed_subset_explicit", "strict_complete_required"):
        raise ValueError(f"Unsupported missing_policy: {missing_policy}")

    active_queries: list[tuple[int, int, np.ndarray, np.ndarray]] = []
    bag_k_req: list[int] = []
    n_ineligible_queries = 0

    for i, (err_i, req_i, obs_i) in enumerate(zip(fit_bags_err, fit_bags_req, fit_bags_obs)):
        e_arr = np.asarray(err_i, dtype=float)
        r_arr = np.asarray(req_i, dtype=bool)
        o_arr = np.asarray(obs_i, dtype=bool)
        n_i = int(e_arr.shape[0])
        if n_i == 0:
            bag_k_req.append(0)
            continue
        bag_k_req.append(max(1, math.ceil((1.0 - float(epsilon)) * n_i)))
        for q in range(n_i):
            rq = r_arr[q]
            oq = o_arr[q] & np.isfinite(e_arr[q]) & (e_arr[q] >= 0.0)
            if not rq.any():
                n_ineligible_queries += 1
                continue
            if missing_policy == "strict_complete_required":
                if not np.all(rq & oq):
                    n_ineligible_queries += 1
                    continue
                mask_q = rq
            else:
                mask_q = rq & oq
                if not mask_q.any():
                    n_ineligible_queries += 1
                    continue
            active_queries.append((i, q, mask_q, e_arr[q]))
    return active_queries, bag_k_req, n_ineligible_queries


def _summarize_caps_budget(
    caps_b: np.ndarray,
    omega: np.ndarray,
    fit_bags_err: list[np.ndarray],
    fit_bags_req: list[np.ndarray],
    fit_bags_obs: list[np.ndarray],
    missing_policy: str,
    epsilon: float,
) -> tuple[int, int, list[int], dict[str, float]]:
    b = np.asarray(caps_b, dtype=float)
    w = np.asarray(omega, dtype=float)
    active_queries, bag_k_req, _ = _prepare_bag_queries(
        fit_bags_err, fit_bags_req, fit_bags_obs, missing_policy=missing_policy, epsilon=epsilon
    )
    n_bags = len(fit_bags_err)
    bag_hits = [0] * n_bags
    max_active_err = np.zeros(J, dtype=float)
    n_q_cov = 0
    for i, _q, mask_q, eq in active_queries:
        if np.all(eq[mask_q] <= b[mask_q] + 1e-9):
            bag_hits[i] += 1
            n_q_cov += 1
        max_active_err = np.maximum(max_active_err, np.where(mask_q, eq, 0.0))

    feasible_bags = sum(1 for i in range(n_bags) if bag_k_req[i] > 0 and bag_hits[i] >= bag_k_req[i])
    binding_coords: list[int] = []
    for i, _q, mask_q, eq in active_queries:
        for j in np.flatnonzero(mask_q):
            if abs(float(eq[j]) - float(b[j])) <= 1e-6 * max(1.0, float(b[j])):
                if int(j) not in binding_coords:
                    binding_coords.append(int(j))
    binding_coords.sort()

    tot_b = float(2.0 * np.sum(w * b))
    mod_shares: dict[str, float] = {}
    for mod in MODALITIES:
        idxs = MODALITY_INDICES[mod]
        m_cost = float(2.0 * np.sum(w[idxs] * b[idxs]))
        mod_shares[mod] = float(m_cost / tot_b) if tot_b > 1e-12 else 0.0
    return feasible_bags, n_q_cov, binding_coords, mod_shares


def solve_forward_milp_caps(
    fit_bags_err: list[np.ndarray],
    fit_bags_req: list[np.ndarray],
    fit_bags_obs: list[np.ndarray],
    omega: np.ndarray,
    budget_W: float,
    *,
    missing_policy: str = "observed_subset_explicit",
    epsilon: float = DEFAULT_EPSILON,
    time_limit_s: float = 15.0,
) -> dict[str, Any]:
    """Exact HiGHS MILP maximizing sum_i t_i (- eps * budget) s.t. 2 * sum_j omega_j * b_j <= W."""
    t0 = time.perf_counter()
    w = np.asarray(omega, dtype=float)
    if w.shape != (J,) or np.any(~np.isfinite(w)) or np.any(w <= 0.0):
        raise ValueError("omega must be positive finite length-J vector")
    W = float(budget_W)
    n_bags = len(fit_bags_err)

    active_queries, bag_k_req, n_inelig = _prepare_bag_queries(
        fit_bags_err, fit_bags_req, fit_bags_obs, missing_policy=missing_policy, epsilon=epsilon
    )
    if W <= 0.0 or n_bags == 0:
        b_zero = np.zeros(J, dtype=float)
        return {
            "solver_status": "trivial_zero_budget",
            "highs_status": 0,
            "mip_gap": 0.0,
            "runtime_seconds": float(time.perf_counter() - t0),
            "budget_W": W,
            "budget_used": 0.0,
            "feasible_bags": 0,
            "total_bags": n_bags,
            "n_queries_covered": 0,
            "n_queries_excluded_or_infeasible": int(n_inelig),
            "caps_b": b_zero.tolist(),
            "binding_coords": [],
            "modality_budget_shares": {m: 0.0 for m in MODALITIES},
            "missing_policy": missing_policy,
        }

    # Filter queries whose single-coordinate error already exceeds W / (2 * omega_j)
    b_max = W / (2.0 * w)
    feas_queries = [
        (i, q, mask_q, eq)
        for (i, q, mask_q, eq) in active_queries
        if np.all(eq[mask_q] <= b_max[mask_q] + 1e-9)
    ]
    n_active_q = len(feas_queries)
    # Variables: [b_0..b_{J-1}, t_0..t_{n_bags-1}, z_0..z_{n_active_q-1}]
    n_vars = J + n_bags + n_active_q
    integrality = np.zeros(n_vars, dtype=int)
    integrality[J:] = 1

    lb = np.zeros(n_vars, dtype=float)
    ub = np.ones(n_vars, dtype=float)
    ub[:J] = b_max
    for i in range(n_bags):
        if bag_k_req[i] == 0:
            ub[J + i] = 0.0

    # Normalize tiny budget tiebreak against max(W, 1.0) so integer bag count t_i strictly dominates
    tie_scale = 1e-6 / max(W, 1.0)
    c_obj = np.zeros(n_vars, dtype=float)
    c_obj[:J] = tie_scale * 2.0 * w
    c_obj[J : J + n_bags] = -1.0

    rows: list[np.ndarray] = []
    rl: list[float] = []
    ru: list[float] = []

    # Budget row: 2 * sum_j omega_j * b_j <= W
    r_bud = np.zeros(n_vars, dtype=float)
    r_bud[:J] = 2.0 * w
    rows.append(r_bud)
    rl.append(-np.inf)
    ru.append(W)

    # Bag rows: k_i * t_i - sum_{q in bag i} z_q <= 0
    by_bag: dict[int, list[int]] = {i: [] for i in range(n_bags)}
    for q_idx, (i, _q, mask_q, eq) in enumerate(feas_queries):
        by_bag[i].append(q_idx)
        # Error rows: e_iqj * z_q - b_j <= 0 for j in mask_q
        for j in np.flatnonzero(mask_q):
            r_err = np.zeros(n_vars, dtype=float)
            r_err[j] = -1.0
            r_err[J + n_bags + q_idx] = float(eq[j])
            rows.append(r_err)
            rl.append(-np.inf)
            ru.append(0.0)

    for i in range(n_bags):
        if bag_k_req[i] <= 0:
            continue
        r_bag = np.zeros(n_vars, dtype=float)
        r_bag[J + i] = float(bag_k_req[i])
        for q_idx in by_bag[i]:
            r_bag[J + n_bags + q_idx] = -1.0
        rows.append(r_bag)
        rl.append(-np.inf)
        ru.append(0.0)

    A = np.vstack(rows)
    res = milp(
        c=c_obj,
        integrality=integrality,
        bounds=Bounds(lb, ub),
        constraints=LinearConstraint(A, rl, ru),
        options={"time_limit": float(time_limit_s), "mip_rel_gap": 1e-9},
    )
    elapsed = float(time.perf_counter() - t0)
    if res.x is not None:
        caps_b = np.maximum(0.0, np.asarray(res.x[:J], dtype=float))
        # Clamp within numerical tolerance so 2*sum(omega*b) <= W strictly
        bud_raw = float(2.0 * np.sum(w * caps_b))
        if bud_raw > W and bud_raw > 0.0:
            caps_b *= (W * (1.0 - 1e-12)) / bud_raw
        feas_cnt, q_cov, bind_c, mod_sh = _summarize_caps_budget(
            caps_b, w, fit_bags_err, fit_bags_req, fit_bags_obs, missing_policy, epsilon
        )
        bud_used = float(2.0 * np.sum(w * caps_b))
    else:
        caps_b = np.zeros(J, dtype=float)
        feas_cnt, q_cov, bind_c = 0, 0, []
        mod_sh = {m: 0.0 for m in MODALITIES}
        bud_used = 0.0

    status_map = {0: "optimal", 1: "time_or_iter_limit", 2: "infeasible", 3: "unbounded", 4: "error"}
    mip_gap = float(getattr(res, "mip_gap", 0.0) or 0.0)
    return {
        "solver_status": status_map.get(int(res.status), f"status_{res.status}"),
        "highs_status": int(res.status),
        "mip_gap": mip_gap,
        "runtime_seconds": elapsed,
        "budget_W": W,
        "budget_used": bud_used,
        "feasible_bags": int(feas_cnt),
        "total_bags": int(n_bags),
        "n_queries_covered": int(q_cov),
        "n_queries_excluded_or_infeasible": int(n_inelig + (len(active_queries) - len(feas_queries))),
        "caps_b": [float(x) for x in caps_b],
        "binding_coords": bind_c,
        "modality_budget_shares": mod_sh,
        "missing_policy": missing_policy,
    }


def solve_inverse_min_budget_milp(
    fit_bags_err: list[np.ndarray],
    fit_bags_req: list[np.ndarray],
    fit_bags_obs: list[np.ndarray],
    omega: np.ndarray,
    target_B: int,
    *,
    missing_policy: str = "observed_subset_explicit",
    epsilon: float = DEFAULT_EPSILON,
    time_limit_s: float = 15.0,
) -> dict[str, Any]:
    """Exact HiGHS MILP minimizing 2 * sum_j omega_j * b_j s.t. feasible_bags >= target_B."""
    t0 = time.perf_counter()
    w = np.asarray(omega, dtype=float)
    n_bags = len(fit_bags_err)
    tgt = int(target_B)
    active_queries, bag_k_req, n_inelig = _prepare_bag_queries(
        fit_bags_err, fit_bags_req, fit_bags_obs, missing_policy=missing_policy, epsilon=epsilon
    )
    if tgt <= 0 or n_bags == 0:
        return {
            "solver_status": "trivial_zero_target",
            "highs_status": 0,
            "mip_gap": 0.0,
            "runtime_seconds": float(time.perf_counter() - t0),
            "target_B": tgt,
            "min_budget_W": 0.0,
            "feasible_bags": n_bags if tgt == 0 else 0,
            "total_bags": n_bags,
            "caps_b": [0.0] * J,
            "binding_coords": [],
            "modality_budget_shares": {m: 0.0 for m in MODALITIES},
            "missing_policy": missing_policy,
        }

    max_err_j = np.full(J, 1e-6, dtype=float)
    for _i, _q, mask_q, eq in active_queries:
        max_err_j = np.maximum(max_err_j, np.where(mask_q, eq, 0.0))
    scale_ref = max(float(2.0 * np.sum(w * max_err_j)), 1.0)

    n_active_q = len(active_queries)
    n_vars = J + n_bags + n_active_q
    integrality = np.zeros(n_vars, dtype=int)
    integrality[J:] = 1

    lb = np.zeros(n_vars, dtype=float)
    ub = np.ones(n_vars, dtype=float)
    ub[:J] = max_err_j * 1.01
    for i in range(n_bags):
        if bag_k_req[i] == 0:
            ub[J + i] = 0.0

    c_obj = np.zeros(n_vars, dtype=float)
    c_obj[:J] = (2.0 * w) / scale_ref

    rows: list[np.ndarray] = []
    rl: list[float] = []
    ru: list[float] = []

    # Target constraint: sum_i t_i >= target_B
    r_tgt = np.zeros(n_vars, dtype=float)
    r_tgt[J : J + n_bags] = 1.0
    rows.append(r_tgt)
    rl.append(float(tgt))
    ru.append(np.inf)

    by_bag: dict[int, list[int]] = {i: [] for i in range(n_bags)}
    for q_idx, (i, _q, mask_q, eq) in enumerate(active_queries):
        by_bag[i].append(q_idx)
        for j in np.flatnonzero(mask_q):
            r_err = np.zeros(n_vars, dtype=float)
            r_err[j] = -1.0
            r_err[J + n_bags + q_idx] = float(eq[j])
            rows.append(r_err)
            rl.append(-np.inf)
            ru.append(0.0)

    for i in range(n_bags):
        if bag_k_req[i] <= 0:
            continue
        r_bag = np.zeros(n_vars, dtype=float)
        r_bag[J + i] = float(bag_k_req[i])
        for q_idx in by_bag[i]:
            r_bag[J + n_bags + q_idx] = -1.0
        rows.append(r_bag)
        rl.append(-np.inf)
        ru.append(0.0)

    A = np.vstack(rows)
    res = milp(
        c=c_obj,
        integrality=integrality,
        bounds=Bounds(lb, ub),
        constraints=LinearConstraint(A, rl, ru),
        options={"time_limit": float(time_limit_s), "mip_rel_gap": 1e-9},
    )
    elapsed = float(time.perf_counter() - t0)
    if res.x is not None:
        caps_b = np.maximum(0.0, np.asarray(res.x[:J], dtype=float))
        feas_cnt, _q_cov, bind_c, mod_sh = _summarize_caps_budget(
            caps_b, w, fit_bags_err, fit_bags_req, fit_bags_obs, missing_policy, epsilon
        )
        min_w = float(2.0 * np.sum(w * caps_b))
    else:
        caps_b = np.zeros(J, dtype=float)
        feas_cnt, bind_c = 0, []
        mod_sh = {m: 0.0 for m in MODALITIES}
        min_w = math.inf

    status_map = {0: "optimal", 1: "time_or_iter_limit", 2: "infeasible", 3: "unbounded", 4: "error"}
    mip_gap = float(getattr(res, "mip_gap", 0.0) or 0.0)
    return {
        "solver_status": status_map.get(int(res.status), f"status_{res.status}"),
        "highs_status": int(res.status),
        "mip_gap": mip_gap,
        "runtime_seconds": elapsed,
        "target_B": tgt,
        "min_budget_W": min_w,
        "feasible_bags": int(feas_cnt),
        "total_bags": int(n_bags),
        "n_queries_excluded_or_infeasible": int(n_inelig),
        "caps_b": [float(x) for x in caps_b],
        "binding_coords": bind_c,
        "modality_budget_shares": mod_sh,
        "missing_policy": missing_policy,
    }


def matched_budget_allocations(
    budget_W: float,
    omega: np.ndarray,
    *,
    bar_sig: np.ndarray,
    c: np.ndarray,
    w_simple: np.ndarray,
    w_star: np.ndarray,
    milp_caps_b: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Produce all 6 coordinate cap allocations at exact declared budget 2 * sum(omega * b) <= W."""
    w = np.asarray(omega, dtype=float)
    W = max(0.0, float(budget_W))

    def _scale_to_budget(raw: np.ndarray) -> np.ndarray:
        r = np.maximum(0.0, np.where(np.isfinite(raw), raw, 0.0))
        cost = float(2.0 * np.sum(w * r))
        if cost <= 0.0 or W <= 0.0:
            return np.zeros(J, dtype=float)
        return r * (W / cost)

    # 1. EQUAL_COORD: equal budget per coordinate
    b_eq_coord = _scale_to_budget(1.0 / w)

    # 2. EQUAL_MOD: equal total budget per modality (4 modalities -> W/4 each), equal within modality
    b_eq_mod = np.zeros(J, dtype=float)
    for mod in MODALITIES:
        idxs = MODALITY_INDICES[mod]
        d_m = len(idxs)
        for j in idxs:
            b_eq_mod[j] = (W / float(len(MODALITIES))) / (2.0 * float(w[j]) * float(d_m))

    safe_base = np.maximum(1e-12, np.asarray(bar_sig, float) * np.asarray(c, float))
    b_simple = _scale_to_budget(safe_base * np.asarray(w_simple, float))
    b_lag = _scale_to_budget(safe_base * np.asarray(w_star, float))
    b_inv = _scale_to_budget(safe_base / np.maximum(1e-12, np.asarray(w_star, float)))

    out = {
        "EQUAL_COORD": b_eq_coord,
        "EQUAL_MOD": b_eq_mod,
        "SIMPLE_QUANTILE": b_simple,
        "LAGRANGIAN": b_lag,
        "INVERTED_WEIGHT": b_inv,
    }
    if milp_caps_b is not None:
        m_arr = np.maximum(0.0, np.asarray(milp_caps_b, dtype=float))
        m_cost = float(2.0 * np.sum(w * m_arr))
        if m_cost > W and m_cost > 0.0:
            m_arr = m_arr * ((W * (1.0 - 1e-12)) / m_cost)
        out["MILP_OPT"] = m_arr
    return out


def sweep_fit_frontier(
    fit_bags_err: list[np.ndarray],
    fit_bags_req: list[np.ndarray],
    fit_bags_obs: list[np.ndarray],
    omega: np.ndarray,
    *,
    bar_sig: np.ndarray,
    c: np.ndarray,
    w_simple: np.ndarray,
    w_star: np.ndarray,
    missing_policy: str = "observed_subset_explicit",
    epsilon: float = DEFAULT_EPSILON,
    time_limit_s: float = 15.0,
) -> dict[str, Any]:
    """Compute exact inverse minimum feasible budget frontier W*(B) + matched-budget comparison."""
    n_bags = len(fit_bags_err)
    targets = sorted(set(max(1, min(n_bags, int(round(frac * n_bags)))) for frac in (0.50, 0.70, 0.80, 0.90, 0.95, 1.00)))
    frontier: list[dict[str, Any]] = []
    for tgt in targets:
        inv_res = solve_inverse_min_budget_milp(
            fit_bags_err, fit_bags_req, fit_bags_obs, omega, tgt,
            missing_policy=missing_policy, epsilon=epsilon, time_limit_s=time_limit_s,
        )
        W_star = float(inv_res["min_budget_W"])
        row: dict[str, Any] = {
            "target_B": int(tgt),
            "target_fraction": float(tgt / max(1, n_bags)),
            "solver_status": inv_res["solver_status"],
            "mip_gap": inv_res["mip_gap"],
            "runtime_seconds": inv_res["runtime_seconds"],
            "min_budget_W": W_star if math.isfinite(W_star) else None,
            "feasible_bags_milp": int(inv_res["feasible_bags"]),
            "modality_budget_shares_milp": inv_res["modality_budget_shares"],
            "binding_coords_milp": inv_res["binding_coords"],
            "matched_budget_feasible_bags": {},
        }
        if math.isfinite(W_star) and W_star >= 0.0:
            allocs = matched_budget_allocations(
                W_star, omega, bar_sig=bar_sig, c=c, w_simple=w_simple, w_star=w_star,
                milp_caps_b=np.asarray(inv_res["caps_b"], dtype=float),
            )
            for name, caps_b in allocs.items():
                f_cnt, q_cnt, _, m_sh = _summarize_caps_budget(
                    caps_b, omega, fit_bags_err, fit_bags_req, fit_bags_obs, missing_policy, epsilon
                )
                row["matched_budget_feasible_bags"][name] = {
                    "feasible_bags": int(f_cnt),
                    "feasible_fraction": float(f_cnt / max(1, n_bags)),
                    "queries_covered": int(q_cnt),
                    "budget_used": float(2.0 * np.sum(omega * caps_b)),
                    "modality_budget_shares": m_sh,
                }
        frontier.append(row)
    return {
        "n_bags": int(n_bags),
        "missing_policy": missing_policy,
        "frontier": frontier,
    }
