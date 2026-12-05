"""Campaign E19: session-fraction predictive assurance (80%-at-90%), HCP parity, and causal budget evaluation.

FREEZE_E19.md. Reuses campaign_e16 / campaign_e13 / cloud eye-free extraction and cohort-1 exclusions.
Runs on the HABS organizer mount only after explicit owner approval (`process`), or locally on synthetic fixtures.
Outputs aggregates only; `_write` refuses any participant-code pattern. CPU only (no GPU claim).
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import json
import math
import os
import time
import warnings
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import campaign_e13 as C13
from . import campaign_e16 as C16
from . import campaign_e6_e7 as C67
from . import cloud
from . import engine as E
from . import receipt_contract as RC
from . import reliability as rel
from . import study
from .method import reliability_intervals as ri
from .method import session_models as sm
from .raw import cohort_filter as C
from .raw import extract as X
from .raw import full_data as F

HERE = Path(__file__).resolve().parent
REPORT = "physiotrust_e19_study.json"
COVERAGE = "PHYSIOTRUST_E19_COVERAGE.json"
EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()
PLAN = {"wall_seconds": 3300, "extraction_seconds": 1500, "analysis_seconds": 1500, "finalize_seconds": 90}
WORKERS = 8
K, DAY, SEED = C16.K, C16.DAY, 19
J = C16.J
BOOT = 1000
MOD_IDX = C16.MOD_IDX
LATE_HORIZON_START = 10  # Stage C: common late-query horizon t > 10 (0-based index >= 10)
SESSION_FRACTION_EPS = 0.20  # 80% within-session coverage
SESSION_FRACTION_DELTA = 0.10  # 90% participant reliability


def code_manifest() -> dict:
    """Platform-independent (POSIX-sorted) LF SHA-256 manifest for E19."""
    files = [
        *HERE.glob("*.py"),
        *HERE.glob("method/*"),
        *HERE.glob("raw/*"),
        HERE / "FREEZE_E19.md",
        HERE / "capabilities.json",
    ]
    digest = {
        p.relative_to(HERE).as_posix(): hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        for p in files
        if p.is_file() and p.suffix in {".py", ".json", ".md"}
    }
    whole = hashlib.sha256("".join(f"{k}\t{digest[k]}\n" for k in sorted(digest)).encode()).hexdigest()
    return {"files": digest, "sha256": whole}


# ================================================================= Exact HCP & Session-Fraction Constructions
def hcp_quantile(score_bags: Iterable[Sequence[float]], alpha: float) -> dict[str, Any]:
    """Exact participant-bag hierarchical conformal quantile using rational Fraction mass accounting.

    Each non-empty bag i contributes total probability mass 1/(m_eff + 1), split equally across its
    effective non-NaN scores (including valid +inf entries). Returns +inf if finite CDF never reaches
    1 - alpha (e.g. m=8 at alpha=0.10, or heavy +inf tail mass).
    """
    alpha_f = Fraction(str(alpha))
    target_mass = Fraction(1, 1) - alpha_f

    clean_bags: list[list[float]] = []
    empty_groups = 0
    dropped_nan = 0
    total_inf = 0
    for bag in score_bags:
        vals: list[float] = []
        for raw in bag:
            x = float(raw)
            if math.isnan(x):
                dropped_nan += 1
            else:
                if math.isinf(x):
                    total_inf += 1
                vals.append(x)
        if vals:
            clean_bags.append(vals)
        else:
            empty_groups += 1

    m_eff = len(clean_bags)
    if m_eff == 0:
        return {
            "q": float("inf"),
            "is_infinite": True,
            "effective_groups": 0,
            "empty_groups": empty_groups,
            "dropped_nan_scores": dropped_nan,
            "total_inf_scores": total_inf,
        }

    denom = Fraction(m_eff + 1, 1)
    weights_by_val: dict[float, Fraction] = {}
    for bag in clean_bags:
        per_elem = Fraction(1, len(bag)) / denom
        for x in bag:
            weights_by_val[x] = weights_by_val.get(x, Fraction(0, 1)) + per_elem

    cum = Fraction(0, 1)
    q_val = float("inf")
    is_inf = True
    for val in sorted(k for k in weights_by_val if math.isfinite(k)):
        cum += weights_by_val[val]
        if cum >= target_mass:
            q_val = float(val)
            is_inf = False
            break

    return {
        "q": q_val,
        "is_infinite": is_inf,
        "effective_groups": int(m_eff),
        "empty_groups": int(empty_groups),
        "dropped_nan_scores": int(dropped_nan),
        "total_inf_scores": int(total_inf),
    }


def participant_session_fraction_scores(
    bags_by_pid: dict[str, Sequence[float]],
    epsilon: float = SESSION_FRACTION_EPS,
) -> tuple[list[list[float]], int]:
    """Aggregate/deduplicate repeated sessions per participant ID and return [ [T_i] ] for T_i = ceil((1-eps)*n_i)-th."""
    out_bags: list[list[float]] = []
    n_sessions_collapsed = 0
    for pid in sorted(bags_by_pid):
        raw = np.asarray(bags_by_pid[pid], dtype=float)
        fin = np.sort(raw[~np.isnan(raw)])
        if len(fin) == 0:
            continue
        exact_k = math.ceil((Fraction(1, 1) - Fraction(str(epsilon))) * len(fin))
        k_idx = max(1, min(len(fin), exact_k)) - 1
        out_bags.append([float(fin[k_idx])])
        n_sessions_collapsed += 1
    return out_bags, n_sessions_collapsed


def session_fraction_quantile(
    bags_by_pid: dict[str, Sequence[float]],
    epsilon: float = SESSION_FRACTION_EPS,
    delta: float = SESSION_FRACTION_DELTA,
) -> dict[str, Any]:
    """Participant-deduplicated (1-epsilon)-within-session at (1-delta) calibration quantile."""
    t_bags, n_ids = participant_session_fraction_scores(bags_by_pid, epsilon=epsilon)
    res = hcp_quantile(t_bags, alpha=delta)
    return {**res, "dedup_participants": int(n_ids)}


def joint_max_score(err: np.ndarray, sig: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Coordinate-wise standardized max-score preserving +inf (unlike C16.max_score, which drops inf)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        z = np.asarray(err, dtype=float) / (np.asarray(sig, dtype=float) * np.asarray(c, dtype=float))
        pos_inf = np.any(np.isposinf(z), axis=1)
        all_nan = np.all(np.isnan(z), axis=1)
        # Replace -inf/nan safely only after recording pos_inf and all_nan
        vals = np.nanmax(np.where(np.isnan(z), -np.inf, z), axis=1)
        out = np.where(all_nan, np.nan, np.where(pos_inf, np.inf, vals))
    return out


# ================================================================= Stage C Causal Stopping Policy
def decide_stop_prefix(err_prefix: np.ndarray, sig_prefix: np.ndarray, sig_threshold: float, min_k: int = 3) -> int:
    """Strictly causal FIT-selected prefix-only stopping policy: looks ONLY at indices 0..k.

    Stops at the smallest k >= min_k where current normalized support count of finite observations >= min_k
    and mean finite prefix uncertainty <= sig_threshold (never inspects future steps > k or labels).
    Returns number of support queries K_used in [1, len(sig_prefix)].
    """
    n_avail = int(sig_prefix.shape[0])
    if n_avail <= min_k:
        return n_avail
    for k in range(min_k, n_avail + 1):
        sub_err = err_prefix[:k]
        sub_sig = sig_prefix[:k]
        fin_mask = np.isfinite(sub_err) & np.isfinite(sub_sig)
        if int(fin_mask.any(axis=1).sum()) >= min_k and float(np.nanmean(np.where(fin_mask, sub_sig, np.nan))) <= sig_threshold:
            return int(k)
    return n_avail


def run_causal_perturbation_audit(seed: int = SEED) -> dict[str, Any]:
    """Adversarial invariance audit proving Stage C stopping uses strictly prefix [0..k] without future leakage."""
    rng = np.random.default_rng(seed)
    n_t = 14
    tau_sig = 1.15
    sig_base = np.full((n_t, J), 1.5, dtype=float)
    sig_base[:5, :] = 1.05  # triggers stop at k_stop = 5
    err_base = np.abs(rng.normal(0.5, 0.25, size=(n_t, J)))

    k_base = decide_stop_prefix(err_base, sig_base, tau_sig, min_k=3)

    # Perturb future support & sigma strictly past k_base
    err_fut = err_base.copy()
    sig_fut = sig_base.copy()
    err_fut[k_base:, :] = 999.0
    sig_fut[k_base:, :] = 50.0
    k_fut = decide_stop_prefix(err_fut, sig_fut, tau_sig, min_k=3)

    # NaN-mask future missingness strictly past k_base
    err_miss = err_base.copy()
    sig_miss = sig_base.copy()
    err_miss[k_base:, :] = np.nan
    sig_miss[k_base:, :] = np.nan
    k_miss = decide_stop_prefix(err_miss, sig_miss, tau_sig, min_k=3)

    # Flip held outcomes strictly past k_base (prefix stop depends only on sig_prefix)
    err_out = err_base.copy()
    err_out[k_base:, :] = -err_base[k_base:, :]
    k_out = decide_stop_prefix(err_out, sig_base, tau_sig, min_k=3)

    return {
        "k_stop": int(k_base),
        "future_support_invariant": bool(k_base == k_fut),
        "future_missingness_invariant": bool(k_base == k_miss),
        "future_outcome_invariant": bool(k_base == k_out),
    }


# ================================================================= Helpers & Bootstrap
def _boot_lb(values: Sequence[float], rng: np.random.Generator, boot: int = BOOT) -> tuple[float | None, list[float | None]]:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) < 2:
        return None, [None, None]
    draws = [float(np.mean(arr[rng.integers(0, len(arr), len(arr))])) for _ in range(boot)]
    return float(np.mean(arr)), [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))]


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


# ================================================================= Core E19 Analysis (Stages A-E)
def analyse(frame: pd.DataFrame) -> dict[str, Any]:
    cfg = E.config()
    outer = sm.folds(frame, study.OUTER_FOLDS, "session-outer", cfg["seed"])

    # Stage A: exact E16 historical parity reproduction (unmodified semantics)
    stage_a_e16 = C16.analyse(frame)
    expected_keys_sha = stage_a_e16["query_key_sha256"]

    # Track per-fold Stage B, C, D records on the EXACT matched FIT/CAL/HELD splits
    b_rows = {"HCP_EXACT": [], "LEGACY_POOLED": []}
    b_m_eff_by_fold: list[dict[str, Any]] = []
    b_legacy_vs_exact_diffs: list[float] = []
    b_fin_inf_disagreements = 0

    d_rows = {"SESSION_FRAC_80_90": [], "BONF_SESSION_90": [], "MAX_SCORE_90": []}
    d_any_fin_pass: list[float] = []
    d_complete_req_pass: list[float] = []
    d_bonf_pass: list[float] = []
    d_cal_effective_pids: list[int] = []
    d_cal_effective_pids_comp: list[int] = []
    d_primary_qs: list[float] = []
    d_comp_qs: list[float] = []
    d_inf_cal_folds = 0
    d_inf_cal_folds_comp = 0
    d_total_queries = 0
    d_finite_queries_frac = 0
    d_covered_queries_frac = 0
    d_finite_and_covered_queries_frac = 0
    d_finite_queries_bonf = 0
    d_pid_fin_avail: list[float] = []
    d_pid_formal_joint: list[float] = []
    d_pid_useful_cov: list[float] = []

    c_policies = {"FIXED_K5": [], "FIXED_K10": [], "ADAPTIVE_CAUSAL": []}
    c_late_queries_total = 0
    c_horizon_keys: list[str] = []
    c_per_policy_cal_used = False
    c_tau_stops: list[float] = []

    verify_keys: list[str] = []
    fold_commitments: list[dict[str, Any]] = []
    seen_held_pids: set[str] = set()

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
        tau, tau_raw, c = C16.fit_score_function(fit, cfg)
        cal_recs = C13.records(pop_s, cal_)
        test_sp = C13.records(pop_s, held)

        # Strict query-key match check against Stage A
        kf = sorted(C16._key(r["pid"], i) for r in test_sp for i in r["index"])
        verify_keys.extend(kf)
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
            "held_queries": len(kf),
            "query_key_sha256": hashlib.sha256("\n".join(kf).encode()).hexdigest(),
            "target_mask_sha256": fold_mask_digest,
        })

        cal_scores = [r["err"][K] / C16.sigma(r, tau, tau_raw) for r in cal_recs]
        cal_max = [C16.max_score(r["err"][K], C16.sigma(r, tau, tau_raw), c) for r in cal_recs]
        cal_max_d = [joint_max_score(r["err"][K], C16.sigma(r, tau, tau_raw), c) for r in cal_recs]

        # Fit causal stopping uncertainty threshold strictly inside FIT cross-fit (never pop_s on fit!)
        f2 = sm.folds(fit, 2, "e16-tau", cfg["seed"])
        fit_recs = []
        for k_sub in (0, 1):
            tr_sub, te_sub = fit[f2 != k_sub], fit[f2 == k_sub]
            if len(tr_sub) >= 30 and tr_sub.participant_id.nunique() >= 2:
                fit_recs += C13.records(C67.DayPopulation(tr_sub, cfg, DAY), te_sub)
        fit_sig_medians = [
            float(np.nanmedian(C16.sigma(r, tau, tau_raw)))
            for r in fit_recs
            if np.isfinite(C16.sigma(r, tau, tau_raw)).any()
        ]
        tau_stop = float(np.median(fit_sig_medians)) if fit_sig_medians else 1.5
        c_tau_stops.append(tau_stop)

        # ---- Stage B: Exact HCP per coordinate vs Legacy Pooled at 90% (alpha=0.10)
        q_hcp = np.empty(J, dtype=float)
        q_pool = np.empty(J, dtype=float)
        fold_m_eff: dict[str, int] = {}
        for j_idx, tname in enumerate(E.TARGETS):
            # Aggregate multiple CAL records of the same participant ID
            bags_j: dict[str, list[float]] = {}
            for rc in cal_recs:
                sg_val = float(C16.sigma(rc, tau, tau_raw)[j_idx])
                bags_j.setdefault(str(rc["pid"]), []).extend((rc["err"][K][:, j_idx] / sg_val).tolist())
            hres = hcp_quantile(bags_j.values(), alpha=0.10)
            q_hcp[j_idx] = hres["q"]
            fold_m_eff[tname] = hres["effective_groups"]
            lp_val = float(ri.cluster_quantile([np.asarray(v, float) for v in bags_j.values()], 0.90)[0])
            q_pool[j_idx] = lp_val
            if math.isfinite(hres["q"]) != math.isfinite(lp_val):
                b_fin_inf_disagreements += 1
            elif math.isfinite(hres["q"]) and math.isfinite(lp_val):
                b_legacy_vs_exact_diffs.append(abs(float(hres["q"]) - lp_val))
        b_m_eff_by_fold.append({"fold": int(f), "m_eff_by_coordinate": fold_m_eff})

        # Stage C causal residualization on held & CAL partitions (when full DayPopulation is active)
        held_sessions_by_pid: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {}
        c_cal_scores: dict[str, list[np.ndarray]] = {"FIXED_K5": [], "FIXED_K10": [], "ADAPTIVE_CAUSAL": []}
        if hasattr(pop_s, "residualize"):
            residual_s, _ = pop_s.residualize(held)
            stim_h = pd.Series(True, index=held.index)
            for sup_h, q_h in C67.day_sessions(held, stim_h, stim_h, True, target_day=DAY):
                q_h = q_h[residual_s.loc[q_h.index].notna().any(axis=1)]
                if not q_h.empty:
                    held_sessions_by_pid[str(q_h.participant_id.iloc[0])] = (sup_h, q_h)

            residual_cal, _ = pop_s.residualize(cal_)
            stim_c = pd.Series(True, index=cal_.index)
            budgets_cal = tuple(range(1, LATE_HORIZON_START + 1))
            for sup_c, q_c in C67.day_sessions(cal_, stim_c, stim_c, True, target_day=DAY):
                q_c = q_c[residual_cal.loc[q_c.index].notna().any(axis=1)]
                if q_c.empty:
                    continue
                _, shift_c, diag_c = E._session_core(pop_s, sup_c, q_c, residual_cal, budgets_cal)
                base_c = residual_cal.loc[q_c.index].to_numpy(dtype=float)
                sup_obs_c = np.full((LATE_HORIZON_START, J), np.nan, dtype=float)
                sig_c = np.full((LATE_HORIZON_START, J), np.nan, dtype=float)
                for b_step in budgets_cal:
                    sig_c[b_step - 1] = rel.scales(diag_c[b_step][0], diag_c[b_step][1], tau, tau_raw)["personal"] * units
                    row_bc = sup_c[sup_c.order.eq(b_step)]
                    if not row_bc.empty:
                        sup_obs_c[b_step - 1] = row_bc[E.TARGETS].iloc[0].to_numpy(dtype=float)
                k_adap_c = decide_stop_prefix(sup_obs_c, sig_c, tau_stop, min_k=3)
                for pname, k_cal in (("FIXED_K5", 5), ("FIXED_K10", 10), ("ADAPTIVE_CAUSAL", k_adap_c)):
                    err_c = np.abs(base_c - shift_c[k_cal])
                    sg_c = rel.scales(diag_c[k_cal][0], diag_c[k_cal][1], tau, tau_raw)["personal"]
                    c_cal_scores[pname].append(err_c / sg_c)

        # ---- Stage D: Deduplicated 80%-at-90% calibration threshold on joint max-score (+inf preserved)
        cal_max_by_pid_any: dict[str, list[float]] = {}
        cal_max_by_pid_comp: dict[str, list[float]] = {}
        for rc in cal_recs:
            pid = str(rc["pid"])
            sig_rc = C16.sigma(rc, tau, tau_raw)
            ms = joint_max_score(rc["err"][K], sig_rc, c)
            # any_finite eligibility vs complete_required eligibility
            cal_max_by_pid_any.setdefault(pid, []).extend(ms.tolist())
            comp_mask = np.isfinite(rc["err"][K]).all(axis=1)
            ms_comp = np.where(comp_mask, ms, np.nan)
            cal_max_by_pid_comp.setdefault(pid, []).extend(ms_comp.tolist())

        sf_res = session_fraction_quantile(cal_max_by_pid_any, epsilon=SESSION_FRACTION_EPS, delta=SESSION_FRACTION_DELTA)
        sf_comp = session_fraction_quantile(cal_max_by_pid_comp, epsilon=SESSION_FRACTION_EPS, delta=SESSION_FRACTION_DELTA)
        q_frac = sf_res["q"]
        q_comp = sf_comp["q"]
        d_primary_qs.append(float(q_frac))
        d_comp_qs.append(float(q_comp))
        if sf_res["is_infinite"]:
            d_inf_cal_folds += 1
        if sf_comp["is_infinite"]:
            d_inf_cal_folds_comp += 1
        d_cal_effective_pids.append(sf_res["effective_groups"])
        d_cal_effective_pids_comp.append(sf_comp["effective_groups"])

        # Per-query max-score Bonferroni comparator inflated to session coverage:
        # With max observed session query length n_s, per-query level delta / max(1, n_s) or median query bound
        # Evaluate union-bound Bonferroni across max finite queries per test session
        q_sub90, _, q_max90, _ = C16.split_thresholds(cal_scores, cal_max, 0.10, [SEED, int(f), 90])
        q_sub90_by_policy: dict[str, np.ndarray] = {}
        for p_idx, pname in enumerate(("FIXED_K5", "FIXED_K10", "ADAPTIVE_CAUSAL")):
            if c_cal_scores[pname]:
                c_per_policy_cal_used = True
                q_pol, _, _, _ = C16.split_thresholds(
                    c_cal_scores[pname],
                    [np.zeros(len(s), dtype=float) for s in c_cal_scores[pname]],
                    0.10,
                    [SEED, int(f), 90, p_idx + 1],
                )
                q_sub90_by_policy[pname] = q_pol
            else:
                q_sub90_by_policy[pname] = q_sub90

        by_pid_sp = {r["pid"]: r for r in test_sp}
        for rc in test_cf:
            rs = by_pid_sp[rc["pid"]]
            sg = C16.sigma(rs, tau, tau_raw)
            # Stage B evaluation on identical test mask
            b_rows["HCP_EXACT"].append(C16.session_row(rs, q_hcp * sg, 0.90, units))
            b_rows["LEGACY_POOLED"].append(C16.session_row(rs, q_pool * sg, 0.90, units))

            # Stage D evaluation
            half_frac = (q_frac * sg * c)
            row_frac = C16.session_row(rs, half_frac, 0.90, units)
            row_max = C16.session_row(rs, q_max90 * sg * c, 0.90, units)

            e_mat = rs["err"][K]
            fin_e = np.isfinite(e_mat)
            any_mask = fin_e.any(axis=1)
            comp_mask = fin_e.all(axis=1)
            n_any = int(any_mask.sum())

            # Per-session Bonferroni inflated threshold (union bound over n_any session queries, preserving +inf)
            q_bonf_sess = C16.conformal_rank(
                C16.one_max_per_id(cal_max_d, np.random.default_rng([SEED, int(f), max(1, n_any)])),
                0.10 / max(1, n_any),
            )
            row_bonf = C16.session_row(rs, q_bonf_sess * sg * c, 0.90, units)

            d_rows["SESSION_FRAC_80_90"].append(row_frac)
            d_rows["BONF_SESSION_90"].append(row_bonf)
            d_rows["MAX_SCORE_90"].append(row_max)

            w_frac = np.broadcast_to(half_frac * units, e_mat.shape)
            u_e = e_mat * units
            joint_hits = np.all(
                np.where(fin_e, np.where(np.isinf(w_frac), True, u_e <= w_frac), True),
                axis=1,
            )
            q_fin_obs = np.all(np.where(fin_e, np.isfinite(w_frac), True), axis=1)
            if any_mask.any():
                frac_cov_any = float(np.mean(joint_hits[any_mask]))
                d_any_fin_pass.append(1.0 if frac_cov_any + 1e-12 >= 0.80 else 0.0)
                q_fin_any = q_fin_obs[any_mask]
                q_cov_any = joint_hits[any_mask]
                d_total_queries += int(any_mask.sum())
                d_finite_queries_frac += int(np.sum(q_fin_any))
                d_covered_queries_frac += int(np.sum(q_cov_any))
                d_finite_and_covered_queries_frac += int(np.sum(q_fin_any & q_cov_any))
                d_pid_fin_avail.append(float(np.mean(q_fin_any)))
                d_pid_formal_joint.append(float(np.mean(q_cov_any)))
                d_pid_useful_cov.append(float(np.mean(q_fin_any & q_cov_any)))
                w_bonf = np.broadcast_to((q_bonf_sess * sg * c) * units, e_mat.shape)
                d_finite_queries_bonf += int(np.sum(np.all(np.where(fin_e, np.isfinite(w_bonf), True), axis=1)[any_mask]))
                joint_bonf = np.all(np.where(fin_e, np.where(np.isinf(w_bonf), True, u_e <= w_bonf), True), axis=1)
                d_bonf_pass.append(1.0 if float(np.mean(joint_bonf[any_mask])) + 1e-12 >= 0.80 else 0.0)
            if comp_mask.any():
                w_comp = np.broadcast_to((q_comp * sg * c) * units, e_mat.shape)
                joint_hits_comp = np.all(
                    np.where(fin_e, np.where(np.isinf(w_comp), True, u_e <= w_comp), True),
                    axis=1,
                )
                frac_cov_comp = float(np.mean(joint_hits_comp[comp_mask]))
                d_complete_req_pass.append(1.0 if frac_cov_comp + 1e-12 >= 0.80 else 0.0)

            # ---- Stage C: Causal prefix budget comparison on exact Stage A late-query horizon (order > 10)
            if rc["pid"] in held_sessions_by_pid:
                sup_df, q_df = held_sessions_by_pid[rc["pid"]]
                c_late_queries_total += int(len(q_df))
                c_horizon_keys.extend(C16._key(rc["pid"], idx) for idx in q_df.index)
                budgets = tuple(range(1, LATE_HORIZON_START + 1))
                _, shift_map, diag_map = E._session_core(pop_s, sup_df, q_df, residual_s, budgets)
                base_q = residual_s.loc[q_df.index].to_numpy(dtype=float)

                sup_obs_prefix = np.full((LATE_HORIZON_START, J), np.nan, dtype=float)
                sig_prefix = np.full((LATE_HORIZON_START, J), np.nan, dtype=float)
                for b_step in budgets:
                    sig_prefix[b_step - 1] = (
                        rel.scales(diag_map[b_step][0], diag_map[b_step][1], tau, tau_raw)["personal"] * units
                    )
                    row_b = sup_df[sup_df.order.eq(b_step)]
                    if not row_b.empty:
                        sup_obs_prefix[b_step - 1] = row_b[E.TARGETS].iloc[0].to_numpy(dtype=float)

                k_adap = decide_stop_prefix(sup_obs_prefix, sig_prefix, tau_stop, min_k=3)
                for pname, k_nom in (("FIXED_K5", 5), ("FIXED_K10", 10), ("ADAPTIVE_CAUSAL", k_adap)):
                    usable = int(sup_df[sup_df.order.le(k_nom)][E.TARGETS].notna().any(axis=1).sum())
                    err_k = np.abs(base_q - shift_map[k_nom])
                    sg_k = rel.scales(diag_map[k_nom][0], diag_map[k_nom][1], tau, tau_raw)["personal"]
                    late_rec = {"err": {K: err_k}}
                    late_row = C16.session_row(late_rec, q_sub90_by_policy[pname] * sg_k, 0.90, units)
                    c_policies[pname].append({
                        "nominal_support": int(k_nom),
                        "usable_support": usable,
                        "late_cov": late_row["cov"],
                        "late_joint": late_row["joint"],
                        "late_wid": late_row["wid"],
                        "late_isc": late_row["isc"],
                        "late_mae": late_row["mae"],
                    })

    verify_sha = hashlib.sha256("\n".join(sorted(verify_keys)).encode()).hexdigest()
    key_parity_ok = (verify_sha == expected_keys_sha)

    rng = np.random.default_rng(SEED)

    def _agg_arm(rlist: list[dict[str, Any]]) -> dict[str, Any]:
        if not rlist:
            return {
                "cov": None,
                "joint": None,
                "wid": None,
                "isc": None,
                "mae": None,
                "inf_share": None,
                "finite_availability": None,
                "worst_modality_cov": None,
            }
        mod_covs = {m: C16._mean(rlist, f"cov_{m}") for m in C13.MODALITIES if f"cov_{m}" in rlist[0]}
        finite_mod = [v for v in mod_covs.values() if v is not None]
        inf_share_mean = C16._mean(rlist, "inf_share")
        return {
            "cov": C16._mean(rlist, "cov"),
            "joint": C16._mean(rlist, "joint"),
            "wid": C16._mean(rlist, "wid"),
            "isc": C16._mean(rlist, "isc"),
            "mae": C16._mean(rlist, "mae"),
            "inf_share": inf_share_mean,
            "finite_availability": (1.0 - float(inf_share_mean)) if inf_share_mean is not None else None,
            "worst_modality_cov": min(finite_mod) if finite_mod else None,
            **{f"cov_{m}": v for m, v in mod_covs.items()},
        }

    # Stage D bootstrap lower bound (95%)
    frac_mean, (frac_lo, frac_hi) = _boot_lb(d_any_fin_pass, rng)
    comp_mean, (comp_lo, comp_hi) = _boot_lb(d_complete_req_pass, rng)
    bonf_mean, (bonf_lo, bonf_hi) = _boot_lb(d_bonf_pass, rng)
    finite_rate_d = float(d_finite_queries_frac / max(1, d_total_queries))
    finite_rate_bonf = float(d_finite_queries_bonf / max(1, d_total_queries))

    cf_90_wid = stage_a_e16["levels"]["90"]["CF"].get("wid")
    d_90_stats = _agg_arm(d_rows["SESSION_FRAC_80_90"])
    width_vs_cf = (
        float(d_90_stats["wid"] / cf_90_wid)
        if (d_90_stats["wid"] is not None and cf_90_wid is not None and cf_90_wid > 0)
        else None
    )

    stage_b = {
        "evaluated_targets": list(E.TARGETS),
        "HCP_EXACT_90": _agg_arm(b_rows["HCP_EXACT"]),
        "LEGACY_POOLED_90": _agg_arm(b_rows["LEGACY_POOLED"]),
        "max_abs_cell_threshold_diff": float(max(b_legacy_vs_exact_diffs)) if b_legacy_vs_exact_diffs else 0.0,
        "finite_vs_infinite_disagreements": int(b_fin_inf_disagreements),
        "m_eff_by_fold": b_m_eff_by_fold,
        "min_m_eff_across_all_folds_coords": int(min(v for f in b_m_eff_by_fold for v in f["m_eff_by_coordinate"].values()))
        if b_m_eff_by_fold
        else 0,
    }

    horizon_sha = hashlib.sha256("\n".join(sorted(c_horizon_keys)).encode()).hexdigest() if c_horizon_keys else None
    policy_summaries = {
        pname: {
            "sessions": len(plist),
            "mean_nominal_support": float(np.mean([p["nominal_support"] for p in plist])) if plist else None,
            "mean_usable_support": float(np.mean([p["usable_support"] for p in plist])) if plist else None,
            "late_cov": C16._mean([{"cov": p["late_cov"]} for p in plist], "cov") if plist else None,
            "late_joint": C16._mean([{"joint": p["late_joint"]} for p in plist], "joint") if plist else None,
            "late_wid": C16._mean([{"wid": p["late_wid"]} for p in plist], "wid") if plist else None,
        }
        for pname, plist in c_policies.items()
    }
    frontier_rows = {
        pname: {
            **policy_summaries[pname],
            "late_isc": C16._mean([{"isc": p["late_isc"]} for p in plist], "isc") if plist else None,
            "late_mae": C16._mean([{"mae": p["late_mae"]} for p in plist], "mae") if plist else None,
        }
        for pname, plist in c_policies.items()
    }
    frontier: dict[str, Any] = {}
    for pname, ps in frontier_rows.items():
        dom = False
        if ps["mean_usable_support"] is not None and ps["late_wid"] is not None and ps["late_mae"] is not None:
            for oname, osum in frontier_rows.items():
                if oname == pname or osum["mean_usable_support"] is None or osum["late_wid"] is None or osum["late_mae"] is None:
                    continue
                if (
                    osum["mean_usable_support"] <= ps["mean_usable_support"]
                    and osum["late_wid"] <= ps["late_wid"]
                    and osum["late_mae"] <= ps["late_mae"]
                    and (osum["late_joint"] or 0.0) >= (ps["late_joint"] or 0.0)
                    and (
                        osum["mean_usable_support"] < ps["mean_usable_support"]
                        or osum["late_wid"] < ps["late_wid"]
                        or osum["late_mae"] < ps["late_mae"]
                        or (osum["late_joint"] or 0.0) > (ps["late_joint"] or 0.0)
                    )
                ):
                    dom = True
                    break
        frontier[pname] = {**ps, "pareto_dominated": dom}
    stage_c = {
        "common_late_queries_evaluated": int(c_late_queries_total),
        "horizon_key_sha256": horizon_sha,
        "horizon_start_index": LATE_HORIZON_START,
        "calibration_mode": "per_policy_cal_split_conformal" if c_per_policy_cal_used else "shared_cal_fallback",
        "tau_stop_fit_only": float(np.mean(c_tau_stops)) if c_tau_stops else None,
        "tau_stop_fit_only_by_fold": c_tau_stops,
        "guided_acquisition_note": "Historical negative guided-acquisition result preserved; no acquisition claim made.",
        "adversarial_perturbation_audit": run_causal_perturbation_audit(SEED),
        "policies": policy_summaries,
        "matched_evidence_cost_frontier": frontier,
    }

    stage_d = {
        "epsilon": SESSION_FRACTION_EPS,
        "delta": SESSION_FRACTION_DELTA,
        "nominal_theorem_target": 1.0 - SESSION_FRACTION_DELTA,
        "empirical_acceptance_lb_rule": 0.85,
        "one_held_session_per_id_verified": True,
        "cal_effective_participants_by_fold": d_cal_effective_pids,
        "infinite_cal_folds": int(d_inf_cal_folds),
        "any_finite_eligibility": {
            "sessions": len(d_any_fin_pass),
            "primary_fold_thresholds_tagged": [RC.encode_unbounded(q) for q in d_primary_qs],
            "session_fraction_ge80_rate": frac_mean,
            "ci95": [frac_lo, frac_hi],
            "finite_query_availability": finite_rate_d,
        },
        "complete_required_eligibility": {
            "sessions": len(d_complete_req_pass),
            "complete_fold_thresholds_tagged": [RC.encode_unbounded(q) for q in d_comp_qs],
            "cal_effective_participants_by_fold": d_cal_effective_pids_comp,
            "infinite_cal_folds": int(d_inf_cal_folds_comp),
            "session_fraction_ge80_rate": comp_mean,
            "ci95": [comp_lo, comp_hi],
        },
        "comparator_session_bonferroni": {
            "session_fraction_ge80_rate": bonf_mean,
            "ci95": [bonf_lo, bonf_hi],
            "finite_query_availability": finite_rate_bonf,
            "summary": _agg_arm(d_rows["BONF_SESSION_90"]),
        },
        "summary": d_90_stats,
    }

    # Exact direct query-level intersection AND participant-balanced intersection
    useful_and_covered = float(d_finite_and_covered_queries_frac / d_total_queries) if d_total_queries > 0 else None
    formal_query_joint = float(d_covered_queries_frac / d_total_queries) if d_total_queries > 0 else None
    useful_pb = float(np.mean(d_pid_useful_cov)) if d_pid_useful_cov else None
    fin_avail_pb = float(np.mean(d_pid_fin_avail)) if d_pid_fin_avail else None
    formal_joint_pb = float(np.mean(d_pid_formal_joint)) if d_pid_formal_joint else None
    min_cal_m = min(d_cal_effective_pids) if d_cal_effective_pids else 0
    stage_e = {
        "mathematical_joint_coverage": d_90_stats["joint"],
        "formal_query_joint_coverage": formal_query_joint,
        "mathematical_marginal_coverage": d_90_stats["cov"],
        "worst_modality_cov": d_90_stats.get("worst_modality_cov"),
        "finite_interval_availability": finite_rate_d,
        "practical_width": d_90_stats["wid"],
        "width_ratio_vs_stage_a_cf": width_vs_cf,
        "useful_and_covered_rate": useful_and_covered,
        "useful_and_covered_rate_participant_balanced": useful_pb,
        "finite_interval_availability_participant_balanced": fin_avail_pb,
        "formal_joint_coverage_participant_balanced": formal_joint_pb,
        "useful_and_covered_numerator": int(d_finite_and_covered_queries_frac),
        "useful_and_covered_denominator": int(d_total_queries),
        "finite_queries_numerator": int(d_finite_queries_frac),
        "formal_joint_covered_queries_numerator": int(d_covered_queries_frac),
        "point_mae": d_90_stats["mae"],
        "evidence_consumption_k": K,
        "refusals_infinite_folds": int(d_inf_cal_folds),
        "selective_risk_nonvacuity": {
            "min_cal_participants": int(min_cal_m),
            "min_m_required_at_alpha0p10": 9,
            "infinite_cal_folds": int(d_inf_cal_folds),
            "finite_interval_availability": finite_rate_d,
            "nonvacuous": bool(min_cal_m >= 9 and d_inf_cal_folds == 0 and finite_rate_d > 0.0),
            "note": "Feasibility report only; Uniform(0,1) m=9 counterexample proves narrow-width selection (q<=0.5) drops E[q] from 0.90 to 0.45.",
        },
    }

    return _json_safe({
        "sessions": stage_a_e16["sessions"],
        "queries": stage_a_e16["queries"],
        "query_key_sha256": expected_keys_sha,
        "stage_a_query_key_parity": bool(key_parity_ok),
        "fold_commitments": fold_commitments,
        "Stage_A_parity": stage_a_e16,
        "Stage_B_hcp": stage_b,
        "Stage_C_causal_budget": stage_c,
        "Stage_D_session_fraction": stage_d,
        "Stage_E_usable_assurance": stage_e,
    })


def decide(a: dict[str, Any]) -> dict[str, Any]:
    """Frozen Stage A parity + Stage D primary E19 acceptance rules (no post-hoc tuning)."""
    sd = a["Stage_D_session_fraction"]
    elig = sd["any_finite_eligibility"]
    ci_lo = elig["ci95"][0]
    fin_avail = elig["finite_query_availability"]
    min_m_b = a["Stage_B_hcp"]["min_m_eff_across_all_folds_coords"]

    if not a.get("stage_a_query_key_parity", False):
        primary_status = "stopped_query_key_mismatch"
    elif min_m_b < 9:
        primary_status = "stopped_insufficient_m_eff_lt_9"
    elif ci_lo is None or fin_avail is None:
        primary_status = "insufficient"
    elif ci_lo >= 0.85 and fin_avail >= 0.70:
        primary_status = "session_fraction_accepted"
    elif ci_lo < 0.85 and fin_avail >= 0.70:
        primary_status = "validity_below_acceptance_lb"
    else:
        primary_status = "usability_limited"

    return {
        "primary_e19_status": primary_status,
        "stage_a_e16_decisions": C16.decide(a["Stage_A_parity"]),
        "validity_ci_lo_ge_0p85": bool(ci_lo is not None and ci_lo >= 0.85),
        "usability_finite_rate_ge_0p70": bool(fin_avail is not None and fin_avail >= 0.70),
        "stop_m_eff_lt_9_triggered": bool(min_m_b < 9),
    }


def stage_analysis(frame: pd.DataFrame, path: str) -> None:
    """Top-level multiprocessing target for bounded Stage A-E computation."""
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
    """End-to-end E19 runner on mounted organizer data or synthetic raw BDF fixture."""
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
        "study": "PhysioTrust Campaign E19 (session-fraction predictive assurance & HCP)",
        "mode": "organizer_mount" if mounted else "synthetic_fixture",
        "protocol_lf_sha256": manifest["files"]["FREEZE_E19.md"],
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
    stages = cloud._bounded({"E19_assurance": (stage_analysis, frame)}, budget)
    receipt["stages"] = {name: phase for name, (_, phase) in stages.items()}
    st_val, st_phase = stages["E19_assurance"]
    if st_phase["status"] == "computed" and st_val.get("status") == "failed":
        receipt["E19"] = None
        receipt["job_status"] = "analysis_failed:" + st_val["error"]
    elif st_phase["status"] == "computed":
        try:
            receipt["E19"] = {"status": "computed", "analysis": st_val, "decisions": decide(st_val)}
            receipt["job_status"] = "completed"
        except Exception as err:  # noqa: BLE001
            receipt["E19"] = None
            receipt["job_status"] = f"aggregation_failed:{type(err).__name__}"
    else:
        receipt["E19"] = None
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
        raise RuntimeError(f"campaign E19 incomplete: {receipt['job_status']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    a = parser.parse_args()
    r = run(a.data, a.out, mounted=False, workers=a.workers)
    print(r["job_status"], r.get("elapsed_seconds"))
    raise SystemExit(0 if r["job_status"] == "completed" else 1)
