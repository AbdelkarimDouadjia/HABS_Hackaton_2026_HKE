"""E30C: reference-stability gate on real held sessions under predefined support perturbations (FREEZE_E30C.md).

Setting = E19 exactly: Day-2 held sessions, support budget K = 5, eye-free M18 population (`DayPopulation`), outer
participant folds `study.OUTER_FOLDS` ("session-outer"). For each held session the support residuals (pre-query),
the rest prior and the fitted per-coordinate EB rules are those of M18. Only the support values are perturbed, by
predefined synthetic interventions; the query rows and their targets are never changed.

Arms (all receive the same support values, prior and rules):
    POP            prior only (population predictor)
    PERSONAL       the operational M18 rule (= `robust_rest_eb.apply_eb`; parity is checked on CLEAN)
    FIXED_SHRINK   prior + 0.5 (PERSONAL - prior)
    MEDIAN         the M18 rule applied to n copies of the support median
    TRIM1          the M18 rule after dropping the support value farthest from the support median (n >= 3)
    GATE_TRIM      primary candidate: PERSONAL unless the b = 1 deletion-envelope width exceeds tau_j, then TRIM1
    GATE_SHRINK    secondary candidate: PERSONAL unless width > tau_j, then the envelope point closest to the prior
tau_j is the 0.95 quantile of CLEAN b = 1 envelope widths on cross-fitted *training* sessions (support values only;
no query target and no held-fold data). Nothing is tuned on outcomes.
"""
from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
import pandas as pd

from . import campaign_e13 as C13
from . import campaign_e16 as C16
from . import campaign_e6_e7 as C67
from . import engine as E
from . import reference_stability as RS
from . import study
from .method import robust_rest_eb as rr
from .method import session_models as sm

K, DAY = C13.K, C13.TARGET_DAY            # 5 support clips, Day-2 sessions (E16/E19 setting)
J = len(E.TARGETS)
MOD_IDX = C13.MOD_IDX
BUDGET = 1                                # deletion budget of the stability certificate (values per coordinate)
FLAG_QUANTILE = 0.95
SPIKE, SHIFT, SCALE = 4.0, 1.0, 3.0       # normalised residual units (population scale)
MARGIN = 0.005                            # absolute, equal-modality normalised MAE
N_BOOT, SEED_BOOT = 1000, 20261230
MIN_SESSIONS = 30
PERTURBATIONS = ("CLEAN", "SPIKE_POS", "SPIKE_NEG", "SHIFT_POS", "SHIFT_NEG", "SCALE3")
POOLED = {"CLEAN": ("CLEAN",), "SPIKE": ("SPIKE_POS", "SPIKE_NEG"), "SHIFT": ("SHIFT_POS", "SHIFT_NEG"),
          "SCALE3": ("SCALE3",)}
ARMS = ("POP", "PERSONAL", "FIXED_SHRINK", "MEDIAN", "TRIM1", "GATE_TRIM", "GATE_SHRINK")
ROBUST_COMPARATORS = ("FIXED_SHRINK", "MEDIAN", "TRIM1")


# ------------------------------------------------------------------------------------------------ perturbations
def perturb(V: np.ndarray, kind: str) -> np.ndarray:
    """V: support residuals, rows in clip order (earliest first), NaN = unobserved. Returns a perturbed copy."""
    W = np.array(V, float, copy=True)
    if kind == "CLEAN":
        return W
    if kind in ("SPIKE_POS", "SPIKE_NEG"):
        s = SPIKE if kind == "SPIKE_POS" else -SPIKE
        for j in range(W.shape[1]):          # one corrupted clip: the earliest clip observed on this coordinate
            idx = np.flatnonzero(np.isfinite(W[:, j]))
            if idx.size:
                W[idx[0], j] += s
        return W
    if kind in ("SHIFT_POS", "SHIFT_NEG"):
        return W + (SHIFT if kind == "SHIFT_POS" else -SHIFT)
    if kind == "SCALE3":
        return W * SCALE
    raise ValueError(kind)


# ------------------------------------------------------------------------------------------------ arms
def _trim1(v: np.ndarray) -> np.ndarray:
    if v.size < 3:
        return v
    i = int(np.argmax(np.abs(v - np.median(v))))     # first maximiser in clip order
    return np.delete(v, i)


def coordinate_arms(v: np.ndarray, prior: float, rule: tuple[str, float], tau: float) -> tuple[dict[str, float], float, bool]:
    """All arm estimates for one coordinate. Returns (estimates, envelope width, flagged)."""
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    kind, lam = rule
    est = lambda x: RS.estimate(x, prior=prior, lam=lam, kind=kind)   # noqa: E731
    pers = est(v)
    out = {"POP": float(prior), "PERSONAL": pers, "FIXED_SHRINK": float(prior + 0.5 * (pers - prior)),
           "MEDIAN": est(np.full(v.size, np.median(v))) if v.size else float(prior), "TRIM1": est(_trim1(v))}
    if kind == "zero" or v.size == 0:
        width, flagged = 0.0, False
        out |= {"GATE_TRIM": pers, "GATE_SHRINK": pers}
        return out, width, flagged
    env = RS.envelope(v, BUDGET, prior=prior, lam=lam, kind=kind)
    width = env.width
    flagged = bool(width > tau)
    closest = float(np.clip(prior, env.lower, env.upper))
    out |= {"GATE_TRIM": out["TRIM1"] if flagged else pers, "GATE_SHRINK": closest if flagged else pers}
    return out, float(width), flagged


def _support_matrix(support: pd.DataFrame, residual: pd.DataFrame) -> np.ndarray:
    sup = support[support.order.le(K)].sort_values("order", kind="stable")
    return residual.loc[sup.index].to_numpy(dtype=float).reshape(len(sup), J)


def _prior(pop, q: pd.DataFrame) -> np.ndarray:
    return rr.predict_rest(pop.rest_m, {rc: rr.rest_value_from(q, rc) for rc in E.REST})


def training_thresholds(train: pd.DataFrame, cfg: dict, rules: list[tuple[str, float]]) -> tuple[np.ndarray, dict]:
    """tau_j from CLEAN b = 1 envelope widths of cross-fitted training sessions (support values only)."""
    split = sm.folds(train, 2, "e30c-tau", cfg["seed"])
    widths: list[list[float]] = [[] for _ in range(J)]
    n_sessions = 0
    for h in (0, 1):
        fit, oth = train[split != h], train[split == h]
        if len(fit) < 30 or fit.participant_id.nunique() < 2 or oth.empty:
            continue
        pop_h = C67.DayPopulation(fit, cfg, DAY)
        res_h, _ = pop_h.residualize(oth)
        stim = pd.Series(True, index=oth.index)
        for support, q in C67.day_sessions(oth, stim, stim, True, target_day=DAY):
            V, pr = _support_matrix(support, res_h), _prior(pop_h, q)
            if V.shape[0] == 0:
                continue
            n_sessions += 1
            for j in range(J):
                kind, lam = rules[j]
                v = V[:, j][np.isfinite(V[:, j])]
                if kind == "zero" or v.size == 0:
                    continue
                widths[j].append(RS.envelope(v, BUDGET, prior=float(pr[j]), lam=lam, kind=kind).width)
    tau = np.array([np.quantile(w, FLAG_QUANTILE) if w else np.inf for w in widths])
    return tau, {"training_sessions": n_sessions, "widths_per_coordinate": [len(w) for w in widths]}


# ------------------------------------------------------------------------------------------------ evaluation
def _session_scores(B: np.ndarray, theta: np.ndarray) -> tuple[float, dict[str, float], float, int]:
    """Equal-modality session score, modality scores, sum |err| and count over finite targets."""
    err = np.abs(B - theta[None, :])
    fin = np.isfinite(err)
    cj = np.array([err[fin[:, j], j].mean() if fin[:, j].any() else np.nan for j in range(J)])
    mods = {m: float(np.nanmean(cj[idx])) if np.isfinite(cj[idx]).any() else np.nan for m, idx in MOD_IDX.items()}
    vals = [v for v in mods.values() if np.isfinite(v)]
    return (float(np.mean(vals)) if vals else np.nan), mods, float(err[fin].sum()), int(fin.sum())


def session_records(frame: pd.DataFrame, cfg: dict | None = None) -> tuple[list[dict], dict]:
    """Per held session: equal-modality scores for every arm x perturbation, flags, support counts (in memory only)."""
    cfg = cfg or E.config()
    outer = sm.folds(frame, study.OUTER_FOLDS, "session-outer", cfg["seed"])
    recs: list[dict] = []
    folds: dict[int, dict] = {}
    seen: set[str] = set()
    parity = 0.0
    keys: list[str] = []
    for f in sorted(outer.unique()):
        train, held = frame[outer != f], frame[outer == f]
        pop = C67.DayPopulation(train, cfg, DAY)
        rules = [(str(k), float(l)) for k, l in pop.rules]
        tau, tinfo = training_thresholds(train, cfg, rules)
        residual, _ = pop.residualize(held)
        stim = pd.Series(True, index=held.index)
        n_f = 0
        for support, q in C67.day_sessions(held, stim, stim, True, target_day=DAY):
            q = q[residual.loc[q.index].notna().any(axis=1)]
            if q.empty:
                continue
            pid = str(q.participant_id.iloc[0])
            if pid in seen:
                raise RuntimeError("one held Day-2 session per participant violated")
            seen.add(pid)
            V, pr = _support_matrix(support, residual), _prior(pop, q)
            B = residual.loc[q.index].to_numpy(dtype=float)
            ref = rr.apply_eb(support, residual, K, pr, pop.rules)
            rec = {"pid": pid, "fold": int(f), "n_queries": int(len(q)),
                   "usable_support": [int(np.isfinite(V[:, j]).sum()) for j in range(J)],
                   "score": {}, "mods": {}, "abs_sum": {}, "abs_n": {}, "flags": {}, "flag_eligible": 0}
            rec["flag_eligible"] = int(sum(1 for j in range(J) if rules[j][0] != "zero" and np.isfinite(V[:, j]).any()))
            for p in PERTURBATIONS:
                Vp = perturb(V, p)
                th = {a: np.empty(J) for a in ARMS}
                nflag = 0
                for j in range(J):
                    est, _, fl = coordinate_arms(Vp[:, j], float(pr[j]), rules[j], float(tau[j]))
                    nflag += int(fl)
                    for a in ARMS:
                        th[a][j] = est[a]
                if p == "CLEAN":
                    parity = max(parity, float(np.max(np.abs(th["PERSONAL"] - ref))))
                rec["flags"][p] = nflag
                for a in ARMS:
                    s, mods, asum, an = _session_scores(B, th[a])
                    rec["score"][(a, p)], rec["mods"][(a, p)] = s, mods
                    rec["abs_sum"][(a, p)], rec["abs_n"][(a, p)] = asum, an
            keys.extend(C16._key(pid, i) for i in q.index)
            recs.append(rec)
            n_f += 1
        folds[int(f)] = {"held_sessions": n_f, "tau": [None if not np.isfinite(t) else float(t) for t in tau],
                         "rule_kinds": [k for k, _ in rules], **tinfo}
    meta = {"folds": folds, "personal_parity_max_abs": parity,
            "query_key_sha256": hashlib.sha256("\n".join(sorted(keys)).encode()).hexdigest()}
    return recs, meta


def _pooled(rec: dict, a: str, pool: str) -> float:
    v = [rec["score"][(a, p)] for p in POOLED[pool]]
    return float(np.mean(v)) if all(np.isfinite(v)) else np.nan


def _boot(diff: np.ndarray, rng: np.random.Generator) -> tuple[list[float], int]:
    d = diff[np.isfinite(diff)]
    if d.size == 0:
        return [float("nan"), float("nan")], 0
    idx = rng.integers(0, d.size, size=(N_BOOT, d.size))
    m = d[idx].mean(axis=1)
    return [float(np.quantile(m, .025)), float(np.quantile(m, .975))], N_BOOT


def evaluate(recs: list[dict], meta: dict) -> dict[str, Any]:
    n = len(recs)
    if n < MIN_SESSIONS:
        return {"status": "computed", "insufficient_sessions": True, "sessions": n, "meta": _public_meta(meta)}
    S = {(a, pool): np.array([_pooled(r, a, pool) for r in recs]) for a in ARMS for pool in POOLED}
    mae = {pool: {a: float(np.nanmean(S[(a, pool)])) for a in ARMS} for pool in POOLED}
    pooled_coord = {pool: {a: float(sum(r["abs_sum"][(a, p)] for r in recs for p in POOLED[pool])
                                    / max(1, sum(r["abs_n"][(a, p)] for r in recs for p in POOLED[pool])))
                           for a in ARMS} for pool in POOLED}
    modality = {pool: {a: {m: float(np.nanmean([np.mean([r["mods"][(a, p)][m] for p in POOLED[pool]]) for r in recs]))
                           for m in MOD_IDX} for a in ARMS} for pool in POOLED}
    best = {pool: min(ROBUST_COMPARATORS, key=lambda a: mae[pool][a]) for pool in POOLED}
    rng = np.random.default_rng(SEED_BOOT)
    contrasts: dict[str, dict] = {}

    def con(name, worse, better, pool):     # positive = `better` has lower MAE
        d = S[(worse, pool)] - S[(better, pool)]
        ci, nd = _boot(d, rng)
        contrasts[name] = {"mean": float(np.nanmean(d)), "ci95": ci, "valid_draws": nd, "pool": pool,
                           "worse_minus_better": [worse, better]}

    con("SPIKE_PERSONAL_minus_GATE_TRIM", "PERSONAL", "GATE_TRIM", "SPIKE")
    con("CLEAN_PERSONAL_minus_GATE_TRIM", "PERSONAL", "GATE_TRIM", "CLEAN")
    con("SPIKE_BESTROBUST_minus_GATE_TRIM", best["SPIKE"], "GATE_TRIM", "SPIKE")
    con("CLEAN_BESTROBUST_minus_GATE_TRIM", best["CLEAN"], "GATE_TRIM", "CLEAN")
    con("SPIKE_PERSONAL_minus_GATE_SHRINK", "PERSONAL", "GATE_SHRINK", "SPIKE")
    con("CLEAN_PERSONAL_minus_GATE_SHRINK", "PERSONAL", "GATE_SHRINK", "CLEAN")
    con("SHIFT_PERSONAL_minus_GATE_TRIM", "PERSONAL", "GATE_TRIM", "SHIFT")
    con("SCALE3_PERSONAL_minus_GATE_TRIM", "PERSONAL", "GATE_TRIM", "SCALE3")
    con("CLEAN_POP_minus_PERSONAL", "POP", "PERSONAL", "CLEAN")
    con("CLEAN_POP_minus_GATE_TRIM", "POP", "GATE_TRIM", "CLEAN")
    con("SPIKE_TRIM1_minus_GATE_TRIM", "TRIM1", "GATE_TRIM", "SPIKE")
    con("CLEAN_TRIM1_minus_GATE_TRIM", "TRIM1", "GATE_TRIM", "CLEAN")

    elig = sum(r["flag_eligible"] for r in recs)
    flag_rate = {p: (sum(r["flags"][p] for r in recs) / elig if elig else 0.0) for p in PERTURBATIONS}
    flag_rate_pooled = {pool: float(np.mean([flag_rate[p] for p in POOLED[pool]])) for pool in POOLED}
    session_any_flag = {p: float(np.mean([r["flags"][p] > 0 for r in recs])) for p in PERTURBATIONS}
    degradation = {pool: {a: mae[pool][a] - mae["CLEAN"][a] for a in ARMS} for pool in POOLED if pool != "CLEAN"}
    worst = {pool: {a: max(modality[pool][a], key=lambda m: modality[pool][a][m]) for a in ARMS} for pool in POOLED}
    us = np.array([u for r in recs for u in r["usable_support"]])
    sensitivity = _sensitivity(recs)
    return {"status": "computed", "insufficient_sessions": False, "sessions": n,
            "queries": int(sum(r["n_queries"] for r in recs)),
            "mae_equal_modality": mae, "mae_pooled_coordinate": pooled_coord, "mae_modality": modality,
            "worst_modality": worst, "degradation": degradation, "strongest_robust_comparator": best,
            "contrasts": contrasts, "flag_rate": flag_rate, "flag_rate_pooled": flag_rate_pooled,
            "session_any_flag_rate": session_any_flag, "flag_eligible_coordinate_sessions": int(elig),
            "usable_support_quantiles": {str(q): float(np.quantile(us, q)) for q in (0, .1, .5, .9, 1)} if us.size else {},
            "sensitivity_clean": sensitivity,
            "frozen": {"K": K, "day": DAY, "budget": BUDGET, "flag_quantile": FLAG_QUANTILE, "spike": SPIKE,
                       "shift": SHIFT, "scale": SCALE, "margin": MARGIN, "n_boot": N_BOOT, "seed_boot": SEED_BOOT,
                       "min_sessions": MIN_SESSIONS, "outer_folds": study.OUTER_FOLDS},
            "meta": _public_meta(meta)}


def _sensitivity(recs: list[dict]) -> dict:
    """Descriptive (CLEAN): does the gate flag sessions where the personal correction hurts relative to POP?"""
    fl, nf = [], []
    for r in recs:
        d = r["score"][("PERSONAL", "CLEAN")] - r["score"][("POP", "CLEAN")]
        if np.isfinite(d):
            (fl if r["flags"]["CLEAN"] > 0 else nf).append(d)
    return {"sessions_flagged": len(fl), "sessions_unflagged": len(nf),
            "mean_personal_minus_pop_flagged": float(np.mean(fl)) if fl else None,
            "mean_personal_minus_pop_unflagged": float(np.mean(nf)) if nf else None}


def _public_meta(meta: dict) -> dict:
    return {"folds": meta["folds"], "personal_parity_max_abs": meta["personal_parity_max_abs"],
            "query_key_sha256": meta["query_key_sha256"]}


# ------------------------------------------------------------------------------------------------ labels
def _t(c: dict) -> tuple[float, float, float]:
    return c["mean"], c["ci95"][0], c["ci95"][1]


def labels(a: dict[str, Any]) -> dict[str, Any]:
    if a.get("insufficient_sessions"):
        s = "insufficient_sessions"
        return {"status": "decided", "label": s, "label_clean": s, "label_robust": s, "label_robust_clean": s,
                "falsification": {}}
    C = a["contrasts"]
    sm_, slo, shi = _t(C["SPIKE_PERSONAL_minus_GATE_TRIM"])
    clo = _t(C["CLEAN_PERSONAL_minus_GATE_TRIM"])[1]
    clean_ok = clo > -MARGIN                          # GATE_TRIM no worse than PERSONAL on CLEAN beyond the margin
    label_clean = "gate_clean_noninferior" if clean_ok else "gate_clean_noninferiority_not_shown"
    if sm_ >= MARGIN and slo > 0:
        prim = "gate_reduces_spike_harm" if clean_ok else "gate_spike_gain_without_clean_safeguard"
    elif shi < MARGIN:
        prim = "gate_spike_gain_excluded"
    else:
        prim = "gate_spike_inconclusive"

    def rob(c):
        _, lo, _ = _t(c)
        return ("gate_beats_strongest_robust" if lo > 0 else
                "gate_noninferior_to_strongest_robust" if lo > -MARGIN else "gate_noninferiority_to_robust_not_shown")

    fr, fp = a["flag_rate"], a["flag_rate_pooled"]
    shm = _t(C["SHIFT_PERSONAL_minus_GATE_TRIM"])[0]
    sens = a["sensitivity_clean"]
    fals = {"F1_spike_flag_rate_ge_0.5": bool(fp["SPIKE"] >= 0.5),
            "F2_clean_flag_rate_le_0.10": bool(fr["CLEAN"] <= 0.10),
            "F3_shift_not_detected": bool(fp["SHIFT"] <= fr["CLEAN"] + 0.02),
            "F4_shift_gate_no_effect": bool(abs(shm) <= MARGIN),
            "F5_flagged_sessions_personal_worse": (None if sens["mean_personal_minus_pop_flagged"] is None
                                                   or sens["mean_personal_minus_pop_unflagged"] is None else
                                                   bool(sens["mean_personal_minus_pop_flagged"]
                                                        > sens["mean_personal_minus_pop_unflagged"]))}
    return {"status": "decided", "label": prim, "label_clean": label_clean,
            "label_robust": rob(C["SPIKE_BESTROBUST_minus_GATE_TRIM"]),
            "label_robust_clean": rob(C["CLEAN_BESTROBUST_minus_GATE_TRIM"]), "falsification": fals}


def evaluate_e30c(frame: pd.DataFrame, cfg: dict | None = None) -> dict[str, Any]:
    recs, meta = session_records(frame, cfg)
    return evaluate(recs, meta)
