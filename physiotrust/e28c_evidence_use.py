"""E28C: nested evidence-use policy on the E27C same-horizon predictions (FREEZE_E28C.md).

E27C found no average ordering gain from same-horizon physiology (P) beyond the personal-history reference (T), but
P still reverses about 2.2% of T's decisions, split almost evenly into helpful and harmful reversals. E28C asks a
different, decision-level question: can a policy, learned only from data that never contains the evaluated
participants, decide *query by query* when to use P instead of T, and so lower the frozen decision loss?

Two settings, separated by information time:

| Setting | Policy may condition on | Saves acquisition cost? |
|---|---|---|
| USE | T's prediction, P's prediction and P's observed signal quality (the physiology is already recorded) | no |
| ACQUIRE | T's prediction and history support only (P's values are not yet observed) | yes (descriptive cost curve) |

Nested evaluation, per outer participant fold k (the E27C folds):
1. outer predictions p_T, p_P for fold k come from `E27C.build` unchanged, so T_ONLY and P_ALWAYS reproduce E27C;
2. inner out-of-fold predictions for the outer-training participants come from `E27C.build` run on the frame with
   fold k removed (each inner fold j is predicted by models fitted on folds other than k and j);
3. the value models are fitted on those inner rows only (realised gain G = L(T) - L(P) is their target);
4. the policy is then frozen, applied to fold k's predictions without reading fold k's outcomes, and only then is
   the realised decision loss computed.
No threshold, ridge or feature is chosen from outcomes: the decision threshold is fixed at 0 (use P when its
predicted gain is positive) and the ridge is a frozen constant.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from . import e24c_ordinal as O
from . import e27c_samehorizon as E27

SEED_BOOT = 20261228
N_BOOT = 1000
MARGIN = 0.005                # practical margin on decision-loss reduction (loss units, participant-balanced)
COST = E27.ABSTAIN_COST       # 0.35, the E27C abstention cost
VALUE_RIDGE = 1e-4            # ridge on the value-model coefficients (weights sum to 1)
THRESHOLD = 0.0               # use / acquire iff predicted gain > THRESHOLD
MIN_INNER_DIFF_ROWS = 200     # per outer fold: inner rows where T and P decisions differ
MIN_INNER_PARTICIPANTS = 20   # per outer fold: participants contributing such rows
COST_GRID = (0.0, 0.001, 0.002, 0.005, 0.01)   # descriptive acquisition-cost sensitivity (loss units per query)

CASES = ("FLIP", "T_ACT_P_ABST", "T_ABST_P_ACT")
USE_FEATURES = ("one", "conf_T", "conf_P", "u_pair")
ACQ_FEATURES = ("one", "act_T", "conf_T", "act_T_x_conf_T", "history")
POLICIES = ("T_ONLY", "P_ALWAYS", "VALUE_USE", "RANDOM_USE", "UNCERTAINTY_USE", "MAXCONF_USE",
            "VALUE_ACQ", "RANDOM_ACQ", "UNCERTAINTY_ACQ", "ORACLE_USE")
CONTRASTS = {  # reduction in decision loss of the first policy relative to the second (positive = better)
    "VALUE_USE_vs_T_ONLY": ("VALUE_USE", "T_ONLY"),
    "VALUE_USE_vs_RANDOM_USE": ("VALUE_USE", "RANDOM_USE"),
    "VALUE_USE_vs_UNCERTAINTY_USE": ("VALUE_USE", "UNCERTAINTY_USE"),
    "VALUE_USE_vs_P_ALWAYS": ("VALUE_USE", "P_ALWAYS"),
    "VALUE_USE_vs_MAXCONF_USE": ("VALUE_USE", "MAXCONF_USE"),
    "VALUE_ACQ_vs_T_ONLY": ("VALUE_ACQ", "T_ONLY"),
    "VALUE_ACQ_vs_UNCERTAINTY_ACQ": ("VALUE_ACQ", "UNCERTAINTY_ACQ"),
    "VALUE_ACQ_vs_RANDOM_ACQ": ("VALUE_ACQ", "RANDOM_ACQ"),
    "P_ALWAYS_vs_T_ONLY": ("P_ALWAYS", "T_ONLY"),
    "ORACLE_USE_vs_T_ONLY": ("ORACLE_USE", "T_ONLY"),
}
INFORMATION_TIME = {
    "p_T": "history-only prediction from models fitted without the held participant; available before physiology",
    "p_P": "needs the physiology of both clips inside the <=10-s crop; USE setting only",
    "conf_T, act_T": "functions of p_T; both settings",
    "conf_P, case": "functions of p_P (and p_T); USE setting only",
    "u_pair": "both clips carry valid EDA and ECG blocks; observed after recording; USE setting only",
    "history": "(c - QUERY_FROM) / POS_UNIT, earlier rated clips in the session; available in both, used by ACQUIRE only",
    "y = 1[dr > 0]": "outcome; never a policy input; target of inner value models and of outer realised loss only",
}


# ------------------------------------------------------------------------------------------------ decisions
def decision(p: np.ndarray, cost: float = COST) -> np.ndarray:
    """+1 (a above b), -1 (b above a) or 0 (abstain). Acts iff max(p, 1-p) >= 1 - cost (p = 0.5 never acts)."""
    p = np.asarray(p, float)
    act = np.maximum(p, 1 - p) >= 1 - cost
    return np.where(act, np.where(p > .5, 1, -1), 0)


def loss(p: np.ndarray, y: np.ndarray, cost: float = COST) -> np.ndarray:
    """The E27C decision loss, exactly (`E27C._decision_loss`)."""
    return E27._decision_loss(np.asarray(p, float), np.asarray(y, float), cost)[0]


def cases(pT: np.ndarray, pP: np.ndarray) -> np.ndarray:
    """0 = decisions equal (gain is exactly 0), 1 = FLIP, 2 = T acts / P abstains, 3 = T abstains / P acts."""
    dT, dP = decision(pT), decision(pP)
    out = np.zeros(len(dT), int)
    out[(dT != 0) & (dP != 0) & (dT != dP)] = 1
    out[(dT != 0) & (dP == 0)] = 2
    out[(dT == 0) & (dP != 0)] = 3
    return out


def use_design(pT: np.ndarray, pP: np.ndarray, u_pair: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Case-specific USE features: for each of the 3 differing cases, [1, |p_T-.5|, |p_P-.5|, u_pair]."""
    cs = cases(pT, pP)
    base = np.column_stack([np.ones(len(pT)), np.abs(pT - .5), np.abs(pP - .5), np.asarray(u_pair, float)])
    X = np.zeros((len(pT), len(CASES) * base.shape[1]))
    for j in range(len(CASES)):
        m = cs == j + 1
        X[m, j * base.shape[1]:(j + 1) * base.shape[1]] = base[m]
    return X, cs


def acq_design(pT: np.ndarray, c: np.ndarray) -> np.ndarray:
    a = (decision(pT) != 0).astype(float)
    cf = np.abs(pT - .5)
    return np.column_stack([np.ones(len(pT)), a, cf, a * cf, (np.asarray(c, float) - O.QUERY_FROM) / O.POS_UNIT])


def fit_value(X: np.ndarray, g: np.ndarray, w: np.ndarray, ridge: float = VALUE_RIDGE) -> np.ndarray:
    """Weighted ridge regression of the realised gain on policy features (weights normalised to sum 1)."""
    w = w / w.sum()
    A = (X * w[:, None]).T @ X + ridge * np.eye(X.shape[1])
    return np.linalg.solve(A, (X * w[:, None]).T @ g)


# ------------------------------------------------------------------------------------------------ policy (outcome-free)
def fit_policy(inner: pd.DataFrame) -> dict[str, Any]:
    """Fit both value models on inner out-of-fold rows (untied pairs only). Returns coefficients and support."""
    q = inner[np.abs(inner.dr.to_numpy(float)) > O.TIE_TOL]
    y = (q.dr > 0).to_numpy(float)
    pT, pP = q.p_T.to_numpy(float), q.p_P.to_numpy(float)
    g = loss(pT, y) - loss(pP, y)
    Xu, cs = use_design(pT, pP, q.u_pair.to_numpy(bool))
    diff = cs > 0
    pid = q.pid.to_numpy()
    n_diff, n_pid = int(diff.sum()), int(len(np.unique(pid[diff]))) if diff.any() else 0
    out: dict[str, Any] = {"inner_rows": int(len(q)), "inner_diff_rows": n_diff, "inner_diff_participants": n_pid,
                           "support_ok": bool(n_diff >= MIN_INNER_DIFF_ROWS and n_pid >= MIN_INNER_PARTICIPANTS)}
    if not out["support_ok"]:
        return out
    out["beta_use"] = fit_value(Xu[diff], g[diff], O.participant_weights(pid[diff]))
    out["beta_acq"] = fit_value(acq_design(pT, q.c.to_numpy(float)), g, O.participant_weights(pid))
    return out


def apply_policy(pol: dict[str, Any], held: pd.DataFrame) -> dict[str, np.ndarray]:
    """Choices for the held fold from predictions, quality and position only. `held` outcomes are never read."""
    pT, pP = held.p_T.to_numpy(float), held.p_P.to_numpy(float)
    Xu, cs = use_design(pT, pP, held.u_pair.to_numpy(bool))
    diff = cs > 0
    use_v = diff & (Xu @ pol["beta_use"] > THRESHOLD)
    rho = float(use_v.sum() / diff.sum()) if diff.any() else 0.0
    # uncertainty-ranked use at the same rate among differing rows (most uncertain T first; stable order)
    use_u = np.zeros(len(pT), bool)
    k = int(round(rho * diff.sum()))
    if k > 0:
        ix = np.flatnonzero(diff)
        use_u[ix[np.argsort(np.abs(pT[ix] - .5), kind="stable")[:k]]] = True
    use_m = diff & (np.abs(pP - .5) > np.abs(pT - .5))
    acq_v = acq_design(pT, held.c.to_numpy(float)) @ pol["beta_acq"] > THRESHOLD
    alpha = float(acq_v.mean()) if len(acq_v) else 0.0
    acq_u = np.zeros(len(pT), bool)
    k = int(round(alpha * len(pT)))
    if k > 0:
        acq_u[np.argsort(np.abs(pT - .5), kind="stable")[:k]] = True
    return {"VALUE_USE": use_v, "UNCERTAINTY_USE": use_u, "MAXCONF_USE": use_m, "VALUE_ACQ": acq_v,
            "UNCERTAINTY_ACQ": acq_u, "diff": diff, "rho_use": np.full(len(pT), rho),
            "alpha_acq": np.full(len(pT), alpha)}


# ------------------------------------------------------------------------------------------------ nested build
def nested(f: pd.DataFrame) -> dict[str, Any]:
    """Outer predictions (E27C.build, unchanged) plus frozen-policy choices for every held pair."""
    B = E27.build(f)
    held = B["pairs"]
    pieces, folds = [], {}
    for k in sorted(held.fold.unique()):
        hk = held[held.fold == k].reset_index(drop=True)
        try:
            inner = E27.build(f[f.fold != k].reset_index(drop=True))["pairs"]
        except O.InsufficientData:
            folds[int(k)] = {"support_ok": False, "reason": "inner_build_insufficient"}
            continue
        pol = fit_policy(inner)
        folds[int(k)] = {kk: v for kk, v in pol.items() if not kk.startswith("beta_")}
        if not pol["support_ok"]:
            continue
        folds[int(k)] |= {"beta_use": dict(zip([f"{c}:{x}" for c in CASES for x in USE_FEATURES],
                                               pol["beta_use"].tolist())),
                          "beta_acq": dict(zip(ACQ_FEATURES, pol["beta_acq"].tolist()))}
        ch = apply_policy(pol, hk.drop(columns=["dr"]).assign(dr=np.nan))   # outcome removed before choosing
        folds[int(k)] |= {"held_rows": int(len(hk)), "use_rate_among_differing": float(ch["rho_use"][0]) if len(hk) else 0.0,
                          "acquire_rate": float(ch["alpha_acq"][0]) if len(hk) else 0.0}
        for name, v in ch.items():
            hk["ch_" + name] = v
        pieces.append(hk)
    return {"pairs": pd.concat(pieces, ignore_index=True) if pieces else held.iloc[:0], "folds": folds,
            "outer_pairs": held, "donors": B["donors"]}


# ------------------------------------------------------------------------------------------------ evaluation
def policy_losses(Q: pd.DataFrame) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Per-pair decision loss, log loss and act indicator of every policy on untied held pairs."""
    y = (Q.dr > 0).to_numpy(float)
    pT, pP = Q.p_T.to_numpy(float), Q.p_P.to_numpy(float)
    lT, lP = loss(pT, y), loss(pP, y)
    diff = Q.ch_diff.to_numpy(bool)
    rho, alpha = Q.ch_rho_use.to_numpy(float), Q.ch_alpha_acq.to_numpy(float)

    def pick(m):
        return np.where(m, pP, pT)

    chosen = {"T_ONLY": pT, "P_ALWAYS": pP, "VALUE_USE": pick(Q.ch_VALUE_USE.to_numpy(bool)),
              "UNCERTAINTY_USE": pick(Q.ch_UNCERTAINTY_USE.to_numpy(bool)),
              "MAXCONF_USE": pick(Q.ch_MAXCONF_USE.to_numpy(bool)), "VALUE_ACQ": pick(Q.ch_VALUE_ACQ.to_numpy(bool)),
              "UNCERTAINTY_ACQ": pick(Q.ch_UNCERTAINTY_ACQ.to_numpy(bool)), "ORACLE_USE": pick(lP < lT)}
    L = {k: loss(v, y) for k, v in chosen.items()}
    # matched random comparators: exact expectation of a fold-wise Bernoulli(rate) choice (no random draw)
    L["RANDOM_USE"] = np.where(diff, (1 - rho) * lT + rho * lP, lT)
    L["RANDOM_ACQ"] = (1 - alpha) * lT + alpha * lP
    pc = {k: np.clip(v, 1e-12, 1 - 1e-12) for k, v in chosen.items()}
    NLL = {k: -(y * np.log(v) + (1 - y) * np.log(1 - v)) for k, v in pc.items()}
    ACT = {k: (decision(v) != 0).astype(float) for k, v in chosen.items()}
    return L, NLL, ACT


def _population(P: pd.DataFrame, n_boot: int, seed: int) -> dict[str, Any]:
    dz = O.Design(P)
    Q = dz.P
    w = dz.w0
    y = (Q.dr > 0).to_numpy(float)
    L, NLL, ACT = policy_losses(Q)
    diff = Q.ch_diff.to_numpy(bool)
    diffs = {k: L[b] - L[a] for k, (a, b) in CONTRASTS.items()}
    con = O.crossed(dz, diffs, n_boot, seed=seed)
    theme = O.crossed(E27.ThemeDesign(dz), {"VALUE_USE_vs_T_ONLY": diffs["VALUE_USE_vs_T_ONLY"]}, n_boot, seed=seed + 7)
    pid = Q.pid.to_numpy()

    def pbal(v):   # participant-balanced mean (equal weight per participant)
        s = pd.Series(v).groupby(pid).mean()
        return float(s.mean())

    pol = {}
    for k in L:
        row = {"decision_loss": float(np.sum(w * L[k])), "decision_loss_participant_balanced": pbal(L[k])}
        if k in NLL:
            sel = ACT[k] > 0
            row |= {"log_loss": float(np.sum(w * NLL[k])), "coverage": float(np.sum(w * ACT[k])),
                    "selective_risk": float(np.sum((w * (L[k] > 0.5))[sel]) / np.sum(w[sel])) if sel.any() else None,
                    "calibration_ece": float(O.calibration(_chosen(Q, k), y, w))}
        pol[k] = row
    uv = Q.ch_VALUE_USE.to_numpy(bool)
    lT, lP = L["T_ONLY"], L["P_ALWAYS"]
    changed = uv & diff
    use_acc = {"use_rate_among_differing": float(np.sum(w * changed) / np.sum(w * diff)) if diff.any() else 0.0,
               "differing_share": float(np.sum(w * diff)),
               "changes_helpful": float(np.sum(w * (changed & (lP < lT)))),
               "changes_harmful": float(np.sum(w * (changed & (lP > lT)))),
               "changes_neutral": float(np.sum(w * (changed & (lP == lT)))),
               "uncertainty_use_rate_among_differing": float(np.sum(w * (Q.ch_UNCERTAINTY_USE.to_numpy(bool) & diff))
                                                             / np.sum(w * diff)) if diff.any() else 0.0,
               "random_use_rate_among_differing_expected": float(np.sum(w * (Q.ch_rho_use.to_numpy(float) * diff))
                                                                 / np.sum(w * diff)) if diff.any() else 0.0,
               "acquire_rate": float(np.sum(w * Q.ch_VALUE_ACQ.to_numpy(bool))),
               "uncertainty_acquire_rate": float(np.sum(w * Q.ch_UNCERTAINTY_ACQ.to_numpy(bool)))}
    acq = Q.ch_VALUE_ACQ.to_numpy(bool).astype(float)
    cost_curve = [{"cost_per_acquired_query": c,
                   "VALUE_ACQ_net": float(np.sum(w * (L["VALUE_ACQ"] + c * acq))),
                   "P_ALWAYS_net": float(np.sum(w * L["P_ALWAYS"]) + c),
                   "T_ONLY_net": float(np.sum(w * L["T_ONLY"]))} for c in COST_GRID]
    return {"design": dz.summary() | {"differing_pairs": int(diff.sum())}, "policies": pol, "contrasts": con,
            "theme_sensitivity": theme, "use_accounting": use_acc, "acquisition_cost_curve_descriptive": cost_curve}


def _chosen(Q: pd.DataFrame, k: str) -> np.ndarray:
    pT, pP = Q.p_T.to_numpy(float), Q.p_P.to_numpy(float)
    if k == "T_ONLY":
        return pT
    if k == "P_ALWAYS":
        return pP
    if k == "ORACLE_USE":
        y = (Q.dr > 0).to_numpy(float)
        return np.where(loss(pP, y) < loss(pT, y), pP, pT)
    return np.where(Q["ch_" + k].to_numpy(bool), pP, pT)


def evaluate(f: pd.DataFrame, *, n_boot: int = N_BOOT) -> dict[str, Any]:
    sup = E27.support(f)   # the E27C outcome-blind gate, unchanged
    if not sup["gate_passed"]:
        return {"status": "computed", "support": sup, "insufficient_temporal_support": True}
    N = nested(f)
    folds = N["folds"]
    if not folds or not all(v.get("support_ok") for v in folds.values()):
        return {"status": "computed", "support": sup, "insufficient_temporal_support": False,
                "insufficient_inner_support": True, "folds": folds}
    P = N["pairs"]
    outer = O.Design(N["outer_pairs"]).P
    yo = (outer.dr > 0).to_numpy(float)
    wo = O.participant_weights(outer.pid.to_numpy())
    repro = {"T": float(np.sum(wo * loss(outer.p_T.to_numpy(float), yo))),
             "P": float(np.sum(wo * loss(outer.p_P.to_numpy(float), yo)))}
    full = _population(P, n_boot, SEED_BOOT)
    return {"status": "computed", "support": sup, "insufficient_temporal_support": False,
            "insufficient_inner_support": False, "folds": folds, "e27c_reproduction_decision_loss": repro,
            "populations": {"full": full}, "information_time_contract": INFORMATION_TIME,
            "frozen": {"margin": MARGIN, "n_boot": n_boot, "abstain_cost": COST, "value_ridge": VALUE_RIDGE,
                       "threshold": THRESHOLD, "min_inner_diff_rows": MIN_INNER_DIFF_ROWS,
                       "min_inner_participants": MIN_INNER_PARTICIPANTS}}


def label(c: dict[str, Any]) -> str:
    """Primary frozen label from the contrasts (reductions in decision loss; positive = VALUE_USE better)."""
    if c["ORACLE_USE_vs_T_ONLY"]["mean"] < MARGIN:   # reachability (audit M2): no policy could reach the margin
        return "value_use_not_testable_at_margin"
    v = c["VALUE_USE_vs_T_ONLY"]
    if v["ci95"][1] < MARGIN:
        return "value_use_gain_excluded"
    if v["mean"] >= MARGIN and v["ci95"][0] > 0:
        beyond = all(c[k]["ci95"][0] > 0 for k in ("VALUE_USE_vs_RANDOM_USE", "VALUE_USE_vs_UNCERTAINTY_USE"))
        return "value_use_gain_supported" if beyond else "value_use_gain_not_value_specific"
    return "value_use_inconclusive"


def safety_label(c: dict[str, Any]) -> str:
    """Secondary: is VALUE_USE non-inferior to T_ONLY within the margin (reduction CI lower bound > -MARGIN)?"""
    return "value_use_noninferior_to_T" if c["VALUE_USE_vs_T_ONLY"]["ci95"][0] > -MARGIN else "value_use_noninferiority_not_shown"


def acquire_label(c: dict[str, Any]) -> str:
    v = c["VALUE_ACQ_vs_T_ONLY"]
    if v["ci95"][1] < MARGIN:
        return "value_acquire_gain_excluded"
    if v["mean"] >= MARGIN and v["ci95"][0] > 0:
        return "value_acquire_gain_supported"
    return "value_acquire_inconclusive"


def decide(a: dict[str, Any]) -> dict[str, Any]:
    if not bool((a.get("stage0") or {}).get("stage0_passed", False)):
        s = "rejected_stage0_gate"
        return {"status": "decided", "label": s, "label_safety": s, "label_acquire": s}
    for flag in ("insufficient_temporal_support", "insufficient_inner_support"):
        if a.get(flag):
            s = flag
            return {"status": "decided", "label": s, "label_safety": s, "label_acquire": s}
    c = a["populations"]["full"]["contrasts"]
    return {"status": "decided", "label": label(c), "label_safety": safety_label(c), "label_acquire": acquire_label(c)}


def evaluate_e28c(trials, *, seed: int = 20261204, n_boot: int = N_BOOT) -> dict[str, Any]:
    return evaluate(E27.frame(trials, seed=seed), n_boot=n_boot)
