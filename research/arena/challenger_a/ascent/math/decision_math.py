"""OMEGA Decisive Ascent, Workstream B: exact decision mathematics for paired-ordering predictors.

Pure functions only; no data access. Verified by test_decision_math.py.

1. Witness that the frozen E25C RC arm can reverse an R0 decision.
   RC multiplies only the stimulus term by alpha_i, not the complete reference logit.
2. A strictly direction-preserving confidence arm, eta_conf = exp(a_i) * eta_ref.
3. An exact accounting of accuracy and log-loss differences between two predictors with matched keys and weights.
   It includes outcome ties and prediction ties, using the scoring convention of e25c_rank.scores
   (outcome tie -> 0.5, p == 0.5 -> 0.5).
"""
from __future__ import annotations

import math

import numpy as np

# Fold-0 coefficients committed in e25c/E25C_PART_L_RESULTS.json (analysis.folds["0"].coefs).
R0_COEF = {"z_pop": 2.0595286586318577, "z_pos": -0.006546225977677819}
RC_COEF = {"z_cons": 1.578203510614398, "z_pos": -0.005029874934429544}
TIE_EPS = 1e-12


def eta_r0(z_pop: float, z_pos: float, c: dict = R0_COEF) -> float:
    return c["z_pop"] * z_pop + c["z_pos"] * z_pos


def eta_rc(z_pop: float, z_pos: float, alpha: float, c: dict = RC_COEF) -> float:
    """Frozen E25C RC: z_cons = alpha * z_pop. The position term is NOT scaled by alpha."""
    return c["z_cons"] * alpha * z_pop + c["z_pos"] * z_pos


def reversal_interval(z_pos: float, alpha: float, r0: dict = R0_COEF, rc: dict = RC_COEF) -> tuple[float, float]:
    """For a fixed z_pos, return the open z_pop interval in which sign(eta_R0) != sign(eta_RC).

    The interval lies between the two zero-crossings z_pop = -b_pos z_pos / b_stim for each model.
    """
    a = -r0["z_pos"] * z_pos / r0["z_pop"]
    b = -rc["z_pos"] * z_pos / (rc["z_cons"] * alpha)
    return (min(a, b), max(a, b))


def eta_conf(eta_ref: np.ndarray | float, a: np.ndarray | float) -> np.ndarray:
    """Strictly direction-preserving confidence arm. It multiplies the COMPLETE frozen reference logit by exp(a) > 0.

    sign(eta_conf) == sign(eta_ref) for every finite a, and eta_ref == 0 maps exactly to 0 (prediction ties preserved).
    """
    return np.exp(np.asarray(a, float)) * np.asarray(eta_ref, float)


def sigmoid(x):
    x = np.asarray(x, float)
    return np.where(x >= 0, 1 / (1 + np.exp(-x)), np.exp(x) / (1 + np.exp(x)))


def hit(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    """e25c_rank.scores convention: an outcome tie scores 0.5; a prediction tie (p == 0.5) scores 0.5."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    return np.where(y == 0.5, 0.5, np.where(np.abs(p - 0.5) < TIE_EPS, 0.5, ((p > 0.5) == (y > 0.5)).astype(float)))


def logloss(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, float), 1e-12, 1 - 1e-12)
    y = np.asarray(y, float)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def _state(p: np.ndarray) -> np.ndarray:
    """Decision state: 1 = choose a, 0 = choose b, 0.5 = prediction tie."""
    p = np.asarray(p, float)
    return np.where(np.abs(p - 0.5) < TIE_EPS, 0.5, (p > 0.5).astype(float))


def decompose(p_new: np.ndarray, p_old: np.ndarray, y: np.ndarray, w: np.ndarray) -> dict:
    """Exact accounting of Δacc = acc(new) - acc(old) and Δll = ll(old) - ll(new) (reduction).

    Outcome y ∈ {0, 0.5, 1}; weights w sum to 1 (participant-equal in E25C).
    Returns weighted shares of every transition type, the identity residuals (both 0 up to rounding),
    and the log-loss split.
    """
    w = np.asarray(w, float)
    y = np.asarray(y, float)
    sn, so = _state(p_new), _state(p_old)
    ut = y != 0.5
    yb = (y > 0.5).astype(float)
    strict_n, strict_o = sn != 0.5, so != 0.5
    flip = strict_n & strict_o & (sn != so)
    out = {
        "reversal_share": float(np.sum(w * flip)),
        "correct_reversal": float(np.sum(w * (flip & ut & (sn == yb)))),
        "incorrect_reversal": float(np.sum(w * (flip & ut & (sn != yb)))),
        "reversal_on_outcome_ties": float(np.sum(w * (flip & ~ut))),
        # transitions into and out of prediction ties (on untied outcomes)
        "tie_to_correct": float(np.sum(w * (~strict_o & strict_n & ut & (sn == yb)))),
        "tie_to_wrong": float(np.sum(w * (~strict_o & strict_n & ut & (sn != yb)))),
        "correct_to_tie": float(np.sum(w * (strict_o & ~strict_n & ut & (so == yb)))),
        "wrong_to_tie": float(np.sum(w * (strict_o & ~strict_n & ut & (so != yb)))),
    }
    d_acc = float(np.sum(w * (hit(p_new, y) - hit(p_old, y))))
    identity = (out["correct_reversal"] - out["incorrect_reversal"]
                + 0.5 * (out["tie_to_correct"] - out["tie_to_wrong"] + out["wrong_to_tie"] - out["correct_to_tie"]))
    g = logloss(p_old, y) - logloss(p_new, y)
    changed = sn != so
    out.update({
        "delta_accuracy": d_acc, "identity_residual": d_acc - identity,
        "ll_reduction": float(np.sum(w * g)),
        "ll_reduction_changed_decision": float(np.sum(w * g * changed)),
        "ll_reduction_unchanged_decision": float(np.sum(w * g * ~changed)),
    })
    return out


def decision_loss(p: np.ndarray, y: np.ndarray, cost: float = 0.35) -> tuple[np.ndarray, np.ndarray]:
    """e25c_rank.decision_loss convention: act iff max(p, 1-p) >= 1 - cost; wrong 1, right 0, tied outcome 0.5."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    act = np.maximum(p, 1 - p) >= 1 - cost
    choose_a = p >= 0.5
    lc = np.where(y == 0.5, 0.5, np.where(choose_a == (y > 0.5), 0.0, 1.0))
    return np.where(act, lc, cost), act


def abstention_transitions(p_new, p_old, y, w, cost: float = 0.35) -> dict:
    """Decision-utility change split into act/abstain transitions and choice reversals among acted pairs."""
    w = np.asarray(w, float)
    ln, an = decision_loss(p_new, y, cost)
    lo, ao = decision_loss(p_old, y, cost)
    d = lo - ln  # loss reduction
    both = an & ao
    rev = both & ((np.asarray(p_new) >= .5) != (np.asarray(p_old) >= .5))
    parts = {"both_act_same_choice": both & ~rev, "both_act_reversed": rev,
             "abstain_to_act": an & ~ao, "act_to_abstain": ~an & ao, "both_abstain": ~an & ~ao}
    res: dict = {k: {"share": float(np.sum(w * m)), "loss_reduction": float(np.sum(w * d * m))} for k, m in parts.items()}
    res["total_loss_reduction"] = float(np.sum(w * d))
    return res


def e25c_aggregate_check(changes: dict, contrast_acc_mean: float, contrast_ll_mean: float) -> dict:
    """Check the decomposition identity on the committed E25C aggregates (no individual data)."""
    c, i = changes["correct_changes_share"], changes["incorrect_changes_share"]
    lc, lu = changes["ll_gain_from_changed_pairs"], changes["ll_gain_from_unchanged_pairs"]
    return {
        "correct_minus_incorrect": c - i,
        "reported_delta_accuracy": contrast_acc_mean,
        "accuracy_identity_residual": (c - i) - contrast_acc_mean,
        "ll_changed_plus_unchanged": lc + lu,
        "reported_ll_reduction": contrast_ll_mean,
        "ll_identity_residual": (lc + lu) - contrast_ll_mean,
        "share_ll_gain_on_unchanged_pairs": lu / (lc + lu),
        "unchanged_pair_share": 1 - changes["share_pairs_ordering_changed"],
        "net_correct_per_reversal": (c - i) / changes["share_pairs_ordering_changed"],
    }


def witness() -> dict:
    z_pop, z_pos, alpha = -0.01, -3.0, 0.79
    r0, rc = eta_r0(z_pop, z_pos), eta_rc(z_pop, z_pos, alpha)
    lo, hi = reversal_interval(z_pos, alpha)
    lo1, hi1 = reversal_interval(z_pos, 1.0)
    return {
        "inputs": {"z_pop": z_pop, "z_pos": z_pos, "alpha": alpha, "coef_source": "E25C fold 0"},
        "eta_R0": r0, "eta_RC": rc, "p_R0": float(sigmoid(r0)), "p_RC": float(sigmoid(rc)),
        "opposite_signs": bool(math.copysign(1, r0) != math.copysign(1, rc) and r0 != 0 and rc != 0),
        "reversal_interval_z_pop_at_this_z_pos": [lo, hi],
        "reversal_interval_z_pop_at_alpha_1": [lo1, hi1],
        "conf_arm_on_same_input": {"eta_conf": float(eta_conf(r0, math.log(alpha))),
                                   "same_sign_as_R0": bool(np.sign(eta_conf(r0, math.log(alpha))) == np.sign(r0))},
    }


if __name__ == "__main__":
    import json
    import sys
    from pathlib import Path

    res = Path(__file__).resolve().parents[2] / "e25c" / "E25C_PART_L_RESULTS.json"
    a = json.loads(res.read_text(encoding="utf-8"))["analysis"]
    fold0 = a["folds"]["0"]["coefs"]
    assert fold0["R0"] == R0_COEF and {k: fold0["RC"][k] for k in RC_COEF} == RC_COEF, "coefficients drifted"
    out = {"schema": "physiotrust.ascent.decision_math/1", "witness": witness(),
           "e25c_aggregate_check": e25c_aggregate_check(a["decision_changes"], a["contrasts"]["RT_vs_RC:acc"]["mean"],
                                                        a["contrasts"]["RT_vs_RC:ll_reduction"]["mean"]),
           "e25c_rc_vs_r0_aggregates": {k: a["contrasts"][k] for k in ("RC_vs_R0:acc", "RC_vs_R0:ll_reduction")},
           "e25c_decision_loss_and_coverage": {k: a["arms"][k] for k in ("R0", "RC", "RT")}}
    txt = json.dumps(out, indent=1, default=float)
    (Path(__file__).resolve().parent / "DECISION_MATH_RESULTS.json").write_text(txt, encoding="utf-8")
    sys.stdout.write(txt[:3000] + "\n")
