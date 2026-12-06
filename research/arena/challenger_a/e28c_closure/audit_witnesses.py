"""Executable witnesses for the referee source audit of E28C (items A-D). Constructed inputs only; no mount data.

Each witness calls the frozen E28C functions (physiotrust/e28c_evidence_use.py at 31246e0) on a minimal example and
returns the numbers that show the issue. None of them changes a frozen label: see E28C_CLOSURE.md section 5.

Run from the worktree root:  python -B research/arena/challenger_a/e28c_closure/audit_witnesses.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from physiotrust import e24c_ordinal as O          # noqa: E402
from physiotrust import e28c_evidence_use as E28   # noqa: E402

RECEIPT = Path(__file__).resolve().parent.parent / "e28c" / "mounted" / "physiotrust_e28c_study.json"


def _weighted_rate(mask: np.ndarray, diff: np.ndarray, w: np.ndarray) -> float:
    return float(np.sum(w * (mask & diff)) / np.sum(w * diff))


# ------------------------------------------------------------------------------------------------ A: budget units
def witness_a_budget() -> dict:
    """Participant 'a' has 1 differing row, participant 'b' has 9; each participant weighs 0.5.

    VALUE_USE uses P on b's most confident row only; UNCERTAINTY_USE is matched by row count (k = 1) and picks the
    least confident row, which is a's. Equal counts (1 of 10), weighted use rates 0.0556 versus 0.5.
    """
    pT = np.array([0.66] + list(np.linspace(0.70, 0.90, 9)))   # all T act (>= 0.65)
    pP = np.full(10, 0.5)                                       # P abstains: case 2 (T acts / P abstains) everywhere
    held = pd.DataFrame({"p_T": pT, "p_P": pP, "u_pair": True, "c": 12.0, "pid": ["a"] + ["b"] * 9})
    beta = np.zeros(12)
    beta[4:8] = [-0.395, 1.0, 0.0, 0.0]          # case 2 gain model: -0.395 + conf_T > 0  <=>  conf_T > 0.395 (p_T > 0.895)
    pol = {"beta_use": beta, "beta_acq": np.array([-1.0, 0, 0, 0, 0])}
    ch = E28.apply_policy(pol, held)
    w = O.participant_weights(held.pid.to_numpy())
    diff = ch["diff"]
    out = {"rows": 10, "participant_weights": {"a": float(w[0]), "b_per_row": float(w[1])},
           "value_use_rows": int((ch["VALUE_USE"] & diff).sum()),
           "uncertainty_use_rows": int((ch["UNCERTAINTY_USE"] & diff).sum()),
           "count_rate_value": float((ch["VALUE_USE"] & diff).sum() / diff.sum()),
           "count_rate_uncertainty": float((ch["UNCERTAINTY_USE"] & diff).sum() / diff.sum()),
           "weighted_rate_value": _weighted_rate(ch["VALUE_USE"], diff, w),
           "weighted_rate_uncertainty": _weighted_rate(ch["UNCERTAINTY_USE"], diff, w)}
    return out


def receipt_budget_gap(receipt: dict) -> dict:
    acc = receipt["E28C"]["analysis"]["populations"]["full"]["use_accounting"]
    ds = acc["differing_share"]
    gap_use = acc["uncertainty_use_rate_among_differing"] - acc["use_rate_among_differing"]
    gap_acq = acc["uncertainty_acquire_rate"] - acc["acquire_rate"]
    # |G| <= 0.65 for every non-FLIP differing pair (FLIP mass is 0 on the mount, REGRET_DECOMPOSITION.json), so the
    # extra switched mass can move UNCERTAINTY_USE's loss by at most 0.65 * gap * differing share.
    return {"use_rate_value": acc["use_rate_among_differing"],
            "use_rate_uncertainty": acc["uncertainty_use_rate_among_differing"],
            "use_rate_random_expected": acc["random_use_rate_among_differing_expected"],
            "use_gap_points": 100 * gap_use, "use_gap_relative": gap_use / acc["use_rate_among_differing"],
            "acquire_rate_value": acc["acquire_rate"], "acquire_rate_uncertainty": acc["uncertainty_acquire_rate"],
            "acquire_gap_points": 100 * gap_acq,
            "max_loss_shift_uncertainty_use_from_gap": 0.65 * abs(gap_use) * ds,
            "max_loss_shift_uncertainty_acq_from_gap": 0.65 * abs(gap_acq)}


# ------------------------------------------------------------------------------------------------ B: subset weights
def witness_b_subset_weights() -> dict:
    """Same case-2 feature cell for two participants with 100 untied rows each.

    x has 1 differing row (G = +0.65); y has 50 differing rows (G = -0.35). `fit_policy` re-weights participants on
    the differing subset (x's single row = half the mass), predicts +0.15 and uses P. The operational objective is
    the population loss with weights over all untied rows, under which the same choice changes the cell's population loss by -0.08425 (harm).
    """
    n_x, n_y = 1, 50
    pid_diff = np.array(["x"] * n_x + ["y"] * n_y)
    g = np.array([0.65] * n_x + [-0.35] * n_y)
    pT, pP = np.full(len(g), 0.70), np.full(len(g), 0.50)
    X, _ = E28.use_design(pT, pP, np.ones(len(g), bool))
    beta_subset = E28.fit_value(X, g, O.participant_weights(pid_diff))
    pid_all = np.array(["x"] * 100 + ["y"] * 100)
    w_all = O.participant_weights(pid_all)                    # operational weights over all untied rows
    w_diff_op = np.concatenate([w_all[:n_x], w_all[100:100 + n_y]])
    beta_oper = E28.fit_value(X, g, w_diff_op)
    pred_subset, pred_oper = float(X[0] @ beta_subset), float(X[0] @ beta_oper)
    return {"pred_gain_subset_weights": pred_subset, "pred_gain_operational_weights": pred_oper,
            "subset_policy_uses_P": pred_subset > E28.THRESHOLD, "operational_policy_uses_P": pred_oper > E28.THRESHOLD,
            "population_value_of_using_P_in_cell": float(np.sum(w_diff_op * g))}


# ------------------------------------------------------------------------------------------------ C: acquisition units
def witness_c_units(receipt: dict) -> dict:
    """Pairs share clips: one acquired clip serves many pairs, and one pair needs two clips."""
    a = receipt["E28C"]["analysis"]
    pairs = a["populations"]["full"]["design"]["untied_pairs"]
    rows = a["support"]["rows"]
    acq = a["populations"]["full"]["use_accounting"]["acquire_rate"]
    per_row = 2 * pairs / rows                    # lower bound on pair-ends per *query* row (query rows <= rows)
    # illustration only: if acquired pairs were independent, share of clips touched by >=1 acquired pair
    touched = 1 - (1 - acq) ** per_row
    return {"untied_pairs": pairs, "rows_all_positions": rows,
            "pair_ends_per_row_lower_bound": per_row, "pair_acquire_rate": acq,
            "clip_touch_share_if_independent": touched,
            "note": "the receipt does not report which clips the acquired pairs touch; the physical saving is unknown"}


# ------------------------------------------------------------------------------------------------ D: key parity
def prediction_key_digest(keys: list[str], pT: np.ndarray, pP: np.ndarray) -> str:
    """Order-free digest of (pair key, p_T, p_P) with 17 significant digits; proposed for future receipts."""
    rows = sorted(f"{k}|{float(a):.17g}|{float(b):.17g}" for k, a, b in zip(keys, pT, pP))
    return hashlib.sha256("\n".join(rows).encode("utf-8")).hexdigest()


def witness_d_key_parity() -> dict:
    """Two prediction sets with identical aggregate decision loss but different per-key predictions."""
    keys = [f"s1:{i}" for i in range(4)]
    y = np.array([1.0, 0.0, 1.0, 0.0])
    p1 = np.array([0.80, 0.20, 0.55, 0.45])        # pairs 0,1 correct acts; 2,3 abstain
    p2 = np.array([0.55, 0.45, 0.80, 0.20])        # swapped: same multiset of losses, different keys
    w = np.full(4, 0.25)
    agg1, agg2 = float(np.sum(w * E28.loss(p1, y))), float(np.sum(w * E28.loss(p2, y)))
    return {"aggregate_loss_1": agg1, "aggregate_loss_2": agg2, "aggregates_equal": agg1 == agg2,
            "digest_1": prediction_key_digest(keys, p1, p1), "digest_2": prediction_key_digest(keys, p2, p2)}


def receipt_has_key_digest(receipt: dict) -> bool:
    txt = json.dumps(receipt["E28C"]).lower()
    return any(t in txt for t in ("key_digest", "prediction_digest", "query_key_sha", "prediction_key"))


def run(receipt_path: Path = RECEIPT) -> dict:
    rec = json.loads(receipt_path.read_text(encoding="utf-8"))
    return {"schema": "physiotrust.e28c_audit_witnesses/1",
            "A_budget_witness": witness_a_budget(), "A_receipt_gap": receipt_budget_gap(rec),
            "B_subset_weight_witness": witness_b_subset_weights(),
            "C_acquisition_units": witness_c_units(rec),
            "D_key_parity_witness": witness_d_key_parity(),
            "D_receipt_has_prediction_key_digest": receipt_has_key_digest(rec)}


if __name__ == "__main__":
    res = run()
    out = Path(__file__).resolve().parent / "AUDIT_WITNESSES.json"
    out.write_bytes((json.dumps(res, indent=2) + "\n").encode("utf-8"))
    print(json.dumps(res, indent=1))
