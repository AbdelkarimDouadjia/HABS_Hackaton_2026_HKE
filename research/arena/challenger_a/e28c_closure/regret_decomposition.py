"""E28C oracle-regret decomposition from the organizer receipt aggregates only (no per-query data).

Definitions (participant-balanced weights w, sum 1, over the 200,423 untied held pairs):
    G_i = L(T_i, Y_i) - L(P_i, Y_i)              realised gain of using P instead of T
    V_policy = E[A G],  V_oracle = E[G+]
    V_oracle - V_policy = E[(1-A) G+] + E[A G-]   (missed beneficial + harmful accepted), G- = max(-G, 0)

Under the E27C abstention loss (cost c = 0.35) the differing pairs fall into three cases with two possible gains each:
    case 2  T acts / P abstains : G = +0.65 if T wrong (mass A), -0.35 if T right (mass B)
    case 3  T abstains / P acts : G = +0.35 if P right (mass C), -0.65 if P wrong (mass D)
    case 1  FLIP                : G = +1 if P right (mass F+), -1 if T right (mass F-)
Coverage and selective risk give two linear equations per policy (decision loss = errors + c * (1 - coverage)).
From T_ONLY, P_ALWAYS and ORACLE_USE the masses are identified, and the residual of the differing-share identity
equals F+ + F- exactly (proof in E28C_CLOSURE.md section 3). The VALUE_USE split is identified up to one parameter.

Nothing here reconstructs individual observations: every quantity is a weighted population mass.
Run:  python -B regret_decomposition.py [receipt.json] [out.json]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RECEIPT = HERE.parent / "e28c" / "mounted" / "physiotrust_e28c_study.json"
COST = 0.35
MARGIN = 0.005


def _errors(pol: dict) -> float:
    """Weighted error mass = coverage * selective_risk (acted and wrong)."""
    return pol["coverage"] * pol["selective_risk"]


def case_masses(pols: dict, differing_share: float) -> dict:
    """Population case masses from T_ONLY, P_ALWAYS and ORACLE_USE aggregates (FLIP mass = identity residual)."""
    T, P, O = pols["T_ONLY"], pols["P_ALWAYS"], pols["ORACLE_USE"]
    d_cov_P, d_err_P = P["coverage"] - T["coverage"], _errors(P) - _errors(T)
    d_cov_O, d_err_O = O["coverage"] - T["coverage"], _errors(O) - _errors(T)
    A = -d_err_O                      # = A + F+ if FLIP existed
    C = d_cov_O + A                   # = C + F+
    D = d_err_P + A                   # = D + F-
    B = C + D - A - d_cov_P           # = B + F-
    flip_mass = (A + B + C + D) - differing_share   # = F+ + F-  (identity residual)
    return {"A_case2_T_wrong_gain_+0.65": A, "B_case2_T_right_gain_-0.35": B,
            "C_case3_P_right_gain_+0.35": C, "D_case3_P_wrong_gain_-0.65": D,
            "flip_mass_identity_residual": flip_mass,
            "helpful_mass_total": A + C, "harmful_mass_total": B + D,
            "oracle_value_from_masses": 0.65 * A + 0.35 * C,
            "case2_mass": A + B, "case3_mass": C + D}


def policy_split(pols: dict, acc: dict, M: dict) -> dict:
    """VALUE_USE helpful/harmful split. Unknowns a,b,c,d (case masses under A=1); one free parameter t = a."""
    T, V = pols["T_ONLY"], pols["VALUE_USE"]
    h, m = acc["changes_helpful"], acc["changes_harmful"]
    d_cov, d_err = V["coverage"] - T["coverage"], _errors(V) - _errors(T)
    K = (h + m - d_cov) / 2           # a + b  (VALUE_USE mass in case 2)
    consistency_d_minus_a = (m - K) - d_err   # identity; must be ~0 if FLIP mass is 0
    lo = max(0.0, K - m, h - M["C_case3_P_right_gain_+0.35"], K - M["B_case2_T_right_gain_-0.35"])
    hi = min(h, K, M["A_case2_T_wrong_gain_+0.65"], M["D_case3_P_wrong_gain_-0.65"] - m + K)
    v_pol = -(V["decision_loss"] - T["decision_loss"])

    def at(t):
        a, c, b, d = t, h - t, K - t, m - K + t
        pos = 0.65 * a + 0.35 * c
        neg = 0.35 * b + 0.65 * d
        return {"a": a, "b": b, "c": c, "d": d, "E_AGplus": pos, "E_AGminus": neg, "E_AG": pos - neg}

    return {"helpful_mass": h, "harmful_mass": m, "case2_mass_used": K, "case3_mass_used": h + m - K,
            "identity_check_d_minus_a": consistency_d_minus_a, "free_parameter_range": [lo, hi],
            "V_policy_receipt": v_pol, "at_lo": at(lo), "at_hi": at(hi)}


def decompose(receipt: dict) -> dict:
    full = receipt["E28C"]["analysis"]["populations"]["full"]
    pols, acc, con = full["policies"], full["use_accounting"], full["contrasts"]
    M = case_masses(pols, acc["differing_share"])
    S = policy_split(pols, acc, M)
    v_or = pols["T_ONLY"]["decision_loss"] - pols["ORACLE_USE"]["decision_loss"]
    v_pol = pols["T_ONLY"]["decision_loss"] - pols["VALUE_USE"]["decision_loss"]
    regret = v_or - v_pol
    target_regret = v_or - MARGIN
    lo, hi = S["at_lo"], S["at_hi"]
    missed = sorted([v_or - lo["E_AGplus"], v_or - hi["E_AGplus"]])
    harmful = sorted([lo["E_AGminus"], hi["E_AGminus"]])
    case2_mean_gain = (0.65 * M["A_case2_T_wrong_gain_+0.65"] - 0.35 * M["B_case2_T_right_gain_-0.35"]) / M["case2_mass"]
    case3_mean_gain = (0.35 * M["C_case3_P_right_gain_+0.35"] - 0.65 * M["D_case3_P_wrong_gain_-0.65"]) / M["case3_mass"]
    return {
        "schema": "physiotrust.e28c_regret_decomposition/1",
        "source": "organizer receipt aggregates only; participant-balanced weights; no per-query reconstruction",
        "receipt_protocol_lf_sha256": receipt["protocol_lf_sha256"],
        "receipt_contract": {"V_oracle": con["ORACLE_USE_vs_T_ONLY"]["mean"],
                             "V_policy": con["VALUE_USE_vs_T_ONLY"]["mean"]},
        "V_oracle": v_or, "V_policy": v_pol, "regret": regret,
        "margin": MARGIN, "regret_compatible_with_margin": target_regret,
        "required_share_of_oracle": MARGIN / v_or,
        "required_regret_reduction": (regret - target_regret) / regret,
        "population_case_masses": M,
        "case_conditional_mean_gain": {"case2_T_acts_P_abstains": case2_mean_gain,
                                       "case3_T_abstains_P_acts": case3_mean_gain,
                                       "case2_T_accuracy": M["B_case2_T_right_gain_-0.35"] / M["case2_mass"],
                                       "case3_P_accuracy": M["C_case3_P_right_gain_+0.35"] / M["case3_mass"],
                                       "break_even_accuracy": 1 - COST},
        "base_rate_helpful_among_differing": M["helpful_mass_total"] / acc["differing_share"],
        "value_use_precision_helpful_among_used": acc["changes_helpful"] / (acc["changes_helpful"] + acc["changes_harmful"]),
        "value_use_split": S,
        "regret_terms_bounds": {"missed_beneficial_E[(1-A)G+]": missed, "harmful_accepted_E[A G-]": harmful,
                                "missed_share_of_regret": [missed[0] / regret, missed[1] / regret],
                                "harmful_share_of_regret": [harmful[0] / regret, harmful[1] / regret]},
    }


def main(argv: list[str]) -> int:
    src = Path(argv[1]) if len(argv) > 1 else RECEIPT
    out = Path(argv[2]) if len(argv) > 2 else HERE / "REGRET_DECOMPOSITION.json"
    res = decompose(json.loads(src.read_text(encoding="utf-8")))
    out.write_bytes((json.dumps(res, indent=2) + "\n").encode("utf-8"))
    print(json.dumps({k: res[k] for k in ("V_oracle", "V_policy", "regret", "regret_compatible_with_margin",
                                          "required_share_of_oracle", "required_regret_reduction")}, indent=1))
    print(json.dumps(res["population_case_masses"], indent=1))
    print(json.dumps(res["case_conditional_mean_gain"], indent=1))
    print(json.dumps(res["regret_terms_bounds"], indent=1))
    print("base rate helpful", res["base_rate_helpful_among_differing"], "value precision",
          res["value_use_precision_helpful_among_used"])
    print("identity check", res["value_use_split"]["identity_check_d_minus_a"], "t range",
          res["value_use_split"]["free_parameter_range"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
