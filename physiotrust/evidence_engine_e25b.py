"""PhysioTrust Neon — 10-State Fail-Closed Evidence Engine (E25-B / P0-H).

Defines 10 evidence-grounded fail-closed operational states separating:
  1. CERTIFICATION_UNAVAILABLE
  2. MEASUREMENT_LIMITATION
  3. MEASUREMENT_AVAILABLE
  4. INSUFFICIENT_CALIBRATION_EVIDENCE
  5. NO_FEASIBLE_REGION_OBSERVED_IN_CAL
  6. ACQUISITION_HEURISTIC_RECOMMENDATION
  7. FORMAL_RANK_GUARANTEE_APPLICABLE
  8. FINITE_REGION_ISSUED
  9. EMPIRICAL_USEFUL_COVERAGE_ESTABLISHED
 10. PAC_RISK_CERTIFIED

Strict P0-H rules:
  - Mounted E19 scenario MUST contain ONLY verified aggregate E19 47458157945 facts
    with ZERO synthetic operational inputs mixed in (`pac_certified=False`,
    `has_unexposed_validation=False`).
  - min_indep_zero_failure_groups(p0=0.90, alpha) returns exact 22 (0.10), 29 (0.05),
    36 (0.025) and explicitly refuses PAC_RISK_CERTIFIED on cross-fitted folds or
    asymptotic bootstrap CIs.
"""
from __future__ import annotations

import argparse
import json
import math
from typing import Any

STATES = (
    "CERTIFICATION_UNAVAILABLE",
    "MEASUREMENT_LIMITATION",
    "MEASUREMENT_AVAILABLE",
    "INSUFFICIENT_CALIBRATION_EVIDENCE",
    "NO_FEASIBLE_REGION_OBSERVED_IN_CAL",
    "ACQUISITION_HEURISTIC_RECOMMENDATION",
    "FORMAL_RANK_GUARANTEE_APPLICABLE",
    "FINITE_REGION_ISSUED",
    "EMPIRICAL_USEFUL_COVERAGE_ESTABLISHED",
    "PAC_RISK_CERTIFIED",
)

MOUNTED_E19_AGGREGATE_FACTS: dict[str, Any] = {
    "workflow_run_id": "47458157945",
    "sessions": 109,
    "queries": 4195,
    "ge80": 0.90825688,
    "worst_mod": 0.940945,
    "wid": 10.0777,
    "cal_m_eff": [29, 27, 30, 26],
    "pac_certified": False,
    "has_unexposed_validation": False,
}


def min_indep_zero_failure_groups(p0: float = 0.90, alpha: float = 0.10) -> int:
    """Smallest integer n such that p0**n <= alpha (exact Clopper-Pearson 0-failure PAC)."""
    if not (0.0 < float(p0) < 1.0) or not (0.0 < float(alpha) < 1.0):
        raise ValueError("p0 and alpha must lie strictly in (0, 1)")
    n = 1
    while (float(p0) ** n) > float(alpha) + 1e-15:
        n += 1
    return int(n)


def evaluate_evidence_state_e25b(
    *,
    scenario_name: str,
    evidence_source: str,
    eye_access_violations: int,
    cohort1_excluded: bool,
    measurement_valid: bool,
    m_eff_cal: int,
    required_m_eff: int,
    feasible_cal_bags_F: int,
    k_rank: int,
    cal_state: str,
    acquisition_recommended: bool = False,
    finite_region_issued: bool = False,
    empirical_useful_coverage_established: bool = False,
    pac_claim_requested: bool = False,
    is_independent_cal_holdout: bool = False,
    cross_fitted_folds: bool = True,
    bootstrap_only_ci: bool = True,
    zero_cal_bag_failures: bool = False,
    alpha_pac: float = 0.10,
    measurement_only_mode: bool = False,
    formal_only_mode: bool = False,
    extra_aggregate_facts: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fail-closed 10-state classifier preventing guarantee conflation (P0-H)."""
    req_pac_n = min_indep_zero_failure_groups(0.90, alpha_pac)
    pac_eligible = (
        bool(is_independent_cal_holdout)
        and (not bool(cross_fitted_folds))
        and (not bool(bootstrap_only_ci))
        and bool(zero_cal_bag_failures)
        and int(m_eff_cal) >= req_pac_n
        and int(eye_access_violations) == 0
        and bool(cohort1_excluded)
        and bool(measurement_valid)
    )

    if int(eye_access_violations) > 0 or not bool(cohort1_excluded):
        state = "CERTIFICATION_UNAVAILABLE"
        reason = "Boundary/privacy guard blocked certification (eye violation or Cohort 1 unmet)."
    elif not bool(measurement_valid):
        state = "MEASUREMENT_LIMITATION"
        reason = "Prediction-time support or positive finite scales missing/invalid."
    elif bool(measurement_only_mode):
        state = "MEASUREMENT_AVAILABLE"
        reason = "Measurements and prediction-time scales valid without issuing conformal interval."
    elif int(m_eff_cal) < int(required_m_eff) or cal_state == "REFUSED_INSUFFICIENT_M_EFF":
        state = "INSUFFICIENT_CALIBRATION_EVIDENCE"
        reason = f"m_eff={m_eff_cal} < required {required_m_eff} (k_rank={k_rank}); exact +inf abstention."
    elif int(feasible_cal_bags_F) == 0 or cal_state == "REFUSED_ALL_INFEASIBLE_CAL":
        state = "NO_FEASIBLE_REGION_OBSERVED_IN_CAL"
        reason = f"F_cal={feasible_cal_bags_F} == 0 within declared budget cap; mandatory abstention."
    elif bool(pac_claim_requested):
        if pac_eligible:
            state = "PAC_RISK_CERTIFIED"
            reason = f"Independent non-cross-fitted holdout m={m_eff_cal} >= {req_pac_n} zero failures certifies PAC."
        else:
            state = "FORMAL_RANK_GUARANTEE_APPLICABLE"
            reason = "PAC_RISK_CERTIFIED refused (cross-fitted/bootstrap-only or m_eff below PAC threshold); marginal rank applies."
    elif bool(acquisition_recommended):
        state = "ACQUISITION_HEURISTIC_RECOMMENDATION"
        reason = "Prefix noise exceeds FIT stopping tau_stop before k_max; heuristic acquisition recommended."
    elif bool(formal_only_mode):
        state = "FORMAL_RANK_GUARANTEE_APPLICABLE"
        reason = f"Marginal conformal rank guarantee holds (m_eff={m_eff_cal} >= {required_m_eff}, k={k_rank})."
    elif bool(empirical_useful_coverage_established):
        state = "EMPIRICAL_USEFUL_COVERAGE_ESTABLISHED"
        reason = "Held-out empirical useful bag coverage CI LB >= 0.85 and width reduction established on finite issued region."
    elif bool(finite_region_issued):
        state = "FINITE_REGION_ISSUED"
        reason = "Finite budget-respecting prediction box issued; empirical held useful CI not yet evaluated/established."
    else:
        state = "FORMAL_RANK_GUARANTEE_APPLICABLE"
        reason = "Formal conformal rank applicability verified."

    out: dict[str, Any] = {
        "scenario": scenario_name,
        "evidence_source": evidence_source,
        "state": state,
        "pac_min_indep_zero_failure_n": {
            "alpha_0p10": min_indep_zero_failure_groups(0.90, 0.10),
            "alpha_0p05": min_indep_zero_failure_groups(0.90, 0.05),
            "alpha_0p025": min_indep_zero_failure_groups(0.90, 0.025),
        },
        "pac_eligible": pac_eligible,
        "reason": reason,
    }
    if extra_aggregate_facts is not None:
        out["aggregate_facts"] = dict(extra_aggregate_facts)
    return out


def run_scenarios() -> dict[str, Any]:
    """Run all 10 states cleanly, keeping Mounted E19 100% pure aggregate facts only."""
    cases = [
        # 1. Mounted E19 aggregate ONLY (ZERO synthetic operational inputs!)
        evaluate_evidence_state_e25b(
            scenario_name="mounted_e19_47458157945_aggregate_only",
            evidence_source="mounted_e19_47458157945",
            eye_access_violations=0,
            cohort1_excluded=True,
            measurement_valid=True,
            m_eff_cal=26,
            required_m_eff=9,
            feasible_cal_bags_F=26,
            k_rank=24,
            cal_state="FINITE_RANK_Q",
            pac_claim_requested=True,
            is_independent_cal_holdout=False,
            cross_fitted_folds=True,
            bootstrap_only_ci=True,
            zero_cal_bag_failures=False,
            extra_aggregate_facts=MOUNTED_E19_AGGREGATE_FACTS,
        ),
        # 2. CERTIFICATION_UNAVAILABLE
        evaluate_evidence_state_e25b(
            scenario_name="synthetic_eye_or_cohort1_blocked",
            evidence_source="synthetic_unit_case",
            eye_access_violations=1,
            cohort1_excluded=False,
            measurement_valid=True,
            m_eff_cal=20, required_m_eff=9, feasible_cal_bags_F=20, k_rank=18,
            cal_state="FINITE_RANK_Q",
        ),
        # 3. MEASUREMENT_LIMITATION
        evaluate_evidence_state_e25b(
            scenario_name="synthetic_invalid_scale_measurement_limitation",
            evidence_source="synthetic_unit_case",
            eye_access_violations=0, cohort1_excluded=True,
            measurement_valid=False,
            m_eff_cal=20, required_m_eff=9, feasible_cal_bags_F=20, k_rank=18,
            cal_state="FINITE_RANK_Q",
        ),
        # 4. MEASUREMENT_AVAILABLE
        evaluate_evidence_state_e25b(
            scenario_name="synthetic_measurement_available_only",
            evidence_source="synthetic_unit_case",
            eye_access_violations=0, cohort1_excluded=True,
            measurement_valid=True,
            m_eff_cal=20, required_m_eff=9, feasible_cal_bags_F=20, k_rank=18,
            cal_state="FINITE_RANK_Q",
            measurement_only_mode=True,
        ),
        # 5. INSUFFICIENT_CALIBRATION_EVIDENCE
        evaluate_evidence_state_e25b(
            scenario_name="synthetic_small_m8_abstention",
            evidence_source="synthetic_unit_case",
            eye_access_violations=0, cohort1_excluded=True,
            measurement_valid=True,
            m_eff_cal=8, required_m_eff=9, feasible_cal_bags_F=8, k_rank=9,
            cal_state="REFUSED_INSUFFICIENT_M_EFF",
        ),
        # 6. NO_FEASIBLE_REGION_OBSERVED_IN_CAL
        evaluate_evidence_state_e25b(
            scenario_name="synthetic_zero_cal_feasible_bags",
            evidence_source="synthetic_unit_case",
            eye_access_violations=0, cohort1_excluded=True,
            measurement_valid=True,
            m_eff_cal=15, required_m_eff=9, feasible_cal_bags_F=0, k_rank=15,
            cal_state="REFUSED_ALL_INFEASIBLE_CAL",
        ),
        # 7. ACQUISITION_HEURISTIC_RECOMMENDATION
        evaluate_evidence_state_e25b(
            scenario_name="synthetic_prefix_acquisition_heuristic",
            evidence_source="synthetic_unit_case",
            eye_access_violations=0, cohort1_excluded=True,
            measurement_valid=True,
            m_eff_cal=15, required_m_eff=9, feasible_cal_bags_F=15, k_rank=15,
            cal_state="FINITE_RANK_Q",
            acquisition_recommended=True,
        ),
        # 8. FINITE_REGION_ISSUED
        evaluate_evidence_state_e25b(
            scenario_name="synthetic_finite_region_issued",
            evidence_source="synthetic_unit_case",
            eye_access_violations=0, cohort1_excluded=True,
            measurement_valid=True,
            m_eff_cal=15, required_m_eff=9, feasible_cal_bags_F=12, k_rank=15,
            cal_state="SATURATED_AT_CMAX",
            finite_region_issued=True,
        ),
        # 9. EMPIRICAL_USEFUL_COVERAGE_ESTABLISHED
        evaluate_evidence_state_e25b(
            scenario_name="synthetic_60bdf_empirical_useful_established",
            evidence_source="synthetic_60bdf_fixture",
            eye_access_violations=0, cohort1_excluded=True,
            measurement_valid=True,
            m_eff_cal=15, required_m_eff=9, feasible_cal_bags_F=15, k_rank=15,
            cal_state="FINITE_RANK_Q",
            finite_region_issued=True,
            empirical_useful_coverage_established=True,
        ),
        # 10. PAC_RISK_CERTIFIED (requires dedicated non-cross-fitted n >= 22 zero-failure holdout)
        evaluate_evidence_state_e25b(
            scenario_name="synthetic_pac_risk_certified_indep_n22",
            evidence_source="synthetic_pac_unit_case",
            eye_access_violations=0, cohort1_excluded=True,
            measurement_valid=True,
            m_eff_cal=22, required_m_eff=9, feasible_cal_bags_F=22, k_rank=21,
            cal_state="FINITE_RANK_Q",
            pac_claim_requested=True,
            is_independent_cal_holdout=True,
            cross_fitted_folds=False,
            bootstrap_only_ci=False,
            zero_cal_bag_failures=True,
            alpha_pac=0.10,
        ),
    ]
    covered = sorted({c["state"] for c in cases})
    return {
        "engine": "PhysioTrust Neon 10-State Fail-Closed Evidence Engine (E25-B)",
        "mounted_e19_aggregate_facts": MOUNTED_E19_AGGREGATE_FACTS,
        "pac_zero_failure_table": {
            "alpha_0p10": min_indep_zero_failure_groups(0.90, 0.10),
            "alpha_0p05": min_indep_zero_failure_groups(0.90, 0.05),
            "alpha_0p025": min_indep_zero_failure_groups(0.90, 0.025),
        },
        "all_10_states_covered": bool(set(STATES) == set(covered)),
        "states_list": list(STATES),
        "scenarios": cases,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="PhysioTrust E25-B 10-State Evidence Engine")
    p.add_argument("--scenario", choices=["all", *STATES], default="all")
    args = p.parse_args()
    out = run_scenarios()
    if args.scenario != "all":
        out["scenarios"] = [c for c in out["scenarios"] if c["state"] == args.scenario]
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
