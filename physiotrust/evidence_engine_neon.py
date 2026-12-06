"""PhysioTrust Neon — 8-State Minimum Sufficient Evidence Engine CLI.

Separates all 8 operational assurance states cleanly over aggregate mounted E19/E20
facts plus labeled synthetic profiles, explicitly distinguishing:
  - Conformal rank guarantees (m_eff >= 9 single FIT-selected policy)
  - RCPS concentration guarantees (high-confidence PAC, higher sample demand)
  - Bootstrap exposed-CI diagnostics (asymptotic efficiency uncertainty only)
"""
from __future__ import annotations

import argparse
import json
import math
from typing import Any

STATES = (
    "MEASUREMENT_VALID",
    "MEASUREMENT_LIMITATION",
    "FORMAL_ASSURANCE_AVAILABLE",
    "USEFUL_FINITE_PREDICTION",
    "INSUFFICIENT_CALIBRATION_EVIDENCE",
    "FAMILY_CAP_INFEASIBLE",
    "ACQUISITION_RECOMMENDED",
    "CERTIFICATION_UNAVAILABLE",
)

AGGREGATE_E19_E20_FACTS: dict[str, Any] = {
    "e19_mounted_workflow": "47458157945",
    "e19_mounted_sessions": 109,
    "e19_mounted_queries": 4195,
    "e19_session_fraction_ge80": 0.908256880733945,
    "e19_worst_modality_cov": 0.9409445527741173,
    "e20_mounted_workflow": "47460183328",
    "e20_pids": 203,
    "e20_rating_delta_t3_minus_t2": 0.00015,
    "e20_rating_delta_ci95": [-0.00469, 0.00650],
    "guarantee_tiers": {
        "conformal_rank_marginal": {"min_m_eff": 9, "note": "Marginal participant-bag session assurance P(cov >= 0.80) >= 0.90"},
        "rcps_pac_hoeffding_bentkus": {"min_m_eff_zero_err": 22, "note": "High-confidence PAC calibration-conditional bound"},
        "bootstrap_exposed_ci": {"boot": 1000, "note": "Asymptotic participant-cluster percentile CI for efficiency ratios only"},
    },
}


def evaluate_neon_evidence_state(
    *,
    scenario_name: str,
    evidence_source: str,
    eye_access_violations: int,
    cohort1_excluded: bool,
    unique_valid_slots: int,
    effective_calibration_info: float,
    m_eff_cal: int,
    required_m_eff: int,
    feasible_cal_bags_F: int,
    k_rank: int,
    formal_q_finite: bool,
    sigma_mean: float,
    tau_stop: float,
    k_observed: int,
    k_max: int,
    predicted_capped_width: float | None,
    w_max: float,
    measurement_only_mode: bool = False,
    formal_only_mode: bool = False,
) -> dict[str, Any]:
    """Classify one session query state into one of the 8 Neon Minimum Sufficient Evidence states."""
    if int(eye_access_violations) > 0 or not bool(cohort1_excluded):
        state = "CERTIFICATION_UNAVAILABLE"
        reason = "Boundary/privacy guard blocked certification (eye stream violation or Cohort 1 exclusion unmet)."
    elif float(effective_calibration_info) < 0.60 or int(unique_valid_slots) < 3:
        state = "MEASUREMENT_LIMITATION"
        reason = f"Usable support insufficient (unique_valid_slots={unique_valid_slots}, eff_info={effective_calibration_info:.3f})."
    elif bool(measurement_only_mode):
        state = "MEASUREMENT_VALID"
        reason = f"Support & prediction-time scales valid (eff_info={effective_calibration_info:.3f}); raw quality passed without issuing interval."
    elif int(m_eff_cal) < int(required_m_eff):
        state = "INSUFFICIENT_CALIBRATION_EVIDENCE"
        reason = f"Calibration cohort m_eff={m_eff_cal} < required {required_m_eff} (rank k={k_rank} > m_eff); exact +inf abstention."
    elif int(feasible_cal_bags_F) == 0 or (not bool(formal_q_finite) and int(feasible_cal_bags_F) < int(k_rank)):
        state = "FAMILY_CAP_INFEASIBLE"
        reason = f"Capped family infeasible on CAL (feasible bags F={feasible_cal_bags_F} < rank k={k_rank} at w_max={w_max:.3f})."
    elif float(sigma_mean) > float(tau_stop) and int(k_observed) < int(k_max):
        state = "ACQUISITION_RECOMMENDED"
        reason = f"Prefix noise sigma={sigma_mean:.3f} > FIT tau_stop={tau_stop:.3f} at k={k_observed} < {k_max}; acquire next clip."
    elif bool(formal_only_mode) or predicted_capped_width is None or not math.isfinite(float(predicted_capped_width)) or float(predicted_capped_width) > float(w_max):
        state = "FORMAL_ASSURANCE_AVAILABLE"
        reason = f"Formal rank bound holds (m_eff={m_eff_cal} >= {required_m_eff}), but useful width cap w_max={w_max:.3f} is not met or not invoked."
    else:
        state = "USEFUL_FINITE_PREDICTION"
        reason = f"Issued capped finite certificate within w_max={w_max:.3f} (width={float(predicted_capped_width):.3f}, m_eff={m_eff_cal})."

    return {
        "scenario": scenario_name,
        "evidence_source": evidence_source,
        "state": state,
        "guarantee_distinction": AGGREGATE_E19_E20_FACTS["guarantee_tiers"],
        "reason": reason,
        "inputs": {
            "eye_access_violations": int(eye_access_violations),
            "cohort1_excluded": bool(cohort1_excluded),
            "unique_valid_slots": int(unique_valid_slots),
            "effective_calibration_info": float(effective_calibration_info),
            "m_eff_cal": int(m_eff_cal),
            "required_m_eff": int(required_m_eff),
            "feasible_cal_bags_F": int(feasible_cal_bags_F),
            "k_rank": int(k_rank),
            "formal_q_finite": bool(formal_q_finite),
            "sigma_mean": float(sigma_mean),
            "tau_stop": float(tau_stop),
            "k_observed": int(k_observed),
            "k_max": int(k_max),
            "predicted_capped_width": predicted_capped_width,
            "w_max": float(w_max),
        },
    }


def run_scenarios() -> dict[str, Any]:
    """Run all 8 states with aggregate E19/E20 facts and labeled synthetic cases."""
    cases = [
        evaluate_neon_evidence_state(
            scenario_name="mounted_e19_aggregate_useful_finite",
            evidence_source="aggregate_mounted_e19_47458157945",
            eye_access_violations=0, cohort1_excluded=True,
            unique_valid_slots=5, effective_calibration_info=1.0,
            m_eff_cal=26, required_m_eff=9, feasible_cal_bags_F=26, k_rank=24,
            formal_q_finite=True, sigma_mean=0.92, tau_stop=1.20, k_observed=5, k_max=10,
            predicted_capped_width=10.0777, w_max=12.0,
        ),
        evaluate_neon_evidence_state(
            scenario_name="synthetic_measurement_valid_no_interval",
            evidence_source="synthetic_demo_profile",
            eye_access_violations=0, cohort1_excluded=True,
            unique_valid_slots=5, effective_calibration_info=0.96,
            m_eff_cal=26, required_m_eff=9, feasible_cal_bags_F=26, k_rank=24,
            formal_q_finite=True, sigma_mean=0.90, tau_stop=1.20, k_observed=5, k_max=10,
            predicted_capped_width=9.5, w_max=12.0, measurement_only_mode=True,
        ),
        evaluate_neon_evidence_state(
            scenario_name="synthetic_measurement_limitation_inf_missing",
            evidence_source="synthetic_demo_profile",
            eye_access_violations=0, cohort1_excluded=True,
            unique_valid_slots=2, effective_calibration_info=0.36,
            m_eff_cal=26, required_m_eff=9, feasible_cal_bags_F=26, k_rank=24,
            formal_q_finite=True, sigma_mean=1.10, tau_stop=1.20, k_observed=5, k_max=10,
            predicted_capped_width=10.5, w_max=12.0,
        ),
        evaluate_neon_evidence_state(
            scenario_name="synthetic_formal_assurance_only_wide_cap",
            evidence_source="synthetic_demo_profile",
            eye_access_violations=0, cohort1_excluded=True,
            unique_valid_slots=5, effective_calibration_info=1.0,
            m_eff_cal=26, required_m_eff=9, feasible_cal_bags_F=26, k_rank=24,
            formal_q_finite=True, sigma_mean=1.05, tau_stop=1.20, k_observed=10, k_max=10,
            predicted_capped_width=16.5, w_max=12.0, formal_only_mode=True,
        ),
        evaluate_neon_evidence_state(
            scenario_name="synthetic_insufficient_cal_m8",
            evidence_source="synthetic_demo_profile",
            eye_access_violations=0, cohort1_excluded=True,
            unique_valid_slots=5, effective_calibration_info=1.0,
            m_eff_cal=8, required_m_eff=9, feasible_cal_bags_F=8, k_rank=9,
            formal_q_finite=False, sigma_mean=0.95, tau_stop=1.20, k_observed=5, k_max=10,
            predicted_capped_width=None, w_max=12.0,
        ),
        evaluate_neon_evidence_state(
            scenario_name="synthetic_family_cap_infeasible_F_lt_k",
            evidence_source="synthetic_demo_profile",
            eye_access_violations=0, cohort1_excluded=True,
            unique_valid_slots=5, effective_calibration_info=1.0,
            m_eff_cal=19, required_m_eff=9, feasible_cal_bags_F=10, k_rank=18,
            formal_q_finite=False, sigma_mean=1.05, tau_stop=1.20, k_observed=5, k_max=10,
            predicted_capped_width=None, w_max=8.0,
        ),
        evaluate_neon_evidence_state(
            scenario_name="synthetic_acquisition_recommended_early_noise",
            evidence_source="synthetic_demo_profile",
            eye_access_violations=0, cohort1_excluded=True,
            unique_valid_slots=4, effective_calibration_info=0.80,
            m_eff_cal=26, required_m_eff=9, feasible_cal_bags_F=26, k_rank=24,
            formal_q_finite=True, sigma_mean=1.90, tau_stop=1.20, k_observed=4, k_max=10,
            predicted_capped_width=11.0, w_max=12.0,
        ),
        evaluate_neon_evidence_state(
            scenario_name="synthetic_certification_unavailable_guard",
            evidence_source="aggregate_e20_and_synthetic_guard",
            eye_access_violations=1, cohort1_excluded=True,
            unique_valid_slots=5, effective_calibration_info=1.0,
            m_eff_cal=26, required_m_eff=9, feasible_cal_bags_F=26, k_rank=24,
            formal_q_finite=True, sigma_mean=0.95, tau_stop=1.20, k_observed=5, k_max=10,
            predicted_capped_width=10.0, w_max=12.0,
        ),
    ]
    return {
        "engine": "PhysioTrust Neon Minimum Sufficient Evidence Engine (8-State)",
        "aggregate_e19_e20_facts": AGGREGATE_E19_E20_FACTS,
        "all_8_states_covered": {c["state"] for c in cases} == set(STATES),
        "states_list": list(STATES),
        "scenarios": cases,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="PhysioTrust Neon 8-State Minimum Sufficient Evidence Engine")
    p.add_argument("--scenario", default="all", choices=("all", *STATES))
    args = p.parse_args()
    doc = run_scenarios()
    if args.scenario != "all":
        doc = {"engine": doc["engine"], "scenarios": [s for s in doc["scenarios"] if s["state"] == args.scenario]}
    print(json.dumps(doc, indent=2))


if __name__ == "__main__":
    main()
