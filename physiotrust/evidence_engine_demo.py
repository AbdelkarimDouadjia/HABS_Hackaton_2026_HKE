"""PhysioTrust — Minimum Sufficient Evidence Engine CLI (Section 18).

Demonstrates all 6 operational assurance states cleanly over aggregate E19/E20
mounted facts plus clearly labeled synthetic clinical/session evidence profiles.
Zero raw recordings, participant IDs, or private identifiers are exposed.
"""
from __future__ import annotations

import argparse
import json
import math
from typing import Any

STATES = (
    "ISSUE_ASSURED_PREDICTION",
    "CONTINUE_ACQUISITION",
    "INSUFFICIENT_EVIDENCE",
    "UNCERTAINTY_TOO_LARGE",
    "MEASUREMENT_LIMITATION",
    "CERTIFICATION_UNAVAILABLE",
)

AGGREGATE_E19_E20_FACTS: dict[str, Any] = {
    "e19_mounted_sessions": 109,
    "e19_mounted_queries": 4195,
    "e19_session_fraction_ge80": 0.908256880733945,
    "e19_worst_modality_cov": 0.9409445527741173,
    "e20_pids": 203,
    "e20_rating_delta_t3_minus_t2": 0.00015,
    "e20_rating_delta_ci95": [-0.00469, 0.00650],
    "cal_min_m_eff_single_policy": 9,
    "cal_min_m_eff_two_policy_bonf": 19,
}


def evaluate_evidence_state(
    *,
    scenario_name: str,
    evidence_source: str,
    m_eff_cal: int,
    required_m_eff: int,
    k_observed: int,
    k_max: int,
    unique_valid_slots: int,
    effective_calibration_info: float,
    eye_access_violations: int,
    sigma_mean: float,
    tau_stop: float,
    predicted_width: float | None,
    w_max: float,
    formal_q_finite: bool,
) -> dict[str, Any]:
    """Deterministic operational decision rule producing one of the 6 Minimum Sufficient Evidence states."""
    if int(eye_access_violations) > 0:
        state = "CERTIFICATION_UNAVAILABLE"
        reason = "Privacy or stream boundary guard violated (eye stream access non-zero)."
        useful = False
    elif int(m_eff_cal) < int(required_m_eff) or not bool(formal_q_finite):
        state = "INSUFFICIENT_EVIDENCE"
        reason = (
            f"Effective independent calibration participants m_eff={m_eff_cal} < required {required_m_eff}; "
            "exact finite-sample session-fraction quantile is +inf (abstaining cleanly)."
        )
        useful = False
    elif float(effective_calibration_info) < 0.60 or int(unique_valid_slots) < 3:
        state = "MEASUREMENT_LIMITATION"
        reason = (
            f"Support quality degraded (unique_valid_slots={unique_valid_slots}, "
            f"effective_calibration_info={effective_calibration_info:.3f}); cannot issue useful assurance."
        )
        useful = False
    elif float(sigma_mean) > float(tau_stop) and int(k_observed) < int(k_max):
        state = "CONTINUE_ACQUISITION"
        reason = (
            f"Prefix reliability sigma_mean={sigma_mean:.3f} exceeds FIT tau_stop={tau_stop:.3f} at "
            f"k={k_observed} < k_max={k_max}; collect additional causal support clip."
        )
        useful = False
    elif predicted_width is None or not math.isfinite(float(predicted_width)) or float(predicted_width) > float(w_max):
        state = "UNCERTAINTY_TOO_LARGE"
        reason = (
            f"Conformal hyperrectangle width {predicted_width} exceeds prespecified cap w_max={w_max:.3f}; "
            "formal +inf/wide certificate withheld as INFEASIBLE_EXCEEDS_WMAX."
        )
        useful = False
    else:
        state = "ISSUE_ASSURED_PREDICTION"
        reason = (
            f"Sufficient CAL cohort (m_eff={m_eff_cal} >= {required_m_eff}), usable support "
            f"(info={effective_calibration_info:.3f}), and conformal width {float(predicted_width):.3f} <= w_max={w_max:.3f}."
        )
        useful = True

    return {
        "scenario": scenario_name,
        "evidence_source": evidence_source,
        "state": state,
        "useful_assurance_issued": useful,
        "reason": reason,
        "inputs": {
            "m_eff_cal": int(m_eff_cal),
            "required_m_eff": int(required_m_eff),
            "k_observed": int(k_observed),
            "k_max": int(k_max),
            "unique_valid_slots": int(unique_valid_slots),
            "effective_calibration_info": float(effective_calibration_info),
            "eye_access_violations": int(eye_access_violations),
            "sigma_mean": float(sigma_mean),
            "tau_stop": float(tau_stop),
            "predicted_width": predicted_width,
            "w_max": float(w_max),
            "formal_q_finite": bool(formal_q_finite),
        },
    }


def run_scenarios() -> dict[str, Any]:
    """Evaluate all 6 operational states clearly labeled by aggregate vs synthetic provenance."""
    cases = [
        evaluate_evidence_state(
            scenario_name="mounted_e19_aggregate_reference",
            evidence_source="aggregate_mounted_e19_47458157945",
            m_eff_cal=26,
            required_m_eff=9,
            k_observed=5,
            k_max=10,
            unique_valid_slots=5,
            effective_calibration_info=1.0,
            eye_access_violations=0,
            sigma_mean=0.95,
            tau_stop=1.20,
            predicted_width=10.0777,
            w_max=12.0,
            formal_q_finite=True,
        ),
        evaluate_evidence_state(
            scenario_name="synthetic_early_high_noise_prefix",
            evidence_source="synthetic_demo_profile",
            m_eff_cal=26,
            required_m_eff=9,
            k_observed=4,
            k_max=10,
            unique_valid_slots=4,
            effective_calibration_info=1.0,
            eye_access_violations=0,
            sigma_mean=1.85,
            tau_stop=1.20,
            predicted_width=14.2,
            w_max=12.0,
            formal_q_finite=True,
        ),
        evaluate_evidence_state(
            scenario_name="synthetic_small_m8_or_bonf2_m17",
            evidence_source="synthetic_demo_profile",
            m_eff_cal=8,
            required_m_eff=9,
            k_observed=5,
            k_max=10,
            unique_valid_slots=5,
            effective_calibration_info=1.0,
            eye_access_violations=0,
            sigma_mean=0.95,
            tau_stop=1.20,
            predicted_width=None,
            w_max=12.0,
            formal_q_finite=False,
        ),
        evaluate_evidence_state(
            scenario_name="synthetic_width_exceeds_wmax",
            evidence_source="synthetic_demo_profile",
            m_eff_cal=26,
            required_m_eff=9,
            k_observed=10,
            k_max=10,
            unique_valid_slots=10,
            effective_calibration_info=1.0,
            eye_access_violations=0,
            sigma_mean=1.05,
            tau_stop=1.20,
            predicted_width=18.4,
            w_max=12.0,
            formal_q_finite=True,
        ),
        evaluate_evidence_state(
            scenario_name="synthetic_missing_and_inf_support_slots",
            evidence_source="synthetic_demo_profile",
            m_eff_cal=26,
            required_m_eff=9,
            k_observed=5,
            k_max=10,
            unique_valid_slots=2,
            effective_calibration_info=0.32,
            eye_access_violations=0,
            sigma_mean=1.10,
            tau_stop=1.20,
            predicted_width=11.0,
            w_max=12.0,
            formal_q_finite=True,
        ),
        evaluate_evidence_state(
            scenario_name="synthetic_e20_rating_null_or_guard_violation",
            evidence_source="aggregate_e20_and_synthetic_guard",
            m_eff_cal=26,
            required_m_eff=9,
            k_observed=5,
            k_max=10,
            unique_valid_slots=5,
            effective_calibration_info=1.0,
            eye_access_violations=1,
            sigma_mean=0.95,
            tau_stop=1.20,
            predicted_width=10.0,
            w_max=12.0,
            formal_q_finite=True,
        ),
    ]
    observed_states = {c["state"] for c in cases}
    return {
        "engine": "PhysioTrust Minimum Sufficient Evidence Engine",
        "aggregate_e19_e20_facts": AGGREGATE_E19_E20_FACTS,
        "all_6_states_covered": observed_states == set(STATES),
        "states_list": list(STATES),
        "scenarios": cases,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="PhysioTrust Minimum Sufficient Evidence Engine Demo")
    p.add_argument("--scenario", default="all", choices=("all", *STATES))
    args = p.parse_args()
    doc = run_scenarios()
    if args.scenario != "all":
        doc = {
            "engine": doc["engine"],
            "scenarios": [s for s in doc["scenarios"] if s["state"] == args.scenario],
        }
    print(json.dumps(doc, indent=2))


if __name__ == "__main__":
    main()
