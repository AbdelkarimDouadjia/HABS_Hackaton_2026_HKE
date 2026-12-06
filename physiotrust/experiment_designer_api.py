"""Priority Three Reusable Product API: Intelligent Experiment & Evidence Designer (`physiotrust.experiment_designer_api`).

Provides a fail-closed, strictly separated 7-category decision API bridging:
  1. Historical Empirical Assurance (Mounted E19 aggregate anchor, zero mixing with new guarantees)
  2. Mathematically Applicable Finite-Sample Guarantee (marginal / conditional bound, NEVER unconditional per-person certainty)
  3. Prediction-Time Sensor Availability & Invalid-Scale Gating (+inf / EXCLUDED_UNKNOWN)
  4. Unsupported Calibration Configuration (k_rank > m_eff, invalid domain constraints)
  5. Refused Decision (unconditional per-person requests, budget violation, F=0, unmounted claims)
  6. Acquisition Recommendation Unproven (pre-mounted design / FIT hypothesis)
  7. Measured Acquisition Improvement (requires accepted organizer_mount score_e25b/2 receipt)
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any

import numpy as np

from . import campaign_e25b as C25B
from . import evidence_engine_e25b as EE25B
from . import score_e25b as S25B


class EvidenceCategory(str, Enum):
    HISTORICAL_EMPIRICAL_ASSURANCE = "HISTORICAL_EMPIRICAL_ASSURANCE"
    MATHEMATICALLY_APPLICABLE_GUARANTEE = "MATHEMATICALLY_APPLICABLE_GUARANTEE"
    PREDICTION_TIME_SENSOR_AVAILABILITY = "PREDICTION_TIME_SENSOR_AVAILABILITY"
    UNSUPPORTED_CALIBRATION_CONFIGURATION = "UNSUPPORTED_CALIBRATION_CONFIGURATION"
    REFUSED_DECISION = "REFUSED_DECISION"
    ACQUISITION_RECOMMENDATION_UNPROVEN = "ACQUISITION_RECOMMENDATION_UNPROVEN"
    MEASURED_ACQUISITION_IMPROVEMENT = "MEASURED_ACQUISITION_IMPROVEMENT"


VALID_REQUEST_KINDS = frozenset({
    "historical_benchmark",
    "new_experiment",
    "prediction_time_gating",
    "calibration_audit",
    "acquisition_plan",
    "acquisition_claim",
})


@dataclass(frozen=True)
class ExperimentDesignRequest:
    request_kind: str = "new_experiment"
    target_assurance: float = 0.90
    within_session_coverage: float = 0.80
    budget_W: float | None = 10.0
    caps_b: tuple[float, ...] | list[float] | None = None
    omega: tuple[float, ...] | list[float] | None = None
    m_eff: int = 26
    feasible_bags_F: int = 26
    personal_support_k: int = 5
    requires_unconditional_per_person_guarantee: bool = False
    requested_modalities: tuple[str, ...] = C25B.MODALITIES
    available_modalities: tuple[str, ...] = C25B.MODALITIES
    valid_measurement_scales: bool = True
    missing_policy: str = "observed_subset_explicit"
    historical_mounted_e19_reference: bool = False
    pac_indep_groups: int | None = None
    verified_scoring_receipt: dict[str, Any] | None = None


@dataclass(frozen=True)
class EvidenceDecision:
    category: EvidenceCategory
    status: str
    unconditional_per_person_guarantee: bool
    pac_certified: bool
    cal_state: str
    finite_guarantee_bound: float | None
    declared_budget_width: float | None
    within_budget: bool | None
    reasons: tuple[str, ...]
    warnings: tuple[str, ...]
    details: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["category"] = self.category.value
        d["reasons"] = list(self.reasons)
        d["warnings"] = list(self.warnings)
        return d


def _exact_int(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _exact_finite_float(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


class IntelligentExperimentDesigner:
    """Fail-closed experiment & evidence classification engine (Priority Three)."""

    def evaluate(self, req: ExperimentDesignRequest) -> EvidenceDecision:
        if req.request_kind not in VALID_REQUEST_KINDS:
            return EvidenceDecision(
                category=EvidenceCategory.UNSUPPORTED_CALIBRATION_CONFIGURATION,
                status="refused",
                unconditional_per_person_guarantee=False,
                pac_certified=False,
                cal_state="INVALID_REQUEST_KIND",
                finite_guarantee_bound=None,
                declared_budget_width=None,
                within_budget=None,
                reasons=(f"unsupported_request_kind:{req.request_kind}",),
                warnings=(),
                details={"valid_request_kinds": sorted(VALID_REQUEST_KINDS)},
            )

        # Hard Theorem Guard: unconditional per-person guarantee is impossible distribution-free
        if req.requires_unconditional_per_person_guarantee is True:
            return EvidenceDecision(
                category=EvidenceCategory.REFUSED_DECISION,
                status="refused",
                unconditional_per_person_guarantee=False,
                pac_certified=False,
                cal_state="REFUSED_UNCONDITIONAL_PER_PERSON",
                finite_guarantee_bound=None,
                declared_budget_width=None,
                within_budget=None,
                reasons=("unconditional_per_person_guarantee_impossible_distribution_free",),
                warnings=("Exchangeable conformal assurance holds marginally or conditionally on F_all, never per fixed individual.",),
                details={"requested_assurance": req.target_assurance},
            )

        # Category 1: Historical Empirical Assurance (Mounted E19 aggregate only)
        if req.request_kind == "historical_benchmark" or (
            req.historical_mounted_e19_reference and req.request_kind not in ("acquisition_claim", "acquisition_plan")
        ):
            ref = dict(C25B.MOUNTED_E19_REFERENCE)
            return EvidenceDecision(
                category=EvidenceCategory.HISTORICAL_EMPIRICAL_ASSURANCE,
                status="accepted",
                unconditional_per_person_guarantee=False,
                pac_certified=False,
                cal_state="HISTORICAL_AGGREGATE_ONLY",
                finite_guarantee_bound=None,
                declared_budget_width=None,
                within_budget=None,
                reasons=("mounted_e19_47458157945_aggregate_anchor",),
                warnings=("Aggregate historical benchmark only; per-query E19 vectors are absent locally and pac_certified=False.",),
                details={
                    "workflow_run_id": ref["workflow_run_id"],
                    "sessions": ref["sessions"],
                    "queries": ref["queries"],
                    "session_fraction_ge80_rate": ref["session_fraction_ge80_rate"],
                    "wid": ref["wid"],
                    "worst_modality_cov": ref["worst_modality_cov"],
                    "cal_effective_participants_by_fold": ref["cal_effective_participants_by_fold"],
                },
            )

        # Category 7 (fail-closed): Measured Acquisition Improvement ONLY via organizer_mount score_e25b/2
        if req.request_kind == "acquisition_claim":
            rec = req.verified_scoring_receipt
            if not isinstance(rec, dict):
                return EvidenceDecision(
                    category=EvidenceCategory.REFUSED_DECISION,
                    status="refused",
                    unconditional_per_person_guarantee=False,
                    pac_certified=False,
                    cal_state="REFUSED_MISSING_VERIFIED_RECEIPT",
                    finite_guarantee_bound=None,
                    declared_budget_width=None,
                    within_budget=None,
                    reasons=("missing_verified_scoring_receipt",),
                    warnings=("Cannot claim measured acquisition improvement without a verified score_e25b/2 receipt.",),
                    details={},
                )
            problems: list[str] = []
            if rec.get("status") != "scored":
                problems.append("receipt_not_scored")
            if rec.get("mode") != "organizer_mount":
                problems.append(f"non_mounted_mode:{rec.get('mode')}")
            if rec.get("decision") != "PROMOTE_TO_CHAMPION":
                problems.append(f"decision_not_promote:{rec.get('decision')}")
            if rec.get("scorer_revision") != S25B.SCORER_REVISION:
                problems.append(f"scorer_revision_mismatch:{rec.get('scorer_revision')}")
            if rec.get("problems") != []:
                problems.append("receipt_has_problems")
            sel = rec.get("selected_arm")
            if not isinstance(sel, str) or sel not in C25B.PRIMARY_HOLM_ARMS:
                problems.append(f"selected_arm_outside_primary_holm:{sel}")
            if problems:
                return EvidenceDecision(
                    category=EvidenceCategory.REFUSED_DECISION,
                    status="refused",
                    unconditional_per_person_guarantee=False,
                    pac_certified=False,
                    cal_state="REFUSED_UNVERIFIED_ACQUISITION_CLAIM",
                    finite_guarantee_bound=None,
                    declared_budget_width=None,
                    within_budget=None,
                    reasons=tuple(problems),
                    warnings=("Synthetic fixtures, heuristics, or non-champion arms cannot support MEASURED_ACQUISITION_IMPROVEMENT.",),
                    details={"selected_arm": sel, "mode": rec.get("mode")},
                )
            return EvidenceDecision(
                category=EvidenceCategory.MEASURED_ACQUISITION_IMPROVEMENT,
                status="accepted",
                unconditional_per_person_guarantee=False,
                pac_certified=False,
                cal_state="VERIFIED_MOUNTED_PROMOTION",
                finite_guarantee_bound=None,
                declared_budget_width=None,
                within_budget=True,
                reasons=("verified_organizer_mount_promotion",),
                warnings=(),
                details={
                    "selected_arm": sel,
                    "scorer_revision": rec.get("scorer_revision"),
                    "protocol_lf_sha256": rec.get("protocol_lf_sha256"),
                    "code_manifest_sha256": rec.get("code_manifest_sha256"),
                },
            )

        # Validate calibration & parameter domain
        if (
            not _exact_finite_float(req.target_assurance)
            or not (0.0 < float(req.target_assurance) < 1.0)
            or not _exact_finite_float(req.within_session_coverage)
            or not (0.0 < float(req.within_session_coverage) < 1.0)
            or not _exact_int(req.m_eff)
            or int(req.m_eff) < 0
            or not _exact_int(req.feasible_bags_F)
            or int(req.feasible_bags_F) < 0
            or int(req.feasible_bags_F) > int(req.m_eff)
            or not _exact_int(req.personal_support_k)
            or int(req.personal_support_k) < 0
            or req.missing_policy not in ("observed_subset_explicit", "strict_complete_required")
            or not req.requested_modalities
        ):
            return EvidenceDecision(
                category=EvidenceCategory.UNSUPPORTED_CALIBRATION_CONFIGURATION,
                status="refused",
                unconditional_per_person_guarantee=False,
                pac_certified=False,
                cal_state="INVALID_CONFIGURATION",
                finite_guarantee_bound=None,
                declared_budget_width=None,
                within_budget=None,
                reasons=("invalid_calibration_or_policy_parameters",),
                warnings=(),
                details={},
            )

        # PZ-3 Operational budget & caps check
        declared_width: float | None = None
        within_budget: bool | None = None
        if req.caps_b is not None:
            caps_arr = np.asarray(req.caps_b, dtype=float)
            omega_arr = np.asarray(req.omega, dtype=float) if req.omega is not None else np.full(caps_arr.size, 1.0 / max(1, caps_arr.size), dtype=float)
            caps_ok, declared_width = C25B.validate_caps_budget(caps_arr, omega_arr, req.budget_W)
            within_budget = bool(caps_ok)
            if not caps_ok:
                return EvidenceDecision(
                    category=EvidenceCategory.REFUSED_DECISION,
                    status="refused",
                    unconditional_per_person_guarantee=False,
                    pac_certified=False,
                    cal_state="REFUSED_BUDGET_VIOLATION",
                    finite_guarantee_bound=None,
                    declared_budget_width=declared_width if math.isfinite(declared_width) else None,
                    within_budget=False,
                    reasons=("caps_exceed_declared_budget_W",),
                    warnings=("Operational declared width 2*sum(omega*caps) must not exceed budget_W.",),
                    details={"budget_W": req.budget_W, "declared_caps_width": declared_width},
                )
        elif req.budget_W is not None:
            if not _exact_finite_float(req.budget_W) or float(req.budget_W) < 0.0:
                return EvidenceDecision(
                    category=EvidenceCategory.REFUSED_DECISION,
                    status="refused",
                    unconditional_per_person_guarantee=False,
                    pac_certified=False,
                    cal_state="REFUSED_INVALID_BUDGET",
                    finite_guarantee_bound=None,
                    declared_budget_width=None,
                    within_budget=False,
                    reasons=("invalid_budget_W",),
                    warnings=(),
                    details={"budget_W": req.budget_W},
                )
            within_budget = True

        # Category 4: Calibration sample size support check (k_rank > m_eff)
        m = int(req.m_eff)
        f_cal = int(req.feasible_bags_F)
        k_rank = math.ceil((m + 1) * float(req.target_assurance))
        if m == 0 or k_rank > m:
            return EvidenceDecision(
                category=EvidenceCategory.UNSUPPORTED_CALIBRATION_CONFIGURATION,
                status="refused",
                unconditional_per_person_guarantee=False,
                pac_certified=False,
                cal_state="REFUSED_INSUFFICIENT_M_EFF",
                finite_guarantee_bound=0.0,
                declared_budget_width=declared_width,
                within_budget=within_budget,
                reasons=(f"insufficient_m_eff:{m}_need_k_rank_le_m:{k_rank}",),
                warnings=(f"For target_assurance={req.target_assurance:.2f}, minimum calibration participants satisfy k_rank <= m.",),
                details={"m_eff": m, "k_rank": k_rank, "min_m_required": math.ceil(float(req.target_assurance) / (1.0 - float(req.target_assurance)))},
            )

        # Category 5: All calibration bags infeasible (F_cal == 0 -> +inf refusal)
        if f_cal == 0:
            return EvidenceDecision(
                category=EvidenceCategory.REFUSED_DECISION,
                status="refused",
                unconditional_per_person_guarantee=False,
                pac_certified=False,
                cal_state="REFUSED_ALL_INFEASIBLE_CAL",
                finite_guarantee_bound=0.0,
                declared_budget_width=declared_width,
                within_budget=within_budget,
                reasons=("all_calibration_bags_infeasible_F_zero",),
                warnings=(),
                details={"m_eff": m, "k_rank": k_rank, "feasible_bags_F": 0},
            )

        # Category 3: Prediction-time sensor availability / invalid scale gating
        missing_mods = tuple(sorted(set(req.requested_modalities) - set(req.available_modalities)))
        if req.request_kind == "prediction_time_gating" or not req.valid_measurement_scales or missing_mods:
            if req.missing_policy == "strict_complete_required" and req.request_kind != "prediction_time_gating" and (missing_mods or not req.valid_measurement_scales):
                return EvidenceDecision(
                    category=EvidenceCategory.REFUSED_DECISION,
                    status="refused",
                    unconditional_per_person_guarantee=False,
                    pac_certified=False,
                    cal_state="REFUSED_STRICT_MISSING_OR_INVALID_SCALE",
                    finite_guarantee_bound=None,
                    declared_budget_width=declared_width,
                    within_budget=False,
                    reasons=("strict_complete_required_sensor_or_scale_missing",),
                    warnings=(),
                    details={"missing_modalities": list(missing_mods), "valid_measurement_scales": bool(req.valid_measurement_scales)},
                )
            reasons_p3 = []
            if not req.valid_measurement_scales:
                reasons_p3.append("invalid_measurement_scale_gated_inf")
            if missing_mods:
                reasons_p3.append("missing_requested_modalities_gated")
            if not reasons_p3:
                reasons_p3.append("prediction_time_sensor_gating_active")
            return EvidenceDecision(
                category=EvidenceCategory.PREDICTION_TIME_SENSOR_AVAILABILITY,
                status="gated" if not req.valid_measurement_scales else "accepted",
                unconditional_per_person_guarantee=False,
                pac_certified=False,
                cal_state="PREDICTION_TIME_GATING",
                finite_guarantee_bound=None,
                declared_budget_width=declared_width,
                within_budget=within_budget,
                reasons=tuple(reasons_p3),
                warnings=("Never returns 0.0 score on missing/invalid measurement scales; missing coordinate weight share stays accounted under declared omega=1/J.",),
                details={"missing_modalities": list(missing_mods), "valid_measurement_scales": bool(req.valid_measurement_scales), "missing_policy": req.missing_policy},
            )

        # Category 6: Unproven Acquisition / Design Recommendation
        if req.request_kind == "acquisition_plan":
            return EvidenceDecision(
                category=EvidenceCategory.ACQUISITION_RECOMMENDATION_UNPROVEN,
                status="advisory_unproven",
                unconditional_per_person_guarantee=False,
                pac_certified=False,
                cal_state="PRE_MOUNTED_ADVISORY",
                finite_guarantee_bound=C25B.exact_conditional_bound(m, k_rank, f_cal),
                declared_budget_width=declared_width,
                within_budget=within_budget,
                reasons=("pre_mounted_design_hypothesis_requires_organizer_verification",),
                warnings=("FIT frontier / support recommendations do NOT establish out-of-sample mounted efficiency improvement until scored by score_e25b/2.",),
                details={"personal_support_k": int(req.personal_support_k), "m_eff": m, "feasible_bags_F": f_cal},
            )

        # Category 2: Mathematically Applicable Guarantee (NEVER unconditional per-person!)
        cal_state = "FINITE_RANK_Q" if f_cal >= k_rank else "SATURATED_AT_CMAX"
        bound = C25B.exact_conditional_bound(m, k_rank, f_cal)
        delta = 1.0 - float(req.target_assurance)
        pac_req = EE25B.min_indep_zero_failure_groups(0.90, delta)
        pac_ok = bool(req.pac_indep_groups is not None and _exact_int(req.pac_indep_groups) and int(req.pac_indep_groups) >= pac_req)
        return EvidenceDecision(
            category=EvidenceCategory.MATHEMATICALLY_APPLICABLE_GUARANTEE,
            status="accepted",
            unconditional_per_person_guarantee=False,
            pac_certified=pac_ok,
            cal_state=cal_state,
            finite_guarantee_bound=bound,
            declared_budget_width=declared_width,
            within_budget=within_budget,
            reasons=("finite_sample_exchangeable_bag_guarantee_applicable",),
            warnings=("Exchangeable marginal/conditional guarantee only; unconditional_per_person_guarantee is strictly False.",),
            details={
                "m_eff": m,
                "k_rank": k_rank,
                "feasible_bags_F": f_cal,
                "conditional_bound_given_F_all": bound,
                "pac_required_indep_groups_90": pac_req,
                "pac_indep_groups": req.pac_indep_groups,
                "threshold_semantics": (C25B.SATURATED_FINITE_TAG if cal_state == "SATURATED_AT_CMAX" else "finite_order_statistic_T_(k)"),
            },
        )


def run_demo_and_self_check(*, assert_all: bool = True) -> dict[str, Any]:
    designer = IntelligentExperimentDesigner()
    cases = {
        "1_historical_empirical": ExperimentDesignRequest(request_kind="historical_benchmark", historical_mounted_e19_reference=True),
        "2_mathematical_guarantee": ExperimentDesignRequest(request_kind="new_experiment", m_eff=26, feasible_bags_F=26, caps_b=tuple([1.0] * 10), budget_W=2.0, pac_indep_groups=29),
        "3_prediction_sensor_gating": ExperimentDesignRequest(request_kind="prediction_time_gating", requested_modalities=("EEG", "EDA"), available_modalities=("EEG",), valid_measurement_scales=False),
        "4_unsupported_cal_m8": ExperimentDesignRequest(request_kind="calibration_audit", m_eff=8, feasible_bags_F=8),
        "5a_refused_unconditional_per_person": ExperimentDesignRequest(request_kind="new_experiment", m_eff=26, feasible_bags_F=26, requires_unconditional_per_person_guarantee=True),
        "5b_refused_budget_violation": ExperimentDesignRequest(request_kind="new_experiment", m_eff=26, feasible_bags_F=26, caps_b=tuple([5.0] * 10), budget_W=2.0),
        "5c_refused_synthetic_acq_claim": ExperimentDesignRequest(request_kind="acquisition_claim", verified_scoring_receipt={"status": "scored", "mode": "synthetic_fixture", "decision": "PROVISIONALLY_STRONG_LOCAL_ONLY", "scorer_revision": S25B.SCORER_REVISION, "selected_arm": "E25B_SIMPLE_QUANTILE_CAPPED", "problems": []}),
        "6_unproven_acq_plan": ExperimentDesignRequest(request_kind="acquisition_plan", m_eff=26, feasible_bags_F=26, personal_support_k=7),
        "7_measured_acq_mounted": ExperimentDesignRequest(request_kind="acquisition_claim", verified_scoring_receipt={"status": "scored", "mode": "organizer_mount", "decision": "PROMOTE_TO_CHAMPION", "scorer_revision": S25B.SCORER_REVISION, "selected_arm": "E25B_SIMPLE_QUANTILE_CAPPED", "protocol_lf_sha256": S25B.PINNED_PROTOCOL_LF_SHA256, "code_manifest_sha256": "ok", "problems": []}),
    }
    outputs = {k: designer.evaluate(req).to_dict() for k, req in cases.items()}
    if assert_all:
        expected = {
            "1_historical_empirical": EvidenceCategory.HISTORICAL_EMPIRICAL_ASSURANCE.value,
            "2_mathematical_guarantee": EvidenceCategory.MATHEMATICALLY_APPLICABLE_GUARANTEE.value,
            "3_prediction_sensor_gating": EvidenceCategory.PREDICTION_TIME_SENSOR_AVAILABILITY.value,
            "4_unsupported_cal_m8": EvidenceCategory.UNSUPPORTED_CALIBRATION_CONFIGURATION.value,
            "5a_refused_unconditional_per_person": EvidenceCategory.REFUSED_DECISION.value,
            "5b_refused_budget_violation": EvidenceCategory.REFUSED_DECISION.value,
            "5c_refused_synthetic_acq_claim": EvidenceCategory.REFUSED_DECISION.value,
            "6_unproven_acq_plan": EvidenceCategory.ACQUISITION_RECOMMENDATION_UNPROVEN.value,
            "7_measured_acq_mounted": EvidenceCategory.MEASURED_ACQUISITION_IMPROVEMENT.value,
        }
        seen_cats = set()
        for name, exp_cat in expected.items():
            res = outputs[name]
            assert res["category"] == exp_cat, f"{name}: got {res['category']}, expected {exp_cat}"
            assert res["unconditional_per_person_guarantee"] is False, f"{name}: leaked unconditional guarantee"
            seen_cats.add(res["category"])
        assert len(seen_cats) == 7, f"Expected all 7 categories, got {seen_cats}"
    return outputs


def main() -> None:
    p = argparse.ArgumentParser(description="PhysioTrust Priority Three Intelligent Experiment Designer API")
    p.add_argument("--demo", action="store_true", help="Run all 7 category examples and print JSON")
    p.add_argument("--check", action="store_true", help="Verify all 7 categories + fail-closed refusals")
    args = p.parse_args()
    out = run_demo_and_self_check(assert_all=True)
    if args.demo:
        print(json.dumps(out, indent=2))
    elif args.check:
        print("EXPERIMENT_DESIGNER_API_OK (all 7 evidence categories & refusal guards verified)")
    else:
        print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
