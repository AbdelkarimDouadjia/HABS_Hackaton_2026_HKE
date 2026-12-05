"""Mechanical fail-closed scorer for Campaign E19 (FREEZE_E19.md).

    python -m physiotrust.score_e19 <physiotrust_e19_study.json> [--out decision.json] [--allow-fixture]

Validates mode, completion, pinned protocol LF hash + code manifest hash, zero eye-access violations,
Stages A-E numeric schema, Stage A query-key parity, and re-derives decisions with zero repair.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

from . import receipt_contract as RC
from . import score_cloud as SC

HERE = Path(__file__).resolve().parent
PINNED_PROTOCOL_LF_SHA256 = "466c116a2e35c54689127e8e13f0974aa46950b4d95e03fa09e64415dc32c3ec"
PINNED_PROTOCOL_CRLF_SHA256 = "1d4bc66edc20e3513f0b0915b2eb0890d490008e07e1bdd7ea06e14b28f6e377"
STAGES = ("E19_assurance",)
EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()
HISTORICAL_E16_SESSIONS = 109
HISTORICAL_E16_QUERIES = 4195
HISTORICAL_E16_QUERY_SHA256 = "85c7cded8625d710b8cdfc0cfed871d09daba569174ecb26683d86fa11be433c"
SCORER_REVISION = "score_e19/1"

strict_load = RC.strict_load_json
_has_nonfinite = RC.has_nonfinite


def _valid_mounted_exclusion(ce: object) -> bool:
    from .raw import cohort_filter as C

    if not isinstance(ce, dict) or ce.get("fixture"):
        return False
    elig = ce.get("eligible_cohorts_after_metadata_filter")
    return (
        ce.get("policy") == C.POLICY_ID
        and ce.get("source_metadata_sha256") == C.PINNED_TABLES
        and RC.exact_bool(ce.get("frozen_protection_proof_passed")) is True
        and RC.exact_int(ce.get("c1_recorded_codes_excluded")) == 113
        and RC.exact_int(ce.get("protected_codes_proved_excluded_in_local_audit")) == 36
        and isinstance(elig, list)
        and len(elig) > 0
        and all(isinstance(c, str) for c in elig)
        and "1" not in elig
    )


def score(
    receipt: dict,
    allow_fixture: bool = False,
    *,
    provenance_path: str | Path | None = None,
    receipt_path: str | Path | None = None,
) -> dict:
    from . import campaign_e19 as C19
    from . import engine as E

    ck = SC.Checker()
    if not isinstance(receipt, dict):
        return {"status": "refused", "problems": ["receipt_not_an_object"]}
    if RC.has_nonfinite(receipt):
        return {"status": "refused", "problems": ["nonfinite_value_in_receipt"]}
    if receipt.get("contract_version") != RC.CONTRACT_VERSION:
        ck.problems.append("unsupported_contract_version")
    mode = ck.get(receipt, "mode")
    if mode != "organizer_mount" and not (allow_fixture and mode == "synthetic_fixture"):
        ck.problems.append("mode_not_scorable")
    if ck.get(receipt, "job_status") != "completed":
        ck.problems.append("job_not_completed")

    freeze_lf = hashlib.sha256((HERE / "FREEZE_E19.md").read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if freeze_lf != PINNED_PROTOCOL_LF_SHA256:
        ck.problems.append("protocol_file_differs_from_pinned_preregistration")
    if receipt.get("protocol_lf_sha256") != PINNED_PROTOCOL_LF_SHA256:
        ck.problems.append("provenance_mismatch:protocol_lf_sha256")
    manifest_sha = C19.code_manifest()["sha256"]
    if receipt.get("code_sha256") != manifest_sha:
        ck.problems.append("provenance_mismatch:code_sha256")
    if RC.exact_int(ck.get(receipt, "extraction", "eye_access_violations")) != 0:
        ck.problems.append("eye_access_violations_not_zero")

    ext = receipt.get("extraction")
    planned = RC.exact_int(ck.get(receipt, "extraction", "recordings_planned"), lo=1)
    counts = ext.get("counts") if isinstance(ext, dict) else None
    if (
        not isinstance(ext, dict)
        or not isinstance(counts, dict)
        or planned is None
        or ext.get("unresolved_recording_manifest_sha256") != EMPTY_SHA256
        or RC.exact_int(counts.get("attempted_recordings"), lo=1) != planned
        or RC.exact_int(counts.get("unattempted_recordings", 0)) != 0
        or RC.exact_int(counts.get("timed_out_recordings", 0)) != 0
        or RC.exact_int(ext.get("recordings_without_violation_report", 0)) != 0
    ):
        ck.problems.append("incomplete_extraction")

    if mode == "organizer_mount" and not _valid_mounted_exclusion(receipt.get("cohort_exclusion")):
        ck.problems.append("unauthorized_population_or_missing_cohort_exclusion_proof")

    prov_verified = False
    if provenance_path is not None:
        if mode != "organizer_mount" or receipt_path is None:
            ck.problems.append("provenance_requires_organizer_mount_receipt_file")
        else:
            pres = RC.verify_trusted_provenance(
                receipt_path,
                receipt,
                provenance_path,
                expected_campaign="E19",
                expected_protocol_lf_sha256=PINNED_PROTOCOL_LF_SHA256,
                expected_code_sha256=manifest_sha,
                expected_scorer_revision=SCORER_REVISION,
            )
            if not pres["verified"]:
                ck.problems.extend(pres["problems"])
            else:
                prov_verified = True

    stages = ck.get(receipt, "stages")
    if not isinstance(stages, dict) or set(stages) != set(STAGES):
        ck.problems.append("stages_not_the_frozen_set")
    elif not isinstance(stages.get("E19_assurance"), dict) or stages["E19_assurance"].get("status") != "computed":
        ck.problems.append("E19_assurance_stage_not_computed")

    e19 = ck.get(receipt, "E19")
    if not isinstance(e19, dict) or e19.get("status") != "computed":
        ck.problems.append("E19:not_computed")
        return {"status": "refused", "problems": sorted(set(ck.problems))}

    a = e19.get("analysis") or {}
    for sec in ("Stage_A_parity", "Stage_B_hcp", "Stage_C_causal_budget", "Stage_D_session_fraction", "Stage_E_usable_assurance"):
        ck.find(a, sec)
    sess_n = ck.count(a, "sessions")
    qry_n = ck.count(a, "queries")
    if sess_n is not None and sess_n < 1:
        ck.problems.append("sessions_must_be_positive")
    if qry_n is not None and qry_n < 1:
        ck.problems.append("queries_must_be_positive")
    if a.get("stage_a_query_key_parity") is not True:
        ck.problems.append("stage_a_query_key_parity_false")
    sa_node = a.get("Stage_A_parity")
    if not isinstance(sa_node, dict) or sa_node.get("query_key_sha256") != a.get("query_key_sha256"):
        ck.problems.append("stage_a_query_key_sha_mismatch")
    if mode == "organizer_mount":
        if (sess_n, qry_n, a.get("query_key_sha256")) != (
            HISTORICAL_E16_SESSIONS,
            HISTORICAL_E16_QUERIES,
            HISTORICAL_E16_QUERY_SHA256,
        ):
            ck.problems.append("mounted_population_differs_from_pinned_e16_cohort")

    sb = a.get("Stage_B_hcp")
    if not isinstance(sb, dict) or sb.get("evaluated_targets") != list(E.TARGETS):
        ck.problems.append("altered_target_mask")
    else:
        folds_b = sb.get("m_eff_by_fold")
        if not isinstance(folds_b, list) or not folds_b or any(
            not isinstance(item, dict)
            or not isinstance(item.get("m_eff_by_coordinate"), dict)
            or set(item["m_eff_by_coordinate"].keys()) != set(E.TARGETS)
            for item in folds_b
        ):
            ck.problems.append("altered_target_mask")

    sc_node = a.get("Stage_C_causal_budget")
    if not isinstance(sc_node, dict):
        ck.problems.append("Stage_C_causal_budget_invalid")
    else:
        c_late_n = RC.exact_int(sc_node.get("common_late_queries_evaluated"), lo=0)
        if c_late_n is None or (qry_n is not None and c_late_n != qry_n):
            ck.problems.append("Stage_C_late_query_horizon_mismatch")
        if sc_node.get("horizon_key_sha256") != a.get("query_key_sha256"):
            ck.problems.append("Stage_C_horizon_key_sha_mismatch")
        audit = sc_node.get("adversarial_perturbation_audit")
        if not isinstance(audit, dict) or not all(
            audit.get(k) is True
            for k in ("future_support_invariant", "future_missingness_invariant", "future_outcome_invariant")
        ):
            ck.problems.append("Stage_C_causal_audit_failed")
        expected_pols = ("FIXED_K5", "FIXED_K10", "ADAPTIVE_CAUSAL")
        cal_mode = sc_node.get("calibration_mode")
        pols = sc_node.get("policies")
        frontier = sc_node.get("matched_evidence_cost_frontier")
        if (
            cal_mode not in {"per_policy_cal_split_conformal", "shared_cal_fallback"}
            or not isinstance(pols, dict)
            or not all(isinstance(pols.get(p), dict) and RC.exact_int(pols[p].get("sessions"), lo=0) is not None for p in expected_pols)
            or not isinstance(frontier, dict)
            or not all(
                isinstance(frontier.get(p), dict)
                and RC.exact_bool(frontier[p].get("pareto_dominated")) is not None
                and "late_isc" in frontier[p]
                and "late_mae" in frontier[p]
                for p in expected_pols
            )
        ):
            ck.problems.append("Stage_C_policies_or_frontier_invalid")

    fcs = a.get("fold_commitments")
    if isinstance(fcs, list):
        if not fcs or any(
            not isinstance(fc, dict)
            or RC.exact_int(fc.get("held_sessions"), lo=0) is None
            or RC.exact_int(fc.get("held_queries"), lo=0) is None
            for fc in fcs
        ):
            ck.problems.append("fold_commitments_invalid")
        else:
            fc_sess = sum(RC.exact_int(fc.get("held_sessions"), lo=0) or 0 for fc in fcs)
            fc_qry = sum(RC.exact_int(fc.get("held_queries"), lo=0) or 0 for fc in fcs)
            if (sess_n is not None and fc_sess != sess_n) or (qry_n is not None and fc_qry != qry_n):
                ck.problems.append("fold_commitments_count_mismatch")

    ck.number(a, "Stage_D_session_fraction", "any_finite_eligibility", "session_fraction_ge80_rate", lo=0, hi=1)
    ck.number(a, "Stage_D_session_fraction", "any_finite_eligibility", "finite_query_availability", lo=0, hi=1)
    ck.interval(a, "Stage_D_session_fraction", "any_finite_eligibility", "ci95")
    for t_key in ("primary_fold_thresholds_tagged",):
        t_list = ck.get(a, "Stage_D_session_fraction", "any_finite_eligibility", t_key)
        if not isinstance(t_list, list) or not t_list:
            ck.problems.append("missing_tagged_fold_thresholds")
        else:
            try:
                for item in t_list:
                    RC.decode_unbounded(item)
            except ValueError:
                ck.problems.append("malformed_tagged_fold_threshold")

    fin_avail_e = ck.number(a, "Stage_E_usable_assurance", "finite_interval_availability", lo=0, hi=1)
    useful_cov_e = ck.number(a, "Stage_E_usable_assurance", "useful_and_covered_rate", lo=0, hi=1)
    formal_q_joint = ck.number(a, "Stage_E_usable_assurance", "formal_query_joint_coverage", lo=0, hi=1)
    u_num = RC.exact_int(ck.get(a, "Stage_E_usable_assurance", "useful_and_covered_numerator"))
    u_den = RC.exact_int(ck.get(a, "Stage_E_usable_assurance", "useful_and_covered_denominator"), lo=1)
    f_num = RC.exact_int(ck.get(a, "Stage_E_usable_assurance", "finite_queries_numerator"))
    c_num = RC.exact_int(ck.get(a, "Stage_E_usable_assurance", "formal_joint_covered_queries_numerator"))
    if None in (u_num, u_den, f_num, c_num):
        ck.problems.append("impossible_intersection:missing_or_nonint_query_counts")
    else:
        if u_num > f_num or u_num > c_num or f_num > u_den or c_num > u_den or u_num < (c_num + f_num - u_den):
            ck.problems.append("impossible_intersection:invalid_query_counts")
        elif useful_cov_e is not None and abs(useful_cov_e - (u_num / u_den)) > 1e-9:
            ck.problems.append("impossible_intersection:rate_numerator_denominator_mismatch")
    if useful_cov_e is not None and fin_avail_e is not None and formal_q_joint is not None:
        frechet_lo = max(0.0, formal_q_joint + fin_avail_e - 1.0)
        frechet_hi = min(formal_q_joint, fin_avail_e)
        if useful_cov_e < frechet_lo - 1e-9 or useful_cov_e > frechet_hi + 1e-9:
            ck.problems.append("impossible_intersection:frechet_bounds_violated")
    if useful_cov_e is not None and fin_avail_e is not None and useful_cov_e > fin_avail_e + 1e-12:
        ck.problems.append("impossible_intersection:useful_and_covered_gt_finite_availability")
    if useful_cov_e is not None and formal_q_joint is not None and useful_cov_e > formal_q_joint + 1e-12:
        ck.problems.append("impossible_intersection:useful_and_covered_gt_query_joint_coverage")

    useful_pb = ck.number(a, "Stage_E_usable_assurance", "useful_and_covered_rate_participant_balanced", lo=0, hi=1)
    fin_avail_pb = ck.number(a, "Stage_E_usable_assurance", "finite_interval_availability_participant_balanced", lo=0, hi=1)
    formal_joint_pb = ck.number(a, "Stage_E_usable_assurance", "formal_joint_coverage_participant_balanced", lo=0, hi=1)
    math_joint_e = (a.get("Stage_E_usable_assurance") or {}).get("mathematical_joint_coverage")
    if useful_pb is not None and fin_avail_pb is not None and formal_joint_pb is not None:
        pb_lo = max(0.0, formal_joint_pb + fin_avail_pb - 1.0)
        pb_hi = min(formal_joint_pb, fin_avail_pb)
        if useful_pb < pb_lo - 1e-9 or useful_pb > pb_hi + 1e-9:
            ck.problems.append("impossible_intersection:participant_balanced_frechet_violated")
    if (
        useful_pb is not None
        and RC.exact_finite_float(math_joint_e) is not None
        and useful_pb > float(math_joint_e) + 1e-12
    ):
        ck.problems.append("impossible_intersection:participant_balanced_useful_gt_joint_coverage")

    if ck.problems:
        return {"status": "refused", "problems": sorted(set(ck.problems))}

    try:
        derived = C19.decide(a)
    except (KeyError, TypeError, ValueError) as err:
        return {"status": "refused", "problems": [f"labels_not_derivable:{type(err).__name__}"]}

    stored = e19.get("decisions") or {}
    for k in ("primary_e19_status", "validity_ci_lo_ge_0p85", "usability_finite_rate_ge_0p70", "stop_m_eff_lt_9_triggered"):
        if stored.get(k) != derived.get(k):
            ck.problems.append(f"{k}:stored_label_mismatch")
    if ck.problems:
        return {"status": "refused", "problems": sorted(set(ck.problems))}

    sd = a["Stage_D_session_fraction"]
    se = a["Stage_E_usable_assurance"]
    return {
        "status": "scored",
        "scorer_revision": SCORER_REVISION,
        "contract_version": RC.CONTRACT_VERSION,
        "mode": mode,
        "trusted_provenance_verified": prov_verified,
        "eye_free_gate": "pass",
        "primary_e19_status": derived["primary_e19_status"],
        "sessions": a["sessions"],
        "queries": a["queries"],
        "query_key_sha256": a.get("query_key_sha256"),
        "session_fraction_80_at_90": sd["any_finite_eligibility"],
        "finite_query_availability": se["finite_interval_availability"],
        "useful_and_covered_rate": se["useful_and_covered_rate"],
        "useful_and_covered_rate_participant_balanced": se["useful_and_covered_rate_participant_balanced"],
        "worst_modality_cov": se.get("worst_modality_cov"),
        "width_ratio_vs_stage_a_cf": se["width_ratio_vs_stage_a_cf"],
        "stage_a_e16_decisions": derived["stage_a_e16_decisions"],
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("receipt", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--allow-fixture", action="store_true")
    p.add_argument("--provenance", type=Path)
    args = p.parse_args(argv)
    try:
        decision = score(
            RC.strict_load_json(args.receipt),
            args.allow_fixture,
            provenance_path=args.provenance,
            receipt_path=args.receipt,
        )
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as err:
        decision = {"status": "refused", "problems": [f"unreadable_receipt: {type(err).__name__}"]}
    text = json.dumps(decision, indent=2, allow_nan=False)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if decision["status"] == "scored" else 1


if __name__ == "__main__":
    sys.exit(main())
