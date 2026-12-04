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

from . import score_cloud as SC

HERE = Path(__file__).resolve().parent
PINNED_PROTOCOL_LF_SHA256 = "466c116a2e35c54689127e8e13f0974aa46950b4d95e03fa09e64415dc32c3ec"
PINNED_PROTOCOL_CRLF_SHA256 = "1d4bc66edc20e3513f0b0915b2eb0890d490008e07e1bdd7ea06e14b28f6e377"
STAGES = ("E19_assurance",)
EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()
HISTORICAL_E16_SESSIONS = 109
HISTORICAL_E16_QUERIES = 4195
HISTORICAL_E16_QUERY_SHA256 = "85c7cded8625d710b8cdfc0cfed871d09daba569174ecb26683d86fa11be433c"


def _reject_dup_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    out: dict[str, object] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"duplicate JSON key {k!r}")
        out[k] = v
    return out


def _finite_float(raw: str) -> float:
    val = float(raw)
    if not math.isfinite(val):
        raise ValueError(f"non-finite float literal {raw!r}")
    return val


def _has_nonfinite(obj: object) -> bool:
    if isinstance(obj, dict):
        return any(_has_nonfinite(v) for v in obj.values())
    if isinstance(obj, list):
        return any(_has_nonfinite(v) for v in obj)
    if isinstance(obj, float):
        return not math.isfinite(obj)
    return False


def strict_load(path: str | Path) -> dict:
    """Strict JSON loader rejecting duplicate keys, NaN/Infinity constants, and float overflow (e.g. 1e9999)."""
    text = Path(path).read_text(encoding="utf-8")
    obj = json.loads(
        text,
        parse_constant=SC._reject_constant,
        parse_float=_finite_float,
        object_pairs_hook=_reject_dup_keys,
    )
    if not isinstance(obj, dict):
        raise ValueError("receipt root must be a JSON object")
    return obj


def _valid_mounted_exclusion(ce: object) -> bool:
    from .raw import cohort_filter as C

    if not isinstance(ce, dict) or ce.get("fixture"):
        return False
    elig = ce.get("eligible_cohorts_after_metadata_filter")
    return (
        ce.get("policy") == C.POLICY_ID
        and ce.get("source_metadata_sha256") == C.PINNED_TABLES
        and ce.get("frozen_protection_proof_passed") is True
        and ce.get("c1_recorded_codes_excluded") == 113
        and ce.get("protected_codes_proved_excluded_in_local_audit") == 36
        and isinstance(elig, list)
        and len(elig) > 0
        and "1" not in [str(c) for c in elig]
    )


def score(receipt: dict, allow_fixture: bool = False) -> dict:
    from . import campaign_e19 as C19
    from . import engine as E

    ck = SC.Checker()
    if not isinstance(receipt, dict):
        return {"status": "refused", "problems": ["receipt_not_an_object"]}
    if _has_nonfinite(receipt):
        return {"status": "refused", "problems": ["nonfinite_value_in_receipt"]}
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
    if receipt.get("code_sha256") != C19.code_manifest()["sha256"]:
        ck.problems.append("provenance_mismatch:code_sha256")
    if not SC._zero(ck.get(receipt, "extraction", "eye_access_violations")):
        ck.problems.append("eye_access_violations_not_zero")

    ext = receipt.get("extraction")
    planned = ck.count(receipt, "extraction", "recordings_planned")
    counts = ext.get("counts") if isinstance(ext, dict) else None
    if (
        not isinstance(ext, dict)
        or not isinstance(counts, dict)
        or planned is None
        or planned < 1
        or ext.get("unresolved_recording_manifest_sha256") != EMPTY_SHA256
        or counts.get("attempted_recordings") != planned
        or counts.get("unattempted_recordings", 0) != 0
        or counts.get("timed_out_recordings", 0) != 0
        or ext.get("recordings_without_violation_report", 0) != 0
    ):
        ck.problems.append("incomplete_extraction")

    if mode == "organizer_mount" and not _valid_mounted_exclusion(receipt.get("cohort_exclusion")):
        ck.problems.append("unauthorized_population_or_missing_cohort_exclusion_proof")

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
        if qry_n is not None and sc_node.get("common_late_queries_evaluated") != qry_n:
            ck.problems.append("Stage_C_late_query_horizon_mismatch")
        if sc_node.get("horizon_key_sha256") != a.get("query_key_sha256"):
            ck.problems.append("Stage_C_horizon_key_sha_mismatch")
        audit = sc_node.get("adversarial_perturbation_audit")
        if not isinstance(audit, dict) or not all(
            audit.get(k) is True
            for k in ("future_support_invariant", "future_missingness_invariant", "future_outcome_invariant")
        ):
            ck.problems.append("Stage_C_causal_audit_failed")

    ck.number(a, "Stage_D_session_fraction", "any_finite_eligibility", "session_fraction_ge80_rate", lo=0, hi=1)
    ck.number(a, "Stage_D_session_fraction", "any_finite_eligibility", "finite_query_availability", lo=0, hi=1)
    ck.interval(a, "Stage_D_session_fraction", "any_finite_eligibility", "ci95")
    fin_avail_e = ck.number(a, "Stage_E_usable_assurance", "finite_interval_availability", lo=0, hi=1)
    useful_cov_e = ck.number(a, "Stage_E_usable_assurance", "useful_and_covered_rate", lo=0, hi=1)
    u_num = ck.count(a, "Stage_E_usable_assurance", "useful_and_covered_numerator")
    u_den = ck.count(a, "Stage_E_usable_assurance", "useful_and_covered_denominator")
    f_num = ck.count(a, "Stage_E_usable_assurance", "finite_queries_numerator")
    if u_num is not None and u_den is not None and f_num is not None:
        if u_den < 1 or u_num > f_num or f_num > u_den:
            ck.problems.append("impossible_intersection:invalid_query_counts")
        elif useful_cov_e is not None and abs(useful_cov_e - (u_num / u_den)) > 1e-9:
            ck.problems.append("impossible_intersection:rate_numerator_denominator_mismatch")
    math_joint_e = (a.get("Stage_E_usable_assurance") or {}).get("mathematical_joint_coverage")
    if useful_cov_e is not None and fin_avail_e is not None and useful_cov_e > fin_avail_e + 1e-12:
        ck.problems.append("impossible_intersection:useful_and_covered_gt_finite_availability")
    if (
        useful_cov_e is not None
        and isinstance(math_joint_e, (int, float))
        and not isinstance(math_joint_e, bool)
        and useful_cov_e > float(math_joint_e) + 1e-12
    ):
        ck.problems.append("impossible_intersection:useful_and_covered_gt_joint_coverage")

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
        "mode": mode,
        "eye_free_gate": "pass",
        "primary_e19_status": derived["primary_e19_status"],
        "sessions": a["sessions"],
        "queries": a["queries"],
        "query_key_sha256": a.get("query_key_sha256"),
        "session_fraction_80_at_90": sd["any_finite_eligibility"],
        "finite_query_availability": se["finite_interval_availability"],
        "useful_and_covered_rate": se["useful_and_covered_rate"],
        "width_ratio_vs_stage_a_cf": se["width_ratio_vs_stage_a_cf"],
        "stage_a_e16_decisions": derived["stage_a_e16_decisions"],
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("receipt", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--allow-fixture", action="store_true")
    args = p.parse_args(argv)
    try:
        decision = score(strict_load(args.receipt), args.allow_fixture)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as err:
        decision = {"status": "refused", "problems": [f"unreadable_receipt: {type(err).__name__}"]}
    text = json.dumps(decision, indent=2, allow_nan=False)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if decision["status"] == "scored" else 1


if __name__ == "__main__":
    sys.exit(main())
