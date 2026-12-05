"""Mechanical fail-closed scorer & scientific decision engine for Campaign E22-B (FREEZE_E22B.md).

    python -m physiotrust.score_e22b <physiotrust_e22b_study.json> [--out decision.json] [--allow-fixture]
                                     [--provenance prov.json] [--sha256sums SHA256SUMS.txt]

Validates strict receipt_contract, FREEZE_E22B.md LF hash, explicit collision-free code_manifest,
SHA256SUMS.txt, Finding 3.1 support audit, Finding 3.2 matched refusal counts, Finding 3.3 mounted
E19 incumbent parity, Finding 3.4 4-tier inference & sign tests, Finding 3.5 exact 1.0 failure
decomposition, Finding 3.6 selection safety audit, Holm-Bonferroni arithmetic, +inf bypasses, and NCs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

from . import receipt_contract as RC
from . import score_cloud as SC

HERE = Path(__file__).resolve().parent
PINNED_PROTOCOL_LF_SHA256 = "d9dbec3f2a6ad8acf6f6e7020e499cadd58a8ea179fc51922f1723e10a271632"
STAGES = ("E22B_assurance",)
EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()
HISTORICAL_E16_SESSIONS = 109
HISTORICAL_E16_QUERIES = 4195
HISTORICAL_E16_QUERY_SHA256 = "85c7cded8625d710b8cdfc0cfed871d09daba569174ecb26683d86fa11be433c"
SCORER_REVISION = "score_e22b/1"
ALL_ARMS = (
    "E19_INCUMBENT",
    "C1_LAGRANGIAN_TAIL_BOX",
    "C2_ADAPTIVE_TAIL_ASSURED",
    "B_SIMPLE_QUANTILE_BOX",
    "NC_INVERTED_TAIL_WEIGHTS",
)
CANDIDATE_ARMS = ("C1_LAGRANGIAN_TAIL_BOX", "C2_ADAPTIVE_TAIL_ASSURED")
MODALITIES = ("EEG", "ECG", "EDA", "Respiration")
VALID_DECISIONS = (
    "PROMOTE_TO_CHAMPION",
    "PROVISIONALLY_STRONG_LOCAL_ONLY",
    "NO_GO_TECHNICAL",
    "NEGATIVE_RESULT",
)
VALID_TIERS = {
    "confidence_supported_ge_15pct",
    "point_ge_15pct_and_ci_lt_1p0_insufficient_precision_for_15pct",
    "improvement_over_1p0_below_15pct_margin",
    "no_statistically_supported_improvement",
}
_SHA64_RE = re.compile(r"^[0-9a-f]{64}$")

strict_load = RC.strict_load_json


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


def verify_sha256sums(sums_path: str | Path, required_names: tuple[str, ...]) -> list[str]:
    """Verify SHA256SUMS.txt formatting, coverage of required artifacts, and byte-exact SHA-256 digests."""
    sp = Path(sums_path)
    if not sp.is_file():
        return ["sha256sums:missing_file"]
    base_dir = sp.resolve().parent
    problems: list[str] = []
    seen: dict[str, str] = {}
    try:
        lines = sp.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError):
        return ["sha256sums:unreadable_file"]
    if not lines:
        return ["sha256sums:empty_file"]
    for line in lines:
        if not line.strip():
            continue
        parts = line.split("  ", 1)
        if len(parts) != 2:
            problems.append("sha256sums:malformed_line")
            continue
        digest, fname = parts
        if not _SHA64_RE.fullmatch(digest):
            problems.append(f"sha256sums:invalid_digest:{fname}")
            continue
        if "/" in fname or "\\" in fname or ".." in fname or not fname:
            problems.append(f"sha256sums:unsafe_filename:{fname}")
            continue
        if fname in seen:
            problems.append(f"sha256sums:duplicate_entry:{fname}")
            continue
        seen[fname] = digest
        target = (base_dir / fname).resolve()
        if not target.is_relative_to(base_dir) or not target.is_file():
            problems.append(f"sha256sums:missing_artifact:{fname}")
            continue
        actual = hashlib.sha256(target.read_bytes()).hexdigest()
        if actual != digest:
            problems.append(f"sha256sums:digest_mismatch:{fname}")
    for req in required_names:
        if req not in seen:
            problems.append(f"sha256sums:missing_required_artifact:{req}")
    return problems


def _validate_decomp_map(ck: SC.Checker, decomp: Any, expected_keys: set[str], prefix: str) -> None:
    if not isinstance(decomp, dict) or set(decomp.keys()) != expected_keys:
        ck.problems.append(f"invalid_decomposition_keys:{prefix}")
        return
    for key in sorted(expected_keys):
        d = decomp.get(key)
        if not isinstance(d, dict):
            ck.problems.append(f"invalid_decomposition_node:{prefix}/{key}")
            continue
        ft = RC.exact_finite_float(d.get("finite_target_rate"), lo=0.0, hi=1.0)
        nm = RC.exact_finite_float(d.get("natural_missing_rate"), lo=0.0, hi=1.0)
        ma = RC.exact_finite_float(d.get("measurement_or_inf_abstention_rate"), lo=0.0, hi=1.0)
        sm = RC.exact_finite_float(d.get("statistical_miscoverage_rate"), lo=0.0, hi=1.0)
        uc = RC.exact_finite_float(d.get("useful_coverage_rate"), lo=0.0, hi=1.0)
        fc = RC.exact_finite_float(d.get("formal_coverage_rate"), lo=0.0, hi=1.0)
        if None in (ft, nm, ma, sm, uc, fc):
            ck.problems.append(f"bad_decomposition_rates:{prefix}/{key}")
            continue
        if abs((ft + nm) - 1.0) > 1e-9:
            ck.problems.append(f"decomposition_missingness_identity_violated:{prefix}/{key}")
        if abs((uc + sm + ma) - 1.0) > 1e-9:
            ck.problems.append(f"decomposition_coverage_identity_violated:{prefix}/{key}")
        if abs((uc + ma) - fc) > 1e-9:
            ck.problems.append(f"decomposition_formal_identity_violated:{prefix}/{key}")


def _validate_arm_node(ck: SC.Checker, arms: dict[str, Any], arm_name: str, targets: set[str]) -> None:
    node = arms.get(arm_name)
    if not isinstance(node, dict):
        ck.problems.append(f"missing:arms/{arm_name}")
        return
    sess = RC.exact_int(node.get("sessions"), lo=1)
    parts = RC.exact_int(node.get("participants"), lo=1)
    qry = RC.exact_int(node.get("queries"), lo=1)
    if None in (sess, parts, qry):
        ck.problems.append(f"bad_counts:arms/{arm_name}")

    sf_rate = RC.exact_finite_float(node.get("session_fraction_ge80_rate"), lo=0.0, hi=1.0)
    fin_avail = RC.exact_finite_float(node.get("finite_availability"), lo=0.0, hi=1.0)
    inf_share = RC.exact_finite_float(node.get("inf_share"), lo=0.0, hi=1.0)
    cov = RC.exact_finite_float(node.get("cov"), lo=0.0, hi=1.0)
    joint = RC.exact_finite_float(node.get("joint"), lo=0.0, hi=1.0)
    w_mod = RC.exact_finite_float(node.get("worst_modality_cov"), lo=0.0, hi=1.0)
    if None in (sf_rate, fin_avail, inf_share, cov, joint, w_mod):
        ck.problems.append(f"bad_metrics:arms/{arm_name}")
    elif abs(fin_avail - (1.0 - inf_share)) > 1e-9:
        ck.problems.append(f"inf_share_mismatch:arms/{arm_name}")

    # Finding 3.1 support audit
    sa = node.get("support_audit")
    if (
        not isinstance(sa, dict)
        or RC.exact_finite_float(sa.get("mean_nominal_slots_consumed"), lo=0.0) is None
        or RC.exact_finite_float(sa.get("mean_usable_support"), lo=0.0) is None
        or RC.exact_finite_float(sa.get("mean_effective_calibration_info"), lo=0.0, hi=1.0) is None
        or RC.exact_int(sa.get("total_missing_support_slots"), lo=0) is None
        or RC.exact_int(sa.get("total_repeated_support_orders"), lo=0) is None
        or RC.exact_finite_float(sa.get("mean_policy_stopping_point"), lo=0.0) is None
    ):
        ck.problems.append(f"bad_support_audit:arms/{arm_name}")

    ci95 = node.get("ci95")
    if parts is not None and parts >= 2:
        if (
            not isinstance(ci95, list)
            or len(ci95) != 2
            or RC.exact_finite_float(ci95[0], lo=0.0, hi=1.0) is None
            or RC.exact_finite_float(ci95[1], lo=0.0, hi=1.0) is None
            or float(ci95[0]) > float(ci95[1])
        ):
            ck.problems.append(f"bad_ci95:arms/{arm_name}")

    cov_mod = node.get("cov_by_modality")
    if not isinstance(cov_mod, dict) or set(cov_mod.keys()) != set(MODALITIES):
        ck.problems.append(f"altered_modality_mask:arms/{arm_name}")
    else:
        mod_vals = [RC.exact_finite_float(cov_mod[m], lo=0.0, hi=1.0) for m in MODALITIES]
        if any(v is None for v in mod_vals):
            ck.problems.append(f"bad_modality_cov:arms/{arm_name}")
        elif w_mod is not None and abs(w_mod - min(v for v in mod_vals if v is not None)) > 1e-12:
            ck.problems.append(f"worst_modality_cov_mismatch:arms/{arm_name}")

    # Finding 3.5 exact failure decomposition
    _validate_decomp_map(ck, node.get("coordinate_failure_decomposition"), targets, f"arms/{arm_name}/coord")
    _validate_decomp_map(ck, node.get("modality_failure_decomposition"), set(MODALITIES), f"arms/{arm_name}/mod")

    # Calibration threshold & uncalibrated +inf bypass checks
    min_m = RC.exact_int(node.get("min_m_eff"), lo=0)
    inf_folds = RC.exact_int(node.get("infinite_cal_folds"), lo=0)
    m_list = node.get("cal_effective_participants_by_fold")
    fc_recs = node.get("fold_cal_records")
    tagged_qs = node.get("fold_thresholds_tagged")
    if (
        min_m is None
        or inf_folds is None
        or not isinstance(m_list, list)
        or not m_list
        or not isinstance(fc_recs, list)
        or not isinstance(tagged_qs, list)
        or len(fc_recs) != len(m_list)
        or len(tagged_qs) != len(m_list)
    ):
        ck.problems.append(f"bad_cal_folds:arms/{arm_name}")
    else:
        parsed_ms: list[int] = []
        actual_inf = 0
        for idx_fc, (m_item, fc, t_item) in enumerate(zip(m_list, fc_recs, tagged_qs)):
            m_val = RC.exact_int(m_item, lo=0)
            fc_m = RC.exact_int(fc.get("m_eff"), lo=0) if isinstance(fc, dict) else None
            fc_inf = RC.exact_bool(fc.get("is_infinite")) if isinstance(fc, dict) else None
            if m_val is None or fc_m is None or m_val != fc_m or fc_inf is None:
                ck.problems.append(f"bad_fold_cal_record:arms/{arm_name}/{idx_fc}")
                continue
            parsed_ms.append(m_val)
            try:
                q_dec = RC.decode_unbounded(t_item)
                fc_q_dec = RC.decode_unbounded(fc.get("q_tagged"))
            except ValueError:
                ck.problems.append(f"malformed_tagged_threshold:arms/{arm_name}/{idx_fc}")
                continue
            if q_dec is None or fc_q_dec is None or q_dec != fc_q_dec:
                ck.problems.append(f"threshold_mismatch:arms/{arm_name}/{idx_fc}")
                continue
            if math.isinf(q_dec) != fc_inf:
                ck.problems.append(f"uncalibrated_inf_bypass:flag_mismatch:arms/{arm_name}/{idx_fc}")
            if m_val < 9 and (not fc_inf or not math.isinf(q_dec) or q_dec < 0):
                ck.problems.append(f"uncalibrated_inf_bypass:m_eff_lt_9_finite_threshold:arms/{arm_name}/{idx_fc}")
            if fc_inf:
                actual_inf += 1
        if parsed_ms and min_m != min(parsed_ms):
            ck.problems.append(f"min_m_eff_mismatch:arms/{arm_name}")
        if inf_folds != actual_inf:
            ck.problems.append(f"infinite_cal_folds_mismatch:arms/{arm_name}")
        if fin_avail is not None:
            if actual_inf == len(m_list) and abs(fin_avail) > 1e-12:
                ck.problems.append(f"uncalibrated_inf_bypass:all_inf_claimed_finite:arms/{arm_name}")
            elif actual_inf > 0 and fin_avail >= 1.0 - 1e-12:
                ck.problems.append(f"uncalibrated_inf_bypass:inf_fold_claimed_full_avail:arms/{arm_name}")

    # Fréchet intersection & integer query count consistency
    u_num = RC.exact_int(node.get("useful_and_covered_numerator"), lo=0)
    u_den = RC.exact_int(node.get("useful_and_covered_denominator"), lo=1)
    f_num = RC.exact_int(node.get("finite_queries_numerator"), lo=0)
    c_num = RC.exact_int(node.get("formal_joint_covered_queries_numerator"), lo=0)
    useful = RC.exact_finite_float(node.get("useful_and_covered_rate"), lo=0.0, hi=1.0)
    formal_q = RC.exact_finite_float(node.get("formal_query_joint_coverage"), lo=0.0, hi=1.0)
    if None in (u_num, u_den, f_num, c_num, useful, formal_q):
        ck.problems.append(f"impossible_intersection:missing_counts:arms/{arm_name}")
    else:
        if u_num > f_num or u_num > c_num or f_num > u_den or c_num > u_den or u_num < (c_num + f_num - u_den):
            ck.problems.append(f"impossible_intersection:invalid_counts:arms/{arm_name}")
        elif abs(useful - (u_num / u_den)) > 1e-9 or abs(formal_q - (c_num / u_den)) > 1e-9:
            ck.problems.append(f"impossible_intersection:rate_mismatch:arms/{arm_name}")
        if fin_avail is not None:
            if abs(fin_avail - (f_num / u_den)) > 1e-9:
                ck.problems.append(f"impossible_intersection:fin_avail_mismatch:arms/{arm_name}")
            lo_f = max(0.0, formal_q + fin_avail - 1.0)
            hi_f = min(formal_q, fin_avail)
            if useful < lo_f - 1e-9 or useful > hi_f + 1e-9:
                ck.problems.append(f"impossible_intersection:frechet_violated:arms/{arm_name}")

    u_pb = RC.exact_finite_float(node.get("useful_and_covered_rate_participant_balanced"), lo=0.0, hi=1.0)
    f_pb = RC.exact_finite_float(node.get("finite_interval_availability_participant_balanced"), lo=0.0, hi=1.0)
    j_pb = RC.exact_finite_float(node.get("formal_joint_coverage_participant_balanced"), lo=0.0, hi=1.0)
    if None in (u_pb, f_pb, j_pb):
        ck.problems.append(f"impossible_intersection:missing_pb:arms/{arm_name}")
    else:
        pb_lo = max(0.0, j_pb + f_pb - 1.0)
        pb_hi = min(j_pb, f_pb)
        if u_pb < pb_lo - 1e-9 or u_pb > pb_hi + 1e-9:
            ck.problems.append(f"impossible_intersection:pb_frechet_violated:arms/{arm_name}")
        if joint is not None and u_pb > joint + 1e-12:
            ck.problems.append(f"impossible_intersection:pb_useful_gt_joint:arms/{arm_name}")


def _validate_comparison_node(ck: SC.Checker, cnode: Any, label: str) -> None:
    if not isinstance(cnode, dict):
        ck.problems.append(f"invalid_comparison:{label}")
        return
    mpa = cnode.get("matched_population_audit")
    if not isinstance(mpa, dict):
        ck.problems.append(f"missing_matched_population_audit:{label}")
    else:
        n_all = RC.exact_int(mpa.get("all_eligible_participants"), lo=1)
        n_com = RC.exact_int(mpa.get("common_finite_participants"), lo=0)
        n_co = RC.exact_int(mpa.get("candidate_only_refusal_participants"), lo=0)
        n_bo = RC.exact_int(mpa.get("baseline_only_refusal_participants"), lo=0)
        n_both = RC.exact_int(mpa.get("both_refused_participants"), lo=0)
        sel = RC.exact_bool(mpa.get("selective_refusal_flag"))
        stricter = RC.exact_bool(mpa.get("stricter_no_selective_refusal"))
        if None in (n_all, n_com, n_co, n_bo, n_both) or sel is None or stricter is None:
            ck.problems.append(f"bad_matched_population_audit:{label}")
        else:
            if (n_com + n_co + n_bo + n_both) != n_all:
                ck.problems.append(f"matched_population_count_mismatch:{label}")
            if sel != (n_co > 0) or stricter != (n_co == 0):
                ck.problems.append(f"selective_refusal_flag_mismatch:{label}")
            vc = RC.exact_int((cnode.get("width_ratio") or {}).get("valid_clusters"), lo=0)
            if vc is not None and vc != n_com:
                ck.problems.append(f"matched_ratio_cluster_mismatch:{label}")

    eia = cnode.get("efficiency_inference_audit")
    if (
        not isinstance(eia, dict)
        or eia.get("method_label") != "asymptotic_participant_cluster_percentile_bootstrap_not_exact_finite_sample"
        or eia.get("efficiency_evidence_tier") not in VALID_TIERS
    ):
        ck.problems.append(f"bad_efficiency_inference_audit:{label}")
    else:
        for m_key in ("width", "isc"):
            sub = eia.get(m_key)
            if not isinstance(sub, dict) or sub.get("tier") not in VALID_TIERS:
                ck.problems.append(f"bad_efficiency_inference_metric:{label}/{m_key}")
                continue
            np_cnt = RC.exact_int(sub.get("n_pairs"), lo=0)
            if np_cnt is not None and np_cnt > 0:
                if (
                    RC.exact_finite_float(sub.get("exact_sign_test_p_vs_1p0"), lo=0.0, hi=1.0) is None
                    or RC.exact_finite_float(sub.get("exact_sign_test_p_vs_0p85"), lo=0.0, hi=1.0) is None
                ):
                    ck.problems.append(f"missing_exact_sign_test:{label}/{m_key}")


def score(
    receipt: dict,
    allow_fixture: bool = False,
    *,
    provenance_path: str | Path | None = None,
    receipt_path: str | Path | None = None,
    sha256sums_path: str | Path | None = None,
) -> dict[str, Any]:
    from . import campaign_e22b as C22B
    from . import engine as E

    ck = SC.Checker()
    if not isinstance(receipt, dict):
        return {"status": "refused", "decision": "NO_GO_TECHNICAL", "problems": ["receipt_not_an_object"]}
    if RC.has_nonfinite(receipt):
        return {"status": "refused", "decision": "NO_GO_TECHNICAL", "problems": ["nonfinite_value_in_receipt"]}
    if receipt.get("contract_version") != RC.CONTRACT_VERSION:
        ck.problems.append("unsupported_contract_version")

    mode = ck.get(receipt, "mode")
    if mode != "organizer_mount" and not (allow_fixture and mode == "synthetic_fixture"):
        ck.problems.append("mode_not_scorable")
    if ck.get(receipt, "job_status") != "completed":
        ck.problems.append("job_not_completed")

    freeze_lf = hashlib.sha256((HERE / "FREEZE_E22B.md").read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if freeze_lf != PINNED_PROTOCOL_LF_SHA256:
        ck.problems.append("protocol_file_differs_from_pinned_preregistration")
    if receipt.get("protocol_lf_sha256") != PINNED_PROTOCOL_LF_SHA256:
        ck.problems.append("provenance_mismatch:protocol_lf_sha256")

    manifest = C22B.code_manifest()
    manifest_sha = manifest["sha256"]
    if receipt.get("code_sha256") != manifest_sha:
        ck.problems.append("provenance_mismatch:code_sha256")
    code_files = receipt.get("code_files")
    if not isinstance(code_files, dict) or code_files != manifest["files"]:
        ck.problems.append("provenance_mismatch:code_files")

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
    if mode == "organizer_mount":
        if provenance_path is None or receipt_path is None:
            ck.problems.append("missing_external_trusted_provenance")
        else:
            pres = RC.verify_trusted_provenance(
                receipt_path,
                receipt,
                provenance_path,
                expected_campaign="E22B",
                expected_protocol_lf_sha256=PINNED_PROTOCOL_LF_SHA256,
                expected_code_sha256=manifest_sha,
                expected_scorer_revision=SCORER_REVISION,
            )
            if not pres["verified"]:
                ck.problems.extend(pres["problems"])
            else:
                prov_verified = True
    elif provenance_path is not None:
        ck.problems.append("provenance_requires_organizer_mount_receipt_file")

    resolved_sums: Path | None = Path(sha256sums_path) if sha256sums_path is not None else None
    if resolved_sums is None and receipt_path is not None:
        cand_sums = Path(receipt_path).resolve().parent / "SHA256SUMS.txt"
        if cand_sums.exists() or mode == "organizer_mount":
            resolved_sums = cand_sums
    if resolved_sums is not None:
        ck.problems.extend(verify_sha256sums(resolved_sums, (C22B.REPORT, C22B.COVERAGE)))

    stages = ck.get(receipt, "stages")
    if not isinstance(stages, dict) or set(stages) != set(STAGES):
        ck.problems.append("stages_not_the_frozen_set")
    elif not isinstance(stages.get("E22B_assurance"), dict) or stages["E22B_assurance"].get("status") != "computed":
        ck.problems.append("E22B_assurance_stage_not_computed")

    e22b = ck.get(receipt, "E22B")
    if not isinstance(e22b, dict) or e22b.get("status") != "computed":
        ck.problems.append("E22B:not_computed")
        return {"status": "refused", "decision": "NO_GO_TECHNICAL", "problems": sorted(set(ck.problems))}

    a = e22b.get("analysis")
    if not isinstance(a, dict):
        ck.problems.append("missing:E22B/analysis")
        return {"status": "refused", "decision": "NO_GO_TECHNICAL", "problems": sorted(set(ck.problems))}

    sess_n = RC.exact_int(a.get("sessions"), lo=1)
    qry_n = RC.exact_int(a.get("queries"), lo=1)
    if sess_n is None or qry_n is None:
        ck.problems.append("sessions_or_queries_invalid")
    if RC.exact_bool(a.get("stage_a_query_key_parity")) is not True:
        ck.problems.append("stage_a_query_key_parity_false")

    if mode == "organizer_mount":
        if (sess_n, qry_n, a.get("query_key_sha256")) != (
            HISTORICAL_E16_SESSIONS,
            HISTORICAL_E16_QUERIES,
            HISTORICAL_E16_QUERY_SHA256,
        ):
            ck.problems.append("mounted_population_differs_from_pinned_e16_cohort")

    fcs = a.get("fold_commitments")
    if not isinstance(fcs, list) or not fcs or any(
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

    boot_node = a.get("bootstrap")
    if (
        not isinstance(boot_node, dict)
        or RC.exact_int(boot_node.get("boot"), lo=1) != C22B.BOOT
        or RC.exact_int(boot_node.get("seed")) != C22B.SEED
        or RC.exact_int(boot_node.get("holm_arms"), lo=1) != len(CANDIDATE_ARMS)
    ):
        ck.problems.append("bootstrap_config_mismatch")

    arms = a.get("arms")
    targets = set(E.TARGETS)
    if not isinstance(arms, dict) or set(arms.keys()) != set(ALL_ARMS):
        ck.problems.append("arms_not_the_frozen_set")
    else:
        for arm_name in ALL_ARMS:
            _validate_arm_node(ck, arms, arm_name, targets)

        # Finding 3.3 mounted E19 parity verification
        if mode == "organizer_mount":
            stored_pchk = a.get("incumbent_e19_parity_check")
            re_pchk = C22B.check_incumbent_e19_parity(
                arms["E19_INCUMBENT"],
                {"sessions": sess_n, "queries": qry_n, "query_key_sha256": a.get("query_key_sha256")},
                mounted=True,
            )
            if not re_pchk["passed"] or not isinstance(stored_pchk, dict) or stored_pchk.get("passed") is not True:
                ck.problems.append("incumbent_e19_mounted_parity_failed")

    # Finding 3.6 selection safety audit
    ssa = a.get("selection_safety_audit")
    if (
        not isinstance(ssa, dict)
        or not isinstance(ssa.get("m_eff_bounds"), dict)
        or RC.exact_int(ssa["m_eff_bounds"].get("single_policy_delta_0p10_min_m_eff")) != 9
        or RC.exact_int(ssa["m_eff_bounds"].get("two_policy_bonferroni_delta_0p05_min_m_eff")) != 19
        or RC.exact_int(ssa["m_eff_bounds"].get("historical_complete_required_min_m_eff")) != 17
        or RC.exact_bool(ssa.get("two_policy_bonferroni_feasible_all_folds")) is None
    ):
        ck.problems.append("selection_safety_audit_invalid")

    # Negative controls
    nc = a.get("negative_controls")
    if not isinstance(nc, dict):
        ck.problems.append("negative_control_failure:missing_negative_controls")
    else:
        nc_m8 = nc.get("NC_SMALL_M8_ABSTENTION")
        if not isinstance(nc_m8, dict):
            ck.problems.append("negative_control_failure:missing_m8_abstention")
        else:
            m8_g = RC.exact_int(nc_m8.get("effective_groups"), lo=1, hi=8)
            m8_inf = RC.exact_bool(nc_m8.get("is_infinite"))
            m8_pass = RC.exact_bool(nc_m8.get("passed"))
            try:
                m8_q = RC.decode_unbounded(nc_m8.get("q_tagged"))
            except ValueError:
                m8_q = None
            if m8_g is None or m8_inf is not True or m8_pass is not True or m8_q != math.inf:
                ck.problems.append("negative_control_failure:m8_abstention_bypassed")

        nc_causal = nc.get("NC_CAUSAL_PERTURBATION")
        if not isinstance(nc_causal, dict) or RC.exact_bool(nc_causal.get("passed")) is not True:
            ck.problems.append("negative_control_failure:causal_perturbation")
        else:
            sa = nc_causal.get("synthetic_audit")
            la = nc_causal.get("live_held_audit")
            if (
                not isinstance(sa, dict)
                or RC.exact_bool(sa.get("all_invariant")) is not True
                or not isinstance(la, dict)
                or RC.exact_bool(la.get("passed")) is not True
                or RC.exact_int(la.get("k_stop_diff"), lo=0) != 0
                or RC.exact_finite_float(la.get("pred_max_abs_diff"), lo=0.0, hi=0.0) is None
                or RC.exact_finite_float(la.get("half_width_max_abs_diff"), lo=0.0, hi=0.0) is None
            ):
                ck.problems.append("negative_control_failure:causal_perturbation_invariant_violated")

        nc_inv = nc.get("NC_INVERTED_TAIL_WEIGHTS")
        if not isinstance(nc_inv, dict) or RC.exact_bool(nc_inv.get("passed")) is None:
            ck.problems.append("negative_control_failure:missing_inverted_tail_weights")

    # Comparisons vs E19 + Holm-Bonferroni + diagnostic prior-art comparisons
    cmps = a.get("comparisons_vs_e19")
    if not isinstance(cmps, dict) or set(cmps.keys()) != {"C1_LAGRANGIAN_TAIL_BOX", "C2_ADAPTIVE_TAIL_ASSURED", "NC_INVERTED_TAIL_WEIGHTS"}:
        ck.problems.append("missing_or_invalid_comparisons_vs_e19")
    else:
        for lbl, cnode in cmps.items():
            _validate_comparison_node(ck, cnode, lbl)
        raw_pairs: list[tuple[str, float]] = []
        for arm_name in CANDIDATE_ARMS:
            cnode = cmps.get(arm_name) or {}
            p_raw = RC.exact_finite_float(cnode.get("p_arm_raw"), lo=0.0, hi=1.0)
            p_holm = RC.exact_finite_float(cnode.get("p_arm_holm"), lo=0.0, hi=1.0)
            h_rej = RC.exact_bool(cnode.get("holm_rejected"))
            if None in (p_raw, p_holm) or h_rej is None:
                ck.problems.append(f"invalid_holm_fields:{arm_name}")
            else:
                raw_pairs.append((arm_name, p_raw))
        if len(raw_pairs) == 2:
            raw_pairs.sort(key=lambda kv: kv[1])
            (a0, p0), (a1, p1) = raw_pairs
            exp0 = min(1.0, 2.0 * p0)
            exp1 = min(1.0, max(exp0, p1))
            for arm_name, exp_h in ((a0, exp0), (a1, exp1)):
                cnode = cmps[arm_name]
                if abs(float(cnode["p_arm_holm"]) - exp_h) > 1e-12 or cnode["holm_rejected"] != (exp_h < 0.05):
                    ck.problems.append(f"holm_bonferroni_mismatch:{arm_name}")

        if isinstance(arms, dict) and set(arms.keys()) == set(ALL_ARMS):
            e19_w = RC.exact_finite_float(arms["E19_INCUMBENT"].get("worst_modality_cov"), lo=0.0, hi=1.0)
            for arm_name in CANDIDATE_ARMS:
                cnode = cmps.get(arm_name) or {}
                adv = cnode.get("advancement_checks")
                if not isinstance(adv, dict):
                    ck.problems.append(f"missing_advancement_checks:{arm_name}")
                    continue
                s = arms[arm_name]
                ci_lo = RC.exact_finite_float((s.get("ci95") or [None])[0], lo=0.0, hi=1.0)
                fin_av = RC.exact_finite_float(s.get("finite_availability"), lo=0.0, hi=1.0)
                min_m = RC.exact_int(s.get("min_m_eff"), lo=0)
                w_mod = RC.exact_finite_float(s.get("worst_modality_cov"), lo=0.0, hi=1.0)
                w_rat = RC.exact_finite_float((cnode.get("width_ratio") or {}).get("ratio"), lo=0.0)
                i_rat = RC.exact_finite_float((cnode.get("isc_ratio") or {}).get("ratio"), lo=0.0)
                no_sel_ref = RC.exact_bool(((cnode.get("matched_population_audit") or {}).get("stricter_no_selective_refusal")))
                exp_val = bool(ci_lo is not None and ci_lo >= 0.85)
                exp_fin = bool(fin_av is not None and fin_av >= 0.70)
                exp_meff = bool(min_m is not None and min_m >= 9)
                exp_mod = bool(w_mod is not None and e19_w is not None and w_mod >= e19_w - 0.02 - 1e-12)
                exp_eff = bool((w_rat is not None and w_rat <= 0.85) or (i_rat is not None and i_rat <= 0.85))
                exp_holm = bool(cnode.get("holm_rejected") is True)
                exp_sel = bool(no_sel_ref is True)
                exp_nc = bool((nc or {}).get("NC_INVERTED_TAIL_WEIGHTS", {}).get("passed", False)) if arm_name == "C1_LAGRANGIAN_TAIL_BOX" else True
                exp_all = bool(exp_val and exp_fin and exp_meff and exp_mod and exp_eff and exp_holm and exp_sel and exp_nc)
                if adv.get("passed_all") is not exp_all:
                    ck.problems.append(f"advancement_checks_mismatch:{arm_name}")
                if exp_all and arm_name == "C1_LAGRANGIAN_TAIL_BOX" and not exp_nc:
                    ck.problems.append("negative_control_failure:nc_inverted_not_beaten")

    diag_cmp = a.get("diagnostic_prior_art_comparisons")
    if not isinstance(diag_cmp, dict) or set(diag_cmp.keys()) != {"B_SIMPLE_QUANTILE_BOX_vs_E19", "C1_vs_B_SIMPLE_QUANTILE_BOX"}:
        ck.problems.append("missing_or_invalid_diagnostic_prior_art_comparisons")
    else:
        for lbl, dnode in diag_cmp.items():
            _validate_comparison_node(ck, dnode, lbl)
            if isinstance(dnode, dict) and (
                RC.exact_bool(dnode.get("outside_primary_holm_family")) is not True or dnode.get("p_arm_holm") is not None
            ):
                ck.problems.append(f"diagnostic_comparator_contaminated_holm:{lbl}")

    if ck.problems:
        return {"status": "refused", "decision": "NO_GO_TECHNICAL", "problems": sorted(set(ck.problems))}

    try:
        stored_derived = C22B.decide(a, mounted_provenance_verified=False, mode=mode)
    except (KeyError, TypeError, ValueError) as err:
        return {"status": "refused", "decision": "NO_GO_TECHNICAL", "problems": [f"labels_not_derivable:{type(err).__name__}"]}

    stored = e22b.get("decisions") or {}
    if stored.get("decision") not in VALID_DECISIONS:
        ck.problems.append("decision:invalid_stored_label")
    for k in ("decision", "selected_arm", "c1_passed", "c2_passed", "negative_controls_passed"):
        if stored.get(k) != stored_derived.get(k):
            ck.problems.append(f"{k}:stored_label_mismatch")
    if ck.problems:
        return {"status": "refused", "decision": "NO_GO_TECHNICAL", "problems": sorted(set(ck.problems))}

    final_dec = C22B.decide(a, mounted_provenance_verified=prov_verified, mode=mode)
    if (final_dec["c1_passed"] or final_dec["c2_passed"]) and not final_dec["negative_controls_passed"]:
        return {
            "status": "refused",
            "decision": "NO_GO_TECHNICAL",
            "problems": ["negative_control_failure:cannot_advance_with_failed_nc"],
        }

    return {
        "status": "scored",
        "scorer_revision": SCORER_REVISION,
        "contract_version": RC.CONTRACT_VERSION,
        "mode": mode,
        "trusted_provenance_verified": prov_verified,
        "sha256sums_verified": resolved_sums is not None,
        "eye_free_gate": "pass",
        "decision": final_dec["decision"],
        "selected_arm": final_dec["selected_arm"],
        "reason": final_dec["reason"],
        "c1_passed": final_dec["c1_passed"],
        "c2_passed": final_dec["c2_passed"],
        "negative_controls_passed": final_dec["negative_controls_passed"],
        "sessions": a["sessions"],
        "queries": a["queries"],
        "query_key_sha256": a.get("query_key_sha256"),
        "incumbent_e19_parity_check": a.get("incumbent_e19_parity_check"),
        "comparisons_vs_e19": a["comparisons_vs_e19"],
        "diagnostic_prior_art_comparisons": a["diagnostic_prior_art_comparisons"],
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("receipt", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--allow-fixture", action="store_true")
    p.add_argument("--provenance", type=Path)
    p.add_argument("--sha256sums", type=Path)
    args = p.parse_args(argv)
    try:
        decision = score(
            RC.strict_load_json(args.receipt),
            args.allow_fixture,
            provenance_path=args.provenance,
            receipt_path=args.receipt,
            sha256sums_path=args.sha256sums,
        )
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as err:
        decision = {"status": "refused", "decision": "NO_GO_TECHNICAL", "problems": [f"unreadable_receipt: {type(err).__name__}"]}
    text = json.dumps(decision, indent=2, allow_nan=False)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if decision["status"] == "scored" else 1


if __name__ == "__main__":
    sys.exit(main())
