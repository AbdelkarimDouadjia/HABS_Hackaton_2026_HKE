"""Fail-Closed Scorer for Campaign E23-B (score_e23b/1).

Validates:
  - FREEZE_E23B.md LF SHA-256 and campaign_e23b.code_manifest() SHA-256 parity
  - Strict receipt_contract (exact int/bool/finite float, bounded tagged +inf)
  - Section 5.1 endpoint-consistent advancement (width_ratio <= 0.85 AND width_p_holm < 0.05;
    no cross-borrowing from ISC significance)
  - Section 5.2 query_level_matched_audit + participant matched_population_audit
  - Section 5.3 strict np.isfinite support accounting
  - Section 5.4 aggregate_e19_parity vs per_query_prediction_parity_available_in_mounted_e19_receipt=False
  - Section 5.5 distribution inference metrics & exact binomial sign tests
  - Section 5.6 + Sec 8-10 formal vs useful coverage separation & exact 1.0 failure decomposition
  - 4 negative controls + SHA256SUMS.txt + external trusted_provenance
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from . import receipt_contract as RC
from . import score_cloud as SC

SCORER_REVISION = "score_e23b/1"
PINNED_PROTOCOL_LF_SHA256 = "af5221b02cd17c202d28ccbd5db338760be3f7370983ab40cf02e83316e2d838"

PRIMARY_HOLM_ARMS = ("E23B_FIT_SELECTOR", "E23B_USEFUL_CERT")
ALL_ARMS = (
    "E19_INCUMBENT",
    "B_SIMPLE_QUANTILE_BOX",
    "C1_LAGRANGIAN_TAIL_BOX",
    "C2_ADAPTIVE_TAIL_ASSURED",
    "E23B_FIT_SELECTOR",
    "E23B_USEFUL_CERT",
    "NC_INVERTED_TAIL_WEIGHTS",
)
MODALITIES = ("EEG", "ECG", "EDA", "Respiration")


class _E23Checker(SC.Checker):
    def require(self, cond: bool, msg: str) -> None:
        if not cond:
            self.problems.append(msg)


def _is_exact_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_exact_finite_float(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def verify_sha256sums(sha_path: Path, required_files: tuple[str, ...]) -> list[str]:
    probs: list[str] = []
    if not sha_path.exists():
        return [f"missing_sha256sums:{sha_path.name}"]
    mapping: dict[str, str] = {}
    for line in sha_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            probs.append("malformed_sha256sums_line")
            continue
        digest, fname = parts[0].strip(), parts[1].strip()
        mapping[fname] = digest
    for req in required_files:
        if req not in mapping:
            probs.append(f"sha256sums_missing_entry:{req}")
            continue
        target = sha_path.parent / req
        if not target.exists():
            probs.append(f"sha256sums_missing_artifact:{req}")
            continue
        actual = hashlib.sha256(target.read_bytes()).hexdigest()
        if actual != mapping[req]:
            probs.append(f"sha256sums_mismatch:{req}")
    return probs


def _validate_arm_node(ck: SC.Checker, arms: dict[str, Any], arm_name: str, targets: tuple[str, ...]) -> None:
    node = arms.get(arm_name)
    if not isinstance(node, dict):
        ck.require(False, f"missing_arm:{arm_name}")
        return

    for k in (
        "session_fraction_formal_ge80",
        "session_fraction_useful_ge80",
        "session_fraction_ge80_rate",
        "finite_availability",
        "formal_coverage",
        "finite_coverage",
        "useful_coverage",
        "wmax_useful_event_rate",
        "wmax_infeasibility_rate",
        "cal_insufficient_rate",
        "worst_modality_cov",
        "mean_nominal_slots_consumed",
        "mean_usable_support",
        "useful_and_covered_rate",
        "formal_query_joint_coverage",
    ):
        if not _is_exact_finite_float(node.get(k)):
            ck.require(False, f"invalid_float:{arm_name}/{k}")

    # Section 5.6 + Sec 8-9: useful coverage can never exceed formal coverage or finite availability (+tol)
    if _is_exact_finite_float(node.get("useful_coverage")) and _is_exact_finite_float(node.get("finite_availability")):
        ck.require(
            float(node["useful_coverage"]) <= float(node["finite_availability"]) + 1e-9,
            f"useful_cov_exceeds_finite_availability:{arm_name}",
        )
    if _is_exact_finite_float(node.get("session_fraction_useful_ge80")) and _is_exact_finite_float(node.get("session_fraction_formal_ge80")):
        ck.require(
            float(node["session_fraction_useful_ge80"]) <= float(node["session_fraction_formal_ge80"]) + 1e-9,
            f"useful_ge80_exceeds_formal_ge80:{arm_name}",
        )

    sa = node.get("support_audit")
    if not isinstance(sa, dict):
        ck.require(False, f"missing_support_audit:{arm_name}")
    else:
        eff_i = sa.get("mean_effective_calibration_info")
        ck.require(
            _is_exact_finite_float(eff_i) and 0.0 <= float(eff_i) <= 1.0 + 1e-12,
            f"invalid_effective_calibration_info:{arm_name}",
        )
        ck.require(
            float(node.get("mean_usable_support", 99.0)) <= float(node.get("mean_nominal_slots_consumed", -1.0)) + 1e-9,
            f"usable_support_exceeds_nominal:{arm_name}",
        )

    if not _is_exact_int(node.get("min_m_eff")) or int(node["min_m_eff"]) < 0:
        ck.require(False, f"invalid_min_m_eff:{arm_name}")

    m_effs = node.get("cal_effective_participants_by_fold")
    f_cal = node.get("fold_cal_records")
    if not isinstance(m_effs, list) or not isinstance(f_cal, list) or len(m_effs) != len(f_cal) or not f_cal:
        ck.require(False, f"invalid_fold_cal:{arm_name}")
    else:
        for idx_f, fc in enumerate(f_cal):
            if not isinstance(fc, dict):
                ck.require(False, f"invalid_fold_cal_entry:{arm_name}/{idx_f}")
                continue
            m_eff = fc.get("m_eff")
            is_inf = fc.get("is_infinite")
            if not _is_exact_int(m_eff) or not isinstance(is_inf, bool):
                ck.require(False, f"invalid_fold_cal_types:{arm_name}/{idx_f}")
                continue
            if int(m_eff) < 9 and not is_inf:
                ck.require(False, f"uncalibrated_inf_bypass:{arm_name}/fold_{idx_f}/m_eff={m_eff}")
            try:
                q_dec = RC.decode_unbounded(fc.get("q_tagged"))
            except RC.ReceiptContractError:
                ck.require(False, f"invalid_q_tagged:{arm_name}/fold_{idx_f}")
                continue
            if is_inf and not math.isinf(q_dec):
                ck.require(False, f"infinite_flag_mismatch:{arm_name}/fold_{idx_f}")
            if not is_inf and (not math.isfinite(q_dec) or q_dec <= 0.0):
                ck.require(False, f"nonfinite_or_nonpos_q:{arm_name}/fold_{idx_f}")

    for sec, expected_keys in (
        ("coordinate_failure_decomposition", set(targets)),
        ("modality_failure_decomposition", set(MODALITIES)),
    ):
        dmap = node.get(sec)
        if not isinstance(dmap, dict) or set(dmap.keys()) != expected_keys:
            ck.require(False, f"invalid_decomposition_keys:{arm_name}/{sec}")
            continue
        for k_sub, sub in dmap.items():
            if not isinstance(sub, dict):
                ck.require(False, f"invalid_decomposition_node:{arm_name}/{sec}/{k_sub}")
                continue
            for rk in ("finite_target_rate", "natural_missing_rate", "useful_coverage_rate", "statistical_miscoverage_rate", "measurement_or_inf_abstention_rate"):
                if not _is_exact_finite_float(sub.get(rk)):
                    ck.require(False, f"invalid_decomp_float:{arm_name}/{sec}/{k_sub}/{rk}")
                    break
            else:
                if abs(float(sub["finite_target_rate"]) + float(sub["natural_missing_rate"]) - 1.0) > 1e-7:
                    ck.require(False, f"decomposition_missing_identity_violated:{arm_name}/{sec}/{k_sub}")
                if abs(float(sub["useful_coverage_rate"]) + float(sub["statistical_miscoverage_rate"]) + float(sub["measurement_or_inf_abstention_rate"]) - 1.0) > 1e-7:
                    ck.require(False, f"decomposition_coverage_identity_violated:{arm_name}/{sec}/{k_sub}")


def _validate_comparison_node(ck: SC.Checker, cmp_name: str, cmp_node: Any, *, require_holm_check: bool) -> None:
    if not isinstance(cmp_node, dict):
        ck.require(False, f"missing_comparison:{cmp_name}")
        return
    ck.require(cmp_node.get("primary_efficiency_endpoint") == "width_ratio", f"primary_endpoint_not_width_ratio:{cmp_name}")

    # Section 5.1: prevent cross-borrowing significance from ISC
    if require_holm_check:
        wp = cmp_node.get("width_p_holm")
        w_rej = cmp_node.get("width_holm_rejected")
        p_arm_h = cmp_node.get("p_arm_holm")
        h_rej = cmp_node.get("holm_rejected")
        if not _is_exact_finite_float(wp) or not isinstance(w_rej, bool) or not _is_exact_finite_float(p_arm_h) or not isinstance(h_rej, bool):
            ck.require(False, f"invalid_width_holm_types:{cmp_name}")
        else:
            ck.require(abs(float(p_arm_h) - float(wp)) <= 1e-12, f"holm_p_cross_borrowed_from_isc:{cmp_name}")
            ck.require(h_rej == w_rej, f"holm_rejected_cross_borrowed:{cmp_name}")
            ck.require(w_rej == (float(wp) < 0.05), f"width_holm_rejected_mismatch:{cmp_name}")

    mpa = cmp_node.get("matched_population_audit")
    if not isinstance(mpa, dict):
        ck.require(False, f"missing_matched_population_audit:{cmp_name}")
    else:
        for ik in ("all_eligible_participants", "common_finite_participants", "candidate_only_refusal_participants", "baseline_only_refusal_participants", "both_refused_participants"):
            if not _is_exact_int(mpa.get(ik)):
                ck.require(False, f"invalid_mpa_int:{cmp_name}/{ik}")
                return
        tot = int(mpa["common_finite_participants"]) + int(mpa["candidate_only_refusal_participants"]) + int(mpa["baseline_only_refusal_participants"]) + int(mpa["both_refused_participants"])
        ck.require(tot == int(mpa["all_eligible_participants"]), f"mpa_partition_sum_mismatch:{cmp_name}")
        ck.require(mpa.get("selective_refusal_flag") == (int(mpa["candidate_only_refusal_participants"]) > 0), f"selective_refusal_mismatch:{cmp_name}")
        ck.require(mpa.get("stricter_no_selective_refusal") == (int(mpa["candidate_only_refusal_participants"]) == 0), f"stricter_no_selective_refusal_mismatch:{cmp_name}")

    qma = cmp_node.get("query_level_matched_audit")
    if not isinstance(qma, dict):
        ck.require(False, f"missing_query_level_matched_audit:{cmp_name}")
    else:
        for ik in ("all_eligible_query_keys_count", "common_finite_query_keys_count", "candidate_only_unavailable_queries", "baseline_only_unavailable_queries", "both_unavailable_queries"):
            if not _is_exact_int(qma.get(ik)):
                ck.require(False, f"invalid_qma_int:{cmp_name}/{ik}")
                return
        qtot = int(qma["common_finite_query_keys_count"]) + int(qma["candidate_only_unavailable_queries"]) + int(qma["baseline_only_unavailable_queries"]) + int(qma["both_unavailable_queries"])
        ck.require(qtot == int(qma["all_eligible_query_keys_count"]), f"qma_partition_sum_mismatch:{cmp_name}")
        ck.require(qma.get("query_selective_refusal_flag") == (int(qma["candidate_only_unavailable_queries"]) > 0), f"query_selective_refusal_mismatch:{cmp_name}")

    eia = cmp_node.get("efficiency_inference_audit")
    if not isinstance(eia, dict):
        ck.require(False, f"missing_efficiency_inference_audit:{cmp_name}")
    else:
        ck.require(
            eia.get("method_label") == "asymptotic_participant_cluster_percentile_bootstrap_not_exact_finite_sample",
            f"missing_bootstrap_method_label:{cmp_name}",
        )
        for metric in ("width", "isc"):
            node = eia.get(metric)
            if not isinstance(node, dict):
                ck.require(False, f"missing_eia_metric:{cmp_name}/{metric}")
                continue
            for fn in ("exact_sign_test_p_vs_1p0", "exact_sign_test_p_vs_0p85"):
                if not _is_exact_finite_float(node.get(fn)):
                    ck.require(False, f"invalid_sign_test_p:{cmp_name}/{metric}/{fn}")


def score(
    receipt: dict,
    allow_fixture: bool = False,
    *,
    provenance_path: str | Path | None = None,
    receipt_path: str | Path | None = None,
    sha256sums_path: str | Path | None = None,
) -> dict[str, Any]:
    from . import campaign_e23b as C23B
    from . import engine as E

    ck = _E23Checker()
    if not isinstance(receipt, dict):
        return {"status": "refused", "decision": "NO_GO_TECHNICAL", "problems": ["receipt_not_an_object"]}
    if RC.has_nonfinite(receipt):
        return {"status": "refused", "decision": "NO_GO_TECHNICAL", "problems": ["nonfinite_value_in_receipt"]}

    ck.require(receipt.get("campaign") == "E23B", "wrong_campaign")
    ck.require(receipt.get("job_status") == "completed", "job_not_completed")
    ck.require(receipt.get("contract_version") == RC.CONTRACT_VERSION, "wrong_contract_version")
    ck.require(receipt.get("provenance_version") == RC.PROVENANCE_VERSION, "wrong_provenance_version")

    mode = receipt.get("mode")
    ck.require(mode in ("organizer_mount", "synthetic_fixture"), "invalid_mode")
    if mode == "synthetic_fixture":
        ck.require(bool(allow_fixture), "fixture_not_allowed")

    ck.require(receipt.get("protocol_lf_sha256") == PINNED_PROTOCOL_LF_SHA256, "protocol_lf_sha256_mismatch")
    expected_manifest = C23B.code_manifest()
    rec_manifest = receipt.get("code_manifest")
    if not isinstance(rec_manifest, dict) or rec_manifest.get("sha256") != expected_manifest["sha256"]:
        ck.require(False, "code_manifest_sha256_mismatch")

    ext = receipt.get("extraction", {})
    ck.require(isinstance(ext, dict) and _is_exact_int(ext.get("eye_access_violations")) and int(ext["eye_access_violations"]) == 0, "eye_access_violations_not_zero")
    excl = receipt.get("cohort_exclusion", {})
    if mode == "organizer_mount":
        from .raw import cohort_filter as CF
        ok_excl = (
            isinstance(excl, dict)
            and excl.get("policy") == CF.POLICY_ID
            and excl.get("source_metadata_sha256") == dict(CF.PINNED_TABLES)
            and excl.get("frozen_protection_proof_passed") is True
        )
    else:
        ok_excl = isinstance(excl, dict) and excl.get("fixture") is True
    ck.require(ok_excl, "cohort_exclusion_proof_failed")

    if sha256sums_path is not None:
        ck.problems.extend(verify_sha256sums(Path(sha256sums_path), (C23B.REPORT, C23B.COVERAGE)))

    e23 = receipt.get("E23B", {})
    analysis = e23.get("analysis", {}) if isinstance(e23, dict) else {}
    if not isinstance(analysis, dict):
        ck.require(False, "missing_e23b_analysis")
        return {"status": "refused", "decision": "NO_GO_TECHNICAL", "problems": ck.problems}

    ck.require(analysis.get("stage_a_query_key_parity") is True, "stage_a_query_key_parity_failed")
    ck.require(tuple(analysis.get("primary_holm_family", ())) == PRIMARY_HOLM_ARMS, "primary_holm_family_contaminated")

    parity = analysis.get("incumbent_e19_parity_check", {})
    ck.require(isinstance(parity, dict) and parity.get("per_query_prediction_parity_available_in_mounted_e19_receipt") is False, "e19_per_query_parity_flag_invalid")
    if mode == "organizer_mount":
        ck.require(parity.get("checked_against_mounted_reference") is True and parity.get("passed") is True, "mounted_e19_parity_check_failed")

    arms = analysis.get("arms", {})
    if not isinstance(arms, dict) or not set(ALL_ARMS).issubset(set(arms.keys())):
        ck.require(False, "missing_required_arms")
    else:
        for arm_name in ALL_ARMS:
            _validate_arm_node(ck, arms, arm_name, E.TARGETS)

    cmps = analysis.get("comparisons_vs_e19", {})
    if not isinstance(cmps, dict) or set(cmps.keys()) != set(PRIMARY_HOLM_ARMS):
        ck.require(False, "comparisons_vs_e19_keys_mismatch")
    else:
        for arm_name in PRIMARY_HOLM_ARMS:
            _validate_comparison_node(ck, arm_name, cmps[arm_name], require_holm_check=True)
            adv = cmps[arm_name].get("advancement_checks", {})
            if isinstance(adv, dict):
                expected_w_sig = bool(cmps[arm_name].get("width_holm_rejected"))
                expected_w_le = bool(cmps[arm_name].get("width_ratio", {}).get("ratio") is not None and float(cmps[arm_name]["width_ratio"]["ratio"]) <= 0.85)
                ck.require(adv.get("width_holm_significant") is expected_w_sig, f"advancement_width_holm_mismatch:{arm_name}")
                ck.require(adv.get("width_margin_le_0p85") is expected_w_le, f"advancement_width_margin_mismatch:{arm_name}")

        # Recompute Holm arithmetic strictly over width_p_raw
        ranked = sorted(PRIMARY_HOLM_ARMS, key=lambda a: float(cmps[a]["width_p_raw"]))
        prev_p = 0.0
        for rank, arm_name in enumerate(ranked):
            exp_p = min(1.0, max(prev_p, float(cmps[arm_name]["width_p_raw"]) * (len(PRIMARY_HOLM_ARMS) - rank)))
            prev_p = exp_p
            if abs(float(cmps[arm_name]["width_p_holm"]) - exp_p) > 1e-9:
                ck.require(False, f"holm_arithmetic_tampered:{arm_name}")

    diag = analysis.get("diagnostic_prior_art_comparisons", {})
    if not isinstance(diag, dict) or "B_SIMPLE_QUANTILE_BOX_vs_E19" not in diag or "E23B_FIT_SELECTOR_vs_B_SIMPLE_QUANTILE_BOX" not in diag:
        ck.require(False, "missing_diagnostic_prior_art_comparisons")
    else:
        for dk, dnode in diag.items():
            _validate_comparison_node(ck, dk, dnode, require_holm_check=False)

    ncs = analysis.get("negative_controls", {})
    for nc_name in ("NC_INVERTED_TAIL_WEIGHTS", "NC_CAUSAL_PERTURBATION", "NC_SMALL_M8_ABSTENTION", "NC_CAL_SELECTION_LEAKAGE"):
        if not isinstance(ncs.get(nc_name), dict) or ncs[nc_name].get("passed") is not True:
            ck.require(False, f"negative_control_failed:{nc_name}")
    ck.require(ncs.get("all_passed") is True, "negative_controls_all_passed_false")

    ssa = analysis.get("selection_safety_audit", {})
    if not isinstance(ssa, dict) or not isinstance(ssa.get("m_eff_bounds"), dict):
        ck.require(False, "missing_selection_safety_audit")
    else:
        mb = ssa["m_eff_bounds"]
        ck.require(mb.get("single_policy_delta_0p10_min_m_eff") == 9, "invalid_single_policy_m_eff_bound")
        ck.require(mb.get("two_policy_bonferroni_delta_0p05_min_m_eff") == 19, "invalid_two_policy_m_eff_bound")
        ck.require(mb.get("three_policy_bonferroni_delta_0p0333_min_m_eff") == 29, "invalid_three_policy_m_eff_bound")

    prov_problems: list[str] = []
    if mode == "organizer_mount":
        if provenance_path is None:
            ck.require(False, "missing_external_provenance")
        else:
            prov_doc = RC.strict_load_json(Path(provenance_path))
            rec_sha = hashlib.sha256(Path(receipt_path).read_bytes()).hexdigest() if receipt_path is not None else None
            prov_problems = RC.verify_trusted_provenance(
                prov_doc,
                expected_campaign="E23B",
                expected_protocol_lf_sha256=PINNED_PROTOCOL_LF_SHA256,
                expected_code_sha256=expected_manifest["sha256"],
                expected_scorer_revision=SCORER_REVISION,
                expected_receipt_sha256=rec_sha,
            )
            ck.problems.extend(prov_problems)

    if ck.problems:
        return {"status": "refused", "decision": "NO_GO_TECHNICAL", "problems": ck.problems, "scorer_revision": SCORER_REVISION}

    dec_obj = C23B.decide(analysis, mounted=(mode == "organizer_mount"))
    return {
        "status": "scored",
        "decision": dec_obj["decision"],
        "selected_arm": dec_obj["selected_arm"],
        "advancing_arms": dec_obj["advancing_arms"],
        "mode": mode,
        "scorer_revision": SCORER_REVISION,
        "protocol_lf_sha256": PINNED_PROTOCOL_LF_SHA256,
        "code_manifest_sha256": expected_manifest["sha256"],
        "problems": [],
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Fail-Closed Scorer for Campaign E23-B")
    p.add_argument("receipt")
    p.add_argument("--allow-fixture", action="store_true")
    p.add_argument("--provenance")
    p.add_argument("--sha256sums")
    p.add_argument("--out")
    args = p.parse_args()
    rpath = Path(args.receipt)
    receipt = RC.strict_load_json(rpath)
    res = score(
        receipt,
        allow_fixture=bool(args.allow_fixture),
        provenance_path=args.provenance,
        receipt_path=rpath,
        sha256sums_path=args.sha256sums,
    )
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    if res["status"] != "scored":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
