"""100% Fail-Closed Scorer for Campaign E24-B (score_e24b/1).

Recomputes EVERY gate (validity, finite_availability, min_m_eff, worst_modality,
selective refusal, endpoint-consistent Holm, count conservation, decision) directly
from validated numeric fields — NEVER trusting stored passed_all or decision fields.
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

SCORER_REVISION = "score_e24b/1"
PINNED_PROTOCOL_LF_SHA256 = "fa46bf5a5452eef3ae9560d1cb2545bbb7acfec91b5942ce09856963e58482cb"

PRIMARY_HOLM_ARMS = ("E24B_CAPPED_NESTED", "E24B_FIT_SELECTOR_CAPPED")
ALL_ARMS = (
    "E19_INCUMBENT",
    "B_SIMPLE_QUANTILE_BOX",
    "E24B_DISCARD_CAP",
    "E24B_SATURATION_CMAX",
    "E24B_CAPPED_NESTED",
    "E24B_FIT_SELECTOR_CAPPED",
    "NC_INVERTED_TAIL_WEIGHTS",
)
MODALITIES = ("EEG", "ECG", "EDA", "Respiration")


class _E24Checker(SC.Checker):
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
        mapping[parts[1].strip()] = parts[0].strip()
    for req in required_files:
        if req not in mapping:
            probs.append(f"sha256sums_missing_entry:{req}")
            continue
        target = sha_path.parent / req
        if not target.exists():
            probs.append(f"sha256sums_missing_artifact:{req}")
            continue
        if hashlib.sha256(target.read_bytes()).hexdigest() != mapping[req]:
            probs.append(f"sha256sums_mismatch:{req}")
    return probs


def _validate_arm_node(ck: _E24Checker, arms: dict[str, Any], arm_name: str, targets: tuple[str, ...]) -> None:
    node = arms.get(arm_name)
    if not isinstance(node, dict):
        ck.require(False, f"missing_arm:{arm_name}")
        return

    for k in (
        "session_fraction_formal_ge80",
        "session_fraction_useful_ge80",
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

    # P0 6.2: explicit participant-balanced vs query-pooled vs coordinate-balanced keys
    for agg_k in ("wid_participant_balanced", "wid_query_pooled", "wid_coordinate_balanced"):
        if agg_k not in node:
            ck.require(False, f"missing_aggregation_key:{arm_name}/{agg_k}")

    if _is_exact_finite_float(node.get("useful_coverage")) and _is_exact_finite_float(node.get("finite_availability")):
        ck.require(float(node["useful_coverage"]) <= float(node["finite_availability"]) + 1e-9, f"useful_cov_exceeds_finite_availability:{arm_name}")
    if _is_exact_finite_float(node.get("session_fraction_useful_ge80")) and _is_exact_finite_float(node.get("session_fraction_formal_ge80")):
        ck.require(float(node["session_fraction_useful_ge80"]) <= float(node["session_fraction_formal_ge80"]) + 1e-9, f"useful_ge80_exceeds_formal_ge80:{arm_name}")

    # Check CI95 consistency
    ci_f = node.get("session_fraction_formal_ge80_ci95")
    if not isinstance(ci_f, list) or len(ci_f) != 2 or not (_is_exact_finite_float(ci_f[0]) and _is_exact_finite_float(ci_f[1])):
        ck.require(False, f"invalid_ci95:{arm_name}")
    elif float(ci_f[0]) > float(ci_f[1]) + 1e-9:
        ck.require(False, f"inverted_ci95:{arm_name}")

    sa = node.get("support_audit")
    if not isinstance(sa, dict):
        ck.require(False, f"missing_support_audit:{arm_name}")
    else:
        eff_i = sa.get("mean_effective_calibration_info")
        ck.require(_is_exact_finite_float(eff_i) and 0.0 <= float(eff_i) <= 1.0 + 1e-12, f"invalid_effective_calibration_info:{arm_name}")
        ck.require(float(node.get("mean_usable_support", 99.0)) <= float(node.get("mean_nominal_slots_consumed", -1.0)) + 1e-9, f"usable_support_exceeds_nominal:{arm_name}")

    if not _is_exact_int(node.get("min_m_eff")) or int(node["min_m_eff"]) < 0:
        ck.require(False, f"invalid_min_m_eff:{arm_name}")

    m_effs = node.get("cal_effective_participants_by_fold")
    f_cal = node.get("fold_cal_records")
    if not isinstance(m_effs, list) or not isinstance(f_cal, list) or len(m_effs) != len(f_cal) or not f_cal:
        ck.require(False, f"invalid_fold_cal:{arm_name}")
    else:
        if int(node.get("min_m_eff", -1)) != min(int(x) for x in m_effs):
            ck.require(False, f"min_m_eff_mismatch:{arm_name}")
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

    for sec, exp_keys in (("coordinate_failure_decomposition", set(targets)), ("modality_failure_decomposition", set(MODALITIES))):
        dmap = node.get(sec)
        if not isinstance(dmap, dict) or set(dmap.keys()) != exp_keys:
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


def _validate_comparison_node(ck: _E24Checker, cmp_name: str, cmp_node: Any, *, require_holm_check: bool) -> None:
    if not isinstance(cmp_node, dict):
        ck.require(False, f"missing_comparison:{cmp_name}")
        return
    ck.require(cmp_node.get("primary_efficiency_endpoint") == "width_ratio", f"primary_endpoint_not_width_ratio:{cmp_name}")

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


def _recompute_advancement_checks(
    arm_node: dict[str, Any],
    cmp_node: dict[str, Any],
    *,
    e19_worst: float,
    recomputed_w_holm: float,
    nc_inv_wid: float | None,
    nc_inv_passed: bool,
) -> dict[str, bool]:
    """P0 6.3: Recompute EVERY advancement gate from raw validated numbers."""
    ci_lo = float(arm_node["session_fraction_formal_ge80_ci95"][0])
    w_ratio = cmp_node.get("width_ratio", {}).get("ratio")
    arm_wid = arm_node.get("wid")
    mpa = cmp_node["matched_population_audit"]
    qma = cmp_node["query_level_matched_audit"]
    nc_beat = (float(arm_wid) < float(nc_inv_wid)) if (_is_exact_finite_float(arm_wid) and _is_exact_finite_float(nc_inv_wid)) else bool(nc_inv_passed)
    checks = {
        "validity_ci_lo_ge_0p85": bool(ci_lo >= 0.85),
        "finite_availability_ge_0p70": bool(float(arm_node["finite_availability"]) >= 0.70),
        "min_m_eff_ge_9": bool(int(arm_node["min_m_eff"]) >= 9),
        "worst_modality_parity": bool(float(arm_node["worst_modality_cov"]) >= e19_worst - 0.02),
        "width_margin_le_0p85": bool(_is_exact_finite_float(w_ratio) and float(w_ratio) <= 0.85),
        "width_holm_significant": bool(recomputed_w_holm < 0.05),
        "stricter_no_selective_refusal": bool(int(mpa["candidate_only_refusal_participants"]) == 0),
        "query_no_selective_refusal": bool(int(qma["candidate_only_unavailable_queries"]) == 0),
        "nc_inverted_beaten": bool(nc_beat),
    }
    checks["passed_all"] = all(checks.values())
    return checks


def score(
    receipt: dict,
    allow_fixture: bool = False,
    *,
    provenance_path: str | Path | None = None,
    receipt_path: str | Path | None = None,
    sha256sums_path: str | Path | None = None,
) -> dict[str, Any]:
    from . import campaign_e24b as C24B
    from . import engine as E

    ck = _E24Checker()
    if not isinstance(receipt, dict):
        return {"status": "refused", "decision": "NO_GO_TECHNICAL", "problems": ["receipt_not_an_object"]}
    if RC.has_nonfinite(receipt):
        return {"status": "refused", "decision": "NO_GO_TECHNICAL", "problems": ["nonfinite_value_in_receipt"]}

    ck.require(receipt.get("campaign") == "E24B", "wrong_campaign")
    ck.require(receipt.get("job_status") == "completed", "job_not_completed")
    ck.require(receipt.get("contract_version") == RC.CONTRACT_VERSION, "wrong_contract_version")
    ck.require(receipt.get("provenance_version") == RC.PROVENANCE_VERSION, "wrong_provenance_version")

    mode = receipt.get("mode")
    ck.require(mode in ("organizer_mount", "synthetic_fixture"), "invalid_mode")
    if mode == "synthetic_fixture":
        ck.require(bool(allow_fixture), "fixture_not_allowed")

    ck.require(receipt.get("protocol_lf_sha256") == PINNED_PROTOCOL_LF_SHA256, "protocol_lf_sha256_mismatch")
    expected_manifest = C24B.code_manifest()
    rec_manifest = receipt.get("code_manifest")
    if not isinstance(rec_manifest, dict) or rec_manifest.get("sha256") != expected_manifest["sha256"]:
        ck.require(False, "code_manifest_sha256_mismatch")

    ext = receipt.get("extraction", {})
    ck.require(isinstance(ext, dict) and _is_exact_int(ext.get("eye_access_violations")) and int(ext["eye_access_violations"]) == 0, "eye_access_violations_not_zero")
    excl = receipt.get("cohort_exclusion", {})
    if mode == "organizer_mount":
        from .raw import cohort_filter as CF
        ok_excl = isinstance(excl, dict) and excl.get("policy") == CF.POLICY_ID and excl.get("source_metadata_sha256") == dict(CF.PINNED_TABLES) and excl.get("frozen_protection_proof_passed") is True
    else:
        ok_excl = isinstance(excl, dict) and excl.get("fixture") is True
    ck.require(ok_excl, "cohort_exclusion_proof_failed")

    if sha256sums_path is not None:
        ck.problems.extend(verify_sha256sums(Path(sha256sums_path), (C24B.REPORT, C24B.COVERAGE)))

    e24 = receipt.get("E24B", {})
    analysis = e24.get("analysis", {}) if isinstance(e24, dict) else {}
    if not isinstance(analysis, dict):
        ck.require(False, "missing_e24b_analysis")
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

    ncs = analysis.get("negative_controls", {})
    for nc_name in ("NC_INVERTED_TAIL_WEIGHTS", "NC_CAUSAL_PERTURBATION", "NC_SMALL_M8_ABSTENTION", "NC_CAL_SELECTION_LEAKAGE", "NC_FUTURE_MASK_INVARIANCE"):
        if not isinstance(ncs.get(nc_name), dict) or ncs[nc_name].get("passed") is not True:
            ck.require(False, f"negative_control_failed:{nc_name}")
    ck.require(ncs.get("all_passed") is True, "negative_controls_all_passed_false")

    cmps = analysis.get("comparisons_vs_e19", {})
    recomputed_advancing: list[str] = []
    if not isinstance(cmps, dict) or set(cmps.keys()) != set(PRIMARY_HOLM_ARMS):
        ck.require(False, "comparisons_vs_e19_keys_mismatch")
    elif isinstance(arms, dict) and set(ALL_ARMS).issubset(set(arms.keys())):
        for arm_name in PRIMARY_HOLM_ARMS:
            _validate_comparison_node(ck, arm_name, cmps[arm_name], require_holm_check=True)
        if all(isinstance(cmps.get(a), dict) and _is_exact_finite_float(cmps[a].get("width_p_raw")) for a in PRIMARY_HOLM_ARMS):
            ranked = sorted(PRIMARY_HOLM_ARMS, key=lambda a: float(cmps[a]["width_p_raw"]))
            prev_p = 0.0
            recomputed_holm: dict[str, float] = {}
            for rank, arm_name in enumerate(ranked):
                exp_p = min(1.0, max(prev_p, float(cmps[arm_name]["width_p_raw"]) * (len(PRIMARY_HOLM_ARMS) - rank)))
                prev_p = exp_p
                recomputed_holm[arm_name] = exp_p
                if abs(float(cmps[arm_name]["width_p_holm"]) - exp_p) > 1e-9:
                    ck.require(False, f"holm_arithmetic_tampered:{arm_name}")

            e19_worst = float(arms["E19_INCUMBENT"]["worst_modality_cov"])
            nc_inv_wid = arms["NC_INVERTED_TAIL_WEIGHTS"].get("wid")
            nc_inv_ok = bool(ncs["NC_INVERTED_TAIL_WEIGHTS"]["passed"])
            for arm_name in PRIMARY_HOLM_ARMS:
                recomp = _recompute_advancement_checks(
                    arms[arm_name], cmps[arm_name],
                    e19_worst=e19_worst, recomputed_w_holm=recomputed_holm[arm_name],
                    nc_inv_wid=nc_inv_wid, nc_inv_passed=nc_inv_ok,
                )
                stored_adv = cmps[arm_name].get("advancement_checks", {})
                if not isinstance(stored_adv, dict) or any(stored_adv.get(k) is not v for k, v in recomp.items()):
                    ck.require(False, f"stored_advancement_checks_contradiction:{arm_name}")
                if recomp["passed_all"]:
                    recomputed_advancing.append(arm_name)

    if mode == "organizer_mount":
        if provenance_path is None:
            ck.require(False, "missing_external_provenance")
        else:
            prov_doc = RC.strict_load_json(Path(provenance_path))
            rec_sha = hashlib.sha256(Path(receipt_path).read_bytes()).hexdigest() if receipt_path is not None else None
            ck.problems.extend(RC.verify_trusted_provenance(
                prov_doc, expected_campaign="E24B", expected_protocol_lf_sha256=PINNED_PROTOCOL_LF_SHA256,
                expected_code_sha256=expected_manifest["sha256"], expected_scorer_revision=SCORER_REVISION,
                expected_receipt_sha256=rec_sha,
            ))

    if ck.problems:
        return {"status": "refused", "decision": "NO_GO_TECHNICAL", "problems": ck.problems, "scorer_revision": SCORER_REVISION}

    # P0 6.3: Recompute decision independently AND verify stored decision matches
    recomp_selected = "E24B_CAPPED_NESTED" if "E24B_CAPPED_NESTED" in recomputed_advancing else (recomputed_advancing[0] if recomputed_advancing else "E19_INCUMBENT")
    recomp_dec = ("PROMOTE_TO_CHAMPION" if mode == "organizer_mount" else "PROVISIONALLY_STRONG_LOCAL_ONLY") if recomputed_advancing else "NEGATIVE_RESULT"
    stored_dec = e24.get("decision", {})
    if stored_dec.get("decision") != recomp_dec or stored_dec.get("selected_arm") != recomp_selected or receipt.get("decision") != recomp_dec:
        return {"status": "refused", "decision": "NO_GO_TECHNICAL", "problems": ["stored_decision_contradicts_recomputed_gates"], "scorer_revision": SCORER_REVISION}

    return {
        "status": "scored",
        "decision": recomp_dec,
        "selected_arm": recomp_selected,
        "advancing_arms": recomputed_advancing,
        "mode": mode,
        "scorer_revision": SCORER_REVISION,
        "protocol_lf_sha256": PINNED_PROTOCOL_LF_SHA256,
        "code_manifest_sha256": expected_manifest["sha256"],
        "problems": [],
    }


def main() -> None:
    p = argparse.ArgumentParser(description="100% Fail-Closed Scorer for Campaign E24-B")
    p.add_argument("receipt")
    p.add_argument("--allow-fixture", action="store_true")
    p.add_argument("--provenance")
    p.add_argument("--sha256sums")
    p.add_argument("--out")
    args = p.parse_args()
    rpath = Path(args.receipt)
    res = score(RC.strict_load_json(rpath), allow_fixture=bool(args.allow_fixture), provenance_path=args.provenance, receipt_path=rpath, sha256sums_path=args.sha256sums)
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    if res["status"] != "scored":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
