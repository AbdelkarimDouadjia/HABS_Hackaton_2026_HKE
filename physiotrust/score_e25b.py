"""100% Fail-Closed Receipt & Decision Scorer for Campaign E25-B (`score_e25b/3`).

Enforces PZ-1 through PZ-3, P0-A through P0-H, and Priority Two non-MILP Holm gating:
  - Recomputes every advancement gate from raw validated receipt numbers.
  - Strictly gates validity on session_fraction_useful_ge80_ci95[0] >= 0.85 (refuses
    receipts claiming advancement on formal_ge80 alone).
  - Enforces SATURATED_AT_CMAX ordered extended threshold {"__physiotrust_saturated_finite__": True}
    and explicitly refuses legacy numeric {"__physiotrust_cmax__": ...} tags.
  - Enforces zero caps_budget_violations for any advancing arm.
  - Verifies exact int/float/bool types (rejects bool-as-int/float, NaN, inf).
  - Verifies all 6 negative controls, M=2 Holm arithmetic on width_ratio over
    PRIMARY_HOLM_ARMS = ("E25B_SIMPLE_QUANTILE_CAPPED", "LAGRANGIAN_CAPPED"),
    manifest, pinned FREEZE_E25B.md LF SHA-256, SHA256SUMS.txt, and provenance.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from . import receipt_contract as RC

SCORER_REVISION = "score_e25b/3"
FREEZE_PATH = Path(__file__).resolve().parent / "FREEZE_E25B.md"
PINNED_PROTOCOL_LF_SHA256 = hashlib.sha256(FREEZE_PATH.read_bytes().replace(b"\r\n", b"\n")).hexdigest()

PRIMARY_HOLM_ARMS = ("E25B_SIMPLE_QUANTILE_CAPPED", "LAGRANGIAN_CAPPED")
ALL_ARMS = (
    "E19_INCUMBENT",
    "B_SIMPLE_UNCAPPED",
    "EQUAL_COORD_CAPPED",
    "EQUAL_MOD_CAPPED",
    "E25B_SIMPLE_QUANTILE_CAPPED",
    "LAGRANGIAN_CAPPED",
    "E25B_MILP_CAPPED_NESTED",
    "SATURATION_MILP_CMAX",
    "NC_INVERTED_CAPPED",
)
VALID_CAL_STATES = {
    "FINITE_RANK_Q",
    "SATURATED_AT_CMAX",
    "REFUSED_ALL_INFEASIBLE_CAL",
    "REFUSED_INSUFFICIENT_M_EFF",
}


class _E25Checker:
    def __init__(self) -> None:
        self.problems: list[str] = []

    def require(self, cond: bool, code: str) -> None:
        if not cond and code not in self.problems:
            self.problems.append(code)


def _is_exact_int(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _is_exact_finite_float(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def verify_sha256sums(sums_path: Path, expected_files: tuple[str, ...]) -> list[str]:
    problems: list[str] = []
    if not sums_path.exists():
        return ["missing_sha256sums"]
    out_dir = sums_path.parent
    found: dict[str, str] = {}
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        parts = s.split()
        if len(parts) < 2:
            problems.append("malformed_sha256sums_line")
            continue
        found[parts[1]] = parts[0]
    for fn in expected_files:
        fp = out_dir / fn
        if not fp.exists():
            problems.append(f"sha256sums_missing_file:{fn}")
            continue
        if fn not in found:
            problems.append(f"sha256sums_missing_entry:{fn}")
            continue
        if hashlib.sha256(fp.read_bytes()).hexdigest() != found[fn]:
            problems.append(f"sha256sums_digest_mismatch:{fn}")
    return problems


def _validate_fold_cal(ck: _E25Checker, arm_name: str, fold_records: Any) -> None:
    if not isinstance(fold_records, list) or not fold_records:
        ck.require(False, f"missing_fold_cal:{arm_name}")
        return
    for fc in fold_records:
        if not isinstance(fc, dict):
            ck.require(False, f"bad_fold_cal_entry:{arm_name}")
            return
        st = fc.get("cal_state")
        if st not in VALID_CAL_STATES:
            ck.require(False, f"invalid_cal_state:{arm_name}")
            return
        tag = fc.get("effective_threshold_tagged")
        is_inf = fc.get("is_infinite")
        if not isinstance(is_inf, bool):
            ck.require(False, f"invalid_is_infinite:{arm_name}")
            return
        if st in ("REFUSED_INSUFFICIENT_M_EFF", "REFUSED_ALL_INFEASIBLE_CAL"):
            ck.require(is_inf is True and isinstance(tag, dict) and tag.get("__physiotrust_unbounded__") == "+inf", f"refused_threshold_mismatch:{arm_name}")
        elif st == "SATURATED_AT_CMAX":
            ck.require(
                is_inf is False
                and fc.get("saturated_at_cmax") is True
                and isinstance(tag, dict)
                and tag.get("__physiotrust_saturated_finite__") is True
                and "__physiotrust_cmax__" not in tag,
                f"saturated_cmax_tag_mismatch:{arm_name}",
            )
        elif st == "FINITE_RANK_Q":
            ck.require(is_inf is False and _is_exact_finite_float(tag), f"finite_rank_threshold_invalid:{arm_name}")


def _validate_arm_node(ck: _E25Checker, arms: dict[str, Any], arm_name: str, targets: tuple[str, ...]) -> None:
    nd = arms.get(arm_name)
    if not isinstance(nd, dict):
        ck.require(False, f"missing_arm:{arm_name}")
        return
    for ik in ("sessions", "participants", "queries", "min_m_eff", "eligible_observed_queries", "excluded_empty_req_queries", "excluded_all_missing_queries", "caps_budget_violations"):
        if not _is_exact_int(nd.get(ik)):
            ck.require(False, f"invalid_arm_int:{arm_name}/{ik}")
            return
    for fk in ("session_fraction_formal_ge80", "session_fraction_useful_ge80", "finite_availability", "worst_modality_cov", "formal_coverage", "useful_coverage"):
        if not _is_exact_finite_float(nd.get(fk)):
            ck.require(False, f"invalid_arm_float:{arm_name}/{fk}")
            return
    for ci_key in ("session_fraction_formal_ge80_ci95", "session_fraction_useful_ge80_ci95"):
        ci = nd.get(ci_key)
        if not isinstance(ci, list) or len(ci) != 2 or not all(_is_exact_finite_float(x) for x in ci):
            ck.require(False, f"invalid_arm_ci:{arm_name}/{ci_key}")
            return
    ck.require(float(nd["useful_coverage"]) <= float(nd["finite_availability"]) + 1e-9, f"useful_exceeds_finite:{arm_name}")
    _validate_fold_cal(ck, arm_name, nd.get("fold_cal_records"))
    decomp = nd.get("coordinate_failure_decomposition")
    if not isinstance(decomp, dict) or not set(targets).issubset(set(decomp.keys())):
        ck.require(False, f"missing_coord_decomp:{arm_name}")


def _validate_comparison_node(ck: _E25Checker, cmp_name: str, cmp_node: Any, *, require_holm_check: bool) -> None:
    if not isinstance(cmp_node, dict):
        ck.require(False, f"missing_comparison:{cmp_name}")
        return
    ck.require(cmp_node.get("primary_efficiency_endpoint") == "width_ratio", f"primary_endpoint_not_width_ratio:{cmp_name}")
    if require_holm_check:
        wp, w_rej = cmp_node.get("width_p_holm"), cmp_node.get("width_holm_rejected")
        p_arm_h, h_rej = cmp_node.get("p_arm_holm"), cmp_node.get("holm_rejected")
        if not _is_exact_finite_float(wp) or not isinstance(w_rej, bool) or not _is_exact_finite_float(p_arm_h) or not isinstance(h_rej, bool):
            ck.require(False, f"invalid_width_holm_types:{cmp_name}")
        else:
            ck.require(abs(float(p_arm_h) - float(wp)) <= 1e-12, f"holm_p_cross_borrowed:{cmp_name}")
            ck.require(h_rej == w_rej and w_rej == (float(wp) < 0.05), f"width_holm_rejected_mismatch:{cmp_name}")
    for key_m, fields in (
        ("matched_population_audit", ("all_eligible_participants", "common_finite_participants", "candidate_only_refusal_participants", "baseline_only_refusal_participants", "both_refused_participants")),
        ("query_level_matched_audit", ("all_eligible_query_keys_count", "common_finite_query_keys_count", "candidate_only_unavailable_queries", "baseline_only_unavailable_queries", "both_unavailable_queries")),
    ):
        aud = cmp_node.get(key_m)
        if not isinstance(aud, dict):
            ck.require(False, f"missing_{key_m}:{cmp_name}")
            return
        for ik in fields:
            if not _is_exact_int(aud.get(ik)):
                ck.require(False, f"invalid_{key_m}_int:{cmp_name}/{ik}")
                return
        tot = sum(int(aud[f]) for f in fields[1:])
        ck.require(tot == int(aud[fields[0]]), f"{key_m}_partition_mismatch:{cmp_name}")


def _recompute_advancement_checks(
    arm_node: dict[str, Any], cmp_node: dict[str, Any], *,
    e19_worst: float, recomputed_w_holm: float, nc_inv_node: dict[str, Any], nc_inv_passed: bool,
    simple_gate: bool = False,
) -> dict[str, bool]:
    """P0-E: Strictly gates validity on session_fraction_useful_ge80_ci95[0] >= 0.85!"""
    useful_ci_lo = float(arm_node["session_fraction_useful_ge80_ci95"][0])
    w_ratio = cmp_node.get("width_ratio", {}).get("ratio")
    arm_wid = arm_node.get("wid")
    nc_inv_wid = nc_inv_node.get("wid")
    mpa = cmp_node["matched_population_audit"]
    qma = cmp_node["query_level_matched_audit"]
    if _is_exact_finite_float(arm_wid) and _is_exact_finite_float(nc_inv_wid):
        nc_beat = bool((float(arm_wid) < float(nc_inv_wid)) or (float(arm_node["useful_coverage"]) > float(nc_inv_node["useful_coverage"]) + 0.05))
    elif _is_exact_finite_float(arm_wid) and nc_inv_wid is None:
        nc_beat = True
    else:
        nc_beat = bool(nc_inv_passed)
    checks = {
        "useful_validity_ci_lo_ge_0p85": bool(useful_ci_lo >= 0.85),
        "finite_availability_ge_0p70": bool(float(arm_node["finite_availability"]) >= 0.70),
        "min_m_eff_ge_9": bool(int(arm_node["min_m_eff"]) >= 9),
        "worst_modality_parity": bool(float(arm_node["worst_modality_cov"]) >= e19_worst - 0.02),
        "width_margin_le_0p85": bool(_is_exact_finite_float(w_ratio) and float(w_ratio) <= 0.85),
        "width_holm_significant": bool(recomputed_w_holm < 0.05),
        "stricter_no_selective_refusal": bool(int(mpa["candidate_only_refusal_participants"]) == 0),
        "query_no_selective_refusal": bool(int(qma["candidate_only_unavailable_queries"]) == 0),
        "zero_caps_budget_violations": bool(int(arm_node["caps_budget_violations"]) == 0),
        "nc_inverted_beaten": bool(nc_beat),
        "query_key_sets_exactly_equal": bool(qma.get("query_key_sets_exactly_equal") is True
                                             and _is_exact_int(qma.get("query_key_symmetric_difference_count"))
                                             and int(qma["query_key_symmetric_difference_count"]) == 0),
        "not_wider_than_valid_simple_comparator": bool(simple_gate),
    }
    checks["passed_all"] = all(checks.values())
    return checks


def _recompute_simple_gate(arm_name: str, arms: dict[str, Any], amendment: Any, e19_worst: float) -> bool:
    """R3: recompute simple-comparator validity from arm nodes; ratios come from the stored comparisons."""
    from . import campaign_e25b as C25B

    if not isinstance(amendment, dict) or not isinstance(amendment.get("comparisons"), dict):
        return False
    cmps = amendment["comparisons"]
    expected = {f"{p}__vs__{s}" for p in C25B.PRIMARY_HOLM_ARMS for s in C25B.SIMPLE_COMPARATOR_ARMS}
    if set(cmps) != expected:
        return False
    for node in cmps.values():  # exact types; key equality must hold for every simple comparison
        if not isinstance(node, dict) or not isinstance(node.get("width_ratio"), dict):
            return False
        r = node["width_ratio"].get("ratio")
        if r is not None and not _is_exact_finite_float(r):
            return False
        qa = node.get("query_level_matched_audit")
        if not isinstance(qa, dict) or qa.get("query_key_sets_exactly_equal") is not True or qa.get("query_key_symmetric_difference_count") != 0:
            return False
    try:
        valid = {s: C25B.simple_comparator_valid(arms[s], e19_worst) for s in C25B.SIMPLE_COMPARATOR_ARMS}
        if amendment.get("simple_comparator_valid") != valid:
            return False
        return C25B.not_wider_than_valid_simple(arm_name, cmps, valid)
    except (KeyError, TypeError, ValueError):
        return False


def score(
    receipt: dict,
    allow_fixture: bool = False,
    *,
    provenance_path: str | Path | None = None,
    receipt_path: str | Path | None = None,
    sha256sums_path: str | Path | None = None,
) -> dict[str, Any]:
    from . import campaign_e25b as C25B
    from . import engine as E

    ck = _E25Checker()
    if not isinstance(receipt, dict):
        return {"status": "refused", "decision": "NO_GO_TECHNICAL", "problems": ["receipt_not_an_object"]}
    if RC.has_nonfinite(receipt):
        return {"status": "refused", "decision": "NO_GO_TECHNICAL", "problems": ["nonfinite_value_in_receipt"]}

    ck.require(receipt.get("campaign") == "E25B", "wrong_campaign")
    ck.require(receipt.get("job_status") == "completed", "job_not_completed")
    ck.require(receipt.get("contract_version") == RC.CONTRACT_VERSION, "wrong_contract_version")
    ck.require(receipt.get("provenance_version") == RC.PROVENANCE_VERSION, "wrong_provenance_version")

    mode = receipt.get("mode")
    ck.require(mode in ("organizer_mount", "synthetic_fixture"), "invalid_mode")
    if mode == "synthetic_fixture":
        ck.require(bool(allow_fixture), "fixture_not_allowed")

    ck.require(receipt.get("protocol_lf_sha256") == PINNED_PROTOCOL_LF_SHA256, "protocol_lf_sha256_mismatch")
    expected_manifest = C25B.code_manifest()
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

    if mode == "organizer_mount":
        # R3: the scored dict must be the exact on-disk receipt, and SHA256SUMS is mandatory.
        if receipt_path is None or sha256sums_path is None:
            ck.require(False, "mounted_requires_receipt_path_and_sha256sums")
        else:
            try:
                ck.require(RC.strict_load_json(Path(receipt_path)) == receipt, "receipt_dict_differs_from_receipt_file")
            except (OSError, ValueError, TypeError):
                ck.require(False, "receipt_file_unreadable")
    if sha256sums_path is not None:
        ck.problems.extend(verify_sha256sums(Path(sha256sums_path), (C25B.REPORT, C25B.COVERAGE)))

    e25 = receipt.get("E25B", {})
    analysis = e25.get("analysis", {}) if isinstance(e25, dict) else {}
    if not isinstance(analysis, dict):
        ck.require(False, "missing_e25b_analysis")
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
    req_ncs = (
        "NC_INVERTED_CAPPED",
        "NC_CAUSAL_PERTURBATION",
        "NC_SMALL_M8_ABSTENTION",
        "NC_CAL_SELECTION_LEAKAGE",
        "NC_FUTURE_MASK_INVARIANCE",
        "NC_OUTER_CAL_PERTURBATION_FIT_INVARIANCE",
    )
    for nc_name in req_ncs:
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
            nc_inv_node = arms["NC_INVERTED_CAPPED"]
            nc_inv_ok = bool(ncs["NC_INVERTED_CAPPED"]["passed"])
            for arm_name in PRIMARY_HOLM_ARMS:
                recomp = _recompute_advancement_checks(
                    arms[arm_name], cmps[arm_name],
                    e19_worst=e19_worst, recomputed_w_holm=recomputed_holm[arm_name],
                    nc_inv_node=nc_inv_node, nc_inv_passed=nc_inv_ok,
                    simple_gate=_recompute_simple_gate(arm_name, arms, analysis.get("simple_comparator_amendment"), e19_worst),
                )
                stored_adv = cmps[arm_name].get("advancement_checks", {})
                if not isinstance(stored_adv, dict) or any(stored_adv.get(k) is not v for k, v in recomp.items()):
                    ck.require(False, f"stored_advancement_checks_contradiction:{arm_name}")
                if recomp["passed_all"]:
                    recomputed_advancing.append(arm_name)

    if mode == "organizer_mount":
        if provenance_path is None or receipt_path is None:
            ck.require(False, "missing_external_provenance")
        else:
            # R3-W4: the R2 call passed a loaded dict positionally plus a non-existent keyword and raised TypeError.
            pres = RC.verify_trusted_provenance(
                receipt_path, receipt, provenance_path,
                expected_campaign="E25B", expected_protocol_lf_sha256=PINNED_PROTOCOL_LF_SHA256,
                expected_code_sha256=expected_manifest["sha256"], expected_scorer_revision=SCORER_REVISION,
            )
            if not pres["verified"]:
                ck.problems.extend(pres["problems"])

    if ck.problems:
        return {"status": "refused", "decision": "NO_GO_TECHNICAL", "problems": ck.problems, "scorer_revision": SCORER_REVISION}

    recomp_selected = min(recomputed_advancing, key=lambda a: float(cmps[a]["width_ratio"]["ratio"])) if recomputed_advancing else "E19_INCUMBENT"
    recomp_dec = ("PROMOTE_TO_CHAMPION" if mode == "organizer_mount" else "PROVISIONALLY_STRONG_LOCAL_ONLY") if recomputed_advancing else "NEGATIVE_RESULT"
    stored_dec = e25.get("decision", {})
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
    p = argparse.ArgumentParser(description="100% Fail-Closed Scorer for Campaign E25-B")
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
