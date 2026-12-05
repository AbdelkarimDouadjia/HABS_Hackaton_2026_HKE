"""Mechanical fail-closed scorer for Campaign E20 (FREEZE_E20.md).

    python -m physiotrust.score_e20 <physiotrust_e20_study.json> [--out decision.json] [--allow-fixture]

Validates mode, completion, pinned protocol LF hash + code hash, zero eye-access violations,
Stage 0 pass, minimum mounted support (150 participants, 200 videos), crossed contrasts,
and re-derives decisions with zero repair.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from . import receipt_contract as RC
from . import score_cloud as SC

HERE = Path(__file__).resolve().parent
PINNED_PROTOCOL_LF_SHA256 = "40afefbbdcaf995c317dc472cf81471159772d539d2f9bbdc148a9ade190a689"
PINNED_PROTOCOL_CRLF_SHA256 = "2e221168f6fc5632f864c3340f2cb52bfa17ff6511dc478069cf53a634bc5512"
EXPECTED_ARMS = {"T0", "T1", "T2", "T3", "T3_SURR"}
STAGES = ("E20_temporal",)
EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()
SCORER_REVISION = "score_e20/1"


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
    from . import campaign_e20 as C20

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

    freeze_lf = hashlib.sha256((HERE / "FREEZE_E20.md").read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if freeze_lf != PINNED_PROTOCOL_LF_SHA256:
        ck.problems.append("protocol_file_differs_from_pinned_preregistration")
    if receipt.get("protocol_lf_sha256") != PINNED_PROTOCOL_LF_SHA256:
        ck.problems.append("provenance_mismatch:protocol_lf_sha256")
    manifest_sha = C20.code_manifest()["sha256"]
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
                expected_campaign="E20",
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
    elif not isinstance(stages.get("E20_temporal"), dict) or stages["E20_temporal"].get("status") != "computed":
        ck.problems.append("E20_temporal_stage_not_computed")

    e20 = ck.get(receipt, "E20")
    if not isinstance(e20, dict) or e20.get("status") != "computed":
        ck.problems.append("E20:not_computed")
        return {"status": "refused", "problems": sorted(set(ck.problems))}

    a = e20.get("analysis") or {}
    st0 = ck.find(a, "stage0")
    if not isinstance(st0, dict) or st0.get("stage0_passed") is not True:
        ck.problems.append("stage0_not_passed")
    elif RC.exact_int(st0.get("eye_access_violations")) != 0:
        ck.problems.append("stage0_eye_access_violations_nonzero")

    prim = ck.find(a, "primary_person_disjoint_5fold")
    n_p = ck.count(a, "primary_person_disjoint_5fold", "n_participants")
    n_v = ck.count(a, "primary_person_disjoint_5fold", "n_videos")
    n_p_t3 = RC.exact_int(ck.get(a, "primary_person_disjoint_5fold", "n_participants_valid_t3"), lo=0)
    n_v_t3 = RC.exact_int(ck.get(a, "primary_person_disjoint_5fold", "n_videos_valid_t3"), lo=0)
    if n_p_t3 is None or n_v_t3 is None:
        ck.problems.append("missing_or_invalid_valid_t3_support")
    n_pairs = ck.count(a, "primary_person_disjoint_5fold", "untied_fold_matched_pairs")
    if n_p is not None and n_p < 1:
        ck.problems.append("n_participants_must_be_positive")
    if n_v is not None and n_v < 1:
        ck.problems.append("n_videos_must_be_positive")
    if n_pairs is not None and n_pairs < 1:
        ck.problems.append("untied_fold_matched_pairs_must_be_positive")
    if mode == "organizer_mount":
        if n_p is not None and n_p < C20.MIN_PARTICIPANTS_MOUNTED:
            ck.problems.append("mounted_participants_below_150")
        if n_v is not None and n_v < C20.MIN_VIDEOS_MOUNTED:
            ck.problems.append("mounted_videos_below_200")
        if n_p_t3 is not None and n_p_t3 < C20.MIN_PARTICIPANTS_MOUNTED:
            ck.problems.append("mounted_participants_valid_t3_below_150")
        if n_v_t3 is not None and n_v_t3 < C20.MIN_VIDEOS_MOUNTED:
            ck.problems.append("mounted_videos_valid_t3_below_200")
        if isinstance(st0, dict):
            ep_cnt = RC.exact_int(st0.get("eligible_participants"))
            ev_cnt = RC.exact_int(st0.get("eligible_videos"))
            if ep_cnt is None or ep_cnt < C20.MIN_PARTICIPANTS_MOUNTED:
                ck.problems.append("stage0_participants_below_150")
            if ev_cnt is None or ev_cnt < C20.MIN_VIDEOS_MOUNTED:
                ck.problems.append("stage0_videos_below_200")

    arms = (prim or {}).get("arm_mean_concordance") if isinstance(prim, dict) else None
    if not isinstance(arms, dict) or set(arms.keys()) != EXPECTED_ARMS:
        ck.problems.append("altered_target_or_arm_mask")
    else:
        for arm_name in sorted(EXPECTED_ARMS):
            ck.number(a, "primary_person_disjoint_5fold", "arm_mean_concordance", arm_name, lo=0, hi=1)

    rep_policy = a.get("repeated_exposure_policy")
    rep_audit = a.get("repeated_exposure_audit")
    if (
        rep_policy not in {"first_exposure_only", "all_valid_exposures_unmerged"}
        or not isinstance(rep_audit, dict)
        or rep_audit.get("silent_averaging_performed") is not False
    ):
        ck.problems.append("altered_target_or_arm_mask")

    ck.number(a, "primary_person_disjoint_5fold", "contrasts", "T3_minus_T2", "mean", lo=-1, hi=1)
    ck.interval(a, "primary_person_disjoint_5fold", "contrasts", "T3_minus_T2", "ci95")
    ck.interval(a, "primary_person_disjoint_5fold", "contrasts", "T3_SURR_minus_T2", "ci95")
    ck.interval(a, "primary_person_disjoint_5fold", "contrasts", "paired_real_minus_surr_differential", "ci95")
    if ck.problems:
        return {"status": "refused", "problems": sorted(set(ck.problems))}

    try:
        derived = C20.decide(a)
    except (KeyError, TypeError, ValueError) as err:
        return {"status": "refused", "problems": [f"labels_not_derivable:{type(err).__name__}"]}

    stored = e20.get("decisions") or {}
    surr_ci = (prim.get("contrasts") or {}).get("T3_SURR_minus_T2", {}).get("ci95") or [None, None]
    if stored.get("primary_e20_status") == "t3_higher_order_supported" and surr_ci[0] is not None and surr_ci[0] > 0.0:
        ck.problems.append("surrogate_control_failed_positive")
    if derived.get("primary_e20_status") == "surrogate_control_missing":
        ck.problems.append("surrogate_control_missing")
    if stored.get("primary_e20_status") != derived.get("primary_e20_status"):
        ck.problems.append("primary_e20_status:stored_label_mismatch")
    if stored.get("decision_category") != derived.get("decision_category"):
        ck.problems.append("decision_category:stored_label_mismatch")
    if ck.problems:
        return {"status": "refused", "problems": sorted(set(ck.problems))}

    return {
        "status": "scored",
        "scorer_revision": SCORER_REVISION,
        "contract_version": RC.CONTRACT_VERSION,
        "mode": mode,
        "trusted_provenance_verified": prov_verified,
        "eye_free_gate": "pass",
        "primary_e20_status": derived["primary_e20_status"],
        "decision_category": derived["decision_category"],
        "n_participants": prim["n_participants"],
        "n_videos": prim["n_videos"],
        "n_participants_valid_t3": prim["n_participants_valid_t3"],
        "n_videos_valid_t3": prim["n_videos_valid_t3"],
        "untied_fold_matched_pairs": prim["untied_fold_matched_pairs"],
        "arm_mean_concordance": prim["arm_mean_concordance"],
        "T3_minus_T2": prim["contrasts"]["T3_minus_T2"],
        "T3_SURR_minus_T2": prim["contrasts"]["T3_SURR_minus_T2"],
        "paired_real_minus_surr_differential": prim["contrasts"]["paired_real_minus_surr_differential"],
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
