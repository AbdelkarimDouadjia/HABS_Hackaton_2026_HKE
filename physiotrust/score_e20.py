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

from . import score_cloud as SC

HERE = Path(__file__).resolve().parent
PINNED_PROTOCOL_LF_SHA256 = "40afefbbdcaf995c317dc472cf81471159772d539d2f9bbdc148a9ade190a689"
PINNED_PROTOCOL_CRLF_SHA256 = "2e221168f6fc5632f864c3340f2cb52bfa17ff6511dc478069cf53a634bc5512"


def score(receipt: dict, allow_fixture: bool = False) -> dict:
    from . import campaign_e20 as C20

    ck = SC.Checker()
    if not isinstance(receipt, dict):
        return {"status": "refused", "problems": ["receipt_not_an_object"]}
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
    if receipt.get("code_sha256") != C20.code_manifest()["sha256"]:
        ck.problems.append("provenance_mismatch:code_sha256")
    if not SC._zero(ck.get(receipt, "extraction", "eye_access_violations")):
        ck.problems.append("eye_access_violations_not_zero")

    e20 = ck.get(receipt, "E20")
    if not isinstance(e20, dict) or e20.get("status") != "computed":
        ck.problems.append("E20:not_computed")
        return {"status": "refused", "problems": sorted(set(ck.problems))}

    a = e20.get("analysis") or {}
    st0 = ck.find(a, "stage0")
    if not isinstance(st0, dict) or st0.get("stage0_passed") is not True:
        ck.problems.append("stage0_not_passed")

    prim = ck.find(a, "primary_person_disjoint_5fold")
    n_p = ck.count(a, "primary_person_disjoint_5fold", "n_participants")
    n_v = ck.count(a, "primary_person_disjoint_5fold", "n_videos")
    ck.count(a, "primary_person_disjoint_5fold", "untied_fold_matched_pairs")
    if mode == "organizer_mount":
        if n_p is not None and n_p < C20.MIN_PARTICIPANTS_MOUNTED:
            ck.problems.append("mounted_participants_below_150")
        if n_v is not None and n_v < C20.MIN_VIDEOS_MOUNTED:
            ck.problems.append("mounted_videos_below_200")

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
    if stored.get("primary_e20_status") != derived.get("primary_e20_status"):
        ck.problems.append("primary_e20_status:stored_label_mismatch")
    if ck.problems:
        return {"status": "refused", "problems": sorted(set(ck.problems))}

    return {
        "status": "scored",
        "mode": mode,
        "eye_free_gate": "pass",
        "primary_e20_status": derived["primary_e20_status"],
        "n_participants": prim["n_participants"],
        "n_videos": prim["n_videos"],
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
    args = p.parse_args(argv)
    try:
        decision = score(SC.load(args.receipt), args.allow_fixture)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as err:
        decision = {"status": "refused", "problems": [f"unreadable_receipt: {type(err).__name__}"]}
    text = json.dumps(decision, indent=2, allow_nan=False)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if decision["status"] == "scored" else 1


if __name__ == "__main__":
    sys.exit(main())
