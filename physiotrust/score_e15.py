"""Mechanical fail-closed scorer for the Campaign E15 receipt (FREEZE_E15.md).

    python -m physiotrust.score_e15 <physiotrust_e15_study.json> [--out decision.json] [--allow-fixture]

Validates mode, completion, provenance (pinned protocol hash and code fingerprint at this checkout), zero eye-access
violations, the frozen stage and the ten targets, and re-derives the H1-H4 labels from the stored statistics with the
campaign's frozen rules, refusing any mismatch. Never repairs a receipt.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from . import score_cloud as SC

HERE = Path(__file__).resolve().parent
# FREEZE_E15.md with amendments A1-A2 (pre-code hash 544385c4...)
PINNED_PROTOCOL_SHA256 = "60da536ee7a20c15cf52480e764da7bf0b9358eb8b605ee1edeb878ab004a91a"
STAGES = ("E15_individuality",)


def score(receipt: dict, allow_fixture: bool = False) -> dict:
    from . import campaign_e15 as C15
    ck = SC.Checker()
    if not isinstance(receipt, dict):
        return {"status": "refused", "problems": ["receipt_not_an_object"]}
    mode = ck.get(receipt, "mode")
    if mode != "organizer_mount" and not (allow_fixture and mode == "synthetic_fixture"):
        ck.problems.append("mode_not_scorable")
    if ck.get(receipt, "job_status") != "completed":
        ck.problems.append("job_not_completed")
    freeze = hashlib.sha256((HERE / "FREEZE_E15.md").read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if freeze != PINNED_PROTOCOL_SHA256:
        ck.problems.append("protocol_file_differs_from_pinned_preregistration")
    if receipt.get("protocol_sha256") != PINNED_PROTOCOL_SHA256:
        ck.problems.append("provenance_mismatch:protocol_sha256")
    if receipt.get("code_sha256") != C15.code_manifest()["sha256"]:
        ck.problems.append("provenance_mismatch:code_sha256")
    if not SC._zero(ck.get(receipt, "extraction", "eye_access_violations")):
        ck.problems.append("eye_access_violations_not_zero")
    stages = ck.get(receipt, "stages")
    if not isinstance(stages, dict) or set(stages) != set(STAGES):
        ck.problems.append("stages_not_the_frozen_set")
    e15 = ck.get(receipt, "E15")
    if not isinstance(e15, dict) or e15.get("status") != "computed":
        ck.problems.append("E15:not_computed")
        return {"status": "refused", "problems": sorted(set(ck.problems))}
    a = e15.get("analysis") or {}
    if set(a.get("targets") or {}) != set(C15.TARGETS):
        return {"status": "refused", "problems": sorted(set(ck.problems + ["analysis:targets_not_frozen"]))}
    for t in C15.TARGETS:
        for v in ("R", "R_plus"):
            ck.count(a["targets"][t][v], "people_both_days")
    if ck.problems:
        return {"status": "refused", "problems": sorted(set(ck.problems))}
    try:
        derived = C15.decide(a)
    except (KeyError, TypeError, ValueError) as err:
        return {"status": "refused", "problems": [f"labels_not_derivable:{type(err).__name__}"]}
    stored = e15.get("decisions") or {}
    for key in ("H1", "H2", "H3", "H4"):
        if stored.get(key) != derived[key]:
            ck.problems.append(f"{key}:stored_label_mismatch")
    if derived["H1"] == "insufficient":
        ck.problems.append("H1:insufficient_is_not_a_scored_outcome")
    if ck.problems:
        return {"status": "refused", "problems": sorted(set(ck.problems))}
    return {"status": "scored", "mode": mode, "eye_free_gate": "pass", "primary": {"hypothesis": "H1", "label": derived["H1"]},
            "H2": derived["H2"], "H3": derived["H3"], "H4": derived["H4"],
            "h1_passing_by_class": derived["h1_passing_by_class"], "H2_delta": a.get("H2_delta"),
            "interpretation": "explanatory repeated-measures analysis on exposed development data (fourteenth look); "
                              "R+ is retrospective (conditions on the trial's own ratings); not prospective prediction; cross-day rho "
                              "is within-cohort person-stable signal (response and measurement) and may include "
                              "shared playlist or batch offsets within cohort"}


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
