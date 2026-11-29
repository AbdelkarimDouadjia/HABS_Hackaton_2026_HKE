"""Mechanical fail-closed scorer for the Campaign E18 receipt (FREEZE_E18.md).

    python -m physiotrust.score_e18 <physiotrust_e18_study.json> [--out decision.json] [--allow-fixture]

Validates mode, completion, provenance (pinned protocol hash and code fingerprint at this checkout), zero eye-access
violations and the frozen stage, then re-derives the H1-H4 labels from the stored statistics with the campaign's frozen
rules, refusing any mismatch. Never repairs a receipt.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from . import score_cloud as SC

HERE = Path(__file__).resolve().parent
# FREEZE_E18.md with amendments A1-A3 (pre-code hash 5668c9c7...)
PINNED_PROTOCOL_SHA256 = "23f6cbe1af455e392c0625c387764173f687ff61b65171ef1662f1eae0125882"
STAGES = ("E18_reactivity",)


def score(receipt: dict, allow_fixture: bool = False) -> dict:
    from . import campaign_e18 as C18
    ck = SC.Checker()
    if not isinstance(receipt, dict):
        return {"status": "refused", "problems": ["receipt_not_an_object"]}
    mode = ck.get(receipt, "mode")
    if mode != "organizer_mount" and not (allow_fixture and mode == "synthetic_fixture"):
        ck.problems.append("mode_not_scorable")
    if ck.get(receipt, "job_status") != "completed":
        ck.problems.append("job_not_completed")
    freeze = hashlib.sha256((HERE / "FREEZE_E18.md").read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if freeze != PINNED_PROTOCOL_SHA256:
        ck.problems.append("protocol_file_differs_from_pinned_preregistration")
    if receipt.get("protocol_sha256") != PINNED_PROTOCOL_SHA256:
        ck.problems.append("provenance_mismatch:protocol_sha256")
    if receipt.get("code_sha256") != C18.code_manifest()["sha256"]:
        ck.problems.append("provenance_mismatch:code_sha256")
    if not SC._zero(ck.get(receipt, "extraction", "eye_access_violations")):
        ck.problems.append("eye_access_violations_not_zero")
    stages = ck.get(receipt, "stages")
    if not isinstance(stages, dict) or set(stages) != set(STAGES):
        ck.problems.append("stages_not_the_frozen_set")
    e18 = ck.get(receipt, "E18")
    if not isinstance(e18, dict) or e18.get("status") != "computed":
        ck.problems.append("E18:not_computed")
        return {"status": "refused", "problems": sorted(set(ck.problems))}
    a = e18.get("analysis") or {}
    if set(a.get("P") or {}) != set(C18.TARGETS):
        return {"status": "refused", "problems": sorted(set(ck.problems + ["analysis:targets_not_frozen"]))}
    for t in C18.TARGETS:
        ck.count(a, "P", t, "people_both_days")
    if ck.problems:
        return {"status": "refused", "problems": sorted(set(ck.problems))}
    try:
        derived = C18.decide(a)
    except (KeyError, TypeError, ValueError) as err:
        return {"status": "refused", "problems": [f"labels_not_derivable:{type(err).__name__}"]}
    for key in ("H1", "H2", "H3", "H4"):
        if (e18.get("decisions") or {}).get(key) != derived[key]:
            ck.problems.append(f"{key}:stored_label_mismatch")
    if derived["H1"] == "insufficient":
        ck.problems.append("H1:insufficient_is_not_a_scored_outcome")
    if ck.problems:
        return {"status": "refused", "problems": sorted(set(ck.problems))}
    return {"status": "scored", "mode": mode, "eye_free_gate": "pass", "primary": {"hypothesis": "H1", "label": derived["H1"]},
            "H2": derived["H2"], "H3": derived["H3"], "H4": derived["H4"], "H2_delta": a.get("H2_delta"),
            "h1_not_evaluable": derived["h1_not_evaluable"],
            "incomplete_recordings": (receipt.get("extraction") or {}).get("incomplete_recordings"),
            "interpretation": "explanatory analysis on exposed data (seventeenth look); reactivity is a within-session "
                              "slope on an external stimulus property; for gain-sensitive targets a person-persistent "
                              "gain can produce reproducible apparent reactivity (synthetic counterexample); 71.5% of trials share a theme "
                              "with the person's other day, so read the shared-theme sensitivity with H1"}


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
