"""Mechanical fail-closed scorer for the Campaign E16 receipt (FREEZE_E16.md).

    python -m physiotrust.score_e16 <physiotrust_e16_study.json> [--out decision.json] [--allow-fixture]

Validates mode, completion, provenance (pinned protocol hash and code fingerprint at this checkout), zero eye-access
violations, the frozen stage, arms and levels, and re-derives the H1-H2 labels from the stored statistics with the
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
# FREEZE_E16.md with amendments A1-A2 (pre-code hash bd69a4f9...)
PINNED_PROTOCOL_SHA256 = "7e108198cfd768e0750029e79d97c0633a3e40fa17ffbdf7e8153a83f2fc242f"
STAGES = ("E16_split",)


def score(receipt: dict, allow_fixture: bool = False) -> dict:
    from . import campaign_e16 as C16
    ck = SC.Checker()
    if not isinstance(receipt, dict):
        return {"status": "refused", "problems": ["receipt_not_an_object"]}
    mode = ck.get(receipt, "mode")
    if mode != "organizer_mount" and not (allow_fixture and mode == "synthetic_fixture"):
        ck.problems.append("mode_not_scorable")
    if ck.get(receipt, "job_status") != "completed":
        ck.problems.append("job_not_completed")
    freeze = hashlib.sha256((HERE / "FREEZE_E16.md").read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if freeze != PINNED_PROTOCOL_SHA256:
        ck.problems.append("protocol_file_differs_from_pinned_preregistration")
    if receipt.get("protocol_sha256") != PINNED_PROTOCOL_SHA256:
        ck.problems.append("provenance_mismatch:protocol_sha256")
    if receipt.get("code_sha256") != C16.code_manifest()["sha256"]:
        ck.problems.append("provenance_mismatch:code_sha256")
    if not SC._zero(ck.get(receipt, "extraction", "eye_access_violations")):
        ck.problems.append("eye_access_violations_not_zero")
    stages = ck.get(receipt, "stages")
    if not isinstance(stages, dict) or set(stages) != set(STAGES):
        ck.problems.append("stages_not_the_frozen_set")
    e16 = ck.get(receipt, "E16")
    if not isinstance(e16, dict) or e16.get("status") != "computed":
        ck.problems.append("E16:not_computed")
        return {"status": "refused", "problems": sorted(set(ck.problems))}
    a = e16.get("analysis") or {}
    if set(a.get("levels") or {}) != {"90", "80"}:
        return {"status": "refused", "problems": sorted(set(ck.problems + ["analysis:levels_not_frozen"]))}
    for lv in ("90", "80"):
        for arm in C16.ARMS:
            ck.number(a, "levels", lv, arm, "cov", lo=0, hi=1)
            ck.number(a, "levels", lv, arm, "joint", lo=0, hi=1)
            if arm in ("CF", "SPLIT_SUB", "MAX_SCORE"):  # A1: Bonferroni widths may all be infinite
                ck.number(a, "levels", lv, arm, "isc", lo=0)
    ck.count(a, "sessions")
    ck.count(a, "queries")
    if ck.problems:
        return {"status": "refused", "problems": sorted(set(ck.problems))}
    try:
        derived = C16.decide(a)
    except (KeyError, TypeError, ValueError) as err:
        return {"status": "refused", "problems": [f"labels_not_derivable:{type(err).__name__}"]}
    for key in ("H1", "H2a", "H2b", "H2c"):
        if (e16.get("decisions") or {}).get(key) != derived[key]:
            ck.problems.append(f"{key}:stored_label_mismatch")
    if ck.problems:
        return {"status": "refused", "problems": sorted(set(ck.problems))}
    n = a["levels"]["90"]
    return {"status": "scored", "mode": mode, "eye_free_gate": "pass", "primary": {"hypothesis": "H1", "label": derived["H1"]},
            "H2a": derived["H2a"], "H2b": derived["H2b"], "H2c": derived["H2c"],
            "cov90": {arm: n[arm]["cov"] for arm in C16.ARMS}, "joint90": {arm: n[arm]["joint"] for arm in C16.ARMS},
            "isc_rel_change_sub_vs_cf": n["isc_rel_change_sub_vs_cf"],
            "interpretation": "exposed development data (fifteenth look); the finite-sample guarantee assumes "
                              "exchangeable participant IDs and concerns a uniformly drawn query of a new ID"}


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
