"""Mechanical fail-closed scorer for the Campaign E17 receipt (FREEZE_E17.md).

    python -m physiotrust.score_e17 <physiotrust_e17_study.json> [--out decision.json] [--allow-fixture]

Validates mode, completion, provenance (pinned protocol hash and code fingerprint at this checkout), zero eye-access
violations, the frozen stages, and re-derives the H1, H2 and prefix labels from the stored statistics with the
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
# FREEZE_E17.md with amendments A1-A2 (pre-code hash a4344e73...)
PINNED_PROTOCOL_SHA256 = "0fe3061b491b0ba136c4e64c111712653db2573012746b30d2418ce95d40ee21"
STAGES = ("E17_prefix", "E17_replication")


def score(receipt: dict, allow_fixture: bool = False) -> dict:
    from . import campaign_e17 as C17
    ck = SC.Checker()
    if not isinstance(receipt, dict):
        return {"status": "refused", "problems": ["receipt_not_an_object"]}
    mode = ck.get(receipt, "mode")
    if mode != "organizer_mount" and not (allow_fixture and mode == "synthetic_fixture"):
        ck.problems.append("mode_not_scorable")
    if ck.get(receipt, "job_status") != "completed":
        ck.problems.append("job_not_completed")
    freeze = hashlib.sha256((HERE / "FREEZE_E17.md").read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if freeze != PINNED_PROTOCOL_SHA256:
        ck.problems.append("protocol_file_differs_from_pinned_preregistration")
    if receipt.get("protocol_sha256") != PINNED_PROTOCOL_SHA256:
        ck.problems.append("provenance_mismatch:protocol_sha256")
    if receipt.get("code_sha256") != C17.code_manifest()["sha256"]:
        ck.problems.append("provenance_mismatch:code_sha256")
    if not SC._zero(ck.get(receipt, "extraction", "eye_access_violations")):
        ck.problems.append("eye_access_violations_not_zero")
    stages = ck.get(receipt, "stages")
    if not isinstance(stages, dict) or set(stages) != set(STAGES):
        ck.problems.append("stages_not_the_frozen_set")
    e17 = ck.get(receipt, "E17")
    if not isinstance(e17, dict) or e17.get("status") != "computed":
        ck.problems.append("E17:not_computed")
        return {"status": "refused", "problems": sorted(set(ck.problems))}
    rep = e17.get("replication") or {}
    ev0 = rep.get("evaluation")
    if ev0 is not None and ev0.get("C") is not None and "curated_pathway_error" not in ev0:  # A1-A2: insufficient paths
        for side in ("P", "C"):
            ck.number(rep, "evaluation", side, "cov90", lo=0, hi=1)
            ck.number(rep, "evaluation", side, "gain")
        ck.count(rep, "evaluation", "matched_queries")
    if ck.problems:
        return {"status": "refused", "problems": sorted(set(ck.problems))}
    try:
        derived = C17.decide(e17.get("prefix"), rep)
    except (KeyError, TypeError, ValueError) as err:
        return {"status": "refused", "problems": [f"labels_not_derivable:{type(err).__name__}"]}
    for key in ("H1", "H2", "prefix"):
        if (e17.get("decisions") or {}).get(key) != derived[key]:
            ck.problems.append(f"{key}:stored_label_mismatch")
    if ck.problems:
        return {"status": "refused", "problems": sorted(set(ck.problems))}
    ev = rep["evaluation"] or {}
    return {"status": "scored", "mode": mode, "eye_free_gate": "pass", "primary": {"hypothesis": "H2", "label": derived["H2"]},
            "H1": derived["H1"], "prefix": derived["prefix"], "part_a": receipt.get("part_a"),
            "evaluation": {k: ev.get(k) for k in ("matched_queries", "matched_ids", "matched_cells", "P", "C",
                                                  "gain_delta_C_minus_P", "gain_delta_ci95")},
            "interpretation": "exposed development data (sixteenth look); Part B tests our extraction only (trial-window "
                              "locality), not the engine and not the organizer's processing; the raw pathway uses "
                              "organizer-labelled CURATED files, a different target definition, compared through relative "
                              "gain; only gain_reproduced_on_raw is informative about dependence on PREPROCESSED"}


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
