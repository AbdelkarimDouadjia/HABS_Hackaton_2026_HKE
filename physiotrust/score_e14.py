"""Mechanical fail-closed scorer for the Campaign E14 receipt (FREEZE_E14.md).

    python -m physiotrust.score_e14 <physiotrust_e14_study.json> [--out decision.json] [--allow-fixture]

Validates mode, completion, provenance (pinned protocol hash and code fingerprint at this checkout), zero eye-access
violations, the frozen stages and gain grid, and re-derives the M and Q labels from the stored statistics with the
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
# FREEZE_E14.md with amendments A1-A4 (pre-code hash 6ecef04d...)
PINNED_PROTOCOL_SHA256 = "595b6897eb20568c3caed0928aafe86990ae13b36da682f48146f3693583d816"
STAGES = ("E14_mechanism", "E14_downstream")


def score(receipt: dict, allow_fixture: bool = False) -> dict:
    from . import campaign_e14 as C14
    ck = SC.Checker()
    if not isinstance(receipt, dict):
        return {"status": "refused", "problems": ["receipt_not_an_object"]}
    mode = ck.get(receipt, "mode")
    if mode != "organizer_mount" and not (allow_fixture and mode == "synthetic_fixture"):
        ck.problems.append("mode_not_scorable")
    if ck.get(receipt, "job_status") != "completed":
        ck.problems.append("job_not_completed")
    freeze = hashlib.sha256((HERE / "FREEZE_E14.md").read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if freeze != PINNED_PROTOCOL_SHA256:
        ck.problems.append("protocol_file_differs_from_pinned_preregistration")
    if receipt.get("protocol_sha256") != PINNED_PROTOCOL_SHA256:
        ck.problems.append("provenance_mismatch:protocol_sha256")
    if receipt.get("code_sha256") != C14.code_manifest()["sha256"]:
        ck.problems.append("provenance_mismatch:code_sha256")
    if not SC._zero(ck.get(receipt, "extraction", "eye_access_violations")):
        ck.problems.append("eye_access_violations_not_zero")
    counts = ck.get(receipt, "extraction", "counts") or {}
    if not SC._zero(counts.get("e14_unmatched_rows")) or not SC._zero(counts.get("e14_errors")):
        ck.problems.append("instrumentation_unmatched_rows_or_errors")
    stages = ck.get(receipt, "stages")
    if not isinstance(stages, dict) or set(stages) != set(STAGES):
        ck.problems.append("stages_not_the_frozen_set")
    elif not isinstance(stages["E14_mechanism"], dict) or stages["E14_mechanism"].get("status") != "computed":
        ck.problems.append("stage_not_computed:E14_mechanism")
    e14 = ck.get(receipt, "E14")
    if not isinstance(e14, dict) or e14.get("status") != "computed":
        ck.problems.append("E14:not_computed")
        return {"status": "refused", "problems": sorted(set(ck.problems))}
    mech = e14.get("mechanism")
    if not isinstance(mech, dict) or set(mech.get("gains") or {}) != {str(g) for g in C14.GAINS}:
        return {"status": "refused", "problems": sorted(set(ck.problems + ["mechanism:gain_grid_not_frozen"]))}
    ck.count(mech, "instrumented_trials")
    ck.count(mech, "recordings")
    for g in C14.GAINS:
        for cond in ("B", "C"):  # an all-NaN E or F fails Q by the frozen rule; it does not refuse the receipt
            ck.number(mech, "gains", str(g), cond, "max_abs_normalized", lo=0)
    if ck.problems:
        return {"status": "refused", "problems": sorted(set(ck.problems))}
    try:
        derived = C14.decide(mech, e14.get("downstream"))
    except (KeyError, TypeError, ValueError) as err:
        return {"status": "refused", "problems": [f"labels_not_derivable:{type(err).__name__}"]}
    stored = e14.get("decisions") or {}
    if stored.get("M") != derived["M"]:
        ck.problems.append("M:stored_label_mismatch")
    if (stored.get("Q") or {}).get("label") != derived["Q"]["label"]:
        ck.problems.append("Q:stored_label_mismatch")
    if derived["M"] == "insufficient":
        ck.problems.append("M:insufficient_is_not_a_scored_outcome")
    if ck.problems:
        return {"status": "refused", "problems": sorted(set(ck.problems))}
    return {"status": "scored", "mode": mode, "eye_free_gate": "pass",
            "primary": {"hypothesis": "M", "label": derived["M"]}, "Q": derived["Q"], "D": derived["D"],
            "instrumented_trials": mech["instrumented_trials"], "recordings": mech["recordings"],
            "anchor": mech["anchor"], "parity_max": mech["parity_max"],
            "q_reading": ("Q rests on the spike and noise4 probes: flat, noise x20 and nearflat sit outside the "
                          "production relative bound that E and F keep, so they cannot discriminate the gates"),
            "reading": ("M verifies a derivation (a fixed mask makes the targets scale-invariant by algebra) on the "
                        "real pipeline; the substantive outputs are prevalence, attribution and dose-response (P)"),
            "interpretation": "synthetic gain and synthetic corruptions on real EEG windows, exposed development data "
                              "(thirteenth look); a measurement mechanism study, not a model comparison"}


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
