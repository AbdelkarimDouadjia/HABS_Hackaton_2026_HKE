"""Mechanical fail-closed scorer for the Campaign E13 receipt (FREEZE_E13.md).

    python -m physiotrust.score_e13 <physiotrust_e13_study.json> [--out decision.json] [--allow-fixture]

Validates mode, completion, provenance (pinned protocol hash and code fingerprint at this checkout), zero eye-access
violations, the five frozen stages, every scenario and arm, and finite statistics; then re-derives every frozen label
from the stored statistics with the campaign's frozen rules and refuses any mismatch. Never repairs a receipt.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from . import score_cloud as SC

HERE = Path(__file__).resolve().parent
# FREEZE_E13.md with amendment A1 (pre-code hash 4791f7dc...)
PINNED_PROTOCOL_SHA256 = "723c4ca321af88e1dd546095be47278b9f39f3b82320133e9a7cdd30fbcab409"


def score(receipt: dict, allow_fixture: bool = False) -> dict:
    from . import campaign_e13 as C13
    ck = SC.Checker()
    if not isinstance(receipt, dict):
        return {"status": "refused", "problems": ["receipt_not_an_object"]}
    mode = ck.get(receipt, "mode")
    if mode != "organizer_mount" and not (allow_fixture and mode == "synthetic_fixture"):
        ck.problems.append("mode_not_scorable")
    if ck.get(receipt, "job_status") != "completed":
        ck.problems.append("job_not_completed")
    freeze = hashlib.sha256((HERE / "FREEZE_E13.md").read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if freeze != PINNED_PROTOCOL_SHA256:
        ck.problems.append("protocol_file_differs_from_pinned_preregistration")
    if receipt.get("protocol_sha256") != PINNED_PROTOCOL_SHA256:
        ck.problems.append("provenance_mismatch:protocol_sha256")
    if receipt.get("code_sha256") != C13.code_manifest()["sha256"]:
        ck.problems.append("provenance_mismatch:code_sha256")
    if not SC._zero(ck.get(receipt, "extraction", "eye_access_violations")):
        ck.problems.append("eye_access_violations_not_zero")
    stages = ck.get(receipt, "stages")
    if not isinstance(stages, dict) or set(stages) != set(C13.STAGE_NAMES):
        ck.problems.append("stages_not_the_frozen_set")
    elif not isinstance(stages["E13_assurance"], dict) or stages["E13_assurance"].get("status") != "computed":
        ck.problems.append("stage_not_computed:E13_assurance")  # A1.2: Part A failures only make H3 insufficient
    e13 = ck.get(receipt, "E13")
    if not isinstance(e13, dict) or e13.get("status") != "computed":
        ck.problems.append("E13:not_computed")
        return {"status": "refused", "problems": sorted(set(ck.problems))}
    b, a = e13.get("part_b"), e13.get("part_a")
    if not isinstance(b, dict) or not isinstance(a, dict) or set(a) != set(C13.MODALITIES):
        return {"status": "refused", "problems": sorted(set(ck.problems + ["malformed:parts"]))}
    for s in C13.SCENARIOS:
        node = b.get(s)
        if not isinstance(node, dict):
            ck.problems.append(f"{s}:missing")
            continue
        for lv in ("80", "90"):
            for arm in C13.ARMS:
                for key in ("cov", "resp_amp_cov"):
                    ck.number(node, lv, arm, key, lo=0, hi=1)
                for key in ("isc", "wid", "resp_amp_isc", "resp_amp_wid"):
                    ck.number(node, lv, arm, key, lo=0)
                ck.count(node, lv, arm, "nonfinite_half_widths")
                for m in C13.MODALITIES:
                    ck.number(node, lv, arm, f"cov_{m}", lo=0, hi=1)
    ck.count(b, "sessions")
    ck.count(b, "queries")
    if not isinstance(b.get("query_key_sha256"), str):
        ck.problems.append("missing:query_key_sha256")
    if e13.get("gain_sample_recordings") != C13.N_GAIN_RECORDINGS:
        ck.problems.append("part_a:sample_size_not_frozen")
    for m in C13.MODALITIES:
        node = a.get(m) or {}
        st = stages.get(f"E13_gain_{m}") if isinstance(stages, dict) else None
        if not isinstance(st, dict) or st.get("status") != "computed":
            if "gains" in node:  # a stage that did not finish must not carry results
                ck.problems.append(f"part_a/{m}:results_from_unfinished_stage")
            continue  # recorded as insufficient for H3 by the frozen rule
        gains = node.get("gains")
        if not isinstance(gains, dict):
            ck.problems.append(f"part_a/{m}:gains_missing")
        elif gains and set(gains) != {str(g) for g in C13.GAINS}:
            ck.problems.append(f"part_a/{m}:gains_not_the_frozen_grid")  # empty gains: H3 insufficient, not refused
        if not SC._zero(node.get("eye_access_violations")):
            ck.problems.append(f"part_a/{m}:eye_access_violations_not_zero")
    if ck.problems:
        return {"status": "refused", "problems": sorted(set(ck.problems))}
    try:
        derived = C13.decide(a, b)
    except (KeyError, TypeError, ValueError) as err:
        return {"status": "refused", "problems": [f"labels_not_derivable:{type(err).__name__}"]}
    stored = e13.get("decisions") or {}
    for key in ("H1_modality_aware", "H2_gain_envelope", "H3_identifiability"):
        if (stored.get(key) or {}).get("label") != derived[key]["label"]:
            ck.problems.append(f"{key}:stored_label_mismatch")
    if derived["H1_modality_aware"]["label"] == "insufficient_data":
        ck.problems.append("H1:insufficient_data_is_not_a_scored_outcome")
    if ck.problems:
        return {"status": "refused", "problems": sorted(set(ck.problems))}
    nat = b["NATURAL"]["90"]
    return {
        "status": "scored", "mode": mode, "eye_free_gate": "pass",
        "primary": {"hypothesis": "H1", "label": derived["H1_modality_aware"]["label"]},
        "H2": derived["H2_gain_envelope"], "H3": derived["H3_identifiability"],
        "natural90": {arm: {k: nat[arm][k] for k in ("cov", "isc", "wid", "resp_amp_cov")} for arm in C13.ARMS},
        "dropped_modality_cov90": {s: {arm: b[s]["90"][arm][f"cov_{m}"] for arm in ("BASE", "MAF")}
                                   for s, m in (("DROP_EEG", "EEG"), ("DROP_ECG", "ECG"), ("DROP_EDA", "EDA"),
                                                ("DROP_RESP", "Respiration"))},
        "natural_paired": b.get("natural_paired"),
        "natural_fallback_coordinates": b.get("natural_fallback_coordinates"),
        "part_a_stages_with_unknown_eye_access": (receipt.get("extraction") or {}).get("part_a_stages_with_unknown_eye_access"),
        "H2_natural_cost_resp_amp": b.get("H2_natural_cost_resp_amp"),
        "resp_rest_prior_slope_raw_by_fold": b.get("resp_rest_prior_slope_raw_by_fold"),
        "reading": "H1 and H2 are construction checks, not evidence of a new method gain (FREEZE_E13 A1.1)",
        "interpretation": "synthetic degradation and gain re-extraction on exposed development data (twelfth look); "
                          "not real sensor failures; not independent confirmation",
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
