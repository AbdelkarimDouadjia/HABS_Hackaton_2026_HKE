"""Mechanical fail-closed scorer for the Campaign E10 receipt (FREEZE_E10.md).

    python -m physiotrust.score_e10 <physiotrust_e10_study.json> [--out decision.json] [--allow-fixture]

Validates the receipt (mode, completion, provenance with the pinned protocol hash, zero eye-access violations, every
scenario present, finite statistics) and recomputes every frozen label from the stored statistics. Never repairs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from . import score_cloud as SC

HERE = Path(__file__).resolve().parent
# FREEZE_E10.md with amendment A1 (original pre-code hash 465768dc...)
PINNED_PROTOCOL_SHA256 = "a2ba28646a0cf0e5903195d23abf30cce23144e9a564ea973f4613564f512005"
SCENARIOS = ("NATURAL", "NOISE_ALL", "NOISE_ECG", "RESP_GAIN", "DROP_EEG", "DROP_ECG", "DROP_EDA", "DROP_RESP")
H2_SCENARIOS = ("NOISE_ECG", "DROP_EEG", "DROP_ECG", "DROP_EDA", "DROP_RESP")
MIN_IDS = 8


def expected_provenance() -> dict:
    from .campaign_e10 import code_manifest
    freeze = hashlib.sha256((HERE / "FREEZE_E10.md").read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    return {"freeze_on_disk": freeze, "code_sha256": code_manifest()["sha256"]}


def _h1(cov90, cov90_global, isc_gain):
    if cov90 is None or cov90_global is None or isc_gain.get("mean") is None:
        return "insufficient_data"
    if cov90 < 0.85:
        return "personal_intervals_under_cover"
    if cov90 > 0.95:
        return "personal_intervals_over_wide"
    if isc_gain["id_ci95"][0] > 0 and cov90_global < 0.85:
        return "personal_intervals_adapt_to_noisy_calibration"
    return "not_resolved"


def _calibrated(c80, c90):
    if c80 is None or c90 is None:
        return "insufficient_data"
    return "calibrated" if c80 >= 0.75 and c90 >= 0.85 else "under_covers"


def score(receipt: dict, allow_fixture: bool = False) -> dict:
    ck = SC.Checker()
    if not isinstance(receipt, dict):
        return {"status": "refused", "problems": ["receipt_not_an_object"]}
    mode = ck.get(receipt, "mode")
    if mode != "organizer_mount" and not (allow_fixture and mode == "synthetic_fixture"):
        ck.problems.append("mode_not_scorable")
    if ck.get(receipt, "job_status") != "completed":
        ck.problems.append("job_not_completed")
    exp = expected_provenance()
    if exp["freeze_on_disk"] != PINNED_PROTOCOL_SHA256:
        ck.problems.append("protocol_file_differs_from_pinned_preregistration")
    if receipt.get("protocol_sha256") != PINNED_PROTOCOL_SHA256:
        ck.problems.append("provenance_mismatch:protocol_sha256")
    if receipt.get("code_sha256") != exp["code_sha256"]:
        ck.problems.append("provenance_mismatch:code_sha256")
    if not SC._zero(ck.get(receipt, "extraction", "eye_access_violations")):
        ck.problems.append("eye_access_violations_not_zero")
    unreported = ck.count(receipt, "extraction", "recordings_without_violation_report")
    stages = ck.get(receipt, "stages")
    if (not isinstance(stages, dict) or set(stages) != {"E10"} or not isinstance(stages["E10"], dict)
            or stages["E10"].get("status") != "computed"):
        ck.problems.append("stage_not_computed:E10")
    e10 = ck.get(receipt, "E10") or {}
    if e10.get("status") != "computed":
        ck.problems.append("E10:not_computed")
    if not isinstance(ck.get(e10, "query_key_sha256"), str):
        ck.problems.append("missing:query_key_sha256")
    sc = ck.get(e10, "scenarios") or {}
    if not isinstance(sc, dict) or set(sc) != set(SCENARIOS):
        ck.problems.append("scenarios_not_the_frozen_set")
    for s in SCENARIOS:
        node = sc.get(s) if isinstance(sc, dict) else None
        if not isinstance(node, dict):
            ck.problems.append(f"{s}:not_an_object")
            continue
        ids = ck.count(node, "ids")
        ck.count(node, "queries")
        if not isinstance((node.get("modality_coverage_personal") or {}).get("90"), dict):
            ck.problems.append(f"{s}:missing_modality_coverage")
        if ids is not None and ids < MIN_IDS:
            ck.problems.append(f"{s}:fewer_than_{MIN_IDS}_ids")
        ck.number(node, "mae", lo=0)
        for lv in ("80", "90"):
            for arm in ("personal", "global", "raw"):
                ck.number(node, "intervals", lv, arm, "coverage", lo=0, hi=1)
                ck.number(node, "intervals", lv, arm, "interval_score", lo=0)
        ck.number(node, "caution_share", lo=0, hi=1)
    queries = ({s: sc[s].get("queries") for s in SCENARIOS if isinstance(sc.get(s), dict)}
               if isinstance(sc, dict) else {})
    if len(set(queries.values())) > 1:
        ck.problems.append("query_counts_differ_between_scenarios")
    dec = ck.get(e10, "decisions") or {}
    if not isinstance(dec, dict) or not all(isinstance(dec.get(k), dict) for k in
                                            ("H1_noise_all", "H2_calibrated_under_degradation", "H3_resp_gain")):
        ck.problems.append("malformed:decisions")
    if ck.problems:
        return {"status": "refused", "problems": sorted(set(ck.problems))}

    h1n = dec["H1_noise_all"]
    gain = h1n.get("global_minus_personal_isc90")
    if not isinstance(gain, dict):
        return {"status": "refused", "problems": ["malformed:H1_contrast"]}
    cov90 = sc["NOISE_ALL"]["intervals"]["90"]["personal"]["coverage"]
    cov90_g = sc["NOISE_ALL"]["intervals"]["90"]["global"]["coverage"]
    if gain.get("mean") is not None:
        ci = ck.interval(gain, "id_ci95")
        if ci is None:
            return {"status": "refused", "problems": sorted(set(ck.problems + ["H1:missing_interval"]))}
        if not (ci[0] - 1e-12 <= gain["mean"] <= ci[1] + 1e-12):
            ck.problems.append("H1:mean_outside_interval")
    labels = {"H1": _h1(cov90, cov90_g, gain)}
    if labels["H1"] == "insufficient_data":
        ck.problems.append("H1:insufficient_data_is_not_a_scored_outcome")
    if h1n.get("label") != labels["H1"]:
        ck.problems.append("H1:stored_label_mismatch")
    if h1n.get("personal_coverage90") != cov90 or h1n.get("global_coverage90") != cov90_g:
        ck.problems.append("H1:coverage_not_from_scenario")
    h2 = {}
    for s in H2_SCENARIOS:
        c80 = sc[s]["intervals"]["80"]["personal"]["coverage"]
        c90 = sc[s]["intervals"]["90"]["personal"]["coverage"]
        h2[s] = _calibrated(c80, c90)
        if (dec.get("H2_calibrated_under_degradation") or {}).get(s, {}).get("label") != h2[s]:
            ck.problems.append(f"H2/{s}:stored_label_mismatch")
    resp = ((sc["RESP_GAIN"].get("modality_coverage_personal") or {}).get("90") or {}).get("Respiration")
    if not isinstance(resp, (int, float)) or isinstance(resp, bool) or not 0 <= resp <= 1:
        return {"status": "refused", "problems": sorted(set(ck.problems + ["H3:respiration_coverage_missing_or_invalid"]))}
    h3 = "calibrated" if resp >= 0.85 else "under_covers"
    if (dec.get("H3_resp_gain") or {}).get("label") != h3:
        ck.problems.append("H3:stored_label_mismatch")
    if ck.problems:
        return {"status": "refused", "problems": sorted(set(ck.problems))}
    return {
        "status": "scored", "mode": mode, "eye_free_gate": "pass", "recordings_without_violation_report": unreported,
        "primary": {"hypothesis": "H1", "scenario": "NOISE_ALL", "label": labels["H1"],
                    "personal_coverage90": cov90, "global_coverage90": cov90_g,
                    "global_minus_personal_isc90": gain,
                    "personal_minus_global_coverage90_descriptive": h1n.get("personal_minus_global_coverage90_descriptive")},
        "H2": h2, "H3": {"label": h3, "respiration_personal_coverage90": resp,
                         "respiration_mae_change": (dec.get("H3_resp_gain") or {}).get("respiration_mae_change")},
        "scenarios": {s: {k: sc[s].get(k) for k in ("ids", "queries", "mae", "respiration_mae", "caution_share", "aurc")}
                      | {"coverage90": {a: sc[s]["intervals"]["90"][a]["coverage"] for a in ("personal", "global", "raw")},
                         "interval_score90": {a: sc[s]["intervals"]["90"][a]["interval_score"]
                                              for a in ("personal", "global", "raw")},
                         "detection_vs_natural": sc[s].get("detection_vs_natural")}
                      for s in SCENARIOS},
        "interpretation": "synthetic degradation of calibration inputs on exposed development data (eleventh look); "
                          "not real sensor failures; not independent confirmation",
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("receipt", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--allow-fixture", action="store_true")
    a = p.parse_args(argv)
    try:
        decision = score(SC.load(a.receipt), a.allow_fixture)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as err:
        decision = {"status": "refused", "problems": [f"unreadable_receipt: {type(err).__name__}"]}
    text = json.dumps(decision, indent=2, allow_nan=False)
    if a.out:
        a.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if decision["status"] == "scored" else 1


if __name__ == "__main__":
    sys.exit(main())
