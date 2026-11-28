"""Mechanical fail-closed scorer for the Campaign E8 receipt (FREEZE_E8.md).

    python -m physiotrust.score_e8 <physiotrust_e8_study.json> [--out decision.json] [--allow-fixture]

Validates the receipt (mode, completion, provenance, zero eye-access violations, finite statistics) and recomputes
every frozen label from the stored statistics. It never repairs a receipt and never changes a threshold.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from . import score_cloud as SC

HERE = Path(__file__).resolve().parent
# Pinned pre-registration (FREEZE_E8.md with amendments A1 and A2; original pre-code hash e5d0e961..., A1 7d4079b6...). A receipt
# whose protocol differs, or a FREEZE file on disk that differs, is refused: a later protocol edit cannot pass.
PINNED_PROTOCOL_SHA256 = "d9d9ae374ea4851a1e44215a1f92afd942d5917c002a45483629084697ba0486"
TRANSITIONS = ("T2", "T3")
STAGE_NAMES = ("E8_fold0", "E8_fold1", "E8_fold2", "E8_fold3")
PRACTICAL = 0.01
MIN_IDS = 8
LABELS = {"earlier_visit_improves_cold_start", "improvement_not_person_specific", "earlier_visit_worsens_cold_start",
          "not_resolved", "insufficient_data"}
H4_LABELS = {"earlier_visit_intervals_help", "earlier_visit_intervals_worse", "not_resolved", "insufficient_data"}


def expected_provenance() -> dict:
    from .campaign_e8 import code_manifest
    freeze = hashlib.sha256((HERE / "FREEZE_E8.md").read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    return {"protocol_sha256": freeze, "code_sha256": code_manifest()["sha256"],
            "pinned_ok": freeze == PINNED_PROTOCOL_SHA256}


def _label(main: dict, control: dict) -> str:
    if main.get("mean") is None:
        return "insufficient_data"
    lo, hi = main["id_ci95"]
    if main["mean"] > 0 and lo > 0:
        ok = control.get("mean") is not None and control["id_ci95"][0] > 0
        return "earlier_visit_improves_cold_start" if ok else "improvement_not_person_specific"
    if hi < 0:
        return "earlier_visit_worsens_cold_start"
    return "not_resolved"


def _label_h4(gain: dict, cov90, cov80) -> str:
    if gain.get("mean") is None or cov90 is None or cov80 is None:
        return "insufficient_data"
    lo, hi = gain["id_ci95"]
    if gain["mean"] > 0 and lo > 0 and cov90 >= 0.85 and cov80 >= 0.75:
        return "earlier_visit_intervals_help"
    if hi < 0:
        return "earlier_visit_intervals_worse"
    return "not_resolved"


def _contrast(ck: SC.Checker, node: dict, *path) -> dict | None:
    c = ck.get(node, *path)
    if not isinstance(c, dict):
        return None
    if c.get("mean") is None:
        n = c.get("n")
        if not isinstance(n, int) or isinstance(n, bool) or n >= MIN_IDS:
            ck.problems.append(f"{'/'.join(path)}:mean_missing_with_enough_ids")
        return {"mean": None}
    mean = ck.number(c, "mean")
    ci = ck.interval(c, "id_ci95")
    if mean is not None and ci is not None and not (ci[0] - 1e-12 <= mean <= ci[1] + 1e-12):
        ck.problems.append(f"{'/'.join(path)}:mean_outside_interval")
    for key in ("improved", "worsened", "tied"):
        ck.count(c, key)
    if mean is None or ci is None:
        return None
    return {"mean": mean, "id_ci95": ci, "relative_to_first": c.get("relative_to_first"),
            "improved": c.get("improved"), "worsened": c.get("worsened"), "tied": c.get("tied")}


def _score_transition(node: dict, ck: SC.Checker, name: str) -> dict | None:
    if not isinstance(node, dict):
        ck.problems.append(f"missing:{name}")
        return None
    if node.get("status") == "insufficient_data":
        n = ck.count(node, "ids")
        if n is not None and n >= MIN_IDS:
            ck.problems.append(f"{name}:insufficient_data_with_{n}_ids")
        return {"status": "insufficient_data", "ids": n}
    if node.get("status") != "computed":
        ck.problems.append(f"{name}:bad_status")
        return None
    ids = ck.count(node, "ids")
    if ids is not None and ids < MIN_IDS:
        ck.problems.append(f"{name}:fewer_than_{MIN_IDS}_ids_but_computed")
    ck.count(node, "queries")
    for arm in ("POP", "REST_0", "REST_5", "COMB_0", "COMB_5", "PREV", "DONOR_0", "DONOR_5"):
        ck.number(node, "mae", arm, lo=0)
    h1 = _contrast(ck, node, "H1_cold_start", "rest0_minus_comb0")
    c1 = _contrast(ck, node, "H1_cold_start", "donor0_minus_comb0")
    h2 = _contrast(ck, node, "H2_five_slots", "rest5_minus_comb5")
    c2 = _contrast(ck, node, "H2_five_slots", "donor5_minus_comb5")
    h4 = _contrast(ck, node, "H4_cold_start_intervals", "global90_minus_earlier90_isc")
    cov = ck.get(node, "H4_cold_start_intervals", "coverage") or {}
    cov90 = ck.number(cov, "earlier_90", lo=0, hi=1)
    cov80 = ck.number(cov, "earlier_80", lo=0, hi=1)
    ck.number(cov, "global_90", lo=0, hi=1)
    ck.number(cov, "global_80", lo=0, hi=1)
    if None in (h1, c1, h2, c2, h4):
        ck.problems.append(f"{name}:malformed_contrast")
        return None
    labels = {"H1": _label(h1, c1), "H2": _label(h2, c2), "H4": _label_h4(h4, cov90, cov80)}
    stored = {"H1": ck.get(node, "H1_cold_start", "label"), "H2": ck.get(node, "H2_five_slots", "label"),
              "H4": ck.get(node, "H4_cold_start_intervals", "label")}
    for key in labels:
        if stored[key] != labels[key]:
            ck.problems.append(f"{name}/{key}:stored_label_mismatch")
    rel = h1.get("relative_to_first")
    if rel is not None and (isinstance(rel, bool) or not isinstance(rel, (int, float))):
        ck.problems.append(f"{name}/H1:relative_not_numeric")
        rel = None
    base = (node.get("mae") or {}).get("REST_0")
    if h1["mean"] is not None and isinstance(base, (int, float)) and base:
        recomputed = h1["mean"] / base
        if rel is None or abs(recomputed - rel) > 1e-9:
            ck.problems.append(f"{name}/H1:relative_inconsistent_with_mae")
        rel = recomputed
    practical = bool(h1["mean"] is not None and rel is not None and rel >= PRACTICAL)
    h3 = ck.get(node, "H3_survival")
    for key in ("r5", "r0"):
        node_r = h3.get(key) if isinstance(h3, dict) else None
        if not isinstance(node_r, dict):
            ck.problems.append(f"{name}/H3:{key}_missing")
            continue
        ck.count(node_r, "n")
        if node_r.get("dropped_draws") is not None:
            ck.count(node_r, "dropped_draws")
        if node_r.get("estimate") is not None:
            ck.number(node_r, "estimate")
        if node_r.get("id_ci95") is not None:
            ck.interval(node_r, "id_ci95")
    if ck.get(node, "H1_cold_start", "practically_relevant") != practical:
        ck.problems.append(f"{name}/H1:practical_flag_mismatch")
    return {"status": "scored", "ids": ids, "queries": node.get("queries"), "role": node.get("role"),
            "H1_label": labels["H1"], "H1_rest0_minus_comb0": h1, "H1_donor_control": c1,
            "H1_practically_relevant": practical,
            "H2_label": labels["H2"], "H2_rest5_minus_comb5": h2, "H2_donor_control": c2,
            "H3_survival": node.get("H3_survival"),
            "H4_label": labels["H4"], "H4_isc90_gain": h4, "H4_coverage": cov,
            "mae": node.get("mae"), "source_days": node.get("source_days")}


def score(receipt: dict, allow_fixture: bool = False) -> dict:
    ck = SC.Checker()
    if not isinstance(receipt, dict):
        return {"status": "refused", "problems": ["receipt_not_an_object"]}
    mode = ck.get(receipt, "mode")
    if mode != "organizer_mount" and not (allow_fixture and mode == "synthetic_fixture"):
        ck.problems.append("mode_not_scorable")
    if ck.get(receipt, "job_status") != "completed":
        ck.problems.append("job_not_completed")
    expected = expected_provenance()
    if not expected["pinned_ok"]:
        ck.problems.append("protocol_file_differs_from_pinned_preregistration")
    if receipt.get("protocol_sha256") != PINNED_PROTOCOL_SHA256:
        ck.problems.append("provenance_mismatch:protocol_sha256")
    if receipt.get("code_sha256") != expected["code_sha256"]:
        ck.problems.append("provenance_mismatch:code_sha256")
    if not SC._zero(ck.get(receipt, "extraction", "eye_access_violations")):
        ck.problems.append("eye_access_violations_not_zero")
    unreported = ck.count(receipt, "extraction", "recordings_without_violation_report")
    stages = ck.get(receipt, "stages")
    if not isinstance(stages, dict) or set(stages) != set(STAGE_NAMES):
        ck.problems.append("stages_not_the_four_frozen_folds")
    for stage in STAGE_NAMES:
        if ck.get(receipt, "stages", stage, "status") != "computed":
            ck.problems.append(f"stage_not_computed:{stage}")
    e8 = ck.get(receipt, "E8") or {}
    if e8.get("status") != "computed":
        ck.problems.append("E8:not_computed")
    caps = ck.count(e8, "conformal_cap_hits")
    per = {name: _score_transition(e8.get(name), ck, name) for name in TRANSITIONS}
    if ck.problems:
        return {"status": "refused", "problems": sorted(set(ck.problems))}
    return {
        "status": "scored",
        "mode": mode,
        "eye_free_gate": "pass",
        "recordings_without_violation_report": unreported,
        "conformal_cap_hits": caps,
        "primary": {"transition": "T2", "hypothesis": "H1", "label": per["T2"].get("H1_label")},
        "transitions": per,
        "coefficients_fold_mean": e8.get("coefficients_fold_mean"),
        "audit": e8.get("audit"),
        "interpretation": "exposed development populations (tenth look); T2 and T3 reported separately; "
                          "not independent confirmation",
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("receipt", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--allow-fixture", action="store_true")
    a = p.parse_args(argv)
    try:
        decision = score(SC.load(a.receipt), a.allow_fixture)
    except (OSError, ValueError) as err:
        decision = {"status": "refused", "problems": [f"unreadable_receipt: {type(err).__name__}"]}
    text = json.dumps(decision, indent=2, allow_nan=False)
    if a.out:
        a.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if decision["status"] == "scored" else 1


if __name__ == "__main__":
    sys.exit(main())
