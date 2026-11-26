"""Mechanical fail-closed scorer for the Full-Dataset Campaign E6-E7 receipt (FREEZE_E6_E7.md).

    python -m physiotrust.score_e6_e7 <physiotrust_e6_e7_study.json> [--out decision.json] [--allow-fixture]

Validates receipt schema, provenance (protocol and POSIX-sorted package sha256), integer-zero eye-access violations,
stage completion, and finite statistics before applying the frozen E6 and E7 decision rules. Never repairs a receipt.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from . import score_cloud as SC

HERE = Path(__file__).resolve().parent
MODALITIES = ("EEG", "ECG", "EDA", "Respiration")
E7_BUDGETS = ("1", "5")
READINGS = {"confirmed_exposed", "worse_exposed", "not_resolved", "undefined"}
STAGE_NAMES = ("E6a_E7_day1", "E6b_day1_loco", "E6c_day1_held_theme", "E7_day2")


def expected_provenance() -> dict:
    from .campaign_e6_e7 import code_manifest
    freeze = hashlib.sha256((HERE / "FREEZE_E6_E7.md").read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    return {"protocol_sha256": freeze, "code_sha256": code_manifest()["sha256"]}


def _classify_e7(sessions: int | None, est: float | None, ci95: list[float] | None, p_holm: float | None) -> str:
    if sessions is None or sessions < SC.MIN_HELD_IDS or est is None or ci95 is None or p_holm is None:
        return "undefined"
    if est > 0 and ci95[0] > 0 and p_holm < 0.05:
        return "confirmed_exposed"
    if est < 0 and ci95[1] < 0 and p_holm < 0.05:
        return "worse_exposed"
    return "not_resolved"


def _score_e7_day(node: dict, ck: SC.Checker, prefix: str) -> dict | None:
    if not isinstance(node, dict):
        ck.problems.append(f"missing:{prefix}")
        return None
    if node.get("status") == "insufficient_data":
        return {"status": "insufficient_data"}
    if node.get("status") != "computed":
        ck.problems.append(f"{prefix}:bad_status")
        return None
    budgets = ck.get(node, "budgets") or {}
    summary = {}
    for k in E7_BUDGETS:
        b = ck.get(budgets, k) or {}
        per_m = {}
        for m in MODALITIES:
            mnode = ck.get(b, m) or {}
            sessions = ck.count(mnode, "sessions")
            usr = (ck.number(mnode, "usable_support_rate", lo=0, hi=1)
                   if mnode.get("usable_support_rate") is not None else None)
            het = (ck.number(mnode, "error_heteroscedasticity_iqr_over_median", lo=0)
                   if mnode.get("error_heteroscedasticity_iqr_over_median") is not None else None)
            gp = ck.get(mnode, "global_minus_personal_isc90") or {}
            rk = ck.get(mnode, "scale_vs_error_ranking") or {}
            g_read, r_read = gp.get("reading"), rk.get("reading")
            if g_read not in READINGS:
                ck.problems.append(f"{prefix}/{k}/{m}:bad_gain_reading")
            if r_read not in READINGS:
                ck.problems.append(f"{prefix}/{k}/{m}:bad_rank_reading")
            if g_read != "undefined":
                g_mean = ck.number(gp, "mean")
                g_ci = ck.interval(gp, "id_ci95")
                g_p = ck.number(gp, "p_holm", lo=0, hi=1)
                if g_read in READINGS and sessions is not None and g_mean is not None and g_ci is not None and g_p is not None:
                    if g_read != _classify_e7(sessions, g_mean, g_ci, g_p):
                        ck.problems.append(f"{prefix}/{k}/{m}:gain_reading_mismatch")
            elif (sessions is not None and sessions >= SC.MIN_HELD_IDS
                  and gp.get("mean") is not None and gp.get("id_ci95") is not None and gp.get("p_holm") is not None):
                ck.problems.append(f"{prefix}/{k}/{m}:gain_reading_mismatch")
            if r_read != "undefined":
                r_sp = ck.number(rk, "spearman", lo=-1, hi=1)
                r_ci = ck.interval(rk, "id_ci95")
                r_p = ck.number(rk, "p_holm", lo=0, hi=1)
                if r_read in READINGS and sessions is not None and r_sp is not None and r_ci is not None and r_p is not None:
                    if r_read != _classify_e7(sessions, r_sp, r_ci, r_p):
                        ck.problems.append(f"{prefix}/{k}/{m}:rank_reading_mismatch")
            elif (sessions is not None and sessions >= SC.MIN_HELD_IDS
                  and rk.get("spearman") is not None and rk.get("id_ci95") is not None and rk.get("p_holm") is not None):
                ck.problems.append(f"{prefix}/{k}/{m}:rank_reading_mismatch")
            per_m[m] = {
                "sessions": sessions,
                "usable_support_rate": usr,
                "interval_gain_reading": g_read,
                "interval_gain_mean": gp.get("mean"),
                "interval_gain_p_holm": gp.get("p_holm"),
                "ranking_reading": r_read,
                "ranking_spearman": rk.get("spearman"),
                "ranking_p_holm": rk.get("p_holm"),
                "heteroscedasticity": het,
            }
        summary[k] = {
            "modalities": per_m,
            "confirmed_interval_modalities": [m for m in MODALITIES if per_m[m]["interval_gain_reading"] == "confirmed_exposed"],
            "confirmed_ranking_modalities": [m for m in MODALITIES if per_m[m]["ranking_reading"] == "confirmed_exposed"],
        }
    return {"status": "scored", "budgets": summary}


def score(receipt: dict, allow_fixture: bool = False) -> dict:
    ck = SC.Checker()
    if not isinstance(receipt, dict):
        return {"status": "refused", "problems": ["receipt_not_an_object"]}
    mode = ck.get(receipt, "mode")
    if mode != "organizer_mount" and not (allow_fixture and mode == "synthetic_fixture"):
        ck.problems.append("mode_not_scorable")
    if ck.get(receipt, "job_status") != "completed":
        ck.problems.append("job_not_completed")
    for key, value in expected_provenance().items():
        if receipt.get(key) != value:
            ck.problems.append(f"provenance_mismatch:{key}")
    if not SC._zero(ck.get(receipt, "extraction", "eye_access_violations")):
        ck.problems.append("eye_access_violations_not_zero")
    unreported = ck.count(receipt, "extraction", "recordings_without_violation_report")
    for stage in STAGE_NAMES:
        if ck.get(receipt, "stages", stage, "status") != "computed":
            ck.problems.append(f"stage_not_computed:{stage}")
    cov = ck.get(receipt, "coverage_audit")
    if not isinstance(cov, dict) or not isinstance(cov.get("by_day"), dict):
        ck.problems.append("missing:coverage_audit/by_day")

    e6 = ck.get(receipt, "E6") or {}
    e6a = ck.get(e6, "E6a_day1_held_id") or {}
    if e6a.get("status") != "computed":
        ck.problems.append("E6a:not_computed")
    else:
        one = ck.get(e6a, "one_slot_contrast") or {}
        if ck.number(one, "margin", lo=0) != SC.MARGIN:
            ck.problems.append("E6a:margin_not_frozen_value")
        d90 = ck.interval(one, "accuracy", "id_ci90")
        g = ck.number(one, "reliability", "global_minus_personal_isc90")
        g95 = ck.interval(one, "reliability", "id_ci95")
        budgets = ck.get(e6a, "budgets") or {}
        for k in SC.BUDGETS:
            for lv in SC.LEVELS:
                for arm in ("personal", "global"):
                    ck.number(budgets, k, "node", "intervals", lv, arm, "coverage", lo=0, hi=1)
                    ck.number(budgets, k, "node", "intervals", lv, arm, "interval_score", lo=0)
            ck.count(budgets, k, "node", "conformal_cap_hits")
            ck.count(e6a, "usable_support", k, "sessions_with_zero")

    e6b = ck.get(e6, "E6b_day1_loco") or {}
    if not isinstance(e6b, dict) or not e6b:
        ck.problems.append("missing:E6/E6b_day1_loco")
    else:
        for c, node in e6b.items():
            if not isinstance(node, dict) or node.get("status") not in SC.E5_STATUSES:
                ck.problems.append(f"E6b/{c}:unknown_or_malformed_status")

    e7 = ck.get(receipt, "E7") or {}
    e7_day1 = _score_e7_day(ck.get(e7, "day1"), ck, "E7/day1")
    e7_day2 = _score_e7_day(ck.get(e7, "day2"), ck, "E7/day2")

    if ck.problems:
        return {"status": "refused", "problems": sorted(set(ck.problems))}

    # ---- Score E6a (Day-1 one-slot & budget rules)
    margin = SC.MARGIN
    equivalent = -margin < d90[0] and d90[1] < margin
    gain = g > 0 and g95[0] > 0
    e6a_label = ("reliability_before_accuracy" if equivalent and gain else
                 "both_improve" if gain and d90[1] < 0 and not equivalent else
                 "reliability_gain_accuracy_worse" if gain and d90[0] > 0 else
                 "no_reliability_gain" if not gain else "inconclusive")
    e6a_out = {
        "ids": e6a["ids"],
        "label": e6a_label,
        "H4_day1_supported": bool(equivalent and gain),
        "accuracy_ci90": d90,
        "reliability_gain_isc90": g,
        "reliability_ci95": g95,
        "frozen_rules_by_budget": {k: budgets[k].get("rules") for k in SC.BUDGETS},
    }

    # ---- Score E6b (Day-1 LOCO per cohort, never pooled)
    per, scored = {}, []
    for c, node in sorted(e6b.items()):
        if node.get("status") != "scored":
            per[c] = {"status": node.get("status")}
            continue
        sub = SC.Checker()
        cov_m = {(lv, arm): sub.number(node, "budgets", "5", "node", "intervals", lv, arm, "coverage", lo=0, hi=1)
                 for lv in SC.LEVELS for arm in ("personal", "global")}
        cold = {lv: sub.number(node, "budgets", "0", "node", "intervals", lv, "global", "coverage", lo=0, hi=1) for lv in SC.LEVELS}
        gg = sub.number(node, "budgets", "5", "node", "intervals", "90", "global-personal", "gain")
        gci = sub.interval(node, "budgets", "5", "node", "intervals", "90", "global-personal", "id_ci95")
        held_ids = sub.count(node, "held_ids")
        for k in ("0", "5"):
            n = sub.count(node, "budgets", k, "node", "ids")
            if n is not None and n < SC.MIN_HELD_IDS:
                sub.problems.append(f"fewer_than_{SC.MIN_HELD_IDS}_evaluable_ids_at_budget_{k}")
        if sub.problems:
            per[c] = {"status": "refused", "problems": sorted(set(sub.problems))}
            continue
        calibrated = all(cov_m[(lv, arm)] >= int(lv) / 100 - 0.05 for lv in SC.LEVELS for arm in ("personal", "global"))
        personal = gg > 0 and gci[0] > 0
        per[c] = {"status": "scored", "held_ids": held_ids, "cold_start_global_coverage": cold,
                  "budget5_coverage": {f"{lv}/{arm}": cov_m[(lv, arm)] for lv, arm in cov_m},
                  "calibration_within_5pp": calibrated, "personal_gain_isc90": gg, "personal_gain_ci95": gci,
                  "personalization_transfers": personal}
        scored.append(c)
    if any(per[c]["status"] == "refused" for c in per):
        return {"status": "refused", "problems": [f"E6b/{c}: {p}" for c in per if per[c]["status"] == "refused"
                                                  for p in per[c]["problems"]]}
    e6b_out = {
        "cohorts": per,
        "scored_cohorts": scored,
        "calibration_transfers": all(per[c]["calibration_within_5pp"] for c in scored) if scored else "not_assessable",
        "personalization_transfers": all(per[c]["personalization_transfers"] for c in scored) if scored else "not_assessable",
    }

    return {
        "status": "scored",
        "mode": mode,
        "eye_free_gate": "pass",
        "recordings_without_violation_report": unreported,
        "E6": {"day1_held_id": e6a_out, "day1_loco": e6b_out,
               "day1_held_theme_status": (e6.get("E6c_day1_held_theme") or {}).get("status")},
        "E7": {"day1": e7_day1, "day2": e7_day2},
        "interpretation": "exposed development populations (ninth look); Day-1 and Day-2 reported separately; not independent confirmation",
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
