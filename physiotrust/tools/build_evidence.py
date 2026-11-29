"""Build physiotrust/evidence.json: every number the studio shows, extracted by code from its receipt or decision file.

    python -m physiotrust.tools.build_evidence --workspace <local workspace>          # write
    python -m physiotrust.tools.build_evidence --workspace <local workspace> --check  # compare

Each claim records its source path (relative to the workspace) and that file's sha256. Aggregates only: the source
receipts were privacy-checked (no participant codes, no per-ID values) and nothing finer is extracted.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "evidence.json"
# Neutral receipt aliases. The local workspace paths behind them live in a local-only map (SOURCES_LOCAL.json, not
# part of the repository), so no machine-specific folder name is published.
RERUN = "h100-56bb131/team30_full_data_research.json"
DECISION = "h100-56bb131/RELIABILITY_DECISION.json"
DECISION_V5 = "scorer-v5/RELIABILITY_DECISION_V5_ENFORCED.json"
LOCAL = "local-c2/RESULTS_E1_E2.json"
LOCAL_F1 = "local-c2/RESULTS_F1.json"
LOCAL_F2 = "local-c2/RESULTS_F2.json"
EYEFREE = "h100-787e845/physiotrust_eyefree_study.json"
EYEFREE_DECISION = "h100-787e845/DECISION_E3_E5_LINUX_EQUIVALENT.json"
INDEX = "research-index/RESEARCH_INDEX.md"
E67 = "habs-6d3db43/physiotrust_e6_e7_study.json"
E67_DECISION = "habs-6d3db43/DECISION_E6_E7.json"
E8_RECEIPT = "habs-e9d6239/physiotrust_e8_study.json"
E8_DECISION = "habs-e9d6239/DECISION_E8.json"
E10_RECEIPT = "habs-b670df3/physiotrust_e10_study.json"
E10_DECISION = "habs-b670df3/DECISION_E10.json"
E13_RECEIPT = "habs-d74a5aa/physiotrust_e13_study.json"
E13_DECISION = "habs-d74a5aa/DECISION_E13.json"
E14_RECEIPT = "habs-ce9c285/physiotrust_e14_study.json"
E14_DECISION = "habs-ce9c285/DECISION_E14.json"
E15_RECEIPT = "habs-d2104e3/physiotrust_e15_study.json"
E15_DECISION = "habs-d2104e3/DECISION_E15.json"
E16_RECEIPT = "habs-a285275/physiotrust_e16_study.json"
E16_DECISION = "habs-a285275/DECISION_E16.json"
E17_RECEIPT = "habs-7ec0fd9/physiotrust_e17_study.json"
E17_DECISION = "habs-7ec0fd9/DECISION_E17.json"
E18_RECEIPT = "habs-e7ffb22/physiotrust_e18_study.json"
E18_DECISION = "habs-e7ffb22/DECISION_E18.json"
SOURCES = "RESEARCH_EVIDENCE/physiotrust/SOURCES_LOCAL.json"
JOB = "20261125T065018-a0c31f"
REV = "56bb131de33c37333dcd06d8b7e744f26ee4aa65"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _r(x, n=6):
    return None if x is None else round(float(x), n)


def _cmp(c):
    return {"gain": _r(c["gain"]), "percent": _r(c.get("percent"), 3), "id_ci95": [_r(v) for v in c["id_ci95"]],
            "ids_improved": c.get("improved"), "ids_worsened": c.get("worsened")}


class _Workspace:
    def __init__(self, ws: Path):
        self.root, self.map = ws, json.loads((ws / SOURCES).read_text(encoding="utf-8"))

    def __truediv__(self, alias: str) -> Path:
        return self.root / self.map[alias]


def _one_slot(f1: dict, source: dict) -> dict:
    """F1 (FREEZE_E3_E5.md section 2). The wording is generated from the results by the frozen interpretation rules."""
    one, ctrl = f1["F1"]["F1b_one_slot_contrast"], f1["F1"]["F1c_controls_at_one_slot"]["90"]
    pos = lambda c: c["gain"] > 0 and c["id_ci95"][0] > 0
    personal = pos(ctrl["shuffled-personal"])
    acc, rel = one["accuracy"], one["reliability"]
    wording = (f"With one calibration slot the point error is "
               f"{'equivalent to no calibration within the frozen margin' if acc['equivalent_within_margin'] else 'not shown equivalent to no calibration'}"
               f", while personal 90% intervals {'already score better than one-size intervals' if rel['positive'] else 'do not score better than one-size intervals'}.")
    raw_lo, raw_hi = ctrl["raw-personal"]["id_ci95"]
    controls = (f"Wrong-person control: a scale borrowed from another session "
                f"{'scores worse (95% interval above 0)' if personal else 'is not shown to score worse'}. "
                f"Residual-only control: the leave-one-out scale is "
                f"{'better than' if raw_lo > 0 else 'worse than' if raw_hi < 0 else 'not shown to differ from'} "
                f"the plain support residual.")
    usable = {k: {"mean": _r(v["mean"], 3), "sessions_with_zero": v["sessions_with_zero"], "sessions": v["sessions"]}
              for k, v in f1["F1"]["F1a_usable_support"].items()}
    return {"id": "REL-C2-ONE-SLOT", "category": "exposed-development (mechanism check)",
            "status": "local C2 pre-registered (FREEZE_E3_E5.md section 2), exploratory",
            "wording": wording, "margin": one["margin"], "ids": one["ids"],
            "accuracy": {"mae_0": _r(acc["mae_0"]), "mae_1": _r(acc["mae_1"]),
                         "difference_1_minus_0": _r(acc["difference_1_minus_0"], 7),
                         "id_ci90": [_r(x, 7) for x in acc["id_ci90"]], "equivalent_within_margin": acc["equivalent_within_margin"]},
            "reliability": {"global_minus_personal_isc90": _r(rel["global_minus_personal_isc90"]),
                            "id_ci95": [_r(x) for x in rel["id_ci95"]], "positive": rel["positive"]},
            "controls": {name: _cmp(ctrl[name]) for name in ("global-personal", "shuffled-personal", "raw-personal")},
            "controls_text": controls, "usable_support_by_budget": usable,
            "checks": {"E2_regression_pass": f1["E2_regression"]["pass"], "parity_method_pass": f1["parity_method_check"]["pass"]},
            "limitations": ["32 IDs, one exposed cohort; supports no claim alone. E4 was frozen before F1 ran; F1 only "
                            "indicates the precision E4 can expect.",
                            ("Equivalence holds within the frozen margin of 0.01 normalized MAE, not exact equality."
                             if acc["equivalent_within_margin"] else
                             "Equivalence was not shown: a near-zero mean difference does not establish 'unchanged'.")],
            "source": source}


def _eyefree(r: dict, dec: dict, source: dict, source_decision: dict) -> list:
    """E3-E5 on H100 (run 45691026926, job 20261125T200319-2db263, commit 787e845), scored by the frozen rules after the
    owner-approved Linux-equivalent provenance check (all per-file hashes identical)."""
    d = dec["decision"]
    run = {"workflow_run": 45691026926, "job": "20261125T200319-2db263", "revision": "787e8459ea63cd3c77c3c778daa29905a5b9cbf6"}
    prov = {"provenance_verified": dec["provenance_verified"],
            "note": "scored with the frozen rules after a Linux-equivalent provenance check (cross-platform ordering defect in "
                    "the aggregate fingerprint; all 31 per-file hashes identical)"}
    x, h = r["extraction"], r["E3_E4"]
    e3 = {"id": "H100-EYEFREE-E3", "category": "validity (pre-registered, exact parity)",
          "status": "H100 eye-free raw pipeline, frozen rule (exposed population)",
          "wording": "With no eye channel read at any stage, the raw-recording pipeline reproduces the historical M18 "
                     "reliability result on the same population.",
          "parity": d["E3"]["parity"], "max_abs_difference": d["E3"]["max_abs_difference"],
          "population": {"ids": d["E3"]["observed"]["ids"], "queries": d["E3"]["observed"]["queries"],
                         "query_key_sha256": d["E3"]["observed"]["query_key_sha256"]},
          "extraction": {"recordings_planned": x["recordings_planned"], "successful": x["counts"].get("successful_recordings"),
                         "zero_aligned": x["counts"].get("zero_aligned_recordings"),
                         "timed_out": x["counts"].get("timed_out_recordings"), "wall_seconds": _r(x["wall_seconds"], 1),
                         "eye_access_violations": x["eye_access_violations"]},
          "elapsed_seconds": _r(r["elapsed_seconds"], 1), "device": r["device"], **run, **prov, "source": source}
    rows = {}
    for k, v in h["budgets"].items():
        n, iv = v["node"], v["node"]["intervals"]
        rows[k] = {"mae": _r(n["mae_no_eye_by_budget"]["5"]),
                   "coverage90": {a: _r(iv["90"][a]["coverage"], 4) for a in ("personal", "global")},
                   "interval_gain90_percent": _r(iv["90"]["global-personal"]["percent"], 3),
                   "interval_gain90_ci95": [_r(z) for z in iv["90"]["global-personal"]["id_ci95"]],
                   "aurc_gain_vs_random_percent": _r(n["selective"]["random-personal_aurc"]["percent"], 3),
                   "flagged_minus_unflagged": _r(v["flag"]["flagged-unflagged"]),
                   "flag_ci95": None if v["flag"]["id_ci95"] is None else [_r(z) for z in v["flag"]["id_ci95"]],
                   "rules": v["rules"], "usable_support_mean": _r(h["usable_support"][k]["mean"], 3),
                   "sessions_below_nominal": h["usable_support"][k]["sessions_below_nominal"]}
    one = h["one_slot_contrast"]
    e4 = {"id": "H100-EYEFREE-E4", "category": "pre-registered primary contrast",
          "status": "H100 eye-free raw pipeline, frozen rule (exposed population)",
          "wording": f"Frozen label: {d['E4']['label']}. At one calibration slot the personal-interval gain was positive "
                     "(95% ID bootstrap above 0; exposed population, not confirmatory), but point-accuracy equivalence "
                     "within the margin was not shown.",
          "label": d["E4"]["label"], "H4_supported": d["E4"]["H4_supported"], "margin": d["E4"]["margin"],
          "accuracy": {"mae_0": _r(one["accuracy"]["mae_0"]), "mae_1": _r(one["accuracy"]["mae_1"]),
                       "difference_1_minus_0": _r(one["accuracy"]["difference_1_minus_0"]),
                       "id_ci90": [_r(z) for z in one["accuracy"]["id_ci90"]]},
          "reliability": {"global_minus_personal_isc90": _r(one["reliability"]["global_minus_personal_isc90"]),
                          "id_ci95": [_r(z) for z in one["reliability"]["id_ci95"]]},
          "ids": one["ids"], "budgets": rows,
          "limitations": ["Eighth exposed look at the same non-C1 population; not independent confirmation.",
                          "Budget-matched queries at policy level (all sessions); nominal slots are not acquisition time."],
          **run, **prov, "source": source}
    cohorts = {}
    for c, v in d["E5"]["cohorts"].items():
        row = {"status": v["status"]}
        if v["status"] == "scored":
            row |= {"held_ids": v["held_ids"], "cold_start_global_coverage": {lv: _r(z, 4) for lv, z in v["cold_start_global_coverage"].items()},
                    "budget5_coverage": {k2: _r(z, 4) for k2, z in v["budget5_coverage"].items()},
                    "personal_gain_isc90": _r(v["personal_gain_isc90"]), "personal_gain_ci95": [_r(z) for z in v["personal_gain_ci95"]],
                    "calibration_within_5pp": v["calibration_within_5pp"], "personalization_transfers": v["personalization_transfers"]}
        node = r["E5"].get(c, {})
        row["training_ids"] = node.get("training_ids")
        row["query_video_seen_in_training_share"] = node.get("query_video_seen_in_training_share")
        cohorts[c] = row
    e5 = {"id": "H100-EYEFREE-E5", "category": "pre-registered generalization (leave-one-cohort-out)",
          "status": "H100 eye-free raw pipeline, frozen rule (exposed population)",
          "wording": "Held out entirely, cohorts 2 and 3 did not under-cover by more than 5 points and showed a personal "
                     "interval gain; cohorts 4 and 5 had no evaluable Day-2 sessions.",
          "scored_cohorts": d["E5"]["scored_cohorts"], "calibration_transfers": d["E5"]["calibration_transfers"],
          "personalization_transfers": d["E5"]["personalization_transfers"], "cohorts": cohorts,
          "limitations": ["Observed coverage under cohort shift; no exact guarantee.",
                          "All held-out query videos were also seen in training: cohort shift, not stimulus novelty.",
                          "Only two cohorts could be scored. Cohort 2's personal-gain lower bound (0.012) only just "
                          "excludes 0 and depends on the bootstrap draw; cohort 3 has 21 IDs, where percentile bootstrap "
                          "intervals tend to be too narrow.",
                          "The coverage rule tests under-coverage only; cohort 2 over-covers (0.847 at 80%).",
                          "Only budgets 0 and 5 were judged; the caution threshold was not tested under cohort shift."],
          **run, **prov, "source": source_decision}
    return [e3, e4, e5]


def _first(decision_node: dict, rule: str):
    """Smallest budget from which a frozen rule passes at every larger budget (None if never)."""
    ks = sorted(decision_node["frozen_rules_by_budget"], key=int)
    for i, k in enumerate(ks):
        if all(decision_node["frozen_rules_by_budget"][x][rule] for x in ks[i:]):
            return int(k)
    return None


def _loco_wording(lo: dict) -> str:
    scored = {c: v for c, v in sorted(lo["cohorts"].items()) if v.get("status") == "scored"}
    both = [c for c, v in scored.items() if v["calibration_within_5pp"] and v["personalization_transfers"]]
    unresolved = [c for c, v in scored.items() if v["calibration_within_5pp"] and not v["personalization_transfers"]]
    failed = [c for c, v in scored.items() if not v["calibration_within_5pp"]]
    parts = [f"Held out entirely on Day 1, cohort(s) {', '.join(both) or 'none'} transfer"]
    if unresolved:
        parts.append(f"cohort(s) {', '.join(unresolved)}: calibrated, personal gain not resolved")
    for c in failed:
        v = scored[c]
        parts.append(f"cohort {c}: one-size intervals under-cover (cold start "
                     f"{v['cold_start_global_coverage']['80']:.3f} at 80%, budget 5 {v['budget5_coverage']['90/global']:.3f} at 90%)")
    agg = "both frozen aggregates are false" if not (lo["calibration_transfers"] or lo["personalization_transfers"]) else \
        f"calibration aggregate {lo['calibration_transfers']}, personalization aggregate {lo['personalization_transfers']}"
    return "; ".join(parts) + f". So {agg}."


def _mechanism_wording(e7: dict) -> str:
    out = []
    for day in ("day1", "day2"):
        b5 = e7[day]["budgets"]["5"]
        out.append(f"{day.replace('day', 'Day ')}, five slots: interval gain confirmed for "
                   f"{', '.join(b5['confirmed_interval_modalities']) or 'none'}; ranking confirmed for "
                   f"{', '.join(b5['confirmed_ranking_modalities']) or 'none'}")
    return "; ".join(out) + ". At one slot fewer modalities are confirmed (see days)."


def _crossday_wording(t2: dict, r2: dict) -> str:
    h1, h2, r5 = t2["H1_rest0_minus_comb0"], t2["H2_rest5_minus_comb5"], r2["H3_survival"]["r5"]["estimate"]
    return (f"Day 1 to Day 2: adding an earlier visit to today's rest prior is {t2['H1_label'].replace('_', ' ')} at zero "
            f"support ({h1['mean']:+.4f}, 95% {h1['id_ci95'][0]:+.4f} to {h1['id_ci95'][1]:+.4f}); with five clips "
            f"from today it is {'worse' if h2['id_ci95'][1] < 0 else 'not resolved'} ({h2['mean']:+.4f}). A shrunk "
            f"earlier visit alone recovers {r5:.0%} of the five-clip gain. Recalibrate each session.")


def _campaigns(r67: dict, d67: dict, r8: dict, d8: dict, s67: dict, sd67: dict, s8: dict, sd8: dict) -> list:
    """E6-E7 (run 45882971119, commit 6d3db43) and E8 (run 46179945928, commit e9d6239), each scored by its frozen
    scorer at the dispatched commit. Numbers and labels are copied from the receipt or the decision; every claim cites
    both files (`sources`). The wording is generated from those values. Rescoring works only at the dispatched commit."""
    both67, both8 = [s67, sd67], [s8, sd8]
    run67 = {"workflow_run": 45882971119, "job": "20261126T192220-9a9e41",
             "revision": "6d3db433698c318e6199dc1a8edd7c62f38fa2e8", "device": r67["device"]}
    run8 = {"workflow_run": 46179945928, "job": "20261128T191320-c0b17c",
            "revision": "e9d62392cea82a25b2113ea218916edabb88f183", "device": r8["device"]}
    a, da = r67["E6"]["E6a_day1_held_id"], d67["E6"]["day1_held_id"]
    rows = {}
    for k, v in a["budgets"].items():
        n, iv = v["node"], v["node"]["intervals"]
        rows[k] = {"mae": _r(n["mae_no_eye_by_budget"]["5"]),
                   "coverage90": {x: _r(iv["90"][x]["coverage"], 4) for x in ("personal", "global")},
                   "interval_gain90_percent": _r(iv["90"]["global-personal"]["percent"], 3),
                   "interval_gain90_ci95": [_r(z) for z in iv["90"]["global-personal"]["id_ci95"]],
                   "aurc": {x: _r(n["selective"]["aurc"][x]) for x in ("random", "personal", "raw")},
                   "flagged_minus_unflagged": _r(v["flag"]["flagged-unflagged"]),
                   "rules": v["rules"], "usable_support_mean": _r(a["usable_support"][k]["mean"], 3),
                   "sessions_with_zero_usable": a["usable_support"][k]["sessions_with_zero"]}
    one = a["one_slot_contrast"]
    e6a = {"id": "HABS-E6A-DAY1", "category": "pre-registered (Day-1 held ID)",
           "status": "HABS eye-free raw pipeline, frozen rule (exposed population)",
           "wording": (f"Frozen label: {da['label']}, read as: the one-slot interval gain is not resolved. On Day 1 one "
                       f"slot {'reduced point error beyond' if one['accuracy']['id_ci90'][1] < -one['margin'] else 'did not reduce point error beyond'} "
                       f"the {one['margin']} margin (descriptive; no superiority test was frozen). Intervals are "
                       f"{'calibrated at every budget' if all(r['C_calibrated'] for r in da['frozen_rules_by_budget'].values()) else 'not calibrated at every budget'}; "
                       f"personal intervals pass from budget {_first(da, 'P_personal')} and the caution flag from budget "
                       f"{_first(da, 'F_flag')}."),
           "label": da["label"], "ids": da["ids"], "queries": a["budgets"]["5"]["node"]["queries"],
           "query_key_sha256": a["budgets"]["5"]["node"]["query_key_sha256"],
           "accuracy": {"mae_0": _r(one["accuracy"]["mae_0"]), "mae_1": _r(one["accuracy"]["mae_1"]),
                        "difference_1_minus_0": _r(one["accuracy"]["difference_1_minus_0"]),
                        "id_ci90": [_r(z) for z in one["accuracy"]["id_ci90"]]},
           "reliability": {"global_minus_personal_isc90": _r(one["reliability"]["global_minus_personal_isc90"]),
                           "id_ci95": [_r(z) for z in one["reliability"]["id_ci95"]]},
           "budgets": rows,
           "limitations": ["Ninth exposed look at the non-C1 cohorts; not independent confirmation.",
                           "Day-1 and Day-2 populations differ; do not compare their MAE.",
                           "At budget 5 the plain support residual ranks errors about as well as the personal scale "
                           "(no superiority test; the S2 negative result stands)."],
           **run67, "source": s67, "sources": both67}
    lo = d67["E6"]["day1_loco"]
    cohorts = {}
    for c, v in lo["cohorts"].items():
        node = r67["E6"]["E6b_day1_loco"].get(c, {})
        cohorts[c] = {k2: (_r(x, 4) if isinstance(x, float) else x) for k2, x in v.items()
                      if k2 in ("status", "held_ids", "calibration_within_5pp", "personalization_transfers")}
        if v.get("status") == "scored":
            cohorts[c] |= {"cold_start_global_coverage": {lv: _r(z, 4) for lv, z in v["cold_start_global_coverage"].items()},
                           "budget5_coverage": {k2: _r(z, 4) for k2, z in v["budget5_coverage"].items()},
                           "personal_gain_isc90": _r(v["personal_gain_isc90"]),
                           "personal_gain_ci95": [_r(z) for z in v["personal_gain_ci95"]]}
        cohorts[c] |= {"training_ids": node.get("training_ids"),
                       "query_video_seen_in_training_share": _r(node.get("query_video_seen_in_training_share"), 4)}
    shares = [v["query_video_seen_in_training_share"] for v in cohorts.values()
              if v.get("query_video_seen_in_training_share") is not None]
    e6b = {"id": "HABS-E6B-DAY1-LOCO", "category": "pre-registered generalization (Day-1 leave-one-cohort-out)",
           "status": "HABS eye-free raw pipeline, frozen rule (exposed population)",
           "wording": _loco_wording(lo),
           "scored_cohorts": lo["scored_cohorts"], "calibration_transfers": lo["calibration_transfers"],
           "personalization_transfers": lo["personalization_transfers"], "cohorts": cohorts,
           "limitations": [f"Query videos were seen in training (share {min(shares):.3f} to {max(shares):.3f}): cohort "
                           "shift, not stimulus novelty.",
                           "Small held-out cohorts give fragile estimates: " + ", ".join(
                               f"cohort {c2} has {v['held_ids']} IDs" for c2, v in sorted(lo["cohorts"].items())
                               if v.get("status") == "scored" and v["held_ids"] < 30) + ".",
                           "Observed coverage; no exact guarantee under shift. Uncertainty is by recorded ID only, not "
                           "by video."],
           **run67, "source": sd67, "sources": both67}
    c = r67["E6"]["E6c_day1_held_theme"]
    n, iv = c["node"], c["node"]["intervals"]
    e6c = {"id": "HABS-E6C-DAY1-HELD-THEME", "category": "descriptive (reported, not gated)",
           "status": "HABS eye-free raw pipeline (exposed population)",
           "wording": "For a new person watching a theme never seen in training, Day-1 personal intervals stay "
                      "calibrated and score better than one-size intervals at budget 5.",
           "ids": n["ids"], "queries": n["queries"],
           "mae_by_budget": {k: _r(v) for k, v in n["mae_no_eye_by_budget"].items()},
           "coverage90": {x: _r(iv["90"][x]["coverage"], 4) for x in ("personal", "global")},
           "interval_gain90": _cmp(iv["90"]["global-personal"]), "rules": c["rules"],
           "flagged_minus_unflagged": _r(c["flag"]["flagged-unflagged"]),
           "limitations": ["Descriptive check at budget 5; not a gated hypothesis."], **run67, "source": s67,
           "sources": both67}
    mech = {}
    for day in ("day1", "day2"):
        mech[day] = {}
        for k, b in d67["E7"][day]["budgets"].items():
            mech[day][k] = {"interval_gain_confirmed": b["confirmed_interval_modalities"],
                            "ranking_confirmed": b["confirmed_ranking_modalities"],
                            "modalities": {mm: {"sessions": v["sessions"],
                                                "usable_support_rate": _r(v["usable_support_rate"], 3),
                                                "interval_gain_reading": v["interval_gain_reading"],
                                                "interval_gain_mean": _r(v["interval_gain_mean"], 4),
                                                "interval_gain_p_holm": _r(v["interval_gain_p_holm"], 4),
                                                "ranking_reading": v["ranking_reading"],
                                                "ranking_spearman": _r(v["ranking_spearman"], 3),
                                                "ranking_p_holm": _r(v["ranking_p_holm"], 4)}
                                           for mm, v in b["modalities"].items()}}
    e7 = {"id": "HABS-E7-MODALITY", "category": "pre-registered mechanism check (Holm-adjusted)",
          "status": "HABS eye-free raw pipeline, frozen rule (exposed population)",
          "wording": _mechanism_wording(d67["E7"]),
          "days": mech,
          "limitations": ["Holm is applied within one day and budget, separately for interval gain and ranking (four "
                          "modalities each); nothing is corrected across days, budgets or the two families.",
                          "Ranking is a Spearman correlation pooled across cross-fitting folds and includes a between-fold "
                          "component.",
                          "EDA at one slot has no usable support: its readings come from a fold-constant prior and are not "
                          "interpretable (including the Day-2 'worse' ranking reading).",
                          "The Day-2 model was trained on all days of the training IDs.",
                          "Uncertainty is by recorded ID only, not by video."],
          **run67, "source": sd67, "sources": both67}
    t2, t3 = d8["transitions"]["T2"], d8["transitions"]["T3"]
    r2, r3 = r8["E8"]["T2"], r8["E8"]["T3"]

    def tr(d, r):
        return {"ids": d["ids"], "queries": d["queries"], "source_days": d["source_days"],
                "query_key_sha256": r["query_key_sha256"],
                "mae": {k: _r(v) for k, v in r["mae"].items() if k in ("POP", "PREV_RAW", "PREV", "REST_0", "REST_5",
                                                                       "COMB_0", "COMB_5", "DONOR_0", "DONOR_5")},
                "H1": {"label": d["H1_label"], "rest0_minus_comb0": _r(d["H1_rest0_minus_comb0"]["mean"]),
                       "id_ci95": [_r(z) for z in d["H1_rest0_minus_comb0"]["id_ci95"]],
                       "donor0_minus_comb0": _r(d["H1_donor_control"]["mean"]),
                       "donor_ci95": [_r(z) for z in d["H1_donor_control"]["id_ci95"]]},
                "H2": {"label": d["H2_label"], "label_meaning": "the H1 label vocabulary applied to the five-clip contrast",
                       "rest5_minus_comb5": _r(d["H2_rest5_minus_comb5"]["mean"]),
                       "id_ci95": [_r(z) for z in d["H2_rest5_minus_comb5"]["id_ci95"]]},
                "H3": {key: {"estimate": _r(v["estimate"], 3), "id_ci95": None if v["id_ci95"] is None else
                             [_r(z, 3) for z in v["id_ci95"]]} for key, v in r["H3_survival"].items()},
                "H4": {"label": d["H4_label"], "isc90_gain": _r(d["H4_isc90_gain"]["mean"]),
                       "id_ci95": [_r(z) for z in d["H4_isc90_gain"]["id_ci95"]]}}

    e8 = {"id": "HABS-E8-CROSSDAY", "category": "pre-registered (cross-day calibration)",
          "status": "HABS eye-free raw pipeline, frozen rule (exposed population)",
          "wording": _crossday_wording(t2, r2),
          "primary": d8["primary"], "day2": tr(t2, r2), "day3": tr(t3, r3),
          "limitations": ["Tenth exposed look; Day 3 has 25 IDs from one cohort.",
                          "The wrong-person control shows target-specific (person or cohort) information, not stable "
                          "individuality; sensor re-application and belt gain are confounded.",
                          "Part of the negative result comes from EDA, which has no rest model (there the combined arm "
                          "equals the earlier-visit arm).",
                          f"The secondary five-clip result is an unadjusted test (upper bound "
                          f"{t2['H2_rest5_minus_comb5']['id_ci95'][1]:.4f}).",
                          "'No practically relevant gain' is a post hoc reading: the H1 upper bound is below the 1% "
                          "practical bar, but no equivalence rule was frozen.",
                          f"{d8['conformal_cap_hits']} conformal cap hits (location not recorded); they affect only the "
                          "interval test (H4), which is not resolved.",
                          "Uncertainty is by recorded ID only, not by video."],
          **run8, "source": sd8, "sources": both8}
    return [e6a, e6b, e6c, e7, e8]


def _degradation(r: dict, d: dict, s10: dict, sd10: dict) -> dict:
    """E10 (run 46197330913, commit b670df3), scored by its frozen scorer at the dispatched commit. Numbers come from
    the receipt or the decision; wording is generated from them. Every perturbation is synthetic."""
    e, p = r["E10"], d["primary"]
    sc = e["scenarios"]
    drop = {"DROP_EEG": "EEG", "DROP_ECG": "ECG", "DROP_EDA": "EDA", "DROP_RESP": "Respiration"}
    rows = {}
    for s, v in sc.items():
        det = v.get("detection_vs_natural") or {}
        rows[s] = {"mae": _r(v["mae"]), "respiration_mae": _r(v["respiration_mae"]),
                   "coverage90": {a: _r(v["intervals"]["90"][a]["coverage"], 4) for a in ("personal", "global", "raw")},
                   "interval_score90": {a: _r(v["intervals"]["90"][a]["interval_score"], 4) for a in ("personal", "global", "raw")},
                   "caution_share": _r(v["caution_share"], 4),
                   "detection_rate": {k: _r(det[k]["detection_rate"], 3) for k in det}}
        if s in drop:
            rows[s]["dropped_modality_coverage"] = {lv: _r(v["modality_coverage_personal"][lv][drop[s]], 4)
                                                    for lv in ("80", "90")}
    g = p["global_minus_personal_isc90"]
    resp = d["H3"]["respiration_personal_coverage90"]
    under = [f"{drop[s]} {rows[s]['dropped_modality_coverage']['90']:.3f}" for s in drop
             if rows[s]["dropped_modality_coverage"]["90"] < 0.85]
    held = [drop[s] for s in drop if rows[s]["dropped_modality_coverage"]["90"] >= 0.85]
    wording = (f"Primary (noise on every calibration clip): {p['label'].replace('_', ' ')}; personal 90% coverage "
               f"{p['personal_coverage90']:.3f}, one-size {p['global_coverage90']:.3f}, one-size minus personal interval "
               f"score {g['mean']:+.3f} (95% {g['id_ci95'][0]:+.3f} to {g['id_ci95'][1]:+.3f}). Pooled intervals stay "
               f"calibrated with one modality removed; descriptively (0.85 used as a reading, not a frozen rule), the "
               f"removed modality's own 90% intervals fall below 0.85 for {', '.join(under) or 'none'} and not for "
               f"{', '.join(held) or 'none'} (EDA rarely has usable support). A respiration-belt gain change (x2) at "
               f"calibration drops respiration coverage to {resp:.3f}, and the personal reliability score does not react.")
    return {"id": "HABS-E10-DEGRADATION", "category": "pre-registered stress test (synthetic perturbations)",
            "status": "HABS eye-free raw pipeline, frozen rule (exposed population)", "wording": wording,
            "primary": {"label": p["label"], "personal_coverage90": _r(p["personal_coverage90"], 4),
                        "global_coverage90": _r(p["global_coverage90"], 4),
                        "global_minus_personal_isc90": _r(g["mean"]), "id_ci95": [_r(z) for z in g["id_ci95"]]},
            "H2": d["H2"], "H3": {"label": d["H3"]["label"], "respiration_personal_coverage90": _r(resp, 4),
                                  "respiration_mae_change": _r(d["H3"]["respiration_mae_change"])},
            "scenarios": rows, "ids": sc["NATURAL"]["ids"], "queries": sc["NATURAL"]["queries"],
            "query_key_sha256": e["query_key_sha256"],
            "limitations": ["Every perturbation is synthetic and of a single size (noise 1 normalized unit, gain x2 in raw "
                            "log-amplitude units); not real sensor failures.",
                            "The NATURAL scenario replays the published budget-5 result deterministically; it is a "
                            "regression check, not independent confirmation.",
                            "Under noise, part of the personal widening is mechanical (noise inflates the left-out support "
                            "residuals).",
                            "H2 pools coverage over modalities; the dropped modality's own coverage is descriptive.",
                            "Eleventh exposed look; uncertainty by recorded ID only."],
            "workflow_run": 46197330913, "job": "20261128T223517-407728",
            "revision": "b670df3aa321b5e8baa257eff6ee8a42287669b1", "device": r["device"],
            "source": sd10, "sources": [s10, sd10]}


def _identifiability(r: dict, d: dict, s13: dict, sd13: dict) -> dict:
    """E13 (run 46208198025, commit d74a5aa), scored by its frozen scorer at code identical to the dispatched commit.
    Numbers come from the receipt or the decision; wording is generated from them. Gains and drops are synthetic."""
    e, b = r["E13"], r["E13"]["part_b"]
    classes = d["H3"]["classes"]
    groups = {c: [t for t, v in classes.items() if v["class"] == c] for c in ("invariant", "log_additive", "gain_sensitive")}
    drops = {"DROP_EEG": "EEG", "DROP_ECG": "ECG", "DROP_EDA": "EDA", "DROP_RESP": "Respiration"}
    own = {m: {arm: _r(b[s]["90"][arm][f"cov_{m}"], 4) for arm in ("BASE", "MAF")} for s, m in drops.items()}
    gains = {g: {arm: _r(b[f"GAIN_{g}"]["90"][arm]["resp_amp_cov"], 4) for arm in ("BASE", "RAW", "MAF_ENV")}
             for g in ("0.5", "0.71", "1.41", "2.0")}
    nat = b["NATURAL"]["90"]
    paired = b["natural_paired"]
    refuted = [t for t, v in classes.items() if v["class"] != v["derived"]]
    # descriptive reading, not a frozen rule: below the nominal 90% level before the fallback
    restored = [m for m, v in own.items() if v["BASE"] < 0.90]
    kept = [m for m in own if m not in restored]
    worst_base = min(v["BASE"] for v in gains.values())
    wording = (f"On {e['gain_sample_recordings']} real recordings re-extracted at gains 0.5-2, {len(groups['invariant'])} of "
               f"{len(classes)} targets are gain-invariant ({', '.join(groups['invariant'])}), "
               f"{len(groups['log_additive'])} follows an exact log law ({', '.join(groups['log_additive'])}) and "
               f"{len(groups['gain_sensitive'])} are gain-sensitive; the derivation was refuted for "
               f"{', '.join(refuted) or 'none'}. Construction checks: a modality-aware fallback restores the own 90% "
               f"coverage of the dropped {', '.join(restored)} (lowest {min(v['MAF'] for v in own.values()):.3f}; nominal 0.90 used as a reading; "
               f"not under-covered without it: {', '.join(kept) or 'none'}) with no natural cost, and "
               f"a declared gain range [0.5, 2] keeps respiration-amplitude coverage at or above "
               f"{min(v['MAF_ENV'] for v in gains.values()):.3f}, against {worst_base:.3f} without it.")
    return {"id": "HABS-E13-IDENTIFIABILITY", "category": "pre-registered measurement audit and construction checks",
            "status": "HABS eye-free raw pipeline, frozen rule (exposed population)", "wording": wording,
            "H3": {"label": d["H3"]["label"], "groups": groups,
                   "classes": {t: {k: (float(f"{v[k]:.3g}") if isinstance(v.get(k), float) else v.get(k))
                                   for k in ("class", "derived", "max_p95_abs", "max_availability_change")}
                               for t, v in classes.items()}},
            "H1": {"label": d["primary"]["label"], "reading": "construction check, not a new method gain",
                   "dropped_modality_cov90": own,
                   "natural_maf_minus_base_isc90": _r(paired["MAF_minus_BASE_isc90"]["mean"]),
                   "natural_maf_minus_base_ci95": [_r(z) for z in paired["MAF_minus_BASE_isc90"]["id_ci95"]]},
            "H2": {"label": d["H2"]["label"], "reading": "construction check; the widening is fixed by construction",
                   "resp_amp_cov90_by_gain": gains,
                   "natural_cost": {"pooled_isc90_maf_env_minus_base": _r(paired["MAF_ENV_minus_BASE_isc90"]["mean"]),
                                    "pooled_ci95": [_r(z) for z in paired["MAF_ENV_minus_BASE_isc90"]["id_ci95"]],
                                    "resp_amp_width90_increase": _r(b["H2_natural_cost_resp_amp"]["width90_MAF_ENV_minus_MAF"]),
                                    "resp_amp_natural_cov90": _r(nat["MAF_ENV"]["resp_amp_cov"], 4)}},
            "ids": b["sessions"], "queries": b["queries"], "query_key_sha256": b["query_key_sha256"],
            "limitations": ["Part A is an existence finding on 20 recordings (870 trial rows); how common the EEG tail is "
                            "is not established.",
                            "EEG: changes were stored as magnitudes; the quality-gate mechanism is inferred by elimination, "
                            "not causally isolated.",
                            "H1 and H2 are construction checks on a population examined twelve times; prior art: "
                            "missingness-aware conformal (Zaffran et al. 2023), robust conformal, partial identification.",
                            "The natural MAF difference is reported as non-inferiority (driven by 9 IDs), not as a gain.",
                            "Gains and drops are synthetic (drops missing at random); uncertainty by recorded ID only; "
                            "drop and gain coverages are point estimates without bootstrap intervals; Part B covers Day-2 "
                            "cohorts 2 and 3.",
                            "MAF was designed after E10 on the same data; the scorer re-derives labels with the campaign's "
                            "own frozen rules (self-consistent, not independent); no independent confirmation."],
            "workflow_run": 46208198025, "job": "20261129T005023-865aa8",
            "revision": "d74a5aa964953905b74da8adef32f4bdb085fe1e", "device": r["device"],
            "source": sd13, "sources": [s13, sd13]}


def _eeg_mechanism(r: dict, d: dict, s14: dict, sd14: dict) -> dict:
    """E14 (run 46258451066, commit ce9c285), scored by its frozen scorer at code identical to the dispatched commit.
    Numbers come from the receipt or the decision; wording is generated from them. Gains and corruptions are synthetic."""
    mech, down = r["E14"]["mechanism"], r["E14"]["downstream"]
    g = mech["gains"]
    prev = {k: {"trials_any_target_unstable": _r(v["B"]["any_target_unstable_share"], 4),
                "recordings_with_any_unstable": _r(v["recordings_with_any_unstable_share"], 4),
                "fixed_mask_max_abs": float(f"{v['C']['max_abs_normalized']:.3g}"),
                "unstable_with_mask_change": _r(v["attribution"]["unstable_with_mask_change_share"], 4),
                "ptp_gate_share_of_mask_changes": _r(v["attribution"]["with_ptp_flip_share"], 4),
                "near_gate_tertiles": {t: _r(x, 4) for t, x in v["near_gate_tertile"].items()}} for k, v in g.items()}
    q = mech["quality"]
    net = {kind: {gate: _r(q[kind][gate]["net_detection"], 4) for gate in ("A", "E", "F")} for kind in ("spike", "noise4", "nearflat")}
    lo = min(prev["0.71"]["trials_any_target_unstable"], prev["1.41"]["trials_any_target_unstable"])
    hi = max(prev["0.71"]["trials_any_target_unstable"], prev["1.41"]["trials_any_target_unstable"])
    wording = (f"On {mech['recordings']} recordings ({mech['instrumented_trials']} trial windows, synthetic gains), the four "
               f"EEG targets of the trial-window feature function lose gain invariance only through the absolute quality "
               f"mask: with the mask fixed they move "
               f"by at most {max(v['fixed_mask_max_abs'] for v in prev.values()):.1e}, and every changed trial had a "
               f"changed mask, mostly through the 150 uV peak-to-peak gate. A gain change by a factor of sqrt(2) alters at "
               f"least one EEG target beyond 0.05 in {lo:.0%}-{hi:.0%} of trials ({prev['2.0']['trials_any_target_unstable']:.0%} "
               f"at 2). A scale-free gate is exactly invariant and detects a 4x noisy channel better "
               f"({net['noise4']['E']:.3f} vs {net['noise4']['A']:.3f} net), but changes the features at natural gain "
               f"in {mech['natural_cost']['E']['any_target_differs_share']:.0%} of trials.")
    nat = down["scenarios"]
    return {"id": "HABS-E14-EEG-GAIN-MECHANISM", "category": "pre-registered measurement mechanism study",
            "status": "HABS eye-free raw pipeline, frozen rule (exposed population)", "wording": wording,
            "M": {"label": d["primary"]["label"],
                  "reading": "verifies a derivation on the real pipeline (a fixed mask is scale-invariant by algebra)"},
            "prevalence_by_gain": prev,
            "Q": {"label": d["Q"]["label"], "passing_gates": d["Q"]["passing_gates"], "failures": d["Q"]["failures"],
                  "net_detection": net,
                  "offset_rejected_share_gated": {gate: _r(q["offset"][gate]["rejected_share"], 4) for gate in ("A", "E", "F")},
                  "natural_gain_cost_E_trials_differ": _r(mech["natural_cost"]["E"]["any_target_differs_share"], 4),
                  "reading": "the scale-free gate is not validated as a replacement (natural-gain cost of unattributed "
                             "cause; offset rule passed by 0.0002; single-channel probes only; some whole-block extreme "
                             "epochs pass it, deduced from gate F)"},
            "D": {"reading": "diluted calibration-only EEG gain (about one early clip in three; about 16% of early "
                             "clips changed at gain 2); dilution and calibration robustness cannot be separated; no "
                             "uncertainty computed",
                  "early_clips_gained_share": _r(down["early_clips_gained_share"], 4),
                  "cov90_EEG": {s: _r(v["cov90_EEG"], 4) for s, v in nat.items()}},
            "instrumented_trials": mech["instrumented_trials"], "recordings": mech["recordings"],
            "anchor_trials": mech["anchor"]["trials"],
            "limitations": ["Gains and corruptions are synthetic; real equipment changes may not be pure scalings.",
                            "Scope: the trial-window EEG feature function through a reimplementation with exact parity; "
                            "the rest EEG function was not instrumented.",
                            "One trial window in three per recording (deterministic index order); recording-level "
                            "shares rest on about 15 trials per recording.",
                            "Cohort and day are confounded (Day 3 = cohort 3 only); the quality comparison collapsed to "
                            "the lowest quartile vs the rest.",
                            "Single-channel corruption probes only; whole-block artifacts were not probed.",
                            "D is diluted and leaves EEG rest priors natural.",
                            "Thirteenth look at an exposed population; a measurement study, not a model comparison.",
                            "Intervals by recording and participant bootstrap for prevalence only; cohort, day and "
                            "dose-response are point estimates.",
                            "Prior art: relative or data-driven gating (PREP, Bigdely-Shamlo et al. 2015; Autoreject, "
                            "Jas et al. 2017); the contribution is the measured mechanism and prevalence on HABS."],
            "workflow_run": 46258451066, "job": "20261129T114223-7fadbc",
            "revision": "ce9c2850fe12b5d3aca91673ffbf953c7a536d66", "device": r["device"],
            "source": sd14, "sources": [s14, sd14]}


def _individuality(r: dict, d: dict, s15: dict, sd15: dict) -> dict:
    """E15 (run 46267914835, commit d2104e3), scored by its frozen scorer at code identical to the dispatched commit.
    Numbers come from the receipt or the decision; wording is generated from them. Explanatory, exposed population."""
    a = r["E15"]["analysis"]
    tg = a["targets"]
    passing = r["E15"]["decisions"]["h1_passing_targets"]
    per = {t: {"gain_class": n["gain_class"], "rho_ws": _r(n["R"]["rho_ws"], 4), "rho_cd": _r(n["R"]["rho_cd"], 4),
               "rho_cd_ci95": [_r(x, 4) for x in n["R"]["rho_cd_ci95"]], "rho_cd_perm_p": _r(n["R"]["rho_cd_perm_p"], 4),
               "session_specific_share": _r(n["R"]["session_specific_share"], 4),
               "rho_cd_R_plus": _r(n["R_plus"]["rho_cd"], 4), "retained_fraction": _r(n["H3_retained_fraction"], 4),
               "people_both_days": n["R"]["people_both_days"]} for t, n in tg.items()}
    cds = [per[t]["rho_cd"] for t in passing]
    wss = [per[t]["rho_ws"] for t in passing]
    ret = [per[t]["retained_fraction"] for t in passing]
    people = sorted({per[t]["people_both_days"] for t in TARGET_ORDER_E15})
    wording = (f"After removing the video effect, {len(passing)} of {len(tg)} targets carry a person-stable signal from "
               f"Day 1 to Day 2 (rho {min(cds):.2f}-{max(cds):.2f}, beyond a within-cohort wrong-donor null; "
               f"{people[0]}-{people[-1]} people). Within-session reliability exceeds the cross-day value for "
               f"{sum(w > c for w, c in zip(wss, cds))} of these {len(passing)} targets (up to {max(wss):.2f}), so part "
               f"of single-session individuality appears session-specific. "
               f"Removing a linear, pooled effect of each trial's own arousal and valence keeps "
               f"{min(ret):.1%}-{max(ret):.1%} of the cross-day correlation (people were not matched on reported "
               f"experience). Whether gain-exposed targets are more session-specific was not resolved.")
    return {"id": "HABS-E15-INDIVIDUAL-PERSISTENCE", "category": "pre-registered explanatory repeated-measures analysis",
            "status": "HABS eye-free raw pipeline, frozen rule (exposed population)", "wording": wording,
            "H1": d["primary"]["label"], "H2": d["H2"], "H3": d["H3"], "H4": d["H4"],
            "H2_delta": {k: (_r(v, 4) if isinstance(v, float) else v) for k, v in (d.get("H2_delta") or {}).items()
                         if k in ("status", "delta", "finite_resample_share", "unstable_targets")},
            "h1_passing_by_class": d["h1_passing_by_class"], "targets": per,
            "trials": a["trials"], "recorded_ids": a["recorded_ids"],
            "reading": ("person-stable signal = response and stable measurement properties of the person (anatomy, "
                        "skin, setup); within-cohort; R+ is a linear, pooled, retrospective adjustment"),
            "limitations": ["Fourteenth look at an exposed population; within-cohort individuality, not independent "
                            "confirmation.",
                            "Every Day-1 video also appears on Day 2 (set level); shared playlist or batch offsets within "
                            "cohort were not removed.",
                            "Persistence includes stable measurement properties; it is not proof of a psychological or "
                            "neural trait.",
                            "R+ removes only a linear pooled effect of own ratings.",
                            "92-94 paired people (59 for EDA); Day 2 vs Day 3 rests on 20 people and is descriptive.",
                            "H2 unstable under the pre-registered rule; H4 not run (57 people; a sample-size gate of "
                            "3 x K x d = 96 in the pinned code, not stated in FREEZE_E15.md).",
                            "Only cohorts 2 and 3 contribute paired people.",
                            "The playlist group may be a person-level factor; centering and the permutation null do not "
                            "condition on it.",
                            "Session means may reflect person-stable trial count, session length, missingness and data "
                            "quality; no covariate control.",
                            "Session-specific shares compare all sessions (within) with paired sessions (cross-day); "
                            "matched values differ.",
                            "clean_2_2_change passes H1 marginally (p = 0.0045 vs 0.005)."],
            "workflow_run": 46267914835, "job": "20261129T133221-c8d523",
            "revision": "d2104e3085332b1c2d9b0492909d0ff7b3851d80", "device": r["device"],
            "source": sd15, "sources": [s15, sd15]}


TARGET_ORDER_E15 = ("clean_0_1_relative", "clean_2_2_relative", "clean_1_3_relative", "clean_2_2_change",
                    "heart_rate_change", "rr_mad", "eda_rise", "eda_late_change", "resp_log_amplitude",
                    "resp_late_amp_ratio")


def _split_conformal(r: dict, d: dict, s16: dict, sd16: dict) -> dict:
    """E16 (run 46278657569, commit a285275), scored by its frozen scorer at code identical to the dispatched commit.
    Numbers come from the receipt or the decision; wording is generated from them."""
    a = r["E16"]["analysis"]
    lv = {k: a["levels"][k] for k in ("90", "80")}
    arms = ("CF", "SPLIT_SUB", "SPLIT_POOLED", "MAX_SCORE")
    tab = {k: {arm: {"cov": _r(n[arm]["cov"], 4), "cov_ci95": [_r(x, 4) for x in n[arm]["cov_ci95"]],
                     "joint": _r(n[arm]["joint"], 4), "joint_ci95": [_r(x, 4) for x in n[arm]["joint_ci95"]],
                     "isc": _r(n[arm]["isc"], 4), "wid": _r(n[arm]["wid"], 4),
                     "min_coordinate_cov": _r(n[arm]["min_coordinate_cov"], 4)} for arm in arms}
           for k, n in lv.items()}
    rel_pt, rel_ci = lv["90"]["isc_rel_change_sub_vs_cf"]
    mae_pt, mae_ci = lv["90"]["mae_rel_change_split_vs_cf"]
    n90 = tab["90"]
    wording = (f"On {a['sessions']} Day-2 sessions ({a['queries']} queries), a proper participant split with one "
               f"query per calibration ID (finite-sample guarantee under ID exchangeability; about 27 Day-2 "
               f"calibration IDs per fold) covers {n90['SPLIT_SUB']['cov']:.3f} at 90% but costs {rel_pt:+.1%} "
               f"interval score over the incumbent cross-fitted intervals [{rel_ci[0]:+.1%}, {rel_ci[1]:+.1%}], which "
               f"cover {n90['CF']['cov']:.3f}; the same split with a pooled quantile costs "
               f"{n90['SPLIT_POOLED']['isc'] / n90['CF']['isc'] - 1:+.1%}, and most of the extra width is in EDA rise. "
               f"Incumbent 90% intervals cover all evaluated coordinates of a query together only "
               f"{n90['CF']['joint']:.0%} of the time; a max-standardized joint interval reaches "
               f"{n90['MAX_SCORE']['joint']:.3f} (target not met under the frozen rule) at "
               f"{n90['MAX_SCORE']['wid'] / n90['SPLIT_SUB']['wid']:.2f}x the width of the guaranteed per-coordinate "
               f"intervals. "
               f"Bonferroni is infeasible at this calibration size (calibration folds of "
               f"{a['split']['cal_ids_by_fold'][0]} IDs, of whom only those with a Day-2 session calibrate; that count "
               f"was not recorded).")
    return {"id": "HABS-E16-SPLIT-CONFORMAL", "category": "pre-registered uncertainty validity study",
            "status": "HABS eye-free raw pipeline, frozen rule (exposed population)", "wording": wording,
            "H1": d["primary"]["label"], "H2a": d["H2a"], "H2b": d["H2b"], "H2c": d["H2c"],
            "isc_rel_change_split_vs_cf_90": [_r(rel_pt, 4), [_r(x, 4) for x in rel_ci]],
            "mae_rel_change_split_vs_cf": [_r(mae_pt, 4), [_r(x, 4) for x in mae_ci]],
            "levels": tab, "sessions": a["sessions"], "queries": a["queries"],
            "query_key_sha256": a["query_key_sha256"], "calibration_ids_by_fold": a["split"]["cal_ids_by_fold"],
            "reading": ("the incumbent intervals stay empirically calibrated, conformal-style (cross-fitted), never "
                        "'guaranteed'; near-nominal and slightly conservative on the exposed population (repeats E13); "
                        "the H1 cost is of this construction at about 27 calibration IDs, not an intrinsic price of "
                        "validity; H2a is gated on SPLIT_SUB joint coverage; MAX_SCORE joint coverage is below "
                        "nominal at 80%"),
            "limitations": ["Fifteenth look at an exposed population; no hand-in or engine default changes.",
                            "Guarantee assumes exchangeable participant IDs; cohorts 2 and 3 pooled, stimuli shared.",
                            "ID bootstrap is conditional on the realized FIT/CAL split and ignores video crossing.",
                            "Realized per-coordinate coverage of the guaranteed construction varies (lowest 0.862; "
                            "seed range 0.885-0.922 pooled).",
                            "CF here uses E16's metric code; it is not a replication of E13 BASE.",
                            "SPLIT_POOLED over-covers and carries no exact guarantee.",
                            "Seed sensitivity varies only the draw seed, not the split.",
                            "At 80% SPLIT_SUB covers 0.789 with lowest coordinate 0.698 and 13.8% of IDs more than 10 "
                            "points under; MAX_SCORE joint coverage is 0.748.",
                            "The effective calibration size (CAL IDs with a Day-2 session) was not recorded; expected "
                            "about 27 per fold; all-infinite Bonferroni thresholds at 80% imply fewer than 49."],
            "workflow_run": 46278657569, "job": "20261129T153030-317d33",
            "revision": "a285275ba6b3d4f018c1d6fccb90290da7f05ded", "device": r["device"],
            "source": sd16, "sources": [s16, sd16]}


def _information_time(r: dict, d: dict, s17: dict, sd17: dict) -> dict:
    """E17 (run 46295256806, commit 7ec0fd9), scored by its frozen scorer at code identical to the dispatched commit.
    Numbers come from the receipt or the decision; wording is generated from them."""
    e = r["E17"]
    ev, agree = e["replication"]["evaluation"], e["replication"]["agreement"]
    pre = {t: {k: e["prefix"][t][k] for k in ("recordings", "calibration_rows_compared", "calibration_rows_differing",
                                              "query_rows_with_finite_reference", "query_rows_changed_share", "label")}
           for t in ("CURATED", "PREPROCESSED")}
    eeg = [agree["targets"][t]["pearson_r"] for t in agree["targets"] if t.startswith("clean_")]
    body = [agree["targets"][t]["pearson_r"] for t in agree["targets"] if not t.startswith("clean_")]
    pa = r["part_a"]
    wording = (f"In {pre['CURATED']['recordings']} sampled recordings per tier, zeroing every emotion-video sample from "
               f"the first query onward left all {pre['CURATED']['calibration_rows_compared']} calibration rows "
               f"bit-identical (our extraction is trial-window-local). For the Day-2 budget-5 endpoint (cohorts 2-3), "
               f"recomputing from the organizer-labelled CURATED files ({pa['curated_complete_recordings']} of "
               f"{pa['eligible_recordings']} recordings), whose processing changes our EEG features relative to "
               f"PREPROCESSED (r {min(eeg):.3f}-{max(eeg):.3f}; other targets r >= {min(body):.3f}), reproduces 90% "
               f"coverage ({ev['C']['cov90']:.3f} vs {ev['P']['cov90']:.3f}) and the five-clip personalization gain "
               f"({ev['C']['gain']:.1%} vs {ev['P']['gain']:.1%}; difference {100 * ev['gain_delta_C_minus_P']:+.1f} "
               f"points [{100 * ev['gain_delta_ci95'][0]:+.1f}, {100 * ev['gain_delta_ci95'][1]:+.1f}]) on "
               f"{ev['matched_ids']} IDs. The E3-E5 hand-in headline was not re-tested.")
    return {"id": "HABS-E17-INFORMATION-TIME", "category": "pre-registered information-time and dependence study",
            "status": "HABS eye-free raw pipeline, frozen rule (exposed population)", "wording": wording,
            "H1": d["H1"], "H2": d["primary"]["label"], "prefix": pre,
            "part_a": {k: r["part_a"][k] for k in ("eligible_recordings", "curated_complete_recordings")}
                      | {"preprocessed_documentation_files": len(r["part_a"]["preprocessed_documentation"])},
            "agreement_pearson_r": {t: _r(v["pearson_r"], 4) for t, v in agree["targets"].items()},
            "evaluation": {side: {k: (_r(v, 4) if isinstance(v, float) else [_r(x, 4) for x in v])
                                  for k, v in ev[side].items()} for side in ("P", "C")}
                          | {"gain_delta_C_minus_P": _r(ev["gain_delta_C_minus_P"], 4),
                             "gain_delta_ci95": [_r(x, 4) for x in ev["gain_delta_ci95"]],
                             "matched_ids": ev["matched_ids"], "matched_queries": ev["matched_queries"],
                             "matched_cells": ev["matched_cells"], "matched_cells_by_target": ev["matched_cells_by_target"],
                             "query_key_sha256": ev["query_key_sha256"]},
            "reading": ("for the E13 BASE Day-2 budget-5 endpoint (cohorts 2-3, coverage and the MAE gain), "
                        "PREPROCESSED-specific processing is not needed; the E3-E5 hand-in headline was not re-tested; "
                        "upstream steps are not shown causal; leaks shared by both tiers are not excluded"),
            "limitations": ["CURATED is organizer-labelled; its export, segmentation, timing and record maps are not "
                            "verified by us.",
                            "Containment is trial-window-level: in-window filtering is zero-phase.",
                            "Part B covers extraction only, not the engine.",
                            "No PREPROCESSED documentation was found in the scanned locations; upstream steps remain "
                            "undocumented.",
                            "A PREPROCESSED-specific inflation offset by extra CURATED noise is not excluded; the CURATED "
                            "gain is at most about 17% smaller than the PREPROCESSED gain.",
                            "Participant bootstrap only (no by-video uncertainty); outer folds are assumed identical "
                            "across pathways (participant-hashed, not recorded).",
                            "EDA availability is about 2.5 points lower in CURATED; the cause is not recorded.",
                            "Sixteenth look at an exposed population (Day 2, cohorts 2-3); a dependence check, not "
                            "independent confirmation.",
                            "Gain is compared within each pathway; CURATED targets are a different definition.",
                            "The support-boundary prefix check (order >= 6) found 0 differing rows but is 'insufficient' "
                            "by its 100-row minimum (96 rows)."],
            "workflow_run": 46295256806, "job": "20261129T182720-ca623d",
            "revision": "7ec0fd9f9fa2e0bd478f223e4db8742a54fa7fe3", "device": r["device"],
            "source": sd17, "sources": [s17, sd17]}


def _reactivity(r: dict, d: dict, s18: dict, sd18: dict) -> dict:
    """E18 (run 46312191656, commit e7ffb22), scored by its frozen scorer at code identical to the dispatched commit.
    Numbers come from the receipt or the decision; wording is generated from them."""
    a = r["E18"]["analysis"]
    P = a["P"]
    keep = ("people_both_days", "rho_react", "rho_react_ci95", "rho_react_perm_p", "rho_react_standardized",
            "rho_react_standardized_ci95", "rho_level", "rho_react_given_level", "rho_react_without_shared_themes",
            "rho_react_without_shared_themes_ci95", "within_session_half_r_matched", "cross_day_half_r",
            "population_reactivity_units_per_sd", "population_reactivity_ci95", "h1_pass")
    rd = lambda v: (_r(v, 4) if isinstance(v, float) else [(_r(x, 4) if isinstance(x, float) else x) for x in v]
                    if isinstance(v, list) else v)
    per = {t: {k: rd(n.get(k)) for k in keep} | {"shuffle_null_95": rd((n.get("shuffle_null_rho_react_quantiles") or {}).get("0.95"))}
           for t, n in P.items()}
    passing = r["E18"]["decisions"]["h1_passing"]
    if sorted(passing) != ["clean_2_2_relative", "rr_mad"] or sorted(passing) != sorted(t for t in P if P[t]["h1_pass"]):
        raise SystemExit("E18 reading below was written for the H1 passes clean_2_2_relative and rr_mad")
    nonzero = [t for t, n in P.items() if n["rho_react_ci95"][0] is not None and n["rho_react_ci95"][0] > 0]
    robust_pop = [t for t, n in P.items() if n["population_reactivity_ci95"] and n["population_reactivity_ci95"][0] is not None
                  and (n["population_reactivity_ci95"][0] > 0 or n["population_reactivity_ci95"][1] < 0)]
    dl = a["H2_delta"]
    excl35 = [t for t, n in P.items() if n["rho_react_ci95"][1] is not None and n["rho_react_ci95"][1] < 0.35]
    wording = (f"Within-session slopes of {len(P)} physiological targets on an external stimulus property (a video's "
               f"arousal rated by other participants) are non-zero at population level for {len(robust_pop)} targets "
               f"(conditional on this video set). Single-session slope estimates are too unreliable to serve as "
               f"individual trait measures: {len(P) - len(passing)} of {len(P)} targets fail the frozen cross-day test, "
               f"and a cross-day correlation of 0.35 or more is excluded for {len(excl35)}. Of the "
               f"{len(passing)} formal passes ({', '.join(sorted(passing))}), the reading (post hoc) is: rr_mad is not "
               f"separable from heavy-tailed slope noise, and clean_2_2_relative is a reproducible within-session EEG "
               f"slope whose source (arousal reactivity, theme affinity or gain) is not identified. Observed level "
               f"estimates are more reproducible than slope estimates ({dl['delta']:+.2f} "
               f"[{dl['delta_ci95'][0]:+.2f}, {dl['delta_ci95'][1]:+.2f}]), as expected.")
    return {"id": "HABS-E18-INDIVIDUAL-REACTIVITY", "category": "pre-registered explanatory reliability analysis",
            "status": "HABS eye-free raw pipeline, frozen rule (exposed population)", "wording": wording,
            "H1": d["primary"]["label"], "H2": d["H2"], "H3": d["H3"], "H4": d["H4"],
            "H2_delta": {"delta": _r(dl["delta"], 4), "delta_ci95": [_r(x, 4) for x in dl["delta_ci95"]]},
            "targets": per, "robust_population_reactivity": robust_pop, "rho_react_ci_above_zero": nonzero,
            "cross_pathway_slope_r": {t: _r(v["r_slope_P_vs_C"], 4) for t, v in (a.get("cross_pathway") or {}).items()},
            "trials": a["trials"], "recorded_ids": a["recorded_ids"],
            "reading": ("author's post hoc reading, not extracted: rr_mad lies inside its stimulus-shuffle null range and "
                        "its H4 flag is a p-threshold artefact; clean_2_2_relative is a reproducible slope of unidentified "
                        "source (the A3 shared-theme check is inconclusive); H2 compares the reliability of estimates and is "
                        "expected; the stability of latent reactivity is not determined"),
            "limitations": ["Seventeenth look at an exposed population; explanatory, not confirmatory.",
                            "Reactivity is linear in one external property (arousal from other participants' ratings).",
                            "Participant bootstrap conditional on the video sample; OLS standard errors ignore trial "
                            "autocorrelation (descriptive corrected rho only).",
                            "Minimum detectable cross-day correlation is about 0.35 at n ~ 92 and above 0.43 for EDA "
                            "(n = 55); smaller reproducible differences are not excluded.",
                            "Population reactivity averages all eligible sessions, not only paired people; no multiplicity "
                            "control across descriptive intervals.",
                            "Shuffle null: 200 draws, descriptive; permutation p has Monte Carlo error near 0.005; Pearson "
                            "rho is fragile to heavy-tailed slopes.",
                            "71.5% of trials share a theme with the person's other day; the reduced variant keeps at most "
                            "about 28.5% of trials.",
                            "Day 1 vs Day 2, cohorts 2-3 only; 55 people for EDA.",
                            "Prior art: Hedge et al. 2018, Chen et al. 2021, Judd et al. 2012, Lykken and Venables 1971; "
                            "the contribution is the physiological evidence and its acquisition-aware reading."],
            "workflow_run": 46312191656, "job": "20261129T212720-360859",
            "revision": "e7ffb224795b1884c10c7185a479c8d1a92cfabb", "device": r["device"],
            "source": sd18, "sources": [s18, sd18]}


def build(root: Path) -> dict:
    ws = _Workspace(root)
    src = lambda alias: {"file": alias, "sha256": _sha(ws / alias)}
    rec = json.loads((ws / RERUN).read_text(encoding="utf-8"))
    claims = []
    strict = rec["session/pre_video/held_id/strict"]["matched"]["budgets"]["5"]["no_eye"]
    claims.append({
        "id": "PRED-STRICT-B5", "category": "historical", "status": "H100 measured (exposed population)",
        "wording": "Historical strict benchmark: M13 is the lowest measured no-eye MAE; M18 equals it within 0.01%.",
        "protocol": "pre-video, held ID, strict complete-case (pupil-conditioned population), budget 5, no-eye scoring",
        "population": {"ids": strict["ids"], "queries": strict["queries"]}, "metric": "normalized MAE (lower is better)",
        "values": {k: _r(v) for k, v in sorted(strict["mae"].items(), key=lambda kv: kv[1]) if k != "full"},
        "contrasts": {k: _cmp(strict["comparisons"][k]) for k in ("M13-M18", "M7-M13", "M10-M13")},
        "derived": {"M0_to_M13_percent": _r(100 * (strict["mae"]["M0"] - strict["mae"]["M13"]) / strict["mae"]["M0"], 2)},
        "limitations": ["Population is complete-case on 12 coordinates including pupil: eye availability decides who is "
                        "scored, although pupil is not scored.", "Exposed: seventh look at the non-C1 data.",
                        "M7 remains the formally retained champion; M13 failed its advancement gate."],
        "revision": REV, "job": JOB, "source": src(RERUN)})
    avail = rec["session/pre_video/held_id/available"]["matched"]["budgets"]
    curve = {}
    for b in ("0", "1", "3", "5", "10"):
        node = (avail.get(b) or {}).get("no_eye")
        if node:
            curve[b] = {"ids": node["ids"], "queries": node["queries"],
                        "mae": {m: _r(node["mae"][m]) for m in ("M0", "M11", "M13", "M18") if m in node["mae"]}}
    claims.append({
        "id": "PRED-AVAIL-BUDGET", "category": "historical", "status": "H100 measured (exposed population)",
        "wording": "Available-coordinate design, budget 5: M18 (the engine's point predictor) equals M13 within 0.01%.",
        "protocol": "pre-video, held ID, available coordinates, no-eye scoring; budgets are nominal support slots",
        "metric": "normalized MAE", "values": curve,
        "contrast_b5": _cmp(avail["5"]["no_eye"]["comparisons"]["M13-M18"]),
        "limitations": ["H100 receipts store no-eye scores only at budget 5; other budgets hold an aggregate that includes "
                        "pupil and is deliberately not shown. The no-eye budget curve comes from local E2 (REL-C2-BUDGETS).",
                        "Do not compare with the strict design: different populations.",
                        "Nominal slots are not usable clips (repeats and missing slots do not calibrate).",
                        "Denominators can differ between budgets; compare models within a budget."],
        "revision": REV, "job": JOB, "source": src(RERUN)})
    cd = rec["session/pre_video/held_id/strict"]["matched"]["budgets"]["0"]["cross_day_domains"]["no_eye"]
    claims.append({
        "id": "REST-CROSSVISIT", "category": "historical", "status": "H100 pre-registered mechanism test (exposed)",
        "wording": "About half of the resting-state benefit carries over to another visit; another person's rest hurts.",
        "protocol": "pre-video, held ID, strict, budget 0, cross-day subset (all arms on identical queries), no-eye",
        "population": {"ids": cd["ids"], "queries": cd["queries"]}, "metric": "normalized MAE gain (positive = better)",
        "contrasts": {"same_session_rest (M17->M13)": _cmp(cd["comparisons"]["M17-M13"]),
                      "previous_visit_rest (M17->M15)": _cmp(cd["comparisons"]["M17-M15"]),
                      "session_specific_extra (M15->M13)": _cmp(cd["comparisons"]["M15-M13"]),
                      "other_person_rest (M17->M16)": _cmp(cd["comparisons"]["M17-M16"])},
        "derived": {"retention": _r(cd["comparisons"]["M17-M15"]["gain"] / cd["comparisons"]["M17-M13"]["gain"], 3)},
        "limitations": ["Mechanism test at zero support; not a decomposition into stable traits.",
                        "Pre-registered label was MIXED.", "Strict population is pupil-conditioned."],
        "revision": "3dd3c23 (values unchanged at 56bb131)", "job": JOB, "source": src(RERUN)})
    for key, cid, design in (("reliability/pre_video/held_id/available", "REL-H100-B5", "held ID"),
                             ("reliability/pre_video/held_theme/available", "REL-H100-DOUBLE-UNSEEN", "held theme")):
        n = rec[key]["reliability"]
        iv = n["intervals"]
        claims.append({
            "id": cid, "category": "exposed-development replication" if cid == "REL-H100-B5" else "descriptive",
            "status": "H100 pre-registered" + (" (primary; labels match local C2)" if cid == "REL-H100-B5" else
                                               " (reported, not gated)"),
            "wording": ("With 5 nominal calibration slots, a session's own residual spread gives calibrated intervals with lower "
                        "interval score than one-size intervals, and ranks sessions by reliability." if cid == "REL-H100-B5"
                        else "The same intervals stay calibrated for a new person watching a new theme."),
            "protocol": f"pre-video, {design}, available coordinates, no-eye, budget 5, participant-cluster conformal",
            "population": {"ids": n["ids"], "queries": n["queries"]},
            "intervals": {lv: {"coverage": {a: _r(iv[lv][a]["coverage"], 4) for a in ("personal", "global", "raw", "shuffled")},
                               "coverage_ci95_personal": [_r(v, 4) for v in iv[lv]["personal"]["coverage_ci95"]],
                               "width": {a: _r(iv[lv][a]["width"], 4) for a in ("personal", "global", "raw", "shuffled")},
                               "interval_score": {a: _r(iv[lv][a]["interval_score"], 4) for a in ("personal", "global", "raw", "shuffled")},
                               "ids_under_by_10pp": {a: iv[lv][a]["ids_under_by_10pp"] for a in ("personal", "global", "raw", "shuffled")},
                               "gains": {c: {"percent": _r(iv[lv][f"{c}-personal"]["percent"], 3),
                                             "id_ci95": [_r(v) for v in iv[lv][f"{c}-personal"]["id_ci95"]]}
                                         for c in ("global", "shuffled", "raw")},
                               "modality_interval_score": {a: {m: _r(v, 4) for m, v in iv[lv][a]["modality_interval_score"].items()}
                                                           for a in ("personal", "global")},
                               "modality_coverage_personal": {m: _r(v, 4) for m, v in iv[lv]["personal"]["modality_coverage"].items()}}
                          for lv in ("80", "90")},
            "selective": {"aurc": {k: _r(v) for k, v in n["selective"]["aurc"].items()},
                          "r50": {k: _r(v) for k, v in n["selective"]["r50"].items()},
                          "random-personal_aurc": {"percent": _r(n["selective"]["random-personal_aurc"]["percent"], 3),
                                                   "id_ci95": [_r(v) for v in n["selective"]["random-personal_aurc"]["id_ci95"]]},
                          "spearman_personal_score_vs_error": _r(n["selective"]["spearman_personal_score_vs_L5"], 3),
                          "keep_reliable_half_gain": _cmp(n["selective"]["full-r50_personal"]),
                          "raw_minus_personal_aurc": {"gain": _r(n["selective"]["raw-personal_aurc"]["gain"]),
                                                      "id_ci95": [_r(v) for v in n["selective"]["raw-personal_aurc"]["id_ci95"]]}},
            "acquisition": {"mean_gain_5_to_10_percent": _r(n["acquisition"]["mean_gain_5_to_10_percent"], 3),
                            "guided_at_half": {"value": _r(n["acquisition"]["personal@0.5"]["value"]),
                                               "id_ci95": [_r(v) for v in n["acquisition"]["personal@0.5"]["id_ci95"]]},
                            "spearman_score_vs_gain": _r(n["acquisition"]["spearman_personal_score_vs_gain"], 3),
                            "guided_share_of_oracle_at_half": _r(n["acquisition"]["personal@0.5"]["share_of_oracle"], 3)},
            "conformal_cap_hits": n["conformal_cap_hits"], "tau_fallbacks": n.get("tau_fallbacks"),
            "limitations": ["Seventh exposed look; pooled sample, 81% cohort 2; not independent confirmation.",
                            "Coverage is marginal over IDs and per coordinate (cross-fitted, no exact guarantee).",
                            "Selected-half error is a subset error, not a whole-population improvement.",
                            "Computed on CPU inside the HABS H100 job; GPU use by this endpoint is not claimed."],
            "revision": REV, "job": JOB, "source": src(RERUN)})
    dec = json.loads((ws / DECISION).read_text(encoding="utf-8"))
    p = dec["primary"]
    claims.append({
        "id": "REL-H100-DECISION", "category": "historical", "status": "frozen scorer output",
        "wording": "Pre-registered decision on H100: R1, R2, R3, S1 pass; S2 (leave-one-out beats raw) and A1 (guided "
                   "acquisition) fail. Every rule outcome and all four labels match the local C2 study.",
        "rules": {k: p[k] for k in ("R1_validity", "R2_sharper_than_global", "R3_beats_shuffled", "S1_selective",
                                   "S2_loo_beats_raw_ranking", "A1_guided_acquisition")},
        "labels": {k: p[k] for k in ("label_replicates_local_reliability", "label_hard_is_not_fixable", "label_ranking",
                                     "label_guided_acquisition_helps")},
        "run_valid": dec["run_valid"], "revision": REV, "job": JOB, "source": src(DECISION)})
    if (ws / DECISION_V5).exists():
        v5 = json.loads((ws / DECISION_V5).read_text(encoding="utf-8"))
        claims.append({
            "id": "VAL-SCORER-V5", "category": "validity correction", "status": "verified locally",
            "wording": "The frozen V5 rule (0 conformal cap hits) was not enforced by the scorer; enforcing it leaves the "
                       "H100 decision byte-identical (0 cap hits).",
            "identical_to_historical_decision": _sha(ws / DECISION_V5) == _sha(ws / DECISION),
            "run_valid": v5["run_valid"], "source": src(DECISION_V5)})
    if (ws / LOCAL).exists():
        loc = json.loads((ws / LOCAL).read_text(encoding="utf-8"))
        claims.append({
            "id": "ENG-EYEFREE-PARITY", "category": "validity", "status": "local C2 (exposed development cohort)",
            "wording": "The engine, which never receives an eye column, reproduces the published M18 reliability path bit for "
                       "bit on C2 (identity on H100 was later shown by E3, claim H100-EYEFREE-E3).",
            "pass": loc["E1"]["pass"], "max_abs_difference": loc["E1"]["max_abs_difference"],
            "queries_only_original": loc["E1"]["queries_only_original"],
            "queries_only_original_with_finite_non_eye_target": loc["E1"]["queries_only_original_with_finite_non_eye_target"],
            "data": loc["data"], "source": src(LOCAL)})
        budgets = {}
        for k, v in loc["E2"].items():
            iv, sel = v["node"]["intervals"], v["node"]["selective"]
            budgets[k] = {"ids": v["node"]["ids"], "queries": v["node"]["queries"],
                          "mean_usable_support_clips": _r(v["mean_usable_support_clips"], 2),
                          "mae": _r(v["node"]["mae_no_eye_by_budget"]["5"]),
                          "coverage": {lv: {a: _r(iv[lv][a]["coverage"], 4) for a in ("personal", "global")} for lv in iv},
                          "interval_score_gain_vs_global_percent": {lv: _r(iv[lv]["global-personal"]["percent"], 3) for lv in iv},
                          "interval_score_gain_vs_global_ci95": {lv: [_r(x) for x in iv[lv]["global-personal"]["id_ci95"]] for lv in iv},
                          "interval_score_gain_vs_global_ci95_percent": {lv: [_r(100 * x / iv[lv]["global"]["interval_score"], 3)
                                                                         for x in iv[lv]["global-personal"]["id_ci95"]] for lv in iv},
                          "raw_minus_personal_percent": {lv: _r(iv[lv]["raw-personal"]["percent"], 3) for lv in iv},
                          "aurc_gain_vs_random_percent": _r(sel["random-personal_aurc"]["percent"], 3),
                          "aurc_gain_ci95": [_r(x) for x in sel["random-personal_aurc"]["id_ci95"]],
                          "flag": v["flag"], "rules": v["rules"], "cap_hits": v["node"]["conformal_cap_hits"]}
        claims.append({
            "id": "REL-C2-BUDGETS", "category": "exposed-development (new endpoint)", "status": "local C2 pre-registered, exploratory",
            "wording": "How much calibration a session needs before its own residuals improve intervals and flags.",
            "protocol": "pre-video, held ID, available, no-eye; budgets 0/1/3/5/10 on identical queries (order > 10)",
            "budgets": budgets,
            "limitations": ["32 IDs, one exposed cohort; exploratory only.",
                            "At budget 0 personal equals global by construction."], "source": src(LOCAL)})
    if LOCAL_F1 in ws.map and (ws / LOCAL_F1).exists():
        claims.append(_one_slot(json.loads((ws / LOCAL_F1).read_text(encoding="utf-8")), src(LOCAL_F1)))
    if LOCAL_F2 in ws.map and (ws / LOCAL_F2).exists():
        f2 = json.loads((ws / LOCAL_F2).read_text(encoding="utf-8"))
        claims.append({
            "id": "REL-C2-MODALITY", "category": "exposed-development (descriptive mechanism check)",
            "status": "local C2, frozen before the run (FREEZE_F2.md), descriptive",
            "wording": "At one calibration slot the interval gain is resolved only for ECG; the first clip's residual size "
                       "tracks later error size for cardiac and respiratory coordinates.",
            "budget": 1, "level": 90,
            "interval_gain_by_modality": {k: {"ids": v["ids"], "percent_of_global": _r(v["percent_of_global"], 2),
                                              "id_ci95": None if v["id_ci95"] is None else [_r(x) for x in v["id_ci95"]],
                                              "reading": v["reading"]} for k, v in f2["interval_gain_by_modality"].items()},
            "slot1_residual_vs_later_error": {k: {"sessions": v["sessions"], "mean_spearman": _r(v["mean_spearman"], 3),
                                                  "id_ci95": None if v["id_ci95"] is None else [_r(x, 3) for x in v["id_ci95"]],
                                                  "reading": v["reading"]} for k, v in f2["slot1_residual_vs_later_error"].items()},
            "limitations": ["32 IDs, one exposed cohort; descriptive, four modalities without multiplicity correction.",
                            "EDA: the association is undefined (no variation in any draw) and the interval gain is exactly 0; "
                            "the reason (for example no usable EDA value at slot 1) was not verified.",
                            "A positive association is not a causal mechanism."],
            "source": src(LOCAL_F2)})
    if EYEFREE in ws.map and (ws / EYEFREE).exists():
        claims += _eyefree(json.loads((ws / EYEFREE).read_text(encoding="utf-8")),
                           json.loads((ws / EYEFREE_DECISION).read_text(encoding="utf-8")), src(EYEFREE), src(EYEFREE_DECISION))
    if all(alias in ws.map and (ws / alias).exists() for alias in (E67, E67_DECISION, E8_RECEIPT, E8_DECISION)):
        load = lambda alias: json.loads((ws / alias).read_text(encoding="utf-8"))  # noqa: E731
        claims += _campaigns(load(E67), load(E67_DECISION), load(E8_RECEIPT), load(E8_DECISION),
                             src(E67), src(E67_DECISION), src(E8_RECEIPT), src(E8_DECISION))
    if all(alias in ws.map and (ws / alias).exists() for alias in (E10_RECEIPT, E10_DECISION)):
        claims.append(_degradation(json.loads((ws / E10_RECEIPT).read_text(encoding="utf-8")),
                                   json.loads((ws / E10_DECISION).read_text(encoding="utf-8")),
                                   src(E10_RECEIPT), src(E10_DECISION)))
    if all(alias in ws.map and (ws / alias).exists() for alias in (E13_RECEIPT, E13_DECISION)):
        claims.append(_identifiability(json.loads((ws / E13_RECEIPT).read_text(encoding="utf-8")),
                                       json.loads((ws / E13_DECISION).read_text(encoding="utf-8")),
                                       src(E13_RECEIPT), src(E13_DECISION)))
    if all(alias in ws.map and (ws / alias).exists() for alias in (E14_RECEIPT, E14_DECISION)):
        claims.append(_eeg_mechanism(json.loads((ws / E14_RECEIPT).read_text(encoding="utf-8")),
                                     json.loads((ws / E14_DECISION).read_text(encoding="utf-8")),
                                     src(E14_RECEIPT), src(E14_DECISION)))
    if all(alias in ws.map and (ws / alias).exists() for alias in (E15_RECEIPT, E15_DECISION)):
        claims.append(_individuality(json.loads((ws / E15_RECEIPT).read_text(encoding="utf-8")),
                                     json.loads((ws / E15_DECISION).read_text(encoding="utf-8")),
                                     src(E15_RECEIPT), src(E15_DECISION)))
    if all(alias in ws.map and (ws / alias).exists() for alias in (E16_RECEIPT, E16_DECISION)):
        claims.append(_split_conformal(json.loads((ws / E16_RECEIPT).read_text(encoding="utf-8")),
                                       json.loads((ws / E16_DECISION).read_text(encoding="utf-8")),
                                       src(E16_RECEIPT), src(E16_DECISION)))
    if all(alias in ws.map and (ws / alias).exists() for alias in (E17_RECEIPT, E17_DECISION)):
        claims.append(_information_time(json.loads((ws / E17_RECEIPT).read_text(encoding="utf-8")),
                                        json.loads((ws / E17_DECISION).read_text(encoding="utf-8")),
                                        src(E17_RECEIPT), src(E17_DECISION)))
    if all(alias in ws.map and (ws / alias).exists() for alias in (E18_RECEIPT, E18_DECISION)):
        claims.append(_reactivity(json.loads((ws / E18_RECEIPT).read_text(encoding="utf-8")),
                                  json.loads((ws / E18_DECISION).read_text(encoding="utf-8")),
                                  src(E18_RECEIPT), src(E18_DECISION)))
    negatives = [
        ("NEG-GUIDED-ACQUISITION", "Uncertainty does not identify who gains from more calibration clips (A1 failed on C2 and H100)."),
        ("NEG-LOO-SUPERIORITY", "The leave-one-out scale does not rank sessions better than the plain support magnitude (S2 failed)."),
        ("NEG-M13-GATE", "M13 is the lowest measured strict MAE but failed its pre-registered advancement gate; M7 stays champion."),
        ("NEG-VIDEO-PROFILE", "Earlier-visit video profiles do not help; recalibrate each session."),
        ("NEG-STIMULUS-SHRINKAGE", "Stimulus-reliability shrinkage failed."),
        ("NEG-FORGETTING", "Forgetting-weighted calibration failed."),
        ("NEG-RANK-ONE", "The rank-one person-by-stimulus interaction model failed."),
    ]
    for cid, text in negatives:
        claims.append({"id": cid, "category": "negative result", "status": "recorded in the research index",
                       "wording": text, "source": src(INDEX)})
    return {"schema": 1, "note": "Aggregates only. Every value is extracted by physiotrust/tools/build_evidence.py; "
                                 "negative-result entries point to the research index (not re-extracted).",
            "claims": claims}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    text = json.dumps(build(args.workspace), indent=1, allow_nan=False) + "\n"
    if args.check:
        same = OUT.exists() and OUT.read_text(encoding="utf-8") == text
        print("evidence matches sources" if same else "evidence differs from sources")
        return 0 if same else 1
    OUT.write_text(text, encoding="utf-8")
    print(f"wrote {OUT} ({len(json.loads(text)['claims'])} claims)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
