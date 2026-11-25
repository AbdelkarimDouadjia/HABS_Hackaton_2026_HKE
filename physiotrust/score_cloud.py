"""Mechanical scorer for the eye-free cloud receipt (FREEZE_E3_E5.md). Validates first, then applies the frozen rules.

    python -m physiotrust.score_cloud <physiotrust_eyefree_study.json> [--out decision.json] [--allow-fixture]

The receipt is refused, with every problem listed and no scientific label, when it is unreadable or contains NaN or
Infinity, when a required field is missing, when a count is not a non-negative integer, when a statistic is not a
finite number, or when the eye-access violation count is anything but the integer 0. A receipt is never repaired.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

# Historical H100 node reliability/pre_video/held_id/available, job 20261125T065018-a0c31f, revision 56bb131
# (receipt team30_full_data_research.json, sha256 4e2dfa02beb8b2b9474c68bfb2c17a95c4ae38e56ad5af2d9d746cfcfa481a03).
HISTORICAL = {
    "ids": 109, "queries": 4195,
    "query_key_sha256": "5f56efa24c70c97c8ed20aae25309004ab62539b4c262aeaee018ae6db2c3d0b",
    "mae_no_eye_by_budget": {"0": 0.965270323095272, "3": 0.9424854615949628, "5": 0.9317440632388075,
                             "10": 0.9189635378475998},
    "intervals": {"80": {"personal": {"coverage": 0.8115442292113455, "interval_score": 5.389257615221732},
                         "global": {"coverage": 0.8132896040139277, "interval_score": 5.584059549650091}},
                  "90": {"personal": {"coverage": 0.912491327231571, "interval_score": 7.437420103890381},
                         "global": {"coverage": 0.9142975963814687, "interval_score": 7.8467009202142854}}},
}
TOLERANCE = 1e-9            # "identical" (frozen)
READER_TOLERANCE = 1e-6     # "equivalent within reader rounding" (addendum A1: per-channel EEG reads replace MNE)
MARGIN = 0.01               # frozen equivalence margin; a receipt cannot change it
MIN_HELD_IDS = 8            # frozen minimum of evaluable held-cohort IDs per budget
E5_STATUSES = {"scored", "insufficient_held_ids", "training_refused"}
BUDGETS = ("0", "1", "3", "5", "10")
LOCO_BUDGETS = ("0", "1", "5", "10")
LEVELS = ("80", "90")


def _reject_constant(name):
    raise ValueError(f"non-finite constant {name} in receipt")


def load(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=_reject_constant)


MISSING = object()


class Checker:
    """Collects every problem; a present-but-null value is a problem for counts, numbers and intervals."""

    def __init__(self):
        self.problems: list[str] = []

    def find(self, node, *path):
        cur = node
        for key in path:
            if not isinstance(cur, dict) or key not in cur:
                self.problems.append("missing:" + "/".join(path))
                return MISSING
            cur = cur[key]
        return cur

    def get(self, node, *path):
        v = self.find(node, *path)
        return None if v is MISSING else v

    def count(self, node, *path):
        v = self.find(node, *path)
        if v is MISSING:
            return None
        if not (type(v) is int and v >= 0):
            self.problems.append("bad_count:" + "/".join(path))
            return None
        return v

    def number(self, node, *path, lo=None, hi=None):
        v = self.find(node, *path)
        if v is MISSING:
            return None
        if type(v) not in (int, float) or not math.isfinite(v) or (lo is not None and v < lo) or (hi is not None and v > hi):
            self.problems.append("bad_number:" + "/".join(path))
            return None
        return float(v)

    def interval(self, node, *path):
        v = self.find(node, *path)
        if v is MISSING:
            return None
        if not (isinstance(v, list) and len(v) == 2 and all(type(x) in (int, float) and math.isfinite(x) for x in v)
                and v[0] <= v[1]):
            self.problems.append("bad_interval:" + "/".join(path))
            return None
        return [float(x) for x in v]


def expected_provenance() -> dict:
    """The receipt must come from exactly this checkout: frozen protocol hash and whole-package code hash."""
    from .cloud import code_manifest
    freeze = hashlib.sha256((HERE / "FREEZE_E3_E5.md").read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    return {"protocol_sha256": freeze, "code_sha256": code_manifest()["sha256"]}


def _zero(value) -> bool:
    return type(value) is int and value == 0


def _close(a, b) -> bool:
    return a is not None and abs(a - b) <= TOLERANCE


def score(receipt: dict, allow_fixture: bool = False) -> dict:
    ck = Checker()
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
    violations = ck.get(receipt, "extraction", "eye_access_violations")
    if not _zero(violations):
        ck.problems.append("eye_access_violations_not_zero")
    for p in ("E3_E4", "E5"):
        if ck.get(receipt, "stages", p, "status") != "computed":
            ck.problems.append(f"stage_not_computed:{p}")
    held = ck.get(receipt, "E3_E4") or {}
    par = ck.get(held, "parity") or {}
    ids, queries = ck.count(par, "ids"), ck.count(par, "queries")
    sha = ck.get(par, "query_key_sha256")
    mae = {k: ck.number(par, "mae_no_eye_by_budget", k, lo=0) for k in ("0", "3", "5", "10")}
    ivs = {lv: {arm: {m: ck.number(par, "intervals", lv, arm, m, lo=0) for m in ("coverage", "interval_score")}
                for arm in ("personal", "global")} for lv in LEVELS}
    one = ck.get(held, "one_slot_contrast") or {}
    if ck.number(one, "margin", lo=0) != MARGIN:
        ck.problems.append("margin_not_frozen_value")
    margin = MARGIN
    d90 = ck.interval(one, "accuracy", "id_ci90")
    g = ck.number(one, "reliability", "global_minus_personal_isc90")
    g95 = ck.interval(one, "reliability", "id_ci95")
    budgets = ck.get(held, "budgets") or {}
    for k in BUDGETS:
        for lv in LEVELS:
            for arm in ("personal", "global"):
                ck.number(budgets, k, "node", "intervals", lv, arm, "coverage", lo=0, hi=1)
                ck.number(budgets, k, "node", "intervals", lv, arm, "interval_score", lo=0)
        ck.count(budgets, k, "node", "conformal_cap_hits")
    for k in BUDGETS:
        ck.count(held, "usable_support", k, "sessions_with_zero")
    loco = ck.get(receipt, "E5") or {}
    if not isinstance(loco, dict) or not loco:
        ck.problems.append("missing:E5/cohorts")
    else:
        for c, node in loco.items():
            if not isinstance(node, dict) or node.get("status") not in E5_STATUSES:
                ck.problems.append(f"E5/{c}: unknown_or_malformed_status")
    if ck.problems:
        return {"status": "refused", "problems": sorted(set(ck.problems))}

    # ---- E3 (exact parity with the historical node)
    same_population = ids == HISTORICAL["ids"] and queries == HISTORICAL["queries"] and sha == HISTORICAL["query_key_sha256"]
    pairs = [(mae[k], HISTORICAL["mae_no_eye_by_budget"][k]) for k in mae] + [
        (ivs[lv][arm][m], HISTORICAL["intervals"][lv][arm][m]) for lv in LEVELS for arm in ivs[lv] for m in ivs[lv][arm]]
    worst = max(abs(a - b) for a, b in pairs)
    e3 = {"eye_free_gate": "pass", "max_abs_difference": worst,
          "recordings_without_violation_report": receipt["extraction"].get("recordings_without_violation_report"),
          "parity": ("population_differs_not_assessable" if not same_population else
                     "identical" if worst <= TOLERANCE else
                     "equivalent_within_reader_rounding" if worst <= READER_TOLERANCE else
                     "population_identical_numbers_differ"),
          "observed": {"ids": ids, "queries": queries, "query_key_sha256": sha, "mae_no_eye_by_budget": mae},
          "historical": {k: HISTORICAL[k] for k in ("ids", "queries", "query_key_sha256", "mae_no_eye_by_budget")}}
    # ---- E4 (one primary contrast)
    equivalent = -margin < d90[0] and d90[1] < margin
    gain = g > 0 and g95[0] > 0
    label = ("reliability_before_accuracy" if equivalent and gain else
             "both_improve" if gain and d90[1] < 0 and not equivalent else
             "reliability_gain_accuracy_worse" if gain and d90[0] > 0 else
             "no_reliability_gain" if not gain else "inconclusive")
    e4 = {"H4_supported": bool(equivalent and gain), "label": label, "accuracy_ci90": d90, "margin": margin,
          "reliability_gain_isc90": g, "reliability_ci95": g95,
          "frozen_rules_by_budget": {k: budgets[k].get("rules") for k in BUDGETS}}
    # ---- E5 (per cohort; never pooled)
    per, scored = {}, []
    for c, node in sorted(loco.items()):
        status = node.get("status") if isinstance(node, dict) else None
        if status != "scored":
            per[c] = {"status": status or "malformed"}
            continue
        sub = Checker()
        cov = {(lv, arm): sub.number(node, "budgets", "5", "node", "intervals", lv, arm, "coverage", lo=0, hi=1)
               for lv in LEVELS for arm in ("personal", "global")}
        cold = {lv: sub.number(node, "budgets", "0", "node", "intervals", lv, "global", "coverage", lo=0, hi=1) for lv in LEVELS}
        gg = sub.number(node, "budgets", "5", "node", "intervals", "90", "global-personal", "gain")
        gci = sub.interval(node, "budgets", "5", "node", "intervals", "90", "global-personal", "id_ci95")
        held_ids = sub.count(node, "held_ids")
        for k in ("0", "5"):
            n = sub.count(node, "budgets", k, "node", "ids")
            if n is not None and n < MIN_HELD_IDS:
                sub.problems.append(f"fewer_than_{MIN_HELD_IDS}_evaluable_ids_at_budget_{k}")
        if sub.problems:
            per[c] = {"status": "refused", "problems": sorted(set(sub.problems))}
            continue
        calibrated = all(cov[(lv, arm)] >= int(lv) / 100 - .05 for lv in LEVELS for arm in ("personal", "global"))
        personal = gg > 0 and gci[0] > 0
        per[c] = {"status": "scored", "held_ids": held_ids, "cold_start_global_coverage": cold,
                  "budget5_coverage": {f"{lv}/{arm}": cov[(lv, arm)] for lv, arm in cov},
                  "calibration_within_5pp": calibrated, "personal_gain_isc90": gg, "personal_gain_ci95": gci,
                  "personalization_transfers": personal}
        scored.append(c)
    if any(per[c]["status"] == "refused" for c in per):
        return {"status": "refused", "problems": [f"E5/{c}: {p}" for c in per if per[c]["status"] == "refused"
                                                  for p in per[c]["problems"]]}
    e5 = {"cohorts": per, "scored_cohorts": scored,
          "calibration_transfers": (all(per[c]["calibration_within_5pp"] for c in scored) if scored else "not_assessable"),
          "personalization_transfers": (all(per[c]["personalization_transfers"] for c in scored) if scored else "not_assessable"),
          "note": "observed coverage under cohort shift; no exact guarantee is claimed"}
    return {"status": "scored", "mode": mode, "E3": e3, "E4": e4, "E5": e5,
            "interpretation": "exposed development populations; not independent confirmation"}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("receipt", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--allow-fixture", action="store_true")
    a = p.parse_args(argv)
    try:
        decision = score(load(a.receipt), a.allow_fixture)
    except (OSError, ValueError) as err:
        decision = {"status": "refused", "problems": [f"unreadable_receipt: {type(err).__name__}"]}
    text = json.dumps(decision, indent=2, allow_nan=False)
    if a.out:
        a.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if decision["status"] == "scored" else 1


if __name__ == "__main__":
    sys.exit(main())
