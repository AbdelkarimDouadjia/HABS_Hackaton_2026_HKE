"""LEVIATHAN §4: adversarial E31C receipts that are internally summing but logically impossible.

    python -B research/arena/challenger_a/leviathan/scorer_witnesses.py FIXTURE_BUNDLE_DIR [--json OUT]

FIXTURE_BUNDLE_DIR is a synthetic-fixture E31C bundle (campaign_e31c.run(..., mounted=False)); no participant data.
Each case mutates the receipt, reseals SHA256SUMS (so checksum authenticity holds) and asks the scorer whether the
*content* is admissible. A case that is scored is a fail-open witness. Prints one line per case; exit 0 always.
"""
from __future__ import annotations

import argparse
import copy
import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from physiotrust import campaign_e31c as C31  # noqa: E402
from physiotrust.verify import score_e31c as S31  # noqa: E402

J, K = 10, 5


def _a(r):
    return r["E31C"]["analysis"]


def _slot(r, **kw):
    _a(r)["slot_accounting"].update(kw)


def _impossible_affected(r):
    """One perturbed session, but affected coordinate-sessions far above J * 1; every identity still sums."""
    n = _a(r)["sessions"]
    _slot(r, physically_perturbed_slots=1, valid_clips=K, affected_coordinate_sessions=J * n,
          unavailable_on_slot_but_observed_elsewhere=0, coordinate_sessions_with_support=J * n,
          slot_row_counts={"-1": n - 1, "0": 1, "1": 0, "2": 0, "3": 0, "4": 0})


def _support_above_jn(r):
    big = J * _a(r)["sessions"] + 7
    _slot(r, affected_coordinate_sessions=big, coordinate_sessions_with_support=big)


def _valid_clips_without_slots(r):
    """Sessions with no valid clip contribute no valid clips: valid_clips <= K * perturbed."""
    n = _a(r)["sessions"]
    _slot(r, physically_perturbed_slots=1, valid_clips=K * n, affected_coordinate_sessions=J,
          unavailable_on_slot_but_observed_elsewhere=0, coordinate_sessions_with_support=J,
          slot_row_counts={"-1": n - 1, "0": 1, "1": 0, "2": 0, "3": 0, "4": 0})


def _unavailable_above(r):
    """unavailable <= (J - 1) * perturbed, since the slot row has at least one observed coordinate."""
    s = _a(r)["slot_accounting"]
    p = s["physically_perturbed_slots"]
    _slot(r, affected_coordinate_sessions=p, unavailable_on_slot_but_observed_elsewhere=J * p,
          coordinate_sessions_with_support=p + J * p)


def _rename_folds(keys):
    def m(r):
        f = _a(r)["meta"]["folds"]
        _a(r)["meta"]["folds"] = {k: v for k, v in zip(keys, f.values())}
    return m


def _set(path, val):
    def m(r):
        o = r
        for k in path[:-1]:
            o = o[k]
        o[path[-1]] = val
    return m


def _oracle_below_max_regret(r):
    a = _a(r)
    a["participant_oracle_regret"]["PERSONAL"] = a["max_regret"]["PERSONAL"] - 0.01


def _degradation(r):
    _a(r)["degradation"]["SHIFT"]["PERSONAL"] += 0.05


def _worst_modality(r):
    wm = _a(r)["worst_modality"]["CLEAN"]
    cur = wm["PERSONAL"]
    wm["PERSONAL"] = next(m for m in _a(r)["mae_modality"]["CLEAN"]["PERSONAL"] if m != cur)


def _training_sessions(val):
    return _set(["E31C", "analysis", "meta", "folds", "0", "training_sessions"], val)


def _fold_empty(r):
    f = _a(r)["meta"]["folds"]
    f["0"]["held_sessions"], f["1"]["held_sessions"] = 0, f["1"]["held_sessions"] + f["0"]["held_sessions"]


CASES = {
    "affected > J x perturbed (internally summing)": _impossible_affected,
    "support coordinate-sessions > J x sessions": _support_above_jn,
    "valid clips > K x perturbed (no-slot sessions hold clips)": _valid_clips_without_slots,
    "unavailable > (J-1) x perturbed": _unavailable_above,
    "four arbitrary fold keys a,b,c,d": _rename_folds(["a", "b", "c", "d"]),
    "fold keys 1..4 instead of 0..3": _rename_folds(["1", "2", "3", "4"]),
    "fold with zero held sessions": _fold_empty,
    "training_sessions Boolean": _training_sessions(True),
    "training_sessions zero": _training_sessions(0),
    "queries below sessions": _set(["E31C", "analysis", "queries"], 1),
    "queries Boolean": _set(["E31C", "analysis", "queries"], True),
    "query key digest malformed": _set(["E31C", "analysis", "meta", "query_key_sha256"], "x"),
    "oracle regret below max regret (impossible)": _oracle_below_max_regret,
    "degradation not equal to MAE difference": _degradation,
    "worst modality not the argmax": _worst_modality,
    "training clean cap Boolean": _set(["E31C", "analysis", "meta", "folds", "0", "training_clean_cap"], True),
    "training nesting violated (MIX_T worse than SHRINK_T)": _set(
        ["E31C", "analysis", "meta", "folds", "0", "training_max_regret", "MIX_T"], 0.9),
}


def run(fixture: Path) -> dict[str, dict]:
    base = json.loads((fixture / C31.REPORT).read_text(encoding="utf-8"))
    man = {"files": base["code_files"], "sha256": base["code_sha256"]}
    pin = base["protocol_lf_sha256"]
    score = lambda d: S31.score(d, allow_fixture=True, expected_manifest=man, pinned_protocol=pin)  # noqa: E731
    out = {"__baseline__": {"status": score(fixture)["status"]}}
    with tempfile.TemporaryDirectory() as tmp:
        for i, (name, mut) in enumerate(CASES.items()):
            d = Path(tmp) / f"c{i:02d}"
            shutil.copytree(fixture, d)
            r = copy.deepcopy(base)
            mut(r)
            (d / C31.REPORT).write_text(json.dumps(r), encoding="utf-8")
            C31._seal(d)
            s = score(d)
            out[name] = {"caught": s["status"] != "scored", "problems": s["problems"][:5]}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("fixture", type=Path)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args(argv)
    res = run(a.fixture)
    print("scorer", S31.SCORER_REVISION, "baseline", res["__baseline__"]["status"])
    for k, v in res.items():
        if k != "__baseline__":
            print(f"{'CAUGHT ' if v['caught'] else 'PASSED!'} {k:58s} {v['problems'][:3]}")
    if a.json:
        a.json.write_text(json.dumps({"scorer": S31.SCORER_REVISION, "cases": res}, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
