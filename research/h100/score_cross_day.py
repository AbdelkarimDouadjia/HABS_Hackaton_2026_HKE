"""Mechanically apply CROSS_DAY_REST_FREEZE.md to an H100 receipt (written before any outcome exists).

Validity first: every pre-existing value equals the M13 run receipt, code provenance, privacy, and the cross-day node
is scored. Then the pre-registered classification. Missing or non-finite values make the run invalid.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from . import robust_rest_eb
from .score_m13 import _finite, _pair_finite, code_manifest_from_git

CELLS = [("held_id", "strict"), ("held_clip", "strict"), ("held_theme", "strict"), ("held_id", "available"),
         ("all_days_held_id", "strict")]
PRIMARY, REPLICATION = ("held_id", "strict"), ("all_days_held_id", "strict")
EFFECTS = {"E_same": "M17-M13", "E_prev": "M17-M15", "E_extra": "M15-M13", "E_donor": "M17-M16"}
MIN_IDS = 20


def _nodes(budget: dict):
    """Every scored node of a budget in the reference receipt, with a path label."""
    for name, node in budget.items():
        if name in ("strata", "no_eye_cohorts") and isinstance(node, dict):
            for s, sub in node.items():
                yield f"{name}/{s}", sub
        elif isinstance(node, dict) and "status" in node:
            yield name, node


def _parity(new_b: dict, old_b: dict, label: str, problems: list):
    for name, o in _nodes(old_b):
        n = new_b.get(name) if "/" not in name else (new_b.get(name.split("/")[0]) or {}).get(name.split("/")[1])
        tag = f"{label}/{name}"
        if not isinstance(n, dict) or n.get("status") != o.get("status") or n.get("query_key_sha256") != o.get("query_key_sha256"):
            problems.append(f"hash_or_status {tag}")
            continue
        for arm, v in (o.get("mae") or {}).items():
            w = _finite((n.get("mae") or {}).get(arm))
            if w is None or abs(w - v) > 1e-12:
                problems.append(f"mae {arm} {tag}")
        for pair, v in (o.get("comparisons") or {}).items():
            w = (n.get("comparisons") or {}).get(pair)
            a, b = _pair_finite(v.get("id_ci95")), _pair_finite((w or {}).get("id_ci95"))
            if a is None or b is None or any(abs(x - y) > 1e-12 for x, y in zip(a, b)):
                problems.append(f"id_ci {pair} {tag}")
            oc = _pair_finite((v.get("id_clip") or {}).get("ci95") if isinstance(v.get("id_clip"), dict) else None)
            if oc is not None:
                nc = _pair_finite(((w or {}).get("id_clip") or {}).get("ci95") if isinstance((w or {}).get("id_clip"), dict) else None)
                if nc is None or any(not math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-10) for x, y in zip(nc, oc)):
                    problems.append(f"id_clip {pair} {tag}")


def _effect(node: dict | None, pair: str) -> dict | None:
    c = ((node or {}).get("comparisons") or {}).get(pair)
    if not isinstance(c, dict):
        return None
    ci = _pair_finite(c.get("id_ci95"))
    gain, imp, wor = _finite(c.get("gain")), _finite(c.get("improved")), _finite(c.get("worsened"))
    if ci is None or gain is None or imp is None or wor is None:
        return None
    return {"gain": gain, "percent": _finite(c.get("percent")), "id_ci95": list(ci), "improved": imp, "worsened": wor}


def classify(node: dict | None) -> dict:
    eff = {k: _effect(node, p) for k, p in EFFECTS.items()}
    ids = _finite((node or {}).get("ids"))
    out = {"ids": ids, "effects": eff}
    if any(v is None for v in eff.values()) or ids is None:
        return out | {"class": "missing"}
    same, prev, extra, donor = eff["E_same"], eff["E_prev"], eff["E_extra"], eff["E_donor"]
    out["retention"] = prev["gain"] / same["gain"] if abs(same["gain"]) > 1e-12 else None
    if same["id_ci95"][0] <= 0 or ids < MIN_IDS:
        cls = "inconclusive_no_effect"
    elif donor["gain"] > 0:
        cls = "not_person_specific"
    elif prev["id_ci95"][0] > 0 and extra["id_ci95"][0] <= 0 <= extra["id_ci95"][1]:
        cls = "trait_dominant"
    elif prev["id_ci95"][0] > 0 and extra["id_ci95"][0] > 0:
        cls = "mixed"
    elif prev["id_ci95"][0] <= 0 and extra["id_ci95"][0] > 0:
        cls = "session_dominant"
    else:
        cls = "inconclusive"
    return out | {"class": cls}


def score_receipts(new: dict, old: dict, *, raw_new_text: str | None = None, expected_code: dict | None = None) -> dict:
    problems: list[str] = []
    code = new.get("code_sha256")
    code = code if isinstance(code, dict) else {}
    if not expected_code:
        problems.append("code_provenance_unchecked")
    else:
        problems += [f"code_sha256 {k}" for k, v in sorted(expected_code.items()) if code.get(k) != v]
        problems += [f"code_sha256_unexpected {k}" for k in sorted(set(code) - set(expected_code))]
    if raw_new_text is not None:
        if '"participant_id"' in raw_new_text:
            problems.append("privacy_leak_participant_id")
        problems += [f"privacy_leak_{c}" for c in ("rest_amplitude", *robust_rest_eb.REST_FEATURE_COLS) if f'"{c}"' in raw_new_text]
    for d, p in CELLS:
        key = f"session/pre_video/{d}/{p}"
        old_b = ((old.get(key) or {}).get("matched") or {}).get("budgets") or {}
        new_b = ((new.get(key) or {}).get("matched") or {}).get("budgets") or {}
        if not old_b:
            problems.append(f"reference_missing {d}/{p}")
        for b, ob in old_b.items():
            _parity(new_b.get(b) or {}, ob, f"b{b}/{d}/{p}", problems)
    results = {}
    for d, p in (PRIMARY, REPLICATION):
        budgets = ((new.get(f"session/pre_video/{d}/{p}") or {}).get("matched") or {}).get("budgets") or {}
        results[f"{d}/{p}"] = {}
        for b in ("0", "5"):
            node = (budgets.get(b) or {}).get("cross_day")
            res = classify(node if isinstance(node, dict) and node.get("status") == "scored" else None)
            res["modalities"] = {g: classify(((budgets.get(b) or {}).get("cross_day_domains") or {}).get(g))
                                 for g in ("EEG", "ECG", "Respiration", "levels", "no_eye")}
            results[f"{d}/{p}"][b] = res
            if (d, p) == PRIMARY and res["class"] == "missing":
                problems.append(f"cross_day_missing b{b}/{d}/{p}")
    valid = not problems
    primary = results[f"{PRIMARY[0]}/{PRIMARY[1]}"]["0"]
    return {"run_valid": valid, "validity_problems": problems,
            "primary_classification": primary["class"] if valid else "invalid_run",
            "primary_retention_point_estimate": primary.get("retention") if valid else None,
            "results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--new", type=Path, required=True)
    parser.add_argument("--old", type=Path, required=True, help="M13 run receipt (job 20261124T085221-5503c0)")
    parser.add_argument("--revision", required=True)
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    raw = args.new.read_text(encoding="utf-8")
    out = score_receipts(json.loads(raw), json.loads(args.old.read_text(encoding="utf-8")), raw_new_text=raw,
                         expected_code=code_manifest_from_git(args.revision, args.repo))
    out["approved_revision"] = args.revision
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("run_valid", "primary_classification", "primary_retention_point_estimate")}, indent=2))


if __name__ == "__main__":
    main()
