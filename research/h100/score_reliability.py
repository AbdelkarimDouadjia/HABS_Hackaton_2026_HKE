"""Mechanically apply RELIABILITY_INTERVALS_FREEZE.md to an H100 receipt (written before any outcome exists).

Validity first (provenance, historical parity with the cross-visit rest receipt, internal M18 parity, privacy, primary
node scored). Then the pre-registered rules. Missing or non-finite values make the run invalid.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import robust_rest_eb
from .score_cross_day import _parity
from .score_m13 import _finite, _pair_finite, code_manifest_from_git

PRIMARY, SECONDARY = "reliability/pre_video/held_id/available", "reliability/pre_video/held_theme/available"
SESSION_TWIN = "session/pre_video/held_id/available"
MIN_IDS = 20


def _gain(node, key):
    c = (node or {}).get(key) or {}
    g, ci = _finite(c.get("gain")), _pair_finite(c.get("id_ci95"))
    return None if g is None or ci is None else {"gain": g, "id_ci95": list(ci), "percent": _finite(c.get("percent"))}


def _zero_count(value):
    return type(value) is int and value == 0  # bool, float, str, None, negative and positive all fail


def _positive(x):
    return x is not None and x["gain"] > 0 and x["id_ci95"][0] > 0


def rules(node: dict) -> dict:
    iv, s, a = node.get("intervals") or {}, node.get("selective") or {}, node.get("acquisition") or {}
    cov = {lv: _finite(((iv.get(lv) or {}).get("personal") or {}).get("coverage")) for lv in ("80", "90")}
    g = {lv: {c: _gain(iv.get(lv), f"{c}-personal") for c in ("global", "shuffled", "raw")} for lv in ("80", "90")}
    sel = {k: _gain(s, k) for k in ("random-personal_aurc", "raw-personal_aurc")}
    acq = a.get("personal@0.5") or {}
    acq = None if _finite(acq.get("value")) is None or _pair_finite(acq.get("id_ci95")) is None else \
        {"gain": _finite(acq.get("value")), "id_ci95": list(_pair_finite(acq.get("id_ci95")))}
    needed = [*cov.values(), *(g[lv][c] for lv in g for c in g[lv]), *sel.values(), acq]
    if any(v is None for v in needed):
        return {"complete": False}
    r = {"complete": True,
         "R1_validity": all(cov[lv] >= int(lv) / 100 - 0.05 for lv in cov),
         "R2_sharper_than_global": all(_positive(g[lv]["global"]) for lv in g),
         "R3_beats_shuffled": all(_positive(g[lv]["shuffled"]) for lv in g),
         "S1_selective": _positive(sel["random-personal_aurc"]),
         "S2_loo_beats_raw_ranking": _positive(sel["raw-personal_aurc"]),
         "A1_guided_acquisition": _positive(acq)}
    r["label_replicates_local_reliability"] = r["R1_validity"] and r["R2_sharper_than_global"] and r["R3_beats_shuffled"] and r["S1_selective"]
    r["label_guided_acquisition_helps"] = r["A1_guided_acquisition"]
    r["label_hard_is_not_fixable"] = r["S1_selective"] and not r["A1_guided_acquisition"]
    r["label_ranking"] = "leave_one_out_adds_value" if r["S2_loo_beats_raw_ranking"] else "support_magnitude_suffices"
    r["reported"] = {"coverage": cov, "interval_score_gains": g, "selective": sel, "acquisition_rho_0_5": acq,
                     "acquisition_upper_bound": acq["id_ci95"][1]}
    return r


def score_receipts(new: dict, old: dict, *, raw_new_text: str | None = None, expected_code: dict | None = None) -> dict:
    problems: list[str] = []
    code = new.get("code_sha256") if isinstance(new.get("code_sha256"), dict) else {}
    if not expected_code:
        problems.append("code_provenance_unchecked")
    else:
        problems += [f"code_sha256 {k}" for k, v in sorted(expected_code.items()) if code.get(k) != v]
        problems += [f"code_sha256_unexpected {k}" for k in sorted(set(code) - set(expected_code))]
    if raw_new_text is not None:
        if '"participant_id"' in raw_new_text:
            problems.append("privacy_leak_participant_id")
        problems += [f"privacy_leak_{c}" for c in ("rest_amplitude", *robust_rest_eb.REST_FEATURE_COLS) if f'"{c}"' in raw_new_text]
    session_keys = sorted(k for k in old if k.startswith("session/"))
    if not session_keys:
        problems.append("reference_missing")
    for key in session_keys:
        old_b = ((old.get(key) or {}).get("matched") or {}).get("budgets") or {}
        new_b = ((new.get(key) or {}).get("matched") or {}).get("budgets") or {}
        for b, ob in old_b.items():
            _parity(new_b.get(b) or {}, ob, f"b{b}/{key}", problems)
    node = (new.get(PRIMARY) or {}).get("reliability") or {}
    twin = (((((new.get(SESSION_TWIN) or {}).get("matched") or {}).get("budgets") or {}).get("5") or {}).get("no_eye") or {})
    m18 = _finite((twin.get("mae") or {}).get("M18"))
    mine = _finite((node.get("mae_no_eye_by_budget") or {}).get("5"))
    if m18 is None or mine is None or abs(m18 - mine) > 1e-12:
        problems.append("internal_m18_parity_mae")
    if not twin.get("query_key_sha256") or twin.get("query_key_sha256") != node.get("query_key_sha256"):
        problems.append("internal_m18_parity_query_hash")
    if node.get("status") != "scored" or (_finite(node.get("ids")) or 0) < MIN_IDS:
        problems.append("primary_not_scored")
    if not _zero_count(node.get("conformal_cap_hits")):  # V5 as frozen: 0 cap hits; missing or malformed fails too
        problems.append("primary_conformal_cap_hits")
    primary = rules(node) if node.get("status") == "scored" else {"complete": False}
    if not primary.get("complete"):
        problems.append("primary_rules_incomplete")
    secondary = (new.get(SECONDARY) or {}).get("reliability") or {}
    m18_check = {}
    for key in ("session/pre_video/held_id/available", "session/pre_video/held_id/strict"):
        b5 = ((((new.get(key) or {}).get("matched") or {}).get("budgets") or {}).get("5") or {})
        m18_check[key] = {d: ((b5.get(d) or {}).get("comparisons") or {}).get("M13-M18") for d in ("no_eye", "overall")}
    valid = not problems
    return {"run_valid": valid, "validity_problems": problems,
            "primary": primary if valid else {"complete": False, "reason": "invalid_run"},
            "primary_conformal_cap_hits": node.get("conformal_cap_hits"),
            "double_unseen_descriptive": rules(secondary) if secondary.get("status") == "scored" else {"complete": False},
            "m18_validity_contrasts_reported_not_gated": m18_check}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--new", type=Path, required=True)
    parser.add_argument("--old", type=Path, required=True, help="cross-visit rest receipt (job 20261124T105022-374c19)")
    parser.add_argument("--revision", required=True)
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    raw = args.new.read_text(encoding="utf-8")
    out = score_receipts(json.loads(raw), json.loads(args.old.read_text(encoding="utf-8")), raw_new_text=raw,
                         expected_code=code_manifest_from_git(args.revision, args.repo))
    out["approved_revision"] = args.revision
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("run_valid", "validity_problems")} | {"primary": out["primary"]}, indent=2))


if __name__ == "__main__":
    main()
