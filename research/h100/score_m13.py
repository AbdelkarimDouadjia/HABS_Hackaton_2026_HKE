"""Mechanically apply the frozen CHALLENGER_M13_FREEZE.md rule to an H100 receipt (pre-outcome).

Strictly validates:
- Exact parity (<= 1e-12) for all 14 prior arms (M0..M12, full) and id_ci95 vs H100 run 45300140173,
  plus crossed id_clip GPU tolerance (atol=1e-10, rtol=1e-9), across budget 5 AND budget 0.
- Zero privacy leakage (no "participant_id" or individual rest_* keys in raw JSON text).
- Any missing, None, non-finite, or unscored value cleanly evaluates to FAIL without crashing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from pathlib import Path

from . import robust_rest_eb

P = "session/pre_video/{}/{}"
PRIOR_ARMS = ("M0", "full", "M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9", "M10", "M11", "M12")
NEW_ARMS = ("M13", "M14")
CODE_SUFFIXES = {".py", ".json", ".txt"}


def code_manifest_from_git(revision: str, repo: Path) -> dict:
    """sha256 of every research/h100 code file as committed at `revision` (the bytes the H100 checkout hashes)."""
    names = subprocess.run(["git", "-C", str(repo), "ls-tree", "--name-only", revision, "research/h100/"],
                           check=True, capture_output=True, text=True).stdout.split()
    out = {}
    for path in names:
        if Path(path).suffix in CODE_SUFFIXES:
            blob = subprocess.run(["git", "-C", str(repo), "show", f"{revision}:{path}"], check=True, capture_output=True).stdout
            out[Path(path).name] = hashlib.sha256(blob).hexdigest()
    return out


def _finite(x) -> float | None:
    if isinstance(x, bool) or x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _pair_finite(seq) -> tuple[float, float] | None:
    if not isinstance(seq, (list, tuple)) or len(seq) != 2:
        return None
    a, b = _finite(seq[0]), _finite(seq[1])
    return None if (a is None or b is None) else (a, b)


def cell(run: dict, design: str, pop: str, dom: str = "overall", stratum: str | None = None, budget: str = "5"):
    track = run.get(P.format(design, pop))
    if not isinstance(track, dict):
        return None
    b = ((track.get("matched") or {}).get("budgets") or {}).get(budget)
    if not isinstance(b, dict):
        return None
    o = (b.get("strata") or {}).get(stratum) if stratum else b.get(dom)
    return o if isinstance(o, dict) and o.get("status") == "scored" else None


def cmp(o, pair: str):
    if not isinstance(o, dict):
        return None
    c = (o.get("comparisons") or {}).get(pair)
    return c if isinstance(c, dict) else None


def ci_lower(c, key: str = "id_ci95") -> float | None:
    if not isinstance(c, dict):
        return None
    v = c.get(key)
    if key == "id_clip":
        v = v.get("ci95") if isinstance(v, dict) else None
    pair = _pair_finite(v)
    return None if pair is None else pair[0]


def mae_val(o, arm: str) -> float | None:
    if not isinstance(o, dict):
        return None
    return _finite((o.get("mae") or {}).get(arm))


def _gt(a, b) -> bool:
    fa, fb = _finite(a), _finite(b)
    return fa is not None and fb is not None and fa > fb


def _ge(a, b) -> bool:
    fa, fb = _finite(a), _finite(b)
    return fa is not None and fb is not None and fa >= fb


def _lt(a, b) -> bool:
    fa, fb = _finite(a), _finite(b)
    return fa is not None and fb is not None and fa < fb


def _le(a, b) -> bool:
    fa, fb = _finite(a), _finite(b)
    return fa is not None and fb is not None and fa <= fb


def _positive_ci_and_loo(c) -> tuple[bool, bool]:
    id_lcb = ci_lower(c, "id_ci95")
    clip_lcb = ci_lower(c, "id_clip")
    loo = _pair_finite(c.get("loo_range") if isinstance(c, dict) else None)
    imp = _finite(c.get("improved") if isinstance(c, dict) else None)
    wors = _finite(c.get("worsened") if isinstance(c, dict) else None)
    ci_ok = id_lcb is not None and id_lcb > 0.0 and clip_lcb is not None and clip_lcb > 0.0
    loo_ok = loo is not None and loo[0] > 0.0 and imp is not None and wors is not None and imp > wors
    return ci_ok, loo_ok


def score_receipts(new: dict, old: dict, *, raw_new_text: str | None = None, expected_code: dict | None = None) -> dict:
    cells_b5 = [
        ("held_id", "strict", "overall", None),
        ("all_days_held_id", "strict", "overall", None),
        ("held_clip", "strict", "overall", None),
        ("held_theme", "strict", "overall", None),
        ("held_id", "strict", "no_eye", None),
        ("held_id", "available", "overall", None),
        ("held_id", "strict", "changes", None),
        ("held_id", "strict", "EEG", None),
        ("all_days_held_id", "strict", None, "excluding_design_cohort"),
    ]
    cells_b0 = [
        ("held_id", "strict", "overall", None),
        ("all_days_held_id", "strict", "overall", None),
        ("held_clip", "strict", "overall", None),
        ("held_theme", "strict", "overall", None),
        ("held_id", "available", "overall", None),
    ]
    valid, problems = True, []

    # Code provenance: the receipt must come from the approved commit (sha256 of every research/h100 code file).
    raw_code = new.get("code_sha256")
    receipt_code: dict = raw_code if isinstance(raw_code, dict) else {}
    if not expected_code:
        valid = False
        problems.append("code_provenance_unchecked")
    else:
        for name, sha in sorted(expected_code.items()):
            if receipt_code.get(name) != sha:
                valid = False
                problems.append(f"code_sha256 {name}")
        for name in sorted(set(receipt_code) - set(expected_code)):
            valid = False
            problems.append(f"code_sha256_unexpected {name}")

    if raw_new_text is not None:
        if '"participant_id"' in raw_new_text:
            valid = False
            problems.append("privacy_leak_participant_id")
        for col in ("rest_amplitude", *robust_rest_eb.REST_FEATURE_COLS):
            if f'"{col}"' in raw_new_text:
                valid = False
                problems.append(f"privacy_leak_{col}")

    def check_parity(d: str, p: str, dom: str | None, st: str | None, budget: str):
        nonlocal valid
        label = f"b{budget}/{d}/{p}/{dom or st}"
        a, b = cell(new, d, p, dom or "overall", st, budget=budget), cell(old, d, p, dom or "overall", st, budget=budget)
        if a is None or b is None or not a.get("query_key_sha256") or a.get("query_key_sha256") != b.get("query_key_sha256"):
            valid = False
            problems.append(f"hash/scoring {label}")
            return
        for arm in PRIOR_ARMS:
            va, vb = mae_val(a, arm), mae_val(b, arm)
            if va is None or vb is None or abs(va - vb) > 1e-12:
                valid = False
                problems.append(f"mae {arm} {label}")
        for pair, v in (b.get("comparisons") or {}).items():
            w = cmp(a, pair)
            p_old = _pair_finite(v.get("id_ci95") if isinstance(v, dict) else None)
            p_new = _pair_finite(w.get("id_ci95") if isinstance(w, dict) else None)
            if p_old is None or p_new is None or any(abs(x - y) > 1e-12 for x, y in zip(p_new, p_old)):
                valid = False
                problems.append(f"id_ci {pair} {label}")
            old_clip = _pair_finite(v.get("id_clip", {}).get("ci95") if isinstance(v, dict) and isinstance(v.get("id_clip"), dict) else None)
            if old_clip is not None:
                new_clip = _pair_finite(w.get("id_clip", {}).get("ci95") if isinstance(w, dict) and isinstance(w.get("id_clip"), dict) else None)
                if new_clip is None or any(not math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-10) for x, y in zip(new_clip, old_clip)):
                    valid = False
                    problems.append(f"id_clip {pair} {label}")

    for d, p, dom, st in cells_b5:
        check_parity(d, p, dom, st, "5")
    for d, p, dom, st in cells_b0:
        check_parity(d, p, dom, st, "0")

    # Freeze validity rule 5: every M13/M14 value a gate or a reported contrast needs must be present and finite.
    gate_pairs = {("held_id", "strict", "overall", None): ("M10-M13", "M7-M13", "M3-M13")}
    for d, p, dom, st in cells_b5:
        o = cell(new, d, p, dom or "overall", st)
        label = f"b5/{d}/{p}/{dom or st}"
        for arm in NEW_ARMS:
            if mae_val(o, arm) is None:
                valid = False
                problems.append(f"missing_mae {arm} {label}")
        # Crossed ID x clip intervals exist only where run 45300140173 reported them (overall, no_eye, strata).
        ref = cmp(cell(old, d, p, dom or "overall", st), "M7-M10")
        need_clip = isinstance(ref, dict) and isinstance(ref.get("id_clip"), dict)
        for pair in gate_pairs.get((d, p, dom, st), ("M10-M13",)):
            c = cmp(o, pair)
            fields = (_finite(c.get("gain")) if c else None, _finite(c.get("percent")) if c else None,
                      ci_lower(c, "id_ci95"), ci_lower(c, "id_clip") if need_clip else 0.0,
                      _pair_finite(c.get("loo_range")) if c else None,
                      _finite(c.get("improved")) if c else None, _finite(c.get("worsened")) if c else None)
            if any(x is None for x in fields):
                valid = False
                problems.append(f"missing_contrast {pair} {label}")

    for d, p in (("held_id", "strict"), ("held_clip", "strict"), ("held_theme", "strict"),
                 ("held_id", "available"), ("all_days_held_id", "strict")):
        fits = ((new.get(P.format(d, p)) or {}).get("matched") or {}).get("fits") or []
        # Rule 3 (amended pre-outcome): the M13 code path must have run in every fold. How many rest priors the
        # null guard accepted is a reported diagnostic, not a validity condition (an honest rejection is a result).
        if not fits or not all(isinstance(f, dict) and f.get("m13_arms") is True for f in fits):
            valid = False
            problems.append(f"m13_fit {d}/{p}")

    pri = cell(new, "held_id", "strict")
    c10 = cmp(pri, "M10-M13")
    c7 = cmp(pri, "M7-M13")
    c3 = cmp(pri, "M3-M13")
    no_eye_c10 = cmp(cell(new, "held_id", "strict", "no_eye"), "M10-M13")
    avail_c10 = cmp(cell(new, "held_id", "available"), "M10-M13")
    clip_c10 = cmp(cell(new, "held_clip", "strict"), "M10-M13")
    theme_c10 = cmp(cell(new, "held_theme", "strict"), "M10-M13")
    non_c2_c10 = cmp(cell(new, "all_days_held_id", "strict", stratum="excluding_design_cohort"), "M10-M13")
    eeg_o = cell(new, "held_id", "strict", "EEG")
    chg_o = cell(new, "held_id", "strict", "changes")

    c10_ci_ok, c10_loo_ok = _positive_ci_and_loo(c10)
    gates_a = {
        "1_gain_ge_0.5pct_vs_M10": _ge(c10.get("percent") if c10 else None, 0.5),
        "2_id_and_clip_lower_gt_0_vs_M10": c10_ci_ok,
        "3_loo_and_majority_vs_M10": c10_loo_ok,
        "4_held_clip_and_theme_ge_0_vs_M10": _ge(clip_c10.get("gain") if clip_c10 else None, 0.0)
        and _ge(theme_c10.get("gain") if theme_c10 else None, 0.0),
        "5_no_eye_lcb_and_available_gt_0_vs_M10": _gt(ci_lower(no_eye_c10, "id_ci95"), 0.0)
        and _gt(avail_c10.get("gain") if avail_c10 else None, 0.0),
        "6_non_c2_replication_vs_M10": _gt(non_c2_c10.get("gain") if non_c2_c10 else None, 0.0)
        and _gt(ci_lower(non_c2_c10, "id_ci95"), 0.0),
        "7_changes_repaired_and_eeg_beats_M7": _lt(mae_val(chg_o, "M13"), mae_val(chg_o, "M10"))
        and _le(mae_val(chg_o, "M13"), mae_val(chg_o, "M11"))
        and _lt(mae_val(eeg_o, "M13"), mae_val(eeg_o, "M7")),
    }

    c7_ci_ok, c7_loo_ok = _positive_ci_and_loo(c7)
    c3_ci_ok, c3_loo_ok = _positive_ci_and_loo(c3)
    gates_b = {
        "gain_ge_2.0pct_vs_M7": _ge(c7.get("percent") if c7 else None, 2.0),
        "m7_to_m13_id_and_clip_gt_0": c7_ci_ok,
        "m7_to_m13_loo_and_majority": c7_loo_ok,
        "m3_to_m13_id_and_clip_gt_0": c3_ci_ok,
        "m3_to_m13_loo_and_majority": c3_loo_ok,
    }

    secondary_audit = {
        "exploratory_resting_eda_overall_M13_to_M14": cmp(pri, "M13-M14"),
        "exploratory_resting_eda_EDA_M13_to_M14": cmp(cell(new, "held_id", "strict", "EDA"), "M13-M14"),
        "exploratory_resting_eda_non_c2_M13_to_M14": cmp(cell(new, "all_days_held_id", "strict", stratum="excluding_design_cohort"), "M13-M14"),
        "exploratory_overall_M10_to_M14": cmp(pri, "M10-M14"),
        "exploratory_overall_M7_to_M14": cmp(pri, "M7-M14"),
        "exploratory_non_c2_M10_to_M14": cmp(cell(new, "all_days_held_id", "strict", stratum="excluding_design_cohort"), "M10-M14"),
    }

    rest_diag = {}
    for d, p in (("held_id", "strict"), ("held_clip", "strict"), ("held_theme", "strict"),
                 ("held_id", "available"), ("all_days_held_id", "strict")):
        fits = ((new.get(P.format(d, p)) or {}).get("matched") or {}).get("fits") or []
        rest_diag[f"{d}/{p}"] = [(_finite(f.get("m13_rest_fitted_coords")) if isinstance(f, dict) else None) for f in fits]

    return {
        "run_valid": valid,
        "m13_rest_fitted_coords_by_fold": rest_diag,
        "validity_problems": problems,
        "label_A_gates": gates_a,
        "label_A_beats_M10": valid and all(gates_a.values()),
        "label_B_gates": gates_b,
        "label_B_champion_beats_M7_2pct": valid and all(gates_a.values()) and all(gates_b.values()),
        "secondary_biophysical_audit": secondary_audit,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--new", type=Path, required=True, help="New H100 team30_full_data_research.json")
    parser.add_argument("--old", type=Path, required=True, help="Reference M10 (45300140173) team30_full_data_research.json")
    parser.add_argument("--out", type=Path, required=True, help="Output decision JSON")
    parser.add_argument("--revision", required=True, help="Approved 40-hex commit SHA that the run must come from")
    parser.add_argument("--repo", type=Path, default=Path("."), help="Local clone containing --revision")
    args = parser.parse_args()
    raw_new = args.new.read_text(encoding="utf-8")
    out = score_receipts(json.loads(raw_new), json.loads(args.old.read_text(encoding="utf-8")), raw_new_text=raw_new,
                         expected_code=code_manifest_from_git(args.revision, args.repo))
    out["approved_revision"] = args.revision
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
