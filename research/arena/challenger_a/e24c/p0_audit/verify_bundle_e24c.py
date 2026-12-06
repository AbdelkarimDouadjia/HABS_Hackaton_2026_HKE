"""Pre-mount supplementary bundle verifier for E24C Part M (declared 2026-12-05 BEFORE any mounted E24C outcome).

Complements (does not replace) the frozen strict scorer `score_e24c/1`, which binds only the receipt line of
SHA256SUMS and checks lo <= hi. This verifier fails closed on:
  - every mandatory artifact present and listed; every SHA256SUMS entry verified (no unlisted mandatory file);
  - every contrast: lo <= hi within [-1, 1], valid_draws == 1000 (a mean outside its percentile CI is a
    disclosure only, never a refusal);
  - design arithmetic (total - ties == untied) and reports the ACTUAL scored population against the Stage-0
    metadata thresholds (150 participants / 200 videos) as a disclosure flag only. Per the frozen protocol this
    flag never changes the decision label (no outcome-dependent promotion threshold is introduced).

    python -B research/arena/challenger_a/e24c/p0_audit/verify_bundle_e24c.py OUT_DIR
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

MANDATORY = ("physiotrust_e24c_study.json", "PHYSIOTRUST_E24C_COVERAGE.json")
N_BOOT = 1000


def verify(out: Path) -> dict:
    P: list[str] = []
    sums_p = out / "SHA256SUMS.txt"
    if not sums_p.is_file():
        return {"status": "refused", "problems": ["missing_SHA256SUMS"]}
    listed = {}
    for ln in sums_p.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            h, _, name = ln.partition("  ")
            listed[name.strip()] = h.strip()
    for m in MANDATORY:
        if m not in listed:
            P.append(f"mandatory_not_listed:{m}")
    checked = {}
    for name, h in listed.items():
        fp = out / name
        if not fp.is_file():
            P.append(f"listed_file_missing:{name}")
            continue
        ok = hashlib.sha256(fp.read_bytes()).hexdigest() == h
        checked[name] = ok
        if not ok:
            P.append(f"sha256_mismatch:{name}")
    rep = {}
    try:
        r = json.loads((out / MANDATORY[0]).read_text(encoding="utf-8"))
        a = r["E24C"]["analysis"]
        dz = a["design"]
        if dz["pairs_total"] - dz["rating_ties_excluded"] != dz["untied_pairs"]:
            P.append("design_arithmetic")
        mean_outside = []
        for k, c in a["contrasts"].items():
            m, (lo, hi) = c["mean"], c["ci95"]
            if not (-1 <= lo <= hi <= 1 and -1 <= m <= 1):
                P.append(f"ci_malformed:{k}")
            elif not (lo <= m <= hi):
                # percentile CI of a weighted-ratio bootstrap may legitimately exclude the point estimate:
                # disclosed, never a refusal (no outcome-shape-dependent readiness)
                mean_outside.append(k)
            if c.get("valid_draws") != N_BOOT:
                P.append(f"valid_draws:{k}={c.get('valid_draws')}")
        rep = {"n_participants": dz["n_participants"], "n_videos": dz["n_videos"], "n_themes": dz["n_themes"],
               "n_sessions": dz.get("n_sessions"), "pairs_total": dz["pairs_total"],
               "untied_pairs": dz["untied_pairs"], "ties": dz["rating_ties_excluded"],
               "below_stage0_metadata_thresholds_disclosure":
                   bool(dz["n_participants"] < 150 or dz["n_videos"] < 200),
               "contrasts_with_mean_outside_percentile_ci_disclosure": mean_outside}
    except (OSError, KeyError, TypeError, ValueError) as err:
        P.append(f"receipt_unreadable:{type(err).__name__}")
    return {"status": "verified" if not P else "problems", "problems": P, "sha256_checked": checked,
            "actual_scored_population": rep}


if __name__ == "__main__":
    res = verify(Path(sys.argv[1]))
    print(json.dumps(res, indent=1))
    raise SystemExit(0 if res["status"] == "verified" else 1)
