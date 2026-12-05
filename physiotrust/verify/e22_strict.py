"""Strict, fail-closed, versioned successor verifier for E22 receipts (does not replace `score_e22`).

    python -B -m physiotrust.verify.e22_strict RECEIPT --sums SHA256SUMS.txt --revision <40-hex> \
        [--provenance TRUSTED_PROVENANCE.json] [--allow-fixture]

Binds the receipt to (1) the protocol and code blobs of an exact git revision (not the working tree), (2) the
organizer SHA256SUMS file, (3) an external trusted-provenance envelope, and re-derives every number it can:
arm/contrast consistency, CI well-formedness, population-count possibility, Stage-0 thresholds, design constants,
control average, and the decision label (independent re-implementation, not E22.decide).
Lives outside every campaign code manifest so the historical scorer and its hashes stay reproducible.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

from .. import receipt_contract as RC

VERIFIER_REVISION = "verify_e22_strict/1"
PINNED_PROTOCOL_LF_SHA256 = "1445199c86876ce0e716e86e457d4cacabe06c94f1053f5e7150b503129070e4"
ARMS = {"T0", "T0C", "T1", "CAL5", "T1C"}
CONTRASTS = {"T1C_minus_T0C": ("T1C", "T0C"), "T1C_minus_CAL5": ("T1C", "CAL5"), "CAL5_minus_T1": ("CAL5", "T1"),
             "T1_minus_T0_query_subset": ("T1", "T0"), "T0C_minus_T0": ("T0C", "T0")}
LABELS = {"physiology_adds_beyond_calibration", "practical_gain_beyond_calibration_excluded", "inconclusive",
          "control_failure", "insufficient_data", "rejected_stage0_gate"}
MARGIN = 0.01
_SHA40 = re.compile(r"^[0-9a-f]{40}$")
REPO = Path(__file__).resolve().parents[2]


def _git(*args: str) -> bytes:
    return subprocess.run(["git", "-C", str(REPO), *args], check=True, capture_output=True).stdout


def manifest_at_revision(rev: str) -> dict:
    """Re-implements campaign_e22.code_manifest over git blobs of `rev` (top-level *.py, method/*, raw/*, freezes,
    capabilities.json; only .py/.json/.md files; LF-normalised)."""
    names = _git("ls-tree", "-r", "--name-only", rev, "physiotrust/").decode().splitlines()
    sel = []
    for n in names:
        rel = n[len("physiotrust/"):]
        parts = rel.split("/")
        ok = (len(parts) == 1 and rel.endswith(".py")) or (len(parts) == 2 and parts[0] in {"method", "raw"}) \
            or rel in {"FREEZE_E20.md", "FREEZE_E22.md", "capabilities.json"}
        if ok and Path(rel).suffix in {".py", ".json", ".md"}:
            sel.append(rel)
    digest = {r: hashlib.sha256(_git("show", f"{rev}:physiotrust/{r}").replace(b"\r\n", b"\n")).hexdigest() for r in sel}
    whole = hashlib.sha256("".join(f"{k}\t{digest[k]}\n" for k in sorted(digest)).encode()).hexdigest()
    return {"files": digest, "sha256": whole}


def _f(x: Any, lo: float, hi: float) -> float | None:
    return RC.exact_finite_float(x, lo=lo, hi=hi)


def _label(m: float, lo: float, hi: float, wc: float) -> str:
    if abs(wc - 0.5) > 0.01:
        return "control_failure"
    if lo > 0 and m >= MARGIN:
        return "physiology_adds_beyond_calibration"
    if hi < MARGIN:
        return "practical_gain_beyond_calibration_excluded"
    return "inconclusive"


def verify(receipt_path: str | Path, *, sums_path: str | Path | None = None, revision: str | None = None,
           provenance_path: str | Path | None = None, allow_fixture: bool = False,
           expected_manifest: dict | None = None) -> dict:
    P: list[str] = []
    try:
        r = RC.strict_load_json(receipt_path)
    except (OSError, ValueError, TypeError, OverflowError) as err:
        return {"status": "refused", "problems": [f"strict_json:{type(err).__name__}:{err}"[:200]]}
    if not isinstance(r, dict):
        return {"status": "refused", "problems": ["receipt_not_an_object"]}
    if RC.has_nonfinite(r):
        return {"status": "refused", "problems": ["nonfinite_value_in_receipt"]}
    if r.get("contract_version") != RC.CONTRACT_VERSION:
        P.append("unsupported_contract_version")
    mode = r.get("mode")
    mounted = mode == "organizer_mount"
    if not mounted and not (allow_fixture and mode == "synthetic_fixture"):
        P.append("mode_not_verifiable")
    if r.get("job_status") != "completed":
        P.append("job_not_completed")

    # ---- protocol + code binding to an exact revision (mounted) or a supplied manifest (fixture tests)
    if mounted:
        if not isinstance(revision, str) or not _SHA40.fullmatch(revision):
            P.append("missing_or_invalid_execution_revision")
            man = None
        else:
            try:
                proto = _git("show", f"{revision}:physiotrust/FREEZE_E22.md").replace(b"\r\n", b"\n")
                if hashlib.sha256(proto).hexdigest() != PINNED_PROTOCOL_LF_SHA256:
                    P.append("protocol_at_revision_differs_from_pin")
                man = manifest_at_revision(revision)
            except subprocess.CalledProcessError:
                P.append("revision_not_in_repository")
                man = None
    else:
        man = expected_manifest
    if r.get("protocol_lf_sha256") != PINNED_PROTOCOL_LF_SHA256:
        P.append("receipt_protocol_hash_not_pinned")
    if man is None:
        P.append("code_binding_unavailable")
    else:
        if r.get("code_sha256") != man["sha256"]:
            P.append("code_sha256_not_bound_to_revision")
        if r.get("code_files") != man["files"]:
            P.append("code_files_not_bound_to_revision")

    # ---- organizer SHA256SUMS binding
    rec_sha = hashlib.sha256(Path(receipt_path).read_bytes()).hexdigest()
    if sums_path is None:
        if mounted:
            P.append("missing_sha256sums")
    else:
        lines = Path(sums_path).read_text(encoding="utf-8").split("\n")
        listed = {ln.split("  ", 1)[1].strip(): ln.split("  ", 1)[0] for ln in lines if "  " in ln}
        if listed.get(Path(receipt_path).name) != rec_sha:
            P.append("receipt_not_bound_to_sha256sums")

    # ---- external trusted provenance (mounted only)
    prov = None
    if mounted:
        prov = RC.verify_trusted_provenance(receipt_path, r, provenance_path, expected_campaign="E22",
                                            expected_protocol_lf_sha256=PINNED_PROTOCOL_LF_SHA256,
                                            expected_code_sha256=(man or {}).get("sha256", ""),
                                            expected_scorer_revision=VERIFIER_REVISION)
        if not prov["verified"]:
            P.extend(prov["problems"])
        else:
            pj = json.loads(Path(provenance_path).read_text(encoding="utf-8"))  # type: ignore[arg-type]
            if pj.get("execution_revision") != revision:
                P.append("provenance_execution_revision_differs_from_bound_revision")

    # ---- extraction / population authorization
    ext = r.get("extraction") if isinstance(r.get("extraction"), dict) else {}
    if RC.exact_int(ext.get("eye_access_violations")) != 0:
        P.append("eye_access_violations_not_exact_zero")
    cnt = ext.get("counts") if isinstance(ext.get("counts"), dict) else {}
    planned = RC.exact_int(ext.get("recordings_planned"), lo=1)
    if planned is None or RC.exact_int(cnt.get("attempted_recordings"), lo=1) != planned \
            or RC.exact_int(cnt.get("unattempted_recordings")) != 0 or RC.exact_int(cnt.get("timed_out_recordings")) != 0:
        P.append("incomplete_or_malformed_extraction")
    if mounted:
        from ..score_e20 import _valid_mounted_exclusion
        if not _valid_mounted_exclusion(r.get("cohort_exclusion")):
            P.append("mounted_exclusion_proof_invalid")

    # ---- analysis
    e22 = r.get("E22") if isinstance(r.get("E22"), dict) else {}
    a = e22.get("analysis") if isinstance(e22.get("analysis"), dict) else {}
    st0 = r.get("stage0") if isinstance(r.get("stage0"), dict) else {}
    if e22.get("status") != "computed":
        P.append("e22_not_computed")
        return {"status": "refused", "problems": sorted(set(P))}
    if a.get("stage0") != st0 or RC.exact_bool(st0.get("stage0_passed")) is not True:
        P.append("stage0_mismatch_or_not_passed")
    elig_p = RC.exact_int(st0.get("eligible_participants"))
    elig_v = RC.exact_int(st0.get("eligible_videos"))
    if mounted and (elig_p is None or elig_p < 150 or elig_v is None or elig_v < 200):
        P.append("stage0_thresholds_150_200_not_met")
    if RC.exact_int(a.get("support_k")) != 5 or RC.exact_int(a.get("query_from_position")) != 10:
        P.append("design_constants_changed")
    prim = a.get("primary_person_disjoint_5fold") if isinstance(a.get("primary_person_disjoint_5fold"), dict) else {}
    arms = prim.get("arm_mean_concordance")
    if not isinstance(arms, dict) or set(arms) != ARMS:
        P.append("arm_set_not_frozen")
        arms = {}
    av = {k: _f(v, 0.0, 1.0) for k, v in arms.items()}
    if any(v is None for v in av.values()):
        P.append("arm_value_not_finite_probability")
    con = prim.get("contrasts")
    if not isinstance(con, dict) or set(con) != set(CONTRASTS):
        P.append("contrast_set_not_frozen")
        con = {}
    for c, (x, y) in CONTRASTS.items():
        node = con.get(c) if isinstance(con.get(c), dict) else {}
        m = _f(node.get("mean"), -1.0, 1.0)
        ci = node.get("ci95")
        if m is None or not (isinstance(ci, list) and len(ci) == 2):
            P.append(f"contrast_malformed:{c}")
            continue
        lo, hi = _f(ci[0], -1.0, 1.0), _f(ci[1], -1.0, 1.0)
        if lo is None or hi is None or lo > hi:
            P.append(f"ci_malformed:{c}")
        if av.get(x) is not None and av.get(y) is not None and abs(m - (av[x] - av[y])) > 1e-12:
            P.append(f"contrast_mean_not_arm_difference:{c}")
    pairs = RC.exact_int(prim.get("untied_fold_matched_pairs"), lo=1)
    total = RC.exact_int(prim.get("total_same_video_fold_pairs"), lo=1)
    ties = RC.exact_int(prim.get("rating_ties_excluded"))
    npart = RC.exact_int(prim.get("n_participants"), lo=2)
    nvid = RC.exact_int(prim.get("n_videos"), lo=1)
    qrows = RC.exact_int(a.get("query_rows"), lo=1)
    trials = RC.exact_int(a.get("valid_first_exposure_trials"), lo=1)
    if None in (pairs, total, ties, npart, nvid, qrows, trials):
        P.append("population_count_malformed")
    else:
        if pairs + ties != total:
            P.append("impossible_counts:untied_plus_ties_ne_total")
        if qrows > trials or RC.exact_int(prim.get("unique_scored_observations")) != qrows:
            P.append("impossible_counts:query_rows")
        if (elig_p is not None and npart > elig_p) or (elig_v is not None and nvid > elig_v):
            P.append("impossible_counts:exceeds_stage0_eligible")
        if total > qrows * (qrows - 1) // 2:
            P.append("impossible_counts:pairs_exceed_combinatorial_bound")
    pt = prim.get("prediction_ties_by_arm")
    if not isinstance(pt, dict) or set(pt) != ARMS or any(RC.exact_int(v) is None or (pairs and RC.exact_int(v) > pairs)
                                                         for v in pt.values()):
        P.append("prediction_ties_malformed")
    wpn = a.get("negative_control_wrong_person") if isinstance(a.get("negative_control_wrong_person"), dict) else {}
    shifts = wpn.get("per_shift")
    wc = _f(wpn.get("wrong_person_cal5_mean_over_shifts"), 0.0, 1.0)
    if not (isinstance(shifts, list) and len(shifts) == 5 and all(_f(s, 0.0, 1.0) is not None for s in shifts)) \
            or wc is None or abs(wc - math.fsum(shifts) / 5) > 1e-12:
        P.append("wrong_person_control_malformed")

    # ---- independent decision re-derivation
    stored = (e22.get("decisions") or {}) if isinstance(e22.get("decisions"), dict) else {}
    node = con.get("T1C_minus_T0C") if isinstance(con.get("T1C_minus_T0C"), dict) else {}
    derived = None
    try:
        derived = _label(float(node["mean"]), float(node["ci95"][0]), float(node["ci95"][1]), float(wc))  # type: ignore[arg-type]
    except (KeyError, TypeError, ValueError, IndexError):
        P.append("decision_inputs_missing")
    if stored.get("primary_e22_status") not in LABELS:
        P.append("stored_label_not_in_frozen_vocabulary")
    if derived is not None and stored.get("primary_e22_status") != derived:
        P.append("stored_label_differs_from_rederived")
    if wc is not None and stored.get("wrong_person_cal5") != wpn.get("wrong_person_cal5_mean_over_shifts"):
        P.append("stored_control_value_differs")

    return {"status": "verified" if not P else "problems", "problems": sorted(set(P)), "verifier": VERIFIER_REVISION,
            "receipt_sha256": rec_sha, "bound_revision": revision if mounted else None,
            "derived_label": derived, "trusted_provenance": (prov or {}).get("verified")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("receipt", type=Path)
    ap.add_argument("--sums", type=Path)
    ap.add_argument("--revision")
    ap.add_argument("--provenance", type=Path)
    ap.add_argument("--allow-fixture", action="store_true")
    a = ap.parse_args(argv)
    out = verify(a.receipt, sums_path=a.sums, revision=a.revision, provenance_path=a.provenance,
                 allow_fixture=a.allow_fixture)
    print(json.dumps(out, indent=1))
    return 0 if out["status"] == "verified" else 1


if __name__ == "__main__":
    sys.exit(main())
