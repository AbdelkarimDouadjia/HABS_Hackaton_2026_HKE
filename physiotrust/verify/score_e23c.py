"""Strict fail-closed scorer for Campaign E23C Part M (FREEZE_E23C.md incl. Amendments A1, A2).

    python -B -m physiotrust.verify.score_e23c RECEIPT --sums SHA256SUMS.txt --revision <40-hex> \
        [--provenance TRUSTED_PROVENANCE_E23C.json] [--allow-fixture]

Revision-bound protocol + code, SHA256SUMS and external provenance binding; exact arm/contrast/count consistency;
CAL5 identity; independent re-derivation of every frozen label; E22 closure cross-checked against the pinned E22
mounted receipt values.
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

SCORER_REVISION = "score_e23c/1"
PINNED_PROTOCOL_LF_SHA256 = "5b139a3f0a49d63842a6034f73fa9d3bf11e98070a1ac05e8fd5432da91919ac"
FREEZES = ("FREEZE_E20.md", "FREEZE_E22.md", "FREEZE_E23C.md")
ARMS = {"T0", "T0DC", "TASTE", "DRIFT", "CAL5", "T1", "T1DC", "T1DC_SURR"}
CONTRASTS = {"TASTE_minus_T0": ("TASTE", "T0"), "TASTE_minus_DRIFT": ("TASTE", "DRIFT"),
             "TASTE_minus_T0DC": ("TASTE", "T0DC"), "DRIFT_minus_T0": ("DRIFT", "T0"), "T0DC_minus_T0": ("T0DC", "T0"),
             "T1DC_minus_T0DC": ("T1DC", "T0DC"), "T1_minus_T0": ("T1", "T0"),
             "T1DC_minus_T1DC_SURR": ("T1DC", "T1DC_SURR")}
# E22 mounted receipt (organizer job da8d0280...-d83571), pinned for the reproduction check
E22_ARMS = {"T0": 0.5133975075297752, "T0C": 0.54444092343482, "T1": 0.516981926203724,
            "CAL5": 0.5446163217657534, "T1C": 0.5357941612358109}
E22_SHIFTS = [0.49972107582805336, 0.4981856218670586, 0.4980920393899887, 0.5316567922779452, 0.5053977518637774]
MARGIN = 0.01
_SHA40 = re.compile(r"^[0-9a-f]{40}$")
REPO = Path(__file__).resolve().parents[2]


def _git(*args: str) -> bytes:
    return subprocess.run(["git", "-C", str(REPO), *args], check=True, capture_output=True).stdout


def manifest_at_revision(rev: str) -> dict:
    names = _git("ls-tree", "-r", "--name-only", rev, "physiotrust/").decode().splitlines()
    sel = []
    for n in names:
        rel = n[len("physiotrust/"):]
        parts = rel.split("/")
        ok = (len(parts) == 1 and rel.endswith(".py")) or (len(parts) == 2 and parts[0] in {"method", "raw"}) \
            or rel in set(FREEZES) | {"capabilities.json"}
        if ok and Path(rel).suffix in {".py", ".json", ".md"}:
            sel.append(rel)
    d = {r: hashlib.sha256(_git("show", f"{rev}:physiotrust/{r}").replace(b"\r\n", b"\n")).hexdigest() for r in sel}
    return {"files": d, "sha256": hashlib.sha256("".join(f"{k}\t{d[k]}\n" for k in sorted(d)).encode()).hexdigest()}


def _ff(x: Any, lo: float = -1.0, hi: float = 1.0) -> float | None:
    return RC.exact_finite_float(x, lo=lo, hi=hi)


def _ci(node: Any) -> tuple[float, float, float] | None:
    if not isinstance(node, dict):
        return None
    m, ci = _ff(node.get("mean")), node.get("ci95")
    if m is None or not (isinstance(ci, list) and len(ci) == 2):
        return None
    lo, hi = _ff(ci[0]), _ff(ci[1])
    if lo is None or hi is None or lo > hi:
        return None
    return m, lo, hi


def label_physiology(t: tuple[float, float, float]) -> str:
    m, lo, hi = t
    if lo > 0 and m >= MARGIN:
        return "interaction_gain_supported"
    if hi < MARGIN:
        return "practical_interaction_gain_excluded"
    return "inconclusive"


def label_taste(t: tuple[float, float, float], spec: tuple[float, float, float]) -> str:
    m, lo, hi = t
    if lo > 0 and m >= MARGIN:
        return "interaction_gain_supported" if spec[1] > 0 else "history_gain_not_theme_specific"
    if hi < MARGIN:
        return "practical_interaction_gain_excluded"
    return "inconclusive"


def score(receipt_path: str | Path, *, sums_path=None, revision: str | None = None, provenance_path=None,
          allow_fixture: bool = False, expected_manifest: dict | None = None,
          pinned_protocol: str | None = None) -> dict:
    pin = pinned_protocol or PINNED_PROTOCOL_LF_SHA256
    P: list[str] = []
    try:
        r = RC.strict_load_json(receipt_path)
    except (OSError, ValueError, TypeError, OverflowError) as err:
        return {"status": "refused", "problems": [f"strict_json:{type(err).__name__}"]}
    if not isinstance(r, dict) or RC.has_nonfinite(r):
        return {"status": "refused", "problems": ["receipt_not_object_or_nonfinite"]}
    if r.get("contract_version") != RC.CONTRACT_VERSION:
        P.append("unsupported_contract_version")
    mode = r.get("mode")
    mounted = mode == "organizer_mount"
    if not mounted and not (allow_fixture and mode == "synthetic_fixture"):
        P.append("mode_not_scorable")
    if r.get("job_status") != "completed":
        P.append("job_not_completed")
    man = expected_manifest
    if mounted:
        man = None
        if not isinstance(revision, str) or not _SHA40.fullmatch(revision):
            P.append("missing_or_invalid_execution_revision")
        else:
            try:
                proto = _git("show", f"{revision}:physiotrust/FREEZE_E23C.md").replace(b"\r\n", b"\n")
                if hashlib.sha256(proto).hexdigest() != pin:
                    P.append("protocol_at_revision_differs_from_pin")
                man = manifest_at_revision(revision)
            except subprocess.CalledProcessError:
                P.append("revision_not_in_repository")
    if r.get("protocol_lf_sha256") != pin:
        P.append("receipt_protocol_hash_not_pinned")
    if man is None:
        P.append("code_binding_unavailable")
    elif r.get("code_sha256") != man["sha256"] or r.get("code_files") != man["files"]:
        P.append("code_not_bound_to_revision")
    rec_sha = hashlib.sha256(Path(receipt_path).read_bytes()).hexdigest()
    if sums_path is not None:
        listed = {ln.split("  ", 1)[1].strip(): ln.split("  ", 1)[0]
                  for ln in Path(sums_path).read_text(encoding="utf-8").split("\n") if "  " in ln}
        if listed.get(Path(receipt_path).name) != rec_sha:
            P.append("receipt_not_bound_to_sha256sums")
    elif mounted:
        P.append("missing_sha256sums")
    prov_ok = None
    if mounted:
        pv = RC.verify_trusted_provenance(receipt_path, r, provenance_path, expected_campaign="E23C",
                                          expected_protocol_lf_sha256=pin,
                                          expected_code_sha256=(man or {}).get("sha256", ""),
                                          expected_scorer_revision=SCORER_REVISION)
        prov_ok = pv["verified"]
        P.extend(pv["problems"])
        if pv["verified"] and json.loads(Path(provenance_path).read_text(encoding="utf-8")).get("execution_revision") != revision:
            P.append("provenance_revision_differs")
        from ..score_e20 import _valid_mounted_exclusion
        if not _valid_mounted_exclusion(r.get("cohort_exclusion")):
            P.append("mounted_exclusion_proof_invalid")
    ext = r.get("extraction") if isinstance(r.get("extraction"), dict) else {}
    if RC.exact_int(ext.get("eye_access_violations")) != 0:
        P.append("eye_access_violations_not_exact_zero")

    e = r.get("E23C") if isinstance(r.get("E23C"), dict) else {}
    a = e.get("analysis") if isinstance(e.get("analysis"), dict) else {}
    if e.get("status") != "computed" or a.get("status") != "computed":
        P.append("e23c_not_computed")
        return {"status": "refused", "problems": sorted(set(P))}
    st0 = r.get("stage0") if isinstance(r.get("stage0"), dict) else {}
    if a.get("stage0") != st0 or RC.exact_bool(st0.get("stage0_passed")) is not True:
        P.append("stage0_mismatch_or_not_passed")
    ep, ev = RC.exact_int(st0.get("eligible_participants")), RC.exact_int(st0.get("eligible_videos"))
    if mounted and (ep is None or ep < 150 or ev is None or ev < 200):
        P.append("stage0_thresholds_not_met")
    if RC.exact_int(a.get("support_k")) != 5 or RC.exact_int(a.get("query_from_position")) != 10:
        P.append("design_constants_changed")
    av = a.get("availability") if isinstance(a.get("availability"), dict) else {}
    uf = _ff(av.get("unavailable_fraction"), 0.0, 1.0)
    if uf is None or uf > 0.005 or RC.exact_int(av.get("unavailable_rows")) is None:
        P.append("availability_failure_or_malformed")
    dd = a.get("dd") if isinstance(a.get("dd"), dict) else {}
    arms = dd.get("arm_mean_dd_concordance")
    if not isinstance(arms, dict) or set(arms) != ARMS or any(_ff(v, 0.0, 1.0) is None for v in arms.values()):
        P.append("dd_arms_malformed")
        arms = {}
    con = dd.get("contrasts") if isinstance(dd.get("contrasts"), dict) else {}
    if set(con) != set(CONTRASTS):
        P.append("dd_contrast_set_not_frozen")
    T: dict[str, tuple[float, float, float]] = {}
    for c, (x, y) in CONTRASTS.items():
        t = _ci(con.get(c))
        if t is None:
            P.append(f"contrast_malformed:{c}")
            continue
        T[c] = t
        if x in arms and y in arms and abs(t[0] - (arms[x] - arms[y])) > 1e-12:
            P.append(f"contrast_not_arm_difference:{c}")
    cand, excl, ties, unt = (RC.exact_int(dd.get(k)) for k in
                             ("candidate_quadruples", "drift_window_excluded", "rating_ties_excluded", "untied_quadruples"))
    if None in (cand, excl, ties, unt) or unt < 1 or cand - excl - ties != unt:
        P.append("impossible_quadruple_counts")
    npart, nvid = RC.exact_int(dd.get("n_participants"), lo=2), RC.exact_int(dd.get("n_videos"), lo=2)
    if npart is None or nvid is None or (ep is not None and npart > ep) or (ev is not None and nvid > ev):
        P.append("impossible_population_counts")
    cal = _ff(dd.get("cal5_identity_max_abs_dev"), 0.0, 1.0)
    if cal is None:
        P.append("cal5_identity_missing")
    wp = (a.get("wp_taste_control") or {}).get("mean_over_draws") if isinstance(a.get("wp_taste_control"), dict) else None
    wpf = _ff(wp, 0.0, 1.0)
    if wpf is None:
        P.append("wp_control_missing")
    # ---- independent decision re-derivation
    derived: dict[str, Any] = {}
    if cal is not None and wpf is not None and {"T1DC_minus_T0DC", "TASTE_minus_T0", "TASTE_minus_DRIFT"} <= set(T):
        if cal > 1e-9:
            derived = {"status": "implementation_failure"}
        else:
            derived = {"taste_status": label_taste(T["TASTE_minus_T0"], T["TASTE_minus_DRIFT"]),
                       "wp_taste_control_mean": wpf}
            if abs(wpf - 0.5) > 0.01:
                derived["status"] = "control_failure"
            else:
                derived["status"] = "decided"
                derived["primary_e23c_status"] = label_physiology(T["T1DC_minus_T0DC"])
    stored = e.get("decisions") if isinstance(e.get("decisions"), dict) else {}
    for k in ("status", "primary_e23c_status", "taste_status"):
        if derived.get(k) != stored.get(k):
            P.append(f"stored_{k}_differs_from_rederived")
    # ---- E22 closure
    clo = a.get("e22_closure") if isinstance(a.get("e22_closure"), dict) else {}
    c1 = clo.get("c1") if isinstance(clo.get("c1"), dict) else {}
    ex = _ff(c1.get("exact_expectation_all_nonself_shifts"), 0.0, 1.0)
    if ex is None:
        P.append("c1_missing")
    elif RC.exact_bool(c1.get("passes_within_0.01")) is not (abs(ex - 0.5) <= 0.01):
        P.append("c1_pass_flag_inconsistent")
    rep = clo.get("reproduced_arm_mean_concordance")
    sh = c1.get("e22_dispatched_shifts_1_5")
    reproduction = None
    if mounted:
        ok_arms = isinstance(rep, dict) and set(rep) == set(E22_ARMS) and all(
            _ff(rep[k], 0.0, 1.0) is not None and abs(rep[k] - E22_ARMS[k]) <= 1e-12 for k in E22_ARMS)
        ok_sh = isinstance(sh, list) and len(sh) == 5 and all(
            _ff(s, 0.0, 1.0) is not None and abs(s - t) <= 1e-12 for s, t in zip(sh, E22_SHIFTS))
        reproduction = {"e22_arms_reproduced": ok_arms, "e22_shifts_reproduced": ok_sh}
        if not ok_arms:
            P.append("e22_arm_reproduction_failed")
        if not ok_sh:
            P.append("e22_shift_reproduction_failed")
    return {"status": "scored" if not P else "problems", "problems": sorted(set(P)), "scorer": SCORER_REVISION,
            "receipt_sha256": rec_sha, "derived": derived, "e22_reproduction": reproduction,
            "c1_exact": ex, "trusted_provenance": prov_ok,
            "primary": {k: T.get(k) for k in ("T1DC_minus_T0DC", "TASTE_minus_T0", "TASTE_minus_DRIFT")}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("receipt", type=Path)
    ap.add_argument("--sums", type=Path)
    ap.add_argument("--revision")
    ap.add_argument("--provenance", type=Path)
    ap.add_argument("--allow-fixture", action="store_true")
    a = ap.parse_args(argv)
    out = score(a.receipt, sums_path=a.sums, revision=a.revision, provenance_path=a.provenance,
                allow_fixture=a.allow_fixture)
    print(json.dumps(out, indent=1))
    return 0 if out["status"] == "scored" else 1


if __name__ == "__main__":
    sys.exit(main())
