"""Strict fail-closed scorer for Campaign E24C Part M (FREEZE_E24C.md).

    python -B -m physiotrust.verify.score_e24c RECEIPT --sums SHA256SUMS.txt --revision <40-hex> \
        [--provenance TRUSTED_PROVENANCE_E24C.json] [--allow-fixture]

Revision-bound protocol + code, SHA256SUMS and external provenance binding; exact count and arm/contrast
arithmetic; independent re-derivation of the frozen Part M and Part L labels (no import of the analysis module).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

from .. import receipt_contract as RC
from .score_e23c import _SHA40, _git, manifest_at_revision as _man_e23c  # noqa: F401  (shared git helpers)

SCORER_REVISION = "score_e24c/1"
PINNED_PROTOCOL_LF_SHA256 = "6042691ac38dfd3b80e7c03a6b4a639cedb52505f6c9e5baa49827f342a867ac"
FREEZES = ("FREEZE_E20.md", "FREEZE_E22.md", "FREEZE_E23C.md", "FREEZE_E24C.md")
ARMS = {"B0", "B1", "B2", "REF", "LAG", "T", "PH0", "PH1", "PH1S"}
PAIRS = {"T_vs_REF": ("T", "REF"), "T_vs_LAG": ("T", "LAG"), "B2_vs_B1": ("B2", "B1"), "REF_vs_B1": ("REF", "B1"),
         "B1_vs_B0": ("B1", "B0"), "T_vs_B0": ("T", "B0"), "LAG_vs_REF": ("LAG", "REF"),
         "PH1_vs_T": ("PH1", "T"), "PH1_vs_PH1S": ("PH1", "PH1S"), "PH0_vs_REF": ("PH0", "REF")}
MARGIN = 0.01
CTRL_TOL = 0.005
REPO = Path(__file__).resolve().parents[2]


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


def _ci(node: Any) -> tuple[float, float, float] | None:
    if not isinstance(node, dict):
        return None
    m, ci = RC.exact_finite_float(node.get("mean"), lo=-1.0, hi=1.0), node.get("ci95")
    if m is None or not (isinstance(ci, list) and len(ci) == 2):
        return None
    lo, hi = (RC.exact_finite_float(x, lo=-1.0, hi=1.0) for x in ci)
    if lo is None or hi is None or lo > hi:
        return None
    return m, lo, hi


def label_m(acc, ll) -> str:
    if acc[2] < MARGIN:
        return "physiology_ordering_meaningful_gain_excluded"
    if ll[1] > 0 and acc[0] >= MARGIN:
        return "physiology_ordering_gain_supported"
    return "inconclusive"


def label_l(acc, ll, lag, ctrl_pass: bool) -> str:
    if acc[2] < MARGIN:
        return "individual_ordering_meaningful_gain_excluded"
    if ll[1] > 0 and acc[0] >= MARGIN and lag[1] > 0:
        return "individual_ordering_supported" if ctrl_pass else "control_failed"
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
    mounted = r.get("mode") == "organizer_mount"
    if not mounted and not (allow_fixture and r.get("mode") == "synthetic_fixture"):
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
                proto = _git("show", f"{revision}:physiotrust/FREEZE_E24C.md").replace(b"\r\n", b"\n")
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
        pv = RC.verify_trusted_provenance(receipt_path, r, provenance_path, expected_campaign="E24C",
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

    e = r.get("E24C") if isinstance(r.get("E24C"), dict) else {}
    a = e.get("analysis") if isinstance(e.get("analysis"), dict) else {}
    if e.get("status") != "computed" or a.get("status") != "computed":
        P.append("e24c_not_computed")
        return {"status": "refused", "problems": sorted(set(P))}
    st0 = r.get("stage0") if isinstance(r.get("stage0"), dict) else {}
    if a.get("stage0") != st0 or RC.exact_bool(st0.get("stage0_passed")) is not True:
        P.append("stage0_mismatch_or_not_passed")
    ep, ev = RC.exact_int(st0.get("eligible_participants")), RC.exact_int(st0.get("eligible_videos"))
    if mounted and (ep is None or ep < 150 or ev is None or ev < 200):
        P.append("stage0_thresholds_not_met")
    dz = a.get("design") if isinstance(a.get("design"), dict) else {}
    tot, ties, unt = (RC.exact_int(dz.get(k)) for k in ("pairs_total", "rating_ties_excluded", "untied_pairs"))
    if None in (tot, ties, unt) or unt < 1 or tot - ties != unt:
        P.append("impossible_pair_counts")
    npart, nvid = RC.exact_int(dz.get("n_participants"), lo=2), RC.exact_int(dz.get("n_videos"), lo=2)
    if npart is None or nvid is None or (ep is not None and npart > ep) or (ev is not None and nvid > ev):
        P.append("impossible_population_counts")
    arms = a.get("arms") if isinstance(a.get("arms"), dict) else {}
    acc, ll = {}, {}
    if set(arms) != ARMS:
        P.append("arm_set_not_frozen")
    for k, v in arms.items():
        x = RC.exact_finite_float((v or {}).get("accuracy"), lo=0.0, hi=1.0) if isinstance(v, dict) else None
        y = RC.exact_finite_float((v or {}).get("log_loss"), lo=0.0, hi=30.0) if isinstance(v, dict) else None
        if x is None or y is None:
            P.append(f"arm_malformed:{k}")
        else:
            acc[k], ll[k] = x, y
    con = a.get("contrasts") if isinstance(a.get("contrasts"), dict) else {}
    want = {f"{c}:{m}" for c in PAIRS for m in ("acc", "ll_reduction")}
    if set(con) != want:
        P.append("contrast_set_not_frozen")
    T: dict[str, tuple[float, float, float]] = {}
    for c, (x, y) in PAIRS.items():
        for m in ("acc", "ll_reduction"):
            t = _ci(con.get(f"{c}:{m}"))
            if t is None:
                P.append(f"contrast_malformed:{c}:{m}")
                continue
            T[f"{c}:{m}"] = t
            if x in acc and y in acc:
                ref = acc[x] - acc[y] if m == "acc" else ll[y] - ll[x]
                if abs(t[0] - ref) > 1e-12:
                    P.append(f"contrast_not_arm_difference:{c}:{m}")
    ctrl = a.get("donor_control") if isinstance(a.get("donor_control"), dict) else {}
    cm = RC.exact_finite_float(ctrl.get("mean_acc_minus_REF"), lo=-1.0, hi=1.0)
    cp = RC.exact_bool(ctrl.get("passes"))
    if cm is None or cp is None or RC.exact_int(ctrl.get("draws"), lo=1) != 100:
        P.append("donor_control_malformed")
    elif cp is not (cm <= CTRL_TOL):
        P.append("donor_control_pass_flag_inconsistent")
    derived: dict[str, Any] = {}
    need = {"PH1_vs_T:acc", "PH1_vs_T:ll_reduction", "PH1_vs_PH1S:acc", "T_vs_REF:acc", "T_vs_REF:ll_reduction",
            "T_vs_LAG:acc"}
    if need <= set(T) and cp is not None:
        lm = label_m(T["PH1_vs_T:acc"], T["PH1_vs_T:ll_reduction"])
        derived = {"status": "decided", "label": lm,
                   "trial_specific": bool(lm == "physiology_ordering_gain_supported" and T["PH1_vs_PH1S:acc"][1] > 0),
                   "part_l_label_on_this_population": label_l(T["T_vs_REF:acc"], T["T_vs_REF:ll_reduction"],
                                                              T["T_vs_LAG:acc"], cp)}
    stored = e.get("decisions") if isinstance(e.get("decisions"), dict) else {}
    for k in ("status", "label", "trial_specific", "part_l_label_on_this_population"):
        if derived.get(k) != stored.get(k):
            P.append(f"stored_{k}_differs_from_rederived")
    return {"status": "scored" if not P else "problems", "problems": sorted(set(P)), "scorer": SCORER_REVISION,
            "receipt_sha256": rec_sha, "derived": derived, "trusted_provenance": prov_ok,
            "primary": {k: T.get(k) for k in ("PH1_vs_T:acc", "PH1_vs_T:ll_reduction", "T_vs_REF:acc")}}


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
