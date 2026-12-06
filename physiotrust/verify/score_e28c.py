"""Strict fail-closed scorer for Campaign E28C (FREEZE_E28C.md). Independent of the analysis module.

    python -B -m physiotrust.verify.score_e28c BUNDLE_DIR --revision <40-hex> \
        [--provenance TRUSTED_PROVENANCE_E28C.json] [--allow-fixture]

Binding checks (as score_e27c): pinned protocol, protocol and code manifest bound to the execution revision,
trusted external provenance, and the complete bundle (exact SHA256SUMS listing, every hash matching).

Content checks:
- extraction completion and an exact integer eye-access violation count of 0; Stage 0 thresholds;
- the E27C support gate re-derived from its own numbers; per-fold inner support re-derived from frozen minima;
- the policy and contrast sets are frozen; every contrast mean equals its policy decision-loss difference;
- bootstrap valid draws equal the frozen count; margin, abstention cost, ridge and threshold are the frozen values;
- the use accounting is arithmetic (helpful + harmful + neutral = use rate x differing share);
- the three frozen labels are re-derived.

The E27C reproduction check (T_ONLY and P_ALWAYS decision losses equal to the E27C receipt) is reported, not
blocking: a mismatch would mean the mount or the environment changed, and is disclosed with the result.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from .. import receipt_contract as RC
from .score_e23c import _SHA40, _git

SCORER_REVISION = "score_e28c/1"
PINNED_PROTOCOL_LF_SHA256 = "874d05295b6b7aa162e40848fa7ca8bebb8fa49427cfc032c13bc9261d45bbe8"
FREEZES = ("FREEZE_E20.md", "FREEZE_E22.md", "FREEZE_E23C.md", "FREEZE_E24C.md", "FREEZE_E26C.md", "FREEZE_E27C.md",
           "FREEZE_E28C.md")
REPORT, COVERAGE, SUMS = "physiotrust_e28c_study.json", "PHYSIOTRUST_E28C_COVERAGE.json", "SHA256SUMS.txt"
POLICIES = {"T_ONLY", "P_ALWAYS", "VALUE_USE", "RANDOM_USE", "UNCERTAINTY_USE", "MAXCONF_USE", "VALUE_ACQ",
            "RANDOM_ACQ", "UNCERTAINTY_ACQ", "ORACLE_USE"}
CONTRASTS = {"VALUE_USE_vs_T_ONLY": ("VALUE_USE", "T_ONLY"), "VALUE_USE_vs_RANDOM_USE": ("VALUE_USE", "RANDOM_USE"),
             "VALUE_USE_vs_UNCERTAINTY_USE": ("VALUE_USE", "UNCERTAINTY_USE"),
             "VALUE_USE_vs_P_ALWAYS": ("VALUE_USE", "P_ALWAYS"), "VALUE_USE_vs_MAXCONF_USE": ("VALUE_USE", "MAXCONF_USE"),
             "VALUE_ACQ_vs_T_ONLY": ("VALUE_ACQ", "T_ONLY"),
             "VALUE_ACQ_vs_UNCERTAINTY_ACQ": ("VALUE_ACQ", "UNCERTAINTY_ACQ"),
             "VALUE_ACQ_vs_RANDOM_ACQ": ("VALUE_ACQ", "RANDOM_ACQ"), "P_ALWAYS_vs_T_ONLY": ("P_ALWAYS", "T_ONLY"),
             "ORACLE_USE_vs_T_ONLY": ("ORACLE_USE", "T_ONLY")}
MARGIN, N_BOOT, COST, RIDGE, THRESHOLD = 0.005, 1000, 0.35, 1e-4, 0.0
MIN_DIFF_ROWS, MIN_PARTICIPANTS = 200, 20
GATE = {"pair_share_min": 0.5, "participant_mean_share_min": 0.5, "participants_with_any_min": 50}
E27C_DECISION_LOSS = {"T": 0.2647225340448286, "P": 0.26570520855353996}   # E27C receipt c5a29885..., full population
REPRO_TOL = 1e-9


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


def labels(T: dict[str, tuple[float, float, float]]) -> dict[str, str]:
    m, lo, hi = T["VALUE_USE_vs_T_ONLY"]
    if T["ORACLE_USE_vs_T_ONLY"][0] < MARGIN:
        prim = "value_use_not_testable_at_margin"
    elif hi < MARGIN:
        prim = "value_use_gain_excluded"
    elif m >= MARGIN and lo > 0:
        beyond = T["VALUE_USE_vs_RANDOM_USE"][1] > 0 and T["VALUE_USE_vs_UNCERTAINTY_USE"][1] > 0
        prim = "value_use_gain_supported" if beyond else "value_use_gain_not_value_specific"
    else:
        prim = "value_use_inconclusive"
    safety = "value_use_noninferior_to_T" if lo > -MARGIN else "value_use_noninferiority_not_shown"
    am, alo, ahi = T["VALUE_ACQ_vs_T_ONLY"]
    acq = ("value_acquire_gain_excluded" if ahi < MARGIN else
           "value_acquire_gain_supported" if am >= MARGIN and alo > 0 else "value_acquire_inconclusive")
    return {"status": "decided", "label": prim, "label_safety": safety, "label_acquire": acq}


def verify_bundle(bundle: Path) -> list[str]:
    P: list[str] = []
    sums = bundle / SUMS
    if not sums.is_file():
        return ["missing_sha256sums"]
    listed: dict[str, str] = {}
    for ln in sums.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        if "  " not in ln:
            P.append("malformed_sha256sums_line")
            continue
        h, name = ln.split("  ", 1)
        if name.strip() in listed:
            P.append(f"duplicate_listing:{name}")
        listed[name.strip()] = h.strip()
    if set(listed) != {REPORT, COVERAGE}:
        P.append("bundle_listing_not_exact")
    for name in (REPORT, COVERAGE):
        p = bundle / name
        if not p.is_file():
            P.append(f"missing_mandatory_artifact:{name}")
        elif listed.get(name) != hashlib.sha256(p.read_bytes()).hexdigest():
            P.append(f"artifact_hash_mismatch:{name}")
    return P


def _support(a: dict, P: list[str]) -> bool | None:
    sup = a.get("support") if isinstance(a.get("support"), dict) else {}
    cand, use = RC.exact_int(sup.get("candidate_pairs")), RC.exact_int(sup.get("usable_temporal_pairs"))
    nwith = RC.exact_int(sup.get("participants_with_any_usable_pair"))
    pshare = RC.exact_finite_float(sup.get("pair_share"), lo=0.0, hi=1.0)
    pmean = RC.exact_finite_float(sup.get("participant_mean_share"), lo=0.0, hi=1.0)
    stored = RC.exact_bool(sup.get("gate_passed"))
    if None in (cand, use, nwith, pshare, pmean, stored):
        P.append("support_malformed")
        return None
    if use > cand or (cand and abs(pshare - use / cand) > 1e-12) or (not cand and pshare != 0.0):
        P.append("support_pair_share_not_arithmetic")
    if sup.get("gate") != GATE:
        P.append("support_gate_thresholds_not_frozen")
    gate = bool(pshare >= GATE["pair_share_min"] and pmean >= GATE["participant_mean_share_min"]
                and nwith >= GATE["participants_with_any_min"])
    if gate is not stored:
        P.append("support_gate_not_rederived")
    return gate


def _folds(a: dict, P: list[str]) -> bool | None:
    folds = a.get("folds") if isinstance(a.get("folds"), dict) else None
    if not folds:
        P.append("folds_missing")
        return None
    ok_all = True
    for k, v in folds.items():
        if not isinstance(v, dict):
            P.append(f"fold_malformed:{k}")
            return None
        stored = RC.exact_bool(v.get("support_ok"))
        if v.get("reason") == "inner_build_insufficient":
            if stored is not False:
                P.append(f"fold_support_not_rederived:{k}")
            ok_all = False
            continue
        nd, npid = RC.exact_int(v.get("inner_diff_rows")), RC.exact_int(v.get("inner_diff_participants"))
        if nd is None or npid is None or stored is None:
            P.append(f"fold_malformed:{k}")
            return None
        ok = nd >= MIN_DIFF_ROWS and npid >= MIN_PARTICIPANTS
        if ok is not stored:
            P.append(f"fold_support_not_rederived:{k}")
        ok_all &= ok
    return ok_all


def _population(pop: dict, P: list[str], mounted: bool, nb: int | None) -> dict[str, tuple]:
    dz = pop.get("design") if isinstance(pop.get("design"), dict) else {}
    tot, ties, unt = (RC.exact_int(dz.get(k)) for k in ("pairs_total", "rating_ties_excluded", "untied_pairs"))
    if None in (tot, ties, unt) or unt < 1 or tot - ties != unt:
        P.append("impossible_pair_counts")
    nd = RC.exact_int(dz.get("differing_pairs"))
    if nd is None or (unt is not None and nd > unt):
        P.append("impossible_differing_pairs")
    pol = pop.get("policies") if isinstance(pop.get("policies"), dict) else {}
    if set(pol) != POLICIES:
        P.append("policy_set_not_frozen")
    L = {}
    for k, v in pol.items():
        x = RC.exact_finite_float((v or {}).get("decision_loss"), lo=0.0, hi=1.0) if isinstance(v, dict) else None
        if x is None:
            P.append(f"policy_malformed:{k}")
        else:
            L[k] = x
    con = pop.get("contrasts") if isinstance(pop.get("contrasts"), dict) else {}
    if set(con) != set(CONTRASTS):
        P.append("contrast_set_not_frozen")
    T: dict[str, tuple] = {}
    for c, (a, b) in CONTRASTS.items():
        node = con.get(c)
        t = _ci(node)
        if t is None:
            P.append(f"contrast_malformed:{c}")
            continue
        draws = RC.exact_int((node or {}).get("valid_draws"))
        if draws is None or (nb is not None and draws != nb) or (mounted and draws != N_BOOT):
            P.append(f"contrast_draws_not_frozen:{c}")
        if a in L and b in L and abs(t[0] - (L[b] - L[a])) > 1e-12:
            P.append(f"contrast_not_policy_difference:{c}")
        T[c] = t
    ua = pop.get("use_accounting") if isinstance(pop.get("use_accounting"), dict) else {}
    vals = {k: RC.exact_finite_float(ua.get(k), lo=0.0, hi=1.0) for k in
            ("use_rate_among_differing", "differing_share", "changes_helpful", "changes_harmful", "changes_neutral",
             "acquire_rate", "uncertainty_acquire_rate")}
    if None in vals.values():
        P.append("use_accounting_malformed")
    elif abs(vals["changes_helpful"] + vals["changes_harmful"] + vals["changes_neutral"]
             - vals["use_rate_among_differing"] * vals["differing_share"]) > 1e-9:
        P.append("use_accounting_not_arithmetic")
    return T


def score(bundle_dir: str | Path, *, revision: str | None = None, provenance_path=None, allow_fixture: bool = False,
          expected_manifest: dict | None = None, pinned_protocol: str | None = None) -> dict:
    pin = pinned_protocol or PINNED_PROTOCOL_LF_SHA256
    bundle = Path(bundle_dir)
    receipt_path = bundle / REPORT
    P = verify_bundle(bundle)
    try:
        r = RC.strict_load_json(receipt_path)
    except (OSError, ValueError, TypeError, OverflowError) as err:
        return {"status": "refused", "problems": sorted(set(P + [f"strict_json:{type(err).__name__}"]))}
    if not isinstance(r, dict) or RC.has_nonfinite(r):
        return {"status": "refused", "problems": sorted(set(P + ["receipt_not_object_or_nonfinite"]))}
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
                proto = _git("show", f"{revision}:physiotrust/FREEZE_E28C.md").replace(b"\r\n", b"\n")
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
    rec_sha = hashlib.sha256(receipt_path.read_bytes()).hexdigest()
    prov_ok = None
    if mounted:
        pv = RC.verify_trusted_provenance(receipt_path, r, provenance_path, expected_campaign="E28C",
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
    if RC.exact_bool(ext.get("complete")) is not True:
        P.append("extraction_not_complete")
    planned = RC.exact_int(ext.get("recordings_planned"))
    attempted = RC.exact_int((ext.get("counts") or {}).get("attempted_recordings")) if isinstance(ext.get("counts"), dict) else None
    if planned is None or attempted is None or planned != attempted:
        P.append("extraction_counts_inconsistent")

    e = r.get("E28C") if isinstance(r.get("E28C"), dict) else {}
    a = e.get("analysis") if isinstance(e.get("analysis"), dict) else {}
    if e.get("status") != "computed" or a.get("status") != "computed":
        P.append("e28c_not_computed")
        return {"status": "refused", "problems": sorted(set(P))}
    st0 = r.get("stage0") if isinstance(r.get("stage0"), dict) else {}
    if a.get("stage0") != st0 or RC.exact_bool(st0.get("stage0_passed")) is not True:
        P.append("stage0_mismatch_or_not_passed")
    ep, ev = RC.exact_int(st0.get("eligible_participants")), RC.exact_int(st0.get("eligible_videos"))
    if mounted and (ep is None or ep < 150 or ev is None or ev < 200):
        P.append("stage0_thresholds_not_met")

    gate = _support(a, P)
    insuff = RC.exact_bool(a.get("insufficient_temporal_support"))
    if insuff is None or gate is None or insuff is not (not gate):
        P.append("temporal_support_inconsistent")
    derived: dict[str, Any] = {}
    decision_class = None
    T: dict[str, tuple] = {}
    repro = None
    if insuff:
        s = "insufficient_temporal_support"
        derived = {"status": "decided", "label": s, "label_safety": s, "label_acquire": s}
        decision_class = "structural_insufficient_support"
    elif insuff is False:
        inner_ok = _folds(a, P)
        inn = RC.exact_bool(a.get("insufficient_inner_support"))
        if inner_ok is None or inn is None or inn is not (not inner_ok):
            P.append("inner_support_inconsistent")
        if inn:
            s = "insufficient_inner_support"
            derived = {"status": "decided", "label": s, "label_safety": s, "label_acquire": s}
            decision_class = "structural_insufficient_support"
        elif inn is False:
            fr = a.get("frozen") if isinstance(a.get("frozen"), dict) else {}
            for k, v in (("margin", MARGIN), ("abstain_cost", COST), ("value_ridge", RIDGE), ("threshold", THRESHOLD)):
                if RC.exact_finite_float(fr.get(k)) != v:
                    P.append(f"frozen_{k}_differs")
            for k, v in (("min_inner_diff_rows", MIN_DIFF_ROWS), ("min_inner_participants", MIN_PARTICIPANTS)):
                if RC.exact_int(fr.get(k)) != v:
                    P.append(f"frozen_{k}_differs")
            nb = RC.exact_int(fr.get("n_boot"))
            if nb is None or (mounted and nb != N_BOOT):
                P.append("frozen_n_boot_differs")
            pops = a.get("populations") if isinstance(a.get("populations"), dict) else {}
            if set(pops) != {"full"}:
                P.append("population_set_not_frozen")
            T = _population(pops.get("full") if isinstance(pops.get("full"), dict) else {}, P, mounted, nb)
            if set(CONTRASTS) <= set(T):
                derived = labels(T)
                decision_class = "scientific"
            rp = a.get("e27c_reproduction_decision_loss") if isinstance(a.get("e27c_reproduction_decision_loss"), dict) else {}
            vals = {k: RC.exact_finite_float(rp.get(k), lo=0.0, hi=1.0) for k in ("T", "P")}
            repro = {"values": vals, "matches_e27c_receipt": bool(all(v is not None for v in vals.values()) and all(
                abs(vals[k] - E27C_DECISION_LOSS[k]) <= REPRO_TOL for k in vals)) if mounted else None}
    stored = e.get("decisions") if isinstance(e.get("decisions"), dict) else {}
    for k in ("status", "label", "label_safety", "label_acquire"):
        if derived.get(k) != stored.get(k):
            P.append(f"stored_{k}_differs_from_rederived")
    return {"status": "scored" if not P else "problems", "problems": sorted(set(P)), "scorer": SCORER_REVISION,
            "receipt_sha256": rec_sha, "derived": derived, "decision_class": decision_class,
            "trusted_provenance": prov_ok, "primary": {k: T.get(k) for k in CONTRASTS}, "e27c_reproduction": repro}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("bundle", type=Path)
    ap.add_argument("--revision")
    ap.add_argument("--provenance", type=Path)
    ap.add_argument("--allow-fixture", action="store_true")
    a = ap.parse_args(argv)
    out = score(a.bundle, revision=a.revision, provenance_path=a.provenance, allow_fixture=a.allow_fixture)
    print(json.dumps(out, indent=1))
    return 0 if out["status"] == "scored" else 1


if __name__ == "__main__":
    sys.exit(main())
