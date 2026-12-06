"""Strict fail-closed scorer for Campaign E27C (FREEZE_E27C.md). Independent of the analysis module.

    python -B -m physiotrust.verify.score_e27c BUNDLE_DIR --revision <40-hex> \
        [--provenance TRUSTED_PROVENANCE_E27C.json] [--allow-fixture]

Binding checks:
- the protocol hash is pinned, and the protocol and code manifest are bound to the execution revision;
- trusted external provenance is verified;
- the *complete* bundle is verified: SHA256SUMS.txt must list exactly the mandatory artifacts, every listed file
  must exist and match its hash, and no listed artifact may be missing.

Content checks:
- extraction completion and an exact integer eye-access violation count of 0;
- counts must be integers, and Boolean substitutions are refused;
- population and support arithmetic is re-derived, and the support gate is re-derived from its own numbers;
- every decision-bearing contrast must equal its arm difference in both populations;
- bootstrap valid draws must equal the frozen count, and the frozen practical margin is checked;
- both frozen labels are re-derived.

Outcome classes: a well-formed receipt with an insufficient-support decision is "scored" with
decision_class = "structural_insufficient_support". That is not scientific evidence about temporal information. A
malformed or unbound receipt is "problems" or "refused" (structural rejection).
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

SCORER_REVISION = "score_e27c/1"
PINNED_PROTOCOL_LF_SHA256 = "bfe2b1b2e9eabf6f61523993ec6f583b5d518bfdf5ab918d860dcaabd6930aa4"
FREEZES = ("FREEZE_E20.md", "FREEZE_E22.md", "FREEZE_E23C.md", "FREEZE_E24C.md", "FREEZE_E26C.md", "FREEZE_E27C.md")
REPORT, COVERAGE, SUMS = "physiotrust_e27c_study.json", "PHYSIOTRUST_E27C_COVERAGE.json", "SHA256SUMS.txt"
ARMS = {"T", "S", "O", "P", "P_DONOR"}
PAIRS = {"P_vs_T": ("P", "T"), "S_vs_T": ("S", "T"), "O_vs_T": ("O", "T"), "P_vs_O": ("P", "O"),
         "P_vs_S": ("P", "S"), "O_vs_S": ("O", "S"), "P_vs_P_DONOR": ("P", "P_DONOR")}
MARGIN = 0.01
N_BOOT = 1000
GATE = {"pair_share_min": 0.5, "participant_mean_share_min": 0.5, "participants_with_any_min": 50}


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


def _label(T: dict, base: str, name: str) -> str:
    acc, ll, don = T[f"{base}:acc"], T[f"{base}:ll_reduction"], T["P_vs_P_DONOR:acc"]
    if acc[2] < MARGIN:
        return f"{name}_gain_excluded"
    if acc[0] >= MARGIN and acc[1] > 0 and ll[1] > 0:
        return f"{name}_gain_supported" if don[1] > 0 else f"{name}_gain_not_trial_specific"
    return f"{name}_inconclusive"


def verify_bundle(bundle: Path) -> tuple[list[str], dict[str, str]]:
    """Every mandatory artifact listed exactly once, present, and hash-matching; nothing else listed."""
    P: list[str] = []
    sums = bundle / SUMS
    if not sums.is_file():
        return ["missing_sha256sums"], {}
    listed: dict[str, str] = {}
    for ln in sums.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        if "  " not in ln:
            P.append("malformed_sha256sums_line")
            continue
        h, name = ln.split("  ", 1)
        if name in listed:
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
    return P, listed


def _population(pop: dict, P: list[str], tag: str, mounted: bool, T: dict, n_boot_frozen: int | None) -> dict:
    dz = pop.get("design") if isinstance(pop.get("design"), dict) else {}
    tot, ties, unt = (RC.exact_int(dz.get(k)) for k in ("pairs_total", "rating_ties_excluded", "untied_pairs"))
    if None in (tot, ties, unt) or unt < 1 or tot - ties != unt:
        P.append(f"impossible_pair_counts:{tag}")
    up = RC.exact_int(dz.get("usable_temporal_pairs"))
    if up is None or (unt is not None and up > unt):
        P.append(f"impossible_usable_pairs:{tag}")
    if tag == "u" and up is not None and unt is not None and up != unt:
        P.append("u_population_not_complete_temporal")
    share = RC.exact_finite_float(dz.get("usable_temporal_pair_share"), lo=0.0, hi=1.0)
    if share is None or (up is not None and unt and abs(share - up / unt) > 1e-12):
        P.append(f"usable_share_not_arithmetic:{tag}")
    for k in ("n_participants", "n_videos", "n_themes", "n_sessions", "pairs_with_donor"):
        if RC.exact_int(dz.get(k)) is None:
            P.append(f"count_not_exact_int:{tag}:{k}")
    arms = pop.get("arms") if isinstance(pop.get("arms"), dict) else {}
    acc, ll = {}, {}
    if set(arms) != ARMS:
        P.append(f"arm_set_not_frozen:{tag}")
    for k, v in arms.items():
        x = RC.exact_finite_float((v or {}).get("accuracy"), lo=0.0, hi=1.0) if isinstance(v, dict) else None
        y = RC.exact_finite_float((v or {}).get("log_loss"), lo=0.0, hi=30.0) if isinstance(v, dict) else None
        if x is None or y is None:
            P.append(f"arm_malformed:{tag}:{k}")
        else:
            acc[k], ll[k] = x, y
    con = pop.get("contrasts") if isinstance(pop.get("contrasts"), dict) else {}
    want = {f"{c}:{m}" for c in PAIRS for m in ("acc", "ll_reduction")}
    if set(con) != want:
        P.append(f"contrast_set_not_frozen:{tag}")
    for c, (x, y) in PAIRS.items():
        for m in ("acc", "ll_reduction"):
            node = con.get(f"{c}:{m}")
            t = _ci(node)
            if t is None:
                P.append(f"contrast_malformed:{tag}:{c}:{m}")
                continue
            draws = RC.exact_int((node or {}).get("valid_draws"))
            if draws is None or (n_boot_frozen is not None and draws != n_boot_frozen) or (mounted and draws != N_BOOT):
                P.append(f"contrast_draws_not_frozen:{tag}:{c}:{m}")
            T[f"{c}:{m}"] = t
            if x in acc and y in acc:
                ref = acc[x] - acc[y] if m == "acc" else ll[y] - ll[x]
                if abs(t[0] - ref) > 1e-12:
                    P.append(f"contrast_not_arm_difference:{tag}:{c}:{m}")
    return {"untied": unt, "usable": up}


def score(bundle_dir: str | Path, *, revision: str | None = None, provenance_path=None, allow_fixture: bool = False,
          expected_manifest: dict | None = None, pinned_protocol: str | None = None) -> dict:
    pin = pinned_protocol or PINNED_PROTOCOL_LF_SHA256
    bundle = Path(bundle_dir)
    receipt_path = bundle / REPORT
    P, _ = verify_bundle(bundle)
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
                proto = _git("show", f"{revision}:physiotrust/FREEZE_E27C.md").replace(b"\r\n", b"\n")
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
        pv = RC.verify_trusted_provenance(receipt_path, r, provenance_path, expected_campaign="E27C",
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

    e = r.get("E27C") if isinstance(r.get("E27C"), dict) else {}
    a = e.get("analysis") if isinstance(e.get("analysis"), dict) else {}
    if e.get("status") != "computed" or a.get("status") != "computed":
        P.append("e27c_not_computed")
        return {"status": "refused", "problems": sorted(set(P))}
    st0 = r.get("stage0") if isinstance(r.get("stage0"), dict) else {}
    if a.get("stage0") != st0 or RC.exact_bool(st0.get("stage0_passed")) is not True:
        P.append("stage0_mismatch_or_not_passed")
    ep, ev = RC.exact_int(st0.get("eligible_participants")), RC.exact_int(st0.get("eligible_videos"))
    if mounted and (ep is None or ep < 150 or ev is None or ev < 200):
        P.append("stage0_thresholds_not_met")

    # ---- support arithmetic and gate re-derivation (outcome-blind numbers)
    sup = a.get("support") if isinstance(a.get("support"), dict) else {}
    cand, use = RC.exact_int(sup.get("candidate_pairs")), RC.exact_int(sup.get("usable_temporal_pairs"))
    nwith = RC.exact_int(sup.get("participants_with_any_usable_pair"))
    pshare = RC.exact_finite_float(sup.get("pair_share"), lo=0.0, hi=1.0)
    pmean = RC.exact_finite_float(sup.get("participant_mean_share"), lo=0.0, hi=1.0)
    gate_stored = RC.exact_bool(sup.get("gate_passed"))
    if None in (cand, use, nwith, pshare, pmean, gate_stored):
        P.append("support_malformed")
        gate = None
    else:
        if use > cand or (cand and abs(pshare - use / cand) > 1e-12) or (not cand and pshare != 0.0):
            P.append("support_pair_share_not_arithmetic")
        if sup.get("gate") != GATE:
            P.append("support_gate_thresholds_not_frozen")
        gate = bool(pshare >= GATE["pair_share_min"] and pmean >= GATE["participant_mean_share_min"]
                    and nwith >= GATE["participants_with_any_min"])
        if gate is not gate_stored:
            P.append("support_gate_not_rederived")
    insuff = RC.exact_bool(a.get("insufficient_temporal_support"))
    if insuff is None or gate is None or insuff is not (not gate):
        P.append("temporal_support_inconsistent")

    derived: dict[str, Any] = {}
    T: dict[str, dict] = {"full": {}, "u": {}}
    decision_class = None
    if insuff:
        derived = {"status": "decided", "label": "insufficient_temporal_support",
                   "label_physiology": "insufficient_temporal_support", "label_temporal": "insufficient_temporal_support"}
        decision_class = "structural_insufficient_support"
    elif insuff is False:
        fr = a.get("frozen") if isinstance(a.get("frozen"), dict) else {}
        if RC.exact_finite_float(fr.get("margin")) != MARGIN:
            P.append("frozen_margin_differs")
        nb = RC.exact_int(fr.get("n_boot"))
        if nb is None or (mounted and nb != N_BOOT):
            P.append("frozen_n_boot_differs")
        pops = a.get("populations") if isinstance(a.get("populations"), dict) else {}
        if set(pops) != {"full", "u"}:
            P.append("population_set_not_frozen")
        cnt = {}
        for tag in ("full", "u"):
            cnt[tag] = _population(pops.get(tag) if isinstance(pops.get(tag), dict) else {}, P, tag, mounted, T[tag], nb)
        if cnt.get("full", {}).get("usable") is not None and cnt.get("u", {}).get("untied") is not None \
                and cnt["full"]["usable"] != cnt["u"]["untied"]:
            P.append("u_population_not_usable_subset_of_full")
        need = {f"{c}:{m}" for c in PAIRS for m in ("acc", "ll_reduction")}
        if need <= set(T["full"]) and need <= set(T["u"]):
            q1 = _label(T["full"], "P_vs_T", "same_horizon_physiology")
            q2 = _label(T["u"], "P_vs_O", "temporal_order")
            derived = {"status": "decided", "label": q2, "label_physiology": q1, "label_temporal": q2}
            decision_class = "scientific"
    stored = e.get("decisions") if isinstance(e.get("decisions"), dict) else {}
    for k in ("status", "label", "label_physiology", "label_temporal"):
        if derived.get(k) != stored.get(k):
            P.append(f"stored_{k}_differs_from_rederived")
    prim = {k: T["full"].get(k) for k in ("P_vs_T:acc", "P_vs_T:ll_reduction", "S_vs_T:acc", "P_vs_P_DONOR:acc")}
    prim |= {f"u:{k}": T["u"].get(k) for k in ("P_vs_O:acc", "P_vs_O:ll_reduction", "P_vs_S:acc", "O_vs_S:acc",
                                                "P_vs_P_DONOR:acc")}
    return {"status": "scored" if not P else "problems", "problems": sorted(set(P)), "scorer": SCORER_REVISION,
            "receipt_sha256": rec_sha, "derived": derived, "decision_class": decision_class,
            "trusted_provenance": prov_ok, "primary": prim}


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
