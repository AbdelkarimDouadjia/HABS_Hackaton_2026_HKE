"""Strict fail-closed scorer for Campaign E30C (FREEZE_E30C.md). Independent of the analysis module.

    python -B -m physiotrust.verify.score_e30c BUNDLE_DIR --revision <40-hex> \
        [--provenance TRUSTED_PROVENANCE_E30C.json] [--allow-fixture]

Binding checks (as score_e28c): pinned protocol, protocol and code manifest bound to the execution revision,
trusted external provenance, mounted exclusion proof, complete bundle with exact SHA256SUMS.
Content checks: exact-zero eye-access violations and complete extraction; frozen constants; frozen arm,
perturbation-pool and contrast sets; every contrast mean equals the difference of its two arm MAEs; bootstrap
draws; PERSONAL / apply_eb parity on CLEAN; the strongest robust comparator is the argmin of its pool; flag rates
in [0, 1]; all labels and falsification outcomes re-derived from the stored numbers.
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

SCORER_REVISION = "score_e30c/1"
PINNED_PROTOCOL_LF_SHA256 = "dc70caa5c52b64ff522b932d12a839f056687139114f7957ae4c3493f6b27d7f"
FREEZES = ("FREEZE_E19.md", "FREEZE_E30C.md")
REPORT, COVERAGE, SUMS = "physiotrust_e30c_study.json", "PHYSIOTRUST_E30C_COVERAGE.json", "SHA256SUMS.txt"
ARMS = {"POP", "PERSONAL", "FIXED_SHRINK", "MEDIAN", "TRIM1", "GATE_TRIM", "GATE_SHRINK"}
POOLS = {"CLEAN", "SPIKE", "SHIFT", "SCALE3"}
PERTURBATIONS = {"CLEAN", "SPIKE_POS", "SPIKE_NEG", "SHIFT_POS", "SHIFT_NEG", "SCALE3"}
ROBUST = ("FIXED_SHRINK", "MEDIAN", "TRIM1")
CONTRASTS = {"SPIKE_PERSONAL_minus_GATE_TRIM", "CLEAN_PERSONAL_minus_GATE_TRIM", "SPIKE_BESTROBUST_minus_GATE_TRIM",
             "CLEAN_BESTROBUST_minus_GATE_TRIM", "SPIKE_PERSONAL_minus_GATE_SHRINK",
             "CLEAN_PERSONAL_minus_GATE_SHRINK", "SHIFT_PERSONAL_minus_GATE_TRIM", "SCALE3_PERSONAL_minus_GATE_TRIM",
             "CLEAN_POP_minus_PERSONAL", "CLEAN_POP_minus_GATE_TRIM", "SPIKE_TRIM1_minus_GATE_TRIM",
             "CLEAN_TRIM1_minus_GATE_TRIM"}
FROZEN = {"K": 5, "day": 2, "budget": 1, "flag_quantile": 0.95, "spike": 4.0, "shift": 1.0, "scale": 3.0,
          "margin": 0.005, "n_boot": 1000, "seed_boot": 20261230, "min_sessions": 30, "outer_folds": 4}
MARGIN, PARITY_TOL = 0.005, 1e-9
E19_QUERY_KEY_SHA256 = "85c7cded8625d710b8cdfc0cfed871d09daba569174ecb26683d86fa11be433c"   # E19 mount receipt
E19_SESSIONS, E19_QUERIES = 109, 4195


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


def _ci(node: Any) -> tuple[float, float, float] | None:
    if not isinstance(node, dict):
        return None
    m, ci = RC.exact_finite_float(node.get("mean"), lo=-100.0, hi=100.0), node.get("ci95")
    if m is None or not (isinstance(ci, list) and len(ci) == 2):
        return None
    lo, hi = (RC.exact_finite_float(x, lo=-100.0, hi=100.0) for x in ci)
    if lo is None or hi is None or lo > hi:
        return None
    return m, lo, hi


def derive_labels(T: dict[str, tuple], flag: dict, flag_pooled: dict, sens: dict) -> dict[str, Any]:
    sm, slo, shi = T["SPIKE_PERSONAL_minus_GATE_TRIM"]
    clean_ok = T["CLEAN_PERSONAL_minus_GATE_TRIM"][1] > -MARGIN
    if sm >= MARGIN and slo > 0:
        prim = "gate_reduces_spike_harm" if clean_ok else "gate_spike_gain_without_clean_safeguard"
    elif shi < MARGIN:
        prim = "gate_spike_gain_excluded"
    else:
        prim = "gate_spike_inconclusive"

    def rob(t):
        return ("gate_beats_strongest_robust" if t[1] > 0 else
                "gate_noninferior_to_strongest_robust" if t[1] > -MARGIN else "gate_noninferiority_to_robust_not_shown")

    f_fl, f_nf = sens.get("mean_personal_minus_pop_flagged"), sens.get("mean_personal_minus_pop_unflagged")
    fals = {"F1_spike_flag_rate_ge_0.5": bool(flag_pooled["SPIKE"] >= 0.5),
            "F2_clean_flag_rate_le_0.10": bool(flag["CLEAN"] <= 0.10),
            "F3_shift_not_detected": bool(flag_pooled["SHIFT"] <= flag["CLEAN"] + 0.02),
            "F4_shift_gate_no_effect": bool(abs(T["SHIFT_PERSONAL_minus_GATE_TRIM"][0]) <= MARGIN),
            "F5_flagged_sessions_personal_worse": None if f_fl is None or f_nf is None else bool(f_fl > f_nf)}
    return {"status": "decided", "label": prim,
            "label_clean": "gate_clean_noninferior" if clean_ok else "gate_clean_noninferiority_not_shown",
            "label_robust": rob(T["SPIKE_BESTROBUST_minus_GATE_TRIM"]),
            "label_robust_clean": rob(T["CLEAN_BESTROBUST_minus_GATE_TRIM"]), "falsification": fals}


def _content(a: dict, P: list[str], mounted: bool) -> tuple[dict, dict]:
    if a.get("frozen") != FROZEN:
        P.append("frozen_constants_differ")
    n = RC.exact_int(a.get("sessions"))
    if n is None or n < FROZEN["min_sessions"]:
        P.append("sessions_below_minimum_or_malformed")
    mae = a.get("mae_equal_modality") if isinstance(a.get("mae_equal_modality"), dict) else {}
    if set(mae) != POOLS or any(not isinstance(mae[p], dict) or set(mae[p]) != ARMS for p in mae):
        P.append("mae_arm_or_pool_set_not_frozen")
        return {}, {}
    M = {(p, k): RC.exact_finite_float(v, lo=0.0, hi=100.0) for p in mae for k, v in mae[p].items()}
    if any(v is None for v in M.values()):
        P.append("mae_malformed")
        return {}, {}
    best = a.get("strongest_robust_comparator") or {}
    for p in POOLS:
        if best.get(p) != min(ROBUST, key=lambda k: M[(p, k)]):
            P.append(f"strongest_robust_not_argmin:{p}")
    con = a.get("contrasts") if isinstance(a.get("contrasts"), dict) else {}
    if set(con) != CONTRASTS:
        P.append("contrast_set_not_frozen")
    T: dict[str, tuple] = {}
    for c in CONTRASTS:
        node = con.get(c)
        t = _ci(node)
        if t is None:
            P.append(f"contrast_malformed:{c}")
            continue
        w, b = (node.get("worse_minus_better") or [None, None])
        pool = node.get("pool")
        exp_pool, rest = c.split("_", 1)
        exp_w = best.get(pool) if rest.startswith("BESTROBUST") else rest.split("_minus_")[0]
        if pool != exp_pool or w != exp_w or b != rest.split("_minus_")[1]:
            P.append(f"contrast_definition_differs:{c}")
        elif abs(t[0] - (M[(pool, w)] - M[(pool, b)])) > 1e-9:
            P.append(f"contrast_not_mae_difference:{c}")
        if RC.exact_int(node.get("valid_draws")) != FROZEN["n_boot"]:
            P.append(f"contrast_draws_not_frozen:{c}")
        T[c] = t
    meta = a.get("meta") if isinstance(a.get("meta"), dict) else {}
    par = RC.exact_finite_float(meta.get("personal_parity_max_abs"), lo=0.0, hi=1e6)
    if par is None or par > PARITY_TOL:
        P.append("personal_not_equal_to_apply_eb_on_clean")
    flag = a.get("flag_rate") if isinstance(a.get("flag_rate"), dict) else {}
    fp = a.get("flag_rate_pooled") if isinstance(a.get("flag_rate_pooled"), dict) else {}
    if set(flag) != PERTURBATIONS or set(fp) != POOLS or any(
            RC.exact_finite_float(v, lo=0.0, hi=1.0) is None for v in [*flag.values(), *fp.values()]):
        P.append("flag_rates_malformed")
        return T, {}
    for pool, members in {"CLEAN": ("CLEAN",), "SPIKE": ("SPIKE_POS", "SPIKE_NEG"),
                          "SHIFT": ("SHIFT_POS", "SHIFT_NEG"), "SCALE3": ("SCALE3",)}.items():
        if abs(fp[pool] - sum(flag[m] for m in members) / len(members)) > 1e-12:
            P.append(f"flag_pool_not_arithmetic:{pool}")
    sens = a.get("sensitivity_clean") if isinstance(a.get("sensitivity_clean"), dict) else {}
    if set(CONTRASTS) <= set(T):
        return T, derive_labels(T, flag, fp, sens)
    return T, {}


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
                proto = _git("show", f"{revision}:physiotrust/FREEZE_E30C.md").replace(b"\r\n", b"\n")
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
        pv = RC.verify_trusted_provenance(receipt_path, r, provenance_path, expected_campaign="E30C",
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
    counts = ext.get("counts") if isinstance(ext.get("counts"), dict) else {}
    if planned is None or RC.exact_int(counts.get("attempted_recordings")) != planned:
        P.append("extraction_counts_inconsistent")

    e = r.get("E30C") if isinstance(r.get("E30C"), dict) else {}
    a = e.get("analysis") if isinstance(e.get("analysis"), dict) else {}
    if e.get("status") != "computed" or a.get("status") != "computed":
        P.append("e30c_not_computed")
        return {"status": "refused", "problems": sorted(set(P))}
    T: dict[str, tuple] = {}
    if RC.exact_bool(a.get("insufficient_sessions")) is True:
        s = "insufficient_sessions"
        derived = {"status": "decided", "label": s, "label_clean": s, "label_robust": s, "label_robust_clean": s,
                   "falsification": {}}
        decision_class = "structural_insufficient_support"
        if (RC.exact_int(a.get("sessions")) or 0) >= FROZEN["min_sessions"]:
            P.append("insufficient_sessions_not_rederived")
    else:
        T, derived = _content(a, P, mounted)
        decision_class = "scientific" if derived else None
    stored = e.get("decisions") if isinstance(e.get("decisions"), dict) else {}
    for k in ("status", "label", "label_clean", "label_robust", "label_robust_clean", "falsification"):
        if derived.get(k) != stored.get(k):
            P.append(f"stored_{k}_differs_from_rederived")
    return {"status": "scored" if not P else "problems", "problems": sorted(set(P)), "scorer": SCORER_REVISION,
            "receipt_sha256": rec_sha, "derived": derived, "decision_class": decision_class,
            "trusted_provenance": prov_ok, "contrasts": {k: T.get(k) for k in sorted(CONTRASTS)},
            "e19_key_parity": _e19_parity(a) if mounted else None}


def _e19_parity(a: dict) -> dict:
    """Reported, not blocking: does E30C evaluate exactly the E19 sessions and query keys?"""
    meta = a.get("meta") if isinstance(a.get("meta"), dict) else {}
    return {"query_key_sha256_matches": meta.get("query_key_sha256") == E19_QUERY_KEY_SHA256,
            "sessions_match": RC.exact_int(a.get("sessions")) == E19_SESSIONS,
            "queries_match": RC.exact_int(a.get("queries")) == E19_QUERIES}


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
