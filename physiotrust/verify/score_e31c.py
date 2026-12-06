"""Strict fail-closed scorer for Campaign E31C (FREEZE_E31C.md). Independent of the analysis module.

    python -B -m physiotrust.verify.score_e31c BUNDLE_DIR --revision <40-hex> \
        [--provenance TRUSTED_PROVENANCE_E31C.json] [--allow-fixture]

Binding checks (identical to score_e30c): pinned protocol, protocol and code manifest bound to the execution revision,
trusted external provenance, mounted exclusion proof, complete bundle with exact SHA256SUMS, exact-zero eye-access
violations, complete extraction. Content checks: frozen constants (exact, also on the insufficient path); exact arm
and condition sets; finite MAEs; regrets, max regrets, worst conditions and worst MAEs recomputed from the stored
MAEs; every contrast mean equals the stored difference it names; interval ordering (lower <= mean <= upper for the
smooth clean-cost contrasts; lower <= upper and lower <= one-sided upper <= upper for every contrast; a percentile
interval of a difference of maxima need not contain the point estimate); fold weights non-negative, summing to 1,
SHRINK_T without TRIM1 weight; numeric (never Boolean) finite PERSONAL / apply_eb parity <= 1e-9; slot accounting
consistent; all labels and predictions re-derived from the stored numbers.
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

SCORER_REVISION = "score_e31c/4"  # /2: acceptance C1, C2; /3: LEVIATHAN logical bounds and population contract;
# /4: independent re-acceptance V3-01..V3-09 (insufficient-path contract, type-strict comparisons, crash-to-refusal,
# re-derived extraction completeness, optimiser grid, construction bounds and exact key sets, E19 parity disclosed
# rather than blocking as FREEZE_E30C/E31C state, no protocol-pin override when mounted).
# Every revision was made before any E31C run; no outcome exists. The scorer is not covered by the receipt's code
# manifest, so score() also reports the LF SHA-256 of this file (scorer_file_lf_sha256).
PINNED_PROTOCOL_LF_SHA256 = "fdf8e123c2794fc74447b9a402be84436b7ae0523c75a16d7b9b3025cca5c223"
FREEZES = ("FREEZE_E19.md", "FREEZE_E31C.md")
REPORT, COVERAGE, SUMS = "physiotrust_e31c_study.json", "PHYSIOTRUST_E31C_COVERAGE.json", "SHA256SUMS.txt"
A0 = ("POP", "PERSONAL", "FIXED_SHRINK", "TRIM1")
ARMS = A0 + ("SHRINK_T", "MIX_T", "CLEAN_FIT", "SELECTED")
POOLS = ("CLEAN", "SLOT_SPIKE", "SHIFT", "SCALE3", "COORD_SPIKE")
FAMILY = ("CLEAN", "SLOT_SPIKE", "SHIFT", "SCALE3")
BASE = ("POP", "PERSONAL", "TRIM1")
MAXREGRET = {"MAXREGRET_SHRINK_T_minus_MIX_T": ("SHRINK_T", "MIX_T"),
             "MAXREGRET_PERSONAL_minus_SHRINK_T": ("PERSONAL", "SHRINK_T"),
             "MAXREGRET_CLEAN_FIT_minus_MIX_T": ("CLEAN_FIT", "MIX_T")}
CLEANC = {"CLEAN_MIX_T_minus_PERSONAL": ("MIX_T", "PERSONAL"), "CLEAN_SHRINK_T_minus_PERSONAL": ("SHRINK_T", "PERSONAL"),
          "CLEAN_FIXED_SHRINK_minus_PERSONAL": ("FIXED_SHRINK", "PERSONAL")}
CONTRASTS = set(MAXREGRET) | set(CLEANC)
FROZEN = {"K": 5, "day": 2, "spike": 4.0, "shift": 1.0, "scale": 3.0, "eps_train": 0.0025, "margin": 0.005,
          "practical_rel": 0.2, "tie": 1e-06, "n_boot": 2000, "seed_boot": 20261231, "family": list(FAMILY),
          "a0": list(A0), "min_sessions": 30}
MARGIN, PRACTICAL_REL, PARITY_TOL, TOL = 0.005, 0.2, 1e-9, 1e-9
LABEL_KEYS = ("status", "label", "label_clean", "label_shrink", "label_fixed_clean", "label_negative_control",
              "predictions")
E19_QUERY_KEY_SHA256 = "85c7cded8625d710b8cdfc0cfed871d09daba569174ecb26683d86fa11be433c"   # E19 mount receipt
E19_SESSIONS, E19_QUERIES = 109, 4195
J_COORDS = 10                                     # physiological target coordinates (engine.TARGETS)
FOLD_KEYS = {str(f) for f in range(4)}            # study.OUTER_FOLDS = 4, sm.folds ids 0..3
_HEX64 = set("0123456789abcdef")
EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()
MODALITIES = {"EEG", "ECG", "EDA", "Respiration"}
GRID = 1000                                       # e31c_ambiguity.solve_weights: 0.01 grid refined to 0.001
MAX_QUERIES_PER_SESSION = 500                     # sanity bound (E19: 4195 / 109 = 38.5)
ANALYSIS_KEYS_FULL = {"status", "insufficient_sessions", "sessions", "queries", "mae_equal_modality", "regret",
                      "max_regret", "participant_oracle_regret", "worst_condition", "worst_mae", "degradation",
                      "mae_modality", "worst_modality", "contrasts", "slot_accounting", "frozen", "meta"}
ANALYSIS_KEYS_INSUFFICIENT = {"status", "insufficient_sessions", "sessions", "frozen", "meta"}
ANALYSIS_OPTIONAL = {"analysis_wall_seconds"}     # added by campaign_e31c around evaluate()
META_KEYS = {"folds", "personal_parity_max_abs", "query_key_sha256"}
FOLD_FIELDS = {"weights", "selected_arm", "training_sessions", "held_sessions", "training_max_regret",
               "training_clean_cap"}
SLOT_KEYS = {"sessions", "nominal_clips", "valid_clips", "physically_perturbed_slots", "affected_coordinate_sessions",
             "unavailable_on_slot_but_observed_elsewhere", "coordinate_sessions_with_support", "slot_row_counts"}


def strict_eq(x: Any, y: Any) -> bool:
    """Equality that also requires identical JSON types (True != 1, 5.0 != 5); -0.0 == 0.0 is allowed."""
    if isinstance(y, bool) or isinstance(x, bool):
        return type(x) is type(y) and x == y
    if isinstance(y, dict):
        return isinstance(x, dict) and set(x) == set(y) and all(strict_eq(x[k], y[k]) for k in y)
    if isinstance(y, list):
        return isinstance(x, list) and len(x) == len(y) and all(strict_eq(a, b) for a, b in zip(x, y))
    if isinstance(y, (int, float, str)) or y is None:
        return type(x) is type(y) and x == y
    return False


def _keys_ok(d: Any, required: set, optional: set = frozenset()) -> bool:
    return isinstance(d, dict) and required <= set(d) <= required | optional


def scorer_file_lf_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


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
    try:
        text = sums.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return ["sha256sums_not_utf8"]
    for ln in text.splitlines():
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
    if set(node) != {"mean", "ci95", "upper95_one_sided"}:
        return None                                 # V3-07: no extra fields (e.g. a p-value) inside a contrast
    m, ci = _num(node.get("mean")), node.get("ci95")
    if m is None or not (isinstance(ci, list) and len(ci) == 2):
        return None
    lo, hi = (_num(x) for x in ci)
    if lo is None or hi is None or lo > hi:
        return None
    return m, lo, hi


def _num(x: Any) -> float | None:
    try:
        return RC.exact_finite_float(x, lo=-100.0, hi=100.0)
    except OverflowError:                           # V3-04: a 400-digit integer is refused, not a crash
        return None


def _ci3(node: Any) -> tuple[float, float, float, float] | None:
    """(mean, lo, hi, upper95_one_sided) with lo <= up <= hi, or None."""
    base = _ci(node)
    if base is None:
        return None
    up = _num(node.get("upper95_one_sided"))
    if up is None or not base[1] <= up <= base[2]:
        return None
    return (*base, up)


def derive_labels(T: dict[str, tuple], mr: dict[str, float], worst: dict[str, str], folds: dict) -> dict[str, Any]:
    d, lo, hi, _ = T["MAXREGRET_SHRINK_T_minus_MIX_T"]
    clean_ok = T["CLEAN_MIX_T_minus_PERSONAL"][3] <= MARGIN
    trim_used = sum(1 for f in folds.values() if f["weights"]["MIX_T"]["TRIM1"] > 1e-9)
    if trim_used == 0:
        prim = "trim_component_not_selected"
    elif lo > 0 and clean_ok and d >= PRACTICAL_REL * mr["SHRINK_T"]:
        prim = "mixture_reduces_max_regret"
    elif lo > 0 and clean_ok:
        prim = "mixture_gain_below_practical_margin"
    elif lo > 0:
        prim = "mixture_gain_without_clean_safeguard"
    elif hi < 0:
        prim = "tuned_shrinkage_better"
    else:
        prim = "max_regret_difference_inconclusive"

    def ni(k):
        return "noninferior" if T[k][3] <= MARGIN else "noninferiority_not_shown"
    s_vals = [f["weights"]["SHRINK_T"]["PERSONAL"] for f in folds.values()]
    preds = {"P1_shrink_factor_between_0.3_and_0.9_all_folds": bool(all(0.3 < s < 0.9 for s in s_vals)),
             "P2_shrink_reduces_max_regret_vs_personal": bool(T["MAXREGRET_PERSONAL_minus_SHRINK_T"][1] > 0),
             "P3_shrink_worst_condition_coherent": worst["SHRINK_T"] in ("SHIFT", "SCALE3"),
             "P4_negative_control_not_better": bool(T["MAXREGRET_CLEAN_FIT_minus_MIX_T"][0] >= 0),
             "P5_trim_weight_positive_in_half_of_folds": bool(trim_used * 2 >= len(folds))}
    return {"status": "decided", "label": prim, "label_clean": f"mix_clean_{ni('CLEAN_MIX_T_minus_PERSONAL')}",
            "label_shrink": ("tuned_shrinkage_reduces_max_regret_vs_personal"
                             if T["MAXREGRET_PERSONAL_minus_SHRINK_T"][1] > 0 else "tuned_shrinkage_gain_not_shown"),
            "label_fixed_clean": f"fixed_shrink_clean_{ni('CLEAN_FIXED_SHRINK_minus_PERSONAL')}",
            "label_negative_control": ("clean_fit_worse" if T["MAXREGRET_CLEAN_FIT_minus_MIX_T"][1] > 0
                                       else "clean_fit_not_shown_worse"),
            "predictions": preds}


def _on_grid(v: float) -> bool:
    return abs(v * GRID - round(v * GRID)) <= 1e-6


def _content(a: dict, P: list[str]) -> tuple[dict, dict]:
    n0 = len(P)
    if not _keys_ok(a, ANALYSIS_KEYS_FULL, ANALYSIS_OPTIONAL):
        P.append("analysis_keys_not_exact")         # V3-07: no extra analysis keys carrying claims
    mae = a.get("mae_equal_modality")
    if not (isinstance(mae, dict) and set(mae) == set(POOLS)
            and all(isinstance(mae[e], dict) and set(mae[e]) == set(ARMS) for e in POOLS)):
        P.append("mae_structure_not_frozen")
        return {}, {}
    M = {e: {x: _num(mae[e][x]) for x in ARMS} for e in POOLS}
    if any(v is None or v < 0 for e in POOLS for v in M[e].values()):
        P.append("mae_not_finite_nonnegative")
        return {}, {}
    ref = {e: min(M[e][x] for x in A0) for e in FAMILY}
    mr = {x: max(M[e][x] - ref[e] for e in FAMILY) for x in ARMS}
    worst = {x: max(FAMILY, key=lambda e: M[e][x] - ref[e]) for x in ARMS}
    smr, sreg = a.get("max_regret"), a.get("regret")
    if not isinstance(smr, dict) or set(smr) != set(ARMS) or any(_num(smr[x]) is None or abs(smr[x] - mr[x]) > TOL
                                                                  for x in ARMS):
        P.append("max_regret_not_rederived")
    if not isinstance(sreg, dict) or set(sreg) != set(ARMS) or any(
            not isinstance(sreg[x], dict) or set(sreg[x]) != set(FAMILY) or _num(sreg[x][e]) is None
            or abs(sreg[x][e] - (M[e][x] - ref[e])) > TOL for x in ARMS for e in FAMILY):
        P.append("regret_not_rederived")
    if a.get("worst_condition") != worst:
        P.append("worst_condition_not_rederived")
    wm = a.get("worst_mae")
    if not isinstance(wm, dict) or set(wm) != set(ARMS) or any(
            _num(wm[x]) is None or abs(wm[x] - max(M[e][x] for e in FAMILY)) > TOL for x in ARMS):
        P.append("worst_mae_not_rederived")
    C = a.get("contrasts")
    if not isinstance(C, dict) or set(C) != CONTRASTS:
        P.append("contrast_set_not_frozen")
        return {}, {}
    T: dict[str, tuple] = {}
    for k in CONTRASTS:
        t = _ci3(C[k])
        if t is None:
            P.append(f"contrast_malformed:{k}")
            continue
        T[k] = t
        if k in MAXREGRET:
            x, y = MAXREGRET[k]
            if abs(t[0] - (mr[x] - mr[y])) > TOL:
                P.append(f"contrast_not_max_regret_difference:{k}")
        else:
            x, y = CLEANC[k]
            if abs(t[0] - (M["CLEAN"][x] - M["CLEAN"][y])) > TOL:
                P.append(f"contrast_not_mae_difference:{k}")
            if not t[1] <= t[0] <= t[2]:
                P.append(f"interval_excludes_mean:{k}")
    meta = a.get("meta") if isinstance(a.get("meta"), dict) else {}
    if set(meta) != META_KEYS:
        P.append("meta_keys_not_exact")
    par = meta.get("personal_parity_max_abs")
    if isinstance(par, bool) or RC.exact_finite_float(par, lo=0.0, hi=1.0) is None or par > PARITY_TOL:
        P.append("personal_parity_invalid")
    folds = meta.get("folds")
    if not isinstance(folds, dict) or set(folds) != FOLD_KEYS:
        P.append("folds_not_four")                 # /3: exactly the declared fold identities "0".."3"
        folds = {}
    for f in folds.values():
        if not isinstance(f, dict) or set(f) != FOLD_FIELDS:
            P.append("fold_fields_not_exact")
            folds = {}
            break
        W = f.get("weights") if isinstance(f, dict) else None
        if not isinstance(W, dict) or set(W) != {"SHRINK_T", "MIX_T", "CLEAN_FIT"}:
            P.append("fold_weights_malformed")
            folds = {}
            break
        for name, w in W.items():
            vals = [_num(w.get(b)) if isinstance(w, dict) else None for b in BASE]
            if not isinstance(w, dict) or set(w) != set(BASE) or any(v is None or v < 0 for v in vals) \
                    or abs(sum(vals) - 1) > 1e-9:
                P.append(f"fold_weights_not_simplex:{name}")
            elif not all(_on_grid(v) for v in vals):
                P.append(f"fold_weights_off_grid:{name}")   # V3-06: the optimiser only returns 0.001-grid points
        if isinstance(W.get("SHRINK_T"), dict) and (_num(W["SHRINK_T"].get("TRIM1")) or 0) != 0:
            P.append("shrink_t_uses_trim")
        if f.get("selected_arm") not in A0:
            P.append("selected_arm_not_in_a0")
        ts_ = RC.exact_int(f.get("training_sessions"))
        n_tot = RC.exact_int(a.get("sessions"))
        if ts_ is None or ts_ < 1 or (n_tot is not None and ts_ > n_tot):
            # /4: at least one cross-fitted session (fewer cannot be fitted) and never more than the whole population
            P.append("fold_training_sessions_invalid")
        tmr = f.get("training_max_regret")
        cap_ = _num(f.get("training_clean_cap"))
        if cap_ is None or cap_ < FROZEN["eps_train"] - TOL or not isinstance(tmr, dict) \
                or set(tmr) != {"SHRINK_T", "MIX_T", "CLEAN_FIT"} or any(_num(v) is None for v in tmr.values()):
            P.append("fold_training_numbers_invalid")
        elif tmr["MIX_T"] > tmr["SHRINK_T"] + 1e-5:
            # /3: MIX_T's candidate set contains SHRINK_T's solution, so its training objective cannot be worse
            # (tolerance covers the 1e-6 clean tie-break term)
            P.append("training_nesting_violated")
    n = RC.exact_int(a.get("sessions"))
    if n is None or n < FROZEN["min_sessions"]:
        P.append("sessions_below_minimum_or_not_int")  # acceptance C1: the full path requires >= 30 sessions
    held = [RC.exact_int(f.get("held_sessions")) if isinstance(f, dict) else None for f in folds.values()]
    if folds and (None in held or sum(held) != n or min(held) < 1):
        P.append("fold_held_sessions_do_not_sum")   # /3: each held session in exactly one fold; no empty fold
    q = RC.exact_int(a.get("queries"))
    if q is None or n is None or q < n or q > MAX_QUERIES_PER_SESSION * n:
        P.append("queries_invalid")                 # /3: >= 1 query per session; /4: sanity upper bound
    qk = meta.get("query_key_sha256")
    if not (isinstance(qk, str) and len(qk) == 64 and set(qk) <= _HEX64):
        P.append("query_key_digest_malformed")
    deg = a.get("degradation")
    if not isinstance(deg, dict) or set(deg) != set(POOLS) - {"CLEAN"} or any(
            not isinstance(deg[e], dict) or set(deg[e]) != set(ARMS) or _num(deg[e][x]) is None
            or abs(deg[e][x] - (M[e][x] - M["CLEAN"][x])) > TOL for e in deg for x in ARMS):
        P.append("degradation_not_rederived")       # /3: degradation = MAE(e) - MAE(CLEAN)
    mm, wmod = a.get("mae_modality"), a.get("worst_modality")
    try:
        ok_mod = set(mm) == set(POOLS) and all(
            set(mm[e]) == set(ARMS) and all(set(mm[e][x]) == MODALITIES for x in ARMS)
            and all(_num(v) is not None and v >= 0 for x in ARMS for v in mm[e][x].values())
            for e in POOLS)
        ok_mod = ok_mod and set(wmod) == set(POOLS) and all(set(wmod[e]) == set(ARMS) for e in POOLS) \
            and all(wmod[e][x] == max(mm[e][x], key=lambda m_, e=e, x=x: mm[e][x][m_])
                    for e in POOLS for x in ARMS)
    except (TypeError, KeyError, AttributeError, ValueError):
        ok_mod = False
    if not ok_mod:
        P.append("worst_modality_not_rederived")    # /3: worst modality = argmax of the stored modality MAEs
    orc = a.get("participant_oracle_regret")
    if not isinstance(orc, dict) or set(orc) != set(ARMS) or any(
            _num(orc[x]) is None or orc[x] < mr[x] - TOL for x in ARMS):
        # /3: mean_s max_e (S_ae - min_b S_be) >= max_e mean_s(...) >= max_e (R_e(a) - min_b R_e(b)) = MaxRegret(a)
        P.append("oracle_regret_below_max_regret")
    elif any(orc[x] > sum(M[e][x] for e in FAMILY) + TOL for x in ARMS):
        # /4: S_be >= 0, so S_ae - min_b S_be <= S_ae and max_e S_ae <= sum_e S_ae; averaging gives the bound
        P.append("oracle_regret_above_bound")
    s = a.get("slot_accounting")
    keys = ("sessions", "nominal_clips", "valid_clips", "physically_perturbed_slots", "affected_coordinate_sessions",
            "unavailable_on_slot_but_observed_elsewhere", "coordinate_sessions_with_support")
    rows = s.get("slot_row_counts") if isinstance(s, dict) else None
    row_keys = {str(k) for k in range(-1, FROZEN["K"])}
    if not isinstance(s, dict) or set(s) != SLOT_KEYS \
            or any(RC.exact_int(s.get(k)) is None or s[k] < 0 for k in keys) \
            or not isinstance(rows, dict) or set(rows) != row_keys \
            or any(RC.exact_int(rows[k]) is None or rows[k] < 0 for k in row_keys):
        P.append("slot_accounting_malformed")
    else:  # acceptance C2: every identity that holds by construction in slot_accounting is enforced
        pert, nn, K_ = s["physically_perturbed_slots"], (n or 0), FROZEN["K"]
        aff, una, sup = (s["affected_coordinate_sessions"], s["unavailable_on_slot_but_observed_elsewhere"],
                         s["coordinate_sessions_with_support"])
        if s["sessions"] != n or s["nominal_clips"] != K_ * nn or s["valid_clips"] > s["nominal_clips"] \
                or pert > nn or pert > s["valid_clips"] or s["valid_clips"] > K_ * pert \
                or not pert <= aff <= J_COORDS * pert or una > (J_COORDS - 1) * pert \
                or not pert <= sup <= J_COORDS * pert \
                or s["affected_coordinate_sessions"] + s["unavailable_on_slot_but_observed_elsewhere"] \
                != s["coordinate_sessions_with_support"] \
                or sum(rows.values()) != nn or rows["-1"] != nn - pert \
                or s["valid_clips"] > sum(rows[str(k)] * (K_ - k) for k in range(K_)):
            # /4: the slot row is the earliest valid clip, so a session with slot row k has at most K - k valid clips
            P.append("slot_accounting_inconsistent")
    if len(P) > n0 or len(T) != len(CONTRASTS) or not folds:
        return T, {}
    return T, derive_labels(T, mr, worst, folds)


def score(bundle_dir: str | Path, *, revision: str | None = None, provenance_path=None, allow_fixture: bool = False,
          expected_manifest: dict | None = None, pinned_protocol: str | None = None) -> dict:
    """Fail closed: any unexpected exception while reading attacker-controlled bytes is a refusal (V3-04)."""
    try:
        return _score(bundle_dir, revision=revision, provenance_path=provenance_path, allow_fixture=allow_fixture,
                      expected_manifest=expected_manifest, pinned_protocol=pinned_protocol)
    except (OverflowError, UnicodeDecodeError, RecursionError, ValueError, TypeError, KeyError, AttributeError) as err:
        return {"status": "refused", "problems": [f"scorer_exception:{type(err).__name__}"],
                "scorer": SCORER_REVISION, "scorer_file_lf_sha256": scorer_file_lf_sha256()}


def _score(bundle_dir, *, revision, provenance_path, allow_fixture, expected_manifest, pinned_protocol) -> dict:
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
    if mounted and pinned_protocol is not None and pinned_protocol != PINNED_PROTOCOL_LF_SHA256:
        P.append("protocol_pin_override_refused_when_mounted")   # V3-09
        pin = PINNED_PROTOCOL_LF_SHA256
    if r.get("job_status") != "completed":
        P.append("job_not_completed")
    man = expected_manifest
    if mounted:
        man = None
        if not isinstance(revision, str) or not _SHA40.fullmatch(revision):
            P.append("missing_or_invalid_execution_revision")
        else:
            try:
                proto = _git("show", f"{revision}:physiotrust/FREEZE_E31C.md").replace(b"\r\n", b"\n")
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
        pv = RC.verify_trusted_provenance(receipt_path, r, provenance_path, expected_campaign="E31C",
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
    if planned is None or planned < 1 or RC.exact_int(counts.get("attempted_recordings")) != planned:
        P.append("extraction_counts_inconsistent")
    # V3-05: re-derive completeness exactly as campaign_e31c does instead of trusting the stored flag
    if not (planned is not None and planned >= 1 and ext.get("unresolved_recording_manifest_sha256") == EMPTY_SHA256
            and RC.exact_int(counts.get("timed_out_recordings")) == 0
            and RC.exact_int(counts.get("unattempted_recordings")) == 0
            and RC.exact_int(counts.get("attempted_recordings")) == planned
            and RC.exact_int(ext.get("recordings_without_violation_report")) == 0):
        P.append("extraction_completeness_not_rederived")

    e = r.get("E31C") if isinstance(r.get("E31C"), dict) else {}
    a = e.get("analysis") if isinstance(e.get("analysis"), dict) else {}
    if e.get("status") != "computed" or a.get("status") != "computed":
        P.append("e31c_not_computed")
        return {"status": "refused", "problems": sorted(set(P))}
    T: dict[str, tuple] = {}
    if not strict_eq(a.get("frozen"), FROZEN):     # V3-02: type-strict (shift: true and K: 5.0 are refused)
        P.append("frozen_constants_differ")
    ins = a.get("insufficient_sessions")
    if not isinstance(ins, bool):
        P.append("insufficient_flag_not_boolean")
    if ins is True:
        s = "insufficient_sessions"
        derived = {"status": "decided", "label": s, "label_clean": s, "label_shrink": s, "label_fixed_clean": s,
                   "label_negative_control": s, "predictions": {}}
        decision_class = "structural_insufficient_support"
        n_ins = RC.exact_int(a.get("sessions"))
        if n_ins is None or n_ins < 0 or n_ins >= FROZEN["min_sessions"]:  # acceptance C1: exact int below 30
            P.append("insufficient_sessions_not_rederived")
        # V3-01: the insufficient path carries exactly the keys evaluate() writes, and its meta must be coherent
        if not _keys_ok(a, ANALYSIS_KEYS_INSUFFICIENT, ANALYSIS_OPTIONAL):
            P.append("insufficient_analysis_keys_not_exact")
        meta = a.get("meta")
        if not isinstance(meta, dict) or not set(meta) <= META_KEYS:
            P.append("insufficient_meta_malformed")
        else:
            if "personal_parity_max_abs" in meta:
                par = meta["personal_parity_max_abs"]
                if isinstance(par, bool) or RC.exact_finite_float(par, lo=0.0, hi=1.0) is None or par > PARITY_TOL:
                    P.append("personal_parity_invalid")
            if "query_key_sha256" in meta:
                qk = meta["query_key_sha256"]
                if not (isinstance(qk, str) and len(qk) == 64 and set(qk) <= _HEX64):
                    P.append("query_key_digest_malformed")
            if "folds" in meta:
                fl = meta["folds"]
                held = [RC.exact_int(f.get("held_sessions")) if isinstance(f, dict) else None
                        for f in (fl.values() if isinstance(fl, dict) else [])]
                if not isinstance(fl, dict) or not set(fl) <= FOLD_KEYS or None in held or sum(held) != n_ins:
                    P.append("insufficient_folds_inconsistent")
    else:
        T, derived = _content(a, P)
        if not derived:
            P.append("labels_not_rederivable")
        decision_class = "scientific" if derived else None
    stored = e.get("decisions") if isinstance(e.get("decisions"), dict) else {}
    if set(stored) != set(LABEL_KEYS):
        P.append("decision_keys_not_exact")
    for k in LABEL_KEYS:
        if not strict_eq(stored.get(k), derived.get(k)):   # V3-03: predictions must be Booleans, not 1/0
            P.append(f"stored_{k}_differs_from_rederived")
    # V3-08: population parity is DISCLOSED, not blocking, as FREEZE_E30C stated and _e19_parity documents; FREEZE_E31C
    # does not make it a refusal condition. A mismatch is reported in `disclosures` and must be stated with the result.
    disclosures = []
    if mounted and ins is not True and not all(_e19_parity(a).values()):
        disclosures.append("population_differs_from_e19")
    return {"status": "scored" if not P else "problems", "problems": sorted(set(P)), "scorer": SCORER_REVISION,
            "scorer_file_lf_sha256": scorer_file_lf_sha256(), "mode": r.get("mode"), "protocol_pin": pin,
            "receipt_sha256": rec_sha, "derived": derived, "decision_class": decision_class,
            "trusted_provenance": prov_ok, "contrasts": {k: T.get(k) for k in sorted(CONTRASTS)},
            "e19_key_parity": _e19_parity(a) if mounted else None, "disclosures": disclosures,
            "provenance_note": "content checks cannot detect a coherent fabricated receipt; only the organiser "
                               "provenance record binds the bytes to a real run"}


def _e19_parity(a: dict) -> dict:
    """Reported, not blocking: does E31C evaluate exactly the E19 sessions and query keys?"""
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
