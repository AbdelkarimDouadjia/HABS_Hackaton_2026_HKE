"""Build the offline value-of-evidence demonstrator (single self-contained index.html, no network).

Every real-data number shown is read from a committed source file at build time. No number is typed by hand. Each
displayed row carries its source path and the LF-normalised sha256 of that file.

The decision function in the page mirrors `final/jury/voi/voi.py` line for line. The page re-computes the
`voi_test_vectors.json` vectors on load (self-check).

The reference-stability panel is a SYNTHETIC illustration of `physiotrust/reference_stability.py`: the page's JavaScript
envelope mirrors `envelope(kind='normal')` and `envelope(kind='laplace')`. At build time the Python module computes the
'normal' envelope of the default synthetic example at every budget b; the page re-computes those numbers on load.

    python -B research/arena/challenger_a/final/jury/demo/build_demo.py
"""
from __future__ import annotations

import hashlib
import json
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
A = HERE.parents[2]                     # research/arena/challenger_a
ROOT = HERE.parents[5]                  # repository root
REL = lambda p: p.resolve().relative_to(ROOT).as_posix()  # noqa: E731


def sha_lf(p: Path) -> str:
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def load(p: Path):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def f4(x):
    return f"{x:+.4f}" if x < 0 or x > 0 else "0.0000"


def ci(lo, hi, nd=5):
    return f"[{lo:+.{nd}f}, {hi:+.{nd}f}]"


# Evidence classes, in display order. Every row in the evidence panel carries exactly one of these.
CLASSES = {
    "validated": "Validated: met a frozen acceptance rule on the organiser mount (exposed population)",
    "measured": "Measured on HABS data (aggregates; exposed populations, explanatory)",
    "classical-math": "Classical mathematics (proved; no HABS data)",
    "synthetic": "Synthetic intervention or demonstration (no HABS data)",
    "untested": "Untested: no result exists",
}
OPTIONAL = {"e28c": "e28c/E28C_RESULTS_FOR_JURY.json", "e29c": "e29c/E29C_SUMMARY.json"}


def later_status(j: dict) -> str:
    """Summarise an optional later-campaign file using only fields it provides (nothing computed or invented)."""
    parts = []
    for k in ("status", "evidence_class", "label"):
        if j.get(k) is not None:
            parts.append(f"{k.replace('_', ' ')} {j[k]}")
    if isinstance(j.get("decision"), dict) and j["decision"].get("label"):
        parts.append(f"label {j['decision']['label']}")
    if j.get("n_prediction_checks") is not None and j.get("n_prediction_mismatches") is not None:
        parts.append(f"{j['n_prediction_mismatches']} of {j['n_prediction_checks']} predeclared predictions not met")
    if isinstance(j.get("headline"), str):
        parts.append(j["headline"])
    return "; ".join(parts) or "file present, no status field"


def pct(x, nd=2):
    return f"{100 * x:.{nd}f}%"


# Default SYNTHETIC support values for the reference-stability panel (invented numbers, no participant data). One value
# (2.6) is deliberately far from the rest. prior 0 and lambda 5 reproduce `correction` (physiotrust/method/calibration.py).
RS_DEFAULT = {"values": [0.4, -0.2, 0.9, 0.1, 2.6, 0.3, -0.5, 0.6], "prior": 0.0, "lam": 5.0, "b": 2, "selected": 4}
RS_MODULE = ROOT / "physiotrust/reference_stability.py"


def load_reference_stability():
    """Import physiotrust.reference_stability; return (module, laplace_available).

    kind='normal' needs only numpy, but the module imports the vendored M18 file (pandas, scipy) for huber/laplace. When
    those packages are missing (the minimal jury build environment), a placeholder that raises on any use stands in for
    that single import, so the 'normal' code path that runs is the module's own and a laplace call fails loudly.
    """
    sys.dont_write_bytecode = True
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    try:
        import physiotrust.reference_stability as rs
        return rs, True
    except ModuleNotFoundError as exc:
        if exc.name not in ("pandas", "scipy"):
            raise
    ours = lambda: [k for k in sys.modules if k == "physiotrust" or k.startswith("physiotrust.")]  # noqa: E731
    for k in ours():
        del sys.modules[k]

    def _unavailable(*_a, **_k):
        raise RuntimeError("robust_rest_eb needs pandas and scipy; only kind='normal' is available here")

    placeholder = types.ModuleType("physiotrust.method.robust_rest_eb")
    placeholder.huber_eb_1d = placeholder.laplace_eb_1d = _unavailable
    sys.modules[placeholder.__name__] = placeholder
    try:
        import physiotrust.reference_stability as rs
    finally:
        for k in ours():
            del sys.modules[k]
    return rs, False


def refstab_data() -> dict:
    """Python-module envelope (kind='normal') of the default synthetic example at every budget b = 0..n."""
    import numpy as np
    rs, _ = load_reference_stability()
    v, prior, lam = np.array(RS_DEFAULT["values"], float), RS_DEFAULT["prior"], RS_DEFAULT["lam"]
    per_b = []
    for b in range(v.size + 1):
        e = rs.envelope(v, b, prior=prior, lam=lam, kind="normal")
        per_b.append({"b": b, "lower": e.lower, "upper": e.upper, "argmin_d": e.argmin_d, "argmax_d": e.argmax_d})
    est = rs.estimate(v, prior=prior, lam=lam, kind="normal")
    return {**RS_DEFAULT, "estimate": est, "python": per_b,
            "function": "envelope(values, b, prior=0.0, lam=5.0, kind='normal')"}


def build(out: Path | None = None) -> Path:
    src = {
        "ledger": ROOT / "EMPIRICAL_SUPREMACY_ACCEPTANCE.json",
        "evidence": ROOT / "physiotrust/evidence.json",
        "e24c": A / "e24c/mounted/SCORE_E24C.json",
        "e25c": A / "e25c/E25C_PART_L_RESULTS.json",
        "e26": A / "final/feasibility/DURATION_AUDIT_E26.json",
        "e27c": A / "e27c/E27C_RESULTS_FOR_JURY.json",
        "e27c_receipt": A / "e27c/mounted/physiotrust_e27c_study.json",
        "math": A / "ascent/math/DECISION_MATH_RESULTS.json",
        "voimath": A / "final/jury/voi/VOI_MATH.md",
        "vectors": A / "final/jury/voi/voi_test_vectors.json",
        "refstab": RS_MODULE,
        "regret": A / "dominion/E30C_REGRET_ANALYSIS.json",
        "frontier": A / "leviathan/e32a/SYNTHETIC_FRONTIER.json",
        "ndec": A / "nexus_decision/NEXUS_DECISION_RESULTS.json",
    }
    opt = {k: A / v for k, v in OPTIONAL.items() if (A / v).is_file()}
    led, ev, s24, r25, d26, j27, rc27, dm, vec = (load(src[k]) for k in (
        "ledger", "evidence", "e24c", "e25c", "e26", "e27c", "e27c_receipt", "math", "vectors"))
    later = {k: load(v) for k, v in opt.items()}
    e19, e20 = led["mounted_executions"]["E19"], led["mounted_executions"]["E20"]
    e16 = next(c for c in ev["claims"] if c["id"] == "HABS-E16-SPLIT-CONFORMAL")["levels"]["90"]
    p24 = s24["primary"]
    c25, dc25 = r25["analysis"]["contrasts"], r25["analysis"]["decision_changes"]
    a27 = rc27["E27C"]["analysis"]
    full27 = a27["populations"]["full"]
    dl27, ch27 = full27["decision_loss"], full27["channels"]["P_vs_T"]
    c27 = j27["contrasts"]
    abst = a27["frozen"]["abstain_cost"]
    srcinfo = {k: {"path": REL(v), "sha256": sha_lf(v)} for k, v in {**src, **opt}.items()}
    red19 = 1 - e19["stage_c_adaptive_usable_support"] / e19["stage_c_fixed_k10_usable_support"]
    refstab = refstab_data()
    rg = load(src["regret"])
    amb = {"arms": rg["arms"], "conditions": rg["conditions"],
           "mae": {x: rg["table"][x]["mae"] for x in rg["arms"]},
           "max_regret": {x: rg["table"][x]["max_regret"] for x in rg["arms"]},
           "worst_mae": {x: rg["table"][x]["worst_mae"] for x in rg["arms"]},
           "ranking": rg["max_regret_ranking"], "receipt_sha256": rg["source"]["receipt_sha256"]}
    fr = load(src["frontier"])
    psf = {"curve": [[c["clean"], c["max_regret"], c["lam_g"]] for c in fr["curve"]],
           "frontier": [[c["clean"], c["max_regret"]] for c in fr["frontier"]],
           "arms": {a: [v["clean"], v["max_regret"], v["effective_parameters"]] for a, v in fr["arms"].items()},
           "a0": {a: [v["clean"], v["max_regret"]] for a, v in fr["a0"].items()}, "cap": fr["clean_cap"],
           "label": fr["evidence_class"]}

    def pt(c):
        return f"{100 * c['mean']:+.2f} pt [{100 * c['ci95'][0]:+.2f}, {100 * c['ci95'][1]:+.2f}]"

    rows = [
        {"id": "E19", "status": "validated", "title": "Session-fraction assurance met its frozen acceptance rule",
         "value": (f"Share of sessions with at least 80% of queries jointly covered: {e19['session_fraction_ge80_rate']:.4f} "
                   f"[{e19['session_fraction_ci95'][0]:.4f}, {e19['session_fraction_ci95'][1]:.4f}] (rule: lower bound "
                   f">= 0.85); finite availability {e19['finite_query_availability']:.1f}; useful-and-covered "
                   f"{e19['useful_and_covered_rate']:.5f} (participant-balanced "
                   f"{e19['useful_and_covered_rate_participant_balanced']:.5f}); worst-modality coverage "
                   f"{e19['worst_modality_cov']:.5f}; width {e19['width_ratio_vs_stage_a_cf']:.4f}x the Stage-A "
                   "cross-fitted intervals"),
         "scope": (f"{e19['sessions']} sessions, {e19['queries']:,} queries; physiological coordinates only; mounted run "
                   f"{e19['workflow_run_id']}, device {e19['device_reported']}; scorer {e19['scorer_status']}; exposed "
                   "population; does not transfer to arousal ordering"),
         "source": "ledger", "key": "mounted_executions.E19"},
        {"id": "E16", "status": "measured", "title": "Marginal coverage is not joint coverage",
         "value": (f"Cross-fitted 90% intervals: marginal coverage {e16['CF']['cov']:.4f} "
                   f"[{e16['CF']['cov_ci95'][0]:.4f}, {e16['CF']['cov_ci95'][1]:.4f}], joint coverage of all "
                   f"coordinates of a query {e16['CF']['joint']:.4f} "
                   f"[{e16['CF']['joint_ci95'][0]:.4f}, {e16['CF']['joint_ci95'][1]:.4f}]"),
         "scope": "109 Day-2 sessions, 4,195 queries; physiological coordinates; exposed population; eye-free raw pipeline",
         "source": "evidence", "key": "claims[HABS-E16-SPLIT-CONFORMAL].levels.90.CF"},
        {"id": "E19-C", "status": "measured", "title": "Exploratory width/support trade-off: fewer slots, wider intervals",
         "value": (f"Adaptive stopping used {e19['stage_c_adaptive_usable_support']:.2f} vs fixed K10 "
                   f"{e19['stage_c_fixed_k10_usable_support']:.2f} usable calibration slots per session "
                   f"({red19 * 100:.2f}% fewer). Late interval score: adaptive "
                   f"{e19['stage_c_adaptive_late_isc']:.4f} vs FIXED_K5 {e19['stage_c_fixed_k5_late_isc']:.4f} "
                   "(the comparator is K5, not K10). Assured intervals are "
                   f"{e19['width_ratio_vs_stage_a_cf']:.4f}x the Stage-A width. Not equal-quality evidence; no global "
                   "Pareto claim from point estimates."),
         "scope": "Secondary, exploratory stage C of E19; point estimates, no interval recorded; no K10 interval score recorded",
         "source": "ledger", "key": "mounted_executions.E19.stage_c_*; width_ratio_vs_stage_a_cf"},
        {"id": "E27C", "status": "measured", "title": "Same-horizon physiology: a 1-pt gain is excluded",
         "value": (f"P - T (full population) {pt(c27['P_vs_T:acc'])}; P - O (both clips usable, headline) "
                   f"{pt(c27['u|P_vs_O:acc'])}; P - P_DONOR {pt(c27['P_vs_P_DONOR:acc'])}. Labels "
                   f"{j27['label_physiology']} and {j27['label_temporal']} (margin {j27['margin']})."),
         "scope": (f"{j27['support']['participants']} participants, {j27['design']['full']['untied_pairs']:,} untied pairs; "
                   f"organiser mount, strict-scored; device {j27['device']}; exposed population (explanatory)"),
         "source": "e27c", "key": "contrasts; label_physiology; label_temporal"},
        {"id": "E27C accounting", "status": "measured", "title": "About 2% of orderings change; helpful and harmful reversals nearly cancel",
         "value": (f"Decision loss (abstention cost {abst}): T {dl27['T']:.4f}, P {dl27['P']:.4f}, O {dl27['O']:.4f}. "
                   f"P reverses {pct(ch27['reversal_share'])} of T's orderings = {pct(ch27['correct_reversal'])} correct "
                   f"+ {pct(ch27['incorrect_reversal'])} incorrect: slightly more harmful than helpful reversals."),
         "scope": "Full population, aggregates from the mounted receipt; no subgroup was mined from these outcomes",
         "source": "e27c_receipt", "key": "E27C.analysis.populations.full.decision_loss; channels.P_vs_T"},
        {"id": "E24C", "status": "measured", "title": "Static clip physiology adds no ordering beyond personal history",
         "value": (f"PH1 - T accuracy {p24['PH1_vs_T:acc'][0]:+.6f} {ci(p24['PH1_vs_T:acc'][1], p24['PH1_vs_T:acc'][2])}; "
                   f"history itself T - REF {p24['T_vs_REF:acc'][0]:+.5f} {ci(p24['T_vs_REF:acc'][1], p24['T_vs_REF:acc'][2])}; "
                   f"label {s24['derived']['label']}"),
         "scope": "203 participants, 200,423 untied pairs; organizer mount; strict scorer status " + s24["status"],
         "source": "e24c", "key": "primary"},
        {"id": "E20", "status": "measured", "title": "Temporal EEG microstate surprisal: practical gain excluded",
         "value": (f"T3 - T2 within-video concordance {e20['t3_minus_t2']['mean']:+.5f} "
                   f"{ci(*e20['t3_minus_t2']['ci95'])}"),
         "scope": f"{e20['n_participants']} participants, {e20['untied_fold_matched_pairs']:,} untied pairs; mounted run {e20['workflow_run_id']}",
         "source": "ledger", "key": "mounted_executions.E20.t3_minus_t2"},
        {"id": "E25C", "status": "measured", "title": "Better confidence is not different decisions",
         "value": (f"RC - R0: log loss {c25['RC_vs_R0:ll_reduction']['mean']:+.5f} "
                   f"{ci(*c25['RC_vs_R0:ll_reduction']['ci95'])}, accuracy {c25['RC_vs_R0:acc']['mean']:+.5f} "
                   f"{ci(*c25['RC_vs_R0:acc']['ci95'])}. RT - RC changes {dc25['share_pairs_ordering_changed'] * 100:.2f}% "
                   f"of orderings ({dc25['correct_changes_share'] * 100:.2f}% correct, "
                   f"{dc25['incorrect_changes_share'] * 100:.2f}% incorrect); "
                   f"{dc25['ll_gain_from_unchanged_pairs'] / (dc25['ll_gain_from_unchanged_pairs'] + dc25['ll_gain_from_changed_pairs']) * 100:.1f}% "
                   f"of its log-loss gain is on unchanged pairs; decision-loss reduction (c = 0.35) "
                   f"{c25['RT_vs_RC:decision_loss_reduction']['mean']:+.5f} {ci(*c25['RT_vs_RC:decision_loss_reduction']['ci95'])}"),
         "scope": "211 participants, labels population (exposed); local CPU; frozen label "
                  + (r25.get("decision") or r25["analysis"].get("decision") or {}).get("label", "not recorded"),
         "source": "e25c", "key": "analysis.contrasts; analysis.decision_changes"},
        {"id": "E26C audit", "status": "measured", "title": "Clips are about 10 s long: the 12 s temporal design cannot run",
         "value": ((f"Declared duration {d26['B_declared_duration_s']['min']:.1f} s for all "
                    if d26['B_declared_duration_s']['min'] == d26['B_declared_duration_s']['max'] else
                    f"Declared duration {d26['B_declared_duration_s']['min']:.1f}-{d26['B_declared_duration_s']['max']:.1f} s for ")
                   + f"{d26['B_declared_duration_s']['n']:,} aligned trials; physical onset-to-end median "
                   f"{d26['C_physical_annotation_s']['median']:.2f} s, max {d26['C_physical_annotation_s']['max']:.2f} s; "
                   f"trials meeting the 12 s minimum: {d26['e26c_freeze_eligible_trials (D26>=12)']}; six cardiac bins "
                   f"leave {(1 - d26['share_valid_ECG_with_ge2_beats_every_bin']['bins_6']) * 100:.1f}% of valid ECG windows "
                   f"with a bin of fewer than 2 beats; median {d26['breath_peaks_in_D20']['median']:.0f} breath peaks per window"),
         "scope": (f"Outcome-blind (no rating values read); {d26['recordings_audited']} local non-C1 day-1 recordings; "
                   f"eye access violations {d26['eye_access_violations']}"),
         "source": "e26", "key": "C_physical_annotation_s; e26c_freeze_eligible_trials (D26>=12)"},
        {"id": "VoI bound", "status": "classical-math", "title": "Evidence is worth at most the current decision risk",
         "value": ("With calibrated p and Bayes risk r(p) = min(p, 1 - p, c): 0 <= V <= r(p), so acquisition at cost k can "
                   "pay only if k < r(p). Textbook expected value of sample information, not a novelty claim."),
         "scope": "Holds under the stated assumptions (calibrated probabilities, one step, costs in error units); no HABS data",
         "source": "voimath", "key": "section 4 (Theorem)"},
        {"id": "Reversal identity", "status": "classical-math", "title": "Accuracy change = corrected - harmful reversals",
         "value": (f"Checked on E25C aggregates: correct - incorrect {dm['e25c_aggregate_check']['correct_minus_incorrect']:+.6f}, "
                   f"reported accuracy change {dm['e25c_aggregate_check']['reported_delta_accuracy']:+.6f}, residual "
                   f"{dm['e25c_aggregate_check']['accuracy_identity_residual']:.1f}"),
         "scope": "Algebraic identity; the check uses aggregates only",
         "source": "math", "key": "e25c_aggregate_check"},
        {"id": "Decision panel", "status": "synthetic", "title": "The interactive panel above",
         "value": (f"All inputs are synthetic; the page re-computes {len(vec['vectors'])} reference vectors from "
                   "final/jury/voi/voi.py on load (self-check below)."),
         "scope": "A demonstration of the decision function, not a prediction for any participant",
         "source": "vectors", "key": "vectors"},
        {"id": "Reference stability", "status": "synthetic",
         "title": "Deletion envelope of the personal correction (panel below)",
         "value": (f"Synthetic support values only; the page reproduces the {len(refstab['python'])} envelopes that "
                   "physiotrust/reference_stability.py gives for the default example (prior 0, lambda 5, b = 0.."
                   f"{len(refstab['values'])}; self-check in the panel)."),
         "scope": ("Illustration of an exact bound on deletions of support values: it does not bound replaced values, "
                   "does not identify the true reference and cannot identify the cause of a coherent shift; no HABS data"),
         "source": "refstab", "key": refstab["function"]},
    ]
    rows.append({"id": "E30C regret", "status": "measured",
                 "title": "Worst-condition regret and break-even prevalence (panel below)",
                 "value": (f"From the E30C receipt aggregates: lowest max regret {amb['ranking'][0]} "
                           f"{amb['max_regret'][amb['ranking'][0]]:.4f}; lowest worst-condition MAE POP "
                           f"{amb['worst_mae']['POP']:.4f}. The prevalence slider is hypothetical."),
                 "scope": ("Descriptive post hoc arithmetic on an exposed population (109 sessions); no interval; selects "
                           "no method; not an estimate of real corruption rates"),
                 "source": "regret", "key": "table, max_regret_ranking"})
    nd = load(src["ndec"])
    ndh, ndv = nd["risk"]["held"], nd["risk"]["nexus_vs_ref"]["review"]
    ndsh, nda = nd["risk"]["nexus_vs_shuf"]["action"], nd["action"]["held"]
    rows.append({"id": "NEXUS decision study", "status": "measured",
                 "title": "Narrower intervals did not mean better decisions (not promoted)",
                 "value": (f"Point only: {pct(ndh['POINT']['action'], 1)} action, {pct(ndh['POINT']['risk'], 1)} wrong. "
                           f"Equal-coordinate reference: {pct(ndh['EQ_COORD']['action'], 1)} / {pct(ndh['EQ_COORD']['risk'], 1)}, "
                           f"mean half-width {ndh['EQ_COORD']['half_width']:.4f}; NEXUS: {pct(ndh['NEXUS']['action'], 1)} / "
                           f"{pct(ndh['NEXUS']['risk'], 1)}, half-width {ndh['NEXUS']['half_width']:.4f}. Review burden "
                           f"{ndv['diff'] * 100:+.1f} pt [{ndv['ci95'][0] * 100:+.1f}, {ndv['ci95'][1] * 100:+.1f}] "
                           f"(gate: 20% relative). Shuffled-scale control acted {-ndsh['diff'] * 100:.1f} pt more often at higher "
                           f"error, so neither dominates. At a matched 30% action rate NEXUS erred {pct(nda['NEXUS']['risk'], 1)} "
                           f"vs one global width {pct(nda['GLOBAL']['risk'], 1)}. Decision: {nd['decision']}"),
                 "scope": (f"{nd['participants']} previously exposed Day-1 participants (development evidence); frozen protocol, "
                           "run once (attempt 2 after a recorded MemoryError); targets matched on calibration data, so held "
                           "rates are approximate; pooled calibration-side reference choice (bias direction not guaranteed), "
                           "unrecorded exclusion count, a single shuffle. No review or acquisition saving is claimed"),
                 "source": "ndec", "key": "risk.held; risk.nexus_vs_ref.review; risk.nexus_vs_shuf.action; action.held; decision"})
    if "e29c" in later:
        rows.append({"id": "E29C", "status": "synthetic", "title": "Reference-integrity witnesses (synthetic interventions)",
                     "value": "As given in its summary file: " + later_status(later["e29c"]) + ".",
                     "scope": "Synthetic interventions against our reference-normalisation code; no HABS outcome",
                     "source": "e29c", "key": "summary fields as given"})
    else:
        rows.append({"id": "E29C", "status": "untested", "title": "Reference-integrity witnesses",
                     "value": "Not yet run. No result exists.", "scope": "Nothing may be shown until a result file exists",
                     "source": None, "key": None})
    if "e28c" in later:
        rows.append({"id": "E28C", "status": later["e28c"].get("evidence_class") if later["e28c"].get("evidence_class") in CLASSES else "measured",
                     "title": "Evidence-use policy (nested evaluation)",
                     "value": "As given in its jury file: " + later_status(later["e28c"]) + ".",
                     "scope": "See the file for population, comparators and limits", "source": "e28c",
                     "key": "fields as given"})
    else:
        rows.append({"id": "E28C / VoI policy", "status": "untested", "title": "Value-guided use of physiological evidence",
                     "value": ("Not yet run. No individual acquisition or use decision has been evaluated on HABS data; an "
                               "earlier uncertainty-guided acquisition test failed and stays on record."),
                     "scope": "Requires calibrated pre-posterior predictions, declared costs and a matched-budget evaluation",
                     "source": None, "key": None})
    acct = {"rev": ch27["reversal_share"], "cor": ch27["correct_reversal"], "inc": ch27["incorrect_reversal"],
            "dl": {k: dl27[k] for k in ("T", "P", "O")}, "abst": abst,
            "k10": e19["stage_c_fixed_k10_usable_support"], "ada": e19["stage_c_adaptive_usable_support"],
            "isc_ada": e19["stage_c_adaptive_late_isc"], "isc_k5": e19["stage_c_fixed_k5_late_isc"],
            "wr": e19["width_ratio_vs_stage_a_cf"]}
    data = {"voi": {"n_grid": vec["n_grid"], "half_width_sd": vec["half_width_sd"],
                    "degraded_factor": vec["degraded_factor"]},
            "vectors": vec["vectors"], "rows": rows, "sources": srcinfo, "classes": CLASSES, "class_order": list(CLASSES), "acct": acct,
            "refstab": refstab, "amb": amb, "psf": psf}
    html = TEMPLATE.replace("/*__DATA__*/null", json.dumps(data, separators=(",", ":"), sort_keys=True))
    out = out or HERE / "index.html"
    out.write_text(html, encoding="utf-8", newline="\n")
    return out


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PhysioTrust: should we measure more?</title>
<style>
:root{
  --ink:#18212b; --muted:#4f5b67; --paper:#f3f5f6; --panel:#ffffff; --rule:#cfd7de;
  --a:#2c46a0; --b:#8a4f0e; --abst:#5d6672; --rej:#a3261b; --go:#0b6e5b; --focus:#f2b705;
}
*{box-sizing:border-box}
html{font-size:16px}
body{margin:0;background:var(--paper);color:var(--ink);
  font-family:"Segoe UI Variable Text","Segoe UI",system-ui,-apple-system,"Helvetica Neue",Arial,sans-serif;line-height:1.5}
.num{font-variant-numeric:tabular-nums}
header{padding:2.25rem 1.5rem 1rem;max-width:72rem;margin:0 auto}
h1{font-size:2.4rem;line-height:1.1;margin:0 0 .5rem;font-weight:700;letter-spacing:-.01em}
.lede{max-width:44rem;margin:0;color:var(--muted);font-size:1.05rem}
main{max-width:72rem;margin:0 auto;padding:0 1.5rem 3rem}
.grid{display:grid;grid-template-columns:minmax(16rem,22rem) minmax(0,1fr);gap:1.25rem;align-items:start}
.grid>*{min-width:0}
@media (max-width:52rem){.grid{grid-template-columns:1fr} h1{font-size:1.9rem}}
section,fieldset{background:var(--panel);border:1px solid var(--rule);border-radius:.5rem;padding:1.1rem 1.2rem}
fieldset{margin:0}
legend{font-weight:650;padding:0 .3rem}
h2{font-size:1.25rem;margin:.1rem 0 .6rem}
label{display:block;font-weight:600;margin-top:.85rem}
.hint{display:block;font-weight:400;color:var(--muted);font-size:.86rem}
input[type=range]{width:100%;accent-color:var(--a)}
select{width:100%;padding:.35rem;font:inherit;border:1px solid var(--rule);border-radius:.3rem;background:#fff}
output.v{float:right;font-weight:600}
:focus-visible{outline:3px solid var(--focus);outline-offset:2px}
.synthetic{margin-top:1rem;padding:.6rem .7rem;border-left:4px solid var(--abst);background:#eef1f3;font-size:.9rem}
.decision{display:flex;flex-wrap:wrap;gap:1.5rem;align-items:baseline}
.big{font-size:2.6rem;font-weight:750;line-height:1;letter-spacing:-.01em}
.big.predict_A{color:var(--a)} .big.predict_B{color:var(--b)} .big.abstain{color:var(--abst)} .big.reject{color:var(--rej)}
.verdict{font-size:1.15rem;font-weight:650;padding:.3rem .7rem;border-radius:.35rem;border:2px solid currentColor}
.verdict.yes{color:var(--go)} .verdict.no{color:var(--muted)} .verdict.rej{color:var(--rej)}
dl.metrics{display:grid;grid-template-columns:repeat(auto-fit,minmax(9rem,1fr));gap:.6rem 1rem;margin:1rem 0 .4rem}
dl.metrics div{border-top:1px solid var(--rule);padding-top:.4rem}
dt{font-size:.86rem;color:var(--muted)} dd{margin:0;font-size:1.35rem;font-weight:650}
.bars{display:grid;gap:.35rem;margin:.6rem 0}
.bar{display:grid;grid-template-columns:8.5rem 1fr 4rem;gap:.6rem;align-items:center;font-size:.92rem}
.track{height:.85rem;background:#e7ebee;border-radius:.2rem;overflow:hidden}
.fill{height:100%}
.fill.predict_A{background:var(--a)} .fill.predict_B{background:var(--b)} .fill.abstain{background:var(--abst)}
.badge{display:inline-block;font-size:.78rem;font-weight:650;padding:.1rem .45rem;border-radius:1rem;margin-left:.4rem;vertical-align:middle;white-space:nowrap}
.badge.math{border:1.5px solid var(--a);color:var(--a)}
.badge.measured{background:var(--go);color:#fff;border:1.5px solid var(--go)}
.badge.validated{background:#08483c;color:#fff;border:1.5px solid #08483c}
.badge.classical-math{border:1.5px solid var(--a);color:var(--a)}
.badge.synthetic{border:1.5px dotted var(--abst);color:var(--abst)}
.badge.untested{border:1.5px dashed var(--rej);color:var(--rej)}
tr.grp th{background:#eef1f3;color:var(--ink);font-size:.9rem;font-weight:650}
.stack-bar{display:flex;height:1.1rem;border-radius:.2rem;overflow:hidden;background:#e7ebee;margin:.3rem 0}
.stack-bar span{display:block;height:100%}
.seg-cor{background:var(--go)} .seg-inc{background:var(--rej)} .seg-k10{background:var(--abst)} .seg-ada{background:var(--go)}
.legend{font-size:.85rem;color:var(--muted)}
svg text{font-family:inherit;font-size:12px;fill:var(--muted)}
.chartwrap{margin-top:.8rem}
table{width:100%;border-collapse:collapse;font-size:.92rem}
th,td{text-align:left;vertical-align:top;padding:.55rem .5rem;border-top:1px solid var(--rule)}
th{font-size:.86rem;color:var(--muted);font-weight:600}
.src{font-size:.78rem;color:var(--muted);word-break:break-all;margin-top:.25rem}
.why{color:var(--muted);font-size:.92rem;margin:.3rem 0 0}
.check.pass{color:var(--go);font-weight:700} .check.fail{color:var(--rej);font-weight:700}
footer{max-width:72rem;margin:0 auto;padding:0 1.5rem 2rem;color:var(--muted);font-size:.85rem}
.stack>*+*{margin-top:1.25rem}
#rs{margin-top:1.25rem}
.rs-grid{display:grid;grid-template-columns:minmax(15rem,20rem) minmax(0,1fr);gap:1.25rem;align-items:start}
.rs-grid>*{min-width:0}
@media (max-width:52rem){.rs-grid{grid-template-columns:1fr}}
.rs-vals{display:grid;gap:.3rem;margin:.4rem 0}
.rs-row{display:grid;grid-template-columns:2.2rem 1fr auto;gap:.4rem;align-items:center}
.rs-row label{margin:0;font-weight:600}
.rs-row input{width:100%;padding:.25rem .35rem;font:inherit;border:1px solid var(--rule);border-radius:.3rem}
.rs-row input[aria-invalid=true]{border-color:var(--rej)}
#rs input[type=number]{font-variant-numeric:tabular-nums}
#rs-prior,#rs-lam{width:100%;padding:.25rem .35rem;font:inherit;border:1px solid var(--rule);border-radius:.3rem}
button{font:inherit;padding:.3rem .7rem;border:1px solid var(--a);border-radius:.3rem;background:#fff;color:var(--a);cursor:pointer}
button:hover{background:#eef1fa} button:disabled{opacity:.5;cursor:not-allowed}
button.rs-rm{border-color:var(--rule);color:var(--muted);padding:.15rem .5rem;font-size:.85rem}
.rs-btns{display:flex;flex-wrap:wrap;gap:.5rem;margin-top:.9rem}
.rs-formula{font-size:1.02rem;background:#f6f8f9;border:1px solid var(--rule);border-radius:.35rem;padding:.5rem .7rem;overflow-x:auto}
.rs-cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(15rem,1fr));gap:.8rem;margin:.8rem 0}
.rs-card{border:1px solid var(--rule);border-radius:.4rem;padding:.6rem .75rem}
.rs-card h3{font-size:1rem;margin:0 0 .3rem}
.rs-card dl{display:grid;grid-template-columns:auto 1fr;gap:.15rem .7rem;margin:.3rem 0;font-size:.92rem}
.rs-card dd{font-size:.95rem;font-weight:600}
.rs-rule{margin:.4rem 0 0;font-size:.9rem;padding:.35rem .5rem;border-left:4px solid var(--go);background:#eef6f3}
.rs-rule.fallback{border-left-color:var(--rej);background:#f8eeed}
.rs-dot{cursor:grab;fill:#2c46a0;stroke:#fff;stroke-width:2}
.rs-dot.sel{fill:#8a4f0e}
.rs-dot:focus{outline:none} .rs-dot:focus-visible{stroke:var(--focus);stroke-width:4}
#rs-svg{touch-action:none;user-select:none;display:block}
.rs-limits{margin:.4rem 0 0;padding-left:1.2rem;font-size:.92rem}
.rs-tbl td,.rs-tbl th{padding:.25rem .4rem;font-size:.85rem}
@media (prefers-reduced-motion:reduce){*{transition:none!important}}
@media (max-width:40rem){#ev thead{display:none} #ev tr,#ev th,#ev td{display:block;width:auto!important} #ev td{border-top:0;padding-top:0} .bar{grid-template-columns:6.5rem 1fr 3.2rem}}
#amb-tbl tr.best th, #amb-tbl tr.best td { font-weight: 700; background: var(--hl, rgba(0,0,0,.06)); }
#amb select, #amb button { display: block; margin: .4rem 0 .8rem; max-width: 100%; }
#psf select { display: block; margin: .4rem 0 .8rem; max-width: 100%; }
#psf .psf-verdict { font-weight: 700; }
#psf .psf-verdict.hold { color: var(--ok, #1b6e3a); }
#psf .psf-verdict.broken { color: var(--bad, #a3261b); }
#psf-svg .curve { fill: none; stroke: currentColor; stroke-opacity: .35; stroke-width: 1.5; }
#psf-svg .front { fill: none; stroke: currentColor; stroke-width: 2.5; }
#psf-svg .cap { stroke: currentColor; stroke-dasharray: 4 4; stroke-opacity: .6; }
#psf-svg text { font-size: 12px; fill: currentColor; }
</style>
</head>
<body>
<header>
  <h1>Should we measure more?</h1>
  <p class="lede">A working decision function for one ordinal query: predict clip A, predict clip B, abstain, reject the
  measurement, or pay for more physiological evidence. Extra evidence is worth its cost only when it can change the decision.</p>
</header>
<main>
<div class="grid">
  <fieldset aria-describedby="synthnote">
    <legend>Synthetic query <span class="badge math">Mathematical demonstration</span></legend>
    <label for="p">Current probability that A is rated higher <output class="v num" id="pv" for="p"></output>
      <span class="hint">Before the extra evidence. Synthetic, not a prediction for any participant.</span></label>
    <input id="p" type="range" min="0.01" max="0.99" step="0.01" value="0.62">
    <label for="src">Available extra evidence
      <span class="hint">Separation s of a coherent Gaussian evidence channel (declared, illustrative).</span></label>
    <select id="src">
      <option value="0">None available (s = 0)</option>
      <option value="0.5">Weak (s = 0.5)</option>
      <option value="1.5" selected>Moderate (s = 1.5)</option>
      <option value="3">Strong (s = 3)</option>
      <option value="custom">Custom strength</option>
    </select>
    <label for="s">Evidence strength s <output class="v num" id="sv" for="s"></output></label>
    <input id="s" type="range" min="0" max="5" step="0.05" value="1.5" disabled>
    <label for="q">Signal-quality condition
      <span class="hint">Degraded halves s (declared factor). Invalid rejects the measurement.</span></label>
    <select id="q">
      <option value="valid" selected>Valid</option>
      <option value="degraded">Degraded</option>
      <option value="invalid">Invalid</option>
    </select>
    <label for="c">Abstention cost c <output class="v num" id="cv" for="c"></output>
      <span class="hint">Loss of abstaining; a wrong prediction costs 1.</span></label>
    <input id="c" type="range" min="0.05" max="0.5" step="0.01" value="0.35">
    <label for="k">Acquisition cost k <output class="v num" id="kv" for="k"></output>
      <span class="hint">Cost of acquiring the evidence, in the same units.</span></label>
    <input id="k" type="range" min="0" max="0.2" step="0.005" value="0.02">
    <p class="synthetic" id="synthnote">Every input here is synthetic. The outputs are exact consequences of the declared
    assumptions (calibrated probabilities, evidence observed before acting, known costs). They are not measurements of HABS participants.</p>
  </fieldset>

  <div class="stack">
    <section aria-labelledby="h-dec">
      <h2 id="h-dec">Decision <span class="badge math">Mathematical demonstration</span></h2>
      <div class="decision" aria-live="polite">
        <div><div class="hint">Act now</div><div id="dec" class="big"></div></div>
        <div><div class="hint">Acquire the evidence?</div><div id="acq" class="verdict"></div></div>
      </div>
      <p id="why" class="why" aria-live="polite"></p>
      <dl class="metrics">
        <div><dt>Current decision risk r(p)</dt><dd id="r0" class="num"></dd></div>
        <div><dt>Maximum possible value of evidence</dt><dd id="ub" class="num"></dd></div>
        <div><dt>Expected value of this evidence V</dt><dd id="vv" class="num"></dd></div>
        <div><dt>Net value V &minus; k</dt><dd id="net" class="num"></dd></div>
      </dl>
      <h3 class="hint" style="margin:.8rem 0 0">Possible actions after the evidence (probabilities)</h3>
      <div class="bars" id="bars"></div>
      <div class="chartwrap">
        <svg id="chart" viewBox="0 0 640 270" role="img" aria-labelledby="chart-title chart-desc" width="100%">
          <title id="chart-title">Value of evidence across prior probabilities</title>
          <desc id="chart-desc">Solid line: expected value V of the selected evidence at each prior probability. Dashed line:
          the upper bound r(p). Horizontal line: acquisition cost k. Vertical line: the current probability.</desc>
        </svg>
      </div>
    </section>

    <section aria-labelledby="h-acct">
      <h2 id="h-acct">Measured decision accounting <span class="badge measured">Measured</span></h2>
      <p class="why">Two measured trade-offs, read from committed result files when the page is built.</p>
      <div id="acct"></div>
    </section>

    <section aria-labelledby="h-ev">
      <h2 id="h-ev">What is measured, and what is not</h2>
      <p class="why">Rows are grouped by evidence class: validated, measured, classical mathematics, synthetic, and
      untested. Each row names its source file and that file's sha256. Nothing in this panel feeds the decision
      function above.</p>
      <div style="overflow-x:auto"><table id="ev">
        <thead><tr><th scope="col" style="width:30%">Result and status</th><th scope="col">Value, scope and source</th></tr></thead>
        <tbody></tbody></table></div>
    </section>

    <section aria-labelledby="h-chk">
      <h2 id="h-chk">Self-check</h2>
      <p class="why">On load, the page recomputes reference vectors produced by <code>final/jury/voi/voi.py</code> with
      the same algorithm (4,001-node quadrature per class).</p>
      <p id="chk" class="check" aria-live="polite">Running&hellip;</p>
    </section>
  </div>
</div>

<section id="rs" aria-labelledby="h-rs">
  <h2 id="h-rs">Reference stability: how far can deleted support values move the personal correction?
    <span class="badge synthetic">Synthetic illustration</span></h2>
  <p class="synthetic" id="rs-synth"><strong>SYNTHETIC EXAMPLE.</strong> The support values below are invented numbers,
  not measurements of any participant, session or sensor. Evidence class: synthetic illustration of
  <code>physiotrust/reference_stability.py</code>. Nothing here is a HABS result.</p>
  <p class="why">The personal correction is estimated from n support values r<sub>1</sub>..r<sub>n</sub> by shrinkage
  towards a prior &pi;. If up to b support values can be deleted (a sensor fault, a rejected clip), the estimate can move.
  Because the estimator is symmetric and nondecreasing in every value, the extreme cases are exact: deleting the d
  largest values gives the lowest reachable estimate, deleting the d smallest the highest. Minimising and maximising over
  d = 0..b gives the exact deletion envelope [L, U]; both ends are attained by real deletions.</p>
  <div class="rs-grid">
    <div>
      <fieldset aria-describedby="rs-synth">
        <legend>Synthetic support values <span class="badge synthetic">Synthetic</span></legend>
        <span class="hint">Type a number, drag a dot in the chart, or focus a dot and use the arrow keys (Shift for steps
        of 0.5). An empty field is excluded as missing.</span>
        <div id="rs-vals" class="rs-vals" role="group" aria-label="Support values"></div>
        <div class="rs-btns"><button type="button" id="rs-add">Add a value</button></div>
        <label for="rs-prior">Prior &pi; (population prior)
          <span class="hint">0 for the frozen correction.</span></label>
        <input id="rs-prior" type="number" step="0.1" value="0">
        <label for="rs-lam">Shrinkage &lambda;
          <span class="hint">5 for the frozen correction; 0 gives the plain mean and the plain median.</span></label>
        <input id="rs-lam" type="number" step="0.5" min="0" value="5">
        <label for="rs-b">Deletion budget b <output class="v num" id="rs-bv" for="rs-b"></output>
          <span class="hint">Number of support values that may be deleted (0..n).</span></label>
        <input id="rs-b" type="range" min="0" max="8" step="1" value="2">
        <div class="rs-btns">
          <button type="button" id="rs-shift" aria-describedby="rs-shiftmsg">Coherent shift: add +1 to every value</button>
          <button type="button" id="rs-reset">Reset synthetic example</button>
        </div>
      </fieldset>
    </div>
    <div>
      <div id="rs-formula" class="rs-formula num" aria-live="polite"></div>
      <svg id="rs-svg" viewBox="0 0 640 210" width="100%" role="group" aria-labelledby="rs-svg-title">
        <title id="rs-svg-title">Support values, prior and deletion envelopes on one axis</title>
      </svg>
      <div class="rs-cards">
        <div class="rs-card" aria-live="polite">
          <h3>Shrinkage estimate (the correction)</h3>
          <dl id="rs-main"></dl>
          <p id="rs-rule-main" class="rs-rule"></p>
        </div>
        <div class="rs-card" aria-live="polite">
          <h3>Robust alternative: shrunk median</h3>
          <dl id="rs-rob"></dl>
          <p id="rs-rule-rob" class="rs-rule"></p>
        </div>
      </div>
      <p class="hint">Display rule used in this illustration (not the frozen operational rule): if the envelope contains
      the prior &pi;, deleting b values could put the correction on the other side of the prior, so the display falls back
      to the population prior; otherwise it keeps the estimate. The shrunk median is the module's
      <code>kind='laplace'</code> estimator, argmin &Sigma;|r &minus; &theta;| + &lambda;/2 (&theta; &minus; &pi;)<sup>2</sup>,
      with its own exact envelope from the same theorem.</p>
      <p id="rs-shiftmsg" class="why" aria-live="polite"></p>
      <p class="synthetic"><strong>Uncertainty.</strong> The envelope is not a confidence interval and has no coverage
      probability. It says how far deletions alone could move the estimate computed from these values; sampling noise in
      the support values, and the distance between the estimate and the true reference, are separate and not shown.</p>
      <h3 class="hint" style="margin:.8rem 0 0">Limitations of the certificate</h3>
      <ul class="rs-limits">
        <li>It bounds deletions only, not replaced or corrupted values that stay in the support.</li>
        <li>It does not identify the true reference and does not say which value is wrong.</li>
        <li>It cannot identify the cause of a coherent shift: moving every value together looks exactly like a genuine
        change of level. With the prior held fixed the width can still change (try the coherent-shift button and the
        counterexample in the next panel); a change of width does not reveal the cause.</li>
        <li>The midpoint (L + U)/2 minimises the worst-case distance to any reachable estimate, not prediction error.</li>
      </ul>
      <details style="margin-top:.8rem">
        <summary>Precomputed check: Python module versus this page (default synthetic example)</summary>
        <p class="why">At build time <code>physiotrust/reference_stability.py</code> computed
        <code id="rs-fn"></code> for the default example at every b; the page recomputes each with its own JavaScript.</p>
        <div style="overflow-x:auto"><table class="rs-tbl num" id="rs-tbl">
          <thead><tr><th scope="col">b</th><th scope="col">L (Python)</th><th scope="col">U (Python)</th><th scope="col">L (page)</th><th scope="col">U (page)</th><th scope="col">largest |difference|</th></tr></thead>
          <tbody></tbody></table></div>
      </details>
      <p id="rs-chk" class="check" aria-live="polite">Running&hellip;</p>
    </div>
  </div>
<section id="amb" aria-labelledby="h-amb">
  <h2 id="h-amb">When the measurement condition is ambiguous</h2>
  <p class="why">MEASURED E30C AGGREGATES (109 held sessions of an exposed population; equal-modality normalised MAE,
  lower is better). The prevalence is a HYPOTHETICAL mixture weight, not an estimate of how often real HABS support is
  corrupted. Descriptive post hoc arithmetic: it selects no method.</p>
  <div class="rs-grid">
    <div>
      <label for="amb-cond">Corruption type</label>
      <select id="amb-cond"><option value="SPIKE">SPIKE: one value per coordinate +-4</option>
        <option value="SHIFT">SHIFT: every support value +-1</option>
        <option value="SCALE3">SCALE3: support residuals x 3</option></select>
      <label for="amb-p">Hypothetical share of corrupted support <output class="v num" id="amb-pv" for="amb-p"></output></label>
      <input id="amb-p" type="range" min="0" max="1" step="0.01" value="0.1">
      <p id="amb-best" class="rs-rule" aria-live="polite"></p>
      <button type="button" id="amb-cx">Counterexample: shift [0,0,0,0,0] to [1,1,1,1,1] (prior 0, lambda 5, b = 1)</button>
      <p id="amb-cxmsg" class="why" aria-live="polite"></p>
    </div>
    <div style="overflow-x:auto"><table class="rs-tbl num" id="amb-tbl"><caption>Risk of each arm under the
      hypothetical mixture, and its worst case over the four measured conditions</caption>
      <thead><tr><th scope="col">Arm</th><th scope="col">CLEAN</th><th scope="col">Corrupted</th>
      <th scope="col">Mixture risk</th><th scope="col">Regret at this mix</th><th scope="col">Max regret (4 conditions)</th>
      <th scope="col">Worst MAE</th></tr></thead><tbody></tbody></table></div>
  </div>
  <ul class="rs-limits">
    <li>Two objectives, two winners: POP never moves, so it has the lowest worst-case MAE; fixed half shrinkage keeps most
    of the personal gain and has the lowest worst-case regret.</li>
    <li>A cautious estimate that loses little in every condition can be safer than a confident corruption label that is
    wrong when the corruption is coherent.</li>
    <li>Break-even: a robust arm wins once the hypothetical share exceeds c/(c+g), its clean cost over its corrupted gain.</li>
  </ul>
</section>
<section id="psf" aria-labelledby="h-psf">
  <h2 id="h-psf">PhysioTrust: personalization safety frontier</h2>
  <p class="synthetic"><strong>SYNTHETIC EXAMPLE.</strong> Ten invented coordinates in the HABS layout (EEG 4, ECG 2,
  EDA 2, respiration 2). The guarantee panel is exact arithmetic (LEVIATHAN T1, T5, T6). The frontier chart comes from
  one declared synthetic training set. Neither is a measured HABS result, and E32A has not been run.</p>
  <div class="rs-grid">
    <div>
      <label for="psf-r">Correction budget: largest allowed change per coordinate <output class="v num" id="psf-rv" for="psf-r"></output></label>
      <input id="psf-r" type="range" min="0" max="1.5" step="0.05" value="0.5">
      <label for="psf-contract">Scoring contract</label>
      <select id="psf-contract">
        <option value="A">A. Fixed: every requested coordinate is scored with fixed weights</option>
        <option value="B">B. Retrospective: only the coordinates that turn out observed are scored</option></select>
      <label for="psf-mask">Which outcomes are observed (contract B only)</label>
      <select id="psf-mask">
        <option value="all">All ten coordinates</option>
        <option value="eda1">Only one EDA coordinate</option>
        <option value="noeeg">Everything except EEG</option></select>
      <label for="psf-out">Outcome</label>
      <select id="psf-out">
        <option value="worst">Worst case: the outcome equals the reference</option>
        <option value="best">Best case: the outcome equals the reference plus the correction</option>
        <option value="anchor">Reference itself wrong by +1 everywhere</option></select>
    </div>
    <div>
      <dl class="rs-dl">
        <div><dt>Guaranteed largest extra loss</dt><dd id="psf-bound" class="num"></dd></div>
        <div><dt>Extra loss for this outcome</dt><dd id="psf-ex" class="num"></dd></div>
        <div><dt>Full-mask budget, for comparison</dt><dd id="psf-full" class="num"></dd></div>
      </dl>
      <p id="psf-verdict" class="psf-verdict" aria-live="polite"></p>
      <p id="psf-why" class="why" aria-live="polite"></p>
    </div>
  </div>
  <svg id="psf-svg" viewBox="0 0 640 300" width="100%" role="img" aria-labelledby="psf-svg-title psf-svg-desc">
    <title id="psf-svg-title">Synthetic training frontier: clean cost against worst-condition regret</title>
    <desc id="psf-svg-desc">Zoomed on the tuned arms. Faint line: global shrinkage between the population prior and
    the full personal estimate, where it falls inside the view. Bold line: its efficient part. Lettered points: the tuned
    arms, listed in the table below. Dashed lines: the clean-cost cap and zero regret. Synthetic data only.</desc>
  </svg>
  <div style="overflow-x:auto"><table class="rs-tbl num" id="psf-tbl"><caption>Tuned arms on the synthetic training
    set (B = PPC_T, the E32A candidate; C = CLIP_T, its comparator)</caption>
    <thead><tr><th scope="col">Mark</th><th scope="col">Arm</th><th scope="col">Clean cost</th>
    <th scope="col">Worst regret</th><th scope="col">Parameters</th></tr></thead><tbody></tbody></table></div>
  <ul class="rs-limits">
    <li>The guarantee bounds the extra loss against a fixed reference. It is not an absolute accuracy guarantee, not
    a probability of being right, and not a safety certificate.</li>
    <li>No non-zero correction can help for every outcome: the worst case is always an outcome equal to the reference.</li>
    <li>If the reference itself moves (refit population, new units, another horizon), the budget no longer applies.</li>
    <li>Under contract B, a budget computed on the full mask does not transfer. Declare a per-coordinate radius
    instead.</li>
  </ul>
  <p id="psf-chk" class="check" aria-live="polite">Running&hellip;</p>
</section>
</main>
<footer>
  <p>Theory: expected value of sample information (Raiffa &amp; Schlaifer 1961; Howard 1966). Derivation and proofs:
  <code>final/jury/voi/VOI_MATH.md</code>. No claim is made about brand preference, purchasing, attention or memory.
  Works offline; contains no participant data.</p>
</footer>
<script>
"use strict";
const DATA = /*__DATA__*/null;
const N_GRID = DATA.voi.n_grid, HW = DATA.voi.half_width_sd, DEG = DATA.voi.degraded_factor;

// ---- Decision function: line-for-line mirror of final/jury/voi/voi.py ----
function sigmoid(x){ if (x >= 0) return 1/(1+Math.exp(-x)); const e = Math.exp(x); return e/(1+e); }
function logit(p){ return Math.log(p/(1-p)); }
function risk(p, c){ return Math.min(p, 1-p, c); }
function action(p, c){ if (Math.max(p, 1-p) >= 1-c) return p >= 0.5 ? "predict_A" : "predict_B"; return "abstain"; }
function gaussianExpected(p, s, c){
  if (s <= 0){ const a = action(p, c);
    return {er: risk(p, c), mean: p, acts: {predict_A: +(a === "predict_A"), predict_B: +(a === "predict_B"), abstain: +(a === "abstain")}}; }
  const l0 = logit(p), m = s*s/2; let er = 0, mean = 0; const acts = {predict_A: 0, predict_B: 0, abstain: 0};
  for (const [pw, mu] of [[p, m], [1-p, -m]]){
    const lo = mu - HW*s, hi = mu + HW*s, h = (hi-lo)/(N_GRID-1);
    for (let i = 0; i < N_GRID; i++){
      const lam = lo + i*h, w = ((i === 0 || i === N_GRID-1) ? 0.5 : 1.0)*h;
      const dens = Math.exp(-0.5*((lam-mu)/s)**2)/(s*Math.sqrt(2.0*Math.PI));
      const q = sigmoid(l0 + lam), ww = pw*w*dens;
      er += ww*risk(q, c); mean += ww*q; acts[action(q, c)] += ww;
    }
  }
  return {er, mean, acts};
}
function effectiveS(s, quality){ if (quality === "valid") return s; if (quality === "degraded") return s*DEG; if (quality === "invalid") return 0; throw new Error(quality); }
function decide(p, s, c, k, quality){
  const r0 = risk(p, c), se = effectiveS(s, quality), a0 = action(p, c);
  if (quality === "invalid") return {current_action: a0, current_risk: r0, upper_bound_value: r0, V: 0, acquire: false,
    reason: "measurement_rejected_quality_gate", p_after: {predict_A: +(a0 === "predict_A"), predict_B: +(a0 === "predict_B"), abstain: +(a0 === "abstain")}, effective_s: 0};
  let reason = null, acq = null;
  if (r0 <= k){ reason = "stopping_bound_risk_le_cost"; acq = false; }
  const g = gaussianExpected(p, se, c), v = r0 - g.er;
  if (acq === null){ acq = v > k; reason = acq ? "value_exceeds_cost" : "value_not_above_cost"; }
  return {current_action: a0, current_risk: r0, upper_bound_value: r0, V: v, acquire: acq, reason, p_after: g.acts, effective_s: se};
}

// ---- UI ----
const $ = id => document.getElementById(id);
const NAMES = {predict_A: "Predict A", predict_B: "Predict B", abstain: "Abstain", reject: "Reject measurement"};
const WHY = {
  measurement_rejected_quality_gate: "The quality gate failed, so the measurement is rejected: it carries no usable information and cannot justify any cost. The current decision stands.",
  stopping_bound_risk_le_cost: "Stopping bound: the current risk r(p) is already at or below the cost k. No evidence can be worth more than r(p), so acquisition cannot pay.",
  value_exceeds_cost: "The evidence can move the decision across a boundary often enough that its expected value exceeds its cost.",
  value_not_above_cost: "The evidence rarely changes the decision, so its expected value does not exceed its cost. Uncertainty alone is not value."
};
function fmt(x, d=4){ return (Math.abs(x) < 5e-13 ? 0 : x).toFixed(d); }
function render(){
  const p = +$("p").value, c = +$("c").value, k = +$("k").value, q = $("q").value;
  const srcSel = $("src").value; $("s").disabled = srcSel !== "custom";
  if (srcSel !== "custom") $("s").value = srcSel;
  const s = +$("s").value;
  $("pv").textContent = p.toFixed(2); $("sv").textContent = s.toFixed(2); $("cv").textContent = c.toFixed(2); $("kv").textContent = k.toFixed(3);
  const d = decide(p, s, c, k, q);
  const decName = q === "invalid" ? d.current_action : d.current_action;
  $("dec").className = "big " + decName; $("dec").textContent = NAMES[decName];
  const acqEl = $("acq");
  if (q === "invalid"){ acqEl.className = "verdict rej"; acqEl.textContent = "No: reject measurement"; }
  else { acqEl.className = "verdict " + (d.acquire ? "yes" : "no"); acqEl.textContent = d.acquire ? "Yes, acquire" : "No"; }
  $("why").textContent = WHY[d.reason] + (q === "degraded" ? ` Degraded signal: effective s = ${d.effective_s.toFixed(2)}.` : "");
  $("r0").textContent = fmt(d.current_risk); $("ub").textContent = fmt(d.upper_bound_value); $("vv").textContent = fmt(d.V); $("net").textContent = fmt(d.V - k);
  const bars = $("bars"); bars.innerHTML = "";
  for (const a of ["predict_A", "predict_B", "abstain"]){
    const v = d.p_after[a], row = document.createElement("div"); row.className = "bar";
    row.innerHTML = `<span>${NAMES[a]}</span><span class="track" role="img" aria-label="${NAMES[a]} ${(v*100).toFixed(1)} percent"><span class="fill ${a}" style="display:block;width:${(v*100).toFixed(2)}%"></span></span><span class="num">${(v*100).toFixed(1)}%</span>`;
    bars.appendChild(row);
  }
  drawChart(p, d.effective_s, c, k, q);
}
function drawChart(p0, se, c, k, q){
  const svg = $("chart"), W = 640, H = 270, L = 48, R = 12, T = 12, B = 34;
  const X = x => L + x*(W-L-R), ymax = 0.5, Y = y => T + (1 - y/ymax)*(H-T-B);
  let g = `<title id="chart-title">Value of evidence across prior probabilities</title><desc id="chart-desc">Solid line: expected value V of the selected evidence at each prior probability. Dashed line: the upper bound r(p). Horizontal line: acquisition cost k. Vertical line: the current probability.</desc>`;
  for (const y of [0, .1, .2, .3, .4, .5]) g += `<line x1="${L}" x2="${W-R}" y1="${Y(y)}" y2="${Y(y)}" stroke="#e1e6ea"/><text x="${L-6}" y="${Y(y)+4}" text-anchor="end">${y.toFixed(1)}</text>`;
  for (const x of [0, .25, .5, .75, 1]) g += `<text x="${X(x)}" y="${H-14}" text-anchor="middle">${x.toFixed(2)}</text>`;
  g += `<text x="${(L+W-R)/2}" y="${H-1}" text-anchor="middle">current probability p (A rated higher)</text>`;
  let ub = "", vv = "";
  for (let i = 1; i <= 99; i++){ const p = i/100, r = risk(p, c);
    const v = q === "invalid" ? 0 : r - gaussianExpected(p, se, c).er;
    ub += (i === 1 ? "M" : "L") + X(p).toFixed(1) + " " + Y(r).toFixed(1) + " ";
    vv += (i === 1 ? "M" : "L") + X(p).toFixed(1) + " " + Y(Math.max(v, 0)).toFixed(1) + " "; }
  g += `<path d="${ub}" fill="none" stroke="#5d6672" stroke-width="1.6" stroke-dasharray="5 4"/>`;
  g += `<path d="${vv}" fill="none" stroke="#0b6e5b" stroke-width="2.6"/>`;
  g += `<line x1="${L}" x2="${W-R}" y1="${Y(k)}" y2="${Y(k)}" stroke="#a3261b" stroke-width="1.4"/><text x="${W-R-4}" y="${Y(k)-5}" text-anchor="end" style="fill:#a3261b">cost k</text>`;
  g += `<line x1="${X(p0)}" x2="${X(p0)}" y1="${T}" y2="${H-B}" stroke="#2c46a0" stroke-width="1.4"/>`;
  g += `<text x="${L+6}" y="${T+12}" style="fill:#5d6672">dashed: upper bound r(p)</text><text x="${L+6}" y="${T+27}" style="fill:#0b6e5b">solid: value V of this evidence</text>`;
  svg.innerHTML = g;
}
function renderAccounting(){
  const a = DATA.acct, el = $("acct"), P = x => (100*x).toFixed(2) + "%";
  const sc = 100/a.rev, sk = 100/a.k10;
  el.innerHTML = `<h3 class="hint" style="margin:.4rem 0 0">E27C: physiology (P) versus personal history (T), full population</h3>
  <div class="stack-bar" role="img" aria-label="Reversals ${P(a.rev)}: ${P(a.cor)} correct, ${P(a.inc)} incorrect"><span class="seg-cor" style="width:${(a.cor*sc).toFixed(2)}%"></span><span class="seg-inc" style="width:${(a.inc*sc).toFixed(2)}%"></span></div>
  <p class="legend num">P reverses ${P(a.rev)} of T's orderings: <span style="color:var(--go)">${P(a.cor)} correct</span> + <span style="color:var(--rej)">${P(a.inc)} incorrect</span>. Decision loss at abstention cost ${a.abst}: T ${a.dl.T.toFixed(4)}, P ${a.dl.P.toFixed(4)}, O ${a.dl.O.toFixed(4)}.</p>
  <h3 class="hint" style="margin:.8rem 0 0">E19 stage C (exploratory): calibration slots per session</h3>
  <div class="bars">
   <div class="bar"><span>Fixed K10</span><span class="track"><span class="fill abstain" style="display:block;width:${(a.k10*sk).toFixed(2)}%"></span></span><span class="num">${a.k10.toFixed(2)}</span></div>
   <div class="bar"><span>Adaptive stop</span><span class="track"><span class="fill" style="display:block;background:var(--go);width:${(a.ada*sk).toFixed(2)}%"></span></span><span class="num">${a.ada.toFixed(2)}</span></div>
  </div>
  <p class="legend num">${((1 - a.ada/a.k10)*100).toFixed(2)}% fewer slots. Late interval score adaptive ${a.isc_ada.toFixed(4)} vs FIXED_K5 ${a.isc_k5.toFixed(4)} (K5, not K10); assured width ${a.wr.toFixed(4)}&times; Stage A. Not equal-quality evidence; no global Pareto claim.</p>`;
}
function renderEvidence(){
  const tb = document.querySelector("#ev tbody");
  const ORDER = DATA.class_order;  // explicit: JSON keys are sorted at build time
  const rows = DATA.rows.slice().sort((x, y) => ORDER.indexOf(x.status) - ORDER.indexOf(y.status));
  let last = null;
  for (const r of rows){
    if (!(r.status in DATA.classes)) throw new Error("unknown evidence class " + r.status);
    if (r.status !== last){ const g = document.createElement("tr"); g.className = "grp"; g.innerHTML = `<th colspan="2" scope="colgroup">${DATA.classes[r.status]}</th>`; tb.appendChild(g); last = r.status; }
    const tr = document.createElement("tr"), cls = r.status, lab = r.status.replace("-", " ");
    const src = r.source ? `${DATA.sources[r.source].path}<br>key: ${r.key}<br>sha256 ${DATA.sources[r.source].sha256.slice(0, 16)}&hellip;` : "no source: no result exists";
    tr.innerHTML = `<th scope="row" style="font-weight:400;color:inherit;font-size:.92rem"><strong>${r.id}</strong><br>${r.title}<br><span class="badge ${cls}" style="margin:.35rem 0 0">${lab}</span></th><td><div class="num">${r.value}</div><div class="why" style="font-size:.85rem">${r.scope}</div><div class="src">${src}</div></td>`;
    tb.appendChild(tr);
  }
}
function selfCheck(){
  let ok = 0, bad = 0, maxdev = 0;
  for (const v of DATA.vectors){
    const d = decide(v.p, v.s, v.c, v.k, v.quality);
    const dev = Math.max(Math.abs(d.V - v.V), Math.abs(d.p_after.predict_A - v.p_after_A), Math.abs(d.p_after.abstain - v.p_after_abstain));
    maxdev = Math.max(maxdev, dev);
    if (dev < 1e-9 && d.acquire === v.acquire && d.current_action === v.current_action) ok++; else bad++;
  }
  const el = $("chk");
  el.className = "check " + (bad === 0 ? "pass" : "fail");
  el.textContent = (bad === 0 ? "Pass: " : "Fail: ") + `${ok} of ${DATA.vectors.length} reference vectors reproduced (largest deviation ${maxdev.toExponential(1)}).`;
  window.__selfcheck = {ok, bad, maxdev};
}
// ---- reference-stability mirror:begin (physiotrust/reference_stability.py: estimate, envelope; kinds normal, laplace) ----
function rsSorted(values){ return values.filter(v => Number.isFinite(v)).sort((a, b) => a - b); }
function rsNormal(r, prior, lam){
  const den = r.length + lam;
  if (r.length === 0 || !Number.isFinite(lam) || den <= 0) return prior;
  let s = 0; for (const x of r) s += x - prior;
  return prior + s/den;
}
function rsMedian(r){ const z = r.slice().sort((a, b) => a - b), n = z.length, h = Math.floor(n/2);
  return n % 2 ? z[h] : (z[h-1] + z[h])/2; }
function rsLaplace(r, prior, lam){  // robust_rest_eb.laplace_eb_1d: median of r and n + 1 grid points
  const n = r.length;
  if (n === 0 || !Number.isFinite(lam)) return prior;
  if (lam <= 0) return rsMedian(r);
  const z = r.slice(); for (let k = 0; k <= n; k++) z.push(prior + (n - 2*k)/lam);
  z.sort((a, b) => a - b);
  return z[n];
}
function rsEnvelope(values, budget, prior, lam, kind){
  if (!Number.isInteger(budget) || budget < 0) throw new Error("budget must be a non-negative integer");
  const r = rsSorted(values), n = r.length, D = Math.min(budget, n);
  const f = kind === "laplace" ? rsLaplace : rsNormal;
  const est = f(r, prior, lam), lows = [], ups = [];
  if (kind === "normal"){
    const c = r.map(x => x - prior), lo = [0], hi = [0];  // prefix sums of the smallest / largest j centred values
    for (let j = 0; j < n; j++){ lo.push(lo[j] + c[j]); hi.push(hi[j] + c[n-1-j]); }
    for (let d = 0; d <= D; d++){
      const m = n - d, den = m + lam;
      if (m === 0 || !Number.isFinite(lam) || den <= 0){ lows.push(prior); ups.push(prior); continue; }
      lows.push(prior + lo[m]/den); ups.push(prior + hi[m]/den);
    }
  } else {
    for (let d = 0; d <= D; d++){ lows.push(f(r.slice(0, n-d), prior, lam)); ups.push(f(r.slice(d), prior, lam)); }
  }
  let li = 0, ui = 0;
  for (let d = 1; d <= D; d++){ if (lows[d] < lows[li]) li = d; if (ups[d] > ups[ui]) ui = d; }
  return {n, budget, estimate: est, lower: Math.min(lows[li], est), upper: Math.max(ups[ui], est),
          argmin_d: li, argmax_d: ui, lower_by_d: lows, upper_by_d: ups};
}
// ---- reference-stability mirror:end ----

// ---- Reference stability panel (SYNTHETIC illustration) ----
const RS = DATA.refstab, RS_MAX = 16, RS_W = 640, RS_L = 20, RS_R = 20;
const rs = {values: RS.values.slice(), sel: RS.selected, drag: null, axis: null, shiftMsg: ""};
function rsF(x, d=4){ const v = Math.abs(x) < 5e-13 ? 0 : x; return (v > 0 ? "+" : v < 0 ? "-" : "") + Math.abs(v).toFixed(d); }
function rsParams(){
  const pe = $("rs-prior"), le = $("rs-lam");
  const pOk = pe.value.trim() !== "" && Number.isFinite(+pe.value), lOk = le.value.trim() !== "" && Number.isFinite(+le.value) && +le.value >= 0;
  pe.setAttribute("aria-invalid", String(!pOk)); le.setAttribute("aria-invalid", String(!lOk));
  return {prior: pOk ? +pe.value : RS.prior, lam: lOk ? +le.value : RS.lam, pOk, lOk};
}
function rsRound(v){ return Math.round(v*1e6)/1e6; }
function rsBuildInputs(focusIdx){
  const box = $("rs-vals"); box.innerHTML = "";
  rs.values.forEach((v, i) => {
    const row = document.createElement("div"); row.className = "rs-row";
    row.innerHTML = `<label for="rs-v${i}">r<sub>${i+1}</sub></label><input id="rs-v${i}" type="number" step="0.1" inputmode="decimal" value="${Number.isFinite(v) ? v : ""}" data-i="${i}"><button type="button" class="rs-rm" data-i="${i}" aria-label="Remove value ${i+1}">Remove</button>`;
    box.appendChild(row);
  });
  $("rs-add").disabled = rs.values.length >= RS_MAX;
  if (focusIdx !== undefined){ const el = $("rs-v" + focusIdx) || $("rs-add"); el.focus(); }
}
function rsSyncInputs(){
  rs.values.forEach((v, i) => { const el = $("rs-v" + i); if (el && el !== document.activeElement) el.value = Number.isFinite(v) ? v : ""; });
}
function rsCard(env, prior, n, b, label){
  const mid = (env.lower + env.upper)/2, contains = env.lower <= prior && prior <= env.upper;
  const dl = `<dt>Estimate (no deletion)</dt><dd class="num">${rsF(env.estimate)}</dd>
    <dt>Envelope [L, U], b = ${b}</dt><dd class="num">[${rsF(env.lower)}, ${rsF(env.upper)}]</dd>
    <dt>Width U &minus; L</dt><dd class="num">${(env.upper - env.lower).toFixed(4)}</dd>
    <dt>Midpoint (L + U)/2</dt><dd class="num">${rsF(mid)}</dd>
    <dt>L attained by</dt><dd>${env.argmin_d ? `deleting the ${env.argmin_d} largest` : "no deletion"}</dd>
    <dt>U attained by</dt><dd>${env.argmax_d ? `deleting the ${env.argmax_d} smallest` : "no deletion"}</dd>`;
  let rule, fb;
  if (n === 0){ fb = true; rule = `No valid support value: the ${label} is the prior &pi; = ${rsF(prior)}.`; }
  else if (contains){ fb = true; rule = `Fallback to the population prior &pi; = ${rsF(prior)}: the envelope contains &pi;, so deleting ${b} value${b === 1 ? "" : "s"} could put the ${label} on the other side of the prior.`; }
  else { fb = false; rule = `Keep the estimate ${rsF(env.estimate)}: the envelope excludes &pi; = ${rsF(prior)}, so no deletion of ${b} value${b === 1 ? "" : "s"} moves the ${label} across the prior.`; }
  return {dl, rule, fb};
}
function rsAxis(r, prior, envs){
  const pts = r.concat([prior]); for (const e of envs) pts.push(e.lower, e.upper);
  const lo = Math.min(-1, Math.floor((Math.min(...pts) - 0.5)*2)/2), hi = Math.max(3, Math.ceil((Math.max(...pts) + 0.5)*2)/2);
  return {lo, hi};
}
function rsX(v){ const a = rs.axis; return RS_L + (v - a.lo)/(a.hi - a.lo)*(RS_W - RS_L - RS_R); }
function rsInvX(x){ const a = rs.axis; return a.lo + (x - RS_L)/(RS_W - RS_L - RS_R)*(a.hi - a.lo); }
function rsDraw(prior, env, rob){
  const svg = $("rs-svg"), a = rs.axis, focused = document.activeElement && document.activeElement.classList && document.activeElement.classList.contains("rs-dot") ? +document.activeElement.dataset.i : null;
  const span = a.hi - a.lo, step = span > 10 ? 2 : span > 5 ? 1 : 0.5;
  let g = `<title id="rs-svg-title">Support values, prior and deletion envelopes on one axis</title>`;
  for (let t = Math.ceil(a.lo/step)*step; t <= a.hi + 1e-9; t += step){ const x = rsX(t).toFixed(1);
    g += `<line x1="${x}" x2="${x}" y1="22" y2="182" stroke="#e1e6ea"/><text x="${x}" y="198" text-anchor="middle">${(+t.toFixed(2)).toString()}</text>`; }
  const band = (e, y, h, fill, stroke, name) => {
    const x0 = rsX(e.lower), x1 = rsX(e.upper), xe = rsX(e.estimate);
    return `<rect x="${x0.toFixed(1)}" y="${y}" width="${Math.max(x1 - x0, 1.5).toFixed(1)}" height="${h}" fill="${fill}" stroke="${stroke}"><title>${name} envelope [${rsF(e.lower)}, ${rsF(e.upper)}]</title></rect>`
      + `<line x1="${xe.toFixed(1)}" x2="${xe.toFixed(1)}" y1="${y - 4}" y2="${y + h + 4}" stroke="${stroke}" stroke-width="3"/>`
      + `<text x="${RS_L}" y="${y - 6}" style="fill:${stroke}">${name}: envelope (band) and estimate (bar)</text>`;
  };
  g += band(env, 34, 22, "#dfe5f6", "#2c46a0", "shrinkage estimate");
  g += band(rob, 88, 22, "#f3e6d6", "#8a4f0e", "shrunk median");
  const xp = rsX(prior).toFixed(1);
  g += `<line x1="${xp}" x2="${xp}" y1="22" y2="182" stroke="#a3261b" stroke-width="1.6" stroke-dasharray="5 4"/><text x="${(+xp + 4).toFixed(1)}" y="182" style="fill:#a3261b">prior &#960;</text>`;
  g += `<text x="${RS_L}" y="136">synthetic support values (drag, or focus and use arrow keys)</text>`;
  const order = rs.values.map((v, i) => [v, i]).filter(p => Number.isFinite(p[0])).sort((p, q) => p[0] - q[0]);
  let lastX = -1e9, lane = 0;
  for (const [v, i] of order){
    const x = rsX(v); lane = (x - lastX < 14) ? (lane + 1) % 3 : 0; lastX = x;
    g += `<circle class="rs-dot${i === rs.sel ? " sel" : ""}" data-i="${i}" cx="${x.toFixed(1)}" cy="${158 - lane*9}" r="8" tabindex="0" role="slider" aria-label="Support value ${i+1}" aria-valuemin="${a.lo}" aria-valuemax="${a.hi}" aria-valuenow="${v}" aria-valuetext="Support value ${i+1}: ${v.toFixed(2)}"><title>r${i+1} = ${v.toFixed(2)}</title></circle>`;
  }
  svg.innerHTML = g;
  if (focused !== null){ const el = svg.querySelector(`.rs-dot[data-i="${focused}"]`); if (el) el.focus(); }
}
function rsCompute(){
  const P = rsParams(), r = rsSorted(rs.values), n = r.length, bEl = $("rs-b");
  bEl.max = String(n); if (+bEl.value > n) bEl.value = String(n);
  const b = Math.min(+bEl.value, n);
  return {P, r, n, b, env: rsEnvelope(rs.values, b, P.prior, P.lam, "normal"), rob: rsEnvelope(rs.values, b, P.prior, P.lam, "laplace")};
}
function rsRender(){
  const {P, r, n, b, env, rob} = rsCompute();
  $("rs-bv").textContent = `${b} of ${n}`;
  let s = 0; for (const x of r) s += x - P.prior;
  $("rs-formula").innerHTML = `Estimate b&#770; = &pi; + &Sigma;(r &minus; &pi;) / (n + &lambda;) = ${rsF(P.prior, 2)} + (${rsF(s)}) / (${n} + ${P.lam}) = <strong>${rsF(env.estimate)}</strong>`
    + (n === 0 ? " (zero valid values: the estimate is the prior)" : "")
    + (P.pOk && P.lOk ? "" : ` <span style="color:var(--rej)">(invalid prior or &lambda; field: using ${P.pOk ? "" : "&pi; = " + RS.prior + " "}${P.lOk ? "" : "&lambda; = " + RS.lam})</span>`);
  const cm = rsCard(env, P.prior, n, b, "correction"), cr = rsCard(rob, P.prior, n, b, "shrunk median");
  $("rs-main").innerHTML = cm.dl; $("rs-rob").innerHTML = cr.dl;
  $("rs-rule-main").innerHTML = cm.rule; $("rs-rule-main").className = "rs-rule" + (cm.fb ? " fallback" : "");
  $("rs-rule-rob").innerHTML = cr.rule; $("rs-rule-rob").className = "rs-rule" + (cr.fb ? " fallback" : "");
  $("rs-shiftmsg").textContent = rs.shiftMsg;
  rs.values.forEach((v, i) => { const el = $("rs-v" + i); if (el) el.setAttribute("aria-invalid", String(!Number.isFinite(v))); });
  if (rs.drag === null) rs.axis = rsAxis(r, P.prior, [env, rob]);
  rsDraw(P.prior, env, rob);
}
function rsSet(i, v){ rs.values[i] = rsRound(Math.min(Math.max(v, rs.axis.lo), rs.axis.hi)); rs.sel = i; rs.shiftMsg = ""; rsSyncInputs(); rsRender(); }
function rsSvgValue(e){ const box = $("rs-svg").getBoundingClientRect(); return Math.round(rsInvX((e.clientX - box.left)/box.width*RS_W)*20)/20; }
function rsInit(){
  rsBuildInputs();
  $("rs-fn").textContent = RS.function;
  $("rs-vals").addEventListener("input", e => { const i = +e.target.dataset.i; if (!Number.isInteger(i)) return;
    const t = e.target.value.trim(); rs.values[i] = t === "" ? NaN : +t; rs.sel = i; rs.shiftMsg = ""; rsRender(); });
  $("rs-vals").addEventListener("click", e => { const bt = e.target.closest(".rs-rm"); if (!bt) return;
    const i = +bt.dataset.i; rs.values.splice(i, 1); rs.sel = Math.min(rs.sel, rs.values.length - 1); rs.shiftMsg = "";
    rsBuildInputs(Math.min(i, rs.values.length - 1)); rsRender(); });
  $("rs-add").addEventListener("click", () => { if (rs.values.length >= RS_MAX) return; rs.values.push(0); rs.sel = rs.values.length - 1; rs.shiftMsg = "";
    rsBuildInputs(rs.values.length - 1); rsRender(); });
  for (const id of ["rs-prior", "rs-lam", "rs-b"]) $(id).addEventListener("input", () => { rs.shiftMsg = ""; rsRender(); });
  $("rs-shift").addEventListener("click", () => {
    const before = rsCompute();
    rs.values = rs.values.map(v => Number.isFinite(v) ? rsRound(v + 1) : v);
    const after = rsCompute(), wb = before.env.upper - before.env.lower, wa = after.env.upper - after.env.lower;
    rs.shiftMsg = `Coherent shift +1 applied to all ${after.n} values. The estimate moved by ${rsF(after.env.estimate - before.env.estimate)} `
      + `(n/(n + lambda) = ${(after.n/(after.n + after.P.lam)).toFixed(4)}), but the envelope width at b = ${after.b} went from ${wb.toFixed(4)} to `
      + `${wa.toFixed(4)} (change ${rsF(wa - wb)}). For each deletion count d the width U_d - L_d is unchanged, but the lower and upper ends `
      + `can sit at different deletion counts, which move by different amounts (n'/(n' + lambda)), so the total width can change. `
      + `Either way, a support-only statistic cannot tell a sensor offset from a genuine change of level.`;
    rsSyncInputs(); rsRender(); });
  $("rs-reset").addEventListener("click", () => { rs.values = RS.values.slice(); rs.sel = RS.selected; rs.shiftMsg = "";
    $("rs-prior").value = String(RS.prior); $("rs-lam").value = String(RS.lam); $("rs-b").max = String(RS.values.length); $("rs-b").value = String(RS.b);
    rsBuildInputs(); rsRender(); });
  const svg = $("rs-svg");
  svg.addEventListener("pointerdown", e => {
    const dot = e.target.closest(".rs-dot");
    if (dot) rs.sel = +dot.dataset.i; else if (!Number.isFinite(rs.values[rs.sel])) return;
    if (rs.sel < 0 || rs.sel >= rs.values.length) return;
    rs.drag = rs.sel; svg.setPointerCapture(e.pointerId); e.preventDefault();
    rsSet(rs.drag, rsSvgValue(e));
    const el = svg.querySelector(`.rs-dot[data-i="${rs.drag}"]`); if (el) el.focus();
  });
  svg.addEventListener("pointermove", e => { if (rs.drag !== null) rsSet(rs.drag, rsSvgValue(e)); });
  const end = () => { if (rs.drag !== null){ rs.drag = null; rsRender(); } };
  svg.addEventListener("pointerup", end); svg.addEventListener("pointercancel", end);
  svg.addEventListener("keydown", e => {
    const dot = e.target.closest(".rs-dot"); if (!dot) return;
    const i = +dot.dataset.i, st = e.shiftKey ? 0.5 : 0.1;
    const delta = {ArrowRight: st, ArrowUp: st, ArrowLeft: -st, ArrowDown: -st}[e.key];
    if (delta === undefined) return;
    e.preventDefault(); rsSet(i, rs.values[i] + delta);
  });
  rsRender(); rsSelfCheck();
}
function rsSelfCheck(){
  const tb = document.querySelector("#rs-tbl tbody"); let ok = 0, bad = 0, maxdev = 0;
  for (const row of RS.python){
    const e = rsEnvelope(RS.values, row.b, RS.prior, RS.lam, "normal");
    const dev = Math.max(Math.abs(e.lower - row.lower), Math.abs(e.upper - row.upper));
    maxdev = Math.max(maxdev, dev);
    if (dev < 1e-12 && e.argmin_d === row.argmin_d && e.argmax_d === row.argmax_d) ok++; else bad++;
    const tr = document.createElement("tr");
    tr.innerHTML = `<td>${row.b}</td><td>${rsF(row.lower, 6)}</td><td>${rsF(row.upper, 6)}</td><td>${rsF(e.lower, 6)}</td><td>${rsF(e.upper, 6)}</td><td>${dev.toExponential(1)}</td>`;
    tb.appendChild(tr);
  }
  const el = $("rs-chk");
  el.className = "check " + (bad === 0 ? "pass" : "fail");
  el.textContent = (bad === 0 ? "Pass: " : "Fail: ") + `${ok} of ${RS.python.length} envelopes from physiotrust/reference_stability.py reproduced for the default synthetic example (largest deviation ${maxdev.toExponential(1)}).`;
  window.__rscheck = {ok, bad, maxdev};
}

for (const id of ["p", "s", "c", "k", "q", "src"]) $(id).addEventListener("input", render);

// ---------------------------------------------------------------- ambiguity panel (measured E30C aggregates)
const AMB = DATA.amb;
function ambRender(){
  const e = $("amb-cond").value, p = +$("amb-p").value;
  $("amb-pv").textContent = (100 * p).toFixed(0) + "%";
  const risk = a => (1 - p) * AMB.mae[a].CLEAN + p * AMB.mae[a][e];
  const best = Math.min(...AMB.arms.map(risk));
  const order = AMB.arms.slice().sort((a, b) => risk(a) - risk(b));
  $("amb-tbl").querySelector("tbody").innerHTML = order.map(a => `<tr${risk(a) === best ? ' class="best"' : ""}><th scope="row">${a}</th>`
    + `<td>${AMB.mae[a].CLEAN.toFixed(4)}</td><td>${AMB.mae[a][e].toFixed(4)}</td><td>${risk(a).toFixed(4)}</td>`
    + `<td>${(risk(a) - best).toFixed(4)}</td><td>${AMB.max_regret[a].toFixed(4)}</td><td>${AMB.worst_mae[a].toFixed(4)}</td></tr>`).join("");
  const P = AMB.mae.PERSONAL, F = AMB.mae.FIXED_SHRINK, c = F.CLEAN - P.CLEAN, g = P[e] - F[e];
  $("amb-best").textContent = `Lowest mixture risk at ${(100 * p).toFixed(0)}% ${e}: ${order[0]}. `
    + (c > 0 && g > 0 ? `Fixed shrinkage beats the operational rule above ${(100 * c / (c + g)).toFixed(1)}% ${e} (break-even c/(c+g)).` : "");
}
function ambCounterexample(){
  const est = (n, lam, a) => n > 0 ? n * a / (n + lam) : 0;       // normal rule, prior 0, constant support a
  const w = a => Math.max(est(5, 5, a), est(4, 5, a)) - Math.min(est(5, 5, a), est(4, 5, a));
  $("amb-cxmsg").textContent = `Width before ${w(0).toFixed(4)}, after ${w(1).toFixed(4)} (= 1/18): full estimate ${est(5, 5, 1).toFixed(4)}, `
    + `one deletion ${est(4, 5, 1).toFixed(4)}. The support is perfectly consistent, yet the fixed-prior envelope widened; `
    + `and the same data would arise from a genuine level change of +1. Sensitivity is not identification.`;
}
function ambInit(){ $("amb-cond").addEventListener("change", ambRender); $("amb-p").addEventListener("input", ambRender);
  $("amb-cx").addEventListener("click", ambCounterexample); ambRender(); }
// ---------------------------------------------------------------- personalization safety frontier (synthetic)
const PSF = DATA.psf;
const PSF_MOD = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3];
const PSF_REF = [0.2, -0.1, 0.0, 0.3, -0.2, 0.1, 0.4, 0.0, -0.3, 0.1];
const PSF_D = [0.9, -0.4, 0.2, 0.6, -0.3, 0.5, 1.2, -0.1, 0.3, -0.7];
function psfWeights(mask){
  const mods = [0, 1, 2, 3].filter(m => PSF_MOD.some((mm, j) => mm === m && mask[j]));
  return PSF_MOD.map((m, j) => {
    if (!mask[j] || !mods.includes(m)) return 0;
    const n = PSF_MOD.filter((mm, k) => mm === m && mask[k]).length;
    return 1 / (mods.length * n);
  });
}
const psfLoss = (y, yh, a) => a.reduce((s, w, j) => s + w * Math.abs(y[j] - yh[j]), 0);
const psfClip = (d, r) => d.map(x => Math.max(-r, Math.min(r, x)));
function psfMask(k){
  if (k === "eda1") return PSF_MOD.map((m, j) => j === 6);
  if (k === "noeeg") return PSF_MOD.map(m => m !== 0);
  return PSF_MOD.map(() => true);
}
function psfRender(){
  const r = +$("psf-r").value, con = $("psf-contract").value, out = $("psf-out").value;
  $("psf-rv").textContent = r.toFixed(2);
  $("psf-mask").disabled = con === "A";
  const mask = con === "A" ? PSF_MOD.map(() => true) : psfMask($("psf-mask").value);
  const a = psfWeights(mask), aFull = psfWeights(PSF_MOD.map(() => true));
  const d = psfClip(PSF_D, r), yP = PSF_REF.map((v, j) => v + d[j]);
  const full = d.reduce((s, x, j) => s + aFull[j] * Math.abs(x), 0);
  const bound = con === "A" ? full : Math.max(0, ...d.map((x, j) => mask[j] ? Math.abs(x) : 0));
  let y, base = PSF_REF, pred = yP, anchor = false;
  if (out === "worst") y = PSF_REF.slice();
  else if (out === "best") y = yP.slice();
  else { anchor = true; y = PSF_REF.slice(); pred = yP.map(v => v + 1); }
  let ex = psfLoss(y, pred, a) - psfLoss(y, base, a);
  if (Math.abs(ex - bound) < 1e-9) ex = bound;            // equal up to float noise: show one value
  if (Math.abs(ex + bound) < 1e-9) ex = -bound;
  $("psf-bound").textContent = bound.toFixed(4);
  $("psf-ex").textContent = ex.toFixed(4);
  $("psf-full").textContent = full.toFixed(4);
  const holds = ex <= bound + 1e-12;
  const v = $("psf-verdict");
  v.className = "psf-verdict " + (holds && !anchor ? "hold" : "broken");
  v.textContent = anchor ? "The guarantee does not apply: the reference moved."
    : (holds ? "Within the guarantee." : "Outside the guarantee.");
  let why = "";
  if (anchor) why = `Extra loss ${ex.toFixed(3)} exceeds the budget ${bound.toFixed(3)}: the budget only limits the correction, not an error in the reference itself.`;
  else if (Math.abs(Math.abs(ex) - bound) > 1e-9) why = (out === "worst" ? "Every unit of correction is pure loss here, " : "The personal prediction gains everything it can here, ")
    + `but contract B's guarantee (${bound.toFixed(3)}) is the largest correction over the observed coordinates, so that it covers every possible mask. This mask spreads the weight, so the realised ${out === "worst" ? "loss" : "gain"} is smaller.`;
  else if (out === "worst") why = "The outcome equals the reference, so every unit of correction is pure loss: this attains the bound (T2).";
  else why = "The outcome lies past the correction, so the personal prediction gains exactly the budget (T2).";
  if (con === "B" && bound > full + 1e-12) why += ` Under the observed mask the guarantee is ${(bound / full).toFixed(1)} times the full-mask budget (T6).`;
  $("psf-why").textContent = why;
}
function psfChart(){
  const svg = $("psf-svg"), W = 640, H = 300, L = 70, R = 20, T = 20, B = 46;
  const MARK = {SHRINK_T: "S", CLIP_T: "C", MOD_T: "M", PP_T: "P", PPC_T: "B"};
  const arms = Object.entries(PSF.arms);
  const ax = arms.map(([, v]) => v[0]).concat([PSF.cap]), ay = arms.map(([, v]) => v[1]).concat([0]);
  const padx = (Math.max(...ax) - Math.min(...ax)) * 0.25 || 0.01, pady = (Math.max(...ay) - Math.min(...ay)) * 0.25 || 0.01;
  const x0 = Math.min(...ax) - padx, x1 = Math.max(...ax) + padx, y0 = Math.min(...ay) - pady, y1 = Math.max(...ay) + pady;
  const inside = c => c[0] >= x0 && c[0] <= x1 && c[1] >= y0 && c[1] <= y1;
  const X = x => L + (x - x0) / (x1 - x0) * (W - L - R), Y = y => H - B - (y - y0) / (y1 - y0) * (H - T - B);
  const path = arr => arr.filter(inside).map((c, i) => `${i ? "L" : "M"}${X(c[0]).toFixed(1)},${Y(c[1]).toFixed(1)}`).join("");
  const NS = "http://www.w3.org/2000/svg";
  const add = (tag, attrs, text) => { const e = document.createElementNS(NS, tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]); if (text) e.textContent = text; svg.appendChild(e); return e; };
  add("path", {d: path(PSF.curve), class: "curve"});
  add("path", {d: path(PSF.frontier), class: "front"});
  add("line", {x1: X(PSF.cap), x2: X(PSF.cap), y1: T, y2: H - B, class: "cap"});
  add("text", {x: X(PSF.cap) + 6, y: T + 16, "font-size": 18}, "clean cap");
  add("line", {x1: L, x2: W - R, y1: Y(0), y2: Y(0), class: "cap"});
  add("text", {x: L + 4, y: Y(0) - 6, "font-size": 16}, "regret 0");
  arms.forEach(([n, v], i) => {
    add("circle", {cx: X(v[0]), cy: Y(v[1]), r: 7});
    add("text", {x: X(v[0]) + (i % 2 ? -26 : 10), y: Y(v[1]) + (i % 2 ? 22 : -10), "font-size": 22, "font-weight": 700}, MARK[n]);
  });
  add("text", {x: L, y: H - 12, "font-size": 18}, "training clean cost → (lower is better)");
  add("text", {x: 4, y: T + 4, "font-size": 18}, "worst regret");
  $("psf-tbl").querySelector("tbody").innerHTML = arms.map(([n, v]) =>
    `<tr><th scope="row">${MARK[n]}</th><td>${n}</td><td>${v[0].toFixed(4)}</td><td>${v[1].toFixed(4)}</td><td>${v[2]}</td></tr>`).join("");
}
function psfSelfCheck(){
  let ok = 0, bad = 0, seed = 7;
  const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  for (let t = 0; t < 400; t++) {
    const r = rnd() * 1.5, d = psfClip(PSF_D.map(x => x * (0.5 + rnd())), r);
    const mask = PSF_MOD.map(() => rnd() < 0.6); if (!mask.some(Boolean)) mask[0] = true;
    const a = psfWeights(mask), y = PSF_REF.map(v => v + (rnd() - 0.5) * 6);
    const ex = psfLoss(y, PSF_REF.map((v, j) => v + d[j]), a) - psfLoss(y, PSF_REF, a);
    const bB = Math.max(...d.map((x, j) => mask[j] ? Math.abs(x) : 0)), bA = d.reduce((s, x, j) => s + a[j] * Math.abs(x), 0);
    (ex <= bA + 1e-12 && bA <= bB + 1e-12 && bB <= r + 1e-12) ? ok++ : bad++;
  }
  const one = psfWeights(psfMask("eda1")), fullw = psfWeights(PSF_MOD.map(() => true));
  const ratio = one[6] / fullw[6];
  if (Math.abs(ratio - 8) > 1e-12) bad++;
  const el = $("psf-chk");
  el.className = "check " + (bad === 0 ? "pass" : "fail");
  el.textContent = (bad === 0 ? "Pass: " : "Fail: ") + `${ok} random outcomes and masks stay within their guarantees; one observed EDA coordinate carries ${ratio} times its full-mask weight.`;
  window.__psfcheck = {ok, bad, ratio};
}
function psfInit(){ for (const id of ["psf-r", "psf-contract", "psf-mask", "psf-out"]) $(id).addEventListener("input", psfRender);
  psfRender(); psfChart(); psfSelfCheck(); }
renderAccounting(); renderEvidence(); render(); selfCheck(); rsInit(); ambInit(); psfInit();
</script>
</body>
</html>
"""

if __name__ == "__main__":
    print(build())
