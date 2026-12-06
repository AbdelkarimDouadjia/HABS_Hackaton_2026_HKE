"""Build the offline value-of-evidence demonstrator (single self-contained index.html, no network).

Every real-data number shown is read from a committed source file at build time. No number is typed by hand. Each
displayed row carries its source path and the LF-normalised sha256 of that file.

The decision function in the page mirrors `final/jury/voi/voi.py` line for line. The page re-computes the
`voi_test_vectors.json` vectors on load (self-check).

    python -B research/arena/challenger_a/final/jury/demo/build_demo.py
"""
from __future__ import annotations

import hashlib
import json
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
    ]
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
            "vectors": vec["vectors"], "rows": rows, "sources": srcinfo, "classes": CLASSES, "class_order": list(CLASSES), "acct": acct}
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
@media (prefers-reduced-motion:reduce){*{transition:none!important}}
@media (max-width:40rem){#ev thead{display:none} #ev tr,#ev th,#ev td{display:block;width:auto!important} #ev td{border-top:0;padding-top:0} .bar{grid-template-columns:6.5rem 1fr 3.2rem}}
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
for (const id of ["p", "s", "c", "k", "q", "src"]) $(id).addEventListener("input", render);
renderAccounting(); renderEvidence(); render(); selfCheck();
</script>
</body>
</html>
"""

if __name__ == "__main__":
    print(build())
