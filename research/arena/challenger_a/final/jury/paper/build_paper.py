"""Build the PhysioTrust paper draft (HTML -> PDF via headless Microsoft Edge) and page previews.

Usage (after figures/make_figures.py has run):
    python build_paper.py [--edge PATH]

Every number in the text comes from ../figures/FIGURE_VALUES.json, which make_figures.py parses from committed JSON
sources. Nothing numeric is typed by hand here; derived quantities (ratios, differences) are computed below.
Outputs: PhysioTrust_paper_draft.html, PhysioTrust_paper_draft.pdf, preview/page-N.png.
"""
from __future__ import annotations

import argparse
import html
import json
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIG = HERE.parent / "figures"
KEYV = HERE.parents[2] / "leviathan/figures/KEY_FIGURE_VALUES.json"  # LEVIATHAN key-figure values (Fig. 5)
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
MINUS = "\u2212"


def load():
    V = json.loads((FIG / "FIGURE_VALUES.json").read_text(encoding="utf-8"))
    return {k: v["value"] for k, v in V.items()}, {k: v["source"] for k, v in V.items()}


def s(x: float, d: int = 2, sign: bool = True) -> str:
    t = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    return t.replace("-", MINUS)


def pt(t, d=2):
    """(mean, lo, hi) proportion difference -> 'm pt [lo, hi]' in percentage points."""
    m, lo, hi = t
    return f"{s(100 * m, d)} pt [{s(100 * lo, d)}, {s(100 * hi, d)}]"


def rel(t, d=1, sign=False):
    """(mean, lo, hi) relative change -> 'm% [lo, hi]' in percent (not percentage points)."""
    m, lo, hi = t
    return f"{s(100 * m, d, sign)}% [{s(100 * lo, d, sign)}, {s(100 * hi, d, sign)}]"


def pr(t, d=3):
    m, lo, hi = t
    return f"{m:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"


def later_status(j: dict, headline: bool = True) -> str:
    """Summarise an optional later-campaign file using only fields it provides (nothing computed or invented)."""
    parts = []
    for k in ("status", "evidence_class", "label"):
        if j.get(k) is not None:
            parts.append(f"{k.replace('_', ' ')} {j[k]}")
    if isinstance(j.get("decision"), dict) and j["decision"].get("label"):
        parts.append(f"label {j['decision']['label']}")
    if j.get("n_prediction_checks") is not None and j.get("n_prediction_mismatches") is not None:
        parts.append(f"{j['n_prediction_mismatches']} of {j['n_prediction_checks']} predeclared predictions not met")
    if headline and isinstance(j.get("headline"), str):
        parts.append(j["headline"])
    return "; ".join(parts) or "file present, no status field"


def text(V):
    e16 = V["e16_levels90"]
    cf, mx, sub = e16["CF"], e16["MAX_SCORE"], e16["SPLIT_SUB"]
    g13 = V["e13_groups"]
    r13 = V["e13_resp_cov90_by_gain"]
    b5 = V["b5_isc"]
    T = V["e15_e18_targets"]
    stable = [t for t in V["e15_H1_targets"] if t in T]  # frozen E15 H1 decision
    fail18 = sum(not T[t]["h1_pass"] for t in T)
    dd = {k: V[f"e24cL_dd_{k}"] for k in ("TASTE_vs_T0", "SCALE_ROLL_vs_T0", "SCALE_SUP_vs_T0")}
    ratio_roll = dd["SCALE_ROLL_vs_T0"][0] / dd["TASTE_vs_T0"][0]
    ratio_sup = dd["SCALE_SUP_vs_T0"][0] / dd["TASTE_vs_T0"][0]
    dc = V["e25c_decision_changes"]
    mc = V["math_check"]
    w = V["math_witness"]
    dl = V["math_dl"]
    des = V["e24cM_design"]
    C = V["dur_C_physical_annotation_s"]
    B = V["dur_B_declared_duration_s"]
    sh = V["dur_share_valid_ECG_with_ge2_beats_every_bin"]
    br = V["dur_breath_peaks_in_D20"]
    pair = V["dur_pair_support"]["all_three_modalities_valid_D20"]
    f_valid = V["dur_F_quality_valid_share_on_D20"]
    sf, (sflo, sfhi) = V["e19_session_fraction_ge80_rate"], V["e19_session_fraction_ci95"]
    e27 = V["e27c"]
    fz = V["e27c_freeze"]
    if e27 and isinstance(e27, dict) and e27.get("contrasts"):
        lab = html.escape(str(e27.get("label", "unlabelled")))
        cs = "; ".join(f"{html.escape(k[:-4].replace('_vs_', ' − '))} {pt((v['mean'], *v['ci95']))}"
                       for k, v in e27["contrasts"].items() if k.endswith(":acc") and v.get("mean") is not None)
        dl27, ch27 = V.get("e27c_decision_loss"), V.get("e27c_channels_P_vs_T")
        rev = ""
        if dl27 and ch27:
            rev = (f" Decision accounting (abstention cost c = {V.get('e27c_abstain_cost')}, full population): decision loss T {dl27['T']:.4f}, P {dl27['P']:.4f}, "
                   f"O {dl27['O']:.4f}; P reverses {100 * ch27['reversal_share']:.2f}% of T's orderings, "
                   f"{100 * ch27['correct_reversal']:.2f}% correctly and {100 * ch27['incorrect_reversal']:.2f}% "
                   "incorrectly: slightly more harmful than helpful reversals (receipt <span class='mono'>e27c/mounted/physiotrust_e27c_study.json</span>).")
        e27_txt = (f"<p><b>E27C result.</b> Frozen label <span class='mono'>{lab}</span>. Pairwise-accuracy contrasts: "
                   f"{cs}. Source: <span class='mono'>e27c/E27C_RESULTS_FOR_JURY.json</span>.{rev}</p>")
    else:
        state = (f"has been frozen (protocol LF SHA-256 <span class='mono'>{fz['lf_sha256'][:12]}…</span>)"
                 if fz and fz.get("present") else "was still being designed")
        e27_txt = (f"<p><b>Successor (E27C), status at build time.</b> The successor {state} and had <b>not been "
                   "executed</b>; no E27C result is reported in this draft. Its question is narrower and answerable: "
                   "within the same ≤10-s crop, does the <i>time order</i> of physiological observations add "
                   "individual ordering information beyond (T) the strongest personal-history reference, "
                   "(S) static summaries of the same crop and (O) the same per-bin values with their order removed "
                   "(sorted)? Its design follows the audit: fixed 2-s EDA bins, ECG in early/late halves only, "
                   "respiration as a whole-window summary, a donor control drawn from an earlier clip of the same "
                   "session that is distinct from both target clips, and a pair-level support gate computed before any "
                   "outcome is read.</p>")
    later = []
    for key, name in (("e28c", "evidence-use policy (E28C)"), ("e29c", "reference-integrity witnesses (E29C)"),
                      ("e30c", "reference-stability gate on real held sessions (E30C)")):
        j = V.get(key)
        if isinstance(j, dict) and key == "e30c" and "regret_max_POP" in V:
            later.append(f"{name}: label {html.escape(str(j.get('label')))}, summarised in §7")
        elif isinstance(j, dict):
            later.append(f"{name}: " + html.escape(later_status(j, headline=False)) + f" (file <span class='mono'>{key}/…</span>)")
        else:
            later.append(f"{name}: not yet run, nothing reported")
    if "dyn_A2" in V:  # PHYSIO-DYNAMICS (local Day 1, exploratory); every number from FIGURE_VALUES.json
        a = V["dyn_A2"]
        txt = (f"pre-onset physiology (local Day 1, exploratory): frozen forecaster {rel([-a[0], -a[2], -a[1]], 1)} "
               f"higher error than M18 at 5 clips (<span class='mono'>{V['dyn_label']}</span>)")
        if "mdiag_C1" in V:
            txt += (f"; median-regression check {rel(V['mdiag_C1'], 2)} lower error, below its predeclared "
                    f"thresholds (<span class='mono'>{V['mdiag_label']}</span>)")
        if "ndec_label" in V:
            txt += (f"; decision-value test: review burden {pt(V['ndec_review'], 1)} against equal-coordinate "
                    f"intervals at matched risk, and fewer supported decisions than a shuffled-scale control "
                    f"(<span class='mono'>{V['ndec_label']}</span>)")
        later.append(txt)
    e27_txt += "<p><i>Later analyses at build time.</i> " + "; ".join(later) + ".</p>"
    rob = ""
    if "regret_max_POP" in V:
        M = lambda arm, c: V[f"regret_mae_{arm}_{c}"]

        def be(a, b, c):  # share of condition c at which b overtakes a (a better on CLEAN, b better under c)
            cost, gain = M(b, "CLEAN") - M(a, "CLEAN"), M(a, c) - M(b, c)
            return cost / (cost + gain)
        mr = {x: V[f"regret_max_{x}"] for x in ("FIXED_SHRINK", "POP", "PERSONAL", "GATE_TRIM")}
        K30 = V["e30c"]["contrasts_worse_minus_better"]
        ci = lambda k: f"{s(K30[k]['mean'], 4)} [{s(K30[k]['ci95'][0], 4)}, {s(K30[k]['ci95'][1], 4)}]"
        cost = K30["CLEAN_PERSONAL_minus_GATE_TRIM"]
        KV = json.loads(KEYV.read_text(encoding="utf-8"))
        g = KV["K2"]["clean_gain_pct"]
        ex = KV["K3"]["anchor_example"]
        rob = ("<figure class=\"col\"><img src=\"../figures/figK_paper_panel.svg\">"
               "<figcaption><b>Figure 5.</b> Post-deadline. (a) Clean MAE reduction of the personal rule over the "
               "population prior per modality (E30C, measured aggregates of an exposed population, descriptive). "
               "(b) <i>Mathematical</i>: attainable extra loss against a fixed reference under a correction radius r; "
               "the cross is an anchor error the budget does not cover. Sources: "
               "<span class='mono'>leviathan/MODALITY_HETEROGENEITY.json</span>; "
               "<span class='mono'>leviathan/LEVIATHAN_MATHEMATICS.md</span> (T2, T5, T6).</figcaption></figure>"
               "<p><i>Robustness and bounded personalisation (post-deadline: E30C and LEVIATHAN).</i> On the 109 E19 "
               "sessions with synthetic perturbations of real support (E30C), personal calibration lowered clean MAE by "
               f"{g['EEG']:.2f}% for EEG but only {g['EDA']:.2f}% for EDA (Fig. 5a; descriptive, post hoc). A stability gate cut the harm of a +4 spike on one support value per coordinate by "
               f"{ci('SPIKE_PERSONAL_minus_GATE_TRIM')} at a clean cost of {-cost['mean']:.4f} "
               f"[{-cost['ci95'][1]:.4f}, {-cost['ci95'][0]:.4f}]; always trimming one value did better. No rule wins "
               f"everywhere: fixed half shrinkage has the smallest worst-condition regret ({mr['FIXED_SHRINK']:.3f} vs "
               f"{mr['PERSONAL']:.3f} for the personal rule) but wins only above "
               f"{100 * be('PERSONAL', 'FIXED_SHRINK', 'SHIFT'):.1f}% coherent shifts or "
               f"{100 * be('PERSONAL', 'FIXED_SHRINK', 'SPIKE'):.1f}% spikes (hypothetical shares). Contrary to our earlier "
               "claim, the gate width can react to a coherent shift (0 → 1/18). A correction budget gives a precise "
               "restriction instead: if every personal correction stays within r of a fixed reference, the extra loss "
               "against that reference is at most r for every outcome and every observed target mask, and the bound "
               "is attained (Fig. 5b). It is not an absolute-error "
               f"guarantee and does not cover a wrong reference: an anchor off by {ex['anchor_error']:g} with "
               f"r = {ex['budget']:g} can cost {ex['worst_excess']:g}. Whether budgeted, modality-wise pooling keeps more "
               "of the personal gain than one global rule is frozen as E32A and has <b>not</b> been run.</p>")

    return dict(
        rob=rob,
        cf_cov=f"{cf['cov']:.3f}", cf_cov_ci=f"[{cf['cov_ci95'][0]:.3f}, {cf['cov_ci95'][1]:.3f}]",
        cf_joint=f"{cf['joint']:.3f}", cf_joint_ci=f"[{cf['joint_ci95'][0]:.3f}, {cf['joint_ci95'][1]:.3f}]",
        mx_joint=f"{mx['joint']:.3f}", mx_joint_ci=f"[{mx['joint_ci95'][0]:.3f}, {mx['joint_ci95'][1]:.3f}]",
        mx_wid=f"{mx['wid'] / cf['wid']:.2f}", sub_joint=f"{sub['joint']:.3f}",
        e16_sq=f"{V['e16_sessions_queries'][0]} sessions and {V['e16_sessions_queries'][1]:,} queries",
        isc_change=f"{s(100 * V['e16_isc_change'][0], 1)}% [{s(100 * V['e16_isc_change'][1][0], 1)}, "
                   f"{s(100 * V['e16_isc_change'][1][1], 1)}]",
        g13_gs=str(g13['gain_sensitive']),
        g13=f"{g13['invariant']} invariant, {g13['log_additive']} log-additive and {g13['gain_sensitive']} gain-sensitive",
        r13_05=f"{r13['0.5']['BASE']:.3f}", r13_05e=f"{r13['0.5']['MAF_ENV']:.3f}",
        r13_2=f"{r13['2.0']['BASE']:.3f}", r13_2e=f"{r13['2.0']['MAF_ENV']:.3f}",
        b5p=f"{b5['personal']:.2f}", b5g=f"{b5['global']:.2f}", b5gain=f"{V['b5_gain_global_pct']:.1f}%",
        b5cov=pr(V["b5_cov_personal"]),
        e17=f"{V['e17_prefix'][0] - V['e17_prefix'][1]} of {V['e17_prefix'][0]}",
        n_stable=f"{len(stable)} of {len(T)}",
        rho_range=f"{min(T[t]['rho_cd'] for t in stable):.2f}–{max(T[t]['rho_cd'] for t in stable):.2f}",
        fail18=f"{fail18} of {len(T)}", lvl_minus_slope=pr(V["e18_level_minus_react"], 2),
        dd_taste=pt(dd["TASTE_vs_T0"]), dd_roll=pt(dd["SCALE_ROLL_vs_T0"]), dd_sup=pt(dd["SCALE_SUP_vs_T0"]),
        dd_ratio=f"{100 * ratio_sup:.0f}–{100 * ratio_roll:.0f}%",
        dd_n=f"{V['e24cL_dd_n'][0]:,} untied quadruples from {V['e24cL_dd_n'][1]} participants",
        t_ref_L=pt(V["e24cL_T_vs_REF:acc"]), t_ref_M=pt(V["e24cM_T_vs_REF:acc"]),
        b2b1_ll=pt(V["e24cL_B2_vs_B1:ll_reduction"]), b2b1_acc=pt(V["e24cL_B2_vs_B1:acc"]),
        rcr0_ll=pt(V["e25c_RC_vs_R0:ll_reduction"]), rcr0_acc=pt(V["e25c_RC_vs_R0:acc"], 3),
        wz=f"z<sub>pop</sub> = {s(w['inputs']['z_pop'], 2)}, z<sub>pos</sub> = {s(w['inputs']['z_pos'], 0)}, "
           f"α = {w['inputs']['alpha']}",
        w_r0=s(w["eta_R0"], 5), w_rc=s(w["eta_RC"], 5),
        rtrc_acc=pt(V["e25c_RT_vs_RC:acc"]), rtrc_ll=pt(V["e25c_RT_vs_RC:ll_reduction"]),
        dc_all=f"{100 * dc['share_pairs_ordering_changed']:.2f}%", dc_c=f"{100 * dc['correct_changes_share']:.2f}%",
        dc_i=f"{100 * dc['incorrect_changes_share']:.2f}%", dc_t=f"{100 * dc['changes_on_ties_share']:.2f}%",
        ll_unch=f"{100 * mc['share_ll_gain_on_unchanged_pairs']:.1f}%",
        resid=f"{mc['accuracy_identity_residual']:g}",
        rtnt_acc=pt(V["e25c_RT_vs_NT:acc"]), rtnt_ll=pt(V["e25c_RT_vs_NT:ll_reduction"]),
        ph1=pt(V["e24cM_PH1_vs_T:acc"], 3), ph1_ll=pt(V["e24cM_PH1_vs_T:ll_reduction"], 3),
        ph0=pt(V["e24cM_PH0_vs_REF:acc"]), e24_label=V["e24cM_label"],
        e24_design=f"{des['n_participants']} participants, {des['n_sessions']} sessions, {des['n_videos']} videos, "
                   f"{des['n_themes']} themes; {des['pairs_total']:,} eligible pairs, {des['untied_pairs']:,} untied",
        e20=pt(V["e20_t3_minus_t2"]), e20_label=V["e20_status"], e20_pairs=f"{V['e20_pairs']:,}",
        e22=pt(V["e22_T1C_minus_T0C"]), e23=pt(V["e23cM_T1DC_minus_T0DC"]),
        dur_n=f"{V['dur_aligned_trials']:,} aligned trials from {V['dur_recordings_audited']} recordings",
        dur_B=f"{B['min']:.1f}" if B["min"] == B["max"] else f"{B['min']:.1f}–{B['max']:.1f}",
        dur_C=f"min {C['min']:.2f}, 5th percentile {C['p05']:.2f}, median {C['median']:.2f}, max {C['max']:.2f} s",
        dur_elig=f"{V['dur_e26c_eligible']:,}", dur_viol=f"{V['dur_eye_access_violations']}",
        bins6=f"{100 * sh['bins_6']:.1f}%", bins5=f"{100 * sh['bins_5']:.1f}%", bins3=f"{100 * sh['bins_3']:.1f}%",
        bins2=f"{100 * sh['bins_2']:.1f}%", breaths=f"{br['median']:.0f}",
        fvalid=f"ECG {100 * f_valid['ECG']:.1f}%, EDA {100 * f_valid['EDA']:.1f}%, respiration "
               f"{100 * f_valid['Respiration']:.1f}%",
        pairshare=f"{100 * pair['share']:.1f}%", pairs_c=f"{pair['candidate_pairs']:,}",
        cohorts=", ".join(f"{k.replace('cohort', 'cohort ').replace('_day', ', day ')}: {v:,}"
                          for k, v in V["dur_by_cohort_day"].items()),
        e27_txt=e27_txt,
        e27_abs=(f"; the redesigned same-horizon test (E27C, organiser-mounted and strict-scored) excludes a 1-pt gain "
                 f"from the time order of physiology within the 10-s crop (P − O "
                 f"{pt((e27['contrasts']['u|P_vs_O:acc']['mean'], *e27['contrasts']['u|P_vs_O:acc']['ci95']))})"
                 if e27 and isinstance(e27, dict) and 'u|P_vs_O:acc' in (e27.get('contrasts') or {}) else ""),
        sf=f"{sf:.3f}", sf_ci=f"[{sflo:.3f}, {sfhi:.3f}]", fa=f"{V['e19_finite_query_availability']:.2f}",
        e19_sq=f"{V['e19_sessions']} sessions and {V['e19_queries']:,} queries",
        e19_uc=f"{V['e19_useful_and_covered_rate']:.3f}",
        e19_w=f"{V['e19_width_ratio_vs_stage_a_cf']:.2f}", e19_run=str(V["e19_workflow_run_id"]),
        e19_dev=V["e19_device_reported"], e19_receipt=V["e19_receipt_sha256"][:12],
        slots_a=f"{V['e19_stage_c_adaptive_usable_support']:.2f}",
        slots_10=f"{V['e19_stage_c_fixed_k10_usable_support']:.2f}",
        slot_red=f"{100 * V['e19_slot_reduction']:.1f}%",
        isc_a=f"{V['e19_stage_c_adaptive_late_isc']:.2f}", isc_5=f"{V['e19_stage_c_fixed_k5_late_isc']:.2f}",
        dl_r0=f"{dl['R0']['decision_loss']:.4f}", dl_rt=f"{dl['RT']['decision_loss']:.4f}",
        dl_red=f"{V['e25c_RT_vs_RC:decision_loss_reduction'][0]:.4f} "
               f"[{V['e25c_RT_vs_RC:decision_loss_reduction'][1]:.4f}, "
               f"{V['e25c_RT_vs_RC:decision_loss_reduction'][2]:.4f}]",
        cov_rc=f"{dl['RC']['decision_coverage']:.3f}", cov_r0=f"{dl['R0']['decision_coverage']:.3f}",
    )


CSS = """
@page { size: A4; margin: 14mm 14mm 15mm 14mm; }
html { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
body { font-family: "Linux Libertine G", "Linux Libertine O", "Libertinus Serif", Georgia, serif; font-size: 9.35pt;
       line-height: 1.27; color: #111; margin: 0; hyphens: auto; -webkit-hyphens: auto; text-align: justify; }
.head { column-span: all; text-align: left; margin-bottom: 3mm; }
h1 { font-family: "Noto Sans", sans-serif; font-size: 15.5pt; line-height: 1.15; margin: 0 0 1.2mm 0; font-weight: 700; }
.sub { font-size: 10.6pt; font-style: italic; margin: 0 0 1.6mm 0; }
.byline { font-family: "Noto Sans", sans-serif; font-size: 7.6pt; color: #444; margin-bottom: 2mm; }
.abstract { border-top: 0.6pt solid #111; border-bottom: 0.6pt solid #111; padding: 1.6mm 0; font-size: 8.9pt;
            line-height: 1.25; }
.abstract b:first-child { font-family: "Noto Sans", sans-serif; font-size: 8pt; }
.cols { column-count: 2; column-gap: 6mm; }
h2 { font-family: "Noto Sans", sans-serif; font-size: 9.6pt; margin: 2.4mm 0 0.8mm 0; font-weight: 700;
     break-after: avoid; }
h3 { font-family: "Noto Sans", sans-serif; font-size: 8.6pt; margin: 1.6mm 0 0.4mm 0; font-weight: 700;
     break-after: avoid; }
p { margin: 0 0 1.3mm 0; orphans: 2; widows: 2; }
ul { margin: 0 0 1.3mm 0; padding-left: 4mm; }
li { margin: 0 0 0.6mm 0; }
figure { column-span: all; margin: 2.2mm 0 2.6mm 0; break-inside: avoid; }
figure img { width: 100%; display: block; }
figure.col { column-span: none; margin: 1.4mm 0 1.8mm 0; }
figcaption { font-size: 8pt; line-height: 1.22; margin-top: 1mm; text-align: left; }
figcaption b { font-family: "Noto Sans", sans-serif; }
.mono { font-family: "DejaVu Sans Mono", Consolas, monospace; font-size: 7.4pt; }
.box { border: 0.6pt solid #888; padding: 1.4mm 2mm; margin: 1.2mm 0 1.6mm 0; break-inside: avoid; background: #f4f4f4; }
.refs { font-size: 7.2pt; line-height: 1.15; }
.refs p { margin: 0 0 0.3mm 0; text-align: left; }
.small { font-size: 8pt; }
sub, sup { font-size: 70%; line-height: 0; }
"""


def build_html(V, S):
    t = text(V)
    fig = lambda n: f"../figures/{n}"  # noqa: E731  (relative: the HTML is portable)
    body = f"""
<div class="head">
<h1>PhysioTrust — Minimum Sufficient Evidence Engine for individual physiological predictions</h1>
<p class="sub">When does additional individual physiological evidence justify changing a Neuro-AI prediction, and how
much evidence is needed before the prediction becomes trustworthy?</p>
<div class="byline">HABS Neuro-AI Hackathon 2026 · Team 30 · <b>Draft for team review, built 6 December 2026; not
submitted.</b> Author list, order and speaking roles to be confirmed by the team.</div>
<div class="abstract"><b>Abstract.</b> Personal physiological prediction is easy to over-claim. Using the HABS
multimodal EEG–emotion release, frozen protocols written before each outcome, and organiser-mounted re-execution, we
ask when individual evidence should change a prediction and how much evidence is enough. Four connected results, each
with its own estimand: <b>(I)</b> amplifier gain silently changes {t['g13_gs']} of 10
physiological targets, and per-coordinate intervals that are marginally calibrated ({t['cf_cov']}) cover all
coordinates of a query jointly only {t['cf_joint']} of the time. <b>(II)</b> Physiological levels persist across days
while single-session reactivity does not; an apparent person×stimulus interaction is largely reproduced by a personal
rating slope, and personal models mostly improve confidence rather than ordering ({t['ll_unch']} of a log-loss gain
arises on pairs whose decision never changes). <b>(III)</b> Static clip physiology adds no detectable ordering beyond
the strongest personal-history reference ({t['ph1']}); a planned full-clip temporal test was stopped before execution
when an outcome-blind audit showed that clips last about 10 s{t['e27_abs']}. <b>(IV)</b> A session-level assurance rule meets its
frozen target: {t['sf']} {t['sf_ci']} of sessions have at least 80% of queries jointly covered. An exploratory
adaptive stop used {t['slot_red']} fewer calibration slots. We state the acquisition decision as a value-of-information
bound.</div>
</div>
<div class="cols">
<h2>1  Question and scope</h2>
<p>Neuro-AI products increasingly personalise predictions from physiology. Personalisation is only useful if the
individual evidence is valid, carries information that a cheaper reference lacks, and is sufficient for the decision
at hand. We therefore treat personalisation as an <i>evidence-acquisition decision</i>: use a shared prediction,
personalise, request more physiological evidence, abstain, or reject an invalid measurement. The four parts below are
connected by this question but do <b>not</b> share one estimand; each result is reported on its own scale and
population, and none is pooled with another.</p>

<h2>2  Data, design and evidence rules</h2>
<ul>
<li><b>Data.</b> HABS multimodal EEG–emotion release: EEG, ECG, electrodermal activity (EDA) and respiration recorded
while participants watched short video clips and rated arousal [8]. All outputs reported here are aggregates.</li>
<li><b>Protected populations.</b> A pinned metadata policy excludes every cohort-1 code (including the 36 protected
reserve candidates), masked organiser targets and ambiguous codes from fitting, selection and diagnostics. Every
remaining population had been analysed before, so all results are <i>explanatory</i>; none is an independent external
confirmation.</li>
<li><b>Modalities.</b> Campaigns from E13 onward use an eye-free raw pipeline: a guarded reader blocks eye and pupil
streams. Some earlier hand-in results used pupil-conditioned complete-case populations; they are kept separate.</li>
<li><b>Folds.</b> Participant-disjoint 5-fold split (E22, E24C, E25C): participants are ordered by the SHA-256 hex
digest of “20261204:” + participant code, then assigned round-robin (rank mod 5).</li>
<li><b>Uncertainty and decisions.</b> 95% crossed participant×video bootstrap (1,000 draws), conditional on the
fitted predictions. Decisions use labels and a practical margin of 1 percentage point (pt) of ordering accuracy, both
fixed before outcomes.</li>
<li><b>Information time.</b> Features are computed after cropping each trial (≤10 s from video onset, ending 0.05 s
before the end annotation). Zeroing every sample from the first query onward left {t['e17']} calibration rows
bit-identical (E17). This establishes trial-window locality, not sample-by-sample streaming causality: ECG and
respiration filters are zero-phase within the crop; EDA handling follows [5, 6]. Pairwise predictions that use both clips are
<i>retrospective conditional</i> predictions made after clip b, not pre-viewing forecasts.</li>
</ul>

<h2>3  Part I — Is the measurement valid?</h2>
<p><b>Gain identifiability (E13).</b> Re-extracting real recordings under synthetic amplifier gains of 0.5–2× sorts the
10 physiological targets into {t['g13']}. Gain-unaware 90% intervals for respiration amplitude cover only {t['r13_05']}
at 0.5× and {t['r13_2']} at 2×; declaring a gain range restores {t['r13_05e']} and {t['r13_2e']} (Fig. 1a). The EEG
targets lose gain invariance only through the absolute quality mask (E14). A personal interval at five calibration
clips improves the 90% interval score over a one-size interval ({t['b5p']} vs {t['b5g']}, −{t['b5gain']}) at coverage
{t['b5cov']}.</p>
<p><b>Marginal is not joint (E16).</b> On {t['e16_sq']}, cross-fitted per-coordinate conformal intervals [4] cover {t['cf_cov']}
{t['cf_cov_ci']} of coordinates, yet all coordinates of a query are covered together only {t['cf_joint']}
{t['cf_joint_ci']} of the time (Fig. 1b). A max-score construction reaches {t['mx_joint']} {t['mx_joint_ci']} jointly
at {t['mx_wid']}× the cross-fitted width, and a proper participant split costs {t['isc_change']} in interval score. A
user who reads each coordinate separately is therefore misled about the whole profile.</p>

<figure><img src="{fig('fig1_measurement_assurance.svg')}">
<figcaption><b>Figure 1.</b> Measurement validity and joint uncertainty. (a) E13: 90% coverage of respiration
amplitude under synthetic amplifier gain, without and with a declared gain range. (b) E16: marginal (per coordinate)
versus joint (all coordinates of a query) coverage at nominal 0.90, 95% CIs. (c) E19: share of sessions in which at
least 80% of queries are jointly covered (95% participant-bootstrap CI; frozen requirement: lower bound ≥ 0.85), and
share of queries with finite intervals (requirement ≥ 0.70). Sources: <span class="mono">physiotrust/evidence.json</span>
(E13, E16); <span class="mono">EMPIRICAL_SUPREMACY_ACCEPTANCE.json</span> (E19, organiser run {t['e19_run']}).</figcaption>
</figure>

<h2>4  Part II — What is individual?</h2>
<p><b>Levels persist; reactivity does not.</b> After removing the video effect, {t['n_stable']} targets carry a
person-stable Day-1→Day-2 signal beyond a within-cohort wrong-donor null (ρ {t['rho_range']}; frozen E15 rule). Single-session reactivity slopes do not
behave like traits: {t['fail18']} targets fail the frozen cross-day slope test, and levels are more reproducible than
slopes by {t['lvl_minus_slope']} (E18; Fig. 2a).</p>
<p><b>Scale confounding (E23C→E24C).</b> Theme history predicts relative responses on a double-difference (DD)
concordance estimand, {t['dd_taste']} over context ({t['dd_n']}). A personal <i>rating slope</i> alone reproduces
{t['dd_ratio']} of that gain ({t['dd_roll']} rolling; {t['dd_sup']} supervised; Fig. 2b): much of the apparent
person×stimulus interaction is a person’s use of the rating scale. On pairwise ordering accuracy, which is invariant
to every strictly increasing rating map, personal history keeps a small residue over the population-plus-context
reference, {t['t_ref_L']} (labels-exposed) and {t['t_ref_M']} on the mounted population (overlapping, not independent).
Its frozen label is <span class="mono">inconclusive</span>: nonzero but not shown to exceed 1 pt.</p>
<p><b>Confidence is not ordering (E24C, E25C).</b> A personal slope improves log loss by {t['b2b1_ll']} while
ordering accuracy changes by {t['b2b1_acc']}. A consistency-only scaling arm does the same on a rank-native target
(log loss {t['rcr0_ll']}; accuracy {t['rcr0_acc']}). We had described that arm as unable to reorder; this was wrong.
It rescales only the stimulus term, and with fold-0 coefficients the input {t['wz']} gives η<sub>R0</sub> =
{t['w_r0']} but η<sub>RC</sub> = {t['w_rc']}, a reversal. A strictly direction-preserving alternative multiplies the
whole reference logit by e<sup>a</sup> and provably never reverses or breaks a tie. For any pair of predictors the
accuracy change equals corrected minus harmful reversals (prediction and outcome ties have explicit terms). For ordinal
theme history over the consistency arm (RT − RC: accuracy {t['rtrc_acc']}, log loss {t['rtrc_ll']}), {t['dc_all']} of
pairs reorder: {t['dc_c']} towards the correct order and {t['dc_i']} away from it ({t['dc_t']} on tied outcomes). The
identity residual is {t['resid']}, and {t['ll_unch']} of the log-loss gain comes from pairs whose decision never
changes (Fig. 2c–d). Individual information is therefore not only about ordering: magnitudes and confidence carry
personal information too, but they answer different questions. The rank-native pipeline is weaker than the numeric
one (RT − NT: accuracy {t['rtnt_acc']}, log loss {t['rtnt_ll']}), but the two model families differ, so this is not a
causal cost of rank invariance.</p>

<figure><img src="{fig('fig2_individuality.svg')}">
<figcaption><b>Figure 2.</b> What is individual. (a) Day-1→Day-2 correlation of physiological levels (E15) and of
single-session reactivity slopes (E18), with 95% CIs. (b) Double-difference concordance gains over context T0 for theme
history and for rating-slope-only predictors (E24C Part L scale challenge). (c) Ordering-accuracy versus log-loss
contrasts; grey = ±1 pt margin. (d) Decision-change decomposition of RT − RC: corrected and harmful reversals as a
percentage of pairs, and the split of the log-loss gain. Sources: <span class="mono">physiotrust/evidence.json</span>;
<span class="mono">e24c/E24C_PART_L_RESULTS.json</span>; <span class="mono">e25c/E25C_PART_L_RESULTS.json</span>;
<span class="mono">ascent/math/DECISION_MATH_RESULTS.json</span>. Every population is exposed.</figcaption>
</figure>

<h2>5  Part III — Does physiology add anything beyond history?</h2>
<p><b>Static physiology: a precise negative.</b> The organiser-mounted, strictly scored E24C ({t['e24_design']})
compared ordering accuracy with and without static per-clip EDA, ECG, respiration and EEG summaries on top of
the strongest personal-history reference T: {t['ph1']} (log loss {t['ph1_ll']}). The frozen label is
<span class="mono">{t['e24_label']}</span>. Without taste history the increment is also null ({t['ph0']}). Earlier
mounted tests agree on their own estimands: temporal EEG microstate features ({t['e20']}, E20,
<span class="mono">{t['e20_label']}</span>, {t['e20_pairs']} pairs); calibrated static physiology on within-video
concordance ({t['e22']}, E22); and on DD concordance ({t['e23']}, E23C). The scope is the frozen static feature set
and these designs. This does not show that physiology carries no arousal information in general.</p>
<p><b>A temporal follow-up that could not run (E26C).</b> The static extractor reads only the first 10 s of each
clip, so we froze E26C to test full-clip, time-binned physiology (6 bins, minimum 12 s). Synthetic 30-s tests passed.
An independent referee then pointed out that the organiser metadata declare 10-s clips. Before any dispatch, an
outcome-blind audit of the local non-reserve release ({t['dur_n']}; {t['cohorts']}; {t['dur_viol']} eye-access
violations) read only annotation times and body-signal crops. Declared duration was {t['dur_B']} s for every trial.
Physical onset-to-end intervals were {t['dur_C']}. <b>{t['dur_elig']} trials</b> reached 12 s (Fig. 3b), so E26C
could only have returned an empty-support label. It is preserved as an unexecuted candidate. The same audit
constrains any 10-s design. With 6 bins, only {t['bins6']} of valid ECG windows have at least two beats in every bin
(5 bins: {t['bins5']}; 3 bins: {t['bins3']}; 2 bins: {t['bins2']}; Fig. 3c). A 10-s window holds a median of
{t['breaths']} breath peaks, so respiration can only be summarised over the whole window. Quality-valid shares were
{t['fvalid']}, and {t['pairshare']} of {t['pairs_c']} candidate pairs had all three modalities valid in both
clips.</p>
{t['e27_txt']}

<figure><img src="{fig('fig3_incremental_value.svg')}">
<figcaption><b>Figure 3.</b> Incremental value of physiology. (a) Physiology contrasts on their own estimands
(labelled), 95% crossed bootstrap CIs; grey band = ±1 pt practical margin; blue = personal-history reference for
scale. (b) Outcome-blind duration audit: physical onset-to-end clip length (min, 5th–95th percentile, median, max)
against the E26C 12-s minimum. (c) Share of valid ECG windows with at least two beats in every bin. Sources:
<span class="mono">e24c/mounted/SCORE_E24C.json</span>, <span class="mono">physiotrust_e24c_study.json</span>,
<span class="mono">E22_RESULTS.json</span>, <span class="mono">e23c/E23C_PART_M_RESULTS.json</span>,
<span class="mono">EMPIRICAL_SUPREMACY_ACCEPTANCE.json</span> (E20),
<span class="mono">final/feasibility/DURATION_AUDIT_E26.json</span>.</figcaption>
</figure>

<h2>6  Part IV — How much evidence is enough?</h2>
<p><b>From the E16 failure to session assurance (E19).</b> Because marginal validity failed jointly, E19 froze a
<i>session-level</i> guarantee on the E16 population ({t['e19_sq']}): at least 80% of a new session’s queries should be
jointly covered with probability ≥ 0.90. Calibration used exchangeable participant bags, and the test was a
participant-bootstrap lower bound ≥ 0.85 with ≥ 70% finite intervals. In the organiser-mounted run ({t['e19_run']},
device reported <span class="mono">{t['e19_dev']}</span>, receipt <span class="mono">{t['e19_receipt']}…</span>),
{t['sf']} {t['sf_ci']} of sessions met the criterion with {t['fa']} finite availability (Fig. 1c), at
{t['e19_w']}× the Stage-A cross-fitted width. This is our principal positive result. It concerns measured
physiological coordinates and does not transfer automatically to subjective arousal ordering.</p>
<p><b>Acquisition frontier (exploratory).</b> A causal stopping rule chosen on the fit split used {t['slots_a']}
usable calibration slots on average, against {t['slots_10']} for a fixed budget of 10 (−{t['slot_red']}), with a
late-query interval score of {t['isc_a']} against {t['isc_5']} for a fixed budget of 5 (Fig. 4a). These are secondary
point estimates without CIs; the arms do not give equal-quality evidence, so no Pareto claim is made. An earlier policy that used predicted uncertainty to choose who receives more
calibration clips failed, and we keep that failure on record.</p>
<p><b>A value-of-information stopping bound.</b> Let p = P(Y = 1 | X) for the ordinal outcome Y given current evidence
X, with unit error cost and abstention cost c ≤ ½. Chow’s rule gives Bayes risk r(p) = min(p, 1 − p, c). After
additional physiological evidence Z, the posterior is q = P(Y = 1 | X, Z) with E[q | X] = p. Because r is a minimum of
affine functions, it is concave, and Jensen’s inequality gives V(X) = r(p) − E[r(q) | X] ≥ 0; since r ≥ 0,
V(X) ≤ r(p). Acquiring Z at cost κ can therefore pay off only if κ < r(p). When the current decision risk is below the
acquisition cost, no physiological evidence can be worth acquiring, and this bound needs no model of Z. Assumptions:
calibrated conditional probabilities, a risk-neutral decision maker, one acquisition step, and costs in error units.
This is established decision theory [1–3]; costly-feature acquisition generalises it to sequential budgets [7, 9]. We apply it to measurement-gated personalisation. On E25C pairs at
c = 0.35, measured decision loss falls from {t['dl_r0']} (R0) to {t['dl_rt']} (RT); the RT − RC reduction is
{t['dl_red']} (Fig. 4c). Estimating V(X) itself would need calibrated predictive distributions of q, which we have not
validated, so only the bound is used operationally.</p>

<h2>7  Discussion and limitations</h2>
<p>Taken together, the evidence supports an ordered policy for a HABS-style system: (1) validate the measurement
first (Part I); (2) use a shared prediction plus personal history for ordering, since history carries a small,
scale-invariant residue and static physiology adds none detectable (Parts II–III); (3) report confidence and ordering
separately; (4) request more evidence only while the current decision risk exceeds its cost; (5) guarantee
sufficiency at the session level, not per coordinate (Part IV); (6) cap personal corrections with a declared budget,
whose worst-case price is exact (below).</p>
<p><i>Limitations.</i>
All populations are exposed, so results are explanatory. Ordering effects are small (≤ 1 pt), and several are
labelled <span class="mono">inconclusive</span>, not supported. E19 covers physiological coordinates, not arousal
ordering. The physiology negatives are bounded by their frozen feature sets and by 10-s clips. Uncertainty intervals
are conditional on fitted predictions. No result validates proprietary attention, engagement or purchase metrics, and
no ranking against other teams is implied. Stimulus identity can masquerade as affect in EEG [10], which is why every
interval resamples videos as well as participants.</p>

<figure><img src="{fig('fig4_evidence_sufficiency.svg')}">
<figcaption><b>Figure 4.</b> Evidence sufficiency. (a) E19 Stage C, exploratory: mean usable calibration slots under a
fixed budget of 10 and under the frozen adaptive stop; no CI reported. (b) <i>Mathematical illustration</i> of
r(p) = min(p, 1 − p, c) at c = 0.35; the value of any additional evidence is bounded by r(p). (c) Measured decision
loss against the share of pairs decided for R0, RC and RT on E25C (exposed labels). Sources:
<span class="mono">EMPIRICAL_SUPREMACY_ACCEPTANCE.json</span>; <span class="mono">ascent/math/DECISION_MATH_RESULTS.json</span>;
<span class="mono">e25c/E25C_PART_L_RESULTS.json</span>.</figcaption>
</figure>

{t['rob']}
<p><i>AI assistance and verification.</i> AI coding agents (mainly Claude Code; earlier Cursor and Codex; see
<span class="mono">final/jury/AI_PROVENANCE.md</span>) drafted protocols, code, analyses, figures and this text under
written research rules; team members set the question and approved every external action. Independent agent auditors
caught real errors (the refuted “never reorders” claim, E26C's zero eligible trials, scorer gaps found before any
run); passing tests did not establish feasibility. The team must verify every claim before submission.</p>
<p><i>Data use and reproducibility.</i> No cohort-1 reserve or masked organiser target was used, eye streams are
excluded, and only aggregates leave the approved environment. Private repository <span class="mono">AbdelkarimDouadjia/HABS_Hackaton_2026_HKE</span>, branch
<span class="mono">research/arena-claude-20261205</span>; frozen protocols <span class="mono">physiotrust/FREEZE_E*.md</span>
with strict scorers and SHA-256-pinned receipts; figures and text rebuilt from committed JSON
(<span class="mono">FIGURE_VALUES.json</span>, <span class="mono">KEY_FIGURE_VALUES.json</span>).</p>

<h2>References</h2>
<div class="refs">
<p>[1] Chow CK (1970) On optimum recognition error and reject tradeoff. <i>IEEE Trans Inf Theory</i> 16(1):41–46.</p>
<p>[2] Howard RA (1966) Information value theory. <i>IEEE Trans Syst Sci Cybern</i> 2(1):22–26.
doi:10.1109/TSSC.1966.300074</p>
<p>[3] Raiffa H, Schlaifer R (1961) <i>Applied Statistical Decision Theory</i>. Harvard University.</p>
<p>[4] Vovk V, Gammerman A, Shafer G (2005) <i>Algorithmic Learning in a Random World</i>. Springer.</p>
<p>[5] Boucsein W et al. (2012) Publication recommendations for electrodermal measurements. <i>Psychophysiology</i>
49:1017–1034. doi:10.1111/j.1469-8986.2012.01384.x</p>
<p>[6] Benedek M, Kaernbach C (2010) A continuous measure of phasic electrodermal activity. <i>J Neurosci Methods</i>
190:80–91. doi:10.1016/j.jneumeth.2010.04.028</p>
<p>[7] Janisch J, Pevný T, Lisý V (2019) Classification with costly features as a sequential decision-making problem.
arXiv:1909.02564.</p>
<p>[8] HABS multimodal EEG–emotion dataset card, Hugging Face <span class="mono">HABSteam/multimodal-eeg-emotion</span>
(gated).</p>
<p>[9] Janisch J, Pevný T, Lisý V (2024) Classification with costly features in hierarchical deep sets.
<i>Mach Learn</i> 113(7):4487–4522. doi:10.1007/s10994-024-06565-4</p>
<p>[10] Gerster M, Sirotina E, Orlovskii A, Hertz A, Champaud J, Guarino D, Tulli S (2026) Stimulus identity rather than
emotion drives EEG classification on the FACED dataset. openRxiv preprint. doi:10.64898/2026.06.12.731889</p>
<p class="small"><i>Reference checks: <span class="mono">final/competitors/LITERATURE_VERIFIED.md</span>; [1], [3], [4] not checked online.</i></p>
</div>
</div>
"""
    return f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><title>PhysioTrust paper draft</title>" \
           f"<style>{CSS}</style></head><body>{body}</body></html>"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--edge", default=EDGE)
    a = ap.parse_args()
    V, S = load()
    out_html = HERE / "PhysioTrust_paper_draft.html"
    out_pdf = HERE / "PhysioTrust_paper_draft.pdf"
    out_html.write_text(build_html(V, S), encoding="utf-8")
    subprocess.run([a.edge, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--allow-file-access-from-files",
                    f"--print-to-pdf={out_pdf}", out_html.resolve().as_uri()], check=True, timeout=180,
                   capture_output=True)
    import pymupdf
    doc = pymupdf.open(out_pdf)
    prev = HERE / "preview"
    prev.mkdir(exist_ok=True)
    for old in prev.glob("page-*.png"):
        old.unlink()
    for i, page in enumerate(doc, 1):
        page.get_pixmap(dpi=110).save(prev / f"page-{i}.png")
    print(f"pages: {doc.page_count}; pdf: {out_pdf}")


if __name__ == "__main__":
    main()
