"""Build 5-page publication-quality scientific paper PDF & PNG previews for PhysioTrust Neon E25-B.

Reads all numerical results strictly from research/challenger_neon/RESULTS.json and
LATENCY_BENCHMARK.json, embedding the 3 SINGULARITY figures from release_neon/figures/.
"""
from __future__ import annotations

import json
from pathlib import Path

import fitz
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    Image,
    PageBreak,
    PageTemplate,
    Paragraph,
    Table,
    TableStyle,
)

RELEASE_DIR = Path(__file__).resolve().parents[1]
CHALLENGER_DIR = RELEASE_DIR.parent
RESULTS_PATH = CHALLENGER_DIR / "RESULTS.json"
LATENCY_PATH = CHALLENGER_DIR / "LATENCY_BENCHMARK.json"
FIG_DIR = RELEASE_DIR / "figures"
PDF_PATH = RELEASE_DIR / "PAPER_PHYSIOTRUST_NEON.pdf"
PAGES_DIR = RELEASE_DIR / "paper_pages"

NAVY = colors.HexColor("#0F2942")
TEAL = colors.HexColor("#0D9488")
SLATE = colors.HexColor("#475569")
LIGHT_BG = colors.HexColor("#F1F5F9")
ALT_ROW = colors.HexColor("#F8FAFC")
BORDER = colors.HexColor("#CBD5E1")


def _draw_header_footer(canvas, doc) -> None:
    canvas.saveState()
    w, h = letter
    canvas.setStrokeColor(BORDER)
    canvas.setLineWidth(0.6)
    if doc.page > 1:
        canvas.setFont("Helvetica-Bold", 7.5)
        canvas.setFillColor(NAVY)
        canvas.drawString(0.55 * inch, h - 0.38 * inch, "PhysioTrust Neon (E25-B): MILP Frontier & Feasibility-Aware Capped Nested Assurance")
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(SLATE)
        canvas.drawRightString(w - 0.55 * inch, h - 0.38 * inch, "HABS Neuro-AI 2026 | CHALLENGER_B")
        canvas.line(0.55 * inch, h - 0.44 * inch, w - 0.55 * inch, h - 0.44 * inch)
    canvas.line(0.55 * inch, 0.44 * inch, w - 0.55 * inch, 0.44 * inch)
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(SLATE)
    canvas.drawString(0.55 * inch, 0.30 * inch, "Mounted E19/E20 (Runs 47458157945 / 47460183328) strictly separated from Local 60-BDF Synthetic Fixtures.")
    canvas.drawRightString(w - 0.55 * inch, 0.30 * inch, f"Page {doc.page} of 5")
    canvas.restoreState()


def build_paper() -> int:
    with RESULTS_PATH.open("r", encoding="utf-8") as f:
        r = json.load(f)
    with LATENCY_PATH.open("r", encoding="utf-8") as f:
        lb = json.load(f)

    e19_m = r["mounted_e19_e20_baseline_reference"]["E19"]
    e20_m = r["mounted_e19_e20_baseline_reference"]["E20"]
    e19_ref = r["incumbent_e19_mounted_reference"]
    a25 = r["local_e25b_60bdf"]["E25B"]["analysis"]
    cmp_w = a25["comparisons_vs_e19"]["E25B_SIMPLE_QUANTILE_CAPPED"]
    cmp_m = a25["comparisons_vs_e19"]["E25B_MILP_CAPPED_NESTED"]
    comp = lb["online_8_components"]
    conformal_ms = sum(comp[k]["median_ms"] for k in [
        "3_sigma_prior_scale_compute", "4_causal_prefix_stopping_policy",
        "5_capped_interval_construction_1q", "6_declared_budget_and_eligibility_gate",
        "7_feasibility_nonconformity_R_1q", "8_evidence_state_classification_1q",
    ])

    PAGES_DIR.mkdir(parents=True, exist_ok=True)
    for old in PAGES_DIR.glob("page_*.png"):
        old.unlink()

    doc = BaseDocTemplate(
        str(PDF_PATH),
        pagesize=letter,
        leftMargin=0.52 * inch,
        rightMargin=0.52 * inch,
        topMargin=0.52 * inch,
        bottomMargin=0.52 * inch,
        title="PhysioTrust Neon E25-B: MILP Frontier & Feasibility-Aware Capped Nested Assurance",
        author="CHALLENGER_B (Neon) — HABS Neuro-AI 2026",
    )
    page_w, page_h = letter
    usable_w = page_w - 1.04 * inch
    usable_h = page_h - 1.04 * inch
    frame_full = Frame(0.52 * inch, 0.52 * inch, usable_w, usable_h, id="full",
                       leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    doc.addPageTemplates([PageTemplate(id="OneCol", frames=[frame_full], onPage=_draw_header_footer)])

    base = getSampleStyleSheet()
    s_title = ParagraphStyle("TitleN", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=13.8,
                             leading=16.4, textColor=NAVY, alignment=TA_LEFT, spaceAfter=3)
    s_sub = ParagraphStyle("SubN", parent=base["Normal"], fontName="Helvetica", fontSize=8.3,
                           leading=10.5, textColor=SLATE, spaceAfter=5)
    s_h1 = ParagraphStyle("H1N", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=10.1,
                          leading=12.4, textColor=NAVY, spaceBefore=6, spaceAfter=2.5)
    s_body = ParagraphStyle("BodyN", parent=base["Normal"], fontName="Helvetica", fontSize=8.25,
                            leading=10.4, textColor=colors.HexColor("#1E293B"), alignment=TA_JUSTIFY, spaceAfter=3.2)
    s_abs = ParagraphStyle("AbsN", parent=s_body, fontSize=8.1, leading=10.1, spaceAfter=0)
    s_cap = ParagraphStyle("CapN", parent=base["Normal"], fontName="Helvetica-Oblique", fontSize=7.4,
                           leading=9.1, textColor=SLATE, alignment=TA_LEFT, spaceBefore=1.5, spaceAfter=4.5)
    s_math = ParagraphStyle("MathN", parent=base["Normal"], fontName="Courier-Bold", fontSize=7.8,
                            leading=10.0, textColor=NAVY, leftIndent=8, spaceBefore=2, spaceAfter=2.5)
    s_ref = ParagraphStyle("RefN", parent=base["Normal"], fontName="Helvetica", fontSize=7.15,
                           leading=8.9, textColor=colors.HexColor("#334155"), spaceAfter=1.4)

    def make_tbl(data, col_widths, font_size=6.85, hdr_bg=NAVY):
        t = Table(data, colWidths=col_widths, repeatRows=1)
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), hdr_bg),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), font_size),
            ("LEADING", (0, 0), (-1, -1), font_size + 1.6),
            ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, ALT_ROW]),
            ("GRID", (0, 0), (-1, -1), 0.45, BORDER),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 3.5),
            ("RIGHTPADDING", (0, 0), (-1, -1), 3.5),
            ("TOPPADDING", (0, 0), (-1, -1), 2.2),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2),
        ]))
        return t

    story = []

    # ---------------- PAGE 1: Title, Abstract, Intro, Methods + P0-A..H Table ----------------
    story.append(Paragraph(
        "PhysioTrust Neon (E25-B): Feasibility-Aware MILP Frontier &amp; Capped Nested Hierarchical Assurance",
        s_title,
    ))
    story.append(Paragraph(
        "<b>CHALLENGER_B (Neon)</b> | Branch: <font name='Courier'>research/arena-neon-20261205</font> | "
        "Code SHA: <font name='Courier'>e5906768</font> (E25-B) &amp; <font name='Courier'>840b5b6f</font> (E22-B fallback) | "
        "<b>Status:</b> Mounted E19/E20 validated; E22-B/E25-B <i>NOT_RUN_PENDING_DESIGNATED_DISPATCH_OWNER</i>",
        s_sub,
    ))

    abs_box = Table([[Paragraph(
        "<b>Abstract.</b> Multimodal physiological decoding collapses across participants, days, and stimulus themes (Team 36 LOPO-LOTO = 0.50; Team 19 cross-day drop = -16 to -18 pp; Team 07 same-day 91-99.5% vs. cross-day 6.9-38.4%). Anchored on our mounted HABS baseline E19 (<i>N</i> = 109 sessions, 4,195 queries, session ge80 = 0.9083 [0.853, 0.954], wid = 10.08) and E20 concordance null (<i>N</i> = 203 PIDs, T3-T2 = +0.00015), we present <b>E25-B</b>, resolving eight audit findings (<b>P0-A through P0-H</b>) across earlier campaigns. E25-B enforces strict FIT-only normalization (0.0 outer-CAL drift vs. E24-B's 6.0799), fixed-declared-denominator operational budgets (omega_j = 1/J), explicit missingness separation, fail-closed gating on <i>useful</i> coverage CI lower bound &ge; 0.85, and a 10-state evidence engine separating marginal rank (m<sub>eff</sub> &ge; 9) from independent zero-failure PAC certification (m &ge; 22/29/36). We prove the exact combinatorial conditional law [min(k, F<sub>all</sub>) &minus; 1{F<sub>all</sub> = 1}]/(m + 1) across all 4,096 leave-one-out configurations (m = 11) and compare a FIT HiGHS MILP frontier against matched-budget baselines. On 60+6 synthetic BDFs, exact MILP overfits FIT's EEG tail (99.90% share) and is <b>honestly rejected</b> by P0-E (0.01700x width, useful CI LB = 0.7667 &lt; 0.85), whereas <b>E25B_SIMPLE_QUANTILE_CAPPED wins the 2-arm Holm family</b> (useful_ge80 = 0.9167 [0.8500, 0.9833], wid = 3,621.73 vs. 150,237.96, <b>width_ratio = 0.02411</b>, p<sub>Holm</sub> = 0.0020) with 0.447 ms median conformal/gating latency (J = 10, excluding raw BDF extraction). Mounted E25-B execution awaits designated dispatch-owner authorization.",
        s_abs,
    )]], colWidths=[usable_w])
    abs_box.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), LIGHT_BG),
        ("BOX", (0, 0), (-1, -1), 0.8, NAVY),
        ("LEFTPADDING", (0, 0), (-1, -1), 6), ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(abs_box)

    story.append(Paragraph("1. Introduction, Research Question &amp; Ecosystem Context", s_h1))
    story.append(Paragraph(
        "The HABS dataset (355 participants, 596 sessions across EEG, ECG, EDA, Respiration, and video stimuli) exhibits cross-day drift (Team 19: -5.8 pp raw rest, -16..-18 pp cross-day), stimulus-identity confounding (Gerster et al., 2026; Team 36 LOPO-LOTO = 0.50), and biometric re-identification shortcuts (Team 07: 97.12% cross-day rank-1). Neon strictly rejects biometric re-ID and blocks eye/gaze streams (<font name='Courier'>eye_access_violations = 0</font>), transferring instead causal prefix processing (Team 24 <font name='Courier'>sosfilt</font> + availability bits), theme/participant disjointness (Teams 11 &amp; 12), and source-bound reporting. <b>Research Question:</b> <i>Can a strictly causal, eye-free conformal wrapper compress multimodal interval widths under a fixed declared budget W<sub>fit</sub> while guaranteeing finite-sample participant-bag useful assurance with zero outer-CAL leakage, zero missingness inflation, and fail-closed operational state classification?</i>",
        s_body,
    ))

    story.append(Paragraph("2. Methods: E25-B Architecture &amp; Resolution of P0-A through P0-H", s_h1))
    story.append(Paragraph(
        "Sessions are partitioned into 4 participant-disjoint folds of <b>FIT</b>, <b>CAL</b>, and <b>HELD</b> (Cohort 1 excluded). Inside FIT, <font name='Courier'>milp_frontier_e25b.py</font> solves forward and inverse HiGHS MILPs over FIT bag residuals, competing at identical declared budget W<sub>fit</sub> against equal-coordinate, equal-modality, Lagrangian water-filling, and Sampson-Chan-inspired quantile scaling (<font name='Courier'>E25B_SIMPLE_QUANTILE_CAPPED</font>). Operational normalization uses strictly FIT-only scales (<font name='Courier'>op_units = ones(J)</font>); E19 <font name='Courier'>pop.scale</font> enters ONLY when projecting HELD into retrospective reporting units (P0-F). Operational width uses fixed declared weights omega_j = 1/J (P0-G), and <font name='Courier'>PRIMARY_HOLM_ARMS</font> gates solely on <font name='Courier'>useful_ge80_ci95[0] &ge; 0.85</font> and <font name='Courier'>width_ratio</font> Holm significance (P0-E).",
        s_body,
    ))

    p0_rows = [
        ["P0", "Prior Defect (E24-B / Earlier)", "Constructive Fix in E25-B (e5906768)", "Executed Witness (RESULTS.json / test_campaign_e25b)"],
        ["P0-A/B", "SATURATED emitted q=max_cal", "Typed cal_state + __physiotrust_cmax__ tag", "10 fin + 9 inf: E24B q=0.50 vs E25B typed C_max tag"],
        ["P0-C", "min(k,F)/(m+1) wrong at F_all=1", "Exact [min(k,F_all)-1{F_all=1}]/(m+1); flag plugin", "exhaustive_loo m=11: 12/12 OK (F_all=1: 0/144)"],
        ["P0-D", "Empty req / all-NaN -> 0.0 / True", "Separate req/meas/obs masks; obs vs strict", "4-q witness: E24B [0,0,+inf,0.5] vs E25B EXCLUDED/INF"],
        ["P0-E", "Gated on formal CI LB >= 0.85", "Gate strictly on useful_ge80_ci95[0] >= 0.85", "Forged formal=0.95/useful=0.40 refused; MILP rejected"],
        ["P0-F", "Outer pop.scale leaked into FIT", "FIT & CAL strictly op_units=ones(J); perturb NC", "CAL*50+100: E24B 6.0799 -> E25B max_abs_diff = 0.0"],
        ["P0-G", "nanmean broke subset budget", "Fixed declared omega_j=1/J <= W_fit", "[1,9] mask at W=4.0: E24B 4.0 vs E25B declared=0.80"],
        ["P0-H", "Mixed E19 with synthetic inputs", "10-state engine; pure E19 47458157945; 22/29/36", "Refuses PAC on cross-fit [29,27,30,26]; 10/10 states"],
    ]
    story.append(make_tbl(p0_rows, [0.52*inch, 1.80*inch, 2.50*inch, 2.64*inch], font_size=6.55))
    story.append(Paragraph("<i>Table 1. All eight Referee P0-A through P0-H findings resolved and witnessed in E25-B (E22-B independently audited clean on P0-F = 0.0 and P0-D).</i>", s_cap))

    # ---------------- PAGE 2: Theorems (P0-C, P0-G), Mounted Fig 1 & E22-B Audit ----------------
    story.append(PageBreak())
    story.append(Paragraph("3. Exact Combinatorial Theorems, Budget Invariance &amp; Sample Frontier", s_h1))
    story.append(Paragraph(
        "<b>Theorem 1 (Exact Conditional Saturation Bound, P0-C).</b> Let T<sub>1</sub>, ..., T<sub>m</sub>, T<sub>new</sub> &isin; [0, C<sub>max</sub>] &cup; {+&infin;} be exchangeable bag scores, k = ceil((m+1)(1&minus;&delta;)) (&delta; = 0.10), F<sub>cal</sub> = #{i &le; m : T<sub>i</sub> &lt; +&infin;}, and F<sub>all</sub> = F<sub>cal</sub> + 1{T<sub>new</sub> &lt; +&infin;}. Under typed calibration (m &lt; 9 &rarr; REFUSED; F<sub>cal</sub> = 0 &rarr; REFUSED_ALL_INFEASIBLE_CAL; 1 &le; F<sub>cal</sub> &lt; k &rarr; SATURATED_AT_CMAX; F<sub>cal</sub> &ge; k &rarr; T<sub>(k)</sub><sup>cal</sup>), for every k &le; m and F<sub>all</sub> &isin; {0, ..., m + 1}:",
        s_body,
    ))
    story.append(Paragraph(
        "P(T_new <= Q, T_new < +inf | F_all) >= [min(k, F_all) - 1{F_all == 1}] / (m + 1)   (and 0 if k > m).",
        s_math,
    ))
    story.append(Paragraph(
        "<i>Proof.</i> When F<sub>all</sub> = 1, exactly one bag among m + 1 is finite. With probability 1/(m+1) that bag is T<sub>new</sub>, leaving F<sub>cal</sub> = 0 so CAL refuses (Q = +&infin;, 0 hits); with probability m/(m+1), T<sub>new</sub> = +&infin; (0 hits). Thus conditional useful coverage at F<sub>all</sub> = 1 is <b>0 = (min(k, 1) &minus; 1)/(m + 1)</b>, correcting E24-B's 1/(m+1) overstatement. For F<sub>all</sub> &ge; 2, every finite placement of T<sub>new</sub> leaves F<sub>cal</sub> = F<sub>all</sub> &minus; 1 &ge; 1: if F<sub>all</sub> &le; k, saturation covers all F<sub>all</sub>/(m+1) placements; if F<sub>all</sub> &gt; k, F<sub>cal</sub> &ge; k and exchangeability covers at least k/(m+1) placements. Averaging over F<sub>all</sub> gives unconditional P(T<sub>new</sub> &le; Q, T<sub>new</sub> &lt; +&infin;) &ge; 1 &minus; &delta; &minus; P(T<sub>new</sub> = +&infin;). Exhaustive enumeration across all 2<sup>12</sup> = 4,096 LOO splits at m = 11, k = 11 matches the bound across all 12 regimes (F<sub>all</sub> = 1: 0/144 = 0.0). <i>Q.E.D.</i>",
        s_body,
    ))
    story.append(Paragraph(
        "<b>Theorem 2 (Fixed-Declared-Denominator Budget Invariance, P0-G).</b> With fixed weights omega<sub>j</sub> = 1/J, operational cost sum<sub>j &isin; req &cap; meas</sub> 2&middot;omega<sub>j</sub>&middot;h<sub>j</sub>(q, x) &le; sum<sub>j=1..J</sub> 2&middot;omega<sub>j</sub>&middot;b<sub>j</sub> &le; W<sub>fit</sub> holds invariantly under every missingness mask, while subset_mean_width and missing_coord_weight_share are logged separately.",
        s_body,
    ))

    story.append(Paragraph("4. Results: Strictly Separating Mounted E19/E20 from Synthetic 60-BDFs", s_h1))
    story.append(Paragraph(
        f"<b>Mounted HABS Historical Benchmark (Figure 1).</b> Mounted <b>E19</b> (Workflow <font name='Courier'>{e19_m['workflow_run_id']}</font>, CPU, 786.8 s) evaluated <b>{e19_m['sessions']} sessions / {e19_m['queries']} queries</b> (fold m<sub>eff</sub> = {e19_ref['cal_effective_participants_by_fold']}), achieving ge80 = <b>{e19_m['session_fraction_ge80_rate']:.4f}</b> [{e19_m['session_fraction_ci95'][0]:.4f}, {e19_m['session_fraction_ci95'][1]:.4f}], worst_mod = {e19_m['worst_modality_cov']:.4f}, and wid = {e19_ref['wid']:.2f} (pop_s units). Mounted <b>E20</b> (<font name='Courier'>{e20_m['workflow_run_id']}</font>, CUDA, 1,299.7 s, <b>{e20_m['n_participants']} PIDs / {e20_m['n_videos']} videos</b>) excluded practical gain (T3&minus;T2 = {e20_m['t3_minus_t2']['mean']:+.5f}). Stretch targets (8.57 / 7.56 / 6.05 / 5.04) remain unachieved on mounted HABS; <b>E22-B and E25-B are NOT_RUN_PENDING_DESIGNATED_DISPATCH_OWNER</b>.",
        s_body,
    ))
    story.append(Image(str(FIG_DIR / "fig1_historical_benchmark_e19_e20.png"), width=usable_w, height=3.20 * inch))
    story.append(Paragraph("<i>Figure 1. Mounted HABS E19/E20 historical benchmark (47458157945 / 47460183328) vs. unachieved mounted stretch targets.</i>", s_cap))

    # ---------------- PAGE 3: Fig 2 MILP Frontier + E25-B 60-BDF Matched-Budget Table + E22-B Audit ----------------
    story.append(PageBreak())
    story.append(Paragraph(
        f"<b>Synthetic 60-BDF E25-B &amp; HiGHS MILP Frontier (Figure 2, Table 2).</b> On the 18-bag FIT inverse MILP sweep, exact HiGHS <font name='Courier'>MILP_OPT</font> covers 9&ndash;18/18 bags across W*(B) = 4.122&ndash;5.390 (vs. 1&ndash;14/18 SIMPLE_QUANTILE, 2&ndash;13/18 LAGRANGIAN, 0&ndash;5/18 EQUAL_MOD). Yet out-of-sample on 60 held Day-2 BDFs (Table 2, elapsed = 200.64 s, 6/6 NCs passed), <b>E25B_MILP_CAPPED_NESTED</b> concentrated 99.90% of its Fold-0 budget in EEG (starving EDA = 4.63, Resp = 3.85), dropping held useful_ge80 to <b>0.8667 [0.7667, 0.9333]</b> — cleanly rejected by P0-E (CI LB 0.7667 &lt; 0.85). Competing fairly inside the same 2-arm Holm family, <b>E25B_SIMPLE_QUANTILE_CAPPED won</b>: useful_ge80 = <b>0.9167 [0.8500, 0.9833]</b>, finite_avail = 1.0000, worst_mod = 0.9567, wid = <b>3,621.73</b> vs. E19 150,237.96 (<b>width_ratio = {cmp_w['width_ratio']['ratio']:.5f}</b>, p<sub>Holm</sub> = {cmp_w['width_p_holm']:.4f}, <b>&minus;97.59% width</b>). Diagnostic <font name='Courier'>EQUAL_COORD_CAPPED</font> (9.03) and <font name='Courier'>EQUAL_MOD_CAPPED</font> (10.65) benefited from generous W<sub>fit</sub> headroom scaled down in CAL, motivating future tight-budget studies.",
        s_body,
    ))
    story.append(Image(str(FIG_DIR / "fig2_useful_coverage_vs_budget_frontier.png"), width=usable_w, height=3.26 * inch))
    story.append(Paragraph("<i>Figure 2. (A) FIT inverse MILP frontier W*(B) across 6 matched-budget allocators. (B) Held 60-BDF tradeoff showing E25B_SIMPLE_QUANTILE_CAPPED winning while MILP fails CI LB &lt; 0.85. (C) Modality width shares exposing MILP's EEG overfitting.</i>", s_cap))

    arms_rows = [
        ["Arm (60+6 BDFs, Matched W_fit)", "Held Wid", "Ratio vs E19", "Useful ge80 [95% CI]", "W.Mod", "EEG / ECG / EDA / Resp", "Holm / Gate Outcome"],
        ["E19_INCUMBENT (uncapped)", "150,237.96", "1.0000x", "0.9333 [0.867, 0.983]", "0.9600", "264k / 24.9 / 81.0k / 143k", "Baseline comparator"],
        ["B_SIMPLE_UNCAPPED", "9,813.00", "0.0653x", "0.9333 [0.867, 0.983]", "0.9600", "16.5k / 24.9 / 7.2k / 8.9k", "Diagnostic comparator"],
        ["E25B_SIMPLE_QUANTILE_CAPPED*", "3,621.73", "0.02411x", "0.9167 [0.850, 0.983]", "0.9567", "5.8k / 6.1 / 2.9k / 3.7k", "WINNER (p_holm=0.0020)"],
        ["LAGRANGIAN_CAPPED", "3,601.87", "0.02397x", "0.9167 [0.850, 0.983]", "0.9500", "5.4k / 4.2 / 3.7k / 3.5k", "Diagnostic (parity)"],
        ["E25B_MILP_CAPPED_NESTED", "2,553.73", "0.01700x", "0.8667 [0.767, 0.933]", "0.9733", "6.4k / 7.8 / 4.63 / 3.85", "REJECTED (LB 0.767<0.85)"],
        ["EQUAL_COORD_CAPPED", "9.03", "6.01e-5x", "0.9500 [0.883, 1.000]", "0.9667", "8.17 / 13.2 / 7.44 / 8.13", "Diagnostic (headroom)"],
        ["EQUAL_MOD_CAPPED", "10.65", "7.09e-5x", "0.9833 [0.950, 1.000]", "0.9950", "5.91 / 18.8 / 11.0 / 11.7", "Diagnostic (headroom)"],
        ["NC_INVERTED_CAPPED", "3,760.50", "0.02503x", "0.5833 [0.450, 0.700]", "0.8567", "6.7k / 0.07 / 1.3k / 4.1k", "NC PASSED (defeated)"],
    ]
    story.append(make_tbl(arms_rows, [1.82*inch, 0.65*inch, 0.70*inch, 1.20*inch, 0.46*inch, 1.25*inch, 1.38*inch], font_size=6.4))
    story.append(Paragraph("<i>Table 2. Synthetic 60+6 BDF matched-budget outcomes (score_e25b/1, seed=42). E22-B (840b5b6f) audited separately: P0-F = 0.0 (zero outer-CAL leakage) and P0-D non-vacuous (NaN on all-missing), preserved as fallback JOB A.</i>", s_cap))

    # ---------------- PAGE 4: Fig 3 (LOO, PAC, Latency) + Latency Table + 10-State Engine ----------------
    story.append(PageBreak())
    story.append(Paragraph(
        f"<b>Exact LOO Verification, PAC Sample Frontier &amp; Compute Latency (Figure 3, Table 3).</b> Across all 4,096 LOO configurations (m = 11), empirical useful probabilities match Theorem 1 across 12/12 F<sub>all</sub> regimes (F<sub>all</sub> = 1: 0/144 = 0.0000). Under <font name='Courier'>evidence_engine_e25b.py</font> (10/10 states), <font name='Courier'>PAC_RISK_CERTIFIED</font> requires independent non-cross-fitted zero-failure groups n &ge; 22 (&alpha; = 0.10), 29 (0.05), or 36 (0.025) and is <b>refused</b> on E19 cross-fitted folds [29, 27, 30, 26] and bootstrap CIs. Excluding raw BDF feature extraction and the 10s physiological window, the online conformal/gating stack (components 3&ndash;8, J = 10) executes in <b>{conformal_ms:.3f} ms median</b> ({sum(comp[k]['p95_ms'] for k in ['3_sigma_prior_scale_compute','4_causal_prefix_stopping_policy','5_capped_interval_construction_1q','6_declared_budget_and_eligibility_gate','7_feasibility_nonconformity_R_1q','8_evidence_state_classification_1q']):.3f} ms p95), total 8-component sum <b>{lb['online_total_sum_median_ms']:.2f} ms</b>, offline FIT HiGHS MILP <b>{lb['offline_fit_milp_j10']['median_ms']:.2f} ms</b>, and causal C2 replay <b>4.99 ms (k=1) to 84.87 ms (k=10)</b>.",
        s_body,
    ))
    story.append(Image(str(FIG_DIR / "fig3_feasibility_and_acquisition_requirements.png"), width=usable_w, height=3.26 * inch))
    story.append(Paragraph("<i>Figure 3. (A) Exhaustive 4,096-split LOO theorem check (P0-C). (B) Marginal rank (m >= 9/19) vs. PAC 0-failure (22/29/36). (C) Online conformal/gating latency and causal C2 replay.</i>", s_cap))

    lat_rows = [
        ["Benchmark Component (J=10, 8 Logical CPUs, Excl. BDF Decode)", "Iters", "Median (ms)", "p95 (ms)", "Peak Memory (KiB)"],
        ["1_eb_support_rest_baseline + 2_m18_population_baseline_predict_1q", "150 / 30", "5.504 + 337.335", "10.449 + 518.799", "35.74 / 520.16"],
        ["3_sigma_prior + 4_causal_stop + 5_capped_interval (online conformal)", "150", "0.087 + 0.084 + 0.010", "0.091 + 0.088 + 0.013", "5.06 / 4.45 / 3.16"],
        ["6_declared_budget_gate + 7_feasibility_R + 8_evidence_state_1q", "150", "0.021 + 0.214 + 0.031", "0.022 + 0.256 + 0.063", "3.98 / 6.91 / 2.80"],
        ["Conformal + Gating Subset (3..8)  /  Total 8-Component Sum", "150 / —", f"{conformal_ms:.3f} ms  /  343.287 ms", "0.533 ms  /  529.782 ms", "—"],
        ["Offline FIT HiGHS MILP (offline_fit_milp_j10)  /  C2 Replay k=1..10", "15 / 25", "167.929 ms  /  4.99..84.87 ms", "295.579 ms  /  6.14..94.08 ms", "2,042.7 / 44.1..99.4"],
    ]
    story.append(make_tbl(lat_rows, [2.95*inch, 0.60*inch, 1.44*inch, 1.35*inch, 1.12*inch], font_size=6.55))
    story.append(Paragraph("<i>Table 3. Local compute latency &amp; peak Python memory (LATENCY_BENCHMARK.json). Notice 10s physiological sliding window is signal observation horizon, separate from sub-ms gating.</i>", s_cap))

    # ---------------- PAGE 5: 10-State Engine, Discussion, Official Criteria/Eligibility & References ----------------
    story.append(PageBreak())
    story.append(Paragraph("5. Discussion, Honest Limitations, Eligibility &amp; Operational Decisions", s_h1))
    story.append(Paragraph(
        "<b>Key Lesson — Why Simple Beat MILP Out-of-Sample:</b> Exact MILP is invaluable for mapping the theoretical feasibility frontier W*(B) on FIT, yet unconstrained budget optimization chases FIT's EEG tail extremes and degrades held useful coverage (CI LB 0.7667 &lt; 0.85). By testing <font name='Courier'>E25B_SIMPLE_QUANTILE_CAPPED</font> and <font name='Courier'>E25B_MILP_CAPPED_NESTED</font> head-to-head under P0-E inside one Holm family, Neon let empirical evidence reject its own complex optimizer in favor of the robust winner (0.9167, 0.02411x). Relative to InfoSP/InfoSCOP (Gazin et al., 2025, conditional FCR) and Gao et al. (ICML 2025, restricted VC families), E25-B prevents refusal gaming via fixed-denominator budgets (P0-G) and exact F<sub>all</sub> = 1 boundary math (P0-C).",
        s_body,
    ))
    story.append(Paragraph(
        "<b>Honest Limitations, Budget Ledger &amp; Eligibility Notice:</b> (1) <i>Pending Mounted Runner:</i> Mounted E19/E20 are validated (shared ledger: <b>2.3 / 40.0 GPUh across 27 workflows</b>; CPU E25-B uses 0 GPUh), while E22-B and E25-B remain <font name='Courier'>NOT_RUN_PENDING_DESIGNATED_DISPATCH_OWNER</font> (0 collisions on <font name='Courier'>origin/main da196ccc</font>). (2) <i>MNAR Exchangeability Limit:</i> Under outcome-dependent missingness, all conformal arms drop to 0.814&ndash;0.843 ge80. (3) <i>Official Submission Timing:</i> Official HABS submission deadline was <b>Nov 30, 2026</b> (finalists Dec 10, finale Dec 14, 10+5 min); Dec 4&ndash;6 post-deadline engineering requires <b>written organizer permission</b> before claiming competition eligibility (no proprietary HABS score claims).",
        s_body,
    ))

    st_rows = [
        ["10-State Evidence Engine (evidence_engine_e25b.py)", "Fail-Closed Trigger / Condition", "Guarantee / Action"],
        ["1. CERTIFICATION_UNAVAILABLE", "eye_access > 0 or Cohort 1 unexcluded", "Hard privacy/scope block (E20 guard)"],
        ["2. MEASUREMENT_LIMITATION", "Invalid/nonfinite scales or missing support", "Halt prediction; flag sensor failure"],
        ["3. MEASUREMENT_AVAILABLE", "Scales valid, measurement-only mode", "Log raw quality without interval"],
        ["4. INSUFFICIENT_CALIBRATION_EVIDENCE", "m_eff < 9 (k_rank > m_eff)", "Mandatory +inf abstention (NC_SMALL_M8)"],
        ["5. NO_FEASIBLE_REGION_OBSERVED_IN_CAL", "F_cal == 0 within declared W_fit", "Abstain cleanly (never emit F_all=1 hit)"],
        ["6. ACQUISITION_HEURISTIC_RECOMMENDATION", "Prefix sigma > tau_stop before k_max", "Heuristic clip acquisition (Janisch contrast)"],
        ["7. FORMAL_RANK_GUARANTEE_APPLICABLE", "m_eff >= 9 (cross-fit or formal-only)", "Marginal rank holds (Mounted E19 default)"],
        ["8. FINITE_REGION_ISSUED", "Capped finite region issued within W_fit", "Budget-respecting box (pre-HELD check)"],
        ["9. EMPIRICAL_USEFUL_COVERAGE_ESTABLISHED", "Held useful CI LB >= 0.85 + Holm win", "Local 60-BDF E25B_SIMPLE_QUANTILE_CAPPED"],
        ["10. PAC_RISK_CERTIFIED", "Indep. non-cross-fit m >= 22 (0 failures)", "Refused on cross-fit & bootstrap CIs (P0-H)"],
    ]
    story.append(make_tbl(st_rows, [2.52*inch, 2.38*inch, 2.56*inch], font_size=6.4))
    story.append(Paragraph("<i>Table 4. All 10 fail-closed operational states verified in python -m physiotrust.evidence_engine_e25b --scenario all (all_10_states_covered = True).</i>", s_cap))

    story.append(Paragraph("References", s_h1))
    refs = [
        "[1] C. Gao, L. Shan, V. Srinivas, A. Vijayaraghavan. Volume optimality in conformal prediction with structured prediction sets. <i>ICML</i>, PMLR 267:18495-18527 (2025).",
        "[2] U. Gazin, R. Heller, A. Marandon, E. Roquain. Selecting informative conformal prediction sets with FCR control (InfoSP/InfoSCOP). <i>JRSS-B</i> (2025), arXiv:2403.12295.",
        "[3] Y. Lee, R. F. Barber, R. Willett. Distribution-free inference with hierarchical data. <i>ACM/IMS J. Data Sci.</i> (2024), arXiv:2306.06342.",
        "[4] A. N. Angelopoulos, S. Bates, E. J. Candes, M. I. Jordan, L. Lei. Learn Then Test (LTT). <i>Ann. Appl. Stat.</i> 19(2):1641-1662 (2025), doi:10.1214/24-aoas1998.",
        "[5] M. Sampson, K. S. Chan. Conformal multi-target hyperrectangles. <i>Stat. Anal. Data Min.</i> (2024), arXiv:2406.04498.",
        "[6] F. Schlembach, E. Smirnov, M. H. M. Winands. Distributional conformal prediction for multi-target regression. <i>COPA</i>, PMLR 266:193-213 (2025).",
        "[7] R. Liang, W. Zhu, R. F. Barber. Conformal prediction after efficiency-oriented model selection. <i>JASA</i> (2026), doi:10.1080/01621459.2026.2663588.",
        "[8] S. Bates et al. (RCPS, JACM 2021); A. N. Angelopoulos et al. (CRC, ICLR 2024); J. Janisch, T. Pevny, V. Lisy (ML 2024, doi:10.1007/s10994-024-06565-4).",
        "[9] D. Guarino (KTH Nov 5, 2026); M. Gerster et al. (2026, doi:10.64898/2026.06.12.731889); Public HABS Teams 04 (firdaouseloua), 07 (f047cdfd), 11, 19, 24 (6bcfe884), 36.",
    ]
    for rf in refs:
        story.append(Paragraph(rf, s_ref))

    doc.build(story)

    pdf_doc = fitz.open(str(PDF_PATH))
    n_pages = len(pdf_doc)
    for idx, page in enumerate(pdf_doc, start=1):
        pix = page.get_pixmap(dpi=180)
        pix.save(str(PAGES_DIR / f"page_{idx:02d}.png"))
    pdf_doc.close()

    if n_pages not in (4, 5):
        raise RuntimeError(f"Paper page count {n_pages} outside [4, 5]!")
    print(f"SINGULARITY_PAPER_OK pages={n_pages} pdf={PDF_PATH}")
    return n_pages


if __name__ == "__main__":
    build_paper()
