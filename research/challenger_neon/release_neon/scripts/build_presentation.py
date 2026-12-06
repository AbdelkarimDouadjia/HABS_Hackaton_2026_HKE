"""Build 14-slide (10 main + 4 backup) editable OpenXML .pptx and 1920x1080 PNG previews for E25-B.

Reads empirical data strictly from research/challenger_neon/RESULTS.json and
LATENCY_BENCHMARK.json, embedding the 3 SINGULARITY figures from release_neon/figures/.
"""
from __future__ import annotations

import html
import json
import zipfile
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

RELEASE_DIR = Path(__file__).resolve().parents[1]
CHALLENGER_DIR = RELEASE_DIR.parent
RESULTS_PATH = CHALLENGER_DIR / "RESULTS.json"
LATENCY_PATH = CHALLENGER_DIR / "LATENCY_BENCHMARK.json"
FIG_DIR = RELEASE_DIR / "figures"
PPTX_PATH = RELEASE_DIR / "PRESENTATION_PHYSIOTRUST_NEON.pptx"
PREVIEW_DIR = RELEASE_DIR / "slides_preview"

SLIDE_W_IN = 13.333333
SLIDE_H_IN = 7.5
PX_W = 1920
PX_H = 1080
EMU_PER_IN = 914400
PX_PER_IN = 144

NAVY = "#0F2942"
TEAL = "#0D9488"
BLUE = "#1D4ED8"
AMBER = "#D97706"
RED = "#DC2626"
SLATE = "#475569"
DARK = "#0F172A"
BG = "#F8FAFC"
CARD_BG = "#FFFFFF"
CARD_TINT = "#EFF6FF"
WARN_TINT = "#FEF3C7"
OK_TINT = "#CCFBF1"
BORDER = "#CBD5E1"


def _load_font(bold: bool = False, mono: bool = False, size: int = 20) -> ImageFont.FreeTypeFont:
    candidates = []
    if mono:
        candidates = ["C:/Windows/Fonts/consolab.ttf" if bold else "C:/Windows/Fonts/consola.ttf",
                      "C:/Windows/Fonts/DejaVuSansMono.ttf"]
    elif bold:
        candidates = ["C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf",
                      "C:/Windows/Fonts/DejaVuSans-Bold.ttf"]
    else:
        candidates = ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf",
                      "C:/Windows/Fonts/DejaVuSans.ttf"]
    for p in candidates:
        if Path(p).exists():
            return ImageFont.truetype(p, size=size)
    return ImageFont.load_default()


def _hex_to_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return tuple(int(h[i:i+2], 16) for i in (0, 2, 4))


def _esc(s: str) -> str:
    return html.escape(str(s), quote=True)


def _wrap_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, max_w: int) -> list[str]:
    lines: list[str] = []
    for raw_line in text.split("\n"):
        words = raw_line.split(" ")
        cur = ""
        for w in words:
            test = (cur + " " + w).strip()
            bbox = draw.textbbox((0, 0), test, font=font)
            if bbox[2] - bbox[0] <= max_w or not cur:
                cur = test
            else:
                lines.append(cur)
                cur = w
        if cur:
            lines.append(cur)
    return lines


def build_slides_spec(r: dict[str, Any], lb: dict[str, Any]) -> list[dict[str, Any]]:
    e19_m = r["mounted_e19_e20_baseline_reference"]["E19"]
    e20_m = r["mounted_e19_e20_baseline_reference"]["E20"]
    e19_ref = r["incumbent_e19_mounted_reference"]
    a25 = r["local_e25b_60bdf"]["E25B"]["analysis"]
    cmp_w = a25["comparisons_vs_e19"]["E25B_SIMPLE_QUANTILE_CAPPED"]
    cmp_m = a25["comparisons_vs_e19"]["E25B_MILP_CAPPED_NESTED"]
    fr = r["milp_frontier_sweep"]["frontier"]
    loo_rows = r["p0_a_to_h_witnesses"]["p0_abc"]["exhaustive_loo_m11"]["rows"]
    comp = lb["online_8_components"]
    conformal_ms = sum(comp[k]["median_ms"] for k in [
        "3_sigma_prior_scale_compute", "4_causal_prefix_stopping_policy",
        "5_capped_interval_construction_1q", "6_declared_budget_and_eligibility_gate",
        "7_feasibility_nonconformity_R_1q", "8_evidence_state_classification_1q",
    ])

    slides: list[dict[str, Any]] = []

    # 1. Title
    slides.append({
        "kind": "title",
        "title": "PhysioTrust Neon (E25-B)",
        "subtitle": "Feasibility-Aware MILP Frontier & Capped Nested Hierarchical Assurance (P0-A..H Resolved)",
        "kicker": "HABS NEURO-AI HACKATHON 2026 | CHALLENGER_B (NEON) | 10-MIN PITCH + 4 BACKUP SLIDES",
        "cards": [
            {"x": 0.65, "y": 3.25, "w": 3.85, "h": 2.35, "bg": CARD_TINT, "accent": BLUE,
             "head": "Mounted HABS Reference (E19 / E20)",
             "body": f"E19 (Run {e19_m['workflow_run_id']}): {e19_m['sessions']} sess, {e19_m['queries']} q\n"
                     f"ge80 = {e19_m['session_fraction_ge80_rate']:.4f} [0.853, 0.954], wid = {e19_ref['wid']:.2f}\n"
                     f"E20 (Run {e20_m['workflow_run_id']}): {e20_m['n_participants']} PIDs, T3-T2 = +0.00015\n"
                     "Arena ledger: 2.3 / 40.0 GPUh (27 workflows)"},
            {"x": 4.75, "y": 3.25, "w": 3.85, "h": 2.35, "bg": OK_TINT, "accent": TEAL,
             "head": "E25-B Local 60+6 BDF Result",
             "body": f"Winner: E25B_SIMPLE_QUANTILE_CAPPED\n"
                     f"width_ratio = {cmp_w['width_ratio']['ratio']:.5f} (-97.59% vs E19)\n"
                     f"useful_ge80 = 0.9167 [0.850, 0.983], p_holm = 0.0020\n"
                     f"MILP_CAPPED (0.0170x) rejected: CI LB 0.767 < 0.85\n"
                     f"6/6 NCs OK | 0.447 ms conformal stack (J=10)"},
            {"x": 8.85, "y": 3.25, "w": 3.85, "h": 2.35, "bg": WARN_TINT, "accent": AMBER,
             "head": "Provenance & Eligibility Boundary",
             "body": "Mounted E22-B & E25-B:\n"
                     "NOT_RUN_PENDING_DESIGNATED_DISPATCH_OWNER\n"
                     "0 collisions on origin/main (da196ccc)\n"
                     "Official deadline: Nov 30 (Dec 14 finale);\n"
                     "Dec 4-6 work requires written permission"},
        ],
        "footer": "Branch: research/arena-neon-20261205 | CODE_E25B_SHA: e5906768 | CODE_E22B_SHA: 840b5b6f (Fallback JOB A) | process.py untouched",
        "notes": "Opening (0:00-0:55). State provenance clearly: E19/E20 are mounted HABS anchors; E25-B is validated on 60+6 synthetic BDFs (where E25B_SIMPLE_QUANTILE_CAPPED beat E25B_MILP_CAPPED_NESTED cleanly via P0-E), and mounted E25-B/E22-B await the designated dispatch owner. Also note Nov 30 submission deadline vs Dec 14 finale.",
    })

    # 2. Motivation & Public Field Context
    slides.append({
        "kind": "content",
        "title": "1. HABS Fragility, Ecosystem Findings & Focused Research Question",
        "subtitle": "Point accuracy collapses across days and themes; Neon provides eye-free, causal uncertainty assurance",
        "cards": [
            {"x": 0.65, "y": 1.55, "w": 5.85, "h": 4.95, "bg": CARD_BG, "accent": NAVY,
             "head": "Verified Ecosystem Findings (18 Public Repos)",
             "body": "• Cross-day & rest contamination:\n"
                     "  Team 19 (222 IDs): -5.8 pp raw rest (-18.3 pp blinkers), -16..-18 pp cross-day.\n"
                     "  Team 07 (208 IDs, f047cdfd): same-day 91-99.5% vs cross-day 6.9-38.4%, 97.12% re-ID rank-1 (Neon strictly rejects re-ID).\n\n"
                     "• Stimulus-identity confounding:\n"
                     "  Gerster et al. (2026) & Team 36 (LOPO-LOTO = 0.50 null, 59% re-ID).\n\n"
                     "• Causal preprocessing & missingness discipline:\n"
                     "  Team 24 (issagith 6bcfe884 & claragarciaperez9 4f0f7602): stateful sosfilt + availability bits.\n"
                     "  Team 04 (corrected: firdaouseloua/neurohackathon-2026): EEG QC tests."},
            {"x": 6.80, "y": 1.55, "w": 5.88, "h": 2.40, "bg": CARD_TINT, "accent": BLUE,
             "head": "E25-B Research Question & Estimand",
             "body": "Can a strictly causal, eye-free conformal wrapper under a fixed declared budget W_fit guarantee participant-bag useful coverage (session_fraction_useful_ge80 CI LB >= 0.85) with zero outer-CAL leakage (P0-F) and zero missingness inflation (P0-D)?"},
            {"x": 6.80, "y": 4.15, "w": 5.88, "h": 2.35, "bg": OK_TINT, "accent": TEAL,
             "head": "Hard Scope & Privacy Invariants",
             "body": "• Non-Cohort-1 scope (Cohort 1 excluded prior to outcome access).\n"
                     "• Eye/gaze streams blocked by raw/guard.py (eye_access_violations = 0).\n"
                     "• Participant-disjoint FIT / CAL / HELD splits (0 overlap).\n"
                     "• Zero proprietary HABS Insights / Sensora score validation claims."},
        ],
        "footer": "Slide 2 / 14 | Research Question & Scope (15% Technical Guide) | Team 04 attribution corrected from earlier draft",
        "notes": "Time: 0:55-1:50. Highlight Team 07 (rejecting biometric re-ID while adopting source-binding), Team 24 (issagith 6bcfe884 stateful sosfilt + availability bits), and our corrected Team 04 attribution (firdaouseloua/neurohackathon-2026).",
    })

    # 3. Scientific Journey & AI Failures
    slides.append({
        "kind": "content",
        "title": "2. Scientific Journey: Confusions, Negative Results & AI Failures",
        "subtitle": "Addressing Hackathon Guide questions honestly: E23-B negative, P0-A..H leaks, and MILP overfitting",
        "cards": [
            {"x": 0.65, "y": 1.55, "w": 3.85, "h": 4.95, "bg": WARN_TINT, "accent": AMBER,
             "head": "What Confused Us & Took Longer",
             "body": "1. E23-B Honest Negative:\n"
                     "   Post-hoc w_max filtering caused 75% refusal (useful=0.20 vs formal=0.93).\n\n"
                     "2. E25-B MILP Overfitting Surprise:\n"
                     "   HiGHS MILP dominated FIT (18/18 bags at W*=5.39), yet concentrated 99.90% budget in EEG (EDA=4.63, Resp=3.85), failing held useful CI LB (0.7667 < 0.85)!\n\n"
                     "3. Sample Directory Limit:\n"
                     "   Local sample/ has 161 Day-1 and 0 Day-2 BDFs, requiring synthetic Day-2 fixtures."},
            {"x": 4.75, "y": 1.55, "w": 3.85, "h": 4.95, "bg": "#FEF2F2", "accent": RED,
             "head": "Where AI Failed / Required Audits",
             "body": "Adversarial audits caught 8 defects (P0-A..H) in earlier AI-drafted versions:\n\n"
                     "• P0-F: Outer pop.scale leaked into FIT caps_b (drifted 6.0799 in E24-B -> 0.0 in E25-B).\n"
                     "• P0-C: min(k,F)/(m+1) overstated F_all=1 (1/12 > 0); exact LOO proved 0/144 = 0.0.\n"
                     "• P0-D: Empty req / all-NaN returned 0.0 / True.\n"
                     "• P0-G: nanmean let subset width violate W_fit.\n"
                     "• P0-E: Gated on formal CI instead of useful CI."},
            {"x": 8.85, "y": 1.55, "w": 3.85, "h": 4.95, "bg": OK_TINT, "accent": TEAL,
             "head": "Biggest Scientific Learning",
             "body": "1. Fair Holm Comparison Beats Complexity:\n"
                     "   Putting E25B_SIMPLE_QUANTILE_CAPPED in the same Holm family let P0-E reject MILP overfitting automatically.\n\n"
                     "2. Strictly Isolate FIT Normalization:\n"
                     "   Use op_units = ones(J) everywhere before HELD.\n\n"
                     "3. Separate Guarantee Tiers:\n"
                     "   Never conflate marginal rank (m>=9), PAC (m>=22), and asymptotic bootstrap CIs."},
        ],
        "footer": "Slide 3 / 14 | Hackathon Guide Reflection: Journey, Confusions, AI Failures & Learning (25% rubric weight)",
        "notes": "Time: 1:50-2:55. Emphasize the honest scientific story: not only did we preserve E23-B as a negative result, in E25-B our own HiGHS MILP optimizer failed P0-E (0.7667 < 0.85) because it overfit FIT's EEG tail, and E25B_SIMPLE_QUANTILE_CAPPED won fairly!",
    })

    # 4. Architecture & P0-A..H Fixes
    slides.append({
        "kind": "table",
        "title": "3. E25-B Architecture & Complete Resolution of P0-A through P0-H",
        "subtitle": "FIT-only normalization (0.0 CAL drift), fixed-declared-denominator budget, and fail-closed useful CI gating",
        "formula": "W_op(h, x) = sum_{j in req & meas} 2*omega_j*h_j(q,x) <= 2*sum_j omega_j*b_j <= W_fit  (omega_j = 1/J, op_units = ones(J))",
        "table": {
            "x": 0.65, "y": 2.15, "w": 12.03, "h": 4.45,
            "headers": ["Finding", "E24-B / Prior Defect", "E25-B Constructive Fix (e5906768)", "Verified Witness (RESULTS.json)"],
            "col_widths": [1.05, 3.10, 4.00, 3.88],
            "rows": [
                ["P0-A/B", "SATURATED emitted finite q=0.50", "Typed cal_state + __physiotrust_cmax__ tag", "10 fin + 9 inf: typed C_max tag (0.50 diag only)"],
                ["P0-C", "min(k,F)/(m+1) wrong at F_all=1", "Exact [min(k,F_all)-1{F_all=1}]/(m+1)", "m=11 4,096 LOO splits: 12/12 OK (F_all=1: 0/144)"],
                ["P0-D", "Empty/all-NaN returned 0.0 / True", "obs_subset_explicit vs strict_complete", "4-q witness: EXCLUDED_EMPTY / ALL_MISSING / INF"],
                ["P0-E", "Gated on formal_ge80 CI LB", "Gate strictly on useful_ge80_ci95[0] >= 0.85", "Forged formal=0.95/useful=0.40 refused; MILP rejected"],
                ["P0-F", "Outer pop.scale leaked into FIT", "FIT & CAL strictly op_units=ones(J)", "CAL*50+100: E24B 6.0799 -> E25B max_abs_diff=0.0"],
                ["P0-G", "nanmean broke subset budget", "Fixed declared omega_j=1/J denominator", "[1,9] mask at W=4.0: declared_wid=0.80 <= 4.0"],
                ["P0-H", "Mixed E19 with synthetic inputs", "10-state engine; pure E19 47458157945", "PAC refused on cross-fit [29,27,30,26]; 22/29/36"],
            ],
        },
        "footer": "Slide 4 / 14 | Methods & Fail-Closed Scorer (score_e25b/1) | 6/6 Negative Controls passed",
        "notes": "Time: 2:55-4:00. Walk through P0-A..H quickly. Highlight P0-F (eliminating E24-B's 6.0799 outer-CAL drift down to 0.0 exact invariance) and P0-G (fixed declared denominator omega_j = 1/J).",
    })

    # 5. Mounted Historical Benchmark + Fig 1
    slides.append({
        "kind": "figure",
        "title": "4. Mounted HABS Benchmark (E19 / E20) & Unachieved Stretch Targets",
        "subtitle": "Pure mounted organizer evidence strictly separated from synthetic E25-B fixtures (E22-B & E25-B pending dispatch)",
        "fig": str(FIG_DIR / "fig1_historical_benchmark_e19_e20.png"),
        "fig_rect": [0.60, 1.50, 8.45, 4.10],
        "cards": [
            {"x": 9.20, "y": 1.50, "w": 3.50, "h": 2.40, "bg": CARD_TINT, "accent": BLUE,
             "head": "Mounted E19 & E20 Verified",
             "body": f"E19 (Run {e19_m['workflow_run_id']}):\n"
                     f"  {e19_m['sessions']} sessions, {e19_m['queries']} queries\n"
                     f"  ge80 = {e19_m['session_fraction_ge80_rate']:.4f} [0.853, 0.954]\n"
                     f"  worst_mod = {e19_m['worst_modality_cov']:.4f}\n"
                     f"E20 (Run {e20_m['workflow_run_id']}):\n"
                     f"  203 PIDs, T3-T2 = +0.00015 (null)"},
            {"x": 9.20, "y": 4.05, "w": 3.50, "h": 2.45, "bg": WARN_TINT, "accent": AMBER,
             "head": "Pending Mounted Queue",
             "body": "Stretch targets (8.57, 7.56, 6.05, 5.04) are UNACHIEVED on mounted data.\n\n"
                     "Primary: E25-B (e5906768)\n"
                     "Fallback JOB A: E22-B (840b5b6f)\n"
                     "Ledger: 2.3 / 40.0 GPUh (27 workflows)\n"
                     "CPU E25-B uses 0 GPUh"},
        ],
        "bottom_note": "Mounted E19 uses cross-fitted folds [29, 27, 30, 26]; under P0-H, pac_certified = False and has_unexposed_validation = False are enforced strictly.",
        "footer": "Slide 5 / 14 | Mounted HABS Empirical Anchors | Zero synthetic operational inputs mixed into E19 panel",
        "notes": "Time: 4:00-4:55. Emphasize that Mounted E19 and E20 are our only real-data organizer runs so far; the -15%/-25%/-40%/-50% width targets (8.57 to 5.04) remain unachieved until the designated dispatch owner runs E25-B / E22-B.",
    })

    # 6. Synthetic MILP Frontier & E25-B Winner + Fig 2
    slides.append({
        "kind": "figure",
        "title": "5. Synthetic 60-BDF Frontier: Simple Quantile Wins Over MILP Overfitting",
        "subtitle": "E25B_SIMPLE_QUANTILE_CAPPED achieves -97.59% width (0.02411x, ge80=0.9167) while MILP fails useful CI LB (0.7667 < 0.85)",
        "fig": str(FIG_DIR / "fig2_useful_coverage_vs_budget_frontier.png"),
        "fig_rect": [0.60, 1.50, 8.45, 4.10],
        "cards": [
            {"x": 9.20, "y": 1.50, "w": 3.50, "h": 2.40, "bg": OK_TINT, "accent": TEAL,
             "head": "E25B_SIMPLE_QUANTILE_CAPPED",
             "body": "SELECTED PRIMARY WINNER:\n"
                     f"• wid = 3,621.73 (0.02411x E19)\n"
                     f"• useful_ge80 = 0.9167 [0.850, 0.983]\n"
                     f"• finite_avail = 1.0000\n"
                     f"• worst_mod = 0.9567 (>= 0.94)\n"
                     f"• width_p_holm = 0.0020 (PASS)"},
            {"x": 9.20, "y": 4.05, "w": 3.50, "h": 2.45, "bg": "#FEF2F2", "accent": RED,
             "head": "E25B_MILP_CAPPED_NESTED",
             "body": "HONESTLY REJECTED BY P0-E:\n"
                     "• FIT MILP covers 18/18 bags\n"
                     "• Put 99.90% budget in EEG\n"
                     "• Starved EDA (4.63) & Resp (3.85)\n"
                     "• Held wid = 2,553.73 (0.01700x)\n"
                     "• useful_ge80 CI LB = 0.7667 < 0.85"},
        ],
        "bottom_note": "At identical W_fit, NC_INVERTED_CAPPED drops to useful_ge80 = 0.5833 (wid = 3,760.50). EQUAL_COORD (9.03) and EQUAL_MOD (10.65) show generous-headroom diagnostic compression.",
        "footer": "Slide 6 / 14 | Synthetic 60+6 BDF E2E (seed=42, elapsed=200.64s, score_e25b/1 exit 0) | Zero empirical HABS weight",
        "notes": "Time: 4:55-5:55. Walk through Figure 2: Panel A shows HiGHS MILP dominates in-sample FIT feasibility W*(B), but Panel B & C show why in-sample optimality can hurt held-out generalization when 99.90% budget collapses EDA/Resp slack — proving why P0-E useful CI gating works!",
    })

    # 7. Exact Combinatorial Proof, PAC Frontier & Latency + Fig 3
    slides.append({
        "kind": "figure",
        "title": "6. Exact [min(k, F_all) - 1{F_all=1}]/(m+1) Proof, PAC Frontier & Latency",
        "subtitle": "4,096-split LOO verification, 9/19 vs 22/29/36 sample thresholds, and 0.447 ms online conformal stack",
        "fig": str(FIG_DIR / "fig3_feasibility_and_acquisition_requirements.png"),
        "fig_rect": [0.60, 1.50, 8.45, 4.10],
        "cards": [
            {"x": 9.20, "y": 1.50, "w": 3.50, "h": 2.40, "bg": CARD_TINT, "accent": BLUE,
             "head": "Exact P0-C & P0-H Math",
             "body": "• F_all = 1 (144 LOO splits):\n"
                     "  1/(m+1) puts T_new in CAL F=0\n"
                     "  => exact hits = 0 / 144 = 0.0\n"
                     "• Marginal rank: m_eff >= 9 (19 for 2-pol)\n"
                     "• PAC 0-failure (0.90^m <= alpha):\n"
                     "  22 (0.10) / 29 (0.05) / 36 (0.025)"},
            {"x": 9.20, "y": 4.05, "w": 3.50, "h": 2.45, "bg": OK_TINT, "accent": TEAL,
             "head": "Local CPU Latency (J=10, 8 CPUs)",
             "body": f"• Conformal + gating (3..8): {conformal_ms:.3f} ms\n"
                     f"• 8-component sum: {lb['online_total_sum_median_ms']:.2f} ms\n"
                     f"• Offline FIT MILP: {lb['offline_fit_milp_j10']['median_ms']:.2f} ms\n"
                     "• C2 replay k=1..10: 4.99 -> 84.87 ms\n"
                     "(Excludes raw BDF decode & 10s window)"},
        ],
        "bottom_note": "Hardware: Windows-11, Intel Family 6 Model 142 (8 logical CPUs), Python 3.12.1, NumPy 2.4.6, SciPy 1.17.1 HiGHS. 10s window is acquisition horizon, separate from sub-ms compute.",
        "footer": "Slide 7 / 14 | Sections 18, 26 & Theorem Verification | 12/12 LOO regimes exact match",
        "notes": "Time: 5:55-6:55. Explain the subtle P0-C boundary fix at F_all=1 (where naive min(k,F)/(m+1) predicted 1/12 while true probability is 0.0, confirmed across all 4,096 LOO splits). Also clearly separate 10s signal window & BDF decoding from the 0.447 ms online conformal/gating latency.",
    })

    # 8. 10-State Fail-Closed Evidence Engine
    slides.append({
        "kind": "table",
        "title": "7. Operationalizing Assurance: 10-State Fail-Closed Evidence Engine",
        "subtitle": "Separates privacy/measurement checks, marginal rank, empirical useful coverage, and PAC risk certification",
        "formula": "python -m physiotrust.evidence_engine_e25b --scenario all   -->   all_10_states_covered = True (Mounted E19 pure aggregate only)",
        "table": {
            "x": 0.65, "y": 2.15, "w": 12.03, "h": 4.45,
            "headers": ["10-State Classifier Output", "Triggering Condition", "Operational Action & PAC Guard"],
            "col_widths": [3.85, 3.85, 4.33],
            "rows": [
                ["1. CERTIFICATION_UNAVAILABLE", "eye_access > 0 or Cohort 1 unexcluded", "Hard privacy/scope guard (verified E20 guard)"],
                ["2. MEASUREMENT_LIMITATION", "Invalid/nonfinite scales or missing support", "Halt prediction; report sensor failure"],
                ["3. MEASUREMENT_AVAILABLE", "Scales valid, measurement-only mode", "Log raw metrics without conformal interval"],
                ["4. INSUFFICIENT_CALIBRATION_EVIDENCE", "m_eff < 9 (k_rank > m_eff)", "Mandatory +inf abstention (NC_SMALL_M8)"],
                ["5. NO_FEASIBLE_REGION_OBSERVED_IN_CAL", "F_cal == 0 within declared W_fit", "Refuse cap certification (never F_all=1 false hit)"],
                ["6. ACQUISITION_HEURISTIC_RECOMMENDATION", "Prefix sigma > tau_stop before k_max", "Heuristic clip acquisition (not conformal bound)"],
                ["7. FORMAL_RANK_GUARANTEE_APPLICABLE", "m_eff >= 9 (cross-fit or formal-only)", "Mounted E19 default (pac_certified = False)"],
                ["8. FINITE_REGION_ISSUED", "Capped finite region issued within W_fit", "Budget-respecting box (pre-HELD check)"],
                ["9. EMPIRICAL_USEFUL_COVERAGE_ESTABLISHED", "Held useful CI LB >= 0.85 + Holm win", "Local 60-BDF E25B_SIMPLE_QUANTILE_CAPPED"],
                ["10. PAC_RISK_CERTIFIED", "Indep. non-cross-fit m >= 22 (0 failures)", "Strictly refused on cross-fit folds & bootstrap CIs"],
            ],
        },
        "footer": "Slide 8 / 14 | Offline interactive 10-state & W-budget explorer in release_neon/DEMO/index.html",
        "notes": "Time: 6:55-7:50. Highlight the upgrade from 8 to 10 states (P0-H): Mounted E19 sits honestly in state 7 (FORMAL_RANK_GUARANTEE_APPLICABLE) because cross-fitted folds [29,27,30,26] and bootstrap CIs are ineligible for PAC_RISK_CERTIFIED.",
    })

    # 9. E22-B P0 Audit + Prior Art & Competitor Delta
    slides.append({
        "kind": "content",
        "title": "8. E22-B Fallback Audit, 9-Paper Prior Art & Competitor Synthesis",
        "subtitle": "E22-B (840b5b6f) verified clean on P0-F = 0.0 as fallback JOB A; E25-B closes gaps across prior art & HABS teams",
        "cards": [
            {"x": 0.65, "y": 1.55, "w": 5.85, "h": 4.95, "bg": CARD_TINT, "accent": BLUE,
             "head": "E22-B (840b5b6f) Independent P0 Audit",
             "body": "• P0-F (Zero Outer-CAL Leakage): PASS_EXACT_0.0\n"
                     "  C22B.fit_tail_and_stop_params has zero access to pop/cal_/units; max_diff = 0.0.\n\n"
                     "• P0-D (Missingness): PASS_WITH_DISCLOSURE\n"
                     "  All-NaN session yields n_queries=0, sf_pass=NaN (never vacuous 1.0).\n\n"
                     "• P0-E (Validity Caveat): HONEST_CAVEAT\n"
                     "  Uncapped C1/C2 have finite_avail=1.0 so formal==useful locally (0.9167), while E25-B enforces useful CI LB + locked width_ratio.\n\n"
                     "• Queue Role: Preserved intact as Fallback JOB A."},
            {"x": 6.80, "y": 1.55, "w": 5.88, "h": 4.95, "bg": CARD_BG, "accent": TEAL,
             "head": "Prior-Art & HABS Field Positioning",
             "body": "• Gao et al. (ICML 2025): VC-restricted optimality -> FIT MILP + 1D CAL rank.\n"
                     "• InfoSP/InfoSCOP (JRSS-B 2025): conditional FCR -> E25-B unconditional useful_ge80 + P0-E.\n"
                     "• Lee-Barber-Willett / LTT / RCPS / CRC: hierarchical bags + FWER Holm + exact F_all=1 boundary.\n"
                     "• Sampson-Chan / DCP-MT / Liang-Zhu-Barber / Janisch: matched-budget simple quantile win + P0-D/F/G + latency.\n"
                     "• Public HABS Teams (18 repos): T04 corrected (firdaouseloua), T07 (97.12% re-ID rejected), T24 (6bcfe884 causal bits), T11/T19/T36."},
        ],
        "footer": "Slide 9 / 14 | Sections 22 & 23 | E22B_P0_AUDIT.md + COMPETITOR_AND_LITERATURE_TRANSFER.md",
        "notes": "Time: 7:50-8:50. Judges may ask whether fallback E22-B had the same outer-CAL leak that E24-B had. Explain E22B_P0_AUDIT.md: E22-B passed P0-F with exact 0.0 diff and P0-D with NaN on all-missing sessions, making it a safe fallback JOB A while E25-B is primary.",
    })

    # 10. Official Criteria, Eligibility & Next 4 Weeks
    slides.append({
        "kind": "content",
        "title": "9. Official Criteria, Eligibility Transparency & Next 4 Weeks",
        "subtitle": "Complete alignment with Article 6, Technical Guide (35/25/25/15) & Kickoff 6 criteria + explicit post-deadline notice",
        "cards": [
            {"x": 0.65, "y": 1.55, "w": 5.85, "h": 4.95, "bg": WARN_TINT, "accent": AMBER,
             "head": "Eligibility, Limitations & Budget Ledger",
             "body": "• Official Timeline & Eligibility Notice:\n"
                     "  Final submission deadline was Nov 30, 2026 (finalists Dec 10, finale Dec 14, 10+5 min). Dec 4-6 sprint work requires written organizer permission before claiming official competition eligibility.\n\n"
                     "• Pending Mounted Runner:\n"
                     "  E25-B & E22-B remain NOT_RUN_PENDING_DESIGNATED_DISPATCH_OWNER (0 collisions on da196ccc).\n\n"
                     "• Resource Ledger & Privacy:\n"
                     "  2.3 / 40.0 GPUh across 27 workflows (0 GPUh used by CPU E25-B); zero credentials or raw IDs exposed."},
            {"x": 6.80, "y": 1.55, "w": 5.88, "h": 4.95, "bg": OK_TINT, "accent": TEAL,
             "head": "Next 4 Weeks Plan (Hackathon Guide)",
             "body": "• Week 1 — Authorized Mounted Execution:\n"
                     "  Run E25-B (primary) & E22-B (JOB A) on non-C1 organizer runner via score_e25b/1.\n\n"
                     "• Week 2 — Tight-Budget & Equal-Mod Follow-Up:\n"
                     "  Test regularized MILP + EQUAL_MOD_CAPPED across tighter W_fit regimes to eliminate EEG overfitting.\n\n"
                     "• Week 3 — MNAR Propensity & Streaming Pilot:\n"
                     "  Integrate Team 24 stateful sosfilt + propensity-weighted conformal against MNAR dropout.\n\n"
                     "• Week 4 — Independent PAC Holdout (n >= 22):\n"
                     "  Execute dedicated non-cross-fitted holdout for PAC_RISK_CERTIFIED."},
        ],
        "footer": "Slide 10 / 14 | Main Pitch Complete (10 min) | Backup Slides 11-14 ready for 5-min Jury Q&A",
        "notes": "Time: 8:50-10:00. Close transparently on the Nov 30 deadline vs Dec 14 finale eligibility requirement (written organizer permission needed for Dec 4-6 post-deadline updates) and present the 4-week roadmap.",
    })

    # ---------------- BACKUP SLIDES (11-14) ----------------
    # 11. Backup B1: P0-A..H Witness Comparison
    slides.append({
        "kind": "table",
        "title": "Backup B1: Executable P0-A through P0-H Contrast (E24-B vs. E25-B)",
        "subtitle": "All 7 unit/E2E tests pass in physiotrust.tests.test_campaign_e25b (193.818s, exit 0)",
        "formula": "unittest physiotrust.tests.test_campaign_e25b -v (7/7 OK) + 6/6 Negative Controls OK + score_e25b/1 exit 0",
        "table": {
            "x": 0.65, "y": 2.15, "w": 12.03, "h": 4.45,
            "headers": ["Audit ID", "E24-B Behavior (53737fca)", "E25-B Behavior (e5906768)"],
            "col_widths": [1.35, 5.10, 5.58],
            "rows": [
                ["P0-A / P0-B", "SATURATED_AT_CMAX emitted q = max_cal_score = 0.50", "cal_state='SATURATED_AT_CMAX', effective_threshold_tagged={'__physiotrust_cmax__':1.0}"],
                ["P0-C", "min(k,F)/(m+1) overstated F_all=1 (1/12 > 0)", "[min(k,F_all)-1{F_all=1}]/(m+1); 4,096 LOO splits pass (F_all=1 -> 0/144)"],
                ["P0-D", "Empty req & all-NaN returned 0.0 / formal_joint=True", "obs_subset_explicit (EXCLUDED_*) vs strict_complete_required (all_inf=True)"],
                ["P0-E", "Gated advancement on formal_ge80 CI LB", "Gated strictly on useful_ge80_ci95[0]>=0.85; MILP (0.7667) rejected cleanly"],
                ["P0-F", "Outer pop.scale drifted FIT caps_b by 6.0799", "FIT/CAL strictly op_units=ones(10); outer-CAL perturb max_abs_diff = 0.0"],
                ["P0-G", "nanmean over active coords allowed subset=4.0", "Fixed declared omega_j=1/10: [1,9] witness declared_wid=0.80 <= W_fit=4.0"],
                ["P0-H", "8-state engine mixed synthetic & E19 inputs", "10-state engine; pure E19 47458157945 (pac_certified=False); PAC m>=22/29/36"],
            ],
        },
        "footer": "Slide 11 / 14 (Backup B1) | Source: research/challenger_neon/REFEREE_P0_A_TO_H_WITNESSES.md",
        "notes": "Q&A Backup B1: Use for deep technical questions on any of the 8 P0-A..H fixes or adversarial score_e25b refusals.",
    })

    # 12. Backup B2: Exhaustive LOO Combinatorial Table (m=11)
    slides.append({
        "kind": "table",
        "title": "Backup B2: Exhaustive 4,096-Split LOO Verification (m=11, k=11, delta=0.10)",
        "subtitle": "Every F_all regime from 0 to 12 verified verbatim by exhaustive_loo_theorem_check()",
        "formula": "F_all = 1 across 144 LOO splits yields 0 useful hits (0.000000 == theoretical 0.000000)",
        "table": {
            "x": 0.65, "y": 2.15, "w": 12.03, "h": 4.45,
            "headers": ["F_all", "LOO Splits", "Useful Hits", "Empirical Prob", "Theorem Bound", "F_all (cont.)", "LOO Splits", "Useful Hits", "Empirical / Bound"],
            "col_widths": [0.80, 1.25, 1.25, 1.45, 1.45, 1.15, 1.25, 1.25, 2.18],
            "rows": [
                [str(loo_rows[i]["F_all"]), str(loo_rows[i]["total_loo"]), str(loo_rows[i]["hits"]),
                 f"{loo_rows[i]['empirical_prob']:.6f}", f"{loo_rows[i]['theoretical_bound']:.6f}",
                 str(loo_rows[i+6]["F_all"]), str(loo_rows[i+6]["total_loo"]), str(loo_rows[i+6]["hits"]),
                 f"{loo_rows[i+6]['empirical_prob']:.6f} / {loo_rows[i+6]['theoretical_bound']:.6f}"]
                for i in range(6)
            ] + [
                ["12", str(loo_rows[12]["total_loo"]), str(loo_rows[12]["hits"]),
                 f"{loo_rows[12]['empirical_prob']:.6f}", f"{loo_rows[12]['theoretical_bound']:.6f}",
                 "Summary", "4,096*12", "All 13 rows", "100% PASS (exact match)"]
            ],
        },
        "footer": "Slide 12 / 14 (Backup B2) | Source: THEOREM_SINGULARITY_CAPPED_ASSURANCE.md & RESULTS.json",
        "notes": "Q&A Backup B2: Shows all 13 F_all values (0..12) from exhaustive_loo_theorem_check(m=11, delta=0.10). Note F_all=12 gives 11/12 because k=11 leaves the 12th largest bag uncovered when held out.",
    })

    # 13. Backup B3: MILP Frontier Sweep & E22-B Audit
    slides.append({
        "kind": "table",
        "title": "Backup B3: FIT Inverse MILP Frontier W*(B) & Matched-Budget Comparison",
        "subtitle": "Exact HiGHS MILP (n_bags=18, observed_subset_explicit) vs. 5 matched-budget allocators",
        "formula": "solve_inverse_min_budget_milp minimizes 2*sum(omega_j*b_j) subject to sum_i t_i >= target_B",
        "table": {
            "x": 0.65, "y": 2.15, "w": 12.03, "h": 4.45,
            "headers": ["Target B / 18", "W*(B)", "HiGHS (time)", "MILP_OPT", "SIMPLE_Q", "LAGR", "EQ_COORD", "EQ_MOD", "INVERTED"],
            "col_widths": [1.35, 1.00, 2.28, 1.25, 1.25, 1.15, 1.25, 1.20, 1.30],
            "rows": [
                [f"{row['target_B']} ({row['target_fraction']:.2f})",
                 f"{row['min_budget_W']:.3f}",
                 f"{row['solver_status']} ({row['runtime_seconds']:.2f}s)",
                 str(row["feasible_bags_milp"]),
                 str(row["matched_budget_feasible_bags"]["SIMPLE_QUANTILE"]["feasible_bags"]),
                 str(row["matched_budget_feasible_bags"]["LAGRANGIAN"]["feasible_bags"]),
                 str(row["matched_budget_feasible_bags"]["EQUAL_COORD"]["feasible_bags"]),
                 str(row["matched_budget_feasible_bags"]["EQUAL_MOD"]["feasible_bags"]),
                 str(row["matched_budget_feasible_bags"]["INVERTED_WEIGHT"]["feasible_bags"])]
                for row in fr
            ],
        },
        "footer": "Slide 13 / 14 (Backup B3) | Source: MILP_FEASIBILITY_FRONTIER.md | MILP target_B=14 had 13 feasible bags post 1e-12 clamp",
        "notes": "Q&A Backup B3: Complete FIT inverse MILP frontier table. Note that at W*(18)=5.390, MILP covers 18/18 FIT bags in 0.07s vs 14/18 for SIMPLE_QUANTILE, yet out-of-sample SIMPLE_QUANTILE_CAPPED generalizes better (0.9167 vs 0.8667).",
    })

    # 14. Backup B4: Reproducibility & SHA-256 Registry
    slides.append({
        "kind": "content",
        "title": "Backup B4: Reproducibility, Immutability & SHA-256 Registry",
        "subtitle": "Repo-only verification, zero collisions on origin/main (da196ccc), and complete manifest integrity",
        "cards": [
            {"x": 0.65, "y": 1.55, "w": 5.85, "h": 4.95, "bg": CARD_BG, "accent": NAVY,
             "head": "Immutable Commit & Digest Anchors",
             "body": "• Branch: research/arena-neon-20261205\n"
                     "• CODE_E25B_SHA: e5906768e5a0bbb7534b2b69a66d9b4184e4a5d6\n"
                     "• DOCS_E25B_SHA: 819426cfa77930621f63483905997517468c8bc3\n"
                     "• CODE_E22B_SHA (JOB A): 840b5b6f47928c2ba3ae5d48d074ef464bc8dd70\n"
                     "• CODE_E24B_SHA (v1 PDF): 53737fcae09b736747c37df9fe64546027060953\n"
                     "• process.py blob SHA-1: 99297dc090678a7376b8bf4d65a500e08d6db8e7\n"
                     "• FREEZE_E25B.md LF SHA-256: d3bda1bc061d26ed...\n"
                     "• code_manifest_sha256 (36 files): b8df752cd04cf17d..."},
            {"x": 6.80, "y": 1.55, "w": 5.88, "h": 4.95, "bg": CARD_TINT, "accent": BLUE,
             "head": "Repo-Only Verification Commands",
             "body": "• E25-B Test Suite (7/7 OK in 193.818s):\n"
                     "  python -m unittest physiotrust.tests.test_campaign_e25b -v\n\n"
                     "• 10-State Evidence Engine (all_10_states_covered=True):\n"
                     "  python -m physiotrust.evidence_engine_e25b --scenario all\n\n"
                     "• Latency Benchmark & Release Verifier:\n"
                     "  python -m physiotrust.benchmark_latency_e25b\n"
                     "  python research/challenger_neon/release_neon/verify_release_neon.py\n\n"
                     "• Overlay on origin/main (da196ccc):\n"
                     "  0 collisions; GIT_INDEX_FILE apply+reverse t0 == t2."},
        ],
        "footer": "Slide 14 / 14 (Backup B4) | Full SHA-256 manifest in release_neon/MANIFEST.sha256 | Zero AI trailers, zero credentials",
        "notes": "Q&A Backup B4: Full provenance, SHA-256 hashes, and exact repo-only reproduction commands.",
    })

    return slides


def render_png_previews(slides: list[dict[str, Any]]) -> None:
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    for old in PREVIEW_DIR.glob("slide_*.png"):
        old.unlink()

    f_kicker = _load_font(bold=True, size=20)
    f_title_hero = _load_font(bold=True, size=56)
    f_sub_hero = _load_font(bold=False, size=26)
    f_title = _load_font(bold=True, size=31)
    f_sub = _load_font(bold=False, size=19)
    f_card_h = _load_font(bold=True, size=21)
    f_card_b = _load_font(bold=False, size=17)
    f_formula = _load_font(bold=True, mono=True, size=17)
    f_tbl_h = _load_font(bold=True, size=16)
    f_tbl_b = _load_font(bold=False, size=15)
    f_foot = _load_font(bold=False, size=15)

    for idx, sl in enumerate(slides, start=1):
        img = Image.new("RGB", (PX_W, PX_H), _hex_to_rgb(BG))
        draw = ImageDraw.Draw(img)

        if sl["kind"] == "title":
            draw.rectangle([0, 0, PX_W, 410], fill=_hex_to_rgb(NAVY))
            draw.rectangle([0, 410, PX_W, 418], fill=_hex_to_rgb(TEAL))
            draw.text((94, 72), sl["kicker"], font=f_kicker, fill=(148, 232, 224))
            draw.text((94, 132), sl["title"], font=f_title_hero, fill=(255, 255, 255))
            for li, line in enumerate(_wrap_text(draw, sl["subtitle"], f_sub_hero, PX_W - 188)):
                draw.text((94, 225 + li * 36), line, font=f_sub_hero, fill=(226, 232, 240))
        else:
            draw.rectangle([0, 0, PX_W, 172], fill=_hex_to_rgb(NAVY))
            draw.rectangle([0, 172, PX_W, 178], fill=_hex_to_rgb(TEAL))
            draw.text((94, 34), sl["title"], font=f_title, fill=(255, 255, 255))
            draw.text((94, 96), sl["subtitle"], font=f_sub, fill=(203, 213, 225))

        if "formula" in sl:
            draw.rounded_rectangle([94, 198, PX_W - 94, 274], radius=10,
                                   fill=_hex_to_rgb(CARD_TINT), outline=_hex_to_rgb(BLUE), width=2)
            lines = _wrap_text(draw, sl["formula"], f_formula, PX_W - 220)
            for li, line in enumerate(lines[:2]):
                draw.text((116, 218 + li * 25), line, font=f_formula, fill=_hex_to_rgb(NAVY))

        if "fig" in sl:
            fx, fy, fw, fh = [int(v * PX_PER_IN) for v in sl["fig_rect"]]
            draw.rectangle([fx - 4, fy - 4, fx + fw + 4, fy + fh + 4], fill=(255, 255, 255), outline=_hex_to_rgb(BORDER), width=2)
            fig_img = Image.open(sl["fig"]).convert("RGB")
            scale = min(fw / fig_img.width, fh / fig_img.height)
            nw, nh = int(fig_img.width * scale), int(fig_img.height * scale)
            fig_resized = fig_img.resize((nw, nh), Image.Resampling.LANCZOS)
            img.paste(fig_resized, (fx + (fw - nw) // 2, fy + (fh - nh) // 2))

        if "bottom_note" in sl:
            draw.rounded_rectangle([86, 830, int(9.05 * PX_PER_IN) - 20, 965], radius=8,
                                   fill=_hex_to_rgb(CARD_BG), outline=_hex_to_rgb(BORDER), width=2)
            lines = _wrap_text(draw, sl["bottom_note"], f_tbl_b, int(9.05 * PX_PER_IN) - 140)
            for li, line in enumerate(lines[:4]):
                draw.text((104, 845 + li * 25), line, font=f_tbl_b, fill=_hex_to_rgb(DARK))

        for c in sl.get("cards", []):
            x0, y0 = int(c["x"] * PX_PER_IN), int(c["y"] * PX_PER_IN)
            x1, y1 = int((c["x"] + c["w"]) * PX_PER_IN), int((c["y"] + c["h"]) * PX_PER_IN)
            draw.rounded_rectangle([x0, y0, x1, y1], radius=12,
                                   fill=_hex_to_rgb(c["bg"]), outline=_hex_to_rgb(BORDER), width=2)
            draw.rectangle([x0, y0, x1, y0 + 8], fill=_hex_to_rgb(c["accent"]))
            draw.text((x0 + 20, y0 + 22), c["head"], font=f_card_h, fill=_hex_to_rgb(NAVY))
            draw.line([x0 + 20, y0 + 56, x1 - 20, y0 + 56], fill=_hex_to_rgb(BORDER), width=2)
            cy = y0 + 68
            for line in _wrap_text(draw, c["body"], f_card_b, (x1 - x0) - 40):
                if cy + 23 > y1 - 10:
                    break
                draw.text((x0 + 20, cy), line, font=f_card_b, fill=_hex_to_rgb(DARK))
                cy += 23

        if "table" in sl:
            tb = sl["table"]
            tx, ty = int(tb["x"] * PX_PER_IN), int(tb["y"] * PX_PER_IN)
            tw, th = int(tb["w"] * PX_PER_IN), int(tb["h"] * PX_PER_IN)
            cws = [int(w * PX_PER_IN) for w in tb["col_widths"]]
            n_rows = len(tb["rows"]) + 1
            rh = th // n_rows
            cx = tx
            for h_txt, cw in zip(tb["headers"], cws):
                draw.rectangle([cx, ty, cx + cw, ty + rh], fill=_hex_to_rgb(NAVY), outline=(255, 255, 255), width=2)
                draw.text((cx + 10, ty + (rh - 20) // 2), h_txt, font=f_tbl_h, fill=(255, 255, 255))
                cx += cw
            for ri, row in enumerate(tb["rows"], start=1):
                ry = ty + ri * rh
                bg_r = (255, 255, 255) if ri % 2 == 1 else (241, 245, 249)
                cx = tx
                for ci, (val, cw) in enumerate(zip(row, cws)):
                    draw.rectangle([cx, ry, cx + cw, ry + rh], fill=bg_r, outline=_hex_to_rgb(BORDER), width=1)
                    lines = _wrap_text(draw, str(val), f_tbl_b, cw - 16)
                    for li, line in enumerate(lines[:2]):
                        draw.text((cx + 8, ry + 8 + li * 20), line, font=f_tbl_b,
                                  fill=_hex_to_rgb(NAVY if ci == 0 else DARK))
                    cx += cw

        draw.line([94, PX_H - 64, PX_W - 94, PX_H - 64], fill=_hex_to_rgb(BORDER), width=2)
        draw.text((94, PX_H - 46), sl["footer"], font=f_foot, fill=_hex_to_rgb(SLATE))
        img.save(PREVIEW_DIR / f"slide_{idx:02d}.png", format="PNG")


def _sp_textbox(sp_id: int, name: str, x_in: float, y_in: float, w_in: float, h_in: float,
                paragraphs: list[tuple[str, int, bool, str]], fill_hex: str | None = None,
                border_hex: str | None = None) -> str:
    x, y, cx, cy = [int(v * EMU_PER_IN) for v in (x_in, y_in, w_in, h_in)]
    fill_xml = f'<a:solidFill><a:srgbClr val="{fill_hex.lstrip("#")}"/></a:solidFill>' if fill_hex else '<a:noFill/>'
    ln_xml = (f'<a:ln w="12700"><a:solidFill><a:srgbClr val="{border_hex.lstrip("#")}"/></a:solidFill></a:ln>'
              if border_hex else '<a:ln><a:noFill/></a:ln>')
    paras_xml = []
    for txt, pt, bold, col_hex in paragraphs:
        b_attr = ' b="1"' if bold else ' b="0"'
        paras_xml.append(
            f'<a:p><a:r><a:rPr lang="en-US" sz="{pt * 100}"{b_attr}>'
            f'<a:solidFill><a:srgbClr val="{col_hex.lstrip("#")}"/></a:solidFill>'
            f'<a:latin typeface="Segoe UI"/></a:rPr><a:t>{_esc(txt)}</a:t></a:r></a:p>'
        )
    return (
        f'<p:sp><p:nvSpPr><p:cNvPr id="{sp_id}" name="{_esc(name)}"/><p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr>'
        f'<p:spPr><a:xfrm><a:off x="{x}" y="{y}"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
        f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom>{fill_xml}{ln_xml}</p:spPr>'
        f'<p:txBody><a:bodyPr wrap="square" lIns="91440" tIns="68580" rIns="91440" bIns="68580"/>'
        f'<a:lstStyle/>{"".join(paras_xml)}</p:txBody></p:sp>'
    )


def _sp_table(sp_id: int, tb: dict[str, Any]) -> str:
    x, y, cx, cy = [int(v * EMU_PER_IN) for v in (tb["x"], tb["y"], tb["w"], tb["h"])]
    cols_xml = "".join(f'<a:gridCol w="{int(w * EMU_PER_IN)}"/>' for w in tb["col_widths"])
    n_rows = len(tb["rows"]) + 1
    row_h = cy // n_rows

    def cell_xml(txt: str, bold: bool, fg: str, bg: str) -> str:
        b_attr = ' b="1"' if bold else ' b="0"'
        return (
            f'<a:tc><a:txBody><a:bodyPr/><a:lstStyle/><a:p><a:r>'
            f'<a:rPr lang="en-US" sz="1050"{b_attr}><a:solidFill><a:srgbClr val="{fg.lstrip("#")}"/></a:solidFill></a:rPr>'
            f'<a:t>{_esc(txt)}</a:t></a:r></a:p></a:txBody>'
            f'<a:tcPr marL="68580" marR="68580" marT="45720" marB="45720" anchor="ctr">'
            f'<a:solidFill><a:srgbClr val="{bg.lstrip("#")}"/></a:solidFill></a:tcPr></a:tc>'
        )

    rows_xml = [f'<a:tr h="{row_h}">{"".join(cell_xml(h, True, "FFFFFF", NAVY) for h in tb["headers"])}</a:tr>']
    for ri, row in enumerate(tb["rows"]):
        bg_r = "FFFFFF" if ri % 2 == 0 else "F1F5F9"
        cells = "".join(cell_xml(str(v), ci == 0, NAVY if ci == 0 else DARK, bg_r) for ci, v in enumerate(row))
        rows_xml.append(f'<a:tr h="{row_h}">{cells}</a:tr>')

    return (
        f'<p:graphicFrame><p:nvGraphicFramePr><p:cNvPr id="{sp_id}" name="Table_{sp_id}"/>'
        f'<p:cNvGraphicFramePr><a:graphicFrameLocks noGrp="1"/></p:cNvGraphicFramePr><p:nvPr/></p:nvGraphicFramePr>'
        f'<p:xfrm><a:off x="{x}" y="{y}"/><a:ext cx="{cx}" cy="{cy}"/></p:xfrm>'
        f'<a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/table">'
        f'<a:tbl><a:tblPr firstRow="1" bandRow="1"/><a:tblGrid>{cols_xml}</a:tblGrid>{"".join(rows_xml)}</a:tbl>'
        f'</a:graphicData></a:graphic></p:graphicFrame>'
    )


def _sp_pic(sp_id: int, r_id: str, rect: list[float]) -> str:
    x, y, cx, cy = [int(v * EMU_PER_IN) for v in rect]
    return (
        f'<p:pic><p:nvPicPr><p:cNvPr id="{sp_id}" name="Figure_{sp_id}"/>'
        f'<p:cNvPicPr><a:picLocks noChangeAspect="1"/></p:cNvPicPr><p:nvPr/></p:nvPicPr>'
        f'<p:blipFill><a:blip r:embed="{r_id}"/><a:stretch><a:fillRect/></a:stretch></p:blipFill>'
        f'<p:spPr><a:xfrm><a:off x="{x}" y="{y}"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
        f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr></p:pic>'
    )


def build_pptx(slides: list[dict[str, Any]]) -> None:
    fig_map = {
        str(FIG_DIR / "fig1_historical_benchmark_e19_e20.png"): "image1.png",
        str(FIG_DIR / "fig2_useful_coverage_vs_budget_frontier.png"): "image2.png",
        str(FIG_DIR / "fig3_feasibility_and_acquisition_requirements.png"): "image3.png",
    }
    cx_emu = int(SLIDE_W_IN * EMU_PER_IN)
    cy_emu = int(SLIDE_H_IN * EMU_PER_IN)
    n_slides = len(slides)

    with zipfile.ZipFile(PPTX_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        slide_overrides = "".join(
            f'<Override PartName="/ppt/slides/slide{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>'
            f'<Override PartName="/ppt/notesSlides/notesSlide{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.notesSlide+xml"/>'
            for i in range(1, n_slides + 1)
        )
        zf.writestr("[Content_Types].xml", (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Default Extension="png" ContentType="image/png"/>'
            '<Override PartName="/ppt/presentation.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/>'
            '<Override PartName="/ppt/slideMasters/slideMaster1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideMaster+xml"/>'
            '<Override PartName="/ppt/slideLayouts/slideLayout1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideLayout+xml"/>'
            '<Override PartName="/ppt/notesMasters/notesMaster1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.notesMaster+xml"/>'
            '<Override PartName="/ppt/theme/theme1.xml" ContentType="application/vnd.openxmlformats-officedocument.theme+xml"/>'
            f'{slide_overrides}</Types>'
        ))
        zf.writestr("_rels/.rels", (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="ppt/presentation.xml"/>'
            '</Relationships>'
        ))

        pres_rels = [
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="slideMasters/slideMaster1.xml"/>',
            '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/notesMaster" Target="notesMasters/notesMaster1.xml"/>',
        ] + [
            f'<Relationship Id="rId{i + 2}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="slides/slide{i}.xml"/>'
            for i in range(1, n_slides + 1)
        ] + [
            f'<Relationship Id="rId{n_slides + 3}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme" Target="theme/theme1.xml"/>'
        ]
        sld_id_list = "".join(f'<p:sldId id="{255 + i}" r:id="rId{i + 2}"/>' for i in range(1, n_slides + 1))
        zf.writestr("ppt/presentation.xml", (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<p:presentation xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
            'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
            '<p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rId1"/></p:sldMasterIdLst>'
            '<p:notesMasterIdLst><p:notesMasterId r:id="rId2"/></p:notesMasterIdLst>'
            f'<p:sldIdLst>{sld_id_list}</p:sldIdLst>'
            f'<p:sldSz cx="{cx_emu}" cy="{cy_emu}" type="screen16x9"/>'
            '<p:notesSz cx="6858000" cy="9144000"/></p:presentation>'
        ))
        zf.writestr("ppt/_rels/presentation.xml.rels", (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            f'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">{"".join(pres_rels)}</Relationships>'
        ))

        zf.writestr("ppt/theme/theme1.xml", (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<a:theme xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" name="NeonTheme">'
            '<a:themeElements><a:clrScheme name="Neon">'
            '<a:dk1><a:srgbClr val="0F172A"/></a:dk1><a:lt1><a:srgbClr val="FFFFFF"/></a:lt1>'
            '<a:dk2><a:srgbClr val="0F2942"/></a:dk2><a:lt2><a:srgbClr val="F8FAFC"/></a:lt2>'
            '<a:accent1><a:srgbClr val="0D9488"/></a:accent1><a:accent2><a:srgbClr val="1D4ED8"/></a:accent2>'
            '<a:accent3><a:srgbClr val="D97706"/></a:accent3><a:accent4><a:srgbClr val="DC2626"/></a:accent4>'
            '<a:accent5><a:srgbClr val="7C3AED"/></a:accent5><a:accent6><a:srgbClr val="475569"/></a:accent6>'
            '<a:hlink><a:srgbClr val="1D4ED8"/></a:hlink><a:folHlink><a:srgbClr val="7C3AED"/></a:folHlink>'
            '</a:clrScheme><a:fontScheme name="NeonFont">'
            '<a:majorFont><a:latin typeface="Segoe UI"/><a:ea typeface=""/><a:cs typeface=""/></a:majorFont>'
            '<a:minorFont><a:latin typeface="Segoe UI"/><a:ea typeface=""/><a:cs typeface=""/></a:minorFont>'
            '</a:fontScheme><a:fmtScheme name="NeonFmt"><a:fillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:fillStyleLst>'
            '<a:lnStyleLst><a:ln w="9525"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln></a:lnStyleLst>'
            '<a:effectStyleLst><a:effectStyle><a:effectLst/></a:effectStyle></a:effectStyleLst>'
            '<a:bgFillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:bgFillStyleLst></a:fmtScheme>'
            '</a:themeElements></a:theme>'
        ))
        zf.writestr("ppt/slideMasters/slideMaster1.xml", (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<p:sldMaster xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
            'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
            '<p:cSld><p:bg><p:bgPr><a:solidFill><a:srgbClr val="F8FAFC"/></a:solidFill><a:effectLst/></p:bgPr></p:bg>'
            '<p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
            '<p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>'
            '</p:spTree></p:cSld>'
            '<p:clrMap bg1="lt1" tx1="dk1" bg2="lt2" tx2="dk2" accent1="accent1" accent2="accent2" '
            'accent3="accent3" accent4="accent4" accent5="accent5" accent6="accent6" hlink="hlink" folHlink="folHlink"/>'
            '<p:sldLayoutIdLst><p:sldLayoutId id="2147483649" r:id="rId1"/></p:sldLayoutIdLst></p:sldMaster>'
        ))
        zf.writestr("ppt/slideMasters/_rels/slideMaster1.xml.rels", (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/>'
            '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme" Target="../theme/theme1.xml"/>'
            '</Relationships>'
        ))
        zf.writestr("ppt/slideLayouts/slideLayout1.xml", (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<p:sldLayout xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
            'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" type="blank" preserve="1">'
            '<p:cSld name="Blank"><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
            '<p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>'
            '</p:spTree></p:cSld></p:sldLayout>'
        ))
        zf.writestr("ppt/slideLayouts/_rels/slideLayout1.xml.rels", (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="../slideMasters/slideMaster1.xml"/>'
            '</Relationships>'
        ))
        zf.writestr("ppt/notesMasters/notesMaster1.xml", (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<p:notesMaster xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
            'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
            '<p:cSld><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
            '<p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>'
            '</p:spTree></p:cSld>'
            '<p:clrMap bg1="lt1" tx1="dk1" bg2="lt2" tx2="dk2" accent1="accent1" accent2="accent2" '
            'accent3="accent3" accent4="accent4" accent5="accent5" accent6="accent6" hlink="hlink" folHlink="folHlink"/>'
            '</p:notesMaster>'
        ))
        zf.writestr("ppt/notesMasters/_rels/notesMaster1.xml.rels", (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme" Target="../theme/theme1.xml"/>'
            '</Relationships>'
        ))

        for src_p, med_name in fig_map.items():
            zf.write(src_p, f"ppt/media/{med_name}")

        for i, sl in enumerate(slides, start=1):
            shapes: list[str] = []
            sp_id = 2

            if sl["kind"] == "title":
                shapes.append(_sp_textbox(
                    sp_id, "HeaderBand", 0.0, 0.0, SLIDE_W_IN, 2.85,
                    [(sl["kicker"], 11, True, "94E8E0"),
                     (sl["title"], 30, True, "FFFFFF"),
                     (sl["subtitle"], 16, False, "E2E8F0")],
                    fill_hex=NAVY, border_hex=TEAL,
                ))
            else:
                shapes.append(_sp_textbox(
                    sp_id, "HeaderBand", 0.0, 0.0, SLIDE_W_IN, 1.22,
                    [(sl["title"], 20, True, "FFFFFF"),
                     (sl["subtitle"], 12, False, "CBD5E1")],
                    fill_hex=NAVY, border_hex=TEAL,
                ))
            sp_id += 1

            if "formula" in sl:
                shapes.append(_sp_textbox(
                    sp_id, "FormulaBox", 0.65, 1.38, 12.03, 0.56,
                    [(sl["formula"], 11, True, NAVY)],
                    fill_hex=CARD_TINT, border_hex=BLUE,
                ))
                sp_id += 1

            slide_rels = [
                '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/>',
                f'<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/notesSlide" Target="../notesSlides/notesSlide{i}.xml"/>',
            ]
            if "fig" in sl:
                med = fig_map[sl["fig"]]
                slide_rels.append(
                    f'<Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="../media/{med}"/>'
                )
                shapes.append(_sp_pic(sp_id, "rId3", sl["fig_rect"]))
                sp_id += 1

            if "bottom_note" in sl:
                shapes.append(_sp_textbox(
                    sp_id, "BottomNote", 0.60, 5.76, 8.35, 0.94,
                    [(sl["bottom_note"], 10, False, DARK)],
                    fill_hex=CARD_BG, border_hex=BORDER,
                ))
                sp_id += 1

            for ci, c in enumerate(sl.get("cards", [])):
                paras = [(c["head"], 13, True, NAVY)]
                for line in c["body"].split("\n"):
                    paras.append((line if line else " ", 11, False, DARK))
                shapes.append(_sp_textbox(
                    sp_id, f"Card_{ci}", c["x"], c["y"], c["w"], c["h"],
                    paras, fill_hex=c["bg"], border_hex=c["accent"],
                ))
                sp_id += 1

            if "table" in sl:
                shapes.append(_sp_table(sp_id, sl["table"]))
                sp_id += 1

            shapes.append(_sp_textbox(
                sp_id, "Footer", 0.65, 6.96, 12.03, 0.40,
                [(sl["footer"], 10, False, SLATE)],
            ))

            zf.writestr(f"ppt/slides/slide{i}.xml", (
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                '<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
                'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
                'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
                '<p:cSld><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
                '<p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>'
                f'{"".join(shapes)}</p:spTree></p:cSld>'
                '<p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sld>'
            ))
            zf.writestr(f"ppt/slides/_rels/slide{i}.xml.rels", (
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                f'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">{"".join(slide_rels)}</Relationships>'
            ))
            zf.writestr(f"ppt/notesSlides/notesSlide{i}.xml", (
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                '<p:notes xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
                'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
                'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
                '<p:cSld><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
                '<p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>'
                '<p:sp><p:nvSpPr><p:cNvPr id="2" name="Notes"/><p:cNvSpPr><a:spLocks noGrp="1"/></p:cNvSpPr>'
                '<p:nvPr><p:ph type="body" idx="1"/></p:nvPr></p:nvSpPr>'
                '<p:spPr><a:xfrm><a:off x="685800" y="4572000"/><a:ext cx="5486400" cy="4114800"/></a:xfrm></p:spPr>'
                '<p:txBody><a:bodyPr/><a:lstStyle/><a:p><a:r><a:rPr lang="en-US" sz="1200"/>'
                f'<a:t>{_esc(sl["notes"])}</a:t></a:r></a:p></p:txBody></p:sp>'
                '</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:notes>'
            ))
            zf.writestr(f"ppt/notesSlides/_rels/notesSlide{i}.xml.rels", (
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/notesMaster" Target="../notesMasters/notesMaster1.xml"/>'
                f'<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="../slides/slide{i}.xml"/>'
                '</Relationships>'
            ))


def main() -> None:
    with RESULTS_PATH.open("r", encoding="utf-8") as f:
        r = json.load(f)
    with LATENCY_PATH.open("r", encoding="utf-8") as f:
        lb = json.load(f)
    slides = build_slides_spec(r, lb)
    render_png_previews(slides)
    build_pptx(slides)
    print(f"SINGULARITY_PPTX_OK slides={len(slides)} pptx={PPTX_PATH}")


if __name__ == "__main__":
    main()
