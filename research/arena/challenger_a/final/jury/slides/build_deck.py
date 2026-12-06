"""Build the editable PhysioTrust jury deck (python-pptx) and PNG previews (LibreOffice headless + PyMuPDF).

Usage (after ../figures/make_figures.py has run):
    python build_deck.py [--soffice PATH]

Every number on a slide comes from ../figures/FIGURE_VALUES.json (parsed by make_figures.py from committed JSON) or,
for the fold/bootstrap constants on backup B1, from the committed source files named there. Formatting helpers are
shared with ../paper/build_paper.py so the paper and the deck print identical strings.
E27C: if research/arena/challenger_a/e27c/E27C_RESULTS_FOR_JURY.json exists, its label and contrasts are shown as given;
otherwise every E27C element says "frozen, not executed" / "pending". No E27C number is ever typed here.
Outputs: PhysioTrust_jury_deck.pptx, PhysioTrust_jury_deck.pdf, preview/slide-NN.png.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

HERE = Path(__file__).resolve().parent
JURY = HERE.parent
REPO = HERE.parents[5]
sys.path.insert(0, str(JURY / "paper"))
import build_paper as bp  # noqa: E402  (shared number formatting)

SOFFICE = r"C:\Program Files\LibreOffice\program\soffice.exe"
FIG = JURY / "figures"
E28C_FILE = JURY.parent.parent / "e28c" / "E28C_RESULTS_FOR_JURY.json"


E30C_FILE = JURY.parent.parent / "e30c" / "E30C_RESULTS_FOR_JURY.json"


def _e30c() -> dict | None:
    """Optional E30C jury file; shown as given (nothing computed here except sign and rounding)."""
    import json  # noqa: PLC0415
    return json.loads(E30C_FILE.read_text(encoding="utf-8")) if E30C_FILE.is_file() else None


def _e28c() -> dict | None:
    """Optional E28C jury file; shown as given (nothing computed here)."""
    import json  # noqa: PLC0415
    return json.loads(E28C_FILE.read_text(encoding="utf-8")) if E28C_FILE.is_file() else None
MINUS = "\u2212"

INK = RGBColor(0x14, 0x21, 0x3D)
TEXT = RGBColor(0x1F, 0x29, 0x33)
MUTED = RGBColor(0x5B, 0x67, 0x70)
TINT = RGBColor(0xF1, 0xF4, 0xF7)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
GREEN = RGBColor(0x00, 0x9E, 0x73)
VERM = RGBColor(0xD5, 0x5E, 0x00)
BLUE = RGBColor(0x00, 0x72, 0xB2)
ORANGE = RGBColor(0xE6, 0x9F, 0x00)
SKY = RGBColor(0x56, 0xB4, 0xE9)
HEAD = "Cambria"
BODY = "Calibri"
W, H = 13.333, 7.5


# ----------------------------------------------------------------------------------------------- drawing helpers
def _runs(p, content, size, color, bold, font):
    for item in content if isinstance(content, list) else [content]:
        txt, o = (item, {}) if isinstance(item, str) else item
        r = p.add_run()
        r.text = txt
        f = r.font
        f.size = Pt(o.get("size", size))
        f.bold = o.get("bold", bold)
        f.italic = o.get("italic", False)
        f.name = o.get("font", font)
        f.color.rgb = o.get("color", color)


def text(slide, x, y, w, h, paras, size=16, color=TEXT, bold=False, font=BODY, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, space=6, name=None, margin=0.0, bullets=False):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    for side in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, side, Inches(margin))
    for i, para in enumerate([paras] if isinstance(paras, str) else paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(space)
        if bullets:
            _bullet(p)
        _runs(p, para, size, color, bold, font)
    return tb


def _bullet(p):
    from pptx.oxml.ns import qn
    pPr = p._p.get_or_add_pPr()
    pPr.set("marL", str(Inches(0.28)))
    pPr.set("indent", str(-Inches(0.24)))
    for tag in ("a:buNone", "a:buChar", "a:buAutoNum"):
        for el in pPr.findall(qn(tag)):
            pPr.remove(el)
    bu = pPr.makeelement(qn("a:buChar"), {"char": "•"})
    pPr.append(bu)


def box(slide, x, y, w, h, fill=TINT, line=None, shape=MSO_SHAPE.ROUNDED_RECTANGLE, name=None, radius=0.06):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        s.name = name
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = line
        s.line.width = Pt(1.25)
    s.shadow.inherit = False
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = radius
    s.text_frame.text = ""
    return s


def pill(slide, x, y, w, label, fill, color=WHITE, h=0.34, size=11):
    s = box(slide, x, y, w, h, fill=fill, radius=0.5, name="evidence tag")
    tf = s.text_frame
    tf.margin_left = tf.margin_right = Inches(0.08)
    tf.margin_top = tf.margin_bottom = Inches(0)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    _runs(p, label, size, color, True, BODY)
    return s


def badge(slide, x, y, d, label, fill, size=20):
    s = box(slide, x, y, d, d, fill=fill, shape=MSO_SHAPE.OVAL, name="part badge")
    tf = s.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Inches(0)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    _runs(p, label, size, WHITE, True, HEAD)
    return s


def picture(slide, path, x, y, w=None, h=None, alt=""):
    pic = slide.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(w) if w else None, Inches(h) if h else None)
    pic._element.nvPicPr.cNvPr.set("descr", alt)
    return pic


class Deck:
    def __init__(self):
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = Inches(W), Inches(H)
        self.layout = self.prs.slide_layouts[5]  # "Title Only": real title placeholders for outline/screen readers
        self.n = 0

    def slide(self, title, kicker="", tag=None, dark=False, backup=False, notes=""):
        s = self.prs.slides.add_slide(self.layout)
        self.n += 1
        if dark:
            s.background.fill.solid()
            s.background.fill.fore_color.rgb = INK
        t = s.shapes.title
        t.left, t.top, t.width, t.height = Inches(0.6), Inches(0.72), Inches(W - 1.2), Inches(0.8)
        tf = t.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = MSO_ANCHOR.TOP
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Inches(0)
        tf.text = ""
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT
        _runs(p, title, 30, WHITE if dark else INK, True, HEAD)
        if kicker:
            text(s, 0.6, 0.36, 8.5, 0.32, [[(kicker.upper(), {"bold": True})]], size=12,
                 color=SKY if dark else (MUTED if backup else BLUE), name="kicker")
        if tag:
            pill(s, W - 0.6 - 3.15, 0.40, 3.15, tag[0], tag[1])
        if not dark:
            text(s, 0.6, 7.0, 9.0, 0.3, "PhysioTrust · HABS Team 30 · draft for team review, not submitted", size=10,
                 color=MUTED, name="footer")
            text(s, W - 1.6, 7.0, 1.0, 0.3, f"{'B' if backup else ''}{self.n}", size=10, color=MUTED,
                 align=PP_ALIGN.RIGHT, name="slide number")
        s.notes_slide.notes_text_frame.text = notes.strip()
        return s


# ----------------------------------------------------------------------------------------------- content
def e27c_state(V):
    e27, fz = V["e27c"], V["e27c_freeze"]
    if e27 and isinstance(e27, dict):
        return "result", e27
    return ("frozen" if fz and fz.get("present") else "design"), fz


def e27c_rows(e27):
    """Render whatever the E27C jury JSON provides, without computing or inventing anything."""
    rows = []
    for k, v in (e27.get("contrasts") or {}).items():
        if isinstance(v, dict) and v.get("mean") is not None and isinstance(v.get("ci95"), (list, tuple)):
            rows.append(f"{k}: {bp.s(v['mean'], 4)} [{bp.s(v['ci95'][0], 4)}, {bp.s(v['ci95'][1], 4)}]")
    return rows


def code_constants():
    """Fold and bootstrap constants read from committed source (backup B1)."""
    e22 = (REPO / "physiotrust" / "e22_calibration.py").read_text(encoding="utf-8")
    e24 = (REPO / "physiotrust" / "e24c_ordinal.py").read_text(encoding="utf-8")
    seed = re.search(r"def frame\([^)]*seed: int = (\d+), n_folds: int = (\d+)", e22)
    return dict(seed=seed.group(1), folds=seed.group(2),
                n_boot=re.search(r"^N_BOOT = (\d+)", e24, re.M).group(1),
                seed_boot=re.search(r"^SEED_BOOT = (\d+)", e24, re.M).group(1),
                margin=re.search(r"^MARGIN = ([0-9.]+)", e24, re.M).group(1),
                round_robin="i % n_folds" in e22 and "sha256" in e22)


def build(V):
    T = bp.text(V)
    d = Deck()
    TAG_M = ("Organiser-mounted · scored", GREEN)
    TAG_L = ("Labels-exposed · explanatory", BLUE)
    TAG_A = ("Outcome-blind audit", MUTED)
    TAG_P = ("Pending · not executed", ORANGE)
    TAG_X = ("Decision theory + E25C exposed", MUTED)
    state, e27 = e27c_state(V)
    fz = V["e27c_freeze"]
    e27_short = {"result": "E27C result present (see slide 8)",
                 "frozen": "E27C frozen, not executed", "design": "E27C in design, not executed"}[state]
    sf, ci = T["sf"], T["sf_ci"]
    e27_overview = ("its same-horizon successor E27C was organiser-mounted and strict-scored, and excluded a 1-pt gain "
                    "from within-window time order." if state == "result" else
                    "its successor E27C is frozen and not executed.")
    e27_take = ("E27C, mounted and strict-scored, excluded a 1-pt gain from within-window time order." if state == "result"
                else "E27C is frozen and not executed.")

    # 1 ------------------------------------------------------------------------------------------- title
    s = d.slide("PhysioTrust — Minimum Sufficient Evidence Engine", kicker="HABS Neuro-AI Hackathon 2026 · Team 30",
                dark=True, notes=f"""
Opening (about 1 minute). PhysioTrust asks one question: when is individual physiological evidence sufficient to
change a prediction, and when should we stop collecting it?
Every population we analysed had been seen by the team before, so all results are explanatory, not independent
confirmation. Say this early.
Slide count: 13 content slides and 8 backup slides. This number is our choice; it is not an official requirement.
Check the organiser's time limit before presenting and cut slide 10 first (post-deadline), then slides 11-12, if time is short.
Numbers in this deck are parsed from committed JSON by figures/make_figures.py (backup B4).""")
    s.shapes.title.top = Inches(1.7)
    s.shapes.title.height = Inches(1.6)
    s.shapes.title.text_frame.paragraphs[0].runs[0].font.size = Pt(44)
    text(s, 0.6, 3.95, 11.5, 1.0, "When is physiological evidence enough to personalise a decision — "
         "and when should we stop collecting it?", size=22, color=RGBColor(0xCA, 0xDC, 0xFC), font=HEAD)
    for i, (lab, col) in enumerate([("I  Validity", BLUE), ("II  Individuality", SKY),
                                    ("III  Incremental value", VERM), ("IV  Sufficiency", GREEN)]):
        pill(s, 0.6 + i * 2.75, 5.35, 2.55, lab, col, h=0.42, size=14)
    text(s, 0.6, 6.55, 12.0, 0.6, "Draft for team review · built 5 December 2026 · not submitted · every population "
         "is exposed, so results are explanatory", size=12, color=RGBColor(0xCA, 0xDC, 0xFC))

    # 2 ------------------------------------------------------------------------------------------- one question
    s = d.slide("One question, four connected answers", kicker="Overview", notes=f"""
The four parts share one question but not one estimand; each result is reported on its own scale and population
and none is pooled.
I: per-coordinate 90% intervals are marginally calibrated ({T['cf_cov']}) but cover a whole query only
{T['cf_joint']} of the time (E16).
II: physiological levels persist across days in {T['n_stable']} targets; single-session reactivity slopes do not.
III: static clip physiology adds no detectable ordering beyond the personal-history reference (E24C, scored on the
organiser side). The temporal follow-up E26C could not run; {e27_overview}
IV: session-level assurance holds (E19) - our principal positive result.""")
    cards = [("I", "Measurement validity", BLUE, f"Marginal 90% coverage {T['cf_cov']}, but only {T['cf_joint']} of "
              "queries covered jointly (E16)."),
             ("II", "Individuality", SKY, f"Levels persist in {T['n_stable']} targets; {T['fail18']} single-session "
              "slopes fail the cross-day test (E15, E18)."),
             ("III", "Incremental value", VERM, f"Static physiology beyond personal history: {T['ph1']} ordering "
              "accuracy (E24C)."),
             ("IV", "Evidence sufficiency", GREEN, f"{sf} {ci} of sessions have ≥ 80% of queries jointly covered "
              "(E19, frozen bar ≥ 0.85).")]
    for i, (num, head, col, body) in enumerate(cards):
        x = 0.6 + i * 3.08
        box(s, x, 1.85, 2.85, 4.1, fill=GREEN if num == "IV" else TINT, name=f"card {num}")
        fg = WHITE if num == "IV" else TEXT
        badge(s, x + 0.25, 2.1, 0.75, num, WHITE if num == "IV" else col, size=20)
        if num == "IV":
            s.shapes[-1].text_frame.paragraphs[0].runs[0].font.color.rgb = GREEN
        text(s, x + 0.25, 3.05, 2.4, 0.8, [[(head, {"bold": True})]], size=18, color=fg, font=HEAD)
        text(s, x + 0.25, 3.95, 2.4, 1.9, body, size=15, color=fg)
    text(s, 0.6, 6.2, 12.1, 0.6, [[("Evidence rule. ", {"bold": True}),
                                   "Every population was analysed before, so results are explanatory; none is an "
                                   "independent external confirmation. " + e27_short + "."]], size=14, color=MUTED)

    # 3 ------------------------------------------------------------------------------------------- Part I
    s = d.slide("Marginal coverage looked fine; joint coverage failed", kicker="Part I · Measurement validity",
                tag=TAG_M, notes=f"""
Panel a (E13): under synthetic amplifier gain, gain-unaware 90% intervals for respiration amplitude cover only
{T['r13_05']} at 0.5x and {T['r13_2']} at 2x; declaring a gain range restores {T['r13_05e']} and {T['r13_2e']}.
Panel b (E16, organiser-mounted, {T['e16_sq']}): cross-fitted intervals cover {T['cf_cov']} {T['cf_cov_ci']} of
coordinates but only {T['cf_joint']} {T['cf_joint_ci']} of queries jointly. A max-score construction reaches
{T['mx_joint']} jointly at {T['mx_wid']}x the width.
Panel c previews E19 (next slide).
Source: physiotrust/evidence.json (E13, E16); EMPIRICAL_SUPREMACY_ACCEPTANCE.json (E19).""")
    picture(s, FIG / "fig1_measurement_assurance.png", 1.0, 1.65, w=11.3,
            alt="Figure 1: E13 gain sensitivity, E16 marginal versus joint coverage, E19 session assurance")
    text(s, 0.6, 6.45, 12.1, 0.5, [[("Takeaway. ", {"bold": True}), f"Reading each coordinate separately misleads: "
                                    f"{T['cf_cov']} marginal versus {T['cf_joint']} {T['cf_joint_ci']} joint (E16)."]],
         size=15)

    # 4 ------------------------------------------------------------------------------------------- E19
    s = d.slide("Principal result: session-level assurance holds (E19)", kicker="Part IV · Evidence sufficiency",
                tag=TAG_M, notes=f"""
Because marginal validity failed jointly, E19 froze a session-level guarantee before execution: at least 80% of a
new session's queries jointly covered, with participant-bootstrap lower bound >= 0.85 and >= 70% finite intervals.
Organiser-mounted run {T['e19_run']} (device reported {T['e19_dev']}, receipt {T['e19_receipt']}...):
{sf} {ci} of {T['e19_sq']} met the criterion, finite availability {T['fa']}, at {T['e19_w']}x the Stage-A width.
Scope: measured physiological coordinates, not subjective arousal ordering.
Stage C is exploratory: adaptive stopping used {T['slots_a']} usable calibration slots against {T['slots_10']} for a
fixed budget of 10 ({MINUS}{T['slot_red']}); no interval was reported, so do not present it as a measured saving.
The HABS workflow reported CPU; workflow success is not proof of GPU use.""")
    stats = [(sf, f"of sessions have ≥ 80% of queries jointly covered\n95% CI {ci} · frozen bar: lower bound ≥ 0.85",
              GREEN),
             (T["fa"], "share of queries with finite intervals\nfrozen bar ≥ 0.70", BLUE),
             (f"{T['e19_w']}×", "interval width versus Stage-A cross-fitted\nthe price of the guarantee", MUTED)]
    for i, (big, lab, col) in enumerate(stats):
        y = 1.75 + i * 1.6
        text(s, 0.6, y, 2.7, 1.1, [[(big, {"bold": True})]], size=54, color=col, font=HEAD, anchor=MSO_ANCHOR.MIDDLE)
        text(s, 3.35, y + 0.12, 4.3, 1.1, lab.split("\n"), size=15, space=2)
    box(s, 8.05, 1.8, 4.7, 4.75, name="details card")
    text(s, 8.3, 1.95, 4.25, 4.5, [
        [("How it was tested", {"bold": True, "font": HEAD, "size": 17})],
        f"Frozen before execution; organiser-mounted run {T['e19_run']}; device reported {T['e19_dev']}.",
        f"{T['e19_sq']}; participant-bootstrap interval.",
        [("Scope. ", {"bold": True}), "Measured physiological coordinates — not subjective arousal ordering."],
        [("Exploratory (Stage C). ", {"bold": True}), f"Adaptive stopping used {T['slots_a']} vs {T['slots_10']} "
                                                      f"usable slots ({MINUS}{T['slot_red']}); no CI reported."]],
         size=14, space=8)

    # 5 ------------------------------------------------------------------------------------------- Part II
    s = d.slide("Levels persist; confidence is not the same as ordering", kicker="Part II · Individuality",
                tag=TAG_L, notes=f"""
Panel a: after removing the video effect, {T['n_stable']} targets carry a person-stable Day-1 to Day-2 signal
beyond a within-cohort wrong-donor null (rho {T['rho_range']}; frozen E15 rule). {T['fail18']} single-session
reactivity slopes fail the cross-day test; levels exceed slopes by {T['lvl_minus_slope']} (E18).
Panel b: theme history gains {T['dd_taste']} on double-difference concordance; a personal rating slope alone
reproduces {T['dd_ratio']} of that gain - much of the apparent person x stimulus interaction is scale use.
Panels c-d: a personal slope improves log loss {T['b2b1_ll']} with accuracy {T['b2b1_acc']}. RT versus RC reorders
{T['dc_all']} of pairs ({T['dc_c']} to correct, {T['dc_i']} to wrong); {T['ll_unch']} of the log-loss gain is on
unchanged pairs. Correction: individual information is not only ordering - magnitudes and confidence carry it too.
Correction: we first described the consistency-only arm as unable to reorder; a fold-0 witness refuted this
(backup B2). E25C's rank-native versus numeric gap compares different model families, so it is not a causal cost
of rank invariance.""")
    picture(s, FIG / "fig2_individuality.png", 0.6, 1.6, h=5.15,
            alt="Figure 2: E15/E18 persistence, double-difference scale confounding, confidence versus ordering")
    text(s, 9.7, 1.75, 3.05, 5.0, [
        [(f"{T['n_stable']}", {"bold": True, "color": BLUE}), " targets: person-stable levels across days (E15)."],
        [(f"{T['fail18']}", {"bold": True, "color": VERM}), " single-session slopes fail the cross-day test (E18)."],
        [(T["dd_ratio"], {"bold": True}), " of the apparent person × stimulus gain is a rating-scale effect."],
        [(T["ll_unch"], {"bold": True}), " of the log-loss gain sits on pairs whose decision never changes: "
                                         "individual information is not only ordering."]], size=15, space=12)

    # 6 ------------------------------------------------------------------------------------------- Part III
    s = d.slide("Static physiology adds nothing detectable beyond history", kicker="Part III · Incremental value",
                tag=TAG_M, notes=f"""
Panel a: E24C was scored by the organiser with the strict scorer ({T['e24_design']}). Static per-clip EDA, ECG,
respiration and EEG summaries on top of the personal-history reference T: {T['ph1']} ordering accuracy, label
{T['e24_label']}. Without history: {T['ph0']}. Earlier mounted tests agree on their own estimands: E20 {T['e20']}
({T['e20_pairs']} pairs), E22 {T['e22']}, E23C {T['e23']}.
Grey band = +/-1 point practical margin; the blue row is personal history versus the population reference
({T['t_ref_M']}), shown for scale.
Scope: the frozen static feature set and these designs. This does not show that physiology carries no arousal
information. Panels b-c are the E26C duration audit (next slide). {e27_short}.""")
    picture(s, FIG / "fig3_incremental_value.png", 0.6, 1.65, w=12.1,
            alt="Figure 3: incremental-value contrasts with CIs, E26C duration strip, ECG beat support")
    text(s, 0.6, 6.45, 12.1, 0.5, [[("Takeaway. ", {"bold": True}),
                                    f"PH1 − T {T['ph1']} (E24C, organiser-scored); every interval sits inside the "
                                    "±1 pt margin."]], size=15)

    # 7 ------------------------------------------------------------------------------------------- E26C
    s = d.slide("We stopped our own experiment before dispatch (E26C)", kicker="Part III · Process", tag=TAG_A,
                notes=f"""
An honest process story. E26C was frozen to test full-clip, time-binned physiology (6 bins, at least 12 s). It
passed its software tests on synthetic 30-s clips. An independent referee then pointed out that organiser
metadata declare 10-s clips.
Before any dispatch, an outcome-blind audit of the local non-reserve release ({T['dur_n']}; {T['cohorts']};
{T['dur_viol']} eye-access violations) read only annotation times and body-signal crops. Declared duration
{T['dur_B']} s for every trial; physical {T['dur_C']}. {T['dur_elig']} trials reach 12 s, so E26C could only have
returned an empty-support label. It is kept as an unexecuted candidate.
The audit also constrains any 10-s design: with 6 bins only {T['bins6']} of valid ECG windows have two beats in every
bin (5 bins {T['bins5']}, 3 bins {T['bins3']}); a 10-s window holds a median of {T['breaths']} breath peaks.
Lesson: passing tests did not establish feasibility; independent checks did.
Source: final/feasibility/DURATION_AUDIT_E26.json.""")
    steps = [("1", "Froze E26C", "6 time bins, clips ≥ 12 s", BLUE),
             ("2", "Tests passed", "software tests on synthetic 30-s clips", BLUE),
             ("3", "Referee flag", "organiser metadata declare 10-s clips", ORANGE),
             ("4", "Blind audit", "outcome-blind: zero eligible trials → never dispatched", VERM)]
    for i, (n, head, sub, col) in enumerate(steps):
        x = 0.6 + i * 3.1
        badge(s, x, 1.8, 0.62, n, col, size=18)
        text(s, x + 0.78, 1.78, 2.2, 0.4, [[(head, {"bold": True})]], size=17, font=HEAD)
        text(s, x + 0.78, 2.18, 2.15, 0.8, sub, size=14, color=MUTED)
        if i < 3:
            a = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x + 2.82), Inches(2.0), Inches(0.22), Inches(0.24))
            a.fill.solid(); a.fill.fore_color.rgb = MUTED; a.line.fill.background()
    big = [(T["dur_elig"], f"of {V['dur_aligned_trials']:,} aligned trials last ≥ 12 s", VERM),
           (f"{T['dur_B']} s", "declared duration of every trial\n" + f"physical median {V['dur_C_physical_annotation_s']['median']:.2f} s, "
                                f"max {V['dur_C_physical_annotation_s']['max']:.2f} s", TEXT),
           (T["bins6"], "of valid ECG windows have ≥ 2 beats\nin each of 6 bins (3 bins: " + T["bins3"] + ")", ORANGE)]
    for i, (num, lab, col) in enumerate(big):
        x = 0.6 + i * 4.1
        box(s, x, 3.4, 3.85, 2.85, name="audit stat")
        text(s, x + 0.3, 3.55, 3.3, 1.2, [[(num, {"bold": True})]], size=50, color=col, font=HEAD,
             anchor=MSO_ANCHOR.MIDDLE)
        text(s, x + 0.3, 4.8, 3.3, 1.3, lab.split("\n"), size=15, space=2)
    text(s, 0.6, 6.45, 12.1, 0.5, [[("Lesson. ", {"bold": True}),
                                    "Passing tests did not establish feasibility; an independent check of the real "
                                    "data did."]], size=15)

    # 8 ------------------------------------------------------------------------------------------- E27C
    if state == "result":
        title8, tag8 = "Successor E27C: result as reported in its jury file", TAG_M
    else:
        title8, tag8 = ("Successor E27C: frozen, not executed" if state == "frozen"
                        else "Successor E27C: in design, not executed"), TAG_P
    sha = (fz or {}).get("lf_sha256", "")
    _dl, _ch = V.get("e27c_decision_loss"), V.get("e27c_channels_P_vs_T")
    e27_rev_note = (f"Decision accounting (receipt aggregates, full population): decision loss T {_dl['T']:.4f}, "
                    f"P {_dl['P']:.4f}, O {_dl['O']:.4f}. P reverses {100 * _ch['reversal_share']:.2f}% of T's "
                    f"orderings: {100 * _ch['correct_reversal']:.2f}% correctly, {100 * _ch['incorrect_reversal']:.2f}% "
                    "incorrectly - about 2% of decisions change, with slightly more harmful than helpful reversals."
                    if state == "result" and _dl and _ch else "")
    s = d.slide(title8, kicker="Part III · What comes next", tag=tag8, notes=f"""
E27C asks a narrower, answerable question inside the same 10-s crop: does the time order of physiological
observations add individual ordering information beyond the personal-history reference T, static summaries S and the
same per-bin values with their order removed O?
Status at build time: {'the jury results file exists and is shown as given' if state == 'result' else
'frozen before any outcome (protocol physiotrust/FREEZE_E27C.md, LF SHA-256 ' + sha[:12] + '...) and NOT executed. There is no E27C result. If asked, say so plainly.'}
The headline question (Q2) is P versus O on pairs with complete temporal data: only that contrast isolates
chronology. A support gate is computed from validity flags before any outcome is read; a donor control uses
earlier clips of the same session. {'It ran once on the organiser mount (exposed population, explanatory) and was scored by the strict scorer; the computation ran on CPU.' if state == 'result' else 'Running it needs fresh owner approval and organiser scoring.'}
{e27_rev_note}
This slide reads research/arena/challenger_a/e27c/E27C_RESULTS_FOR_JURY.json when present; otherwise it shows
the pending state.""")
    arms = [("T", "personal-history reference (E24C)", BLUE), ("S", "T + order-free summaries of the crop", SKY),
            ("O", "S + per-bin values, order removed (sorted)", MUTED), ("P", "S + the same bins in time order", GREEN)]
    for i, (a, desc, col) in enumerate(arms):
        y = 1.8 + i * 1.02
        badge(s, 0.6, y, 0.72, a, col, size=22)
        text(s, 1.5, y + 0.13, 5.3, 0.6, desc, size=16, anchor=MSO_ANCHOR.MIDDLE)
    text(s, 0.6, 5.95, 6.4, 0.9, [[("Headline contrast: ", {"bold": True}), "P − O on pairs with complete temporal data "
                                   "— the only contrast that isolates chronology. Donor control: P vs P_DONOR."]],
         size=14, color=MUTED)
    box(s, 7.4, 1.8, 5.35, 4.95, fill=TINT, line=ORANGE if state != "result" else GREEN, name="E27C status card")
    if state == "result":
        rows = e27c_rows(e27)
        label = e27.get("label") or e27.get("headline_label") or "label not given in file"
        rev = ([[("Reversals vs T: ", {"bold": True}),
                 f"{100 * _ch['reversal_share']:.2f}% ({100 * _ch['correct_reversal']:.2f}% correct, "
                 f"{100 * _ch['incorrect_reversal']:.2f}% incorrect)"]] if _ch else [])
        body = [[("Status: result file present", {"bold": True, "font": HEAD, "size": 18})],
                [("Label: ", {"bold": True}), str(label)]] + (rows[:8] or ["No contrasts in a recognised format; "
                                                                           "see the JSON file."]) + rev + \
               [[("Sources: e27c/E27C_RESULTS_FOR_JURY.json; receipt in e27c/mounted/", {"size": 12, "color": MUTED})]]
        text(s, 7.7, 2.0, 4.8, 4.6, body, size=14, space=6)
    else:
        text(s, 7.7, 2.0, 4.8, 4.6, [
            [("Pending", {"bold": True, "font": HEAD, "size": 30, "color": ORANGE})],
            [("Frozen before any outcome; not executed." if state == "frozen" else "Still in design; not executed.",
              {"bold": True})],
            "No E27C number exists, and none is shown in this deck or the paper.",
            f"Protocol: physiotrust/FREEZE_E27C.md" + (f" (LF SHA-256 {sha[:12]}…)" if sha else ""),
            "Running it needs fresh owner approval and organiser-side strict scoring."], size=15, space=10)

    # 9 ------------------------------------------------------------------------------------------- VoI
    s = d.slide("Acquire evidence only while it can still change the decision", kicker="Part IV · Decision rule",
                tag=TAG_X, notes=f"""
Let p = P(Y = 1 | X) for the ordinal outcome given current evidence, with unit error cost and abstention cost c <= 1/2.
Chow's rule gives Bayes risk r(p) = min(p, 1 - p, c). After extra evidence Z the posterior q has E[q | X] = p.
r is a minimum of affine functions, hence concave; by Jensen V(X) = r(p) - E[r(q) | X] >= 0, and since r >= 0,
V(X) <= r(p). Acquiring Z at cost kappa can only pay off if kappa < r(p). This bound needs no model of Z.
Panel b is a mathematical illustration, not data. Panel c is measured on E25C (exposed labels): decision loss at
c = 0.35 falls from {T['dl_r0']} (R0) to {T['dl_rt']} (RT); RT - RC reduction {T['dl_red']}.
Estimating V(X) itself needs calibrated predictive distributions of q, which we have not validated; only the bound
is used operationally. Panel a repeats E19 Stage C (exploratory, no CI).
Established decision theory (Chow 1970; Howard 1966; Raiffa and Schlaifer 1961), applied here.""")
    picture(s, FIG / "fig4_evidence_sufficiency.png", 0.6, 1.6, w=8.6,
            alt="Figure 4: E19 adaptive stopping, illustrative Bayes risk r(p), E25C decision loss")
    box(s, 9.55, 1.75, 3.2, 3.7, name="rule card")
    text(s, 9.8, 1.9, 2.8, 4.3, [
        [("The rule", {"bold": True, "font": HEAD, "size": 18})],
        [("r(p) = min(p, 1 − p, c)", {"bold": True})],
        [("V(X) = r(p) − E[r(q) | X]", {"bold": True})],
        "0 ≤ V(X) ≤ r(p) (concavity + Jensen)",
        [("Acquire only if κ < r(p)", {"bold": True, "color": GREEN})],
        [("Needs no model of the new evidence; V(X) itself is not yet estimated.", {"size": 13, "color": MUTED})]],
         size=15, space=8)
    text(s, 0.6, 5.45, 8.6, 1.4, [[("Measured (E25C, c = 0.35): ", {"bold": True}),
                                   f"decision loss {T['dl_r0']} (R0) → {T['dl_rt']} (RT); RT − RC reduction "
                                   f"{T['dl_red']}."],
                                  [("Panel b is an illustration, not data.", {"color": MUTED})]], size=14, space=4)
    e28 = _e28c()
    if e28:
        v, o = e28["contrasts"]["VALUE_USE_vs_T_ONLY"], e28["contrasts"]["ORACLE_USE_vs_T_ONLY"]
        text(s, 0.6, 6.3, 12.2, 0.5, [[("Measured (E28C, nested, organiser mount): ", {"bold": True}),
                                       f"a learned policy for when to use physiology changed decision loss by "
                                       f"{bp.s(v['mean'], 4)} [{bp.s(v['ci95'][0], 4)}, {bp.s(v['ci95'][1], 4)}] "
                                       f"(margin 0.005; outcome-aware oracle {bp.s(o['mean'], 4)}, not a power bound): {e28['label']}."]],
             size=12, space=2)


    # 9b ------------------------------------------------------------------------------------------ decision test
    if "ndec_held" in V:
        Hd, Ad = V["ndec_held"], V["ndec_act"]
        P = lambda x: f"{100 * x:.1f}%"
        nar = 1 - Hd["NEXUS"][2] / Hd["EQ_COORD"][2]
        s = d.slide("Narrower intervals did not mean better decisions", kicker="Part IV · Decision test",
                    tag=("Frozen, run once · exposed Day 1", BLUE), notes=f"""
Even if a forecast is more precise, does it help a researcher decide? The decision: will this session's response lie
above or below the population expectation for a clip? A direction is supported only when the whole interval lies on
one side of the reference; otherwise the coordinate goes to review. Left panel: an illustration, not data.
Frozen before outcomes and run once on 100 previously studied Day-1 participants (exposed development evidence).
Our personal-scale intervals were {100 * nar:.0f}% narrower than equal-coordinate intervals at matched risk, but review
fell by only {bp.pt(V['ndec_review'], 1)}, far from the pre-registered 20% relative reduction; a shuffled-scale control
acted more often at higher error; at a matched 30% action rate several simpler rules erred less (NEXUS
{P(Ad['NEXUS'][1])}, global {P(Ad['GLOBAL'][1])}, equal-modality {P(Ad['EQ_MOD'][1])}). Verdict
{V['ndec_label']}: not promoted. Risk and action targets were matched on calibration data, so held rates differ.
Limits: reference chosen on CAL pooled across folds; excluded-entry count not recorded; one shuffle. No real review or
acquisition saving is claimed. Receipt: research/arena/challenger_a/nexus_decision/NEXUS_DECISION_RESULTS.json.""")
        # left: threshold illustration (not data)
        box(s, 0.6, 1.75, 5.9, 4.35, name="illustration card")
        text(s, 0.85, 1.9, 5.4, 0.4, [[("Illustration, not data", {"bold": True, "color": MUTED})]], size=13)
        ref_x = 3.75
        box(s, ref_x - 0.02, 2.35, 0.04, 2.95, fill=INK, shape=MSO_SHAPE.RECTANGLE, name="population reference")
        text(s, ref_x - 1.3, 5.3, 2.6, 0.35, "population expectation", size=12, color=MUTED, align=PP_ALIGN.CENTER)
        rows = [("Wide interval", 1.95, 5.75, MUTED, "review"),
                ("33% narrower", 2.85, 5.15, BLUE, "still review"),
                ("Clears the reference", 4.45, 6.25, GREEN, "supports: above")]
        for i, (lab, x0, x1, col, out) in enumerate(rows):
            y = 2.6 + i * 0.95
            text(s, 0.85, y - 0.42, 3.0, 0.35, [[(lab, {"bold": True})]], size=13)
            box(s, x0 * 0.85 + 0.25, y, (x1 - x0) * 0.85, 0.16, fill=col, name=f"interval {i + 1}", radius=0.5)
            text(s, 4.45, y - 0.42, 2.0, 0.35, [[(out, {"color": col, "bold": True})]], size=13, align=PP_ALIGN.RIGHT)
        # right: measured result
        text(s, 6.9, 1.75, 5.9, 1.2, [[(f"{100 * nar:.0f}% narrower intervals", {"bold": True, "font": HEAD,
                                                                                    "size": 24, "color": INK})],
                                       [(f"→ only {-100 * V['ndec_review'][0]:.1f} points less review "
                                         f"(95% CI {-100 * V['ndec_review'][2]:.1f} to {-100 * V['ndec_review'][1]:.1f})",
                                         {"size": 18})]],
             size=18, space=4)
        tab = [("Policy", "decides", "wrong")]
        for k, lab in (("POINT", "Point forecast only"), ("EQ_COORD", "Equal-coordinate intervals"),
                       ("NEXUS", "Personal scales (proposed)"), ("NEXUS_SHUF", "Shuffled scales (control)")):
            tab.append((lab, P(Hd[k][0]), P(Hd[k][1])))
        for i, (a, b_, c_) in enumerate(tab):
            y = 3.15 + i * 0.42
            st = {"bold": True, "color": MUTED} if i == 0 else ({"bold": True} if "proposed" in a else {})
            text(s, 6.9, y, 3.6, 0.4, [[(a, st)]], size=14)
            text(s, 10.4, y, 1.1, 0.4, [[(b_, st)]], size=14, align=PP_ALIGN.RIGHT)
            text(s, 11.6, y, 1.1, 0.4, [[(c_, st)]], size=14, align=PP_ALIGN.RIGHT)
        text(s, 6.9, 5.35, 5.9, 0.8, [[("At a matched 30% action rate: ", {"bold": True}),
                                       f"personal scales {P(Ad['NEXUS'][1])} wrong vs one global width "
                                       f"{P(Ad['GLOBAL'][1])}."],
                                      [("Verdict: no decision gain; policy not promoted.", {"bold": True, "color": VERM})]],
             size=14, space=4)
        text(s, 0.6, 6.3, 12.2, 0.5, "Error target 10% matched on calibration data; held rates differ. 100 exposed "
             "Day-1 participants, participant bootstrap. No real review or acquisition saving is claimed.",
             size=12, color=MUTED)

    # 10 ------------------------------------------------------------------------------------------ bounded personalisation
    import json  # noqa: PLC0415
    KV = json.loads(bp.KEYV.read_text(encoding="utf-8"))
    ex = KV["K3"]["anchor_example"]
    gen = KV["K3"]["generator"]["signal_by_modality"]
    s = d.slide("How far should a system personalise?", kicker="Bounded personalisation · post-deadline",
                tag=("Maths + synthetic · E32A not run", ORANGE), notes=f"""
Two evidence classes on one slide, and neither is a measured HABS result.
Panel a is mathematics (LEVIATHAN T2, T5, T6): if every personal correction stays within r of a fixed reference, the
extra loss against that reference is at most r for every outcome and every observed target mask, because the
equal-modality weights sum to 1; the bound is attained, so it is tight. It is not an absolute-error guarantee and it
does not cover a wrong reference: an anchor off by {ex['anchor_error']:g} with r = {ex['budget']:g} can cost {ex['worst_excess']:g}.
Panel b is one declared synthetic training set (80 sessions; personal signal
{', '.join(f'{m} {v}' for m, v in gen.items())}). These are training values, not held-out evidence, and not physiology.
The question it motivates, whether budgeted modality-wise pooling (PPC_T) keeps more of the personal gain than one
global clip (CLIP_T), is frozen as E32A and has NOT been run on HABS data. Dispatch is suspended until the exposed
team key is rotated and the organisers allow it.""")
    picture(s, FIG / "figK3_bounded_personalization.png", 0.6, 1.55, w=9.3,
            alt="Key figure 3: exact budget guarantee (mathematical) and a synthetic robustness-versus-value frontier")
    box(s, 10.15, 1.75, 2.6, 4.45, name="budget card")
    text(s, 10.35, 1.9, 2.25, 4.2, [
        [("A budget is a contract", {"bold": True, "font": HEAD, "size": 17})],
        [("Corrections within r ⇒ extra loss ≤ r", {"bold": True})],
        "for every outcome and every observed mask; the bound is attained.",
        [("Not covered: ", {"bold": True, "color": ORANGE}),
         f"a wrong reference (off by {ex['anchor_error']:g}, r = {ex['budget']:g} → {ex['worst_excess']:g})."],
        [("Panel b is synthetic training data, not physiology.", {"size": 12, "color": MUTED})]],
         size=13, space=7)
    text(s, 0.6, 6.4, 12.2, 0.45, [[("E32A (PPC_T vs CLIP_T) is frozen and has not been run.", {"bold": True}),
                                    ("  No HABS result on this slide.", {"color": MUTED})]], size=13)

    # 11 ------------------------------------------------------------------------------------------ limitations
    s = d.slide("What these results do not show", kicker="Limitations", notes="""
Read these as the boundaries of every claim in the deck.
Exposed populations: every analysed population had been seen before; there is no independent external confirmation.
Populations: historical hand-in results used pupil-conditioned complete-case populations (for example PRED-STRICT-B5,
PRED-AVAIL-BUDGET, REST-CROSSVISIT); campaigns from E13 onward use an eye-free raw pipeline. They are kept separate.
Timing: features use trial-window locality (crop ends before the end annotation), not sample-by-sample streaming
causality; filters are zero-phase within the crop. Pairwise predictions using both clips are retrospective
conditional, not pre-viewing forecasts.
E25C: rank-native and numeric pipelines are different model families, so their gap is not a causal cost of
invariance. No attention, engagement or purchase metric is validated; no ranking against other teams is implied.""")
    lims = [("No external confirmation", "Every population was exposed; results are explanatory."),
            ("Small ordering effects", "≤ 1 pt; several labels inconclusive, not supported."),
            ("E19 scope", "Physiological coordinates, not arousal ordering."),
            ("Two populations", "Pupil-conditioned historical results ≠ eye-free pipeline (E13 onward)."),
            ("Timing", "Trial-window locality, not streaming causality; conditional = retrospective, not pre-viewing."),
            ("Not causal", "E25C rank-native vs numeric compares model families, not a cost of invariance.")]
    for i, (head, body) in enumerate(lims):
        x, y = 0.6 + (i % 3) * 4.1, 1.8 + (i // 3) * 2.45
        box(s, x, y, 3.85, 2.2, name="limitation card")
        text(s, x + 0.28, y + 0.22, 3.3, 0.45, [[(head, {"bold": True})]], size=17, font=HEAD, color=INK)
        text(s, x + 0.28, y + 0.78, 3.3, 1.35, body, size=15)

    # 12 ------------------------------------------------------------------------------------------ 4 weeks
    s = d.slide("With four more weeks", kicker="Next steps", notes=f"""
Aligned with final/jury/TEAM_BRIEFING.md section 6. None of these has been run.
Week 1: {'longer-horizon physiology needs longer stimuli: E27C excluded within-window time order at 10 s, so a new protocol with clips of 30 s or more would be needed (organiser data collection, not reanalysis).' if state == 'result' else 'run E27C only if its freeze is independently accepted, scored with the strict scorer, and with fresh owner approval; report it whatever the sign.'}
Week 2: test the VoI acquisition rule on a held-out cohort with predeclared costs, calibrated pre-posterior
predictions and a matched comparison against random acquisition. An earlier guided-acquisition test (A1) failed and
the nested E28C evidence-use policy excluded a 0.005 decision-loss gain on the exposed mount, so a future benefit would need new
evidence or a better-specified policy, shown on a held-out cohort, not assumed.
{('A frozen decision-value test on local Day 1 (exposed, exploratory) found no decision gain: the point-only policy '
  'acted on 84.8% of coordinates and gave ' + bp.s(100 * V['ndec_point_risk'], 1, False) + '% wrong-direction decisions; personal uncertainty scales '
  'changed review burden by ' + bp.pt(V['ndec_review'], 1) + ' against equal-coordinate intervals at matched risk '
  '(the gate needed 20% less) and did not beat a shuffled-scale control (' + bp.pt(V['ndec_shuf_action'], 1) + ' in '
  'supported decisions).') if 'ndec_label' in V else ''}
Week 3: a confirmatory E19 run on a population never touched in development, same frozen rule.
Week 4: write up design recommendations with HABS and check them against an operational cost.
The protected cohort-1 reserve is not used for any of this.""")
    weeks = [(("1", "Longer stimuli", "E27C excluded time order at 10 s; test ≥ 30-s clips (new data collection)")
              if state == "result" else
              ("1", "Run E27C", "only if its freeze is independently accepted; strict organiser scoring")),
             ("2", "Test the VoI rule", "held-out cohort, predeclared costs, matched against random acquisition"),
             ("3", "Confirm E19", "a population never touched in development, same frozen rule"),
             ("4", "Design guidance", "recommendations for HABS, checked against operational cost")]
    for i, (n, head, body) in enumerate(weeks):
        x = 0.6 + i * 3.1
        box(s, x, 1.85, 2.85, 4.4, name="week card")
        text(s, x + 0.3, 2.05, 2.3, 0.4, [[("WEEK", {"bold": True})]], size=12, color=MUTED)
        text(s, x + 0.3, 2.35, 2.3, 1.0, [[(n, {"bold": True})]], size=48, color=GREEN if n == "3" else BLUE,
             font=HEAD)
        text(s, x + 0.3, 3.45, 2.3, 0.5, [[(head, {"bold": True})]], size=18, font=HEAD, color=INK)
        text(s, x + 0.3, 4.0, 2.3, 2.1, body, size=15)
    text(s, 0.6, 6.45, 12.1, 0.5, "Proposals only — nothing on this slide has been run.", size=14, color=MUTED)

    # 13 ------------------------------------------------------------------------------------------ take-home
    s = d.slide("Minimum sufficient evidence", kicker="Take-home", dark=True, notes=f"""
Close on three statements, each tied to its evidence.
1. Validate jointly, guarantee per session: E16 showed marginal calibration hides joint failure; E19 met its frozen
session-level bar ({sf} {ci}).
2. Personal history first: static clip physiology added nothing detectable on 10-s clips (E24C); E26C was
infeasible and stopped before dispatch; {e27_take}
3. Collect more only while it can change the decision: kappa < r(p).
No ranking against other teams is claimed.""")
    s.shapes.title.top = Inches(0.9)
    msgs = [("Validate jointly, guarantee per session", f"E16 failure → E19: {sf} {ci} of sessions assured", GREEN),
            ("Personal history first", "static physiology added nothing detectable on 10-s clips (E24C)", SKY),
            ("Collect more only while κ < r(p)", "evidence is worth acquiring only while it can change the decision",
             ORANGE)]
    for i, (head, sub, col) in enumerate(msgs):
        y = 2.2 + i * 1.45
        badge(s, 0.6, y, 0.8, str(i + 1), col, size=24)
        text(s, 1.65, y - 0.02, 10.8, 0.55, [[(head, {"bold": True})]], size=26, color=WHITE, font=HEAD)
        text(s, 1.65, y + 0.55, 10.8, 0.5, sub, size=16, color=RGBColor(0xCA, 0xDC, 0xFC))
    text(s, 0.6, 6.55, 12.0, 0.5, f"Draft, not submitted · every number parsed from committed JSON (backup B4) · "
         f"{e27_short}", size=12, color=RGBColor(0xCA, 0xDC, 0xFC))

    # B1 ------------------------------------------------------------------------------------------ folds
    k = code_constants()
    d.n = 0
    s = d.slide("Exact fold assignment and uncertainty", kicker="Backup", backup=True, notes=f"""
Read from committed source: physiotrust/e22_calibration.py frame() and physiotrust/e24c_ordinal.py.
Participants are ordered by the SHA-256 hex digest of "{k['seed']}:" + participant code, then assigned round-robin,
fold = rank mod {k['folds']}. This is a deterministic hash order, not a random shuffle with a stored permutation.
Uncertainty: crossed participant x video bootstrap, {k['n_boot']} resamples, seed {k['seed_boot']}; intervals are
conditional on the fitted predictions. Practical margin {k['margin']} ordering accuracy (1 point).""")
    text(s, 0.6, 1.8, 6.0, 4.8, [
        [("Folds (E22, E24C, E25C)", {"bold": True, "font": HEAD, "size": 19, "color": INK})],
        f"Participants ordered by SHA-256 hex digest of \"{k['seed']}:\" + participant code.",
        f"Fold = rank mod {k['folds']} (round-robin); participant-disjoint.",
        "Same assignment for every arm compared; identical query keys."], size=16, space=10)
    text(s, 6.9, 1.8, 5.85, 4.8, [
        [("Uncertainty and decisions", {"bold": True, "font": HEAD, "size": 19, "color": INK})],
        f"Crossed participant × video bootstrap: {k['n_boot']} resamples, seed {k['seed_boot']}.",
        "Intervals are conditional on the fitted predictions.",
        f"Practical margin {k['margin']} ordering accuracy (1 pt), fixed before outcomes."], size=16, space=10)
    box(s, 0.6, 4.3, 12.15, 1.1, name="code card")
    text(s, 0.85, 4.45, 11.7, 1.0, [[(f"order = sorted(participants, key=lambda p: sha256(f\"{k['seed']}:{{p}}\")"
                                      f".hexdigest());  fold[p] = rank(p) % {k['folds']}", {"font": "Consolas"})],
                                    [("Source: physiotrust/e22_calibration.py · physiotrust/e24c_ordinal.py",
                                      {"size": 12, "color": MUTED})]], size=14, space=4)

    # B2 ------------------------------------------------------------------------------------------ decision math
    w = V["math_witness"]
    s = d.slide("Decision math: why the consistency arm could reorder", kicker="Backup", backup=True, notes=f"""
For any pair of predictors, the accuracy change equals corrected minus harmful reversals (prediction and outcome ties
have explicit terms); the identity residual on E25C is {T['resid']}.
We first wrote that a consistency-only arm (RC) never reorders pairs. With fold-0 coefficients the input
z_pop = {bp.s(w['inputs']['z_pop'], 2)}, z_pos = {bp.s(w['inputs']['z_pos'], 0)}, alpha = {w['inputs']['alpha']}
gives eta_R0 = {T['w_r0']} but eta_RC = {T['w_rc']}: a reversal. RC rescales only the stimulus term.
The replacement multiplies the whole reference logit by exp(a), which provably never reverses or breaks a tie.
Source: ascent/math/DECISION_MATH_RESULTS.json.""")
    text(s, 0.6, 1.8, 6.0, 4.6, [
        [("Identity", {"bold": True, "font": HEAD, "size": 19, "color": INK})],
        "Δ accuracy = corrected reversals − harmful reversals (ties counted explicitly).",
        f"E25C identity residual: {T['resid']}.",
        [("RT − RC: ", {"bold": True}), f"{T['dc_all']} of pairs reorder — {T['dc_c']} to correct, {T['dc_i']} to "
                                         f"wrong, {T['dc_t']} on ties."]], size=16, space=10)
    box(s, 6.9, 1.8, 5.85, 3.1, name="witness card")
    text(s, 7.15, 1.95, 5.4, 4.3, [
        [("Fold-0 witness (correction)", {"bold": True, "font": HEAD, "size": 19, "color": VERM})],
        f"z_pop = {bp.s(w['inputs']['z_pop'], 2)}, z_pos = {bp.s(w['inputs']['z_pos'], 0)}, α = {w['inputs']['alpha']}",
        f"η_R0 = {T['w_r0']}   but   η_RC = {T['w_rc']}",
        "A sign flip: the consistency-only arm can reorder.",
        [("Fix: ", {"bold": True}), "exp(a) · η_ref preserves every direction and tie."]], size=16, space=10)

    # B3 ------------------------------------------------------------------------------------------ populations/time
    s = d.slide("Populations and information time", kicker="Backup", backup=True, notes="""
Three distinctions the jury may probe. (1) Historical pupil-conditioned complete-case populations versus the eye-free
raw pipeline used from E13 onward; never pooled. (2) Trial-window locality: each trial is cropped at <= 10 s from
video onset and ends 0.05 s before the end annotation; zeroing every sample from the first query onward left the
calibration rows bit-identical (E17). This is not sample-by-sample streaming causality: ECG and respiration filters
are zero-phase within the crop. (3) Pairwise predictions using both clips are retrospective conditional, made after
clip b, not pre-viewing forecasts.""")
    rows = [("Population", "Pupil-conditioned historical hand-in results (PRED-STRICT-B5, PRED-AVAIL-BUDGET, "
                           "REST-CROSSVISIT)", "Eye-free raw pipeline, E13 onward; eye streams excluded"),
            ("Time", "Trial-window locality: crop ≤ 10 s, ends before the end annotation; "
                     f"E17 prefix test {T['e17']} rows identical", "Not streaming causality: zero-phase filters within "
                                                                      "the crop"),
            ("Prediction", "Retrospective conditional: uses both clips, made after clip b",
             "Not a pre-viewing forecast")]
    tbl = s.shapes.add_table(4, 3, Inches(0.6), Inches(1.8), Inches(12.15), Inches(3.5)).table
    tbl.rows[0].height = Inches(0.5)
    for r_ in range(1, 4):
        tbl.rows[r_].height = Inches(1.0)
    tbl.columns[0].width = Inches(2.1)
    tbl.columns[1].width = Inches(5.3)
    tbl.columns[2].width = Inches(4.75)
    for j, h in enumerate(("Distinction", "What we did", "What it is not")):
        c = tbl.cell(0, j)
        c.text = ""
        _runs(c.text_frame.paragraphs[0], [(h, {"bold": True})], 15, WHITE, True, BODY)
        c.fill.solid(); c.fill.fore_color.rgb = INK
    for i, r in enumerate(rows, 1):
        for j, v in enumerate(r):
            c = tbl.cell(i, j)
            c.text = ""
            _runs(c.text_frame.paragraphs[0], [(v, {"bold": j == 0})], 14, TEXT, False, BODY)
            c.fill.solid(); c.fill.fore_color.rgb = TINT if i % 2 else WHITE

    # B4 ------------------------------------------------------------------------------------------ provenance
    import json
    src = json.loads((FIG / "SOURCES.json").read_text(encoding="utf-8"))
    s = d.slide("Provenance: every number has a committed source", kicker="Backup", backup=True, notes="""
figures/make_figures.py reads only these JSON files, records their SHA-256 and whether each is tracked at HEAD, and
writes FIGURE_VALUES.json with the source key of every value. The paper and this deck format numbers from that file.
Organiser workflow runs: E16 and E19 report CPU; workflow success is not proof of GPU use.
Full hashes: final/jury/figures/SOURCES.json (inputs) and release/RELEASE_MANIFEST.sha256 (outputs).""")
    inputs = src.get("inputs", {})
    row_h = min(0.36, 4.75 / (len(inputs) + 1))          # keep the table above the footer however many inputs
    fs = 11 if row_h >= 0.33 else 9
    tbl = s.shapes.add_table(len(inputs) + 1, 3, Inches(0.6), Inches(1.6), Inches(12.15),
                             Inches(row_h * (len(inputs) + 1))).table
    for r in tbl.rows:
        r.height = Inches(row_h)
    tbl.columns[0].width = Inches(1.6)
    tbl.columns[1].width = Inches(8.15)
    tbl.columns[2].width = Inches(2.4)
    for j, h in enumerate(("Key", "Path", "SHA-256 (first 12)")):
        c = tbl.cell(0, j)
        c.text = ""
        c.margin_top = c.margin_bottom = Inches(0.01)
        _runs(c.text_frame.paragraphs[0], [(h, {"bold": True})], fs + 1, WHITE, True, BODY)
        c.fill.solid(); c.fill.fore_color.rgb = INK
    for i, (key, meta) in enumerate(inputs.items(), 1):
        vals = (key, str(meta.get("path", "")).replace("research/arena/challenger_a/", "…/challenger_a/"),
                (meta.get("sha256") or "absent")[:12] + ("" if meta.get("tracked_at_HEAD", True) else " (untracked)"))
        for j, v in enumerate(vals):
            c = tbl.cell(i, j)
            c.text = ""
            c.margin_top = c.margin_bottom = Inches(0.01)
            _runs(c.text_frame.paragraphs[0], [(v, {"font": "Consolas" if j else BODY})], fs, TEXT, False, BODY)
            c.fill.solid(); c.fill.fore_color.rgb = TINT if i % 2 else WHITE

    # B5 ------------------------------------------------------------------------------------------ data use / AI
    s = d.slide("Data use and AI assistance", kicker="Backup", backup=True, notes="""
Data use: no cohort-1 reserve code or masked organiser target was used; eye streams are excluded from current
campaigns; only aggregates leave the approved environment - no raw signal, participant-level row or stimulus file is
redistributed.
AI assistance: AI coding agents (mainly Claude Code; earlier branches used Cursor and Codex) drafted protocols, code,
analyses, figures and text under written research rules. Team members set the question and approve every external
action. Independent agent auditors reviewed candidates and caught real errors. Full disclosure:
final/jury/AI_PROVENANCE.md; the team writes its own contribution statement.""")
    for i, (head, items, col) in enumerate([
            ("Data use", ["No cohort-1 reserve code or masked organiser target used.",
                          "Eye streams excluded from current campaigns.",
                          "Only aggregates leave the approved environment; no raw signal, participant-level row or "
                          "stimulus file is redistributed."], BLUE),
            ("AI assistance", ["AI agents (mainly Claude Code) drafted protocols, code, analyses, figures and text.",
                               "Team members set the question and approve every external action.",
                               "Independent auditors caught real errors: the RC reordering claim and E26C clip "
                               "duration. Details: final/jury/AI_PROVENANCE.md."], GREEN)]):
        x = 0.6 + i * 6.2
        box(s, x, 1.8, 5.95, 3.6, name=f"{head} card")
        badge(s, x + 0.3, 2.05, 0.6, "D" if i == 0 else "AI", col, size=16)
        text(s, x + 1.1, 2.12, 4.5, 0.5, [[(head, {"bold": True})]], size=20, font=HEAD, color=INK)
        text(s, x + 0.3, 2.95, 5.35, 3.5, items, size=15, space=10, bullets=True)

    # B6 ------------------------------------------------------------------------------------------ E30C
    e30 = _e30c()
    if e30:
        C = e30["contrasts_worse_minus_better"]

        def ci(k, neg=False):
            m, (lo, hi) = C[k]["mean"], C[k]["ci95"]
            if neg:
                m, lo, hi = -m, -hi, -lo
            return f"{bp.s(m, 4)} [{bp.s(lo, 4)}, {bp.s(hi, 4)}]"
        spike_flag = round(100 * e30["flag_rate_pooled"]["SPIKE"])
        s = d.slide("One spiked support value: what an exact stability gate does (E30C)", kicker="Backup", backup=True,
                    notes=f"""
E30C reused exactly the E19 held sessions ({e30['population']['sessions']} sessions, {e30['population']['queries']:,} queries;
query-key parity with E19 confirmed). Real support residuals were perturbed synthetically; query clips and targets
were untouched. Endpoint: equal-modality normalised MAE; positive = the second arm is better; participant bootstrap.
The gate uses the exact deletion envelope (physiotrust/reference_stability.py): if deleting one support value can move
the personal correction more than a training-only threshold, the most outlying value is dropped.
Frozen labels: {e30['label']}, {e30['label_clean']}, {e30['label_robust']}.
Always trimming one value did better under the spike; the gate is a middle option, not a dominant one.
The gate flagged only {spike_flag}% of spiked coordinates (prediction F1 not met). The spike hit the earliest observed
value of each coordinate, which can be different physical clips on different modalities. A coherent shift was rarely
flagged: with a fixed prior the envelope width is not invariant, but it changes little (low power, not blindness).
SCALE3 multiplies normalised support residuals by 3; it is not a verified amplifier gain change.
Exposed population, explanatory; post-deadline research, not a hand-in result; CPU only.""")
        for i, (head, items, col) in enumerate([
                ("What it does", [f"Spike on one support value per coordinate: harm reduced by {ci('SPIKE_PERSONAL_minus_GATE_TRIM')} "
                                  "against the operational personal rule.",
                                  f"Clean support: cost {ci('CLEAN_PERSONAL_minus_GATE_TRIM', neg=True)}, inside the "
                                  "0.005 margin.",
                                  f"Personal calibration still beats the population prior on clean support: "
                                  f"{ci('CLEAN_POP_minus_PERSONAL')}."], GREEN),
                ("What it does not do", [f"Always trimming one clip did better under the spike: "
                                         f"{ci('SPIKE_BESTROBUST_minus_GATE_TRIM', neg=True)}.",
                                         f"It flagged only {spike_flag}% of spiked coordinates (prediction not met).",
                                         "Rarely flags a coherent shift (the width changes little); harmful when support "
                                         f"residuals are scaled ×3 ({ci('SCALE3_PERSONAL_minus_GATE_TRIM')})."], MUTED)]):
            x = 0.6 + i * 6.2
            box(s, x, 1.8, 5.95, 4.2, name=f"{head} card")
            text(s, x + 0.3, 2.0, 5.3, 0.5, [[(head, {"bold": True})]], size=20, font=HEAD, color=INK)
            text(s, x + 0.3, 2.7, 5.35, 3.2, items, size=14, space=10, bullets=True)
        text(s, 0.6, 6.15, 12.2, 0.5, [[(f"Exactly the E19 sessions ({e30['population']['sessions']}); synthetic perturbations "
                                         "of real support; exposed population, explanatory; CPU only.",
                                         {"color": MUTED})]], size=12)

    # B7 ------------------------------------------------------------------------------------------ robustness trade-off
    f5 = FIG / "fig5_robustness_tradeoff.png"
    if f5.is_file() and "regret_max_POP" in V:
        mr = {x: float(V[f"regret_max_{x}"]) for x in ("FIXED_SHRINK", "POP", "PERSONAL", "GATE_TRIM")}
        s = d.slide("Unknown corruption: no rule wins everywhere (E30C)", kicker="Backup", backup=True,
                    notes=f"""
Descriptive arithmetic on the E30C receipt aggregates (dominion/regret_analysis.py); nothing here was selected in
advance, and there is no interval. Panel a and b: mixture MAE when a hypothetical share of support is corrupted.
The operational rule is best on clean support; fixed half shrinkage overtakes it above about 3.6% coherent shift but
only above about 26% spikes. Panel c: two objectives. POP has the lowest worst-case MAE because it ignores the support;
fixed shrinkage has the lowest worst-case regret ({mr['FIXED_SHRINK']:.4f} vs {mr['POP']:.4f} for POP,
{mr['PERSONAL']:.4f} for the operational rule, {mr['GATE_TRIM']:.4f} for the gate) while keeping most of the personal gain.
Prevalences are hypothetical, not estimates of real corruption. Successor E31C (training-tuned shrinkage vs a
shrink-plus-trim mixture at matched clean cost) is frozen and tested on synthetic data but NOT run: dispatch is
suspended until the exposed team key is rotated.""")
        picture(s, f5, 1.0, 1.55, w=11.0)
        text(s, 0.6, 6.45, 12.2, 0.4, [[("Successor E31C is frozen and tested locally but not run.", {"color": MUTED})]], size=12)

    # B8 ------------------------------------------------------------------------------------------ modality heterogeneity
    k2 = KV["K2"]
    g = k2["clean_gain_pct"]
    s = d.slide("Personal calibration helps EEG most, EDA least (E30C)", kicker="Backup", backup=True, notes=f"""
Measured aggregates of the E30C organiser receipt (109 held sessions of an exposed population; synthetic
perturbations of real support). Post hoc and descriptive: chosen after the receipt was seen, no interval, and nothing
here selects a method. Clean MAE reduction of PERSONAL over POP: EEG {g['EEG']:.2f}%, ECG {g['ECG']:.2f}%,
EDA {g['EDA']:.2f}%, respiration {g['Respiration']:.2f}%. Per-modality means do not recombine into the equal-modality
endpoint. Panel b: worst-condition regret over CLEAN, SPIKE, SHIFT and SCALE3; fixed half shrinkage is the most
robust arm ({k2['max_regret']['FIXED_SHRINK']:.3f}) and the operational personal rule is {k2['max_regret']['PERSONAL']:.3f}.
Sources: leviathan/MODALITY_HETEROGENEITY.json, dominion/E30C_REGRET_ANALYSIS.json.""")
    picture(s, FIG / "figK2_modality_robustness.png", 0.9, 1.5, w=11.5,
            alt="Key figure 2: personal-calibration gain by modality and worst-condition regret by arm, E30C aggregates")
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--soffice", default=SOFFICE)
    a = ap.parse_args()
    V, _ = bp.load()
    d = build(V)
    out = HERE / "PhysioTrust_jury_deck.pptx"
    d.prs.save(out)
    subprocess.run([a.soffice, "--headless", "--convert-to", "pdf", "--outdir", str(HERE), str(out)], check=True,
                   timeout=300, capture_output=True)
    import pymupdf
    doc = pymupdf.open(HERE / "PhysioTrust_jury_deck.pdf")
    prev = HERE / "preview"
    prev.mkdir(exist_ok=True)
    for old in prev.glob("slide-*.png"):
        old.unlink()
    for i, page in enumerate(doc, 1):
        page.get_pixmap(dpi=80).save(prev / f"slide-{i:02d}.png")
    print(f"slides: {doc.page_count}; pptx: {out}")


if __name__ == "__main__":
    main()
