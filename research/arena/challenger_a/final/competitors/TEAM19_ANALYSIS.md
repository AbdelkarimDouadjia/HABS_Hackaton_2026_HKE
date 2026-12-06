# Team 19: individual calibration of an EEG amplitude threshold

Verified 2026-12-05 by CHALLENGER_A Workstream D. Public sources only; nobody was contacted.

## Source and provenance

| Item | Value |
|---|---|
| Repository | `adamoulfi2005-hub/Hackathon_HABS_Team_19_Preprocessing` (public) |
| `main` | `09fc4dd59a3e7377f3d6351aa5e749733922f762` (merge commit of PR #17, 2026-12-05T17:06:05Z); verified with `gh api .../branches` |
| `adam` | `4e160960249e3ef3abfb58c920679b2854e85769` (2026-11-26): diverged, 1 commit ahead and 29 behind; it changes only `process.py`, `process_config.json` and `requirements.txt` |
| `evan` | `d0c5fead5578b0cd92f41ebd0f6ab096b289b717` (2026-12-05): 0 ahead, 5 behind (already merged) |
| Licence | **none declared**: no LICENSE file, GitHub `license: null`. Default copyright applies, so no code is copied. Ideas are cited with attribution |
| Report | `docs/rapport/Report_team19_HABS_EN.pdf`, 111,891 bytes, sha256 `5484be87…f709f`, 5 pages. Downloaded from the public repo at `09fc4dd` into a session scratch directory and read with `pdftotext`. Not committed |
| Figures | `fig1_groupes.png` (56,903 B), `fig2_types_seuils.png` (86,717 B), `fig3_duree.png` (73,863 B). All three were viewed |
| Code read | `README.md`, `run_final.sh`, `features.py`, `evaluate_v21.py`, `build_dataset.py` (first 60 lines), `stats_rapport.py`, `analyse_rapport.py` (first 70 lines) |
| Not read | `blinks_fp.py`, `explo_calib_propre.py`, `figures_rapport.py`, `make_lots.py`, `merge_lots.py`, `archive/` |

In the table below, "Report p.N" refers to pages of the extracted PDF text.

## Question

To what extent does a short individual calibration improve EEG artifact detection by peak-to-peak thresholding,
compared with a conventional fixed threshold? (README:11–12; Report p.1)

## Implementation claims checked against code

| Claim | Status | Provenance |
|---|---|---|
| 2-s EEG windows | **Verified**, with a 0.5-s step and 117 windows per rest | `evaluate_v21.py:47` (`WIN = 2.0`); README:67; Report p.1 |
| 5–60 s calibration | **Verified** | Test A uses 5/10/20/30/60 s of rest 1 (`evaluate_v21.py:63, 347–348`). Test B uses 10 and 30 s of the no-blink rest (`:349–351`) |
| Global median/MAD normalisation | **Verified** | Score minus median, divided by 1.4826·MAD (`evaluate_v21.py:186–189`) |
| Per-electrode median/MAD normalisation | **Verified** | Per-channel median and MAD, MAD floor 0.25 × the median channel spread, then the 90th percentile across electrodes (`:190–194`) |
| Fixed 100 µV comparator | **Verified** (`M0 fixe 100 µV`) | `:66, 346` |
| Common threshold learned on other participants | **Verified** | For each held participant p, the threshold is the 0.95 quantile of the other participants' negatives (`:230–240`) |
| Leave-one-participant-out | **Verified** | Same loop as the common threshold |
| 95% training-negative specificity | **Verified** (`ALPHA = 0.05`) | `:48, 239–240`. Trial-level thresholds are set separately on pseudo-trials, 5 windows of rest 2 (`:202–211`) |
| Same-day and other-day calibration | **Verified** | `calib_windows(..., jour="meme"/"autre")` (`:160–176`) |
| Frontal blink controls | **Verified**, with detail | Blinks are detected on Fp1/Fp2 at 35, 50 and 75 µV, and a window is contaminated if a peak falls within ±0.25 s (`:16–17, 64–68, 126–132`). A detector sanity check uses the "blink" instruction (`:300–313`). The **score itself** is the 90th percentile of peak-to-peak over all electrodes (`features.py:40`), not a frontal score |
| Paired participant bootstrap, 5,000 draws | **Verified** | `bootstrap_ci(n_boot=5000, seed=0)` resamples per-participant paired differences (`:83–89, 271–274`) |
| Principal contrast | **Verified** | Fixed "before any calculation" on 27 Nov: test A, 30-s per-electrode calibration against the learned single threshold, window sensitivity, 50 µV blink cleaning (`:1, 29–30, 65–67`) |

**Pre-specification caveat (their own disclosure, Report p.2):** v2.1 replaced a first protocol whose results they
had already seen. That protocol calibrated and measured specificity on the same rest. The blink-free calibration was
decided afterwards and chosen among 4 variants (Report p.4–5).

## Exact results

All differences are window sensitivity against the best fixed threshold, in points with 95% participant-bootstrap CI.

| Result | Value | Provenance |
|---|---|---|
| **Primary (pre-specified):** 30-s per-electrode calibration on raw rest | **−5.8 [−10.4, −1.3]**, n = 222. Sensitivity 47.4% versus 53.3% (best fixed = 156 µV); false alarms 5.0% versus 6.7% | Report p.1–2; README:22; Fig. 1 |
| Primary contrast with a different blink-cleaning threshold | −9.9 [−14.5, −5.4] at 35 µV; +2.2 [−2.4, +6.6] at 75 µV | Report p.2 |
| Post hoc, clean-rest participants | +1.1 [−4.5, +6.4], n = 143 | Report p.2; Fig. 1 |
| Post hoc, frequent blinkers (< 20 clean rest-2 windows) | −18.3 [−25.8, −10.8], n = 79 (38.1% versus 56.4%) | Report p.2; Fig. 1 |
| **Exploratory:** blink-free 60-s calibration | **+13.1 [+8.7, +17.6]**, n = 207. 65.7% versus 52.6%; false alarms 6.6% versus 6.8% | Report p.2, Table 1 |
| Exploratory: blink-free 30-s calibration | +5.9 [+0.6, +10.8], n = 172 | Table 1; Fig. 1 |
| Exploratory, frequent blinkers, blink-free 60 s | +10.1 [+1.4, +18.8] | Report p.2; Fig. 1 |
| Exploratory, trial level, blink-free 60 s | +17.2 [+12.5, +22.1], with pseudo-trial false alarms 8.1% versus 6.6% | Report p.3 |
| Exploratory, global (not per-electrode), blink-free 60 s | +5.4 [+0.5, +10.5] | Report p.3 |
| If blinks in rest 2 count as normal: raw 30 s | +12.8 [+9.0, +16.6] (the **sign flips**) | Table 1 |
| Same-day no-blink rest (test B), 10 / 30 s | −0.6 [−5.5, +4.4] / −1.1 [−6.1, +3.8], n = 180 | Report p.3 |
| Other-day calibration, 10 / 30 s | −16.3 [−21.3, −11.4] / −18.4 [−23.2, −13.6], n = 136 | Report p.3 |
| Duration curve, raw rest | −11.6 at 5 s to −3.5 [−7.9, +0.8] at 60 s | Report p.3; Fig. 3 |
| Duration curve, blink-free | +5.9 (30 s) to +13.1 (60 s) | Report p.3; Fig. 3 |
| Weakest artifacts under blink-free calibration | vertical eye movements 48.5%, blinks 57.3% (gains +24.0 and +22.4) | Report p.3; Fig. 2A |
| Individual 95%-of-rest threshold | about 5-fold spread. Median 187 µV on raw rest (80% within 88–491 µV); 95 µV blink-free (52–266 µV) | Report p.4; Fig. 2B |
| Fixed 100 µV rejects | 41.7% of raw rest; 14.7% of clean rest | Report p.4; Table 1 |
| Pooled AUC | 0.89 (blink-free) versus 0.91: the gain is at low false-alarm rates only | Report p.5 |
| Labelling robustness check | −6.0 [−10.8, −1.5] and +13.1 [+8.7, +17.7] | Report p.5 |

## Relation to our measurement-validity work (E13/E14) and assurance work (E16/E19)

### Same mechanism, different consequence

Our E14 (main `c879e9a`, `physiotrust/FREEZE_E14.md`) found the cause behind E13's gain-invariance failure. Our
production EEG features lose invariance **through absolute quality gates**: block std must lie in [0.5, 80] µV and
peak-to-peak must be ≤ 150 µV. These were measured on 4,959 windows across 322 recordings (EMPIRICAL_SUPREMACY_REPORT
on main, item 5).

Team 19 independently shows the population side of the same issue: a person's 95%-of-rest threshold varies about
5-fold. The two results are complementary:

- **Team 19:** an absolute threshold is **mismatched to people**. It measures detection sensitivity at fixed specificity.
- **Our E14:** an absolute threshold is **not invariant to sensor gain**, and that propagates into downstream targets.
  It measures what the gate does to features.

### Reference contamination

E14's scale-free gate E(g) normalises each channel by its **own median block std**, the same family as Team 19's
per-electrode median/MAD calibration. Team 19's central lesson is that such a relative reference helps only if it is
clean. A contaminated reference inflates the spread and lets artifacts through: −18.3 points for frequent blinkers.

We **have not tested** our relative gate under reference contamination. A blink-injection test of E(g) is a direct,
bounded transfer. It is **not implemented**.

### Marginal versus joint error control

Team 19 sets the window-level threshold and the trial-level threshold separately. The trial-level one is calibrated
on 5-window pseudo-trials, so trial-level specificity is controlled jointly over 5 windows rather than inherited from
the window level.

This is the same logic as our E16 → E19 step:

- **E16:** marginal coverage 0.91, but joint coverage only 0.52.
- **E19:** session-fraction assurance 0.9083 [0.8532, 0.9541], from the E19 receipt recorded on main
  (`EMPIRICAL_SUPREMACY_ACCEPTANCE.json` → `mounted_executions.E19`).

The two settings have different units (detection versus interval coverage). Only the design principle transfers.

### How much evidence is sufficient

Team 19's duration curve (5 → 60 s) is a sufficiency frontier for a personal reference. The gain doubles from 30 to
60 s once the reference is clean, because only a median of 27 clean windows remain.

Our E19 Stage C is an exploratory acquisition frontier: adaptive 7.440 against fixed K10 9.523 usable support slots.
These are point estimates with no interval recorded, and "fewer slots at equal quality" is not established
(`ascent/jury/EVIDENCE_INDEX.md`).
Both say the same thing: the amount of personal evidence needed depends on its **validity**, not only its quantity.

### What cannot be compared

- **Endpoints differ:** their window and trial detection sensitivity at 95% specificity, versus our interval coverage
  and pairwise ordering accuracy.
- **Populations differ:**
  - Team 19: 222 participants with an artefact block, CURATED data, all cohorts as available to them.
  - Ours: the eye-free, non-C1 emotion-video population.
- **Data versions differ:** CURATED (Team 19) versus PREPROCESSED (our campaigns).
- **Ground truth differs:** their positives are instructed artifacts, an indirect ground truth they acknowledge
  (Report p.5).
- **No ranking:** no numeric comparison or ranking is implied.

## Transferable idea for our question

The question is when additional individual evidence should change a prediction.

Team 19 gives a measurement-level answer: **a personal reference should change the decision rule only after the
reference itself has passed a validity check**. For Team 19 this means blink-free rest from the same session. A
reference recorded on another day is worse than no personalisation (−16 to −18 points).

This maps onto two of our decision actions: "reject invalid measurement" and "abstain". It supports gating any
personal adjustment on a same-session validity check before using it. That is a design principle, not a measured
result of ours.
