# Final competitor transfer ledger (CHALLENGER_A, Workstream D, 2026-12-05)

## Ground rules

- **Sources:** public repositories only, read through `gh api` at the SHA stated. No cloning, no private resources,
  no contact, no interaction (issues, stars, forks, pull requests).
- **What this ledger does not do:**
  - it does not rank teams or assign scores;
  - it does not combine different endpoints into one leaderboard;
  - it does not infer weaknesses from files that are absent.
- **Scope:** another challenger's branches were not read.
- **Path notation:** `file:line` means a line in the file at the stated SHA.

Our question:

> When does additional individual physiological evidence justify changing a prediction, and how much evidence is
> sufficient?

**Labels:**

| Label | Meaning |
|---|---|
| **Code** | public source read at the SHA |
| **Paper** | the team's own paper or report read |
| **README** | the top-level README only |
| **Prior** | carried over from an earlier ledger, not re-verified this session |
| **Not located** | no public repository found this session |

**Our committed evidence cited below:**

| Campaign | Result | Source |
|---|---|---|
| E19 | `session_fraction_accepted`, 0.9083 [0.8532, 0.9541] (guarantee on physiological coordinates, not ordinal arousal decisions); adaptive 7.440 versus fixed K10 9.523 usable slots (Stage C, exploratory, point estimates, equal quality not established) | main `EMPIRICAL_SUPREMACY_ACCEPTANCE.json` |
| E20 | `practical_gain_excluded`, T3 − T2 within-video concordance = +0.00015 [−0.00469, +0.00650] | same file |
| E24C Part M | `physiology_ordering_meaningful_gain_excluded`, PH1 − T accuracy −0.00003 [−0.00207, +0.00179]; T − REF accuracy +0.0081 [+0.0041, +0.0129] | `e24c/mounted/` on this branch |
| E25C Part L | `inconclusive`, RT − RC accuracy +0.00639 [+0.00288, +0.01047] | `e25c/` on this branch |

---

## New and priority teams

### Team 19: `adamoulfi2005-hub/Hackathon_HABS_Team_19_Preprocessing` @ `09fc4dd5` (**Code + Paper**)

Full analysis: [`TEAM19_ANALYSIS.md`](TEAM19_ANALYSIS.md).

| Field | Content |
|---|---|
| Exact contribution | Pre-specified: 30-s per-electrode calibration on raw rest against the learned single threshold, **−5.8 [−10.4, −1.3]** points of sensitivity (n = 222). Exploratory: blink-free 60-s calibration **+13.1 [+8.7, +17.6]** at equal false alarms |
| Limitation | The exploratory gain is post hoc, chosen among 4 variants. Ground truth is indirect (instructed artifacts). No licence |
| What transfers | A personal reference is useful only if it passes a validity check. Joint (trial-level) thresholds are calibrated separately from marginal (window-level) ones. Duration acts as a sufficiency frontier |
| Our response | **Committed:** E14 shows absolute gates break gain invariance; E16 → E19 moves from marginal to joint control. **Not implemented:** a blink-injection contamination test of our relative gate E(g) |
| Cannot compare | Detection sensitivity against our coverage or ordering endpoints; CURATED against PREPROCESSED |

### Team 12: `mathiaschebbah/habs` @ `1d7837b0` (**Paper + Code macros**)

| Field | Content |
|---|---|
| Exact contribution | Latency ordering within 10 s: EEG < 1 s; heart rate and breathing 1–3 s; EDA rises late, 4–10 s (`paper/submission_paper.tex:33,107`). Unseen people × unseen themes: about 0.57 ROC-AUC (`:33`). The raw-EEG increment for heart-rate forecasting collapses against a nonlinear body-only baseline: **0.0139 bpm [−0.0084, 0.0370]** RMSE reduction (`paper/study11_numbers.tex`, `\TreeGain`; text at `submission_paper.tex:194`), from 0.1085 bpm [0.0476, 0.1971] against the linear body model (`\RawGainRMSE`). Averaging K = 10 known-class clips offline gives AUC 0.68–0.70 (`docs/SYNTHESE_EQUIPE12.md:64`) |
| Limitation | Retrospective development set; the authors state there is no sealed test (`docs/study11_protocol.md:3`). The averaging exercise uses known-class blocks and does not validate a real-time alarm (their own statement) |
| What transfers | (1) The strongest matched body-only reference must be nonlinear before claiming an increment. (2) **Within-10 s timing:** for our same-horizon temporal question, EDA information concentrates late in the clip and HR/respiration early, so time-ordered blocks are physiologically motivated. (3) Evidence accumulation over clips is how sufficiency is reached |
| Our response | **Committed:** E24C Part M precise negative for static physiology beyond T. **Proposed:** the successor temporal design (owned by Workstream A) |
| Cannot compare | AUC, bpm and our pairwise ordering accuracy are different endpoints |

### Team 05: `ShuaiLUO2024/habs-team05-physio-sync` @ `161ac0de` (**README + Code**, MIT)

| Field | Content |
|---|---|
| Exact contribution | Stimulus-only CLIP ViT-L/14 predicts clip arousal and valence at ρ = 0.80 and 0.88; adding physiology changes ρ by at most 0.002 (README:15). The audience predictor uses only the video (CLIP plus 13 audiovisual features), with cross-validated ρ 0.77 and 0.86 (README:34). Pre-specified ISC confirmation on 192 participants: HEOG synchrony ρ = 0.25, p = 0.0002 (README:11) |
| Duration fact | `pipeline/video_features.py:6–8` states that every metadata video event lasts 10 s while the **video files are 10–30 s or longer**, and tests whether only the first 10 s were shown. The outcome of that check (`video_check_summary.txt`) is **not committed**, so its conclusion is unknown to us |
| Limitation | Clip-level population endpoint. Eye data are used, with their own timing caveat (README:111) |
| What transfers | Population stimulus context dominates. Nominal stimulus file length (A) differs from presented event duration (B/C) |
| Our response | **Committed:** population ordering accuracy (ties = 0.5) R0 0.6925 and NB0 0.6965 (E25C Part L, labels-exposed; `e25c/E25C_PART_L_RESULTS.json:analysis.arms`). **In progress (Workstream A, not reported here):** an outcome-blind duration audit distinguishing nominal, declared and physical durations |
| Cannot compare | Clip-level ρ against person-level pairwise ordering |

### Team 32: `HazourliTasnim/habs-totally-spies` @ `71a489fa` (**README**; code read in an earlier ledger)

| Field | Content |
|---|---|
| Exact contribution | 22,531 trials, 314 participants, always on unseen people. All-signal decoding r = 0.14 (arousal) and 0.19 (valence); knowing the video gives r = 0.63 and 0.89. EEG predicts the individual deviation from others' valence at r = 0.08 (Holm-significant on unseen videos). No same-video fingerprint (AUC 0.50–0.53) |
| Limitation | The deviation target is not invariant to person-specific monotone rating maps (shown in our E24C ledger). This is not a claim that their numbers are wrong |
| What transfers | Splitting a rating into shared and individual parts is the right decomposition for "when to personalise" |
| Our response | **Committed:** E24C/E25C ordering targets, invariant to any strictly increasing personal map |
| Cannot compare | Correlation r against our ordering accuracy |

### Team 11: `Louisagzz/hackaton-habs`, branch `integration/team11-final` @ `9a6cd68b` (**README + tables**)

| Field | Content |
|---|---|
| Exact contribution | Phase 6, 61 participants and 2,416 queries: ratings 1.572667 against rest EEG 1.571220 participant-macro MAE; simultaneous 95% difference [−0.01150, +0.00861]; stopped by a predefined rule (README:7). Level-1 population study on 244 videos and 84 held-out themes: arousal ΔMAE −0.051 [−0.123, +0.022]; "opening 8 s" sensitivity −0.061 [−0.122, −0.002] (`paper/tables/level1_contrasts.tex`) |
| Communication assets present | `presentation/Team11_Presentation.pptx`, `Team11_Jury_Defense.md`, `Team11_Jury_Backup_Slides.pdf`, `narration.md`, speaking notes, `docs/team_integration/contribution_matrix.md`. These were not opened beyond listing |
| Limitation | Subjective 1–9 MAE endpoint; matched panels with different eligibility (their own README:31) |
| What transfers | (1) Previous-rating references as the bar physiology must clear. (2) A predefined stopping rule. (3) A complete jury package: deck, narration, defense, backup slides and contribution matrix |
| Our response | **Committed:** the T/REF/LAG history references in E24C. Jury artifacts are Workstream C's responsibility |
| Cannot compare | MAE against our ordering accuracy |

### Team 06: `miakovlevv/habs-team06` @ `1c6a3312` (**README + preregistration**)

| Field | Content |
|---|---|
| Exact contribution | Preregistered 26 Nov (`latence/step4_preregistration.md`). The full-data test is skin conductance read **2–12 s** against 0–10 s after onset: **+0.007 AUC, p = 0.020** (98 participants, cohorts 1–2, day 1, primary); +0.016, p = 0.0001 (cohorts 3–5, 66 participants); +0.005, p = 0.07 on day 2 (README:22–26). The first 12-participant confirmation of a different primary was **not confirmed** (p = 0.92), and they disclose it |
| Limitation | The 2–12 s window extends 2 s **past the 10-s clip end** into the post-video period, so it is retrospective conditional information, not pre-rating. The effect is small (+0.007 AUC) |
| What transfers | EDA latency is real. **Within our same-horizon crop (end − 0.05 s), the EDA response tail after the clip is not observable, which structurally limits temporal EDA information in a 10-s clip.** Benedek & Kaernbach (2010) put stimulus-locked phasic onset no earlier than about 1 s (see `LITERATURE_VERIFIED.md`) |
| Our response | Information-time discipline: the E26C candidate and its successor crop before the rating period. Any post-clip window must be labelled retrospective |
| Cannot compare | Within-participant tertile AUC against our ordering accuracy |

### Team 36: `sashsutton/hack-paper-2026` @ `0e32dcd4` (**Paper**, LaTeX sources)

| Field | Content |
|---|---|
| Ten-second clips | "personalised 10 s video clips" (`sections/02_data.tex:9`) |
| Two-second baseline | "Each trial is analysed on a 12 s window: a 2 s baseline before onset and the 10 s video" (`sections/02_data.tex:39–40`) |
| Physical shortfall | On their 50-participant subset, **139 of 2,471 labelled trials were rejected for videos shorter than 9.9 s** (`02_data.tex:43–44`). Physical durations can fall below the nominal 10 s |
| Contrastive participant shortcut | With negatives from other participants (inter), the nearest neighbour is the same participant in **59%** of queries (chance 3%), against **27%** with negatives from the same participant (intra) (`04_results.tex:75–78`; abstract). Intra embeddings decode arousal at **0.54 [0.51, 0.57]** BA, below the video prior's 0.67 [0.64, 0.70]. On the matched set they stay within the permutation null (0.52 seen themes, 0.50 unseen) (`04_results.tex:49–57`). Reducing the participant shortcut did **not** improve arousal decoding |
| Limitation | 38 participants, one recruitment cohort (`02_data.tex:18–21`) |
| What transfers | (1) A direct, independent statement of **10-s clips with a 2-s pre-onset baseline**, corroborating the referee's E26C duration concern. (2) A 2-s pre-onset baseline is a **reference window, not a verified rest state**. (3) Identity is easier to learn than state |
| Our response | **In progress (Workstream A, not reported here):** the duration audit. The E26C candidate with a 12-s minimum is suspended pending that audit |
| Cannot compare | Binary within-participant-median BA against our ordering accuracy |

### Team 24: `claragarciaperez9/24-team-neuroai-habs` @ `4f0f7602` (**Code**, re-verified)

| Field | Content |
|---|---|
| Architecture | Per-modality 1-D CNN branches (`AROUSA_PREDICTION/model.py:12–50`), then a GRU with hidden size 64 (`model.py:77–91`). The input is a causal 10-s context every 2 s, left-padded with zeros (`load_signals.py:307–339`), and filtering uses causal `sosfilt` (`:141–166`) |
| Evaluation boundary | Despite the commit title "split on participant", `_chronological_split` makes a 70/30 split **within each participant-day** (`load_signals.py:342–361`, called at `:486`), so the same people appear in train and test. The checkpoint is chosen on `test_loader` balanced accuracy (`train.py:361–365, 376`) and reported on the same loader (`:385`) |
| Causality caveat | `resample_poly` runs over the whole video segment before windowing (`load_signals.py:324`), so each prefix window has a polyphase look-ahead |
| What transfers | Prefix-recomputed context windows are the right pattern for a prefix policy. Whole-segment resampling followed by slicing is a concrete **witness of the anti-pattern** our mission forbids (compute a full-clip transform, then slice earlier bins) |
| Our response | **Committed:** E26C crop-first and prefix/suffix perturbation tests. Any successor prefix policy must recompute features from each prefix |
| Cannot compare | 3-class within-person chronological accuracy against our participant-disjoint ordering |

### Team 03: `mohamedsadokaissaoui/Habs-Neuro-AI` @ `138ff389` (**Code + config**)

| Field | Content |
|---|---|
| H100 configuration | `checkpoints/run2/config.json`: device `cuda`, `NVIDIA H100 NVL`, torch `2.14.1+cu126`; EEG 4 s at 125 Hz and peripheral 6 s at 50 Hz, stride 2 s; batches of 16 participants × 64 windows; temperature 0.07; at most 60 epochs with patience 10; weight decay 0.05; augmentation with ±1 s jitter, channel dropout 0.1 and modality dropout 0.25 |
| Method | Symmetric InfoNCE with negatives **restricted to the same participant** (`process.py` docstring:26–27). A separate selection group picks the checkpoint (docstring:33–35) |
| Efficient extraction | Reads only the needed channels and resamples immediately (docstring:24); float16 segment storage (`process.py:759–760`); process-pool loading with up to 16 workers (`:127, 822–847`); bf16 autocast (`:1192`). Run 1 loaded all of day 1 in 75 s (docstring:38) |
| Limitation | Uses Pupil, an eye stream (`config.json periph_modalities`), which our eye-free rule excludes. **No numeric results are committed in the public tree at this SHA** (the README is the organizer template) |
| What transfers | Engineering for a compact GPU temporal encoder (float16 storage, bf16, process-pool I/O, a selection group distinct from validation) and within-participant negatives (compare Cheng et al. 2020) |
| Our response | **Not implemented.** Relevant only if Workstream A freezes a compact nonlinear temporal comparator (mission JOB C) |
| Cannot compare | No public result to compare |

---

## Retained rows (brief)

| Team | Repository @ SHA verified this session | Status | Verified fact (or why none) |
|---|---|---|---|
| 01 | `vivientraining-art/neuro-ai-team01` @ `6745c7a4` | **README** | Unpleasant clips slow HR 1.1 bpm more than calm ones (95% CI 0.9–1.3; 337 participants, 27,204 trials). Within-video null (p = 0.36). The effect starts **2 s after onset**. Only a population, between-video effect is shown |
| 04 | `firdaouseloua/neurohackathon-2026` @ `a57e6b57` | **README** | The README is the organizer template; no verified result |
| 07 | `alexandre-martel/habs-EEG` @ `1420920c` | **README** + **Prior** | The README at HEAD is the organizer template. The earlier main-branch ledger reported cross-session EEG re-identification (Top-1 0.9712); **not re-verified** |
| 09 | `HibvKh/habs-team09` @ `38a52ee8` | **README** | Best AUC 0.536 (arousal) and 0.525 (valence) against a chance threshold of 0.508. Subtracting same-day 30-s rest lowers arousal in 8 of 9 combinations |
| 13 | `164Imran/164Imran.github.io` @ `5f62f7b0` | **README** | A personal website repository; research trace only, **no verified HABS benchmark** |
| 14, 18, 23, 35 | — | **Not located** | No public repository found by this session's search; no claims made |

The earlier main-branch ledger (`COMPETITOR_TRANSFER_LEDGER.md` @ `c879e9a`) assigned qualitative tiers and
"#1/#2 overall" labels. **This ledger does not adopt them.** No jury ranking is known.

---

## Cross-team synthesis for our question (no ranking)

1. **The stimulus dominates the population signal.** Team 05 (CLIP ρ 0.80/0.88), Team 32 (video r 0.63/0.89),
   Team 36 (video prior 0.67 BA) and Gerster et al. on FACED all agree. Our E25C R0 is about 0.69 pairwise accuracy.
   Any individual claim must beat a strong stimulus or history reference.
2. **Within 10 s, physiology is time-ordered but late.** EDA rises 4–10 s (Team 12) and phasic onset is about 1 s or
   later (Benedek & Kaernbach). Team 06's gain comes partly from 2 s *after* the clip. A same-horizon temporal design
   therefore has limited EDA support **by construction**. Workstream A must account for this before any outcome.
3. **Validity before personalisation.** Personal references help only when clean (Team 19). Rest subtraction can hurt
   (Team 09). Our E14 shows absolute gates break invariance.
4. **Identity is easier than state.** See Team 36 (59% against 27% same-participant retrieval) and Team 07 (prior
   ledger): personal signatures are strong, while personal reactivity is weak (our E15/E18/E24C).
5. **Sufficiency is a function of validity and accumulation.** Team 19's duration curve, Team 12's K-clip averaging
   and our E19 frontier (7.440 against 9.523 slots) are three different endpoints making the same structural point.
