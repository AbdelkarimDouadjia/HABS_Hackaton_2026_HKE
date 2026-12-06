# Competitor transfer (public evidence only)

Written 2026-12-06 by Worker E (an AI agent) on branch `research/arena-claude-20261205` (HEAD `95fed4f`). Draft for
team review.

## Rules followed

- Sources: the committed ledger `../competitors/COMPETITOR_LEDGER_FINAL.md` (2026-12-05) and public repositories.
- No code was copied. Nobody was contacted. No issue, star, fork or pull request was made.
- **No ranking, score or "first place" is stated or implied.** Different endpoints are never compared.
- "Measured consequence" is filled only when we measured something on our side. Otherwise: "not measured".

## What was re-checked this session

Each revision below was confirmed to exist publicly with a read-only `gh api repos/<repo>/commits/<sha>` call
(2026-12-06). **Content was not re-read this session**: every competitor fact comes from the ledger, which records
how it was read (Code, Paper, README, Prior).

| Team | Repository @ revision | Commit date (UTC) | Exists |
|---|---|---|---|
| 19 | `adamoulfi2005-hub/Hackathon_HABS_Team_19_Preprocessing` @ `09fc4dd5` | 2026-12-05 | yes |
| 12 | `mathiaschebbah/habs` @ `1d7837b0` | 2026-12-02 | yes |
| 05 | `ShuaiLUO2024/habs-team05-physio-sync` @ `161ac0de` | 2026-11-28 | yes |
| 32 | `HazourliTasnim/habs-totally-spies` @ `71a489fa` | 2026-11-29 | yes |
| 11 | `Louisagzz/hackaton-habs` @ `9a6cd68b` (branch `integration/team11-final` per ledger; branch not re-checked) | 2026-12-05 | yes |
| 06 | `miakovlevv/habs-team06` @ `1c6a3312` | 2026-11-29 | yes |
| 36 | `sashsutton/hack-paper-2026` @ `0e32dcd4` | 2026-11-29 | yes |
| 24 | `claragarciaperez9/24-team-neuroai-habs` @ `4f0f7602` | 2026-12-05 | yes |
| 03 | `mohamedsadokaissaoui/Habs-Neuro-AI` @ `138ff389` | 2026-12-03 | yes |

Repositories may have moved on since these revisions. Nothing after them was read.

---

## Team 19 @ `09fc4dd5` (ledger: Code + Paper)

| Step | Content |
|---|---|
| Result | Pre-specified: 30-s per-electrode calibration on raw rest vs a learned single threshold, −5.8 [−10.4, −1.3] points of sensitivity (n = 222). Exploratory: blink-free 60-s calibration +13.1 [+8.7, +17.6] at equal false alarms |
| Limitation | The exploratory gain was chosen among 4 variants (post hoc). Ground truth is indirect (instructed artefacts). No licence, so nothing can be reused as code |
| Principle | A personal reference helps only if it is valid. An uncleaned reference can be worse than none |
| Our independent implementation | (1) E29C synthetic reference-integrity witnesses W0–W6 (`e29c/E29C_REPORT.md`). (2) The exact deletion envelope for the personal correction (`physiotrust/reference_stability.py`, 16 tests). (3) E30C, a reference-stability gate on real held sessions: **frozen, not executed** (`physiotrust/FREEZE_E30C.md`) |
| Measured consequence | Synthetic only: the mean-based personal arm is harmful under a noisy or artefacted reference; the shrunk median resists sparse artefacts (RMSE 0.377 vs 0.801). 2 of 28 frozen predictions were not met and are reported. On real data: **not measured** |

## Team 12 @ `1d7837b0` (ledger: Paper + code macros)

| Step | Content |
|---|---|
| Result | Within 10 s: EEG < 1 s, heart rate and breathing 1–3 s, EDA 4–10 s. The raw-EEG increment for heart-rate forecasting shrinks to 0.0139 bpm [−0.0084, 0.0370] against a nonlinear body-only baseline (from 0.1085 against a linear one) |
| Limitation | Retrospective development set; no sealed test (their own statement) |
| Principle | Compare against the strongest matched baseline before claiming an increment |
| Our independent implementation | E24C: static physiology tested against T, the strongest personal-history reference. E27C: same-horizon temporal physiology tested against T and an order-removed arm O |
| Measured consequence | E24C PH1 − T accuracy −0.0000348 [−0.00207, +0.00179]. E27C P − T −0.00040 [−0.00375, +0.00227]; P − O +0.00109 [−0.00305, +0.00572]. Both gains excluded at 1 point (`release/CLAIMS.json`) |

## Team 05 @ `161ac0de` (ledger: README + Code, MIT)

| Step | Content |
|---|---|
| Result | Stimulus-only CLIP features predict clip arousal and valence at ρ 0.80 and 0.88; physiology changes ρ by at most 0.002. Their code notes that metadata video events last 10 s while files can be longer; the outcome of their check is not committed |
| Limitation | Clip-level population endpoint; uses eye data |
| Principle | The stimulus dominates the population signal. Nominal file length is not presented duration |
| Our independent implementation | E25C population ordering references; E26 outcome-blind duration audit |
| Measured consequence | E25C population ordering accuracy R0 0.6925 (exposed labels). Duration audit: 0 of 4,941 aligned local non-C1 trials reach 12 s (`final/feasibility/DURATION_AUDIT_E26.json`), so the E26C design was stopped before dispatch |

## Team 32 @ `71a489fa` (ledger: README; code read in an earlier ledger)

| Step | Content |
|---|---|
| Result | On unseen people: all-signal decoding r 0.14 (arousal), 0.19 (valence); knowing the video gives r 0.63 and 0.89. EEG predicts the individual deviation from others' valence at r = 0.08 |
| Limitation | A deviation target is not invariant to person-specific monotone rating maps. This does not mean their numbers are wrong |
| Principle | Split a rating into shared and individual parts to decide when to personalise |
| Our independent implementation | Rank-native ordering targets in E24C and E25C, invariant to any strictly increasing per-session map |
| Measured consequence | Personal history over population plus context: T − REF +0.0081 [+0.0041, +0.0129] ordering accuracy (E24C, exposed). Small, below our 0.01 margin |

## Team 11 @ `9a6cd68b`, branch `integration/team11-final` (ledger: README + tables)

| Step | Content |
|---|---|
| Result | 61 participants, 2,416 queries: ratings 1.572667 vs rest EEG 1.571220 participant-macro MAE; simultaneous 95% difference [−0.01150, +0.00861]; stopped by a predefined rule. Population study: arousal ΔMAE −0.051 [−0.123, +0.022] |
| Limitation | Subjective 1–9 MAE; matched panels with different eligibility (their own README) |
| Principle | A previous-rating reference is the bar physiology must clear. Stop by a predefined rule. Ship a complete jury package |
| Our independent implementation | T/REF/LAG history references (E24C); T_ONLY as the comparator in E28C; our own jury package under `final/jury/` |
| Measured consequence | E28C: a learned policy for when to use physiology vs history alone, −0.0004760 [−0.0019776, +0.0009288] decision-loss reduction; label `value_use_gain_excluded` |

## Team 06 @ `1c6a3312` (ledger: README + preregistration)

| Step | Content |
|---|---|
| Result | Preregistered: skin conductance read 2–12 s vs 0–10 s after onset, +0.007 AUC, p = 0.020 (98 participants). A first 12-participant confirmation of another primary was not confirmed (p = 0.92), and they disclose it |
| Limitation | The 2–12 s window runs 2 s past the 10-s clip, so it is retrospective conditional information. Small effect |
| Principle | EDA is late. Label any post-clip window as retrospective |
| Our independent implementation | Information-time discipline: E27C crops at clip end − 0.05 s, before the rating period |
| Measured consequence | **Not measured** for EDA specifically. E27C as a whole excluded a 1-point gain from time order |

## Team 36 @ `0e32dcd4` (ledger: Paper, LaTeX)

| Step | Content |
|---|---|
| Result | 10-s clips with a 2-s pre-onset baseline. On a 50-participant subset, 139 of 2,471 labelled trials were rejected as shorter than 9.9 s. Contrastive learning with other-participant negatives retrieves the same participant 59% of the time (chance 3%); intra-participant embeddings decode arousal below the video prior |
| Limitation | 38 participants, one cohort |
| Principle | Identity is easier to learn than state. A pre-onset baseline is a reference window, not a verified rest state |
| Our independent implementation | E26 duration audit; E15/E18 person-stability analyses |
| Measured consequence | 0 of 4,941 trials ≥ 12 s (E26). E18: 8 of 10 targets fail the frozen cross-day reactivity test (`physiotrust/evidence.json`) |

## Team 24 @ `4f0f7602` (ledger: Code, re-verified 2026-12-05)

| Step | Content |
|---|---|
| Result | Per-modality 1-D CNN then GRU on causal 10-s windows every 2 s |
| Limitation | The split is 70/30 *within* each participant-day, so the same people are in train and test. The checkpoint is chosen and reported on the same test loader. Whole-segment `resample_poly` before windowing gives a small look-ahead |
| Principle | Recompute features from each prefix; never slice a full-clip transform |
| Our independent implementation | E26C crop-first design with prefix/suffix perturbation tests (synthetic) |
| Measured consequence | **Not measured** on real data: E26C was suspended by the duration audit |

## Team 03 @ `138ff389` (ledger: Code + config)

| Step | Content |
|---|---|
| Result | An H100 configuration for a contrastive encoder (InfoNCE, within-participant negatives, float16 storage, bf16, process-pool loading). **No numeric result committed** at this revision |
| Limitation | Uses a pupil stream, which our eye-free rule excludes |
| Principle | Efficient GPU engineering; a selection group separate from validation |
| Our independent implementation | **None** |
| Measured consequence | **Not measured** |

---

## Retained rows (ledger facts only; no new reading)

| Team | Status in ledger | Retained fact |
|---|---|---|
| 01 | README @ `6745c7a4` | Unpleasant clips slow heart rate 1.1 bpm more than calm ones (95% CI 0.9–1.3; 337 participants). Population, between-video effect; within-video null |
| 04 | README @ `a57e6b57` | Organiser template; no verified result |
| 07 | README @ `1420920c` + Prior | Template at HEAD. Earlier cross-session EEG re-identification (Top-1 0.9712) **not re-verified** |
| 09 | README @ `38a52ee8` | Best AUC 0.536 (arousal), 0.525 (valence) vs a chance threshold 0.508. Subtracting same-day rest lowered arousal performance in 8 of 9 combinations |
| 14, 18, 23, 35 | Not located | No public repository found; no claim made |

These revisions were not re-checked this session.

## What we take from all of this (no ranking)

1. **Stimulus first.** Teams 05, 32 and 36 and the FACED confound paper agree that the stimulus drives most of the
   signal. Physiology must beat a strong stimulus or history reference.
2. **Validity before personalisation.** Teams 19 and 09 show bad references hurt. Our envelope and E29C address
   this mathematically and synthetically. On real held sessions (E30C) a ±4 spike on one support value per coordinate cost the
   operational rule 0.024; an envelope gate recovered about half, always trimming one value recovered more, and no
   support-based rule beat the population prior under a coherent shift (fixed shrinkage came closest).
3. **Short clips limit temporal physiology.** Teams 12, 06 and 36 and our E26 audit point the same way.
4. **Strong baselines and predefined stops.** Teams 11 and 12 practise both; our E24C, E27C and E28C negatives do too.
