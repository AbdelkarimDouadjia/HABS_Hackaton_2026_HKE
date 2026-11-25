> Published copy of a note from the team's local research archive. Receipts and logs it names stay local (they are aggregate-only, but tied to restricted runs); their values appear in `../evidence.json` with the sha256 of each source file.

# Stimulus identity, time and person: how each leakage route is closed in the M18 / PhysioTrust protocol

**Why this matters:**

- Gerster, Sirotina, Orlovskii, Hertz, Champaud, Guarino & Tulli (bioRxiv 2026, doi 10.64898/2026.06.12.731889) show
  that apparent EEG emotion decoding on FACED can come from **stimulus identity** and **temporal dependence** rather
  than experienced emotion. Our summary of the paper is taken from the team's internal literature audit (not
  published); the paper was not re-read for this note.
- The lesson for us: every gain must survive splits that separate person, stimulus and time, and must be measured
  against a baseline that already knows the stimulus.

## Route by route (checked in the published code at `56bb131`; the engine uses the same code)

| Route | How it is closed | Where |
|---|---|---|
| Person leakage | Folds are drawn over participant IDs. Fitting raises `ID leakage` if a held ID is in training. The engine raises `ID_LEAKAGE` and refuses participant identifiers in requests. | `session_models.folds`, `session_models.predictions`; `engine.Population.residualize`, `engine.parse_request` |
| Cohort aliases | The same recorded code in another cohort is not linked across days (`assert recent.cohort.eq(cohort)`). Only one Day-2 session per ID is evaluated. | `calibration.support_and_queries`, `session_models.sessions` |
| Stimulus leakage | **held_clip** and **held_theme** designs hold out a third of clips or themes. Session records raise `stimulus leakage` / `theme leakage` if a held query video or theme appears in training or support. The double-unseen node (new person and new theme) stayed calibrated on H100. | `session_models.permitted`; `reliability_intervals.session_records` |
| Repeated videos | Support uses first exposures only. Queries must be first exposures whose video is not in the support. The engine refuses `QUERY_REPEAT_EXPOSURE` and `QUERY_VIDEO_IN_SUPPORT`. | `session_models.sessions`; `engine.parse_request` |
| Temporal leakage | Support comes only from the first 10 clips. Queries are later clips (order > 10) that start after the last early clip ends, and they are the same at every budget. The engine refuses `QUERY_OUTSIDE_VALIDATED_RANGE` and `QUERY_BEFORE_SUPPORT_END`. | `session_models.sessions`; `engine.parse_request` |
| Future-query information | Query targets never enter the prediction; the residual of a query is used only to score it. The engine refuses query clips that carry targets (`QUERY_TARGETS_GIVEN`). | `reliability_intervals.session_records`; `engine.predict` |
| Target-derived or rating features | The pre-video baseline uses context only (cohort, video, theme, category, day, order, exposure). Ratings are asserted absent from features. | `calibration.common`, `ratings.columns` |
| Transductive normalization | Scales, penalties, rest calibrators and conformal multipliers are all fitted on training IDs only. The calibration folds sit inside the training IDs. | `session_models.scale_for`, `median_baseline.select_alphas`, `robust_rest_eb.train_m13_calibrators`, `reliability.calibrate` |
| Support selection | Slots are fixed by chronology before any quality or eligibility filter, so a session cannot choose its best clips. | `calibration.support_and_queries` (comment "Freeze slots and query boundary before filtering") |
| Eye data | Not used anywhere in the engine. The published path is identical without eye columns (E1). | `engine.validate_training`, `engine.parse_request`; `RESULTS.md` |

## Where our task differs from FACED decoding, and what remains open

- **The targets are measured physiology, not assigned emotion labels.** The specific confound in the paper is "the
  video's emotion category stands in for the person's experience", and it cannot arise for our targets. We make no
  emotion claim.
- **Analogous risk: stimulus-locked responses.** A model can look good by predicting each video's average
  physiological response, which is shared across viewers.
  - Every gain we report is relative to **M0**, a population model that already knows video identity, theme and
    category.
  - The personal steps (rest priors, calibration clips) are measured on top of it.
  - The held-theme design tests new stimuli.
- **Open:** in the primary held-ID design, query videos were watched by *other* training participants. That is
  legitimate for pre-video prediction, because the stimulus is known in advance. But it means held-ID numbers include
  learned stimulus effects. Held-theme numbers are the stimulus-generalization evidence and are reported separately.
- **Open:** temporal dependence within a session. Queries follow the support in time, so slow drift shared by support
  and queries could inflate personal gains. The order > 10 boundary and the identical query set across budgets limit
  but do not remove this. Finding 4 in the research index shows EEG low-frequency offsets drift within a session.
