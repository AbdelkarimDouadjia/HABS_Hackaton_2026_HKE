# PHYSIO-DYNAMICS Amendment 2 (2026-12-06): post-hoc slope-only diagnostic. After the single run; no decision power

**Status.** Written after `DYNAMICS_RESULTS.json` was recorded. The frozen decision is unchanged:
**dev_gain_excluded** (A2 −5.26% [−6.55, −4.16] against M18@5). This amendment adds no candidate and changes no label.

**Why.** A1 (chronology only, ridge α = 10⁴ in most folds) is as harmful as A2 (−5.44%). With standardised, mean-zero
features, the main non-zero term is the ridge **intercept**: the mean of the training residuals. Under an
absolute-error endpoint, adding the mean of skewed residuals hurts; EDA moves from 2.05 to 2.28. That is a defect of
the residual model's link, not a property of pre-onset physiology.

**Diagnostic (`slope_diag.py`; frozen before it runs).**
- Same folds, records, features, α grid and inner selection as the frozen run.
- Every residual model's intercept is removed: forecast = M18@5 + slopes · z.
- Because the features are centred on training rows, the slopes equal those of the intercept model.
- Arms:
  - **D1:** chronology slopes.
  - **D2:** chronology + pre-onset slopes.
  - **D2-N2:** lag-1 misaligned pre-onset.
- Reported: D1, D2 and D2-N2 against M18@5, D2 against D1, per modality and per coordinate, with the same participant
  bootstrap.

**Reading.** Descriptive only. Any positive result here would need its own freeze and a fresh population before it
could be called a gain. The 32 cohort-4 and 68 cohort-2 day-1 sessions are now exposed to this question.
