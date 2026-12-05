# FREEZE E22: does static physiology add within-video individual-response information beyond personal calibration?

Frozen 2026-12-05 by CHALLENGER_A, before any E22 outcome. Base: E20 mounted pipeline (`campaign_e20`, `e20_temporal`)
reused unchanged for gating, eligibility, exclusions and extraction.

## Motivation

- **The labels-only result:** CHALLENGER_A found CAL-5 (offset from 5 earlier same-session ratings) +0.042
  [+0.008, +0.075] over a context model, on 211 IDs (`research/arena/challenger_a`).
- **What E20 found (mounted):** static physiology T1 0.516 vs context T0 0.511 (+0.0054).
- **What was never tested:** whether physiology adds anything once the person's own calibration is known.

## Population (E20's, unchanged)

- **Pipeline:** E20's Stage-0 gate (at least 150 IDs, at least 200 videos), the pinned non-C1 eligibility with C1 and
  mask exclusions, no eye streams, and E20's valid-trial rule (finite rating, at least one clean segment).
- **Exposure:** first exposure only.
- **Folds:** E20's person-disjoint folds (seed 20261204).
- **Session:** a participant × day, ordered by presentation `order` among valid trials.
- **Support:** positions 0–4.
- **Queries:** positions 10 and above.

## Information time

- **Offsets:** the mean of (r − norm) over the participant's own support videos only.
- **Norms:**
  - **Held participants:** training-fold video means.
  - **Training participants:** leave-own-participant-out training-fold means.
- **Never used:** the query rating, later ratings and held-fold participants' ratings.

## Arms (Ridge alpha 10 on within-training-video-centered ratings, E20 `_fit_ridge_predict`)

| Arm | Features |
|---|---|
| T0 | E20 context columns |
| T1 | T0 + E20 static physiology (`X.FEATURES`) |
| CAL5 | prediction = norm + offset (offset alone within a video) |
| **T1C (candidate)** | T1 columns + offset |

## Primary contrast

- **The contrast:** T1C − CAL5, using E20's statistic (same-video, same-fold, distinct-participant untied pairs;
  videos equally weighted; zero-self-pair crossed participant × video bootstrap, 1,000 draws, seed 20261205).
- **Decision:**
  - **`physiology_adds_beyond_calibration`:** the lower bound > 0 and the mean ≥ 0.01.
  - **`practical_gain_beyond_calibration_excluded`:** the upper bound < 0.01.
  - **`inconclusive`:** otherwise.

**Secondary (reported, no decision):**

- CAL5 − T1 (calibration vs physiology);
- T1 − T0 (E20's static gain on the query subset);
- CAL5 − T0.

## Negative control

**Wrong-person CAL5:** the offset is rolled to another participant of the same fold and day. Its concordance must lie
within ±0.01 of 0.5, otherwise the result is flagged `control_failure`.

## Exposure, resources and stopping

- **Exposure:** an exposed population, so the result is explanatory, not confirmatory.
- **Resources:** one organizer job, 3,300 s wall, CPU.
- **Stopping:** a single dispatch; no arm or rule changes after outcomes; technical failure gets one retry with an
  identical protocol.

## Amendment A1 (2026-12-05, before any E22 outcome; independent pre-dispatch audit)

1. **New arm:** T0C = T0 columns + offset.
   - **Primary contrast:** **T1C − T0C**, so the arms differ only in physiology. The original T1C − CAL5 mixed context
     with physiology.
   - **The decision rule above** now applies to T1C − T0C.
   - **T1C − CAL5:** demoted to secondary.
2. **The norm feature:** the ridge feature `ctx_norm` for training rows is the inclusive training-fold mean, as in
   E20. The leave-own-participant-out norm is used only to compute training offsets.
3. **The wrong-person control:** averaged over all non-self cyclic shifts within fold × day groups of size ≥ 2; it must
   lie within ±0.01 of 0.5.
4. **The scorer:** cross-checks Stage-0 thresholds (150 / 200), `support_k` = 5, `query_from` = 10 and the computed
   status.
5. **Reporting:** rating ties, prediction ties and total same-video pairs are reported.
