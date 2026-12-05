# CHALLENGER_A frozen protocol: the personal-calibration boundary of within-video individual response

Frozen 2026-12-05, before any outcome of this analysis was computed. Base `4b5306d`. Branch
`research/arena-claude-20261205`. The hash of this file is recorded in `CANDIDATE_MANIFEST.json` before the run.

## Question

E20 measured within-video individual-response concordance from calibration-free physiological models: T2 0.51868 and
T3 0.51882. **How much within-video ordering of individual arousal ratings is recoverable from k ratings the same
participant has already given earlier in the same session, and does static physiology add beyond that calibration?**

## Estimand (identical to E20's statistic)

**Within-video pairwise concordance:**

- **Pairs:** two *different* participants who viewed the same video, both in the same person-disjoint outer fold
  (5 folds, deterministic SHA-256 of the participant ID), with untied arousal ratings.
- **Scoring:** concordance is 1 if the predicted ordering agrees with the rating ordering, 0.5 for a prediction tie,
  and 0 otherwise.
- **Weighting:** each video weighted equally.

## Population (labels; exposed; explanatory, not confirmatory)

- **Eligibility:** the authoritative 211-code non-C1 set, reconstructed by `cohort_filter.read_assignments` with
  both pinned hashes.
- **Exclusions:** cohort 1, masked and ambiguous codes are excluded; the `testsubject` theme is excluded.
- **First exposure:** the earliest (day, presentation order) rating of each participant × video.
- **Session:** a participant × day, ordered by `video_presentation_order`.
- **Support:** the first k rated videos of the session.
- **Queries:** every later video of the same session. The query set is **fixed at k = 10** for every arm, so all arms
  share identical query cells and pairs.

## Information time

- **What a query may use:** only ratings of the same participant's earlier videos in the same session, plus
  training-fold stimulus norms (participants of the other four folds).
- **What is never used:** the query rating, later ratings, other days, and held-fold participants' ratings.
- **The test:** a perturbation test asserts that changing any later rating leaves every prediction unchanged.

## Arms (two predeclared candidate arms)

**The offset (training-fold norm):** offset_i(k) = mean over the k support videos w of (r_iw − norm_w), where norm_w is
the training-fold mean rating of w.

- **A1, CAL-5 (primary):** prediction = norm_v + offset_i(5).
- **A2, CAL-5 + context (secondary):** A1 plus the T0-replica context model below.

## Comparators (matched, same pairs)

- **B0, norm only:** constant within a video, so every pair is a prediction tie and scores 0.5.
- **B1, T0-replica:** Ridge (alpha 10) on presentation order, day and the training norm. It is fitted on training
  folds with within-video-centered targets (E20's `_fit_ridge_predict`).
- **Reference only, not matched:** the E20 mounted T2 and T3, which used a different population and all trials.

## Descriptive frontier (not inferential)

The same estimand for CAL-k with k ∈ {1, 3, 10}, on the same k = 10 query cells.

## Primary contrast and decision

**The contrast:** A1 − B1, with a zero-self-pair crossed participant × video bootstrap (E20's procedure, 1,000
draws, seed 20261205).

**Decision rules:**

- **`calibration_dominates_physiology_boundary`:** the 95% lower bound > 0.01 (E20's frozen practical margin).
- **`calibration_gain_unestablished`:** the lower bound ≤ 0.01 < the mean.
- **`no_calibration_gain`:** the mean ≤ 0.01.

**Secondary contrast:** A2 − A1, reported with its CI, no decision.

## Negative controls (frozen)

1. **Wrong-person calibration:** the offset is taken from a deterministic other participant of the same fold and
   session day. It must give a concordance within ±0.01 of 0.5, otherwise the result is flagged.
2. **Future-perturbation invariance:** it must hold exactly.
3. **Held-theme sensitivity:** queries are restricted to themes absent from the session's support. This is reported
   as a sensitivity, not a decision.

## Interpretation limit (stated in advance)

A person-level offset may reflect rating-scale use or a stable affective bias. **This design cannot separate them.**
No biological claim is made.

## Resources and stopping

- **Compute:** local CPU, labels only (no physiology in this round), under 15 minutes.
- **Stop conditions:** a single run; no arm changes after outcomes; a hash mismatch or a failed perturbation test
  stops the run.
