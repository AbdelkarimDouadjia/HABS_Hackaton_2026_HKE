# E16 pre-registration: a split-conformal construction with a finite-sample guarantee, and joint multimodal coverage

**Status:** written and hashed before any E16 code exists. Amendments are dated and hashed before outcomes.

## Why

`CONFORMAL_ASSUMPTIONS_AUDIT.md` records that the PhysioTrust intervals are **cross-fitted**. Calibration residuals
come from inner models fitted on about 2/3 of the training IDs, while held residuals come from the outer model fitted
on all of them. So the split-conformal finite-sample theorem does not apply. Coverage is also marginal per
coordinate, never simultaneous across the ten coordinates.

E16 builds the construction the theorem covers and measures what validity costs. It then measures joint
(all-coordinate) coverage and builds an interval that targets it.

## Data role and exposure

- **Population:** the same as E13 Part B: Day-2 sessions, cohorts 2 and 3, budget 5, the E13 outer folds, frozen
  point predictor and personal scale.
- **Exposure:** the fifteenth look at the non-C1 cohorts. There is no model selection for the hand-in route. A
  result can change only the wording of what the intervals claim, and, after owner approval, an opt-in engine mode.

## Constructions (inside each outer training set; held IDs are never used)

- **CF (incumbent):** exactly as E13 BASE. Cross-fitted calibration (`campaign_e13.fit_fold`), outer model on all
  training IDs, personal scale, the participant-cluster weighted quantile.
- **SPLIT (proper split):**
  - **Split:** the training IDs are divided by a fixed hash (namespace `e16-split`, frozen seed) into FIT (2/3) and
    CAL (1/3).
  - **One model:** a single Day-2 population model is fitted on FIT only. That same model predicts CAL and the held
    IDs.
  - **Score function:** the personal-scale prior τ, and the per-coordinate normalizers used by the joint score, are
    estimated **on FIT only**. They come from a 2-fold cross-fit inside FIT, so the score function never sees CAL.
  - **Conformity score:** |error| / σ_personal, per coordinate.
  - **Quantile, `SPLIT_SUB`:** each CAL ID contributes **one** score, from a query drawn uniformly with frozen seed
    16. The threshold is the ⌈(n+1)(1−α)⌉-th smallest of the n CAL scores.
  - **Guarantee:** if participant IDs are exchangeable, P(a uniformly drawn query of a new ID is covered) ≥ 1 − α,
    in finite samples, per coordinate. Seed sensitivity is reported over 20 alternative draw seeds (not gated).
  - **`SPLIT_POOLED` (reported):** the same split with the pooled participant-weighted quantile (the incumbent
    weighting). It is a hierarchical "pooled CDF" construction; no exact guarantee is claimed for it.
- **Joint intervals (the target is all evaluated coordinates of a query at once):**
  - **`MARGINAL_JOINT`:** the joint coverage of the per-coordinate `SPLIT_SUB` intervals (expected to be low).
  - **`BONFERRONI`:** `SPLIT_SUB` at level 1 − α/J per coordinate, where J = 10.
  - **`MAX_SCORE`:**
    - **Score:** s = max_j |e_j| / (σ_j · c_j) over the query's finite coordinates. c_j is the FIT-only median of
      |e_j| / σ_j.
    - **Threshold:** `SPLIT_SUB` on s, with one query per CAL ID.
    - **Half-widths:** q · σ_j · c_j.
    - **Guarantee:** P(all evaluated coordinates of a uniformly drawn query of a new ID are covered) ≥ 1 − α, under
      ID exchangeability.

**Levels:** α = 0.10 (primary) and 0.20.

## Metrics on held IDs (outer folds; every query of every held ID)

- **Per-coordinate:** coverage, mean width and interval score.
- **Point error:** the MAE of each construction's own model. SPLIT's model sees only 2/3 of the training IDs.
- **Joint:** joint coverage and mean joint width.
- **Worst cases:** worst modality and worst cohort.
- **Per ID:** the share of IDs whose own coverage is more than 10 points under nominal.
- **Comparisons:** paired differences by held ID (bootstrap, 2,000 resamples, seed 16), on matched query keys.

## Hypotheses

- **H1, primary: the cost of validity.**
  - **Statistic:** the relative change in pooled 90% interval score, `SPLIT_SUB` vs CF, with an ID-bootstrap 95%
    interval.
  - **Labels:**
    - `validity_is_cheap` if the upper bound is < +5%;
    - `validity_is_costly` if the lower bound is > +5%;
    - `inconclusive` otherwise.
  - **Also reported:** the coverage of both constructions, the MAE change, and the CF over-coverage (or not) against
    the guarantee.
- **H2, joint coverage.**
  - **H2a:** the joint 90% coverage of `MARGINAL_JOINT`. The label is `marginal_intervals_not_jointly_valid` if its
    upper bound is < 0.85.
  - **H2b:** `MAX_SCORE` reaches its target. The label is `joint_target_met` if the joint 90% coverage lower bound is
    ≥ 0.87. Otherwise it is `joint_target_not_met`.
  - **H2c:** the mean width of `MAX_SCORE` relative to `BONFERRONI`. The label is `max_score_narrower` if the
    bootstrap upper bound of the ratio is < 1, `bonferroni_narrower` if the lower bound is > 1, and `no_difference`
    otherwise.
  - **Reading:** H2b is largely a construction check; finite-sample validity is the theorem's claim. Its value is
    the measured width cost of simultaneous coverage.

## Controls and limits (stated in advance)

- **Exchangeability:** participant IDs must be exchangeable. Cohorts 2 and 3 are pooled (about 81% cohort 2), and
  stimuli are shared, so exchangeability holds only conditionally on the video set. Worst-cohort coverage is
  reported, not guaranteed.
- **Scope of the guarantee:** it concerns a **uniformly drawn query of a new ID**. It is not conditional on the
  person, and not for every query of a session.
- **Point model:** SPLIT uses a smaller model; part of any cost is point accuracy, which is reported separately.
- **Outputs:** aggregates only. No per-ID values leave the job.
- **Scorer:** `python -B -m physiotrust.score_e16` pins this file's LF sha256 and re-derives every label.

## Amendment A1 (2026-11-29, before any E16 execution; from an independent code review)

1. **Bonferroni feasibility:** a rank at α/J = 0.01 needs n_CAL ≥ 99 (≥ 49 at α/J = 0.02), and each fold has about
   27 CAL IDs.
   - **Infinite threshold:** an infinite half-width counts as covered and is excluded from width and interval score.
     Its share is reported, together with the count of infinite coordinates.
   - **H2c:** it is `bonferroni_infeasible` when any 90% Bonferroni coordinate is infinite.
2. **Common units:** SPLIT errors and half-widths are rescaled into CF's normalized units (the FIT scale over the
   full-training scale, per fold), so H1's interval score and the MAE are compared in the same units. Coverage is
   unaffected.
3. **Outputs (implementing the pre-registration):**
   - per-coordinate coverage and width, and the minimum coordinate coverage;
   - per-ID shares based on the per-coordinate means;
   - E13's hashed query-key format, checked per fold before thresholds are computed.
4. **Labels:**
   - **H2a:** the alternative label is `marginal_joint_not_shown_low`.
   - **Empty statistics:** any label whose statistic is empty is `insufficient`.
   - **Failed analysis:** a failed analysis records its error type as `analysis_failed:<type>`.
5. **c_j:** the median over FIT-internal cross-fit IDs of each ID's median |e_j| / σ_j, computed from the half-FIT
   models. It never uses CAL.
6. **Reading:** coverage is conditional on the realized FIT/CAL split. Per-fold realized coverage varies (SD about
   0.06), so a single shortfall would not refute the theorem.

## Amendment A2 (2026-11-29, before any E16 execution; second review pass)

1. **H1 guard:** H1 is `split_sub_infinite` if any 90% `SPLIT_SUB` coordinate has an infinite threshold. Such a
   coordinate would drop out of SPLIT_SUB's interval score but not CF's.
2. **Per-coordinate interval score:** it is output, as pre-registered.
3. **Reading:** coverage is always read together with `inf_share`, because an infinite interval covers trivially.
