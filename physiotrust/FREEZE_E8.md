# E8 pre-registration: how much individual calibration survives a change of recording day?

Written 2026-11-28, before any E8 code was written or run on HABS data. It applies to the HABS organizer mount only
(`physiotrust/campaign_e8.py`). Synthetic fixtures test the code and carry no scientific weight.

**Data role:**

- **Exposed development:** this is the tenth look at the non-C1 cohorts.
- **Day-3 sessions:** they have entered training pools and the earlier cross-visit rest analysis, but have never
  been scored as a target in this design.
- **No independent confirmation:** none is available.
- **Exclusions:** C1, ambiguous and organizer-masked recorded codes are excluded exactly as in E3–E7; eye streams are
  never read.

## Question and prior evidence

**Question:** when a person returns on a later day, how much of the useful personal calibration can come from their
earlier visit, and how much must be recalibrated within today's session?

**Prior evidence, which this design does not re-tune:**

- **H100, cross-visit rest (M15–M17):** an earlier visit's rest kept about half of the same-visit rest benefit.
- **Local, earlier-visit profile (17 C2 sessions):** used as an empirical-Bayes prior at 5 support clips, it lost to
  plain same-session calibration (−1.3%). At 0 clips it was +3.4%, which was not resolved.
- **Local, offset drift:** respiration and heart-rate-variability offsets were stable within a session, while EEG
  low-frequency offsets drifted.

## Population and folds

**Rows:** the eye-free four-modality frame extracted by the guarded raw pathway (as in E6–E7).

**Target sessions:**

- **Eligibility:** a Day-2 or Day-3 session that passes the benchmark session rules (`day_sessions`), and whose
  recorded ID has an earlier evaluable day.
- **Source session:** the most recent earlier day.
- **Earlier profile:** the source session's coordinate j is usable when at least 5 of its exposure-1 clips have a
  finite residual.

**Folds:**

- **Outer:** 4 folds by recorded ID over all IDs and all days, namespace `e8-outer`, seed 301126. Every session of a
  held ID is in the same fold.
- **Population model:** for each fold it is trained on all days of the other folds' IDs. The model is M18 (common
  median baseline, penalty selection, rest calibrators and EB rules); the calibrator sessions come from all days.
- **Leakage guard:** the model never sees the held person. `residualize` refuses any overlap.

**Two transitions, reported separately and never pooled:**

- **T2:** earlier day 1 → target day 2. **Primary.**
- **T3:** earlier day 2, or day 1 when no day 2 exists → target day 3. **Secondary.**
- **Minimum size:** each needs at least 8 IDs (`MIN_HELD_IDS`), or it is reported `insufficient_data`.

## Arms

Every arm is a shift added to the population prediction, on the same target-session queries. Queries are clips with
order > 10, exposure 1, not shown in the first 10 clips, starting after the early block.

| Arm | Shift |
|---|---|
| POP | 0. No personal information. |
| REST_k | M18 today: an EB update of today's first k support clips toward today's rest prior, for k = 0, 1, 3, 5. |
| PREV_RAW | p, the mean residual of the earlier session's exposure-1 clips, per coordinate. Earlier day only. |
| PREV | β_j · p_j. Earlier day only. |
| COMB_k | The EB update of today's k support clips toward the prior a_j · rest_j + b_j · p_j, for k = 0, 1, 3, 5. |
| DONOR_k | COMB_k with p taken from another held target session of the same fold and transition, for k = 0 and 5. This is the wrong-person control. |

- **Missing profile:** if p_j is not usable it contributes 0.
- **Coefficients (β, a, b):** fitted per coordinate by session-balanced least squares with no intercept.
  - **Response:** the target session's mean query residual.
  - **Predictors:** p (for β), or rest prior and p (for a, b).
  - **Data:** only T2 target sessions of the **other** outer folds. This is the same cross-fitting pattern as the
    conformal calibration.
  - **T3 coefficients:** T3 uses the T2 coefficients, so T3 tests the frozen rule out of sample.
  - **Fallback:** with fewer than 10 usable sessions for a coordinate, β = 0, a = 1 and b = 0, so COMB = REST.
  - **No tuning:** none, beyond the existing M18 rules.
- **Donor rotation:** within a fold, target sessions are ordered by the sha256 of the recorded code and rotated by
  one. The code itself is never written.

## Error and aggregation

**Per query:** mean |error| within each modality, then the mean over the four modalities; this is the normalized MAE
of E3–E7.

**Per ID:** the mean over the session's queries. Each ID has one target session per transition.

**Contrasts:**

- **Statistic:** paired per-ID differences, with a 4,000-draw ID bootstrap (seed 301126) and percentile 95%
  intervals.
- **Reported alongside:** improved, worsened and tied ID counts (tie: |difference| < 1e-12).

## Frozen decisions

**H1. Primary, T2.** Does an earlier visit add to today's rest at zero support?

- **Contrast:** d1 = MAE(REST_0) − MAE(COMB_0).
- **Control:** c1 = MAE(DONOR_0) − MAE(COMB_0).
- **Labels:**
  - `earlier_visit_improves_cold_start`: mean d1 > 0, CI lower bound > 0, and c1's CI lower bound > 0.
  - `improvement_not_person_specific`: as above, but c1's lower bound ≤ 0.
  - `earlier_visit_worsens_cold_start`: d1's CI upper bound < 0.
  - Otherwise `not_resolved`.
- **Practical relevance:** a flag reports whether d1 ≥ 1% of MAE(REST_0). It does not change the label.

**H2. Secondary, T2.** Does the earlier visit still help at 5 support clips? This replicates the failed local prior.

- **Contrast:** d2 = MAE(REST_5) − MAE(COMB_5).
- **Labels:** the same as H1, with DONOR_5 as the control.

**H3. Descriptive, T2 and T3.** How much calibration survives the change of day?

- **Statistics:** r5 = (MAE(POP) − MAE(PREV)) / (MAE(POP) − MAE(REST_5)) and
  r0 = (MAE(POP) − MAE(PREV)) / (MAE(POP) − MAE(REST_0)).
- **Uncertainty:** ratios of mean ID differences, with the same bootstrap. A draw whose denominator is ≤ 0 is counted
  and dropped.
- **Labels:** none.

**H4. Secondary, T2.** Does the earlier visit personalize today's cold-start intervals?

- **Point prediction:** REST_0 in both arms, so only the scale differs.
- **Global arm:** scale 1.
- **Earlier-visit arm:** scale s_j = the shrunk mean |residual| of the earlier session's exposure-1 clips. The prior
  is the other folds' ID-mean |REST_0 error|; pseudocount 5, floor 1e-6, as in `reliability_intervals.shrunk_scale`.
- **Multipliers:** participant-cluster split-conformal quantiles of |error| / scale over the other folds' target
  sessions, at the 80% and 90% levels, per coordinate (`cluster_quantile`).
- **Interval score:** for a central interval of half-width h at level 1 − α, width 2h + (2/α)·max(0, |e| − h).
- **Aggregation:** coverage and interval score per query over modalities, as for MAE, then per ID.
- **Labels:**
  - `earlier_visit_intervals_help`: the 90% interval-score gain (global − earlier) has CI lower bound > 0, and the
    earlier arm's coverage is ≥ 0.85 at 90% and ≥ 0.75 at 80%.
  - `earlier_visit_intervals_worse`: the CI upper bound < 0.
  - Otherwise `not_resolved`.

**T3:** H1, H2 and H4 are computed on T3 with the same rules and reported as secondary.

**Multiplicity:** H1 is the single primary test. Everything else is secondary or descriptive and is not adjusted.

## Also reported (descriptive)

- **Per arm:** MAE overall and by modality.
- **Per cohort:** results for each cohort within T2, never pooled across transitions.
- **Coefficients:** β, a and b per coordinate, as fold means. The respiration level coefficient bears on the
  belt-gain reading.
- **Profile usability:** the share of usable earlier-profile coordinates.
- **T3 source days:** how many T3 sessions use a Day-2 versus a Day-1 source.
- **Counts:** query counts, a query-key sha256 per transition, and conformal cap hits.

## Not claimed

Whatever the outcome, this design cannot show:

- **Stable biological individuality:** the respiration offset may be belt gain, and electrodes are re-applied.
- **Generalization to stimuli never seen:** the stimuli are shared with training, as in E5 and E6b.
- **Clinical value.**

## Execution

- **Hardware:** CPU on the HABS runner.
- **Wall-time plan:** 3,300 s, of which extraction gets at most 1,500 s, analysis at most 1,500 s and finalization
  90 s.
- **Output:** aggregate JSON only. Any participant-style code is refused at write time.
- **Completion:** the job counts as completed only if every stage is computed.

## Amendment A1 (2026-11-28, before any E8 outcome exists)

**Why:** an independent pre-dispatch review of the code found defects and gaps. No E8 run, on HABS or locally on
real data, had happened. The original text above is unchanged. Its LF sha256 was
`e5d0e9619b0e8387cf8321948955931b3fdfdad6bf31f683adbddfd9a8746d72`, recorded in `PRE_E8_SHA256.txt` before any
code existed.

1. **Calibrators on all days (code fix).** `train_m13_calibrators` calls its session function with
   `all_days=False`, so the first version silently trained the rest calibrators and EB rules on Day 1 only. A wrapper
   now forces sessions of every day, as stated above.
2. **Fold seed (code fix).** Outer and inner folds use seed 301126, as stated above. The first version used the
   protocol default, 301121.
3. **Nested cross-fitting.** This replaces "T2 target sessions of the other outer folds" and "the other folds'
   target sessions".
   - **Inner records:** for each outer fold, the training IDs are split into 3 inner folds by recorded ID (namespace
     `e8-inner`). Each inner fold is scored by an M18 population trained on the other two.
   - **What they feed:** β, a and b come from these inner records only (T2 only; T3 still uses them). So do the H4
     scale prior and conformal multipliers (same transition).
   - **Effect:** no quantity applied to a held person depends on that person's data. This is the same nesting as
     `fit_day_fold` in E6–E7.
4. **Coordinates without a rest model.** Where the rest prior does not vary across sessions (no accepted rest model,
   so the rest-and-profile design is rank-deficient), a = 1 and b = β. The number of such coordinates is reported per
   fold. Without this, COMB would silently equal REST there.
5. **Exclusions made explicit.**
   - A target session is excluded, and counted, when its source session (the most recent earlier day) has no usable
     profile coordinate.
   - "Earlier evaluable day" means exactly this.
6. **Bootstrap seeds.** Seed 301126 for H1. Seeds 301127 to 301132 for, in order: the H1 donor control, H2, the H2
   donor control, H4, H3 r5 and H3 r0.
7. **Ratio intervals.** The H3 interval is reported only if at least 50% of bootstrap draws have a positive
   denominator; otherwise it is `null`.
8. **Small cells.** Per-cohort cells with fewer than 5 IDs report only their size.
9. **Stimulus overlap.** The share of target query videos that were also shown in the source session is reported.
10. **Known limitations, now stated.**
    - The EB rules (λ) were selected around the rest prior and are reused around the combined prior.
    - The scale prior τ includes the calibration sessions' own errors.
11. **Execution.** The four outer folds run as four parallel stages within the same wall-time plan. Only numeric
    per-session summaries leave a stage, to the runner's temporary directory, and only aggregates are written to the
    outputs.

## Amendment A2 (2026-11-28, before any E8 outcome exists)

**Why:** a second independent pre-dispatch review found the problems below. No E8 outcome exists, and A1 and the
original text are unchanged.

1. **Aggregation bug fix.** A session missing a whole modality produced a JSON `null` that would have crashed the
   aggregation. Nulls are now treated as missing (NaN) before averaging.
2. **Infinite multipliers.** A coordinate whose conformal multiplier or half-width is not finite (no finite
   calibration errors) is excluded from coverage and interval score, rather than counted as covered. The count of
   non-finite multipliers is reported.
3. **Wrong-person control.** The number of donor profiles with no usable coordinate (a degenerate donor) is
   reported per transition.
4. **Query-key hash.** Each stage passes only a digest of a session's hashed query keys. The transition's query-key
   hash is the sha256 of the sorted session digests.
5. **Scorer checks.** The scorer also refuses:
   - a contrast whose mean lies outside its interval;
   - a missing mean on a computed transition with at least 8 IDs;
   - an H1 relative gain inconsistent with MAE(REST_0).

   It also validates the H3 counts.
6. **Naming.** `MIN_IDS = 8` in the code is the `MIN_HELD_IDS` of the text.
