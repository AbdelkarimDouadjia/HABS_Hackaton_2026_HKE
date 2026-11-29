# E18 pre-registration: is individual physiological *reactivity* reproducible, beyond stable person levels?

**Status:** written and hashed before any E18 code exists. Amendments are dated and hashed before outcomes.

## Question and why this estimand

E15 showed that person-level physiological **levels** persist across days, but a level mixes stable anatomy,
baseline physiology and measurement gain with any response. The APEX design audit
(`RESEARCH_EVIDENCE/physiotrust/apex/DESIGN_AUDIT.md`, aggregates only) found:

- **No exact video repeats:** only 2 person × video cells repeat across days.
- **Unique playlists:** every session has a different video set.
- **Themes not replicated:** only 9 person × theme cells are replicated across days.
- **Person-informed labels:** the expected emotion label depends on the person.

A person × exact-stimulus interaction is therefore **not identifiable** in this design. What is identifiable is a
person's **reactivity**: the within-session slope of their physiology on an external stimulus property. Day 1 and
Day 2 use different videos (a random stimulus factor), and the within-session slope cancels additive person and
session offsets.

E18 asks whether individual reactivity is reproducible across days, how it compares with level persistence on the
same sessions, whether the conclusion survives the processing pathway, and which conclusions survive the E13
measurement model.

## Data, roles and exposure

- **Population:** the eligible non-C1 recordings, from the guarded, eye-free prospective inventory. C1 candidates
  and masked codes are excluded as before.
- **Pathways:** both are extracted, PREPROCESSED (P, primary) and organizer-labelled CURATED (C), as in E17.
- **Trials:** first exposures; the `testsubject` theme is excluded.
- **Exposure:** the seventeenth look at the non-C1 cohorts. This is an explanatory analysis; no predictor or hand-in
  change follows.

## Stimulus property (external, cross-fitted)

- **Definition:** for each video, its arousal property A_v is the mean `rating_arousal` given by **other
  participants**. It is computed out-of-fold by participant (5 folds, `sm.folds`, namespace `e18-stimulus`, frozen
  config seed) on first-exposure trials with valid ratings.
- **Standardization:** A is z-scored across videos within each fold.
- **What is never used:** a trial's own rating, and the person-informed expected label.
- **Secondary property:** valence, defined the same way.

## Per-session quantities, per target t and pathway

- **Normalization:** r = y / scale_t, using `sm.scale_for` on that pathway's frame.
- **Requirement:** a session needs ≥ 12 trials with finite r and A, and var(A) > 0.
- **Reactivity b:** the OLS slope of r on A within the session, in normalized units per SD of arousal. Its OLS
  standard error is also kept.
- **Level m:** the session mean of r over the **same** trials.
- **Split-half:** odd vs even trials by presentation order give b_odd and b_even.

## Estimands

1. **ρ_react:** the cross-day reactivity correlation. Pearson correlation across people of b(Day 1) and b(Day 2),
   each centered within cohort × day.
2. **ρ_level:** the cross-day level correlation, on the identical sessions and trials.
3. **ρ_react,true:** measurement-error-corrected reactivity correlation (method of moments, as in hierarchical
   reliability work):
   - **Formula:** cov(b₁, b₂) / √((var b₁ − mean SE₁²)(var b₂ − mean SE₂²)).
   - **Reporting rule:** reported only when both corrected variances are positive.
4. **Within-session reactivity reliability:** corr(b_odd, b_even) on the same sessions, without Spearman-Brown.
   Halves are odd/even trials, which are not strictly parallel, so the raw half correlation is reported.
5. **Population reactivity:** the mean b in **original feature units** per SD of arousal (b × scale_t).
6. **Cross-pathway agreement:** corr(b_P, b_C) over sessions, and ρ_react computed in C.

**Uncertainty:**

- **Intervals:** one joint participant-cluster bootstrap shared across targets and pathways (2,000 resamples,
  seed 18).
- **Wrong-donor null:** Day-2 values permuted across people within cohort (2,000 permutations, seed 18).
- **Stimulus-shuffle null (descriptive):** A permuted across trials within each session, with ρ_react recomputed
  (200 shuffles).

## Hypotheses

- **H1, primary: individual reactivity is reproducible across days (P).**
  - **Pass per target:** ρ_react permutation p < 0.005 (Bonferroni over 10 targets) and a bootstrap 95% lower bound
    > 0.
  - **Labels:**
    - `reactivity_reproducible:<targets>` if any target passes;
    - `no_reproducible_reactivity_detected` if none passes;
    - `insufficient` if fewer than 40 people have valid slopes on both days for every target.
- **H2: levels persist more than reactivity.**
  - **Statistic:** Δ = mean over targets of (ρ_level − ρ_react), with a joint-bootstrap 95% interval.
  - **Labels:** `levels_more_persistent` if the lower bound is > 0, `reactivity_more_persistent` if the upper bound
    is < 0, `no_difference` otherwise.
- **H3: identifiability classification (deterministic, not a test).** Each H1-passing target is labelled by its
  E13 gain class:
  - `identified_reactivity` for invariant or log-additive targets, where gain cannot create slope differences;
  - `reactivity_or_gain_not_separable` for gain-sensitive targets, where a person-persistent gain scales slopes.
- **H4: the conclusion survives the processing pathway.**
  - **Labels:** `conclusion_pathway_robust` if the H1 pass/fail status is the same in P and C for every target;
    otherwise `conclusion_pathway_dependent:<targets>`.
  - **Also reported:** corr(b_P, b_C) per target.

## Controls and limits (stated in advance)

- **Wrong-donor and shuffle nulls:** a wrong-donor null and a stimulus-shuffle null.
- **Day-1 to Day-2 only:** Day 2 vs Day 3 (cohort 3) is descriptive.
- **Linear only:** A is a population property, so reactivity is linear in it. Nonlinear and category-specific
  responses are not tested.
- **What the slope removes:** additive offsets, but not multiplicative gain (H3).
- **The external property:** it comes from other participants' ratings on exposed data. It is a stimulus
  descriptor, not ground truth.
- **Outputs:** aggregates only; no per-person or per-session values leave the job.
- **Scorer:** `python -B -m physiotrust.score_e18` pins this file's LF sha256 and re-derives every label.

## Amendment A1 (2026-11-29, before any E18 execution; from a synthetic ground-truth check)

**The synthetic check** (`RESEARCH_EVIDENCE/physiotrust/apex/SYNTHETIC_IDENTIFIABILITY.md`) found the
measurement-error-corrected ρ_react,true unstable when true slope variance is near zero (null scenario: −0.82).

- **Change:** ρ_react,true is reported only if each day's estimated true variance exceeds 10% of that day's
  observed slope variance. It stays descriptive and enters no label.
- **Recorded for the reading of H3:** a person-persistent multiplicative gain with **no** true reactivity
  differences gave ρ_react = 0.907, which passes H1. This is why gain-sensitive targets are labelled
  `reactivity_or_gain_not_separable`.

## Amendment A2 (2026-11-29, before any E18 execution; from an independent review)

### 1. Labels (no claim beyond what is identified)

- **H1 labels:** `slope_reproducible:<targets>` and `no_reproducible_slope_detected`. H1 is a statement about
  reproducible within-session slopes only; the synthetic check shows gain alone passes it.
- **H3 label:** `identified_reactivity` becomes `reactivity_not_explained_by_channel_gain`. E13 established
  invariance only to a pure per-channel gain, not to placement, SNR floors or level-dependent physiological
  scaling.
- **H2 reading:** it compares the **observed reliability of the estimates**. Levels carry large true between-person
  variance (the reliability paradox), so `levels_more_persistent` is expected and non-confirmatory; E15 already
  showed level persistence.

### 2. Gates

- **H1 per target:** H1 is evaluated per target on the targets with ≥ 40 paired people; the others are listed as
  not evaluable. It is `insufficient` only if no target is evaluable.
- **Recomputed pass status:** the pass status is recomputed from the stored p-value and interval.

### 3. Descriptive additions (enter no label)

- **Standardized slope:** cross-day ρ of the standardized slope b / σ_resid. A person-persistent multiplicative gain
  scales slope and residual SD equally, so this is gain-free under the stated extra assumption that trial-noise
  variance is not itself person-persistent. With that assumption the gain-only world is separable; without it, it is
  not.
- **Slope against level:** corr(slope, level) per day, and the cross-day ρ of the slope residualized on the level
  within day (law-of-initial-values check).
- **Halves:** the within-session half-slope correlation on the matched Day-1/Day-2 sessions, centered within
  cohort × day, and the length-matched cross-day half-slope correlation. This replaces the pooled within-session
  figure.
- **Shared themes:**
  - **Correction:** in the design, 71.5% of trials have a theme that the same person also sees, with a different
    video, on the other day (3,004 person × theme cells). The design audit's "person × theme: no in practice" is
    corrected accordingly.
  - **Sensitivity check:** ρ_react after dropping those trials, with ≥ 8 trials per session for this variant.
- **Stimulus diagnostics:** the median within-session corr(A, order) and lag-1 autocorrelation of A.
- **Population reactivity:** a person-weighted point estimate, matching its interval. The interval is conditional on
  the video sample; videos are not resampled.
- **Cross-pathway difference:** Δρ_react (C − P) with aligned bootstrap picks.
- **Extraction completeness:** recorded in the receipt.
- **Random streams:** separate seed streams for the bootstrap picks and the permutations.

### 4. Removed and clarified

- **Removed:** the valence secondary property and the Day 2 vs Day 3 descriptive; neither was implemented.
- **The correction:** the measurement-error correction is a method-of-moments approximation, not the hierarchical
  model of Chen et al. (2021).
- **Prior art:**
  - Chen et al. 2021 (hierarchical test-retest reliability).
  - Hedge, Powell and Sumner 2018 (the reliability paradox).
  - Judd, Westfall and Kenny 2012 (stimuli as a random factor).
  - Rouder and Haaf 2019.
  - Cardiovascular reactivity test-retest work.
  - Lykken and Venables 1971 (EDA range correction for person gain).
- **What is new:** only the cross-fitted stimulus-norm slope under non-repeating playlists, and the E13-based
  acquisition reading.
- **Minimum detectable effect:** at α = 0.005 one-sided with 80% power, n ≈ 92 detects ρ ≳ 0.35 and n ≈ 59 detects
  ρ ≳ 0.43. "Not detected" is weak evidence.
- **Timing of the "pre-code" hash:** it was logged minutes before A1. The code manifest SHA is logged before
  dispatch.

## Amendment A3 (2026-11-29, before any E18 execution; second review pass)

1. **Shared-theme sensitivity, with intervals:** the version without shared themes is reported with a paired
   bootstrap interval (same picks), together with the interval of Δ = full − reduced.
   - **Theme sets:** they come from all eligible trials on Days 1 and 2, independent of target validity.
   - **Reading rule:** a slope conclusion is "not explained by shared themes" if the reduced interval excludes 0 and
     the Δ interval includes 0.
2. **H4 scope:** H4 compares only targets evaluable (≥ 40 paired people) in **both** pathways.
3. **Descriptive half gap:** an interval for the within-session vs cross-day half-slope gap.
4. **Scorer output:** the scorer reports the targets that were not evaluable and the incomplete recordings.
