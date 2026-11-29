# E15 pre-registration: what remains of individual physiological response after stimulus, session and acquisition

**Status:** written and hashed before any E15 code exists. Amendments are dated and hashed before outcomes.

## Question (Campaign B of SINGULARITY)

Élodie's original question, as Domenico refined it, asks whether people who watch the same video under comparable
conditions, and report comparable experience, show distinct and reproducible physiological profiles. E13 and E14
showed that most targets depend on acquisition gain. A persistent session-level gain is exactly the kind of variation
that looks like individuality within a session but need not survive to another day.

E15 asks which components of each target are reproducible:

- **Within a session:** after removing the stimulus.
- **Across days:** after also removing cohort and day offsets.
- **Beyond subjective experience:** after also removing the trial's own arousal and valence (retrospective only).

It also asks whether that reproducibility differs between gain-invariant and gain-exposed targets, and whether any
person-level structure is discrete or continuous.

## Data role and exposure

- **Population:** every eligible non-C1 recording on the organizer mount, through the guarded eye-free prospective
  inventory. C1 candidates and masked codes are excluded by `cohort_filter`.
- **Trials:** first exposures only (`exposure == 1`), with the ten targets and the frame's `rating_arousal` and
  `rating_valence`. Ratings are used only when valid (1–9); missing or masked ratings are never inspected or imputed.
- **Exposure:** the fourteenth look at the non-C1 cohorts. There is no predictor, threshold or hyperparameter
  selection for the hand-in route. This is explanatory, not prospective prediction. The query's own rating never
  enters any prospective predictor; it is used only in the explicitly retrospective variant R+.

## Residuals (cross-fitted)

Participants are split into five folds (`sm.folds`, seed from the frozen config). For each fold, statistics come from
the other four folds only.

- **R (stimulus residual):** r = (y − μ̂_video) / scale_t.
  - μ̂_video is the training mean for the trial's video, shrunk toward its theme mean with weight n / (n + 5). It
    falls back to the theme mean, then to the global mean.
  - scale_t is `sm.scale_for` on the full frame (a fixed normalizer, not fitted to outcomes).
- **R+ (retrospective, conditional on own experience):** the residual of r after a linear regression on the trial's
  own arousal and valence, fitted on training folds. It covers trials with valid ratings only.

## Estimands (per target, per variant R and R+)

1. **ρ_ws, within-session persistence.**
   - Sessions need ≥ 8 finite trials for the target.
   - Each session is split in time into an early half and a late half by order.
   - ρ_ws is the Pearson correlation of the two half means across sessions, corrected by Spearman-Brown
     (2ρ / (1 + ρ)).
   - Before correlating, half means are centered within cohort × day.
   - An odd/even split is also reported; it is inflated by adjacency and is not gated.
2. **ρ_cd, cross-day persistence.**
   - People need a Day-1 and a Day-2 session, each with ≥ 8 finite trials.
   - ρ_cd is the Pearson correlation across people of their Day-1 and Day-2 session means, each centered within
     cohort × day. The centering removes cohort- and day-level offsets, including any acquisition offset a cohort
     shares.
   - Day 2 vs Day 3 is reported descriptively only.
3. **Session-specific share:** S = 1 − ρ_cd / ρ_ws. It is reported when ρ_ws > 0.1.
4. **Persistent individual SD in target units:** sqrt(max(0, cov(Day-1 mean, Day-2 mean))) × scale_t, for
   interpretability (bpm, µS and so on, as in the feature units).

**Uncertainty:**

- **Intervals:** participant-cluster bootstrap, 2,000 resamples, seed 15, resampling people with all their sessions.
- **Wrong-donor null:** Day-2 means are permuted across people within cohort, 2,000 permutations, seed 15.

## Hypotheses

- **H1, primary.** Cross-day person persistence exists beyond the wrong-donor null.
  - **Pass per target:** under R, the permutation p < 0.005 (Bonferroni over 10 targets) and the bootstrap 95%
    lower bound of ρ_cd > 0.
  - **Labels:**
    - `persistent_individuality:<list of passing targets>` if at least one target passes;
    - `no_persistent_individuality_detected` if none passes;
    - `insufficient` if fewer than 40 people have both days.
  - Passing targets are reported by E13 gain class.
- **H2, acquisition dependence.** The session-specific share is larger for gain-exposed targets than for gain-
  invariant ones (E13 classes: invariant = `heart_rate_change`, `rr_mad`, `resp_late_amp_ratio`; exposed = the
  other seven).
  - **Statistic:** Δ = mean S (exposed) − mean S (invariant), over targets with ρ_ws > 0.1 in both groups, under R.
  - **Labels:**
    - `exposed_targets_more_session_specific` if the bootstrap 95% interval of Δ lies above 0;
    - `invariant_targets_more_session_specific` if it lies below 0;
    - `no_difference_detected` otherwise;
    - `insufficient` if either group has no target with ρ_ws > 0.1.
  - **Reading:** a positive Δ is consistent with acquisition inflating within-session individuality, but it does not
    identify it. Day-to-day biological state also differs by modality.
- **H3, retrospective.** Does persistence survive conditioning on one's own experience?
  - **Statistic:** for each H1-passing target, ρ_cd under R+ and the retained fraction ρ_cd(R+) / ρ_cd(R).
  - **Labels:**
    - `persists_beyond_reported_experience:<targets>` for targets whose R+ bootstrap lower bound > 0;
    - `not_beyond_reported_experience` if none;
    - `not_evaluated` if H1 found no target.
- **H4, structure (evaluated only if H1 passes for ≥ 3 targets).** Continuous versus discrete.
  - **Profile:** each person's profile is their mean of the Day-1 and Day-2 centered means over the H1-passing
    targets, standardized.
  - **Model comparison:** Gaussian mixtures with K = 1..4 (full covariance, 10 initializations, seed 15); the best K
    is chosen by BIC.
  - **Null:** 200 data sets of the same size drawn from the single Gaussian fitted to the profiles, which preserves
    the covariance. On each, the BIC gain of the best K > 1 over K = 1 is recorded.
  - **Discrete claim:** requires (a) the observed BIC gain > the 95th null percentile and (b) stable assignments: the
    adjusted Rand index ≥ 0.5 between best-K clusterings fitted to Day-1-only and Day-2-only profiles.
  - **Labels:** `discrete_structure` if both hold; `continuous_individuality` otherwise; `not_evaluated` if fewer
    than 3 targets pass H1.
  - **Prior art:** M3C (John et al. 2020), a reference-null consensus-clustering method; E15 uses a simpler
    parametric null.

## Controls reported (not gated)

- **Odd/even split:** ρ_ws from an odd/even split (adjacency inflation).
- **Without centering:** ρ_cd without cohort × day centering, to show how much cohort-level offsets would inflate it.
- **Raw targets:** ρ_cd on raw targets without stimulus residualization.
- **Shared videos:** the share of Day-1 videos also shown on Day 2.
- **Ratings:** the share of trials with valid ratings, and R+ coverage.
- **Dispersion:** per-target between-person SD of session means relative to the within-session trial SD.

## Stopping and outputs

- **Single dispatch:** one, with aggregates only. There are no per-person, per-session or per-trial values in the
  outputs: correlations, intervals, counts and quantiles only. Clusters are reported as sizes and indices, never
  memberships.
- **Completion:** H1 and H2 define completion; H3 and H4 may be `not_evaluated`.
- **Scorer:** `python -B -m physiotrust.score_e15` pins this file's LF sha256 and re-derives every label.

## Amendment A1 (2026-11-29, before any E15 execution; from an independent design and code review)

1. **One joint bootstrap:** a single participant-cluster resample matrix (seed 15) is shared by every target and
   variant, so H2's Δ uses the same people in every resample.
   - **S per resample:** S_b is set to missing when ρ_ws,b ≤ 0.1.
   - **New `unstable` label:** if any target in either group has ρ_ws,b ≤ 0.1 in more than 5% of resamples, H2 is
     `unstable`.
   - **Per-target S:** reported with its interval, together with the group sizes.
   - **Permutation seeds:** 15 + 100 × target index + length of the variant name.
2. **H1 label wording:** `person_stable_signal:<targets>` and `no_person_stable_signal_detected`. Cross-day
   persistence after cohort × day centering includes stable person-level **measurement** properties (anatomy, skin,
   per-person setup), not only response. It is within-cohort individuality.
3. **H2 reading:** "consistent with the E13 classification, not independent". The gain classes came from the same
   cohorts.
4. **H4 label wording:** `no_discrete_structure_detected` replaces `continuous_individuality`, since absence of
   evidence is not a finding. Two further changes:
   - **Power check:** detection power is reported for two equal clusters 2 SD apart at the observed n and d
     (50 simulations, same rule).
   - **Day-split ARI:** it uses the same common people, standardized together. Cluster sizes below 5 are coarsened.
5. **H4 gate:** H4 is evaluated only on targets that pass H1 under H1's own minimum-people gate.
6. **Descriptive additions (not gated):**
   - Day 2 vs Day 3 ρ_cd.
   - ρ_ws matched to the Day-1/Day-2 sessions of paired people.
   - The H3 retained fraction ρ_cd(R+) / ρ_cd(R).
   - R+ trial coverage, and R restricted to R+ trials.
   - Dispersion recomputed: between-session SD of cohort × day-centered means over the mean within-session SD
     (≥ 8 trials).
7. **Fail closed** if a recorded ID appears in more than one cohort, or a (participant, day, order) repeats.
8. **H3:** uses uncorrected 95% intervals over the H1-passing targets. R+ is a linear, pooled, retrospective
   adjustment.

## Amendment A2 (2026-11-29, before any E15 execution; second review pass)

1. **H2 bias guard:** H2 is also `unstable` if fewer than 95% of the joint resamples give a finite Δ. This prevents
   the interval from resting on a subset of resamples selected for high ρ_ws.
2. **Fail-closed reasons:** a fail-closed stop (ID alias or duplicate order) is written to the receipt with its
   reason and counts only, as `refused:<reason>`.
3. **Matched retained fraction (descriptive):** ρ_cd(R+) / ρ_cd(R on R+ trials).
