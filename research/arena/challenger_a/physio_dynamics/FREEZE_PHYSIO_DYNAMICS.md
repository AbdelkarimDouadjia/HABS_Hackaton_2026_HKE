# PHYSIO-DYNAMICS freeze (2026-12-06, written before any outcome is computed)

**Question.** Does physiology measured in the 6 s immediately before a clip's onset improve the forecast of that clip's
EEG, ECG, EDA and respiration summaries beyond exact operational M18?

**Novelty check.** Earlier "pre-stimulus" studies in this repository forecast **ratings** from organizer
**questionnaire context**:
- `cohort4_prestimulus_study.py` and `cohort2_prestimulus_study.py`: default/expected emotion, source and theme;
- `prestimulus_confirmation.py`.

The extractor's `baseline_delta_*` stores clip − pre-onset EEG relative power, but no M18-era study has used pre-onset
**physiology** as a predictor of the upcoming clip's physiology. That is new here.

## 1. Data, population and information boundary

**Data**
- Local day-1 recordings only. Day-2 raw recordings are not local.
- Pinned non-C1 policy: `cohort_filter.mounted_exclusions`. C1, masked and ambiguous codes are excluded.
- Cohort 1 is refused. Eligible: 100 recordings (cohort 2: 68, cohort 4: 32).
- Clip features: unchanged mounted pipeline (`physiotrust.cloud.measure`, `cloud.config()`).
- Pre-onset features: `extract_day1.py`, through the same guarded, eye-free reader.

**Day relabel (disclosed)**
- M18 fits its rules on day-2 sessions, so the day-1 sessions are relabelled `day = 2` before the engine sees them.
- Each participant has exactly one local session, so no keys collide.
- This is a day shift: the population is first-exposure sessions. Results describe M18 *applied to* day-1 sessions.

**Exposure.** Cohort-2 and cohort-4 day-1 data were used in earlier studies. This is **exploratory development**
evidence from participant-disjoint nested CV, not an independent confirmation. The closed confirmation IDs of
`prestimulus_confirmation.py` may be among them, and nothing here is described as an independent test.

**Pre-onset window**
- Frozen from `TIMING_AUDIT.json`, which used annotation and metadata timing only and read no samples.
  - 98.2% of 4,941 trials have ≥ 6 s free of annotations and events before onset; the median is 15.9 s.
- The window is [onset − 6 s, onset). EDA reads 2 s earlier, as the clip extractor does.
- A window is refused if:
  - it starts before the recording;
  - the previous labelled video ends after the window start;
  - any BDF annotation or metadata event (start or end) falls inside it.
- Rating screens are not annotated. The window may therefore contain the end of the previous clip's rating activity.
  This is past information, so there is no leakage, but it is a known confound. Control N2 below addresses it.

**Fixed-support versus sequential**
- *Fixed-support* arms forecast every query from support clips 1..k plus known schedule information (clip order).
- *Sequential* arms also use the 6 s window that ends at **that query's own onset**. This exists only if the forecast
  is issued just before each clip. They never use any query target, any query-window quality, or anything after onset.

**Measurement cost.** 6 s (EDA 8 s) of the four sensors during the existing inter-trial interval: no extra session
time where the interval is ≥ 8 s (97.4% of trials). Compute is under 1 s per clip on CPU.

**Extraction facts (from `EXTRACT_RECEIPT.json`, read before any outcome)**
- 100 recordings, 4,941 aligned trials, 0 eye-access violations, cache SHA-256 `483eafda…`.
- The 68 cohort-2 day-1 sessions have no paired rest recording. M18's rest prior therefore falls back to the population
  for them (exact engine behaviour, unchanged). Only the 32 cohort-4 sessions have a rest prior.
- Guard refusals: 133 of 4,941 pre-onset windows (EDA: 174).

## 2. Splits, endpoint and query parity

- **Outer split:** 4 participant-disjoint folds, `sm.folds(frame, 4, "session-outer", seed)`.
- **Inner split:** within each outer training set, 3 participant-disjoint folds, `sm.folds(train, 3, "dyn-inner", seed)`.
- **Cross-fitted training records:** inner fold i is residualised by `E.Population(train[inner != i])`.
- **Held fold:** residualised by `E.Population(train)`. Held participants are never in any fit.
- **Sessions and queries:** `sm.sessions` (support = order ≤ 10 and exposure 1; queries = order > 10, first exposure,
  video unseen in the support, after the support).
  - Primary budget k = 5.
  - Every arm is scored on the identical query rows; the SHA-256 of the sorted query keys is recorded.
- **Endpoint:** equal-modality normalised MAE per (outer fold × participant) entry.
- **Uncertainty:** participant-cluster bootstrap, 2,000 draws, seed 20261206.

## 3. Arms (at most two primary candidates)

| Arm | Kind | Definition |
|---|---|---|
| M18@5 | fixed | exact `apply_eb` (parity asserted against the engine's own call) |
| A1 chronology | fixed | M18@5 + ridge on [order/54, (order/54)²] |
| **A2 pre-onset (primary candidate)** | sequential | A1 features + session-centred pre-onset deltas (query window − mean of the session's support windows with order ≤ 5). 12 features: the pre-onset versions of the 10 target coordinates, plus `heart_rate` and `eda_level` |
| A3 nonlinear (second candidate, gated) | sequential | same features, `HistGradientBoostingRegressor(loss="absolute_error", max_depth=3, max_iter=200, learning_rate=0.05, l2_regularization=1.0)` per coordinate. Run for an outer fold only if that fold's inner-CV gain of A2 over M18@5 is ≥ 2.0%; otherwise A3 = A2 for that fold |
| N1 shuffled | control | A2 with pre-onset rows permuted among the queries of each session (fit and test) |
| N2 misaligned | control | A2 with the pre-onset window of the previous clip in the session (lag 1), fit and test |

**Residual model**
- Target: the M18@5 residual (query residual − M18 offset), winsorised at the training 1st/99th percentiles for fitting.
- Features: standardised on training rows, clipped to ±5 SD, missing values set to 0 ("no deviation").
- One ridge per coordinate.
- Ridge α is selected from {1, 10, 100, 1000, 10000} by inner leave-one-inner-fold-out equal-modality MAE on
  training records only. This is done separately for A1, A2, N1 and N2.

## 4. Decision rules (primary: A2 against M18@5 on held outer folds)

**Labels**
- **dev_gain_meaningful:** relative gain ≥ 1.0% and the 95% lower bound of the mean difference > 0.
- **dev_gain_excluded:** upper bound of the relative gain < 1.0%.
- **inconclusive:** otherwise.

**Attribution** (reported whatever the label)
- If N1's gain ≥ A2's gain − 0.5%, the gain is not trial-specific: "shuffle_explains".
- If N2's gain ≥ A2's gain − 0.5%, the gain is slow drift, not the current pre-onset state: "drift_explains".
- A2 against A1 isolates the pre-onset contribution beyond chronology.

**Aspiration.** 5–10%. If it is not reached, it is reported as not reached; nothing is re-tuned.

**Promotion.** Even a meaningful development gain does not change the eligible submission. At most, it becomes a
labelled "sequential mode" in the product interface with this evidence class. No re-run with changed rules: one run.

## 5. Bounded auxiliaries (same run, secondary, no decision power)

- **(A) One-slot fallback:** POP against M18@1 and M18@3 on held folds. The fallback rule is fixed: no
  personalisation at k = 1.
- **(B) Per-coordinate headroom:** per-coordinate MAE of M18@5, ORACLE_CONST (per-session query median, not deployable)
  and A2.
- **(C) Covariance at larger n:** `joint_eb.estimate` (unchanged OMEGA code) on all cross-fitted training records of
  each outer fold. Reports λ_b and λ_w, and J1@5 and J0@5 against M18@5 on held folds. This tests whether sample size
  explains the earlier collapse to diagonal.

## 6. Outputs

`DYNAMICS_RESULTS.json`: aggregates, hashes and counts only. The participant-level feature cache stays outside Git.
