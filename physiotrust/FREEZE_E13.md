# E13 pre-registration: what is identifiable under sensor gain, and assurance calibrated to the information supplied

Written 2026-11-29, before any E13 code was written or run on HABS data. It applies to the HABS organizer mount only
(`physiotrust/campaign_e13.py`). Synthetic fixtures test the code and carry no scientific weight.

**Data role:**

- **Exposed development:** this is the twelfth look at the non-C1 cohorts. No independent confirmation is available.
- **Exclusions:** C1, ambiguous and organizer-masked recorded codes are excluded exactly as in E3–E10; eye streams are
  never read.
- **Synthetic perturbations:** all are labelled as such. None is a recorded equipment event.

## Why

**E10 found two failures of the current reliability layer:**

1. **Dropped modality:** removing a modality's calibration clips left that modality's own 90% intervals
   under-covering (EEG 0.837, respiration 0.805), hidden by pooled coverage.
2. **Gain mismatch:** a respiration-belt gain mismatch between calibration and use dropped respiration coverage to
   0.655, and the personal reliability score did not react.

**The structural question:** which targets can a calibration history identify at all when the sensor gain is
unknown?

**The argument for target y = respiration log amplitude:**

- **Two worlds.** In one, a person has respiration amplitude A and the belt gain is 2 during calibration. In the
  other, the person has amplitude 2A and the gain is 1.
- **Same inputs.** Both produce identical calibration clips and rest values.
- **Different targets.** Their later queries, recorded at gain 1, have targets that differ by about log 2.
- **Consequence.** Any predictor that sees only pre-query inputs has, in one of the two worlds, absolute error of at
  least half that difference. This is the triangle inequality, so it is not a new theorem. The contribution is
  identifying which HABS targets carry such an ambiguity, measuring its consequence, and responding to it.

## Part A: gain transformation of every target on real recordings (H3)

**Recordings:** the first 20 recordings in the hash-sorted extraction plan.

**Procedure:**

- **Patch:** inside a dedicated stage process, the guarded reader multiplies every channel of one stream by g. The
  streams are `eeg`, `ecg`, `gsr` (EDA) and `resp`.
- **Gains:** g ∈ {0.5, 0.71, 1.41, 2}.
- **Extraction:** each scaled recording is re-extracted with the unchanged production extractor (`cloud.measure`),
  trial and rest features alike, and compared with the same recordings extracted at g = 1 in the same process.

**Per target j and each scaled stream:**

- **Δ_j:** the change in the feature on trial rows that are finite in both extractions, in normalized units (the
  population scale of the main frame).
- **Availability change:** the share of rows where finiteness changes.
- **Log-additive residual (`resp_log_amplitude` only):** |Δ_j − log g| in normalized units.

**Classification**, using each target's own modality stream, all four gains, p95 = 95th percentile:

- `invariant`: p95 |Δ| ≤ 0.05 at every gain, and an availability change ≤ 1%.
- `log_additive`: not invariant, p95 |Δ − log g| ≤ 0.05 at every gain, and an availability change ≤ 1%.
- `gain_sensitive`: otherwise.
- **Cross-modality changes:** a target changing under another modality's gain is reported as `cross_talk`, a defect.

**Derivation from the extraction code (the prediction H3 tests):**

| Target | Expected class | Reason |
|---|---|---|
| EEG relative band powers (3), `clean_2_2_change` | invariant | Ratios and differences of log power. Absolute artifact gates (std 0.5–80 µV, peak-to-peak ≤ 150 µV) could break this |
| `heart_rate_change`, `rr_mad` | invariant | R-peak timing, with thresholds relative to the signal's own spread |
| `resp_late_amp_ratio` | invariant | A ratio |
| `resp_log_amplitude` | log_additive | `log1p(g·A)` ≈ `log A + log g` when A ≫ 1 |
| `eda_rise`, `eda_late_change` | gain_sensitive | Voltage passes a nonlinear conductance calibration and range gates |

**H3 labels:**

- `derivation_confirmed`: all 10 targets classify as derived.
- `derivation_refuted:<list>`: otherwise. The list names every mismatch, which is reported as a finding.

## Part B: modality-aware assurance (H1, H2)

**Design:** the same as E10, the strongest current configuration.

- **Model:** eye-free M18, trained on all days.
- **Folds:** 4 outer folds by recorded ID (`session-outer`, protocol seed).
- **Calibration:** natural only, from 3 calibration folds inside the training IDs (`reliability-cal`).
- **Targets:** Day-2 sessions at nominal budget 5.
- **Point prediction:** identical in every interval arm, so point MAE does not change between arms.

**Scenarios** (synthetic; they change only early-block targets, order ≤ 10, and the session's rest features; queries
are never changed):

- **NATURAL.**
- **DROP_EEG, DROP_ECG, DROP_EDA, DROP_RESP:** as in E10, with both respiration rest columns.
- **GAIN_0.5, GAIN_0.71, GAIN_1.41, GAIN_2:** respiration gain g during calibration only. The exact transform
  v' = log1p(g · expm1(v)) is applied to early-block `resp_log_amplitude` and to both rest respiration-amplitude
  columns. `resp_late_amp_ratio` is unchanged, since a ratio is invariant.

**Interval arms**, for each coordinate j at level 80% and 90%:

| Arm | Half-width |
|---|---|
| BASE | the current personal interval: budget-5 multiplier × personal scale |
| GLOBAL | budget-5 one-size multiplier |
| RAW | budget-5 raw-scale multiplier × raw support scale |
| MAF | modality-aware fallback, defined below |
| MAF_ENV | MAF, plus log 2 / scale_j added to the `resp_log_amplitude` half-width in every session. This is the declared gain range [0.5, 2] |

**MAF, the modality-aware fallback.** It is calibrated for the information actually supplied. If coordinate j's
modality has at least one usable support observation at budget 5, use BASE. Otherwise:

- **Rest available:** if j has an accepted rest specification and its rest value is finite, or j has no rest
  specification, use the budget-0 personal interval (budget-0 multiplier × budget-0 scale).
- **Rest missing:** if j has a rest specification and its rest value is missing, use a population interval: the
  participant-cluster split-conformal quantile of |residual| (no personal shift) over the calibration sessions, with
  scale 1.

**Metrics** (per scenario and arm):

- **Coverage and interval score:** pooled over modalities (equal-modality, per query, per ID), for each modality,
  and for `resp_log_amplitude` alone.
- **Width.**
- **Fallback share:** the share of coordinate-sessions served by each MAF level.
- **Worst cohort:** coverage by cohort under NATURAL.
- **Natural cost:** the paired per-ID natural 90% interval score difference, MAF − BASE and MAF_ENV − BASE, with
  the 4,000-draw ID bootstrap (seed 301126).

## Frozen decisions

**H1, primary: modality-aware fallback.**

- **Label `modality_aware_intervals_restore_coverage`:** all three of the following hold.
  1. In each of the four DROP scenarios, the dropped modality's own 90% coverage under MAF is ≥ 0.85.
  2. Under NATURAL, pooled 90% coverage under MAF is ≥ 0.85.
  3. Under NATURAL, the mean pooled 90% interval score under MAF is ≤ 1.01 × BASE.
- **Label `fallback_insufficient`:** condition 1 fails.
- **Label `natural_cost_too_high`:** condition 1 holds but condition 2 or 3 fails.

**H2, secondary: gain envelope.**

- **Label `envelope_holds_within_declared_range`:** under MAF_ENV, `resp_log_amplitude` 90% coverage is ≥ 0.85 at
  every gain in the grid.
- **Label `envelope_fails`:** otherwise.
- **Always reported:** BASE coverage at each gain, and the NATURAL width and interval-score cost of MAF_ENV against
  MAF for `resp_log_amplitude`.
- **Cost:** an envelope that holds only by widening is a cost, and the result states it.

**H3, secondary:** the Part A labels above.

**Multiplicity:** H1 is the single primary test. H2 and H3 are secondary and unadjusted. Everything else is
descriptive.

## Not claimed

- **Real failures:** synthetic gains and drops do not establish behaviour under real sensor faults.
- **Range:** the envelope covers only the declared range [0.5, 2]. Outside it, absolute respiration-amplitude
  assurance is unsupported.
- **Gain-sensitive targets:** EDA's nonlinear gain response is not modelled at feature level. EDA targets are
  reported as gain-sensitive, and no envelope is claimed for them.
- **Representativeness:** Part A uses 20 recordings, a sample, not every recording.

## Execution

- **Hardware:** CPU on the HABS runner. No GPU use is claimed.
- **Wall-time plan:** 3,300 s, of which extraction gets at most 1,500 s, analysis at most 1,500 s and finalization
  90 s.
- **Stages:** five parallel stages, Part B plus one Part A stage per stream.
- **Output:** aggregate JSON only. Any participant-style code is refused at write time.
- **Completion:** the job counts as completed only if all five stages are computed.

## Amendment A1 (2026-11-29, before any E13 outcome exists)

**Why:** an independent pre-dispatch review found the problems below. No E13 run has happened, and the text above is
unchanged. Its pre-code LF sha256 was `4791f7dca764ab4651fd9880e9a2de49eeeb912f59634afb58f2301aeab4029f`.

1. **What H1 and H2 show.** They are construction checks, not evidence of a new method gain. MAF is a
   split-conformal interval for exactly the predictor that operates when a modality's information is missing, so it
   is expected near nominal coverage. MAF_ENV covers wherever the natural interval covers, provided the transform is
   bounded by log 2. MAF was designed after E10 on the same exposed population.
   - **What the labels mean:** whether the construction holds on real data, not an improvement claim.
   - **Natural cost, also reported:** on the coordinate-sessions that actually fall back (not only pooled), and as
     the fitted respiration rest-prior slope.
2. **Part B is scored on its own.** The job counts as completed when the Part B stage is computed. A failed Part A
   stage makes H3 `insufficient_data` and never voids H1 or H2.
3. **H3 minimum data and labels.**
   - **Rows:** a target with fewer than 30 rows finite in both extractions, at any gain, makes H3
     `insufficient_data`. Missing data is never counted as refutation.
   - **Patch check:** each Part A stage counts the `readSignal` calls its gain actually scaled. If any gain has zero
     scaled reads, that stream's targets are `insufficient_data`.
4. **The exact transform is tested on real data.** `log_additive` uses the exact residual
   p95 |Δ − (log1p(g·expm1(v)) − v)| / scale ≤ 0.05, the transform Part B assumes, instead of |Δ − log g|. The
   approximate residual is also reported. The rest columns `rest_resp_log_amplitude` and `rest_amplitude` are
   compared the same way, descriptively.
5. **Cross-talk and availability.** These are computed on the baseline rows: a row lost in the scaled extraction
   counts as an availability change. An availability change in another modality's target counts as cross-talk.
6. **Reported in addition:**
   - per-modality interval score;
   - the NATURAL cost of MAF_ENV against MAF for `resp_log_amplitude` (width and interval score);
   - counts of non-finite half-widths per arm;
   - fallback shares restricted to coordinates with an evaluated query target.
7. **Naming and wording.**
   - **Scenario names:** in code they are `GAIN_0.5`, `GAIN_0.71`, `GAIN_1.41` and `GAIN_2.0`. 0.71 and 1.41 are
     the rounded square-root points, not exact reciprocals.
   - **"Accepted rest specification":** read as "a rest specification exists". The prior is 0 when no rest model
     was accepted, so the fallback is unchanged.
