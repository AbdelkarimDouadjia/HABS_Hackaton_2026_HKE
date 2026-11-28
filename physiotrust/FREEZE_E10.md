# E10 pre-registration: does PhysioTrust notice when its calibration inputs are degraded?

Written 2026-11-28, before any E10 code was written or run on HABS data. It applies to the HABS organizer mount only
(`physiotrust/campaign_e10.py`). Synthetic fixtures test the code and carry no scientific weight.

**Data role:**

- **Exposed development:** this is the eleventh look at the non-C1 cohorts. No independent confirmation is available.
- **Exclusions:** C1, ambiguous and organizer-masked recorded codes are excluded exactly as in E3–E8; eye streams are
  never read.

**Every perturbation is synthetic and labelled as such.** It is never a recorded event, and it is never applied to a
query outcome.

## Question

**Question:** when the information PhysioTrust calibrates from is degraded (noisy, missing a modality, or recorded
at a different sensor gain), do its own intervals and caution flag respond? Or does it stay over-confident?

**Prior evidence, not re-tuned:**

- **Reliability:** at budget 5 on Day 2, personal intervals are calibrated and better than one-size intervals.
- **Ranking:** the plain support residual ranks sessions about as well as the leave-one-out scale (S2 failed).
  That result stands.

## Design

**Engine and population:** exactly the E7 Day-2 design, the strongest current configuration.

- **Model:** eye-free M18, trained on all days of the training IDs.
- **Folds:** 4 outer folds by recorded ID (namespace `session-outer`, protocol seed).
- **Calibration:** participant-cluster split-conformal multipliers, from 3 calibration folds inside the training
  IDs (`fit_day_fold`).
- **Targets:** Day-2 sessions, with budget-matched queries at nominal budget 5 (support = order ≤ 5).

**Where perturbations apply:** only to the held fold's early block, meaning the target values of clips with order
≤ 10. That block contains the support clips. They also apply to the held session's rest features.

- **Query clips:** order > 10, never changed.
- **Population model and calibration:** never perturbed.
- **Noise:** drawn from a generator seeded by (recorded code, scenario, 301126), so each draw is reproducible. The
  code is used only to seed the generator and is never written.

| Scenario | Perturbation (synthetic) |
|---|---|
| NATURAL | none (reference) |
| NOISE_ALL | add N(0, 1) normalized-unit noise to every target coordinate of early-block clips |
| NOISE_ECG | the same, ECG coordinates only (simulated cardiac measurement degradation) |
| RESP_GAIN | add log 2 to `resp_log_amplitude` in early-block clips and to `rest_resp_log_amplitude`: the belt gain doubles before the queries |
| DROP_EEG / DROP_ECG / DROP_EDA / DROP_RESP | set that modality's early-block targets and its rest features to missing |

A normalized unit is one population scale of the coordinate, `scale_for` of the training IDs.

## Measures (budget 5, per scenario, aggregated over IDs as in E4)

- **Accuracy:** MAE.
- **Intervals:** coverage and interval score at 80% and 90%, for personal, one-size (global) and raw-scale
  intervals, each with its own frozen multipliers. Per-modality coverage.
- **Ranking:** AURC (personal, raw, random).
- **Caution share:** the share of sessions flagged for caution, meaning a score above the 75th percentile of the
  calibration scores. This is the Gateway's caution trigger.

**Detection against NATURAL, per ID and paired:**

- **Score change:** the mean change in the session reliability score (personal and raw), with the 4,000-draw ID
  bootstrap (seed 301126) and a percentile 95% interval.
- **Detection rate:** the share of IDs whose score rises under the perturbation; a tie counts one half.
- **Missingness-count baseline:** the same for the number of missing support observations at budget 5.

## Frozen decisions

**H1. Primary, NOISE_ALL.** Do personal intervals widen enough to stay calibrated when the calibration clips are
noisy, where one-size intervals do not?

- **Contrast:** per-ID 90% coverage, personal minus global.
- **Label `intervals_self_correct_under_noisy_calibration`:** personal 90% coverage ≥ 0.85, and the contrast's
  95% ID-bootstrap interval has a lower bound > 0.
- **Label `personal_intervals_under_cover`:** personal 90% coverage < 0.85.
- **Otherwise:** `not_resolved`.

**H2. Secondary, each DROP scenario and NOISE_ECG.** Do personal intervals stay calibrated?

- **Label `calibrated`:** personal coverage is no more than 5 points below nominal at both 80% and 90%.
- **Otherwise:** `under_covers`.
- **Reporting:** each scenario separately, unadjusted.

**H3. Secondary, RESP_GAIN.** Does the respiration interval stay calibrated under a gain mismatch?

- **Label `calibrated`:** personal respiration coverage at 90% ≥ 0.85.
- **Otherwise:** `under_covers`.
- **Also reported:** the change in respiration MAE against NATURAL.

**H4. Descriptive.** Detection rates, score changes and caution shares for every scenario, for the personal score,
the raw score and the missingness count. No label, and no superiority claim between scales.

**Multiplicity:** H1 is the single primary test. H2 and H3 are unadjusted secondary tests, and H4 is descriptive.

## Not claimed

- **Real sensor failures:** synthetic perturbations do not show behaviour under real ones.
- **Generalization:** no claim is made to other perturbation sizes or types.
- **Clinical validity:** no claim.
- **Ranking superiority:** a detection rate above 0.5 is not proof that the score is better than a simple
  data-quality check, where such a check exists (the missingness count for DROP scenarios).

## Execution

- **Hardware:** CPU on the HABS runner. No GPU use is claimed.
- **Wall-time plan:** 3,300 s, of which extraction gets at most 1,500 s, analysis at most 1,500 s and finalization
  90 s.
- **Analysis:** one stage. It fits the four outer-fold populations once and then evaluates every scenario on the
  same held records.
- **Output:** aggregate JSON only. Any participant-style code is refused at write time.
- **Completion:** the job counts as completed only if the stage is computed.

## Amendment A1 (2026-11-28, before any E10 outcome exists)

**Why:** an independent pre-dispatch review of the code found the problems below. No E10 run has happened, and the
text above is unchanged. Its LF sha256 was
`465768dcbee33f5da984800f7fcdc8ad13705f52b160b1d82108fabbe22c2d6b`, recorded in `PRE_E10_SHA256.txt`.

1. **Respiration rest (code fix).** The rest prior reads `rest_amplitude`, the same rest log respiration amplitude,
   whenever `rest_resp_log_amplitude` is missing.
   - **DROP_RESP** now sets both columns to missing.
   - **RESP_GAIN** now adds log 2 to both.

   Without this, the respiration rest prior was never perturbed.
2. **H1 is replaced.** It now tests an interval score, which penalizes width as well as misses. The original
   coverage-gap test could pass by construction, because noise inflates the left-out clip's own residual and so
   over-widens personal intervals.
   - **Contrast:** per-ID 90% interval score, one-size (global) minus personal, under NOISE_ALL, with the 4,000-draw
     ID bootstrap (seed 301126).
   - **`personal_intervals_adapt_to_noisy_calibration`:** all three of the following hold.
     - The contrast's 95% interval has a lower bound > 0.
     - Personal 90% coverage lies in [0.85, 0.95].
     - Global 90% coverage < 0.85.
   - **`personal_intervals_under_cover`:** personal 90% coverage < 0.85.
   - **`personal_intervals_over_wide`:** personal 90% coverage > 0.95.
   - **`not_resolved`:** otherwise.
   - **Still reported:** the coverage gap, as a descriptive figure.
3. **RESP_GAIN wording.** It models calibration clips and rest recorded at double the belt gain, with queries at the
   original gain. `resp_late_amp_ratio` is a ratio and does not change, so the H3 respiration coverage (both
   respiration coordinates) is diluted. That dilution is a stated limitation.
4. **Details made explicit.**
   - **Seeds:** the detection contrasts use 301127 to 301133 (scores) and 301227 to 301233 (missingness count), in
     scenario order.
   - **`insufficient_data`:** a label exists for fewer than 8 IDs (`MIN_IDS`). The scorer refuses it as a scored
     primary outcome.
   - **Per-modality coverage:** reported for personal intervals only.
   - **Missingness baseline:** it is paired on the scored IDs. It cannot fail for DROP scenarios and cannot detect
     NOISE or GAIN scenarios, by design, so it is a reference point, not a competitor.
