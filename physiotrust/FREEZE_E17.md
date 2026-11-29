# E17 pre-registration: information-time validity — does the result depend on the organizer's preprocessing?

**Status:** written and hashed before any E17 code exists. Amendments are dated and hashed before outcomes.

## Why

Every PhysioTrust campaign so far reads the organizer's `PREPROCESSED` recordings. The release documentation describes
`CURATED` as "unprocessed recordings" and `PREPROCESSED` as "cleaned and preprocessed data", and points to separate
documentation that our local copy of the docs does not contain. If that cleaning was zero-phase or session-wide
(filtering, artifact removal or normalization over the full recording), then samples inside a calibration window can
depend on later samples, including the query period. In that case, chronological role separation would not make our
predictor causal at the raw-signal level.

Our own extraction is window-local by construction. Each feature is computed from samples inside its trial window,
or the 2 s before it for EDA and the 4 s pre-trial EEG baseline. Rest features come from the separate resting-state
recording. E17 tests that claim on real data, and asks whether the operational result survives a raw pathway in which
no upstream processing can leak.

## Data role and exposure

- **Population:** the eligible non-C1 recordings from the guarded, eye-free prospective inventory (C1 candidates and
  masked codes excluded as before).
- **The `CURATED` pathway:** it uses, for each eligible recording, the `CURATED` file of the same name with its own
  metadata and record map. No recording outside the eligible set is read.
- **Exposure:** the sixteenth look at the non-C1 cohorts. No model or threshold is selected for the hand-in route.

## Part A — inventory (descriptive)

- **CURATED coverage:** the number of eligible recordings with a complete `CURATED` emotion-video triplet.
- **PREPROCESSED documentation:** non-BDF, non-participant files at the root of `PREPROCESSED/`. For each one, its
  name and sha256 are reported, plus case-insensitive keyword flags: filter, zero-phase/filtfilt, ICA, interpolat,
  re-reference, causal, normalization. No document text leaves the job.

## Part B — future-perturbation test of our pipeline (primary for our code)

- **Recordings:** a frozen sample of 20 eligible recordings per tier (`CURATED` and `PREPROCESSED`), taken as the
  first 20 by the same hash order as E13.
- **Reference pass:** each recording is extracted normally. The cutoff is the earliest window start of any trial
  with order ≥ 11, which is also where queries begin.
- **Perturbed pass:** the recording is extracted again with a reader that **zeroes every emotion-video sample at or
  after the cutoff**, on every channel. The resting-state file is not touched.
- **Check:** for every trial with order ≤ 10, every extracted feature column must be identical to the reference,
  NaN-aware and bit-exact.
- **Sanity check:** the share of order ≥ 11 trials whose features changed is reported. It must be > 0.5, so that the
  perturbation demonstrably took effect.
- **Label per tier:**
  - `prefix_contained` if all order ≤ 10 rows are identical and the sanity check passes;
  - `prefix_violated:<n rows>` if any row differs;
  - `insufficient` if fewer than 10 recordings or 100 calibration rows are compared, or the sanity check fails.
- **Reading:** this tests our own extraction. It cannot test the organizer's preprocessing, which happened before
  the file was written.

## Part C — raw-pathway replication (primary for the scientific claim)

- **Extraction:** all eligible recordings are extracted from `CURATED` (frame C) and from `PREPROCESSED` (frame P).
- **Feature agreement (descriptive):** on trial keys present in both, per target, the Pearson r and the median |Δ|
  normalized by P's scale, plus the availability in each frame.
- **Evaluation:** the frozen E13 Day-2 budget-5 machinery (`campaign_e13.fit_fold`, `records`, `halves`, BASE) is
  run separately on each frame. Matched query keys are the intersection of the two query sets.
- **Per pathway, on matched keys:** pooled 90% coverage, interval score, MAE at budget 0 and at budget 5, and the
  personalization gain G = 1 − MAE₅ / MAE₀.
- **Uncertainty:** paired participant bootstrap (2,000 resamples, seed 17).
- **H1 — raw pathway calibrated:** `raw_intervals_calibrated` if |cov90(C) − 0.90| ≤ 0.02, else
  `raw_intervals_miscalibrated`.
- **H2 — personalization gain without upstream cleaning:**
  - `gain_reproduced_on_raw` if G(C)'s bootstrap lower bound is > 0 and the Δ = G(C) − G(P) interval lies inside
    [−0.03, +0.03];
  - `raw_gain_smaller` if Δ's upper bound is < 0;
  - `raw_gain_larger` if Δ's lower bound is > 0;
  - `inconclusive` otherwise.
- **Reading:** C's targets are computed from unprocessed signals, which is a different target definition. G is
  compared within each pathway, so it is a relative quantity.

## Stopping and outputs

- **Single dispatch:** one, with aggregates only.
- **Completion:** Part C defines completion. Part B failing makes its labels `insufficient`.
- **Scorer:** `python -B -m physiotrust.score_e17` pins this file's LF sha256 and re-derives every label.

## Amendment A1 (2026-11-29, before any E17 execution; from an independent review and a header-only format check)

**Pre-dispatch format check (header-only, no signal samples, no outcomes):** the local starter sample's `CURATED`
and `PREPROCESSED` rest and artefact BDFs were compared.

- **Shared:** both tiers have numeric BDF annotations with the same counts, no status channel, 1,000 Hz, EEG in µV,
  ECG in mV, respiration in AU and GSR in µS.
- **Different:** `CURATED` has 64 EEG channels with ranges up to about ±55 mV. `PREPROCESSED` has 62, with the rest
  range about ±0.4 mV, which suggests channel removal and high-pass filtering upstream.
- **GSR unit:** our extractor accepts GSR only in µV. EDA availability per tier is therefore reported, not assumed.

**Changes:**

1. **Fail-soft:** if `CURATED` yields no rows, H1 and H2 become `insufficient_no_curated_rows`, and Part A and Part
   B still report. The job is not lost.
2. **Matched cells:** Part C metrics use only the cells finite in both pathways (errors at budgets 0 and 5, and both
   half-widths).
3. **Aggregation:** as E13 does: per-query mean, then per-participant mean, then the mean over participants.
4. **Reading of H2 (asymmetric):** only `gain_reproduced_on_raw` is informative about dependence on PREPROCESSED.
   `raw_gain_smaller` is what added raw measurement noise alone would produce, and `raw_gain_larger` is ambiguous;
   neither is evidence about leakage. All intervals are 95% two-sided percentile intervals from the participant
   bootstrap.
5. **Part B:**
   - **Failed pass:** a failed perturbed pass is excluded and counted as `perturbed_failed`.
   - **Sanity check:** it now needs ≥ 99% of query rows with a finite reference feature to change.
   - **Support boundary (descriptive):** a second cutoff at the earliest start of order ≥ 6 (the budget-5 support
     boundary) is reported.
6. **Part A:** includes `.json` and one level of non-participant subfolders, reads at most 5 MB per file, reports
   the extension, and hashes any name that looks like a participant code. Absent keywords are uninformative.
7. **Wording:**
   - "organizer-labelled CURATED" (its processing is not verified by us);
   - "trial-window-local" (our in-window filtering is zero-phase, so containment is at trial level);
   - "Part B: extraction only" (not the engine, not upstream).

## Amendment A2 (2026-11-29, before any E17 execution; second review pass)

1. **Fail-soft for a partly readable CURATED pathway:** a calibration failure in the CURATED pathway, fewer than 10
   matched participants, or any missing statistic gives H1 and H2 = `insufficient_curated_pathway`. The job still
   completes.
2. **Per-target matched cells:** reported with the matched-cell total.
3. **Part A:** skips any folder or file whose name contains a participant-like token (`P<digits>` or `sub-`), and
   reads at most 200 files and 50 MB in total.
4. **Part B:** extracts the reference once per recording and reuses it for both boundaries.
5. **Scope of the A1 format check:** it covered rest and artefact files only. The µS GSR unit seen there does not
   describe the emotion-video files, whose GSR passed the µV check on the mount in E13. Emotion-video CURATED
   compatibility is untested before dispatch, and item 1 is what protects the run. The "±55 mV" figure is a header
   physical range, not a measured amplitude, so the inference about upstream high-pass filtering is weak.
