# E14 pre-registration: why nominally scale-invariant EEG targets change under sensor gain

**Status:** written and hashed before any E14 code exists. Amendments are dated and hashed before outcomes.

## Question

E13 Part A refuted the derivation that the four EEG targets are gain-invariant. On 20 recordings the changes were
median ≈ 0 with a p95 of 0.11–0.45 normalized units. The only scale-dependent steps in the production EEG function
(`raw/duration_physiology.eeg`) are the absolute quality gates. A (block, channel) cell is kept only if its std is in
[0.5, 80] µV and its peak-to-peak is ≤ 150 µV. These gates feed three further rules: the 50%-good-channel row rule,
the ≥ 4 eligible blocks rule and the median reference over good channels. Band-power ratios and the late-minus-early
log change are exactly scale-invariant for a fixed set of cells.

E14 asks four things:

1. **M (mechanism, primary):** does the quality mask explain the E13 change, completely?
2. **P (prevalence, descriptive):** how common, how large, in which direction, and where, on the full eligible
   population?
3. **Q (quality preservation, secondary):** can a scale-free gate keep artifact rejection while restoring invariance?
4. **D (downstream, descriptive):** what does a calibration-only EEG gain do to EEG interval coverage at budget 5?

## Data role and exposure

- **Population:** every eligible non-C1 recording on the organizer mount, through the same guarded, eye-free,
  prospective inventory as E13 (C1 candidates and masked codes excluded by `cohort_filter`).
- **Exposure:** this is the thirteenth look at the non-C1 cohorts. It is not independent confirmation.
- **No model selection:** nothing in E14 selects a predictor, threshold or hyperparameter for the hand-in route. The
  alternative gates' constants are fixed here, before any real-data outcome.

## Conditions (per trial EEG window, inside the production extractor)

The production call is wrapped, never replaced. The wrapper returns the production output unchanged and computes
diagnostics from the same raw window (µV, allowed EEG channels only).

- **A:** production function, gain 1 (the stored feature).
- **B(g):** original gates recomputed on the gained window.
- **C(g):** the gained window with A's mask held fixed (diagnostic only, not deployable).
- **E(g):** relative gate, scale-free:
  - within each channel, block std in [0.1, 10] × the channel's median block std;
  - across channels, the channel's median std in [0.1, 10] × the median over channels;
  - within-channel peak-to-peak ≤ 15 × the channel's median block std;
  - then the same row and block rules.
- **F(g):** hybrid gate, which is E plus two physical-validity limits far outside normal EEG: block std ≥ 0.05 µV
  (flat or disconnected) and peak-to-peak ≤ 1000 µV (railing).

**Gains:** g ∈ {0.5, 0.71, 1.41, 2}, as in E13.

**How gain is applied:** the resampling and the zero-phase band-pass are linear, so the gained window is formed as
g × (preprocessed window). An **anchor** checks this on every tenth instrumented trial: it runs the production
function on g × raw for g ∈ {0.5, 2} and records the maximum absolute difference from B(g) and any mismatch in the
NaN pattern.

**Targets:** `clean_0_1_relative`, `clean_2_2_relative`, `clean_1_3_relative` and `clean_2_2_change`. A change is
the signed value difference, normalized by `sm.scale_for` on the extracted frame. Instability means |Δ| > 0.05 (the
E13 tolerance).

## M: mechanism (primary)

- **M1:** under C(g), max |Δ| over all instrumented trials, gains and targets ≤ 1e-6.
- **M2:** among trials unstable under B(g) on any target, the share with at least one changed mask cell or changed
  block eligibility is ≥ 0.999.

**Labels:**

- `mask_explains_change`: M1 and M2 both hold.
- `mask_explains_most`: M1 fails, but C's instability prevalence is below 10% of B's at every gain.
- `other_mechanism`: neither holds.
- `insufficient`: fewer than 1,000 instrumented trials, or an anchor mismatch above 1e-6 in normalized units on any
  target, or any NaN-pattern mismatch. In that case the gain construction is not faithful and no label is read.

**Attribution (descriptive):** among trials whose mask changed, the share involving each component flip (std
lower, std upper, peak-to-peak), the row rule and block eligibility.

## P: prevalence (descriptive)

Reported per gain and target:

- the instability share, with a 95% interval by recording bootstrap (2,000 resamples, seed 14);
- median, p95, p99 and max |Δ|, and the mean signed Δ;
- the availability-change share.

Also reported:

- the share of recordings with any unstable trial, and quantiles of per-recording prevalence;
- prevalence by cohort and day (aggregates only);
- dose-response: prevalence by tertile of each trial's near-gate share at gain 1 (cells with std in [0.25, 1] or
  [40, 160] µV, or peak-to-peak in [75, 300] µV), and by quartile of the production quality.

## Q: quality preservation (secondary)

**Synthetic corruptions on real backgrounds, at gain 1.** Each instrumented trial gets one deterministic channel
and block per corruption:

- `flat`: the channel is zeroed.
- `noise`: the channel is multiplied by 20.
- `spike`: a 50 ms pulse of 400 µV in one block.
- `clip`: the channel is clipped to its own 10th–90th percentile values.
- `offset`: +1000 µV DC on the channel, which the band-pass removes; this is the false-rejection probe.

For each of gates A, E and F, two things are recorded:

- the share of the corrupted cells that is rejected, compared with the same cells' rejection on the clean window;
- the target change against that gate's clean features.

**Detection** is the trial-mean rejected share on the corrupted cells. For `flat`, `noise` and `clip` these are all
blocks of the channel; for `spike` it is the one block.

**Q1, for each of E and F:**

- (a) max |Δ| under gain ≤ 1e-6 (invariance);
- (b) detection ≥ A − 0.02 for `flat`, `spike` and `noise`;
- (c) offset false rejection ≤ A + 0.01.

`clip` is reported, not gated.

**Labels:**

- `scale_free_gate_preserves_quality`: Q1 holds for E or F (named).
- `scale_free_gate_loses_detection`: neither passes; the failing parts are listed.

**Cost at natural gain (reported, not gated):** the share of trials whose E or F target value differs from A by more
than 0.05, the availability change, and the Jaccard agreement of good cells.

## D: downstream (descriptive)

- **Scenarios:** Day-2 cohorts, the E13 fold machinery (`campaign_e13.fit_fold`, `records`, `halves`), budget 5,
  frozen BASE intervals. In scenario `EEG_CAL_GAIN_g`, the EEG target values of clips with order ≤ 10 are replaced
  by their B(g) values (real re-extraction); queries keep natural values. `NATURAL` is the reference.
- **Reported:** EEG modality 90% coverage, interval score and point MAE on EEG targets, per scenario, on matched
  query keys.
- **Limits:**
  - EEG rest features come from a separate rest function that E14 does not instrument, so rest priors stay
    natural; this understates the calibration-only exposure.
  - The scenario is synthetic gain on real windows.

## Stopping and outputs

- **Single dispatch:** one, with aggregates only. There are no per-trial or per-recording rows in the outputs; the
  per-recording distribution is reported as quantiles only.
- **Completion:** M and P define completion. Q and D failing makes them `insufficient` only.
- **Scorer:** `python -B -m physiotrust.score_e14` pins this file's LF sha256 and re-derives every label.

## Amendment A1 (2026-11-29, before any E14 code was executed)

**Correction to gate E.** The production relative gate compares a cell's std with the median std **across channels
in the same block**, not with the channel's own median across blocks. It therefore already rejects a flat channel or
a 20× noisy channel within each block. Gate E is redefined as follows:

- **Kept unchanged:** the production relative gate, block std in [0.1, 10] × the block's median std across channels.
- **Added:** peak-to-peak ≤ 15 × the block's median std across channels.
- **Then:** the same row and block rules.

The cross-channel median criterion is dropped as redundant. Gate F is this E plus the two physical limits, as
before. Nothing else changes.

## Amendment A2 (2026-11-29, before any E14 execution on real data; set from local timing only)

**Reason:** a local timing of the per-trial diagnostics gave 2.1–3.6 s per trial window (27 channels, 512–1024 Hz,
60–90 s). Instrumenting all of about 14,600 trials would exceed the frozen extraction budget.

**Change:**

- **Sample:** within each recording, only trial calls whose index ≡ 0 (mod 3) are instrumented. This is
  deterministic and blind to outcomes, and gives about 4,900 trials while covering every recording.
- **Anchor:** it runs on trial-call indices ≡ 0 (mod 30), which is every tenth instrumented trial.
- **Workers:** 16 extraction workers (the runner reported 40 CPUs in E13).
- **Unchanged:** the 1,000-trial minimum, every rule and every label.
- **Matching:** every trial call is still recorded, so rows are matched to calls sequentially. Rows that are not
  instrumented carry no diagnostics.

## Amendment A3 (2026-11-29, before any E14 execution on real data; from an independent code review)

The review found no outcome; it found rules that could pass vacuously or measure the wrong thing.

1. **D:** only instrumented early clips (about one in three, A2) carry the gain. Other rows keep their natural
   values; they are no longer set to missing. Availability lost under gain still becomes missing. The share of
   gained early clips is reported, and D is read as a lower bound on exposure.
2. **M:**
   - A new label, `no_change_observed`, applies when no trial is unstable under B at any gain. M2 is evaluated only
     at gains with unstable trials.
   - If any C maximum is missing (all-NaN), M is `insufficient`.
   - **Reading:** M verifies a derivation on the real pipeline, since a fixed mask is scale-invariant by algebra. The
     substantive outputs are P, the attribution and the dose-response.
3. **Q:**
   - Two sub-threshold probes are added: `noise4` (channel × 4) and `nearflat` (channel × 0.02).
   - Detection is now **net** of the same cells' clean rejection.
   - Q1(b) is gated on `spike`, `noise4` and `nearflat`. The `flat` and `noise` (× 20) probes are reported only,
     because the production relative gate, which E and F keep, already catches them.
   - Q1(a) fails if the gain evidence is all-NaN.
   - The spike starts 0.4 s into its block.
4. **P:** a participant-cluster bootstrap interval is reported next to the recording one.
5. **Matching:** every non-baseline EEG call is recorded. Rows are matched to calls by index, with a value check,
   and any count mismatch counts as unmatched (the scorer refuses unmatched rows).

## Amendment A4 (2026-11-29, before any E14 execution on real data; second review pass, wording and fail-closed)

1. **D:** the reading is "diluted" (about one in three early clips gained), replacing "a lower bound on exposure",
   since coverage need not move monotonically with dilution.
2. **M:** when no trial is unstable under B but a fixed-mask (C) deviation exceeds 1e-6, the label is
   `other_mechanism`, not `no_change_observed`.
3. **Q:** `nearflat` also sits outside the production relative bound that E and F keep, so Q effectively rests on
   `spike` and `noise4`. The gate list is unchanged; the reading says so.
4. **Failed recordings:** calls from a recording that failed mid-extraction (no rows) are counted separately, not as
   unmatched rows.
