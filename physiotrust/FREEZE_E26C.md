# FREEZE E26C: does full-clip, time-resolved body physiology with direct ordinal supervision add individual ordering?

**Identifier:** E26C was reserved 2026-12-05 after checking that the identifier is not used in any text file on the
branch or on main.

**Frozen:** this file is frozen before any E26C outcome exists, on real or mounted data.

**Owner:** CHALLENGER_A.

**Population:** the organizer-mounted, non-C1 E20/E22/E23C/E24C population (gates unchanged). It is **exposed**: E24C
Part M outcomes on it are known. The result is therefore **explanatory, not confirmatory**.

**Excluded:** no C1 reserve, no masked targets, no eye streams and no EEG features in any E26C physiology arm. EEG is
read only to keep E20's valid-trial rule, so the population and pairs stay identical to E24C Part M.

## 1. Question

**What E24C Part M left open:**

- E24C Part M excluded a meaningful ordering gain from **static** clip physiology. Those features cover only the
  **first 10 s** after clip onset (`method/protocol.json` `window_seconds: 10`).
- They were supervised through a magnitude residual (ridge on doubly centred rating deviations), then stacked.

**E26C asks:** does **full-clip**, **time-resolved** body physiology (EDA, ECG, respiration), **supervised directly with
the pairwise ordering likelihood**, improve within-session individual ordering beyond the strongest history reference
T? If it does, is the gain due to the **temporal ordering** of the signal, rather than to (i) more signal (the full
clip) or (ii) the direct ordinal objective?

## 2. Representation (fixed; `physiotrust/e26c_temporal.py`)

**Crop:** crop first, before any transform.

- EDA: [onset − 2 s, onset + D].
- ECG and respiration: [onset, onset + D].
- D = min(end − onset − 0.05 s, 120 s), with end the measured clip end. No rating-period sample after the clip end is
  read.
- The only pre-onset samples read are the 2 s EDA baseline.
- Rows with D < 12 s get missing E26C features.

**Bins:** K = 6 equal, duration-normalised bins over [0, D).

| Modality | Processing | Per-bin feature | Pooled feature |
|---|---|---|---|
| EDA | conductance (calibrated as in E24C); 50 ms block means (20 Hz); **causal** 2nd-order Butterworth low-pass at 1 Hz (`sosfilt`, steady-state initial condition at the first sample); baseline b = mean over [−2, 0) s | `eda_lvl_k` = mean − b; `eda_drv_k` = sum of positive first differences / bin seconds | `eda_lvl_all`, `eda_drv_all` (same quantities over [0, D)) |
| ECG | R peaks on the window (detector as in `duration_physiology.ecg`) | `hr_shape_k` = median instantaneous heart rate of beats in bin k − window median | `hr_all` (window median heart rate) |
| Respiration | 20 Hz, band-pass 0.05–1 Hz | `rsp_shape_k` = log(amplitude_k / window amplitude), amplitude = q90 − q10 | `rsp_amp_all` (log1p window amplitude) |

**Transforms:** signed log1p on EDA quantities.

**Validity:** modality-specific checks as in E24C. A failing modality gives NaN for all of its E26C features.

**Information horizon:** every E26C feature of a clip is a function only of samples in its crop.

- **Pair horizon:** a pair (a, b) uses physiology recorded during clips a and b. This is a **post-clip-b** horizon, the
  same as the E24C PH arms.
- **What T uses:** T uses only ratings before clip a.
- **Rating-period samples:** none are read except the 2 s pre-onset EDA baselines. These may contain traces of the
  preceding rating action, which is disclosed and is the reason for the wrong-trial control.
- **Within-crop processing:** ECG and respiration filtering is zero-phase **within the crop** (offline, bounded by the
  clip end). EDA processing is causal.

**Tests:** suffix perturbation (samples after the crop end), prefix perturbation (samples before the crop start) and
within-window sensitivity.

## 3. Comparators and arms (antisymmetric logistic, no intercept, participant-equal weights, E24C conventions)

**Shared structure:**

- **History block (H):** the E24C T columns x_norm, x_pos, x_scale, x_trend and x_taste (fold-wise, exactly
  `e24c_ordinal`).
- **Physiology enters only as within-session differences:** Δz = z_a − z_b, so g(z_a) − g(z_b) is linear in Δz. This is
  antisymmetric by construction, and session-level physiology cancels exactly.
- **Preprocessing:** each physiology column is imputed with the training-fold median, then standardised with the
  training-fold mean and SD. Held rows use the training values.

| Arm | Columns | Role |
|---|---|---|
| T | H | strongest history reference (identical to E24C T) |
| PS | H + Δ[E24C static body features (ECG 6, EDA 18, respiration 10) + 4 pooled full-clip E26C features] | **matched static** with the same direct ordinal supervision |
| **PT** | PS + Δ[24 time-binned E26C features] | **candidate** |
| PT_PERM | PS + Δ[the 24 bin features with the 6 bins permuted per clip] | temporal-order control |
| PT_WRONG | H + Δ[all 62 physiology features of a different trial of the same session] | trial-specificity control |

**Temporal-order control (PT_PERM):**

- **How the permutation is drawn:** a fixed pseudo-random permutation of the 6 bins per clip, keyed by
  sha256(session key, position, seed 20261215). The same permutation is applied to all four modalities.
- **What it preserves:** the bin multiset and cross-modal co-occurrence within bins, so all pooled information is
  kept.
- **What it destroys:** alignment to clip onset.
- **Caveat:** permuted bins are out of distribution, so the control is not an exact null.

**Trial-specificity control (PT_WRONG):**

- **Source trial:** the cyclic next position within the session (pos + 1, wrapping to pos 0).
- **What it preserves:** person/session-level physiology and the feature distribution.
- **What it destroys:** the trial correspondence.

**Penalties (fixed, not tuned):**

- **History columns:** ridge 1e-6, as in E24C.
- **Physiology columns:** ridge 1e-3, on the participant-weight-normalised mean log loss.

**Fitting:** Newton-Raphson, 50 iterations, on **untied** training pairs.

**Evaluation:** on untied held pairs, exactly as E24C Part M. Ties are excluded with E24C's convention, so the keys and
denominators match Part M. A prediction tie scores 0.5.

## 4. Primary estimand, uncertainty and margin

**Primary contrast:** **PT − T**, the participant-equal held ordering accuracy difference.

**Primary proper score:** the log-loss reduction.

**Uncertainty:** crossed participant × video bootstrap, 1,000 draws, seed 20261214, conditional on fitted predictions.

**Theme sensitivity (descriptive):** a crossed participant × theme bootstrap, with themes resampled in place of videos.

**Margin:** 0.01 accuracy.

**Secondary contrasts (descriptive, with CIs):** PS − T (direct ordinal supervision of static and pooled features),
PT − PS (temporal resolution beyond matched static), PT − PT_PERM, PT − PT_WRONG, and PT_WRONG − T.

**Three channels (descriptive, PT versus T):**

- **Reordering:** correct versus incorrect reversals. This uses the exact identity in
  `research/arena/challenger_a/ascent/math/MATH_ASCENT.md`.
- **Confidence:** log-loss reduction on unchanged decisions.
- **Abstention utility:** policy cost c = 0.35, as in E25C; loss-reduction CI.

## 5. Decision rules (frozen)

| Order | Condition | Label |
|---|---|---|
| — | Stage 0 fails | `rejected_stage0_gate` |
| 1 | Fewer than 50% of scored rows have at least one valid E26C modality | `insufficient_temporal_support` |
| 2 | PT − T accuracy CI upper bound < 0.01 | `temporal_physiology_ordering_gain_excluded` |
| 3 | PT − T accuracy mean ≥ 0.01, accuracy lower bound > 0, log-loss lower bound > 0, and PT − PT_WRONG accuracy lower bound > 0 | see the next table |
| 4 | otherwise | `inconclusive` |

**When rule 3 holds:**

| Further condition | Label |
|---|---|
| PT − PS accuracy lower bound > 0 **and** PT − PT_PERM accuracy lower bound > 0 | `temporal_physiology_ordering_gain_supported` |
| otherwise | `physiology_ordering_gain_not_temporal_specific` |

Rules apply in order. Rule 1 is checked after Stage 0 and before any contrast.

**Reproduction check (reported, not decision-bearing):** T accuracy and log loss must equal the E24C Part M receipt
(T 0.706705…, untied pairs 200,423) up to numerical tolerance, if extraction is deterministic. A mismatch is reported
as a disclosure.

## 6. Stage 0 and support (metadata before outcomes)

**Gates:** the E20 Stage-0 gate, with thresholds of ≥ 150 participants and ≥ 200 videos.

**Extraction diagnostics (aggregates only):**

- window-length quantiles;
- per-modality valid-row shares;
- the share of rows with D ≥ 12 s.

## 7. Resources and stopping

**Budget:** one organizer job, CPU, under 3,300 s.

**Hardware:** no GPU is needed (linear models on 62 columns). The receipt declares `cpu`, and no CUDA use is claimed.

**Stopping rule:**

- **Negative result:** preserved and interpreted. No second model, window or horizon is tried after the outcome.
- **Positive result:** independent confirmation would need an unexposed population, which is not available.

## 8. What a result will and will not mean

**Excluded result:**

- **What it bounds:** the practical ordering gain of this frozen full-clip, time-binned, linearly and ordinally
  supervised body representation, on this exposed population, conditional on fitted predictions.
- **What it does not show:** that body physiology carries no arousal information. Physiology may still carry
  stimulus-level information, already absorbed by the population norm, or person-level information that cancels in
  within-session pairs.

**Supported result:**

- **What it shows:** physiological information beyond rating history at a post-clip-b horizon.
- **What it does not show:** a pre-viewing prediction.
- **Trial specificity** would rest on PT_WRONG, and **temporal specificity** on PS and PT_PERM.
