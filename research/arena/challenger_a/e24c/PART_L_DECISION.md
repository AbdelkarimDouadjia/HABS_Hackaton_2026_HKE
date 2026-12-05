# E24C Part L (labels): does individual stimulus ordering survive response-scale heterogeneity?

**Frozen decision: `inconclusive`.**

**Run details:**

- **Code and protocol:** code `de45dc9`; protocol `FREEZE_E24C.md` LF sha256 `048dbb1a…`, frozen and pushed before
  the run. Amendment A1, made later, is naming-only for Part M.
- **Compute:** local CPU, 322 s, exit 0.
- **Results:** `E24C_PART_L_RESULTS.json`, sha256 `e052e0a7…`.
- **Population:** exposed, so this is **explanatory, not confirmatory**.

## Result

| Contrast (participant-equal weights; 95% crossed participant × video CI, 1,000 draws) | Mean | 95% CI |
|---|---|---|
| **Ordering accuracy, T − REF (primary)** | **+0.0071** | **[+0.0036, +0.0114]** |
| **Log-loss reduction, T − REF (primary proper score)** | **+0.0073** | **[+0.0043, +0.0104]** |
| Ordering accuracy, T − LAG (time-matched comparator) | +0.0074 | [+0.0039, +0.0119] |
| Ordering accuracy, B2 − B1 (personal scale) | −0.0002 | [−0.0030, +0.0021] |
| Log-loss reduction, B2 − B1 (personal scale) | +0.0128 | [+0.0045, +0.0222] |
| Ordering accuracy, LAG − REF | −0.0003 | [−0.0012, +0.0006] |
| Ordering accuracy, T − B0 (population ordering) | +0.0078 | [+0.0039, +0.0124] |

**Arm accuracies:**

| Arm | Accuracy |
|---|---|
| B0 (population ordering) | 0.7010 |
| REF | 0.7016 |
| T | 0.7088 |

**Arm log losses:**

| Arm | Log loss |
|---|---|
| B0 | 0.5772 |
| REF | 0.5640 |
| T | 0.5567 |

**Calibration:** ECE is at most 0.009 for every arm.

**Wrong-person donor history (control):** mean −0.0032 relative to REF over 100 draws; 2.5–97.5% range [−0.0045, −0.0018].
It passes the ≤ 0.005 rule.

**Why `inconclusive`:**

| Required condition | Result |
|---|---|
| Log-loss-reduction lower bound > 0 | met |
| (T − LAG) lower bound > 0 | met |
| Donor control | passes |
| Mean ≥ 0.01 margin | **not met** (+0.0071) |

- **Not excluded either:** the accuracy upper bound, +0.0114, is ≥ 0.01, so the "excluded" label does not apply.
- **Correct reading:** a **non-zero, scale-invariant individual-ordering signal whose size relative to the
  predeclared 1-point margin is unresolved**. It must not be reported as "supported".

## What this changes about E23C (secondary; descriptive with CI; frozen in Section 10)

The exact E23C DD design was re-scored on the same 700,517 quadruples. TASTE − T0 reproduces exactly at
+0.0767 [+0.0449, +0.1068].

| DD contrast | Mean | 95% CI |
|---|---|---|
| Pure personal scale, rolling (SCALE_ROLL) − T0 | **+0.0471** | [+0.0155, +0.0814] |
| Pure personal scale, support only (SCALE_SUP) − T0 | +0.0345 | [+0.0023, +0.0651] |
| TASTE − SCALE_ROLL | +0.0296 | [+0.0019, +0.0582] |
| SCALE_ROLL − DRIFT | −0.0029 | [−0.0306, +0.0276] |

**Interpretation:**

1. **The referee's objection is empirically material, not only theoretical.**
   - **The predictor:** it contains no stimulus-specific personal information, only a personal slope of rating on the
     population norm.
   - **What it achieves:** about **61%** of E23C TASTE's DD gain.
   - **Consequence for DRIFT:** E23C's recency-matched DRIFT comparator is indistinguishable from pure scale on DD.
2. **On the scale-invariant target, personal scale does nothing to ordering.**
   - **The evidence:** B2 − B1 accuracy is −0.0002. Scale does improve the *confidence* (calibration and log loss) of
     ordering predictions.
   - **Interpretation:** this is the theorem's prediction (P1 and P2), observed. Response-scale heterogeneity is a
     confidence phenomenon, not a preference phenomenon.
3. **What survives scale removal:** a smaller individual-ordering effect, +0.7 accuracy points over population
   ordering, beyond lag-matched drift, and not reproduced by another person's history.
   - **Its scale:** this is roughly a tenth of E23C's headline DD magnitude. The two numbers are on different scales
     and must not be compared directly.
   - **Corrected E23C reading:** E23C's "interaction" headline should be read as "mostly response scale, plus a small
     ordinal residue".

## Information consumption (E23C limitation 7.1)

**Pair-time boundary:** every feature uses only rows with pos < pos_a. That is the 10 support rows plus earlier query
rows; this is a rolling history, not five-shot.

**Availability:** 45.2% of pairs have ≥ 1 earlier same-theme rating for clip a, and 41.4% for clip b. Otherwise taste
is 0, shrunk.

**Leakage test:** rewriting every rating at pos ≥ c leaves all features bit-identical. No target can enter.

## Other E23C limitations addressed

- **7.2, drift matching:** LAG matches each theme-history row with its nearest earlier different-theme row. LAG adds
  nothing over REF (−0.0003), and T beats LAG by +0.0074 [+0.0039, +0.0119]. Elapsed wall-clock time is not
  available in the labels frame, so trial position is the time proxy.
- **7.3, donor control:** history-matched at the same cutoff, with the donor's ratings of the two target videos
  excluded. 320 of 376,741 pairs per draw (0.08%) had no donor, because they belong to singleton fold × day groups.
- **7.4, physiology surrogate:** handled by the non-wrapping causal lag surrogate PH1S in Part M (not run yet).
- **7.5, norm self-inclusion:** training rows use leave-own-participant-out norms.
- **7.6, uncertainty:** the bootstrap CI is conditional on fitted predictions. Full-pipeline fold-seed variability
  (Part S, 10 alternative person-fold assignments) has accuracy SD 0.0003 (range +0.0069 to +0.0078). That is
  negligible against the bootstrap half-width of about 0.004, so participant and video sampling dominate.

## Ties and decision utility (descriptive)

- **Ties:** 5,507 of 382,248 pairs (1.4%) were excluded identically for every arm. Tie-inclusive accuracies are
  0.6915 for REF and 0.6986 for T.
- **Confident predictions (|p − 0.5| ≥ 0.1):**

  | Arm | Coverage | Accuracy among confident pairs |
  |---|---|---|
  | REF | 71.2% | 76.4% |
  | T | 73.2% | 76.7% |

  T makes more decisions confidently at no loss of accuracy.

## Limits

- **Exposure:** the population is exposed; there is no untouched holdout.
- **Interaction level:** only theme-level interaction is identifiable. There are 3 videos per theme, and repeated
  person × video cells are too few to separate γ_iv from occasion noise.
- **Ratings, not feelings:** the outcome is self-reported arousal ratings.
- **Uncertainty:** CIs are conditional on fitted predictions.
- **Physiology:** not yet tested on this target (Part M).
