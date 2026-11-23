# Pre-registered H100 challenger M7: MAE-consistent (median) population baseline + rest + level EB

Frozen 2026-11-23 before any mounted outcome for M7–M9. Base: public main `48495d0` (run 45246498763, where M5 =
1.088026 was the lowest measured MAE and M3 = 1.099775 remains the retained champion under the 2% rule).

## Hypothesis and prior evidence

The metric is MAE, minimized by the conditional median. The inherited population model is a squared-loss ridge
(conditional mean). Several targets are skewed and heavy-tailed; on H100 the EDA modality MAE is 1.81, versus 0.69–1.09
for the other modalities. On C2 (exposed development, branch `research/claude-noeye-rest-eb-20261123`, family 4), the
median baseline improved the full F1 stack by +1.23% (no-eye) and +1.16% (12 coordinates), with ID CIs > 0 and 15/9
and 17/7 IDs. It improved the common and adaptive arms by about 2.1–2.4%, and it improved change coordinates, which
calibration had never helped.

## Arms (pre-video task only; the conditional task is unchanged)

- **M9**: median population baseline only (analogue of M0).
- **M8**: M9 + frozen adaptive (analogue of M1).
- **M7**: M9 + rest offset + level EB with adaptive changes (analogue of M5). The rest ridge and EB priors are
  re-estimated relative to the median baseline, training folds only.
- Median baseline: per coordinate, an L1 loss with the inherited L2 penalty (alpha from the protocol), the same
  design and ID weights as `calibration.common`, fitted by IRLS (15 iterations, eps 1e-3, sparse normal equations).
  The normalization scale (training IQR/1.349 rule) and query masks are unchanged (asserted).

## Decision rule for M7 vs M5 (pre_video / held_id / strict / budget 5)

The threshold is set from the prior evidence (C2 point estimate about +1.2%, lower bound about +0.4%), not copied from
the earlier 2% rule. M7 becomes the **best-supported development model** only if all hold:

1. Relative gain over M5 >= 0.5%.
2. Recorded-ID and crossed ID x clip 95% lower bounds > 0.
3. Minimum leave-one-ID-out gain > 0; more IDs improved than worsened.
4. Held-clip and held-theme M5 → M7 gains >= 0.
5. Positive direction on the no-eye endpoint and in the available-coordinate population.
6. Out-of-design replication: all-days strict non-C2 stratum (83 IDs) M5 → M7 gain > 0 with ID lower bound > 0.
7. Mechanism check: changes-endpoint MAE M7 < M5 (the hypothesis predicts gains on change coordinates).

Reported, not gating: M7 vs M3 against the legacy 2% rule, M0 → M9, M1 → M8, cohort and no-eye strata, all budgets.
The M5-vs-M3 decision from run 45246498763 is not revisited. One owner-approved HABS dispatch at most; no reruns
driven by outcomes. M0–M6 must reproduce run 45246498763 within 1e-12 with identical query hashes.
