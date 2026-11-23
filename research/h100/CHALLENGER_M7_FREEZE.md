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
- Median baseline: per coordinate, an L1 loss with an L2 penalty (nominal alpha from the protocol; effective alpha/2 at
  the IRLS fixed point), the same
  design and ID weights as `calibration.common`, fitted by IRLS (15 iterations, eps 1e-3, sparse normal equations).
  The normalization scale (training IQR/1.349 rule) and query masks are unchanged (asserted).

## Evidence status (stated before the run)

This is a **second look at an exposed population**, not confirmation. The hypothesis was partly motivated by the
inspected run 45246498763 (EDA modality MAE 1.81). The primary Day 2 grid is mostly C2, the cohort the method family
was designed on, and the non-C2 all-days stratum was also inspected in that run. No hand-in, README or model claim may
rest on this run alone; results are exposed development evidence.

## Run validity (checked first)

The run is **invalid** (no M7 conclusion) if any M0–M6 MAE or recorded-ID interval differs from run 45246498763 by more
than 1e-12, or if any gating cell's query key hash differs. Crossed (ID x clip / ID x theme) intervals use the GPU
parity tolerance (atol 1e-10, rtol 1e-9) because device choice is timing-based. The median rest model must be fitted
(`median_rest_fit`) in every fold of every gating cell. Code: commit recorded in the receipt; protocol file
`session_protocol.json` changes only by the unused key `median_challenger_contrast`.

## Decision rule (exact cells; any missing, None or unscored check counts as a FAIL)

**Label A: "M7 beats M5 (exposed development)".** All of:
1. `pre_video/held_id/strict/budget 5/overall`: M5 → M7 relative gain >= 0.5%.
2. Same cell: recorded-ID 95% lower bound > 0 and crossed ID x clip 95% lower bound > 0.
3. Same cell: minimum leave-one-ID-out gain > 0 and improved > worsened.
4. `pre_video/held_clip/strict/budget 5/overall` and `pre_video/held_theme/strict/budget 5/overall`: gain >= 0.
5. `pre_video/held_id/strict/budget 5/no_eye` and `pre_video/held_id/available/budget 5/overall`: gain > 0.
6. `pre_video/all_days_held_id/strict/budget 5/strata/excluding_design_cohort`: gain > 0 and recorded-ID lower bound > 0.
7. `pre_video/held_id/strict/budget 5/changes`: MAE M7 < M5.

The 0.5% floor is set from the prior evidence (C2 point estimate about +1.2%, lower bound about +0.4%); it decides only
Label A.

**Label B: champion.** M7 replaces M3 as retained large-scale champion only if, in addition to Label A, M3 → M7 passes
the **unchanged** 2% rule with all its original gates (FULL_H100_EXPERIMENT_FREEZE / CHALLENGER_M5_FREEZE): relative gain
>= 2% in the primary cell, ID and ID x clip lower bounds > 0, LOO > 0, majority improved, held clip and held theme
>= −1%, same direction no-eye and available, and the non-C2 replication. Otherwise M3 stays champion.

Reported, not gating: M0 → M9, M1 → M8, cohort and no-eye strata, all budgets. Median arms are computed only in the
gating cells (pre-video; strict designs and held-ID available) to bound runtime; the conditional task is unchanged.
One owner-approved HABS dispatch at most; no reruns driven by outcomes.
