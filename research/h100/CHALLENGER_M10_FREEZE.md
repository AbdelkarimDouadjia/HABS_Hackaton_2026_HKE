# Pre-registered H100 challenger M10: training-only per-coordinate penalty for the median baseline

Frozen 2026-11-24 before any mounted outcome for M10–M12. Base: public main `ebdae6e` (run 45276069660), where
M7 = 1.044535 is the retained large-scale development champion.

## Motivation and prior evidence (all exposed development, disclosed)

- An adversarial audit of M7 (`beyond_m7/FINDINGS.md`) found the IRLS solver numerically sound, but one penalty
  (alpha = 20) for all 12 coordinates.
- On C2, the population model's within-person stimulus/order variation was mostly noise (slope about −1).
- C2 family 5 (per-fit nested alpha) beat the alpha-20 median stack by +1.28% (no-eye) and +1.20% (12 coordinates),
  with CIs > 0, 20/4 IDs and 8/8 gates. **Every modality improved, including EEG**, which M7 had worsened.
- The H100 grid itself was inspected in runs 45246498763 and 45276069660. This is a further exposed-development look,
  not confirmation.

## Arms (pre-video; same gating cells as M7: strict held_id, held_clip, held_theme, all_days_held_id, and available held_id)

- **M10** = M7's stack (rest offset + level EB, adaptive changes) on the median baseline with per-coordinate alpha.
- **M11** = that baseline alone. **M12** = that baseline + frozen adaptive.
- **Alpha selection:** once per outer fold, from {20, 100, 500, 2500, 1e4, 1e5}, by 3-fold recorded-ID CV on that
  fold's complete-case **training** rows. Criterion: ID-balanced MAE, ties to the smaller alpha, 8 IRLS iterations
  during selection only. The chosen alphas are reused for all fits in the fold: the outer fit and the inner
  calibrator fits, which are subsets of the same training rows. Final fits use 15 iterations as in M7. Normalization
  and masks are unchanged (asserted).
- **Deviations from C2 family 5, fixed in advance:** selection is per outer fold rather than per fit, and selection
  uses 8 iterations instead of 15. Both are for runtime.

## Run validity (checked first)

The run is invalid if any M0–M9 MAE or recorded-ID interval differs from run 45276069660 by more than 1e-12 in a
gating cell, or if any gating query hash differs. Crossed intervals use the GPU tolerance (atol 1e-10, rtol 1e-9).
`cv_rest_fit` must be true in every fold of every gating cell. Any missing, None or unscored check counts as a FAIL.

## Decision rule (exact cells, budget 5)

**Label A: "M10 beats M7 (exposed development)".** All of:
1. `pre_video/held_id/strict/overall`: M7 → M10 relative gain >= 0.5%. The floor is set from the C2 evidence: point
   estimate +1.28%, lower bound +0.7% relative.
2. Same cell: ID and ID x clip 95% lower bounds > 0.
3. Same cell: min LOO > 0 and improved > worsened.
4. `held_clip/strict/overall` and `held_theme/strict/overall`: gain >= 0.
5. `held_id/strict/no_eye` and `held_id/available/overall`: gain > 0.
6. `all_days_held_id/strict/strata/excluding_design_cohort`: gain > 0 and ID lower bound > 0.
7. **Mechanism:** `held_id/strict/EEG` MAE M10 <= M7, testing the M7 EEG weakness.

**Label B: champion.** M10 replaces M7 only if, in addition to Label A, M7 → M10 passes the unchanged 2% rule with
all its gates: >= 2% in the primary cell, ID and ID x clip lower bounds > 0, LOO > 0, majority, held clip and theme
>= −1%, no-eye and available positive, non-C2 replication. Otherwise M7 stays champion and M10 is reported as best
measured if Label A passes.

Reported, not gating: M9 → M11, M8 → M12, M3 → M10, M5 → M10, per-modality, cohorts, chosen alphas per fold. One
owner-approved HABS dispatch at most; no reruns driven by outcomes.
