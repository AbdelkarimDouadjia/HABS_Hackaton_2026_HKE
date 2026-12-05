# E24C Part L (labels): does individual stimulus ordering survive response-scale heterogeneity?

**Frozen decision: `inconclusive`.**

## Provenance

**Code and protocol:** code `de45dc9`. Protocol `FREEZE_E24C.md` LF sha256 `048dbb1a…`; Amendment A1, made later,
is naming-only for Part M.

**Timing evidence:** the freeze commit was pushed at **10:25:29Z**, per GitHub's server-side push log
(`VERIFICATION_RECORD_cc69bd8.txt`). The run started at 10:25:40Z and ended at 10:31:13Z with exit 0, on local CPU.

**What this does not prove:** that nothing was looked at before the freeze. The population is exposed (E23C outcomes
are known on it), so the result is **explanatory, not confirmatory**.

**Results:** `E24C_PART_L_RESULTS.json`, sha256 `e052e0a7…`.

## Result

| Contrast (participant-equal weights; 95% crossed participant × video CI, 1,000 draws, conditional on fitted predictions) | Mean | 95% CI |
|---|---|---|
| **Ordering accuracy, T − REF (primary)** | **+0.0071** | **[+0.0036, +0.0114]** |
| **Log-loss reduction, T − REF (primary proper score)** | **+0.0073** | **[+0.0043, +0.0104]** |
| Ordering accuracy, T − LAG (time-matched comparator) | +0.0074 | [+0.0039, +0.0119] |
| Ordering accuracy, T − B0 (population ordering) | +0.0078 | [+0.0039, +0.0124] |
| Ordering accuracy, B2 − B1 (personal slope) | −0.0002 | [−0.0030, +0.0021] |
| Log-loss reduction, B2 − B1 (personal slope) | +0.0128 | [+0.0045, +0.0222] |
| Ordering accuracy, LAG − REF | −0.0003 | [−0.0012, +0.0006] |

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

**Wrong-person donor history (control):** mean −0.0032 relative to REF over 100 draws; 2.5–97.5% range of draws
[−0.0045, −0.0018]. It passes the ≤ 0.005 rule.

**Why `inconclusive`:**

| Required condition | Result |
|---|---|
| Log-loss-reduction lower bound > 0 | met |
| (T − LAG) lower bound > 0 | met |
| Donor control | passes |
| Accuracy mean ≥ 0.01 margin | **not met** (+0.0071) |

- **Not excluded either:** the accuracy upper bound, +0.0114, is ≥ 0.01, so the "excluded" label does not apply.
- **Correct reading:** a **non-zero, scale-invariant individual-ordering signal whose size relative to the
  predeclared 1-point margin is unresolved**. It is not "supported".

## Reading the personal-slope arm (B2) correctly

**Why the accuracy result is not a test:** x_scale = (ŝ − 1)·x_norm is proportional to x_norm. B2 can therefore
reorder a pair only through competition with the position term (B1 − B0 ≈ −0.0001, so that term is tiny) or through
a sign flip of the effective slope. The near-zero accuracy change is **expected by construction and does not test P2**.

**What the log-loss result means:** the log-loss gain, +0.0128 [+0.0045, +0.0222], is the informative part.

- **Under H0:** P(Q = 1) depends only on latent Δμ and the shared noise law, never on the person's rating map. No
  personal feature should improve log loss.
- **What the data shows:** the personal slope carries person-specific predictability about **how consistently** a
  person's ratings follow the population ordering. Plausible sources:
  - person-specific latent sensitivity or noise;
  - rating granularity;
  - link misspecification.
- **Conclusion:** this is a **departure from H0 in the consistency dimension, or model misspecification**, and in
  either case not support for H0.
- **Untested hypothesis:** it is analogous to the order-versus-consistency distinction of Kaplan-Damary et al. That
  paper's full text was not read.

## What this changes about E23C (secondary; descriptive with CI; frozen in Section 10)

The exact E23C DD design was re-scored on the same 700,517 quadruples. TASTE − T0 reproduces exactly at
+0.0767 [+0.0449, +0.1068].

| DD contrast | Mean | 95% CI |
|---|---|---|
| Personal slope, rolling, includes slope drift (SCALE_ROLL) − T0 | +0.0471 | [+0.0155, +0.0814] |
| Pure personal slope, support only (SCALE_SUP) − T0 | +0.0345 | [+0.0023, +0.0651] |
| TASTE − SCALE_ROLL | +0.0296 | [+0.0019, +0.0582] |
| SCALE_ROLL − DRIFT | −0.0029 | [−0.0306, +0.0276] |

**Interpretation:**

1. **Size of the scale share:** predictors that contain no stimulus-specific personal information, only a personal
   slope of rating on the population norm, reach **45% (SCALE_SUP) to 61% (SCALE_ROLL)** of TASTE's DD gain.
   - **Caveat:** these are point ratios with no CI on the ratio, and they are not an attribution, because the
     predictors overlap and SCALE_ROLL's time-varying slope also absorbs drift.
   - **Conclusion:** a substantial part of E23C's taste "interaction" is plausibly attributable to response-scale
     heterogeneity. The referee's objection is empirically material.
2. **DRIFT:** E23C's DRIFT comparator is **not distinguishable from pure personal slope at this precision**
   (CI ±0.03).
3. **What remains:** TASTE − SCALE_ROLL stays above zero on DD. On the scale-invariant ordering target, theme
   history adds +0.0071 accuracy over REF (+0.0078 over B0), beyond lag-matched drift and not reproduced by another
   person's history. That residue is non-zero at the CI level (conditional CI, exposed population) but below the predeclared margin.
4. **E23C's records:** these stay unchanged. Their conclusions should be read with this forward pointer.

## Information consumption (E23C limitation 7.1)

**Pair-time boundary:** every feature uses only rows with pos < pos_a. That is the 10 support rows plus earlier query
rows; this is a rolling history, not five-shot.

**Availability (unweighted pair shares):** 45.2% of pairs have ≥ 1 earlier same-theme rating for clip a, and 41.4%
for clip b. Otherwise taste is shrunk to 0.

**Leakage test (`test_information_boundary…`):** on a synthetic dataset, rewriting every rating at pos ≥ c leaves the
six rating features of the affected held participant's pairs (c ≤ c0) identical within 1e-12.

- **Not covered by the test:** training pairs, the donor control and physiology scores. For those, the boundary rests
  on code inspection, judged sound by an independent read-only inspection (not execution).

## Other E23C limitations addressed

- **7.2, drift matching:** LAG matches each theme-history row with its nearest earlier *retained* different-theme
  row. LAG adds nothing over REF (−0.0003), and T beats LAG by +0.0074 [+0.0039, +0.0119]. Elapsed wall-clock time is
  not available in the labels frame, so trial position is the proxy.
- **7.3, donor control:** history-matched at the same cutoff, with the donor's ratings of the two target videos
  excluded. 320 of 376,741 pairs per draw (0.085%) had no donor, because they belong to singleton fold × day groups.
- **7.4, physiology surrogate:** handled by the non-wrapping causal lag surrogate PH1S in Part M (not run yet).
  "Previous clip" means the previous *retained* row, because invalid and repeat trials are dropped before positions
  are assigned.
- **7.5, norm self-inclusion:** training rows use leave-own-participant-out norms (one row per participant × video).
- **7.6, uncertainty:** the bootstrap CI is conditional on fitted predictions. Full-pipeline fold-seed variability
  (Part S, 10 alternative person-fold assignments) has accuracy SD 0.0003 (range +0.0069 to +0.0078), negligible
  against the bootstrap half-width of about 0.004.

## Ties and decision utility (descriptive)

**Ties:** 5,507 of 382,248 pairs (1.44%) were excluded identically for every arm.

**Erratum, tie-inclusive accuracy:**

- **The bug:** the field `tie_inclusive_accuracy` in the results JSON counts ties as **0**, not the frozen 0.5,
  because the code computes acc × untied/total. Its values are 0.6915 for REF and 0.6986 for T.
- **The frozen rule (pooled approximation):** 0.6987 for REF and 0.7058 for T.
- **Impact:** not decision-bearing; the gap between arms is only rescaled.
- **Fix policy:** the code at the Part M candidate revision is left unchanged, and Part M will carry the same
  disclosure.

**Confident predictions (|p − 0.5| ≥ 0.1):**

| Arm | Coverage | Accuracy among confident pairs |
|---|---|---|
| REF | 71.2% | 76.4% |
| T | 73.2% | 76.7% |

## Errata against FREEZE_E24C text (no effect on the decision)

- **Folds:** Section 3 says "E20 folds, seed 20261204". Part L actually uses the E23C Part L frame's folds,
  sha256(pid) mod 5 from `calibration_boundary.load`. That is the correct frame for the exact E23C reproduction, and
  FREEZE_E23C states it correctly. Part S shows the fold-assignment effect is about 0.0003.
- **Tie-inclusive accuracy:** see above.

## Limits and alternative explanations (stated after the audit)

- **Exposure:** the population is exposed, and there is no untouched holdout.
- **Interaction level:** only theme-level interaction is identifiable (3 videos per theme; too few repeated
  person × video cells).
- **Ratings, not feelings:** the outcome is self-reported arousal ratings.
- **P2 assumptions:**
  - **Strictly increasing maps:** the equality needs strictly increasing f; for weakly increasing f only the sign
    statement survives.
  - **Exchangeable noise:** latent noise must be exchangeable across items, independent of history, and have the
    same law for all items.
  - **Norm consistency:** consistency of training norms assumes that video exposure is independent of the rating map
    and of position, which the incomplete, day-structured design may violate.
- **Alternatives to "individual preference" that T − REF cannot fully exclude:**
  - theme-level bias in finite-sample norms;
  - rating anchoring or carry-over between neighbouring clips;
  - finite-norm error.
  - **Partial guards:** the donor control guards partly against common theme bias, and LAG guards partly against
    carry-over.
- **Physiology:** not yet tested on this target (Part M).
