# NEXUS decision-value study: result and decision (2026-12-06)

**Decision under the frozen rule: `no_decision_gain`.** The proposed NEXUS policy is not promoted. Exposed Day-1
development evidence (100 non-C1 participants, cohorts 2 and 4; cache sha256 `483eafda…`). Not independent
confirmation of anything.

## Provenance
| Item | Value |
|---|---|
| Protocol | `FREEZE_NEXUS_DECISION.md`, sha256 `64d5903c…`, committed in `4e6a1e6` (2026-12-06 16:50:50 +01:00) before any outcome |
| Code | `decision_study.py`, sha256 `08b55f99…`, same commit; `git diff 4e6a1e6` on both files is empty |
| Attempt 1 | launched 16:50, `MemoryError` at 18:36 before any HELD fold was scored (`RUN_FAILED_NO_RESULT.md`, `decision_study.log`; kept unchanged) |
| Attempt 2 | 18:45:04–19:08:52, `run_attempt2.py` imports the frozen module unchanged and only lowers the worker pool from 4 to 2 (folds are deterministic and independent); log `decision_study_attempt2.log`, exit 0 |
| Result | `NEXUS_DECISION_RESULTS.json`, sha256 `db0b4d7b…`; fold times 327 / 355 / 916 / 1,020 s |

No outcome from attempt 1 existed, so nothing was chosen, tuned or re-specified between the attempts. Every number
below is copied from the results file.

## Checks against the commissioning requirements
- **Residual orientation:** `DayPopulation.residualize` defines y = (observed − population baseline) / scale, so y > 0
  means above the population expectation; p is M18's personal shift on the same scale. Decisions compare sign(p) with
  sign(y). Ties y = 0 count as wrong.
- **Independent components:** population, scale function and shapes are fitted on FIT (2/3 of the outer training
  participants); every multiplier is chosen on CAL (the other 1/3); HELD participants are scored once. The engine's
  `ID_LEAKAGE` guard rejects any held participant in the fitting pool. The reference is also chosen on CAL.
- **Identical units:** all eight policies are scored on the same HELD records (same query keys, same finite-y and
  finite-p mask, same budget 5); only the half-width h = m × shape differs.
- **Comparators present:** always-review, point-only, global, equal-coordinate, equal-modality, E19-shaped, NEXUS and
  the NEXUS shuffled-σ negative control. **E19 here is the E19 joint construction shape (σ_j × c_j) adapted to Day 1;
  it is not a reproduction of the mounted Day-2 E19 experiment.**
- **Estimates:** participant-balanced rates; 2,000-draw participant bootstrap of paired differences (seed 20261206).
- **Abstention:** review burden = 1 − action rate, reported for every policy; non-finite forecasts or outcomes are not
  eligible and are excluded identically for all policies.

## Matched risk (primary, target R* = 0.10 chosen on CAL; HELD shown)
| Policy | Action (decided) | Wrong among decided | Review burden | Mean half-width |
|---|---|---|---|---|
| Always review | 0% | undefined (no automated decision) | 100% | — |
| Point only | 84.8% | 31.5% | 15.2% | 0 |
| Global | 12.7% | 9.9% | 87.3% | 0.93 |
| **Equal-coordinate (reference, chosen on CAL)** | 20.1% | 12.0% | 79.9% | 1.25 |
| Equal-modality | 16.7% | 12.6% | 83.3% | 1.11 |
| E19-shaped | 21.6% | 10.9% | 78.4% | 0.91 |
| **NEXUS** | 22.7% | 11.6% | 77.3% | 0.84 |
| NEXUS shuffled σ (negative control) | 24.9% | 12.9% | 75.1% | 1.07 |

Paired differences (95% participant-bootstrap CI):
- NEXUS − reference review burden: **−2.6 points [−4.6, −0.6]** (3.3% relative). The frozen gate needed ≥20% relative
  (review ≤ 0.80 × 79.9% = 63.9%). **Fails.**
- NEXUS − reference risk: −0.4 points [−2.1, +1.2]; NEXUS HELD risk 11.6% ≤ R* + 2 points. Passes.
- NEXUS − shuffled control action: **−2.3 points [−3.9, −0.7]**; the gate required NEXUS > control. **Fails, in the
  wrong direction:** permuting the personal scales among sessions acted more often. Its risk was 1.3 points higher
  [0.3, 2.4], so the control trades risk for action rather than dominating.
- NEXUS − reference mean half-width: −0.41 [−0.51, −0.33] normalised units (33% narrower at matched risk).
- E19-shaped − reference review: −1.6 points [−3.4, +0.4] (CI includes 0).
- HELD risk drifted above the 10% CAL target for most policies (10.9–12.9%), so "matched risk" is matched on CAL and
  approximately matched on HELD; the paired risk differences above are the honest comparison.

## Matched action rate (target A* = 0.30 chosen on CAL; reference Global)
| Policy | Action | Wrong among decided |
|---|---|---|
| Global (reference) | 31.7% | 16.5% |
| Equal-coordinate | 30.9% | 14.4% |
| Equal-modality | 29.6% | 13.8% |
| E19-shaped | 32.2% | 14.8% |
| NEXUS | 30.8% | 18.7% |
| NEXUS shuffled σ | 31.8% | 18.8% |

NEXUS − Global risk: **+2.2 points [+0.7, +3.7]** (worse). E19-shaped − Global risk: −1.7 [−2.8, −0.7] at similar
action (review difference −0.4 [−2.3, +1.4]). Equal-modality − Global risk: −2.7 [−3.9, −1.5], but with 2.1 points
[0.4, 3.7] more review. At matched action the simplest per-coordinate scales and the E19 shape beat NEXUS.

## What we learn
1. **Point forecasts should not be acted on directly.** The point-only policy acts on 84.8% of
   coordinates and gets the direction wrong 31.5% of the time. At a 10% error target only about 20% of coordinate
   directions are decidable with any calibrated rule.
2. **Personal session scales did not show a decision benefit.** At matched risk the shuffled control acted on 2.3
   points more coordinates [0.7, 3.9] at 1.3 points higher error [0.3, 2.4], so neither dominates; NEXUS failed the
   frozen requirement to act more than the control. The small review reduction against equal-coordinate intervals
   therefore cannot be attributed to knowing which session is reliable. This agrees with earlier failures to target extra acquisition with uncertainty
   (NEG-GUIDED-ACQUISITION).
3. **Narrower is not more useful.** NEXUS intervals were 33% narrower at matched risk, yet bought only 2.6 points of
   review. Interval width alone is not a decision metric.
4. **Assurance shape matters at matched action:** the E19 construction and equal-modality intervals had the lowest
   error at ~30% action. This is exposed development evidence on an adapted Day-1 construction.

## Claims rules
- No real-world review, acquisition or cost saving is claimed: review burden is a retrospective proxy.
- Always-review has no automated decisions, so its conditional error is undefined, not a measured zero (the results
  file stores 0.0 as a placeholder for the undefined ratio).
- The Day-1 cache was exposed by earlier work, so this is development evidence, not independent confirmation.
- The question "does calibrated uncertainty reduce review at matched decision risk?" now has a measured answer for
  this frozen construction: **not by the pre-registered margin, and not through personal session scales.**

## Independent audit
See `NEXUS_DECISION_AUDIT.md` (read-only; nothing rerun or reselected). The audit covers three points:
- **Reference choice.** The pooled calibration-side reference choice does not change the decision. Against any of the
  three simple references, the NEXUS relative review reduction is at most 11.4%, below the 20% gate. The
  shuffled-control gate fails independently.
- **Denominator.** Rates are fractions of observed coordinates. The number of missing coordinates was not recorded.
- **Shuffled control.** The shuffled-scale control cut review more than NEXUS against equal-coordinate intervals
  (−4.9 vs −2.6 points). The small gain is therefore consistent with calibration flexibility rather than session-specific information; with one permutation at higher error (12.9% vs 11.6%), neither dominates.
